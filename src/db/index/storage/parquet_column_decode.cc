// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "parquet_column_decode.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>
#include <arrow/array.h>
#include <arrow/array/concatenate.h>
#include <arrow/buffer.h>
#include <arrow/compute/cast.h>
#include <arrow/compute/exec.h>
#include <arrow/io/interfaces.h>
#include <arrow/util/bitmap_builders.h>
#include <parquet/column_page.h>
#include <parquet/column_reader.h>
#include <parquet/exception.h>
#include <parquet/level_conversion.h>
#include <parquet/properties.h>
#include <parquet/schema.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include "db/common/parquet_read_status.h"
#include "parquet_leaf_values.h"

namespace zvec::detail {
namespace {

using parquet::internal::LevelInfo;
using parquet::internal::RecordReader;

// Arrow/Parquet's private heap above its exact buffer allocations. Measuring
// scalar, repeated and binary leaves gave 2,976–3,200 bytes per idle cursor.
// The copied primitive always has an empty name.
constexpr size_t kEmptyLeafCursorBytes = 256;
constexpr size_t kLeafCursorBytes = 4UL << 10;
// Initializing Arrow's GZIP codec briefly allocated about 400 KiB in zlib
// and retained 10 KiB. Keep headroom for its 32 KiB inflate window.
constexpr size_t kGzipCursorPeakBytes = 512UL << 10;
constexpr size_t kGzipCursorBytes = 48UL << 10;

// A peek window starts at the current page, never at the start of the column.
// Arrow 21's BufferedInputStream grows its buffer by the consumed prefix on
// successive page-header peeks. Keeping each window immutable also allows
// small page bodies to be returned as slices without a second allocation.
class ChunkStream final : public arrow::io::InputStream {
 public:
  ChunkStream(std::shared_ptr<arrow::io::RandomAccessFile> file, int64_t offset,
              int64_t length, int64_t legacy_tail,
              bool unknown_dictionary_version, arrow::MemoryPool *pool)
      : file_(std::move(file)),
        offset_(offset),
        length_(length),
        legacy_tail_(legacy_tail),
        pool_(pool),
        unknown_dictionary_version_(unknown_dictionary_version) {}

  void allow_legacy_tail(bool active) {
    read_legacy_tail_ = active;
  }

  arrow::Status Close() override {
    file_.reset();
    window_.reset();
    return arrow::Status::OK();
  }
  bool closed() const override {
    return !file_;
  }
  arrow::Result<int64_t> Tell() const override {
    return position_;
  }

  arrow::Result<std::string_view> Peek(int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(const auto size, count(nbytes));
    if (size == 0) return std::string_view{};
    if (size > buffered()) {
      ARROW_ASSIGN_OR_RAISE(auto next, arrow::AllocateBuffer(size, pool_));
      ARROW_RETURN_NOT_OK(copy(size, next->mutable_data()));
      window_ = std::move(next);
      start_ = position_;
    }
    return std::string_view(
        reinterpret_cast<const char *>(window_->data() + (position_ - start_)),
        size);
  }

  arrow::Result<int64_t> Read(int64_t nbytes, void *out) override {
    ARROW_ASSIGN_OR_RAISE(const auto size, count(nbytes));
    ARROW_RETURN_NOT_OK(check_consume(size));
    ARROW_RETURN_NOT_OK(copy(size, static_cast<uint8_t *>(out)));
    position_ += size;
    return size;
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(const auto size, count(nbytes));
    ARROW_RETURN_NOT_OK(check_consume(size));
    if (size > 0 && size <= buffered()) {
      auto slice = arrow::SliceBuffer(window_, position_ - start_, size);
      position_ += size;
      return slice;
    }
    ARROW_ASSIGN_OR_RAISE(auto buffer, arrow::AllocateBuffer(size, pool_));
    ARROW_RETURN_NOT_OK(copy(size, buffer->mutable_data()));
    position_ += size;
    return std::shared_ptr<arrow::Buffer>(std::move(buffer));
  }

 private:
  arrow::Result<int64_t> count(int64_t nbytes) const {
    if (!file_ || nbytes < 0)
      return arrow::Status::Invalid("Invalid Parquet column stream read");
    const auto end = length_ + (read_legacy_tail_ ? legacy_tail_ : 0);
    return std::clamp(end - position_, int64_t{0}, nbytes);
  }
  arrow::Status check_consume(int64_t size) const {
    if (unknown_dictionary_version_ && size > 0 && size > length_ - position_) {
      return arrow::Status::NotImplemented(
          "Parquet writer version is too long to determine dictionary padding");
    }
    return arrow::Status::OK();
  }
  int64_t buffered() const {
    return window_
               ? std::max<int64_t>(0, window_->size() - (position_ - start_))
               : 0;
  }
  arrow::Status copy(int64_t size, uint8_t *out) const {
    const auto cached = std::min(size, buffered());
    if (cached)
      std::memcpy(out, window_->data() + (position_ - start_), cached);
    if (size > cached) {
      ARROW_ASSIGN_OR_RAISE(
          auto read, file_->ReadAt(offset_ + position_ + cached, size - cached,
                                   out + cached));
      if (read != size - cached)
        return arrow::Status::IOError("Truncated Parquet column stream");
    }
    return arrow::Status::OK();
  }
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  const int64_t offset_, length_, legacy_tail_;
  arrow::MemoryPool *pool_;
  bool unknown_dictionary_version_;
  bool read_legacy_tail_ = false;
  int64_t position_ = 0;
  int64_t start_ = 0;
  std::shared_ptr<arrow::Buffer> window_;
};

// PageReader stops requesting pages after the declared number of levels. Check
// each actual page as it arrives, including when a batch ends inside a page.
class CheckedPages final : public parquet::PageReader {
 public:
  CheckedPages(std::unique_ptr<parquet::PageReader> pages,
               std::shared_ptr<ChunkStream> stream, int64_t count,
               bool unknown_compression_version)
      : pages_(std::move(pages)),
        stream_(std::move(stream)),
        remaining_(count),
        unknown_compression_version_(unknown_compression_version) {}
  void set_max_page_header_size(uint32_t size) override {
    pages_->set_max_page_header_size(size);
  }
  std::shared_ptr<parquet::Page> NextPage() override {
    // PARQUET-816 can leave part of the last page beyond the recorded range.
    // Once all levels are read, the EOF check uses only the recorded range.
    stream_->allow_legacy_tail(remaining_ > 0);
    for (;;) {
      auto page = pages_->NextPage();
      if (unknown_compression_version_ && page &&
          page->type() == parquet::PageType::DATA_PAGE_V2 &&
          !static_cast<const parquet::DataPageV2 &>(*page).is_compressed()) {
        throw parquet::ParquetStatusException(arrow::Status::NotImplemented(
            "Parquet writer version is too long to "
            "determine V2 page compression"));
      }
      if (!page) {
        if (remaining_ != 0) {
          throw parquet::ParquetInvalidOrCorruptedFileException(
              "Parquet column ends before its declared level count");
        }
      } else if (page->type() == parquet::PageType::DATA_PAGE ||
                 page->type() == parquet::PageType::DATA_PAGE_V2) {
        const auto count =
            static_cast<const parquet::DataPage &>(*page).num_values();
        if (count < 0 || count > remaining_) {
          throw parquet::ParquetInvalidOrCorruptedFileException(
              "Parquet data page exceeds its column level count");
        }
        // Arrow's RecordReader treats an empty data page as end-of-column.
        // Its header consumed bytes, so advancing here also handles a run of
        // empty pages without recursion.
        if (count == 0) continue;
        remaining_ -= count;
      }
      return page;
    }
  }

 private:
  std::unique_ptr<parquet::PageReader> pages_;
  std::shared_ptr<ChunkStream> stream_;
  int64_t remaining_;
  bool unknown_compression_version_;
};

class LeafDecoder final : public ParquetLeafDecoder {
 public:
  LeafDecoder(std::shared_ptr<arrow::DataType> type,
              std::shared_ptr<arrow::DataType> physical_arrow_type,
              std::unique_ptr<parquet::ColumnDescriptor> descriptor,
              std::shared_ptr<RecordReader> reader, arrow::MemoryPool *pool,
              int64_t rows, int64_t levels)
      : type_(std::move(type)),
        physical_arrow_type_(std::move(physical_arrow_type)),
        descriptor_(std::move(descriptor)),
        reader_(std::move(reader)),
        pool_(pool),
        rows_left_(rows),
        levels_left_(levels) {}

  size_t cursor_bytes() const override {
    return memory_.bytes();
  }

  void adopt_allowance(ailego::MemoryReservation memory) {
    memory_ = std::move(memory);
  }

  arrow::Result<ParquetLeafBatch> next_rows(int64_t max_rows) override {
    if (!failure_.ok()) return failure_;
    if (max_rows <= 0)
      return arrow::Status::Invalid("Non-positive Parquet batch size");
    if (rows_left_ == 0) {
      reader_.reset();
      return ParquetLeafBatch{};
    }
    auto result = read(std::min(max_rows, rows_left_));
    if (!result.ok()) {
      failure_ = result.status();
      reader_.reset();
    }
    return result;
  }

 private:
  arrow::Result<std::shared_ptr<arrow::Array>> read_storage() {
    if (auto *binary = dynamic_cast<parquet::internal::BinaryRecordReader *>(
            reader_.get())) {
      auto chunks = binary->GetBuilderChunks();
      if (chunks.size() == 1) return std::move(chunks.front());
      return arrow::Concatenate(chunks, pool_);
    }
    const int64_t length = reader_->values_written();
    std::shared_ptr<arrow::Buffer> values;
    if (physical_arrow_type_->id() == arrow::Type::BOOL) {
      ARROW_ASSIGN_OR_RAISE(
          values, arrow::internal::BytesToBits(
                      {reader_->values(), static_cast<size_t>(length)}, pool_));
    } else {
      // Equal-width signed and unsigned integers have identical wire bits.
      values = reader_->ReleaseValues();
    }
    return arrow::MakeArray(arrow::ArrayData::Make(
        physical_arrow_type_, length,
        {reader_->ReleaseIsValid(), std::move(values)}, reader_->null_count()));
  }

  arrow::Result<ParquetLeafBatch> read(int64_t rows) try {
    reader_->Reset();
    if (reader_->ReadRecords(rows) != rows) {
      return arrow::Status::Invalid(
          "Parquet column ends before its declared row count");
    }
    const bool has_defs = reader_->descr()->max_definition_level() > 0;
    const bool has_reps = reader_->descr()->max_repetition_level() > 0;
    const auto levels = has_defs ? reader_->levels_position() : rows;
    if (levels < rows || levels > levels_left_ ||
        (rows == rows_left_ &&
         (levels != levels_left_ ||
          reader_->levels_written() != reader_->levels_position() ||
          reader_->ReadRecords(1) != 0))) {
      return arrow::Status::Invalid("Parquet row and level counts disagree");
    }
    ARROW_ASSIGN_OR_RAISE(auto storage, read_storage());
    ARROW_ASSIGN_OR_RAISE(auto values, ConvertParquetLeafValues(
                                           std::move(storage), type_, pool_));
    if (!has_reps && values->length() != rows)
      return arrow::Status::Invalid(
          "Parquet scalar value count disagrees with rows");
    rows_left_ -= rows;
    levels_left_ -= levels;
    return ParquetLeafBatch{
        std::move(values), has_defs ? reader_->def_levels() : nullptr,
        has_reps ? reader_->rep_levels() : nullptr, levels, rows};
  } catch (const parquet::ParquetStatusException &e) {
    return e.status();
  } catch (const parquet::ParquetException &e) {
    return arrow::Status::IOError(e.what());
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Decoding Parquet column");
  }
  ailego::MemoryReservation memory_;
  std::shared_ptr<arrow::DataType> type_;
  std::shared_ptr<arrow::DataType> physical_arrow_type_;
  // RecordReader borrows descriptor_ through its destructor.
  std::unique_ptr<parquet::ColumnDescriptor> descriptor_;
  std::shared_ptr<RecordReader> reader_;
  arrow::MemoryPool *pool_;
  int64_t rows_left_;
  int64_t levels_left_;
  arrow::Status failure_;
};

class Decoder final : public ParquetColumnDecoder {
 public:
  Decoder(std::shared_ptr<arrow::Field> field,
          std::unique_ptr<ParquetLeafDecoder> leaf, arrow::MemoryPool *pool)
      : field_(std::move(field)), leaf_(std::move(leaf)), pool_(pool) {}

  size_t cursor_bytes() const override {
    return leaf_ ? leaf_->cursor_bytes() : 0;
  }

  arrow::Result<std::shared_ptr<arrow::Array>> next_rows(
      int64_t max_rows) override {
    if (!failure_.ok()) return failure_;
    if (max_rows <= 0)
      return arrow::Status::Invalid("Non-positive Parquet batch size");
    auto result = read(max_rows);
    if (!result.ok()) {
      failure_ = result.status();
      leaf_.reset();
    }
    return result;
  }

 private:
  arrow::Result<std::shared_ptr<arrow::Array>> read(int64_t rows) try {
    ARROW_ASSIGN_OR_RAISE(auto batch, leaf_->next_rows(rows));
    if (batch.values && field_->type()->id() == arrow::Type::FIXED_SIZE_LIST) {
      ARROW_ASSIGN_OR_RAISE(auto lists,
                            (make_list<arrow::ListArray, int32_t>(
                                batch, arrow::list(field_->type()->field(0)))));
      return FixedParquetList(static_cast<const arrow::ListArray &>(*lists),
                              field_->type(), pool_);
    }
    if (batch.values && field_->type()->id() == arrow::Type::LIST)
      return make_list<arrow::ListArray, int32_t>(batch, field_->type());
    if (batch.values && field_->type()->id() == arrow::Type::LARGE_LIST)
      return make_list<arrow::LargeListArray, int64_t>(batch, field_->type());
    return std::move(batch.values);
  } catch (const parquet::ParquetStatusException &e) {
    return e.status();
  } catch (const parquet::ParquetException &e) {
    return arrow::Status::IOError(e.what());
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Building Parquet array");
  }
  template <class ListArray, class Offset>
  arrow::Result<std::shared_ptr<arrow::Array>> make_list(
      const ParquetLeafBatch &batch,
      const std::shared_ptr<arrow::DataType> &list_type) {
    const auto rows = batch.num_rows;
    const auto levels = batch.num_levels;
    // Reconstruct only this batch's offsets and validity. ReadRecords has
    // delimited the last row even when it continued on the next data page.
    if (rows >= std::numeric_limits<int64_t>::max() / int64_t{sizeof(Offset)}) {
      return arrow::Status::CapacityError(
          "Parquet LIST offsets exceed Arrow capacity");
    }
    ARROW_ASSIGN_OR_RAISE(
        auto offsets,
        arrow::AllocateBuffer((rows + 1) * sizeof(Offset), pool_));
    auto *out = offsets->mutable_data_as<Offset>();
    out[0] = 0;
    std::shared_ptr<arrow::Buffer> valid;
    parquet::internal::ValidityBitmapInputOutput io;
    if (field_->nullable()) {
      ARROW_ASSIGN_OR_RAISE(valid, arrow::AllocateEmptyBitmap(rows, pool_));
      io.valid_bits = valid->mutable_data();
    }
    io.values_read_upper_bound = rows;
    const int16_t element_level = 1 + field_->nullable();
    const LevelInfo list_info(1, element_level, 1, 0);
    auto *def = batch.definitions;
    auto *rep = batch.repetitions;
    const auto max_def = element_level + field_->type()->field(0)->nullable();
    for (int64_t i = 0; i < levels; ++i) {
      if (def[i] < 0 || def[i] > max_def || rep[i] < 0 || rep[i] > 1 ||
          (rep[i] == 1 &&
           (i == 0 || def[i] < element_level || def[i - 1] < element_level))) {
        return arrow::Status::Invalid("Invalid Parquet LIST levels");
      }
    }
    parquet::internal::DefRepLevelsToList(def, rep, levels, list_info, &io,
                                          out);
    if (io.values_read != rows || out[rows] != batch.values->length()) {
      return arrow::Status::Invalid(
          "Parquet LIST offsets disagree with decoded values");
    }
    return std::make_shared<ListArray>(list_type, rows, std::move(offsets),
                                       batch.values, std::move(valid),
                                       io.null_count);
  }

  std::shared_ptr<arrow::Field> field_;
  std::unique_ptr<ParquetLeafDecoder> leaf_;
  arrow::MemoryPool *pool_;
  arrow::Status failure_;
};
}  // namespace

arrow::Status ValidateParquetChunk(const ParquetDecodeChunk &chunk,
                                   const parquet::ColumnDescriptor &descriptor,
                                   int64_t file_size, int64_t group_rows) {
  if (chunk.offset < 0 || chunk.length < 0 || chunk.offset > file_size ||
      chunk.length > file_size - chunk.offset || chunk.legacy_tail_bytes < 0 ||
      chunk.legacy_tail_bytes > file_size - chunk.offset - chunk.length ||
      group_rows < 0 || chunk.num_values < group_rows ||
      (descriptor.max_repetition_level() == 0 &&
       chunk.num_values != group_rows) ||
      (group_rows == 0 && chunk.num_values != 0)) {
    return arrow::Status::Invalid(
        "Invalid Parquet column range or row/level counts");
  }
  if (!parquet::IsCodecSupported(chunk.codec))
    return arrow::Status::NotImplemented(
        "Unsupported Parquet compression codec");
  return arrow::Status::OK();
}

std::unique_ptr<parquet::PageReader> OpenBoundedParquetPages(
    std::shared_ptr<arrow::io::RandomAccessFile> file,
    const ParquetDecodeChunk &chunk,
    const parquet::ReaderProperties &properties) {
  // Allow one extra level while probing the bounded stream for EOF.
  // Otherwise PageReader trusts num_values and silently drops a trailing
  // data page when that page starts on the declared end of the column.
  const int64_t eof_probe_count =
      chunk.num_values == std::numeric_limits<int64_t>::max()
          ? chunk.num_values
          : chunk.num_values + 1;
  auto stream = std::make_shared<ChunkStream>(
      std::move(file), chunk.offset, chunk.length, chunk.legacy_tail_bytes,
      chunk.unknown_dictionary_version, properties.memory_pool());
  auto pages = parquet::PageReader::Open(stream, eof_probe_count, chunk.codec,
                                         properties, chunk.always_compressed);
  return std::make_unique<CheckedPages>(std::move(pages), std::move(stream),
                                        chunk.num_values,
                                        chunk.unknown_compression_version);
}

arrow::Result<std::unique_ptr<ParquetLeafDecoder>> ParquetLeafDecoder::Open(
    std::shared_ptr<arrow::io::RandomAccessFile> file,
    std::shared_ptr<arrow::DataType> leaf_type,
    const parquet::ColumnDescriptor &descriptor, ParquetDecodeChunk chunk,
    int64_t group_rows, arrow::MemoryPool *output_pool,
    arrow::MemoryPool *page_pool, size_t required_retained) try {
  if (!file || !leaf_type || !output_pool || !page_pool)
    return arrow::Status::Invalid(
        "Parquet decoder is missing its input or pool");
  ARROW_ASSIGN_OR_RAISE(auto file_size, file->GetSize());
  ARROW_RETURN_NOT_OK(
      ValidateParquetChunk(chunk, descriptor, file_size, group_rows));

  size_t retained = kEmptyLeafCursorBytes;
  size_t peak = retained;
  if (group_rows != 0) {
    const bool gzip = chunk.codec == parquet::Compression::GZIP;
    retained = gzip ? kGzipCursorBytes : kLeafCursorBytes;
    peak = gzip ? kGzipCursorPeakBytes : retained;
  }
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (budget.capacity() &&
      peak > budget.native_allocation_limit(required_retained))
    return arrow::Status::OutOfMemory(
               "Parquet leaf cursor estimate of ", peak,
               " bytes exceeds configured native capacity")
        .WithDetail(ParquetLimitDetail());

  ailego::MemoryReservation allowance;
  std::unique_ptr<LeafDecoder> cursor;
  allowance.add_for_allocation(peak, [&] {
    PARQUET_ASSIGN_OR_THROW(auto physical_arrow_type,
                            ParquetLeafStorage(leaf_type, descriptor));
    std::unique_ptr<parquet::ColumnDescriptor> owned;
    std::shared_ptr<RecordReader> reader;
    if (group_rows != 0) {
      parquet::ReaderProperties properties(page_pool);
      // Derive spacing while the original parent chain is alive. Then keep
      // only the physical leaf required by Arrow's page and value decoders.
      const auto info = LevelInfo::ComputeLevelInfo(&descriptor);
      const auto &node = *descriptor.schema_node();
      auto physical_node = parquet::schema::PrimitiveNode::Make(
          "", node.repetition(), descriptor.logical_type(),
          descriptor.physical_type(), descriptor.type_length(),
          node.field_id());
      owned = std::make_unique<parquet::ColumnDescriptor>(
          std::move(physical_node), descriptor.max_definition_level(),
          descriptor.max_repetition_level());
      reader = RecordReader::Make(owned.get(), info, output_pool, false, false,
                                  physical_arrow_type);
      reader->SetPageReader(
          OpenBoundedParquetPages(std::move(file), chunk, properties));
    }
    cursor = std::make_unique<LeafDecoder>(
        std::move(leaf_type), std::move(physical_arrow_type), std::move(owned),
        std::move(reader), output_pool, group_rows, chunk.num_values);
  });
  allowance.retain_at_most(retained);
  cursor->adopt_allowance(std::move(allowance));
  return std::unique_ptr<ParquetLeafDecoder>(std::move(cursor));
} catch (const parquet::ParquetStatusException &e) {
  return e.status();
} catch (const parquet::ParquetException &e) {
  return arrow::Status::IOError(e.what());
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Opening Parquet column");
}

arrow::Result<std::unique_ptr<ParquetColumnDecoder>> ParquetColumnDecoder::Open(
    std::shared_ptr<arrow::io::RandomAccessFile> file,
    std::shared_ptr<arrow::Field> field,
    const parquet::ColumnDescriptor &descriptor, ParquetDecodeChunk chunk,
    int64_t group_rows, arrow::MemoryPool *output_pool,
    arrow::MemoryPool *page_pool, size_t required_retained) try {
  if (!field) return arrow::Status::Invalid("Missing Parquet projected field");
  const bool list = field->type()->id() == arrow::Type::LIST ||
                    field->type()->id() == arrow::Type::LARGE_LIST ||
                    field->type()->id() == arrow::Type::FIXED_SIZE_LIST;
  const auto leaf = list ? field->type()->field(0) : field;
  if (leaf->type()->num_fields() > 0) {
    return arrow::Status::NotImplemented(
        "Parquet projection requires multiple nesting levels");
  }
  if (descriptor.max_repetition_level() != (list ? 1 : 0) ||
      descriptor.max_definition_level() !=
          (list ? 1 + field->nullable() : 0) + leaf->nullable()) {
    return arrow::Status::Invalid(
        "Parquet leaf does not match projected field");
  }
  ARROW_ASSIGN_OR_RAISE(
      auto reader, ParquetLeafDecoder::Open(
                       std::move(file), leaf->type(), descriptor, chunk,
                       group_rows, output_pool, page_pool, required_retained));
  return std::make_unique<Decoder>(std::move(field), std::move(reader),
                                   output_pool);
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Opening Parquet column");
}
}  // namespace zvec::detail
