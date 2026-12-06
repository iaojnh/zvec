// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/index/storage/parquet_projected_reader.h"
#include <cstring>
#include <limits>
#include <arrow/array.h>
#include <arrow/array/concatenate.h>
#include <arrow/buffer.h>
#include <arrow/chunked_array.h>
#include <arrow/io/interfaces.h>
#include <parquet/arrow/reader.h>
#include <parquet/column_reader.h>
#include <parquet/exception.h>
#include <parquet/metadata.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "db/common/parquet_read_status.h"
#include "db/index/storage/parquet_embedded_schema.h"
#include "db/index/storage/parquet_projected_values.h"
#include "db/index/storage/parquet_shared_levels.h"

namespace zvec::detail {
namespace {

using File = arrow::io::RandomAccessFile;
using Metadata = parquet::FileMetaData;

// Arrow owns its projected schema, codec and cursor objects on the private
// heap. Its page, level, and output buffers use the two supplied pools.
struct Footprint {
  size_t retained;
  size_t peak;
};
arrow::Result<Footprint> EstimateAdapter(
    const parquet::SchemaDescriptor &schema,
    const std::vector<ParquetDecodeChunk> &chunks) {
  // Arrow 21 kept 22 KiB for a two-leaf struct and 1.18 MiB for 128 short
  // names. The same 128 leaves under eight 1 KiB names kept 3.9 MiB and
  // peaked at 6.8 MiB while constructing the synthetic footer and reader.
  size_t retained = 8192;
  size_t gzip_initialization = 0;
  auto add = [&](size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - retained) return false;
    retained += bytes;
    return true;
  };
  for (int i = 0; i < schema.num_columns(); ++i) {
    const bool gzip = chunks[i].codec == parquet::Compression::GZIP;
    if (gzip) gzip_initialization = 512UL << 10;
    if (!add(gzip ? 52UL << 10 : 8UL << 10))
      return arrow::Status::CapacityError("Parquet cursor allowance overflows")
          .WithDetail(ParquetLimitDetail());
    // The schema manifest, synthetic metadata and codec map each retain leaf
    // paths. Walk the physical parent chain without allocating a ColumnPath.
    for (const parquet::schema::Node *part =
             schema.Column(i)->schema_node().get();
         part; part = part->parent()) {
      if (part->name().size() > std::numeric_limits<size_t>::max() / 4 ||
          !add(1024) || !add(4 * part->name().size()))
        return arrow::Status::CapacityError("Parquet path allowance overflows")
            .WithDetail(ParquetLimitDetail());
    }
  }
  if (retained >
      std::numeric_limits<size_t>::max() - gzip_initialization - retained / 2)
    return arrow::Status::CapacityError("Parquet cursor allowance overflows")
        .WithDetail(ParquetLimitDetail());
  return Footprint{retained, retained + retained / 2 + gzip_initialization};
}

// Keep the immutable source ranges independently of the synthetic metadata.
// Borrowing the original FileMetaData or opening the file with Arrow here
// would materialize the unselected footer.
struct ProjectedInput {
  std::shared_ptr<File> file;
  std::shared_ptr<Metadata> metadata;
  std::unique_ptr<arrow::Buffer> ranges;
  parquet::ReaderProperties properties;
  std::shared_ptr<ParquetSharedLevels> levels;
};

class ProjectedPages final : public parquet::RowGroupReader::Contents {
 public:
  explicit ProjectedPages(std::shared_ptr<ProjectedInput> input)
      : input_(std::move(input)), group_(input_->metadata->RowGroup(0)) {}

  std::unique_ptr<parquet::PageReader> GetColumnPageReader(int i) override {
    if (i < 0 || i >= group_->num_columns())
      throw parquet::ParquetException("Invalid projected Parquet leaf");
    ParquetDecodeChunk chunk;
    std::memcpy(&chunk, input_->ranges->data() + size_t(i) * sizeof(chunk),
                sizeof(chunk));
    auto pages =
        OpenBoundedParquetPages(input_->file, chunk, input_->properties);
    if (input_->levels) return input_->levels->observe(i, std::move(pages));
    return pages;
  }
  const parquet::RowGroupMetaData *metadata() const override {
    return group_.get();
  }
  const parquet::ReaderProperties *properties() const override {
    return &input_->properties;
  }

 private:
  std::shared_ptr<ProjectedInput> input_;
  std::unique_ptr<parquet::RowGroupMetaData> group_;
};

class ProjectedSource final : public parquet::ParquetFileReader::Contents {
 public:
  explicit ProjectedSource(std::shared_ptr<ProjectedInput> input)
      : input_(std::move(input)) {}
  void Close() override {}
  std::shared_ptr<parquet::RowGroupReader> GetRowGroup(int i) override {
    if (i != 0) throw parquet::ParquetException("Invalid projected row group");
    return std::make_shared<parquet::RowGroupReader>(
        std::make_unique<ProjectedPages>(input_));
  }
  std::shared_ptr<Metadata> metadata() const override {
    return input_->metadata;
  }
  std::shared_ptr<parquet::PageIndexReader> GetPageIndexReader() override {
    return nullptr;
  }
  parquet::BloomFilterReader &GetBloomFilterReader() override {
    throw parquet::ParquetException(
        "Invalid bloom filter request on projected input");
  }

 private:
  std::shared_ptr<ProjectedInput> input_;
};

arrow::Result<std::shared_ptr<Metadata>> MakeProjectedMetadata(
    const parquet::SchemaDescriptor &schema,
    const std::vector<ParquetDecodeChunk> &chunks, int64_t rows,
    const std::shared_ptr<const arrow::KeyValueMetadata> &key_values) {
  parquet::WriterProperties::Builder properties;
  for (int i = 0; i < schema.num_columns(); ++i)
    properties.compression(schema.Column(i)->path(), chunks[i].codec);
  auto builder =
      parquet::FileMetaDataBuilder::Make(&schema, properties.build());
  auto *group = builder->AppendRowGroup();
  group->set_num_rows(rows);
  int64_t raw_bytes = 0, compressed_bytes = 0;
  for (const auto &chunk : chunks) {
    const auto data_offset =
        chunk.data_page_offset < 0 ? chunk.offset : chunk.data_page_offset;
    const bool has_dictionary = data_offset != chunk.offset;
    const auto uncompressed =
        chunk.uncompressed_size < 0 ? chunk.length : chunk.uncompressed_size;
    if (uncompressed > std::numeric_limits<int64_t>::max() - raw_bytes ||
        chunk.length > std::numeric_limits<int64_t>::max() - compressed_bytes)
      return arrow::Status::Invalid("Projected Parquet group size overflows");
    raw_bytes += uncompressed;
    compressed_bytes += chunk.length;
    group->NextColumnChunk()->Finish(
        chunk.num_values, has_dictionary ? chunk.offset : 0, 0, data_offset,
        chunk.length, uncompressed, has_dictionary, false, {}, {});
  }
  group->Finish(raw_bytes);
  return std::shared_ptr<Metadata>(builder->Finish(key_values));
}

// A consumer can keep an individual child or slice after releasing both its
// parent array and the reader. Each published ArrayData uses the already
// charged target field as its type owner. The synthetic IPC types and reader
// can then be released immediately. Data buffers are never copied here.
struct PublishedData {
  ailego::MemoryReservation buffer_handles;
  ailego::MemoryReservation child_handles;
  arrow::ArrayData data;
};

arrow::Result<std::shared_ptr<arrow::ArrayData>> PublishData(
    const arrow::ArrayData &input, const std::shared_ptr<arrow::DataType> &type,
    const std::shared_ptr<arrow::Field> &field_owner) {
  if (input.child_data.size() != static_cast<size_t>(type->num_fields()))
    return arrow::Status::Invalid("Projected Parquet child count differs");
  auto owner = std::allocate_shared<PublishedData>(
      ailego::BudgetedAllocator<PublishedData>{});
  auto &data = owner->data;
  data.type = std::shared_ptr<arrow::DataType>(field_owner, type.get());
  data.length = input.length;
  data.null_count = input.null_count.load();
  data.offset = input.offset;
  data.statistics = input.statistics;
  ailego::ReserveVectorCapacity(data.buffers, owner->buffer_handles,
                                input.buffers.size());
  data.buffers.assign(input.buffers.begin(), input.buffers.end());
  ailego::ReserveVectorCapacity(data.child_data, owner->child_handles,
                                input.child_data.size());
  for (int i = 0; i < type->num_fields(); ++i) {
    ARROW_ASSIGN_OR_RAISE(
        auto child,
        PublishData(*input.child_data[i], type->field(i)->type(), field_owner));
    data.child_data.push_back(std::move(child));
  }
  if (input.dictionary) {
    if (type->id() != arrow::Type::DICTIONARY)
      return arrow::Status::Invalid("Unexpected projected Parquet dictionary");
    const auto &dictionary = static_cast<const arrow::DictionaryType &>(*type);
    ARROW_ASSIGN_OR_RAISE(
        data.dictionary,
        PublishData(*input.dictionary, dictionary.value_type(), field_owner));
  }
  return std::shared_ptr<arrow::ArrayData>(std::move(owner), &data);
}

class ProjectedReader final : public ParquetColumnDecoder {
 public:
  ProjectedReader(std::shared_ptr<arrow::Field> field, arrow::MemoryPool *pool,
                  int64_t rows)
      : field_(std::move(field)), pool_(pool), remaining_(rows) {}

  void adopt_allowance(ailego::MemoryReservation memory) {
    allowance_ = std::move(memory);
  }
  size_t cursor_bytes() const override {
    return allowance_.bytes();
  }

  arrow::Status init(const std::shared_ptr<File> &file,
                     const parquet::SchemaDescriptor &schema,
                     const std::vector<ParquetDecodeChunk> &chunks,
                     arrow::MemoryPool *page_pool, bool use_embedded_field) {
    std::shared_ptr<const arrow::KeyValueMetadata> key_values;
    if (use_embedded_field) {
      PARQUET_ASSIGN_OR_THROW(auto field, ProjectedParquetReaderField(field_));
      PARQUET_ASSIGN_OR_THROW(key_values,
                              SerializeProjectedArrowSchema(field, pool_));
    }
    PARQUET_ASSIGN_OR_THROW(
        auto metadata,
        MakeProjectedMetadata(schema, chunks, remaining_, key_values));
    key_values.reset();
    PARQUET_ASSIGN_OR_THROW(
        auto ranges, arrow::AllocateBuffer(static_cast<int64_t>(chunks.size()) *
                                               sizeof(ParquetDecodeChunk),
                                           pool_));
    std::memcpy(ranges->mutable_data(), chunks.data(), ranges->size());
    PARQUET_ASSIGN_OR_THROW(levels_, ParquetSharedLevels::Make(schema, pool_));
    auto input = std::make_shared<ProjectedInput>(
        ProjectedInput{file, std::move(metadata), std::move(ranges),
                       parquet::ReaderProperties(page_pool), levels_});
    auto source = std::make_unique<parquet::ParquetFileReader>();
    source->Open(std::make_unique<ProjectedSource>(std::move(input)));
    parquet::ArrowReaderProperties properties(false);
    properties.set_pre_buffer(false);
    PARQUET_THROW_NOT_OK(parquet::arrow::FileReader::Make(
        pool_, std::move(source), properties, &reader_));
    PARQUET_THROW_NOT_OK(reader_->GetColumn(0, &column_));
    return arrow::Status::OK();
  }

  arrow::Result<std::shared_ptr<arrow::Array>> next_rows(
      int64_t max_rows) override {
    if (!failure_.ok()) return failure_;
    if (max_rows <= 0)
      return arrow::Status::Invalid("Non-positive Parquet batch size");
    if (!remaining_) return nullptr;
    const auto rows = std::min(max_rows, remaining_);
    auto result = read(rows);
    if (!result.ok())
      failure_ = result.status();
    else
      remaining_ -= rows;
    if (!remaining_ || !failure_.ok()) {
      column_.reset();
      reader_.reset();
      levels_.reset();
      field_.reset();
      allowance_.retain_at_most(0);
    }
    return result;
  }

 private:
  arrow::Result<std::shared_ptr<arrow::Array>> read(int64_t rows) try {
    std::shared_ptr<arrow::ChunkedArray> arrays;
    ARROW_RETURN_NOT_OK(column_->NextBatch(rows, &arrays));
    if (!arrays || arrays->length() != rows)
      return arrow::Status::Invalid("Incorrect projected Parquet row count");
    if (rows == remaining_) {
      std::shared_ptr<arrow::ChunkedArray> trailing;
      ARROW_RETURN_NOT_OK(column_->NextBatch(1, &trailing));
      if (trailing && trailing->length())
        return arrow::Status::Invalid(
            "Trailing rows in projected Parquet column");
      if (levels_) ARROW_RETURN_NOT_OK(levels_->finish());
    }
    auto array = arrays->chunk(0);
    if (arrays->num_chunks() > 1) {
      ARROW_ASSIGN_OR_RAISE(array, arrow::Concatenate(arrays->chunks(), pool_));
    }
    ARROW_ASSIGN_OR_RAISE(
        array, RestoreProjectedParquetArray(std::move(array), field_, pool_));
    ARROW_ASSIGN_OR_RAISE(auto data,
                          PublishData(*array->data(), field_->type(), field_));
    return arrow::MakeArray(std::move(data));
  } catch (const parquet::ParquetStatusException &e) {
    return e.status();
  } catch (const parquet::ParquetException &e) {
    return arrow::Status::IOError(e.what());
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Reading projected Parquet column");
  }

  ailego::MemoryReservation allowance_;
  std::shared_ptr<arrow::Field> field_;
  arrow::MemoryPool *pool_;
  int64_t remaining_;
  std::shared_ptr<ParquetSharedLevels> levels_;
  std::unique_ptr<parquet::arrow::FileReader> reader_;
  std::unique_ptr<parquet::arrow::ColumnReader> column_;
  arrow::Status failure_;
};
}  // namespace

arrow::Result<std::unique_ptr<ParquetColumnDecoder>> OpenProjectedParquetColumn(
    std::shared_ptr<File> file, std::shared_ptr<arrow::Field> field,
    const parquet::SchemaDescriptor &schema,
    const std::vector<ParquetDecodeChunk> &chunks, int64_t group_rows,
    arrow::MemoryPool *output_pool, arrow::MemoryPool *page_pool,
    size_t required_retained, bool use_embedded_field) try {
  if (!file || !field || !output_pool || !page_pool || group_rows < 0 ||
      !schema.group_node() || schema.group_node()->field_count() != 1 ||
      chunks.empty() ||
      chunks.size() != static_cast<size_t>(schema.num_columns()))
    return arrow::Status::Invalid("Invalid projected Parquet reader input");
  ARROW_ASSIGN_OR_RAISE(auto size, file->GetSize());
  for (int i = 0; i < schema.num_columns(); ++i)
    ARROW_RETURN_NOT_OK(
        ValidateParquetChunk(chunks[i], *schema.Column(i), size, group_rows));
  ARROW_ASSIGN_OR_RAISE(auto footprint, EstimateAdapter(schema, chunks));
  if (use_embedded_field) {
    ARROW_ASSIGN_OR_RAISE(auto ipc, EstimateProjectedArrowSchema(*field));
    if (ipc.peak_bytes > std::numeric_limits<size_t>::max() - footprint.peak ||
        ipc.retained_bytes >
            std::numeric_limits<size_t>::max() - footprint.retained)
      return arrow::Status::CapacityError(
                 "Projected Arrow schema allowance overflows")
          .WithDetail(ParquetLimitDetail());
    footprint.retained += ipc.retained_bytes;
    footprint.peak += ipc.peak_bytes;
  }
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (budget.capacity() &&
      footprint.peak > budget.native_allocation_limit(required_retained))
    return arrow::Status::CapacityError(
               "Projected Parquet reader exceeds native capacity")
        .WithDetail(ParquetLimitDetail());
  ailego::MemoryReservation allowance;
  std::unique_ptr<ProjectedReader> reader;
  allowance.add_for_allocation(footprint.peak, [&] {
    auto opened = std::make_unique<ProjectedReader>(std::move(field),
                                                    output_pool, group_rows);
    PARQUET_THROW_NOT_OK(
        opened->init(file, schema, chunks, page_pool, use_embedded_field));
    reader = std::move(opened);
  });
  allowance.retain_at_most(footprint.retained);
  reader->adopt_allowance(std::move(allowance));
  return std::unique_ptr<ParquetColumnDecoder>(std::move(reader));
} catch (const parquet::ParquetStatusException &e) {
  return e.status();
} catch (const parquet::ParquetException &e) {
  return arrow::Status::IOError(e.what());
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Opening projected Parquet reader");
}
}  // namespace zvec::detail
