// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/index/storage/bounded_parquet_file.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <numeric>
#include <string_view>
#include <arrow/array.h>
#include <arrow/buffer.h>
#include <arrow/io/api.h>
#include <parquet/metadata.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "db/common/parquet_read_status.h"
#include "db/index/storage/parquet_column_decode.h"
#include "db/index/storage/parquet_embedded_schema.h"
#include "db/index/storage/parquet_field_projection.h"
#include "db/index/storage/parquet_file_metadata.h"
#include "db/index/storage/parquet_memory_pool.h"
#include "db/index/storage/parquet_projected_reader.h"
#include "db/index/storage/parquet_read_admission.h"

namespace zvec::detail {
enum class ParquetWriterCompatibility : uint8_t {
  kStandard,
  kLegacyDictionary,
  kLegacyCompressedV2,
  kUnknownDictionary,
  kUnknownCompression,
  kUnknownBoth,
};

namespace {
using Directory = ParquetFooterDirectory;
template <typename T>
using ManagedVector = std::vector<T, ailego::BudgetedAllocator<T>>;

std::atomic<uint64_t> compact_fallbacks{0};

template <typename T>
struct ArrowVectorOwner {
  ailego::MemoryReservation memory;
  std::shared_ptr<T> value;
};

template <typename T>
std::shared_ptr<T> OwnVector(std::shared_ptr<T> object,
                             ailego::MemoryReservation memory) {
  auto *value = object.get();
  auto owner = std::allocate_shared<ArrowVectorOwner<T>>(
      ailego::BudgetedAllocator<ArrowVectorOwner<T>>{},
      ArrowVectorOwner<T>{std::move(memory), std::move(object)});
  return std::shared_ptr<T>(std::move(owner), value);
}

std::shared_ptr<arrow::Schema> MakeParquetSchema(
    arrow::FieldVector fields, ailego::MemoryReservation memory,
    std::shared_ptr<const arrow::KeyValueMetadata> metadata = nullptr) {
  return OwnVector(arrow::schema(std::move(fields), std::move(metadata)),
                   std::move(memory));
}

arrow::Status FinalProjectionStatus(const arrow::Status &status) {
  if (IsParquetProjectionOverCapacity(status))
    return arrow::Status::CapacityError(status.message())
        .WithDetail(ParquetLimitDetail());
  return status;
}

struct FileInput {
  arrow::io::RandomAccessFile &file;
  arrow::Status error;
  static bool Read(void *ctx, uint64_t offset, void *out, size_t n) {
    auto &input = *static_cast<FileInput *>(ctx);
    auto read = input.file.ReadAt(static_cast<int64_t>(offset),
                                  static_cast<int64_t>(n), out);
    if (!read.ok()) {
      input.error = read.status();
      return false;
    }
    if (static_cast<uint64_t>(*read) != n) {
      input.error = arrow::Status::IOError("Short read in Parquet footer");
      return false;
    }
    return true;
  }
  Directory::Input view(int64_t size) {
    return {this, static_cast<uint64_t>(size), Read};
  }
};

arrow::Status DirectoryStatus(Directory::Status s) {
  switch (s.code) {
    case Directory::Code::ok:
      return arrow::Status::OK();
    case Directory::Code::invalid:
      return arrow::Status::Invalid(s.message);
    case Directory::Code::unsupported:
      return arrow::Status::NotImplemented(s.message);
    case Directory::Code::too_large:
      return arrow::Status::CapacityError(s.message).WithDetail(
          ParquetLimitDetail());
    case Directory::Code::out_of_memory:
    case Directory::Code::busy:
      return arrow::Status::OutOfMemory(s.message);
    case Directory::Code::io:
      return arrow::Status::IOError(s.message);
  }
  return arrow::Status::UnknownError("Unknown Parquet directory error");
}

constexpr std::string_view kVersionMarker = " version ";
constexpr std::string_view kWhitespace = " \t\v\r\n\f";
constexpr std::string_view kParquetMr = "parquet-mr";
constexpr std::string_view kParquetCpp = "parquet-cpp";

std::string_view Trim(std::string_view text) {
  const auto first = text.find_first_not_of(kWhitespace);
  if (first == std::string_view::npos) return {};
  return text.substr(first, text.find_last_not_of(kWhitespace) - first + 1);
}

ParquetWriterCompatibility UnknownWriter(std::string_view name) {
  if (name == kParquetMr) return ParquetWriterCompatibility::kUnknownDictionary;
  if (name == kParquetCpp)
    return ParquetWriterCompatibility::kUnknownCompression;
  return ParquetWriterCompatibility::kStandard;
}

ParquetWriterCompatibility IncompleteWriterName(std::string_view text) {
  const auto name_start = text.find_first_not_of(kWhitespace);
  if (name_start == std::string_view::npos)
    return ParquetWriterCompatibility::kUnknownBoth;
  text.remove_prefix(name_start);
  const auto possible_writer = [text](std::string_view writer) {
    if (writer.compare(0, text.size(), text) == 0) return true;
    if (text.compare(0, writer.size(), writer) != 0) return false;
    const auto suffix = text.substr(writer.size());
    const auto first = suffix.find_first_not_of(kWhitespace);
    if (first == std::string_view::npos) return true;
    const auto marker = suffix.substr(first);
    return first != 0 && suffix[first - 1] == ' ' &&
           std::string_view("version ").compare(0, marker.size(), marker) == 0;
  };
  const bool mr = possible_writer(kParquetMr);
  const bool cpp = possible_writer(kParquetCpp);
  if (mr && cpp) return ParquetWriterCompatibility::kUnknownBoth;
  if (mr) return UnknownWriter(kParquetMr);
  if (cpp) return UnknownWriter(kParquetCpp);
  return ParquetWriterCompatibility::kStandard;
}

// Once the patch number has a delimiter, later bytes cannot change any of
// the numeric version fields used by Arrow's compatibility predicates.
size_t CompleteNumericVersion(std::string_view creator, size_t begin) {
  constexpr std::string_view kDigits = "0123456789";
  for (int component = 0; component < 3; ++component) {
    const auto end = creator.find_first_not_of(kDigits, begin);
    if (end == begin || end == std::string_view::npos)
      return std::string_view::npos;
    if (component == 2) return end;
    if (creator[end] != '.') return std::string_view::npos;
    begin = end + 1;
  }
  return std::string_view::npos;
}

arrow::Result<ParquetWriterCompatibility> ReadWriterCompatibility(
    FileInput &input, Directory::Range range) {
  if (range.length == 0) return ParquetWriterCompatibility::kStandard;
  std::array<char, 4096> buffer;
  const auto size = std::min<uint64_t>(range.length, buffer.size());
  if (!FileInput::Read(&input, range.offset, buffer.data(), size))
    return input.error;
  std::string_view creator(buffer.data(), size);
  const auto version_at = creator.find(kVersionMarker);
  if (range.length > size && version_at == std::string_view::npos)
    return IncompleteWriterName(creator);
  const auto name = Trim(creator.substr(0, version_at));
  if (name != kParquetMr && name != kParquetCpp)
    return ParquetWriterCompatibility::kStandard;

  // The version preceding a build name remains valid when the build name
  // extends outside our fixed inspection window.
  if (range.length > size) {
    const auto version_start = creator.find_first_not_of(
        kWhitespace, version_at + kVersionMarker.size());
    auto version_end = creator.find(" (", version_start);
    if (version_end == std::string_view::npos)
      version_end = CompleteNumericVersion(creator, version_start);
    if (version_end == std::string_view::npos) return UnknownWriter(name);
    creator = creator.substr(0, version_end);
  }
  ailego::MemoryReservation parsing;
  parsing.add(512 + 4 * creator.size());
  const parquet::ApplicationVersion version{std::string(creator)};
  if (version.VersionLt(
          parquet::ApplicationVersion::PARQUET_816_FIXED_VERSION()))
    return ParquetWriterCompatibility::kLegacyDictionary;
  if (version.VersionLt(
          parquet::ApplicationVersion::PARQUET_CPP_10353_FIXED_VERSION()))
    return ParquetWriterCompatibility::kLegacyCompressedV2;
  return ParquetWriterCompatibility::kStandard;
}

// Comparing a name never constructs a schema or allocates for an unrelated
// field.
arrow::Result<bool> Matches(FileInput &input, Directory::Range range,
                            const std::string &name) {
  if (range.length != name.size()) return false;
  std::array<char, 256> part;
  for (size_t at = 0; at < name.size();) {
    const size_t n = std::min(part.size(), name.size() - at);
    if (!FileInput::Read(&input, range.offset + at, part.data(), n))
      return input.error;
    if (std::memcmp(name.data() + at, part.data(), n)) return false;
    at += n;
  }
  return true;
}
arrow::Result<ParquetFieldProjection> ResolveField(
    FileInput &input, int64_t size, const Directory &dir,
    const std::shared_ptr<ParquetEmbeddedSchema> &embedded, int ordinal,
    size_t retained) {
  const int node = dir.top_level_node(ordinal);
  if (node < 0)
    return arrow::Status::Invalid("Invalid Parquet field index ", ordinal);
  auto inferred = ProjectParquetField(input.view(size), dir, node, retained);
  if (!input.error.ok()) return input.error;
  if (!inferred.ok())
    return inferred.status().WithMessage("Parquet field ", ordinal, ": ",
                                         inferred.status().message());
  if (embedded) {
    auto restored = embedded->apply(ordinal, inferred->field);
    if (!restored.ok())
      return restored.status().WithMessage("Parquet field ",
                                           inferred->field->name(), ": ",
                                           restored.status().message());
    if (restored->get() != inferred->field.get()) inferred->field_bytes = 0;
    inferred->field = std::move(*restored);
  }
  return inferred;
}
}  // namespace

arrow::Result<BoundedParquetFile::Ptr> BoundedParquetFile::Open(
    std::shared_ptr<arrow::io::RandomAccessFile> file, arrow::MemoryPool *pool,
    bool optional) try {
  if (!file || !pool)
    return arrow::Status::Invalid("Missing Parquet input or memory pool");
  auto result = Ptr(new BoundedParquetFile(std::move(file)));
  ARROW_ASSIGN_OR_RAISE(result->size_, result->file_->GetSize());
  if (result->size_ < 0)
    return arrow::Status::Invalid("Negative Parquet file size");
  auto reset = [&] {
    result->embedded_schema_.reset();
    result->directory_.reset();
  };
  ARROW_RETURN_NOT_OK(WithParquetAdmission(
      [&]() -> arrow::Status {
        FileInput input{*result->file_, {}};
        auto opened = result->directory_.open(input.view(result->size_));
        ARROW_RETURN_NOT_OK(input.error);
        ARROW_RETURN_NOT_OK(DirectoryStatus(opened));
        ARROW_ASSIGN_OR_RAISE(
            result->writer_,
            ReadWriterCompatibility(input, result->directory_.created_by()));
        if (result->directory_.arrow_schema_key().offset != 0) {
          const auto range = result->directory_.arrow_schema_value();
          if (!range.length) {
            return arrow::Status::Invalid(
                "Malformed embedded Arrow IPC schema");
          }
          ARROW_ASSIGN_OR_RAISE(
              auto buffer,
              arrow::AllocateBuffer(static_cast<int64_t>(range.length), pool));
          if (!FileInput::Read(&input, range.offset, buffer->mutable_data(),
                               static_cast<size_t>(range.length)))
            return input.error;
          ARROW_ASSIGN_OR_RAISE(
              result->embedded_schema_,
              ParquetEmbeddedSchema::Open(
                  std::shared_ptr<arrow::Buffer>(std::move(buffer)),
                  result->directory_.node(0).num_children, pool));
        }
        return arrow::Status::OK();
      },
      reset, optional));
  return result;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Opening Parquet file");
}

uint64_t BoundedParquetFile::compact_projection_fallbacks() {
  return compact_fallbacks.load(std::memory_order_relaxed);
}

int64_t BoundedParquetFile::row_group_offset(int group) const {
  return directory_.group(group).first_row;
}
int64_t BoundedParquetFile::estimate_column_bytes(int group, int column) const {
  int node = directory_.top_level_node(column);
  if (group < 0 || group >= num_row_groups() || node < 0) return -1;
  const auto &top = directory_.node(node);
  int64_t bytes = 0;
  for (int i = 0; i < top.leaf_count; ++i) {
    auto size =
        directory_.chunk(group, top.first_leaf + i).total_uncompressed_size;
    if (size > INT64_MAX - bytes) return INT64_MAX;
    bytes += size;
  }
  return bytes;
}

arrow::Result<BoundedParquetFile::Projection> BoundedParquetFile::project(
    const std::vector<std::string> &names) const try {
  Projection projected;
  ARROW_RETURN_NOT_OK(WithParquetAdmission(
      [&]() -> arrow::Status {
        FileInput input{*file_, {}};
        ailego::ReserveVectorCapacity(projected.columns,
                                      projected.column_memory, names.size());
        for (const auto &name : names) {
          const auto fingerprint = Directory::NameFingerprint(name);
          int ordinal = -1;
          for (int i = 0; i < directory_.node(0).num_children; ++i) {
            const auto &node = directory_.node(directory_.top_level_node(i));
            if (node.name_fingerprint && node.name_fingerprint != fingerprint)
              continue;
            ARROW_ASSIGN_OR_RAISE(bool matches,
                                  Matches(input, node.name, name));
            if (matches) {
              if (ordinal >= 0)
                return arrow::Status::Invalid("Ambiguous Parquet field ", name);
              ordinal = i;
            }
          }
          if (ordinal < 0)
            return arrow::Status::Invalid("Unknown Parquet field ", name);
          projected.columns.push_back(ordinal);
        }
        ARROW_ASSIGN_OR_RAISE(projected.schema,
                              resolve_schema(projected.columns, false));
        return arrow::Status::OK();
      },
      [&] { projected = {}; }));
  return projected;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Looking up Parquet fields");
}

arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>>
BoundedParquetFile::read_schema_metadata(bool full_schema) const {
  if (full_schema && embedded_schema_ &&
      embedded_schema_->has_matching_schema())
    return embedded_schema_->schema_metadata();

  if (!full_schema) {
    std::lock_guard lock(projected_metadata_mutex_);
    if (no_projected_metadata_) return nullptr;
    if (auto cached = projected_metadata_.lock()) return cached;
  }

  FileInput input{*file_, {}};
  auto metadata =
      ReadParquetFileMetadata(directory_, input.view(size_), !full_schema);
  if (!input.error.ok()) return input.error;
  if (!metadata.ok() || full_schema) return metadata;

  // File reads and allocation admission may wait. Only the lookup and
  // publication may hold the mutex.
  std::lock_guard lock(projected_metadata_mutex_);
  if (auto cached = projected_metadata_.lock()) return cached;
  if (*metadata)
    projected_metadata_ = *metadata;
  else
    no_projected_metadata_ = true;
  return metadata;
}

arrow::Result<std::shared_ptr<arrow::Schema>>
BoundedParquetFile::resolve_schema(const std::vector<int> &columns,
                                   bool full_schema,
                                   size_t *retained_field_bytes) const {
  FileInput input{*file_, {}};
  size_t retained = directory_.live_bytes();
  ailego::MemoryReservation field_memory;
  arrow::FieldVector fields;
  ailego::ReserveVectorCapacity(fields, field_memory, columns.size());
  for (auto ordinal : columns) {
    auto projected = ResolveField(input, size_, directory_, embedded_schema_,
                                  ordinal, retained);
    if (!projected.ok()) return FinalProjectionStatus(projected.status());
    // A replaced IPC overlay may share only part of the original field.
    // Count only leases whose lifetime is known to belong to this schema.
    retained += projected->field_bytes;
    fields.push_back(std::move(projected->field));
  }
  ARROW_ASSIGN_OR_RAISE(auto metadata, read_schema_metadata(full_schema));
  if (retained_field_bytes)
    *retained_field_bytes = retained - directory_.live_bytes();
  return MakeParquetSchema(std::move(fields), std::move(field_memory),
                           std::move(metadata));
}
arrow::Result<std::shared_ptr<arrow::Schema>> BoundedParquetFile::schema()
    const {
  std::shared_ptr<arrow::Schema> schema;
  ARROW_RETURN_NOT_OK(WithParquetAdmission(
      [&]() -> arrow::Status {
        ailego::MemoryReservation column_memory;
        std::vector<int> columns;
        ailego::ReserveVectorCapacity(columns, column_memory,
                                      directory_.node(0).num_children);
        columns.resize(directory_.node(0).num_children);
        std::iota(columns.begin(), columns.end(), 0);
        ARROW_ASSIGN_OR_RAISE(schema, resolve_schema(columns, true));
        return arrow::Status::OK();
      },
      [&] { schema.reset(); }));
  return schema;
}

class BoundedRowGroupReader final : public arrow::RecordBatchReader {
 public:
  BoundedRowGroupReader(std::shared_ptr<const BoundedParquetFile> file,
                        int group, arrow::MemoryPool *pool, bool optional)
      : file_(std::move(file)),
        group_(group),
        pool_(pool),
        optional_(optional),
        rows_(file_->row_group_rows(group)) {}
  arrow::Status init(const std::vector<int> &columns) {
    columns_.assign(columns.begin(), columns.end());
    int64_t row_bytes = 0;
    for (int column : columns) {
      const auto bytes = file_->estimate_column_bytes(group_, column);
      if (bytes < 0)
        return arrow::Status::Invalid("Invalid Parquet column ", column);
      if (rows_ > 0)
        row_bytes = std::min<int64_t>(
            kBatchBytes,
            row_bytes + std::min<int64_t>(kBatchBytes, bytes / rows_) + 1);
    }
    batch_rows_ = std::max<int64_t>(
        1,
        std::min<int64_t>(8192, kBatchBytes / std::max<int64_t>(1, row_bytes)));
    if (columns.size() < 2) return FinalProjectionStatus(prepare_plans());
    arrow::Status prepared;
    {
      ailego::MemoryLimitPool::ScopedNoAdmissionWait probe;
      prepared = prepare_plans();
    }
    if (prepared.ok()) return prepared;
    if (!IsParquetProjectionPressure(prepared))
      return FinalProjectionStatus(prepared);
    // Output fields remain live. Drop the physical schemas before building
    // the same output projection one column at a time.
    decltype(plans_){}.swap(plans_);
    compact_ = true;
    ARROW_ASSIGN_OR_RAISE(
        schema_, file_->resolve_schema(columns, false, &retained_field_bytes_));
    compact_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return arrow::Status::OK();
  }
  arrow::Status prepare_plans() {
    FileInput input{*file_->file_, {}};
    ailego::MemoryReservation field_memory;
    arrow::FieldVector fields;
    ailego::ReserveVectorCapacity(fields, field_memory, columns_.size());
    plans_.reserve(columns_.size());
    retained_field_bytes_ = 0;
    for (int column : columns_) {
      ARROW_ASSIGN_OR_RAISE(
          auto plan,
          ResolveField(input, file_->size_, file_->directory_,
                       file_->embedded_schema_, column,
                       file_->directory_.live_bytes() + retained_field_bytes_));
      retained_field_bytes_ += plan.field_bytes;
      fields.push_back(plan.field);
      plans_.push_back(std::move(plan));
    }
    ARROW_ASSIGN_OR_RAISE(auto metadata, file_->read_schema_metadata(
                                             /*full_schema=*/false));
    schema_ = MakeParquetSchema(std::move(fields), std::move(field_memory),
                                std::move(metadata));
    return arrow::Status::OK();
  }
  std::shared_ptr<arrow::Schema> schema() const override {
    return schema_;
  }
  arrow::Status Close() override {
    release_group();
    return arrow::Status::OK();
  }
  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *out) override
      try {
    out->reset();
    if (!failure_.ok()) return failure_;
    if (!file_) return arrow::Status::OK();
    if (delivered_ == rows_) return Close();
    auto discard = [&] {
      out->reset();
      decltype(decoders_){}.swap(decoders_);
      decltype(plans_){}.swap(plans_);
      compact_ = true;
    };
    auto status = WithParquetAdmission(
        [&] {
          auto read = read_batch(out);
          if (!optional_ && batch_rows_ > 1 &&
              !IsParquetProjectionPressure(read) &&
              CanSplitParquetBatch(read)) {
            discard();
            batch_rows_ = 1;
            read = read_batch(out);
          }
          return FinalProjectionStatus(ParquetRowReadStatus(read));
        },
        discard, optional_);
    if (!status.ok()) {
      out->reset();
      release_group();
      failure_ = status;
      return status;
    }
    delivered_ += (*out)->num_rows();
    if (delivered_ == rows_) release_group();
    return arrow::Status::OK();
  } catch (const std::bad_alloc &) {
    out->reset();
    release_group();
    failure_ = arrow::Status::OutOfMemory("Allocating Parquet batch");
    return failure_;
  }

 private:
  void release_group() {
    decltype(decoders_){}.swap(decoders_);
    decltype(plans_){}.swap(plans_);
    decltype(columns_){}.swap(columns_);
    file_.reset();
  }

  arrow::Result<std::unique_ptr<ParquetColumnDecoder>> open_column(
      const ParquetFieldProjection &plan, size_t required_retained) {
    ailego::MemoryReservation chunk_memory;
    std::vector<ParquetDecodeChunk> chunks;
    ailego::ReserveVectorCapacity(chunks, chunk_memory,
                                  plan.descriptor->num_columns());
    for (int i = 0; i < plan.descriptor->num_columns(); ++i) {
      const auto &c = file_->directory_.chunk(group_, plan.first_leaf + i);
      ARROW_ASSIGN_OR_RAISE(auto codec, ParquetChunkCompression(c.codec));
      const bool has_dictionary = c.dictionary_page_offset >= 4;
      const auto writer = file_->writer_;
      const bool unknown_dictionary_version =
          writer == ParquetWriterCompatibility::kUnknownDictionary ||
          writer == ParquetWriterCompatibility::kUnknownBoth;
      const bool unknown_compression_version =
          codec != parquet::Compression::UNCOMPRESSED &&
          (writer == ParquetWriterCompatibility::kUnknownCompression ||
           writer == ParquetWriterCompatibility::kUnknownBoth);
      const auto offset =
          has_dictionary ? c.dictionary_page_offset : c.data_page_offset;
      int64_t tail = 0;
      if (unknown_dictionary_version ||
          writer == ParquetWriterCompatibility::kLegacyDictionary) {
        // PARQUET-816 omitted bytes from some older column sizes, including
        // chunks without a recorded dictionary offset.
        constexpr int64_t kMaxDictionaryHeader = 100;
        const auto end = static_cast<int64_t>(file_->directory_.footer_start());
        tail = std::min(kMaxDictionaryHeader,
                        end - offset - c.total_compressed_size);
      }
      const auto always_compressed =
          writer == ParquetWriterCompatibility::kLegacyCompressedV2;
      chunks.push_back({offset, c.total_compressed_size, c.num_values, codec,
                        always_compressed, tail, unknown_dictionary_version,
                        unknown_compression_version, c.data_page_offset,
                        c.total_uncompressed_size});
    }
    if (chunks.size() == 1) {
      auto simple = ParquetColumnDecoder::Open(
          file_->file_, plan.field, *plan.descriptor->Column(0), chunks.front(),
          rows_, pool_, ParquetPagePool(pool_), required_retained);
      if (simple.ok() || !simple.status().IsNotImplemented()) return simple;
    }
    // ResolveField keeps field_bytes only when apply returned the original
    // inferred field. A compact descriptor no longer carries that proof.
    const bool needs_embedded = plan.field_bytes == 0 &&
                                file_->embedded_schema_ &&
                                file_->embedded_schema_->has_matching_schema();
    return OpenProjectedParquetColumn(
        file_->file_, plan.field, *plan.descriptor, chunks, rows_, pool_,
        ParquetPagePool(pool_), required_retained, needs_embedded);
  }
  arrow::Status read_batch(std::shared_ptr<arrow::RecordBatch> *out) {
    if (decoders_.empty()) {
      FileInput input{*file_->file_, {}};
      size_t required_retained =
          file_->directory_.live_bytes() + retained_field_bytes_;
      for (size_t i = 0; i < columns_.size(); ++i) {
        auto create =
            [&]() -> arrow::Result<std::unique_ptr<ParquetColumnDecoder>> {
          if (!compact_) return open_column(plans_[i], required_retained);
          const auto node = file_->directory_.top_level_node(columns_[i]);
          ARROW_ASSIGN_OR_RAISE(
              auto plan, ProjectParquetDescriptor(input.view(file_->size_),
                                                  file_->directory_, node,
                                                  required_retained));
          plan.field = schema_->field(static_cast<int>(i));
          return open_column(plan, required_retained);
        };
        auto opened = create();
        if (!opened.ok())
          return opened.status().WithMessage(
              "Parquet field ", schema_->field(static_cast<int>(i))->name(),
              ": ", opened.status().message());
        auto cursor = std::move(*opened);
        for (int64_t skip = delivered_; skip;) {
          ARROW_ASSIGN_OR_RAISE(auto batch,
                                cursor->next_rows(std::min(skip, batch_rows_)));
          if (!batch || !batch->length() || batch->length() > skip)
            return arrow::Status::Invalid(
                "Unexpected end of Parquet row group");
          skip -= batch->length();
        }
        required_retained += cursor->cursor_bytes();
        decoders_.push_back(std::move(cursor));
      }
      // Each cursor now owns its single-field schema and row position. A fresh
      // decode attempt reconstructs projections on demand.
      decltype(plans_){}.swap(plans_);
      compact_ = true;
    }
    const auto count = std::min(batch_rows_, rows_ - delivered_);
    ailego::MemoryReservation array_memory;
    arrow::ArrayVector arrays;
    ailego::ReserveVectorCapacity(arrays, array_memory, columns_.size());
    for (size_t i = 0; i < decoders_.size(); ++i) {
      auto read = decoders_[i]->next_rows(count);
      if (!read.ok())
        return read.status().WithMessage(
            "Parquet field ", schema_->field(static_cast<int>(i))->name(), ": ",
            read.status().message());
      if (!*read || (*read)->length() != count)
        return arrow::Status::Invalid(
            "Row count mismatch in Parquet field ",
            schema_->field(static_cast<int>(i))->name());
      arrays.push_back(std::move(*read));
    }
    *out =
        OwnVector(arrow::RecordBatch::Make(schema_, count, std::move(arrays)),
                  std::move(array_memory));
    return arrow::Status::OK();
  }
  static constexpr int64_t kBatchBytes = 512 * 1024;
  std::shared_ptr<const BoundedParquetFile> file_;
  int group_;
  arrow::MemoryPool *pool_;
  bool optional_;
  int64_t rows_, delivered_ = 0, batch_rows_ = 1;
  std::shared_ptr<arrow::Schema> schema_;
  bool compact_ = false;
  size_t retained_field_bytes_ = 0;
  ManagedVector<int> columns_;
  ManagedVector<ParquetFieldProjection> plans_;
  ManagedVector<std::unique_ptr<ParquetColumnDecoder>> decoders_;
  arrow::Status failure_;
};

namespace {
// If another reader owns the recovery turn, reject an impossible projection
// before it joins the FIFO. Inspect only the resident footer directory.
arrow::Status CheckQueuedProjection(const Directory &directory,
                                    const std::vector<int> &columns,
                                    bool has_embedded_schema) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (!budget.capacity()) return arrow::Status::OK();
  size_t retained = directory.live_bytes();
  for (int ordinal : columns) {
    const auto node = directory.top_level_node(ordinal);
    const auto estimate = EstimateParquetFieldProjection(directory, node);
    if (!estimate.ok()) return FinalProjectionStatus(estimate.status());
    if (estimate->peak_bytes > budget.native_allocation_limit(retained)) {
      return arrow::Status::CapacityError("Parquet field ", ordinal,
                                          " exceeds projection memory limit")
          .WithDetail(ParquetLimitDetail());
    }
    // An IPC overlay can replace an inferred field and release its lease.
    if (!has_embedded_schema) retained += estimate->field_bytes;
  }
  return arrow::Status::OK();
}
}  // namespace

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>
BoundedParquetFile::open_row_group(int group, const std::vector<int> &columns,
                                   arrow::MemoryPool *pool, bool optional) const
    try {
  if (!pool || group < 0 || group >= num_row_groups())
    return arrow::Status::Invalid("Invalid Parquet group or pool");
  std::shared_ptr<BoundedRowGroupReader> reader;
  ARROW_RETURN_NOT_OK(WithParquetAdmission(
      [&]() -> arrow::Status {
        reader = std::allocate_shared<BoundedRowGroupReader>(
            ailego::BudgetedAllocator<BoundedRowGroupReader>{},
            shared_from_this(), group, pool, optional);
        return reader->init(columns);
      },
      [&] { reader.reset(); }, optional,
      [&] {
        return CheckQueuedProjection(directory_, columns,
                                     embedded_schema_ != nullptr);
      }));
  return reader;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Preparing Parquet row group");
}
}  // namespace zvec::detail
