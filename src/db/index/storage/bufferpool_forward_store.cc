// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "bufferpool_forward_store.h"
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <type_traits>
#include <arrow/acero/exec_plan.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/api.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <parquet/arrow/reader.h>
#include <parquet/column_reader.h>
#include <parquet/exception.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/doc.h>
#include "db/common/parquet_read_mode.h"
#include "db/common/query_result_memory.h"
#include "db/index/storage/budgeted_parquet_batch_reader.h"
#include "db/index/storage/store_helper.h"
#include "fetch_memory.h"
#include "lazy_record_batch_reader.h"
#include "parquet_buffer_pool.h"
#include "parquet_memory_pool.h"
#include "parquet_metadata_budget.h"
#include "request_scratch.h"
#include "selected_rows_plan.h"


namespace zvec {
namespace {

bool CacheHasHeadroom(const parquet::FileMetaData &metadata, int row_group,
                      int column) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  // Optional cache preparation must leave room for the decoder and growth.
  // Encoded sizes are only a hint (dictionaries can expand); every allocation
  // still goes through normal admission, with streaming on an OOM refusal.
  constexpr size_t kDecodeHeadroom = 2 * 1024 * 1024;
  const size_t available = budget.prefetch_available();
  if (available <= kDecodeHeadroom) return false;
  size_t remaining = (available - kDecodeHeadroom) / 2;
  const auto group = metadata.RowGroup(row_group);
  const auto rows = group->num_rows();
  if (rows < 0 || static_cast<uint64_t>(rows) > remaining / sizeof(int64_t))
    return false;
  remaining -= static_cast<size_t>(rows) * sizeof(int64_t);
  const auto *schema = metadata.schema();
  const auto *root = schema->group_node()->field(column).get();
  bool found = false;
  for (int leaf = 0; leaf < group->num_columns(); ++leaf) {
    if (schema->GetColumnRoot(leaf) != root) continue;
    found = true;
    const auto bytes = group->ColumnChunk(leaf)->total_uncompressed_size();
    if (bytes < 0 || static_cast<uint64_t>(bytes) > remaining) return false;
    remaining -= static_cast<size_t>(bytes);
  }
  return found;
}

// A cache miss can be served without reserving an entire decoded column.
arrow::Result<ParquetBufferContextHandle> AcquireReadColumn(
    const ParquetBufferID &id, const parquet::FileMetaData &metadata,
    bool load_cold = true) try {
  auto &cache = ParquetBufferPool::get_instance();
  auto resident = cache.try_acquire_buffer(id);
  if (resident.borrowed_data()) return resident;
  if (!load_cold || !CacheHasHeadroom(metadata, id.row_group, id.column))
    return ParquetBufferContextHandle{};
  // A complete cached column is optional. Leave capacity waits to the
  // reader that actually needs the data if this load has to stream instead.
  ailego::MemoryLimitPool::ScopedNoAdmissionWait cache_attempt;
  auto loaded = cache.acquire_buffer_checked(id);
  if (loaded.status().IsOutOfMemory()) return ParquetBufferContextHandle{};
  return loaded;
} catch (const std::bad_alloc &) {
  return ParquetBufferContextHandle{};
}

}  // namespace

ParquetRecordBatchReader::ParquetRecordBatchReader(
    std::unique_ptr<parquet::arrow::FileReader> &reader,
    const std::vector<std::string> &columns,
    std::shared_ptr<arrow::Schema> schema, const std::string &file_path,
    bool with_cache, bool stream_uncached,
    std::shared_ptr<arrow::MemoryPool> memory_pool, ParquetBufferID metadata_id)
    : memory_pool_(std::move(memory_pool)),
      reader_(std::move(reader)),
      schema_(std::move(schema)),
      columns_(columns),
      file_path_(file_path),
      with_cache_(with_cache),
      stream_uncached_(stream_uncached) {
  project_columns();

  auto parquet_metadata = reader_->parquet_reader()->metadata();
  metadata_id_ = metadata_id.filename().empty()
                     ? ParquetBufferID(file_path_, 0, 0)
                     : std::move(metadata_id);
  metadata_id_.metadata = parquet_metadata;
  total_rows_ = parquet_metadata->num_rows();
  num_row_groups_ = parquet_metadata->num_row_groups();
  int64_t offset = 0;
  for (int64_t rg = 0; rg < num_row_groups_; ++rg) {
    auto row_group_metadata = parquet_metadata->RowGroup(rg);
    int64_t num_rows_in_group = row_group_metadata->num_rows();
    row_group_row_nums_.push_back(num_rows_in_group);
    row_group_offsets_.push_back(offset);
    offset += num_rows_in_group;
  }
}

ParquetRecordBatchReader::ParquetRecordBatchReader(
    const std::vector<std::string> &columns,
    std::shared_ptr<arrow::Schema> schema, const std::string &file_path,
    std::shared_ptr<arrow::MemoryPool> memory_pool,
    std::shared_ptr<arrow::io::RandomAccessFile> input,
    std::shared_ptr<parquet::FileMetaData> metadata,
    ParquetBufferID metadata_id, const std::vector<int64_t> &row_group_rows)
    : memory_pool_(std::move(memory_pool)),
      input_(std::move(input)),
      metadata_(std::move(metadata)),
      schema_(std::move(schema)),
      columns_(columns),
      file_path_(file_path),
      metadata_id_(std::move(metadata_id)),
      num_row_groups_(row_group_rows.size()),
      row_group_row_nums_(row_group_rows),
      with_cache_(true),
      stream_uncached_(true) {
  project_columns();
}

void ParquetRecordBatchReader::project_columns() {
  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (const auto &col : columns_) {
    int index = schema_->GetFieldIndex(col);
    if (index != -1) {
      fields.push_back(schema_->field(index));
      col_indices_.push_back(index);
    }
  }
  projected_schema_ = arrow::schema(fields);
}

arrow::Status ParquetRecordBatchReader::ensure_reader() {
  if (reader_) return arrow::Status::OK();
  parquet::ReaderProperties properties(
      detail::ParquetPagePool(memory_pool_.get()));
  properties.enable_buffered_stream();
  properties.set_buffer_size(64 * 1024);
  auto parquet_reader =
      parquet::ParquetFileReader::Open(input_, properties, metadata_);
  auto arrow_properties = detail::BudgetedParquetArrowProperties();
  arrow_properties.set_batch_size(8192);
  return parquet::arrow::FileReader::Make(memory_pool_.get(),
                                          std::move(parquet_reader),
                                          arrow_properties, &reader_);
}

ParquetRecordBatchReader::~ParquetRecordBatchReader() = default;

arrow::Status ParquetRecordBatchReader::ReadNext(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  return read_next(batch, false).status();
}

arrow::Result<bool> ParquetRecordBatchReader::ReadNextResident(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  return read_next(batch, true);
}

arrow::Result<bool> ParquetRecordBatchReader::read_next(
    std::shared_ptr<arrow::RecordBatch> *batch, bool resident_only) try {
  *batch = nullptr;
  while (true) {
    if (cached_batches_) {
      ARROW_RETURN_NOT_OK(cached_batches_->ReadNext(batch));
      if (*batch) {
        if ((*batch)->num_rows() != 0) return true;
        continue;
      }
      cached_batches_.reset();
    }
    if (current_row_group_ >= num_row_groups_) {
      return true;
    }

    if (!with_cache_) {
      if (resident_only) return false;
      ARROW_RETURN_NOT_OK(stream_uncached_ ? read_next_uncached(batch)
                                           : read_row_group(batch));
      return true;
    }

    int64_t rg_id = current_row_group_;
    int64_t num_rows_in_rg = row_group_row_nums_[rg_id];

    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns(
        col_indices_.size());
    for (size_t col_idx = 0; col_idx < col_indices_.size(); ++col_idx) {
      // Reuse resident decoded columns, and admit cold columns only with
      // spare budget. Tight budgets retain the bounded streaming path.
      std::shared_ptr<arrow::ChunkedArray> col_chunked_array;
      try {
        auto buffer_id = metadata_id_;
        buffer_id.column = col_indices_[col_idx];
        buffer_id.row_group = rg_id;
        auto &cache = ParquetBufferPool::get_instance();
        if (resident_only) {
          col_chunked_array = cache.try_acquire_buffer(buffer_id).data();
        } else if (memory_pool_) {
          const auto metadata =
              metadata_ ? metadata_ : reader_->parquet_reader()->metadata();
          ARROW_ASSIGN_OR_RAISE(auto handle,
                                AcquireReadColumn(buffer_id, *metadata));
          col_chunked_array = handle.data();
        } else {
          col_chunked_array = cache.acquire_buffer(buffer_id).data();
        }
      } catch (const std::bad_alloc &) {
        // Cache keys and escaped-view metadata also require admission.
        // A refusal follows the same bounded streaming path as a cold miss.
      }
      if (!col_chunked_array) {
        // Do not advance the row group or switch to streaming on an optional
        // cache-only miss. Normal ReadNext may admit or stream it later.
        if (resident_only) return false;
        // Cache residency is optional. Drop partial columns before reading
        // the same row group in bounded batches, without publishing any rows
        // twice or passing null columns to Arrow. Stay uncached for this scan
        // to avoid repeatedly decoding columns that cannot fit in the pool.
        columns.clear();
        with_cache_ = false;
        stream_uncached_ = true;
        ARROW_RETURN_NOT_OK(read_next_uncached(batch));
        return true;
      }
      columns[col_idx] = std::move(col_chunked_array);
    }

    // Slice existing chunks and retain their cache pins; concatenation made
    // a second, unbudgeted copy of every decoded row-group column.
    auto table = arrow::Table::Make(projected_schema_, std::move(columns),
                                    num_rows_in_rg);
    // Wide cached row groups benefit from source/filter overlap. Preserve
    // the existing narrow-scan and bounded cold-decoder batch sizes.
    // This is a conservative batch-size heuristic, not a quota measurement.
    // Count at most the threshold without allocating a buffer-deduplication
    // set outside the managed memory pool.
    const auto buffer_bytes = [](const auto &self, const arrow::ArrayData &data,
                                 int64_t limit) -> int64_t {
      int64_t bytes = 0;
      for (const auto &buffer : data.buffers) {
        if (buffer) bytes += std::min(buffer->size(), limit - bytes);
      }
      for (const auto &child : data.child_data) {
        bytes += self(self, *child, limit - bytes);
      }
      if (data.dictionary) bytes += self(self, *data.dictionary, limit - bytes);
      return bytes;
    };
    constexpr int64_t kWideBatchBytes = 4 * 1024 * 1024;
    int64_t bytes = 0;
    for (const auto &column : table->columns()) {
      for (const auto &chunk : column->chunks()) {
        bytes +=
            buffer_bytes(buffer_bytes, *chunk->data(), kWideBatchBytes - bytes);
      }
    }
    const bool wide = bytes >= kWideBatchBytes;
    cached_batches_ =
        std::make_unique<arrow::TableBatchReader>(std::move(table));
    cached_batches_->set_chunksize(wide ? 4096 : 8192);
    current_row_group_++;
  }
} catch (const std::bad_alloc &) {
  *batch = nullptr;
  return arrow::Status::OutOfMemory("Parquet scan metadata budget exhausted");
}

arrow::Status ParquetRecordBatchReader::read_row_group(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  std::shared_ptr<arrow::Table> table;
  ARROW_RETURN_NOT_OK(reader_->RowGroup(static_cast<int>(current_row_group_))
                          ->ReadTable(col_indices_, &table));
  std::vector<std::shared_ptr<arrow::Array>> chunks(col_indices_.size());
  for (size_t i = 0; i < chunks.size(); ++i) {
    ARROW_ASSIGN_OR_RAISE(chunks[i],
                          arrow::Concatenate(table->column(i)->chunks(),
                                             arrow::default_memory_pool()));
  }
  *batch = arrow::RecordBatch::Make(
      projected_schema_, row_group_row_nums_[current_row_group_], chunks);
  ++current_row_group_;
  return arrow::Status::OK();
}

arrow::Status ParquetRecordBatchReader::read_next_uncached(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  ARROW_RETURN_NOT_OK(ensure_reader());
  while (current_row_group_ < num_row_groups_) {
    if (!row_group_reader_) {
      const auto metadata = reader_->parquet_reader()->metadata();
      const auto leaves = detail::ParquetLeafColumns(*metadata, col_indices_);
      const auto group = static_cast<int>(current_row_group_);
      if (memory_pool_) {
        ARROW_ASSIGN_OR_RAISE(
            row_group_reader_,
            detail::BudgetedParquetBatchReader::Make(
                *reader_, group, leaves,
                detail::ParquetDecodeBatchRows(*metadata, group, leaves)));
      } else {
        ARROW_ASSIGN_OR_RAISE(row_group_reader_,
                              reader_->GetRecordBatchReader({group}, leaves));
      }
    }
    std::shared_ptr<arrow::RecordBatch> next;
    ARROW_RETURN_NOT_OK(row_group_reader_->ReadNext(&next));
    if (next) {
      // Arrow deduplicates projected Parquet columns. Preserve the caller's
      // order and duplicates, matching cached reads, without copying data.
      std::vector<std::shared_ptr<arrow::Array>> columns;
      columns.reserve(projected_schema_->num_fields());
      for (const auto &field : projected_schema_->fields()) {
        auto column = next->GetColumnByName(field->name());
        if (!column) {
          return arrow::Status::Invalid("Missing scanned column: ",
                                        field->name());
        }
        columns.push_back(std::move(column));
      }
      *batch = arrow::RecordBatch::Make(projected_schema_, next->num_rows(),
                                        std::move(columns));
      return arrow::Status::OK();
    }
    row_group_reader_.reset();
    ++current_row_group_;
  }
  return arrow::Status::OK();
}

namespace {

template <typename ArrayType, typename ScalarType>
std::shared_ptr<arrow::Scalar> ReadOwnedScalar(const arrow::Array &array,
                                               int64_t row) {
  const auto &values = static_cast<const ArrayType &>(array);
  if (values.IsNull(row)) return arrow::MakeNullScalar(values.type());
  if constexpr (std::is_same_v<ArrayType, arrow::StringArray> ||
                std::is_same_v<ArrayType, arrow::BinaryArray>) {
    // Own the selected bytes, so returning a scalar cannot keep an entire
    // cached column alive after the buffer handle is released.
    auto allocated = arrow::AllocateBuffer(
        values.value_length(row), detail::GetParquetMemoryPool().get());
    if (!allocated.ok()) {
      detail::ThrowParquetReadError(allocated.status());
      return nullptr;
    }
    std::shared_ptr<arrow::Buffer> buffer = std::move(*allocated);
    const auto bytes = values.GetView(row);
    if (!bytes.empty()) {
      std::memcpy(buffer->mutable_data(), bytes.data(), bytes.size());
    }
    return std::make_shared<ScalarType>(std::move(buffer));
  } else {
    return std::make_shared<ScalarType>(values.Value(row));
  }
}

std::shared_ptr<arrow::Scalar> ReadOwnedScalar(const arrow::Array &array,
                                               int64_t row) {
  switch (array.type_id()) {
    case arrow::Type::BOOL:
      return ReadOwnedScalar<arrow::BooleanArray, arrow::BooleanScalar>(array,
                                                                        row);
    case arrow::Type::INT32:
      return ReadOwnedScalar<arrow::Int32Array, arrow::Int32Scalar>(array, row);
    case arrow::Type::INT64:
      return ReadOwnedScalar<arrow::Int64Array, arrow::Int64Scalar>(array, row);
    case arrow::Type::UINT32:
      return ReadOwnedScalar<arrow::UInt32Array, arrow::UInt32Scalar>(array,
                                                                      row);
    case arrow::Type::UINT64:
      return ReadOwnedScalar<arrow::UInt64Array, arrow::UInt64Scalar>(array,
                                                                      row);
    case arrow::Type::FLOAT:
      return ReadOwnedScalar<arrow::FloatArray, arrow::FloatScalar>(array, row);
    case arrow::Type::DOUBLE:
      return ReadOwnedScalar<arrow::DoubleArray, arrow::DoubleScalar>(array,
                                                                      row);
    case arrow::Type::STRING:
      return ReadOwnedScalar<arrow::StringArray, arrow::StringScalar>(array,
                                                                      row);
    case arrow::Type::BINARY:
      return ReadOwnedScalar<arrow::BinaryArray, arrow::BinaryScalar>(array,
                                                                      row);
    default:
      return nullptr;
  }
}

using SelectedRows = detail::SelectedRowsPlan::Rows;

template <typename ArrayType>
void ReadDocField(const arrow::Array &array, int64_t row,
                  const std::string &name, Doc &doc) {
  const auto &values = static_cast<const ArrayType &>(array);
  if constexpr (std::is_same_v<ArrayType, arrow::StringArray> ||
                std::is_same_v<ArrayType, arrow::BinaryArray>) {
    doc.set(name, std::string(values.GetView(row)));
  } else {
    doc.set(name, values.Value(row));
  }
}

bool SupportsDirectDocValues(arrow::Type::type type) {
  switch (type) {
    case arrow::Type::BOOL:
    case arrow::Type::INT32:
    case arrow::Type::INT64:
    case arrow::Type::UINT32:
    case arrow::Type::UINT64:
    case arrow::Type::FLOAT:
    case arrow::Type::DOUBLE:
    case arrow::Type::STRING:
    case arrow::Type::BINARY:
      return true;
    default:
      return false;
  }
}

template <typename ArrayType, typename ValueType>
void ReadListDocField(const arrow::Array &child, int64_t offset, int64_t length,
                      const std::string &name, Doc &doc) {
  const auto &values = static_cast<const ArrayType &>(child);
  std::vector<ValueType> owned;
  owned.reserve(length);
  for (int64_t i = offset; i < offset + length; ++i) {
    if constexpr (std::is_same_v<ArrayType, arrow::StringArray> ||
                  std::is_same_v<ArrayType, arrow::BinaryArray>) {
      owned.emplace_back(values.GetView(i));
    } else {
      owned.emplace_back(values.Value(i));
    }
  }
  doc.set(name, std::move(owned));
}

bool ReadListDocField(const arrow::ListArray &array, int64_t row,
                      const std::string &name, Doc &doc) {
  const auto &child = *array.values();
  const int64_t offset = array.value_offset(row);
  const int64_t length = array.value_length(row);
  // zvec array fields do not support null elements. Keep Arrow's existing
  // scalar fallback for externally supplied lists that contain them.
  if (child.null_count() != 0) {
    for (int64_t i = offset; i < offset + length; ++i) {
      if (child.IsNull(i)) return false;
    }
  }
  // Copy directly from the selected child range while the column is pinned.
  // In particular, do not allocate a sliced Arrow array or ListScalar.
  switch (child.type_id()) {
    case arrow::Type::BOOL:
      ReadListDocField<arrow::BooleanArray, bool>(child, offset, length, name,
                                                  doc);
      break;
    case arrow::Type::INT32:
      ReadListDocField<arrow::Int32Array, int32_t>(child, offset, length, name,
                                                   doc);
      break;
    case arrow::Type::INT64:
      ReadListDocField<arrow::Int64Array, int64_t>(child, offset, length, name,
                                                   doc);
      break;
    case arrow::Type::UINT32:
      ReadListDocField<arrow::UInt32Array, uint32_t>(child, offset, length,
                                                     name, doc);
      break;
    case arrow::Type::UINT64:
      ReadListDocField<arrow::UInt64Array, uint64_t>(child, offset, length,
                                                     name, doc);
      break;
    case arrow::Type::FLOAT:
      ReadListDocField<arrow::FloatArray, float>(child, offset, length, name,
                                                 doc);
      break;
    case arrow::Type::DOUBLE:
      ReadListDocField<arrow::DoubleArray, double>(child, offset, length, name,
                                                   doc);
      break;
    case arrow::Type::STRING:
      ReadListDocField<arrow::StringArray, std::string>(child, offset, length,
                                                        name, doc);
      break;
    case arrow::Type::BINARY:
      ReadListDocField<arrow::BinaryArray, std::string>(child, offset, length,
                                                        name, doc);
      break;
    default:
      return false;
  }
  return true;
}

// The result owns both slices. Source chunks need to stay pinned only during
// these two passes, including when the same row is selected more than once.
arrow::Result<std::shared_ptr<arrow::Array>> GatherNonNullStrings(
    const arrow::ChunkedArray &column, detail::SelectedRowsPlan &plan,
    arrow::MemoryPool *pool) {
  ARROW_RETURN_NOT_OK(plan.prepare(column));
  int64_t data_bytes = 0;
  ARROW_RETURN_NOT_OK(plan.visit<arrow::StringArray>(
      column, [&](const arrow::StringArray &values, int64_t row, int) {
        data_bytes += values.value_length(row);
        if (data_bytes > std::numeric_limits<int32_t>::max())
          return arrow::Status::CapacityError("Selected strings are too large");
        return arrow::Status::OK();
      }));
  const int64_t count = static_cast<int64_t>(plan.size());
  const int64_t offset_bytes = (count + 1) * sizeof(int32_t);
  const int64_t data_start = (offset_bytes + 63) & ~int64_t{63};
  ARROW_ASSIGN_OR_RAISE(auto allocation,
                        arrow::AllocateBuffer(data_start + data_bytes, pool));
  std::shared_ptr<arrow::Buffer> backing = std::move(allocation);
  auto *offsets = reinterpret_cast<int32_t *>(backing->mutable_data());
  auto *bytes = backing->mutable_data() + data_start;
  std::memset(backing->mutable_data() + offset_bytes, 0,
              data_start - offset_bytes);
  int32_t offset = 0;
  *offsets++ = 0;
  ARROW_RETURN_NOT_OK(plan.visit<arrow::StringArray>(
      column, [&](const arrow::StringArray &values, int64_t row, int) {
        const auto value = values.GetView(row);
        if (!value.empty())
          std::memcpy(bytes + offset, value.data(), value.size());
        offset += static_cast<int32_t>(value.size());
        *offsets++ = offset;
        return arrow::Status::OK();
      }));
  return std::make_shared<arrow::StringArray>(
      count, arrow::SliceBuffer(backing, 0, offset_bytes),
      arrow::SliceBuffer(backing, data_start, data_bytes), nullptr, 0);
}

template <typename ArrayType, typename BuilderType>
arrow::Status AppendTypedRows(const arrow::ChunkedArray &column,
                              const detail::SelectedRowsPlan &plan,
                              arrow::ArrayBuilder *builder) {
  auto &typed_builder = static_cast<BuilderType &>(*builder);
  // Admit offsets/values and the bitmap once for the whole selection. Binary
  // payload capacity was admitted by ReserveSelectedBytes before this call.
  ARROW_RETURN_NOT_OK(typed_builder.Reserve(plan.size()));
  const bool no_null = column.null_count() == 0;
  return plan.visit<ArrayType>(
      column, [&](const ArrayType &array, int64_t row, int) {
        if (!no_null && array.IsNull(row)) {
          typed_builder.UnsafeAppendNull();
        } else {
          if constexpr (std::is_same_v<ArrayType, arrow::StringArray> ||
                        std::is_same_v<ArrayType, arrow::BinaryArray>) {
            typed_builder.UnsafeAppend(array.GetView(row));
          } else {
            typed_builder.UnsafeAppend(array.Value(row));
          }
        }
        return arrow::Status::OK();
      });
}

template <typename ArrayType, typename BuilderType>
arrow::Status ReserveSelectedBytes(const arrow::ChunkedArray &column,
                                   const detail::SelectedRowsPlan &plan,
                                   arrow::ArrayBuilder *builder) {
  int64_t bytes = 0;
  const bool no_null = column.null_count() == 0;
  ARROW_RETURN_NOT_OK(plan.visit<ArrayType>(column, [&](const ArrayType &array,
                                                        int64_t row, int) {
    if (no_null || !array.IsNull(row)) {
      const int64_t length = array.value_length(row);
      if (length > std::numeric_limits<int64_t>::max() - bytes) {
        return arrow::Status::CapacityError("Selected strings are too large");
      }
      bytes += length;
    }
    return arrow::Status::OK();
  }));
  return static_cast<BuilderType &>(*builder).ReserveData(bytes);
}

arrow::Status AppendSelectedRows(const arrow::ChunkedArray &column,
                                 detail::SelectedRowsPlan &plan,
                                 arrow::ArrayBuilder *builder) {
  ARROW_RETURN_NOT_OK(plan.prepare(column));
  // Reserve selected bytes while the source column is pinned.
  // Reserve(row_count) alone only reserves the string offsets and null bitmap.
  if (column.type()->id() == arrow::Type::STRING) {
    ARROW_RETURN_NOT_OK(
        (ReserveSelectedBytes<arrow::StringArray, arrow::StringBuilder>(
            column, plan, builder)));
  } else if (column.type()->id() == arrow::Type::BINARY) {
    ARROW_RETURN_NOT_OK(
        (ReserveSelectedBytes<arrow::BinaryArray, arrow::BinaryBuilder>(
            column, plan, builder)));
  }
  switch (column.type()->id()) {
    case arrow::Type::BOOL:
      return AppendTypedRows<arrow::BooleanArray, arrow::BooleanBuilder>(
          column, plan, builder);
    case arrow::Type::INT32:
      return AppendTypedRows<arrow::Int32Array, arrow::Int32Builder>(
          column, plan, builder);
    case arrow::Type::INT64:
      return AppendTypedRows<arrow::Int64Array, arrow::Int64Builder>(
          column, plan, builder);
    case arrow::Type::UINT32:
      return AppendTypedRows<arrow::UInt32Array, arrow::UInt32Builder>(
          column, plan, builder);
    case arrow::Type::UINT64:
      return AppendTypedRows<arrow::UInt64Array, arrow::UInt64Builder>(
          column, plan, builder);
    case arrow::Type::FLOAT:
      return AppendTypedRows<arrow::FloatArray, arrow::FloatBuilder>(
          column, plan, builder);
    case arrow::Type::DOUBLE:
      return AppendTypedRows<arrow::DoubleArray, arrow::DoubleBuilder>(
          column, plan, builder);
    case arrow::Type::STRING:
      return AppendTypedRows<arrow::StringArray, arrow::StringBuilder>(
          column, plan, builder);
    case arrow::Type::BINARY:
      return AppendTypedRows<arrow::BinaryArray, arrow::BinaryBuilder>(
          column, plan, builder);
    default:
      break;
  }
  // Nested and other uncommon types keep Arrow's general append semantics.
  detail::RequestScratchArray<arrow::ArraySpan, 4> spans(column.num_chunks());
  for (int i = 0; i < column.num_chunks(); ++i)
    spans[i] = arrow::ArraySpan(*column.chunk(i)->data());
  return plan.visit<arrow::Array>(
      column, [&](const arrow::Array &, int64_t row, int chunk) {
        return builder->AppendArraySlice(spans[chunk], row, 1);
      });
}

arrow::Status AppendSelectedFlatBytes(
    std::unique_ptr<parquet::ParquetFileReader> reader, int row_group, int leaf,
    const SelectedRows &rows, arrow::MemoryPool *output_pool,
    arrow::ArrayBuilder *output) try {
  // A flat byte-array point read needs only the selected values, not an
  // Arrow batch of all the preceding strings. Skip is record-aligned here
  // because repeated/nested columns are excluded by the caller.
  SelectedRows sorted;
  sorted.reserve(rows.size());
  for (size_t i = 0; i < rows.size(); ++i)
    sorted.emplace_back(i, rows[i].second);
  std::sort(sorted.begin(), sorted.end(),
            [](const auto &left, const auto &right) {
              return left.second < right.second;
            });
  SelectedRows restore(rows.size());
  std::unique_ptr<arrow::ArrayBuilder> selected;
  ARROW_RETURN_NOT_OK(
      arrow::MakeBuilder(output_pool, output->type(), &selected));
  ARROW_RETURN_NOT_OK(selected->Reserve(rows.size()));
  auto *bytes = static_cast<arrow::BinaryBuilder *>(selected.get());
  auto group = reader->RowGroup(row_group);
  auto column =
      std::static_pointer_cast<parquet::ByteArrayReader>(group->Column(leaf));
  const int16_t max_definition = column->descr()->max_definition_level();
  uint64_t cursor = 0;
  size_t next = 0;
  while (next < sorted.size()) {
    const uint64_t row = sorted[next].second;
    const uint64_t skip = row - cursor;
    if (skip > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        column->Skip(static_cast<int64_t>(skip)) != static_cast<int64_t>(skip))
      return arrow::Status::IndexError("Selected row exceeds Parquet column");
    parquet::ByteArray value{};
    int16_t definition = 0;
    int64_t values_read = 0;
    if (column->ReadBatch(1, &definition, nullptr, &value, &values_read) != 1)
      return arrow::Status::IndexError("Selected row exceeds Parquet column");
    const bool is_null = definition < max_definition;
    if ((!is_null && values_read != 1) || (is_null && values_read != 0))
      return arrow::Status::Invalid("Invalid Parquet byte-array definition");
    if (!is_null &&
        value.len > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
      return arrow::Status::CapacityError(
          "Selected Parquet value exceeds Arrow binary limit");
    do {
      restore[sorted[next].first] = {sorted[next].first,
                                     static_cast<uint64_t>(bytes->length())};
      ARROW_RETURN_NOT_OK(
          is_null ? bytes->AppendNull()
                  : bytes->Append(value.ptr, static_cast<int32_t>(value.len)));
      ++next;
    } while (next < sorted.size() && sorted[next].second == row);
    cursor = row + 1;
  }
  std::shared_ptr<arrow::Array> gathered;
  ARROW_RETURN_NOT_OK(selected->Finish(&gathered));
  // Decoder/dictionary backing must be gone before copying final output.
  column.reset();
  group.reset();
  reader.reset();
  detail::SelectedRowsPlan plan(restore);
  return AppendSelectedRows(arrow::ChunkedArray(gathered), plan, output);
} catch (const parquet::ParquetStatusException &error) {
  return detail::ParquetRowReadStatus(error.status());
} catch (const parquet::ParquetException &error) {
  return arrow::Status::IOError(error.what());
}

arrow::Status AppendStreamedSelectedRows(
    const detail::BoundedParquetFile::Ptr &bounded,
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    const std::shared_ptr<parquet::FileMetaData> &metadata, int row_group,
    int column, const SelectedRows &rows, arrow::MemoryPool *output_pool,
    arrow::ArrayBuilder *output) {
  // Caching a complete column is optional. Keep only the selected values
  // when that column cannot fit, using the same managed decode allocator.
  auto decode_pool = detail::GetParquetMemoryPool();
  std::unique_ptr<parquet::arrow::FileReader> reader;
  RecordBatchReaderPtr batches;
  if (bounded) {
    ARROW_ASSIGN_OR_RAISE(batches, bounded->open_row_group(row_group, {column},
                                                           decode_pool.get()));
  } else {
    parquet::ReaderProperties properties(
        detail::ParquetPagePool(decode_pool.get()));
    properties.enable_buffered_stream();
    properties.set_buffer_size(64 * 1024);
    ARROW_ASSIGN_OR_RAISE(
        auto parquet_reader,
        detail::OpenBudgetedParquetReader(file, properties, metadata));
    const auto leaves = detail::ParquetLeafColumns(*metadata, {column});
    if (leaves.empty()) return arrow::Status::Invalid("Invalid Parquet column");
    const auto *descriptor = metadata->schema()->Column(leaves.front());
    if (leaves.size() == 1 &&
        descriptor->physical_type() == parquet::Type::BYTE_ARRAY &&
        descriptor->max_repetition_level() == 0 &&
        descriptor->max_definition_level() <= 1 &&
        (output->type()->id() == arrow::Type::STRING ||
         output->type()->id() == arrow::Type::BINARY)) {
      return AppendSelectedFlatBytes(std::move(parquet_reader), row_group,
                                     leaves.front(), rows, output_pool, output);
    }
    ARROW_RETURN_NOT_OK(parquet::arrow::FileReader::Make(
        decode_pool.get(), std::move(parquet_reader),
        detail::BudgetedParquetArrowProperties(), &reader));
    ARROW_ASSIGN_OR_RAISE(batches, detail::BudgetedParquetBatchReader::Make(
                                       *reader, row_group, leaves,
                                       detail::ParquetDecodeBatchRows(
                                           *metadata, row_group, leaves)));
  }
  std::unique_ptr<arrow::ArrayBuilder> selected;
  ARROW_RETURN_NOT_OK(
      arrow::MakeBuilder(output_pool, output->type(), &selected));
  ARROW_RETURN_NOT_OK(selected->Reserve(rows.size()));
  SelectedRows restore(rows.size());
  size_t found = 0;
  uint64_t offset = 0;
  while (found < rows.size()) {
    std::shared_ptr<arrow::RecordBatch> batch;
    ARROW_RETURN_NOT_OK(batches->ReadNext(&batch));
    if (!batch)
      return arrow::Status::IndexError("Selected row exceeds Parquet column");
    if (batch->num_columns() != 1)
      return arrow::Status::Invalid("Expected one Parquet output column");
    const uint64_t end = offset + static_cast<uint64_t>(batch->num_rows());
    SelectedRows in_batch;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i].second >= offset && rows[i].second < end) {
        restore[i] = {
            i, static_cast<uint64_t>(selected->length()) + in_batch.size()};
        in_batch.emplace_back(i, rows[i].second - offset);
      }
    }
    if (!in_batch.empty()) {
      detail::SelectedRowsPlan plan(in_batch);
      ARROW_RETURN_NOT_OK(AppendSelectedRows(
          arrow::ChunkedArray(batch->column(0)), plan, selected.get()));
      found += in_batch.size();
    }
    offset = end;
    // The next batch must not overlap the previous batch's output backing.
  }
  std::shared_ptr<arrow::Array> gathered;
  ARROW_RETURN_NOT_OK(selected->Finish(&gathered));
  batches.reset();
  reader.reset();
  // Restore request order, including duplicates, after physical-order reads.
  detail::SelectedRowsPlan plan(restore);
  return AppendSelectedRows(arrow::ChunkedArray(gathered), plan, output);
}

// Each scan owns its group cursor and shares the already admitted file.
class BoundedForwardScan final : public ResidentRecordBatchReader {
 public:
  BoundedForwardScan(detail::BoundedParquetFile::Ptr file,
                     detail::BoundedParquetFile::Projection projected,
                     ParquetBufferID id, bool use_cache)
      : file_(std::move(file)),
        schema_(std::move(projected.schema)),
        column_memory_(std::move(projected.column_memory)),
        indices_(std::move(projected.columns)),
        id_(std::move(id)),
        use_cache_(use_cache) {
    const auto virtual_count = std::count(indices_.begin(), indices_.end(), -1);
    if (virtual_count) {
      const auto count = indices_.size() - virtual_count;
      ailego::ReserveVectorCapacity(physical_, physical_memory_, count);
      for (int index : indices_)
        if (index >= 0) physical_.push_back(index);
    } else if (!indices_.empty()) {
      all_physical_ = true;
    }
  }
  std::shared_ptr<arrow::Schema> schema() const override {
    return schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *out) override {
    out->reset();
    if (!failure_.ok()) return failure_;
    if (!file_) return arrow::Status::OK();
    auto status = read_chunk(out);
    if (!status.ok()) failure_ = status;
    if (!status.ok() || !*out) release_read_state();
    return status;
  }

  arrow::Result<bool> ReadNextResident(
      std::shared_ptr<arrow::RecordBatch> *out) override {
    out->reset();
    if (!failure_.ok()) return failure_;
    if (!file_) return true;
    while (group_ < file_->num_row_groups() &&
           offset_ == file_->row_group_rows(group_)) {
      reader_.reset();
      ++group_;
      offset_ = 0;
    }
    if (group_ == file_->num_row_groups()) {
      ARROW_RETURN_NOT_OK(Close());
      return true;
    }
    if (!physical_columns().empty()) {
      if (!use_cache_ || (reader_ && !resident_)) return false;
      if (!reader_) {
        ARROW_ASSIGN_OR_RAISE(auto cached, cached_group(false));
        if (!cached) return false;
        reader_ = std::move(cached);
        resident_ = true;
      }
    }
    ARROW_RETURN_NOT_OK(ReadNext(out));
    return true;
  }

  arrow::Status Close() override {
    release_read_state();
    return arrow::Status::OK();
  }

 private:
  void release_read_state() {
    reader_.reset();
    file_.reset();
    id_ = {};
    std::vector<int>().swap(indices_);
    std::vector<int>().swap(physical_);
    column_memory_.retain_at_most(0);
    physical_memory_.retain_at_most(0);
  }

  arrow::Status read_chunk(std::shared_ptr<arrow::RecordBatch> *out) try {
    while (group_ < file_->num_row_groups()) {
      const int64_t rows = file_->row_group_rows(group_);
      if (offset_ == rows) {
        reader_.reset();
        ++group_;
        offset_ = 0;
        continue;
      }
      int64_t count = std::min<int64_t>(8192, rows - offset_);
      std::shared_ptr<arrow::RecordBatch> data;
      if (!physical_columns().empty()) {
        if (!reader_) {
          ARROW_ASSIGN_OR_RAISE(reader_, open_group());
        }
        ARROW_ASSIGN_OR_RAISE(data, reader_->Next());
        if (!data || data->num_rows() <= 0 ||
            data->num_rows() > rows - offset_ ||
            data->num_columns() != static_cast<int>(physical_columns().size()))
          return arrow::Status::Invalid("Unexpected bounded Parquet row group");
        count = data->num_rows();
        if (indices_.size() == physical_columns().size()) {
          offset_ += count;
          *out = std::move(data);
          return arrow::Status::OK();
        }
      }
      arrow::UInt64Builder builder(detail::GetParquetMemoryPool().get());
      ARROW_RETURN_NOT_OK(builder.Reserve(count));
      const auto first = file_->row_group_offset(group_) + offset_;
      for (int64_t i = 0; i < count; ++i) builder.UnsafeAppend(first + i);
      ARROW_ASSIGN_OR_RAISE(auto ids, builder.Finish());
      arrow::ArrayVector arrays;
      int physical_index = 0;
      for (int index : indices_)
        arrays.push_back(index < 0 ? ids : data->column(physical_index++));
      *out = arrow::RecordBatch::Make(schema_, count, std::move(arrays));
      offset_ += count;
      return arrow::Status::OK();
    }
    return arrow::Status::OK();
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory(
        "Parquet scan metadata allocation failed");
  }
  arrow::Result<RecordBatchReaderPtr> open_group() {
    if (use_cache_) {
      auto cached = cached_group(true);
      if (cached.ok() && *cached) {
        resident_ = true;
        return cached;
      }
      if (!cached.ok() && !cached.status().IsOutOfMemory())
        return cached.status();
    }
    resident_ = false;
    return file_->open_row_group(group_, physical_columns(),
                                 detail::GetParquetMemoryPool().get());
  }
  arrow::Result<RecordBatchReaderPtr> cached_group(bool load_cold) try {
    arrow::ChunkedArrayVector columns;
    arrow::FieldVector fields;
    for (size_t i = 0; i < indices_.size(); ++i) {
      if (indices_[i] < 0) continue;
      auto id = id_.for_column(indices_[i], group_);
      ARROW_ASSIGN_OR_RAISE(auto handle,
                            ParquetBufferPool::get_instance().acquire_for_read(
                                id, *file_, load_cold));
      auto column = handle.data();
      if (!column) break;
      if (column->length() != file_->row_group_rows(group_) ||
          !column->type()->Equals(schema_->field(i)->type()))
        return arrow::Status::Invalid("Invalid cached Parquet column");
      fields.push_back(schema_->field(i));
      columns.push_back(std::move(column));
    }
    if (columns.size() == physical_columns().size()) {
      auto table =
          arrow::Table::Make(arrow::schema(std::move(fields)),
                             std::move(columns), file_->row_group_rows(group_));
      auto batches =
          std::make_shared<arrow::TableBatchReader>(std::move(table));
      batches->set_chunksize(4096);
      return batches;
    }
    return RecordBatchReaderPtr{};
  } catch (const std::bad_alloc &) {
    return RecordBatchReaderPtr{};
  }
  const std::vector<int> &physical_columns() const {
    return all_physical_ ? indices_ : physical_;
  }
  detail::BoundedParquetFile::Ptr file_;
  std::shared_ptr<arrow::Schema> schema_;
  ailego::MemoryReservation column_memory_, physical_memory_;
  std::vector<int> indices_, physical_;
  bool all_physical_ = false;
  ParquetBufferID id_;
  bool use_cache_;
  bool resident_ = false;
  int group_ = 0;
  int64_t offset_ = 0;
  RecordBatchReaderPtr reader_;
  arrow::Status failure_;
};

}  // namespace

const std::shared_ptr<arrow::Schema> BufferPoolForwardStore::physic_schema()
    const {
  if (!bounded_file_) return physic_schema_;
  auto schema = bounded_file_->schema();
  if (!schema.ok()) {
    detail::ThrowParquetReadError(schema.status());
    LOG_ERROR("Could not read Parquet schema: %s",
              schema.status().ToString().c_str());
    return nullptr;
  }
  return *schema;
}

arrow::Result<detail::BoundedParquetFile::Projection>
BufferPoolForwardStore::project_columns(
    const std::vector<std::string> &names) const {
  if (names.empty()) return arrow::Status::Invalid("Empty forward projection");
  detail::BoundedParquetFile::Projection selected;
  detail::BoundedParquetFile::Projection out;
  if (bounded_file_) {
    const auto virtual_count =
        std::count(names.begin(), names.end(), LOCAL_ROW_ID);
    if (!virtual_count) return bounded_file_->project(names);
    if (names.size() > static_cast<size_t>(virtual_count)) {
      ailego::MemoryReservation names_memory;
      const size_t count = names.size() - virtual_count;
      std::vector<std::string> physical;
      ailego::ReserveVectorCapacity(physical, names_memory, count);
      for (const auto &name : names) {
        if (name == LOCAL_ROW_ID) continue;
        names_memory.add(name.size() + 1);
        physical.push_back(name);
      }
      ARROW_ASSIGN_OR_RAISE(selected, bounded_file_->project(physical));
    }
    ailego::ReserveVectorCapacity(out.columns, out.column_memory, names.size());
  } else {
    out.columns.reserve(names.size());
  }
  arrow::FieldVector fields;
  size_t next = 0;
  for (const auto &name : names) {
    if (name == LOCAL_ROW_ID) {
      out.columns.push_back(-1);
      fields.push_back(arrow::field(LOCAL_ROW_ID, arrow::uint64()));
    } else if (bounded_file_) {
      out.columns.push_back(selected.columns[next]);
      fields.push_back(selected.schema->field(next++));
    } else {
      int index = physic_schema_->GetFieldIndex(name);
      if (index < 0)
        return arrow::Status::Invalid("Unknown forward column: ", name);
      out.columns.push_back(index);
      fields.push_back(physic_schema_->field(index));
    }
  }
  out.schema = arrow::schema(std::move(fields));
  return out;
}

BufferPoolForwardStore::BufferPoolForwardStore(const std::string &uri)
    : file_path_(uri) {}

BufferPoolForwardStore::~BufferPoolForwardStore() {
  if (parquet_reader_ || bounded_file_) {
    // Compaction retires immutable files. Their decoded columns must not
    // accumulate until global pressure happens to evict them. Escaped Arrow
    // views retain their pins and stay valid until their last consumer exits.
    ParquetBufferPool::get_instance().retire_file(metadata_id_);
  }
}

Status BufferPoolForwardStore::open() try {
  std::string uri = file_path_;
  // The footer reader lives as long as this store. A mapped file here would
  // keep faulted file pages resident outside the pool's eviction mechanism.
  // ReadAt's temporary buffers must use the same managed allocator as decode.
  auto status = CreateRandomAccessFileByUri(
      uri, &file_, &file_path_, /*enable_mmap=*/false,
      detail::GetParquetMemoryPool().get());
  if (!status.ok()) {
    return Status::InternalError("Failed to create random access uri: ", uri,
                                 " : ", status.ToString());
  }
  auto format = InferFileFormat(file_path_);
  if (format == FileFormat::PARQUET) {
    status = open_parquet(file_);
    if (!status.ok()) {
      if (detail::IsReadInvalidArgument(status))
        return Status::InvalidArgument(status.ToString());
      if (status.IsOutOfMemory()) {
        return Status(StatusCode::RESOURCE_EXHAUSTED, status.ToString());
      }
      return Status::InternalError("Failed to open parquet file: ", file_path_,
                                   " : ", status.ToString());
    }
  } else {
    return Status::InternalError("Unsupported format, file: ", file_path_);
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Forward store metadata budget exhausted");
}
arrow::Status BufferPoolForwardStore::open_parquet(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file) {
  metadata_id_ = ParquetBufferID(file_path_, file, 0, 0);
  const auto mode = detail::GetParquetReadMode();
  if (!mode.ok())
    return detail::PropagateReadInvalidArgument(mode.status().ToString());
  if (*mode == detail::ParquetReadMode::kBounded) {
    ARROW_ASSIGN_OR_RAISE(bounded_file_,
                          detail::BoundedParquetFile::Open(
                              file, detail::GetParquetMemoryPool().get()));
    metadata_id_.bounded_metadata = bounded_file_;
    num_rows_ = bounded_file_->num_rows();
    num_row_groups_ = bounded_file_->num_row_groups();
    return arrow::Status::OK();
  }
  auto memory_pool = detail::GetParquetMemoryPool();
  ARROW_ASSIGN_OR_RAISE(
      auto parquet_file_reader,
      detail::OpenBudgetedParquetReader(
          file, parquet::ReaderProperties(
                    detail::ParquetPagePool(memory_pool.get()))));
  ARROW_RETURN_NOT_OK(parquet::arrow::FileReader::Make(
      memory_pool.get(), std::move(parquet_file_reader),
      detail::BudgetedParquetArrowProperties(), &parquet_reader_));

  auto parquet_metadata = parquet_reader_->parquet_reader()->metadata();
  metadata_id_.metadata = parquet_metadata;
  num_rows_ = parquet_metadata->num_rows();
  num_row_groups_ = parquet_metadata->num_row_groups();

  // Initialize row group offsets and row counts
  int64_t offset = 0;
  for (int64_t rg = 0; rg < num_row_groups_; ++rg) {
    auto row_group_metadata = parquet_metadata->RowGroup(rg);
    int64_t num_rows_in_group = row_group_metadata->num_rows();
    row_group_row_nums_.push_back(num_rows_in_group);
    row_group_offsets_.push_back(offset);
    offset += num_rows_in_group;
  }

  ARROW_RETURN_NOT_OK(parquet_reader_->GetSchema(&physic_schema_));

  LOG_INFO("Opened Parquet with %lld rows, %d cols, %d row groups",
           static_cast<long long>(num_rows_), physic_schema_->num_fields(),
           parquet_metadata->num_row_groups());

  return arrow::Status::OK();
}


bool BufferPoolForwardStore::validate(
    const std::vector<std::string> &columns) const {
  if (columns.empty()) {
    LOG_ERROR("Empty columns");
    return false;
  }
  // TODO : for persist segment, after add new column, this check is not
  // correct.
  for (auto &column : columns) {
    if (column == LOCAL_ROW_ID) {
      continue;
    }
    if (physic_schema_->GetFieldIndex(column) == -1) {
      LOG_ERROR("Validate failed. unknown column: %s", column.c_str());
      return false;
    }
  }
  return true;
}

int BufferPoolForwardStore::find_row_group_for_row(int64_t row) {
  if (bounded_file_) {
    int first = 0, last = bounded_file_->num_row_groups();
    while (first < last) {
      const int mid = first + (last - first) / 2;
      if (bounded_file_->row_group_offset(mid) <= row)
        first = mid + 1;
      else
        last = mid;
    }
    return first - 1;
  }
  auto it = std::upper_bound(row_group_offsets_.begin(),
                             row_group_offsets_.end(), row);
  if (it == row_group_offsets_.begin()) {
    return 0;
  }
  return static_cast<int>(std::distance(row_group_offsets_.begin(), it) - 1);
}

int64_t BufferPoolForwardStore::get_row_group_offset(int rg_id) {
  if (bounded_file_)
    return rg_id >= 0 && rg_id < bounded_file_->num_row_groups()
               ? bounded_file_->row_group_offset(rg_id)
               : -1;
  if (rg_id < 0 || rg_id >= static_cast<int>(row_group_offsets_.size())) {
    LOG_ERROR("Invalid row group id: %d, max: %zu", rg_id,
              row_group_offsets_.size());
    return -1;
  }
  return row_group_offsets_[rg_id];
}


TablePtr BufferPoolForwardStore::fetch_blocks(
    const std::vector<std::string> &columns,
    const std::vector<FetchBlock> &blocks, int row_count,
    arrow::MemoryPool *pool) try {
  if (!pool) pool = detail::GetParquetMemoryPool().get();
  if (columns.empty() || blocks.empty() || row_count <= 0) return nullptr;
  struct GatherRow {
    size_t block;
    int group;
    int output;
    int64_t local;
  };
  // One bounded routing buffer replaces a tree node and a growable vector
  // for every touched row group. Larger requests retain budgeted overflow.
  detail::RequestScratchArray<GatherRow, 64> groups(row_count);
  detail::RequestScratchArray<uint8_t, 64> seen(row_count);
  size_t selected_rows = 0;
  for (size_t block = 0; block < blocks.size(); ++block) {
    const auto &request = blocks[block];
    if (!request.store) return nullptr;
    for (const auto &[output, row] : request.selected_rows()) {
      if (output < 0 || output >= row_count || seen[output] || row < 0 ||
          row >= request.store->num_rows_)
        return nullptr;
      seen[output] = true;
      const int rg = request.store->find_row_group_for_row(row);
      groups[selected_rows++] = {block, rg, output,
                                 row - request.store->get_row_group_offset(rg)};
    }
  }
  if (selected_rows != static_cast<size_t>(row_count)) return nullptr;
  detail::RequestScratchArray<ParquetBufferID, 4> identities(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i)
    identities[i] = blocks[i].store->metadata_id_.for_column(0, 0);
  detail::SelectedRowsPlan::Rows selected(row_count);
  std::sort(groups.begin(), groups.end(), [](const auto &a, const auto &b) {
    return a.block != b.block ? a.block < b.block : a.group < b.group;
  });
  int64_t offset = 0;
  size_t group_count = 0;
  for (size_t begin = 0; begin < groups.size();) {
    const auto key = groups[begin];
    size_t end = begin;
    while (end < groups.size() && groups[end].block == key.block &&
           groups[end].group == key.group) {
      const auto &row = groups[end++];
      selected[row.output] = {row.output, offset + row.local};
    }
    auto *store = blocks[key.block].store;
    offset += store->bounded_file_
                  ? store->bounded_file_->row_group_rows(key.group)
                  : store->row_group_row_nums_[key.group];
    // Compact only the already consumed prefix; later routing rows stay live.
    groups[group_count++] = key;
    begin = end;
  }
  detail::SelectedRowsPlan plan(selected);
  arrow::ArrayVector arrays;
  arrow::FieldVector fields;
  detail::RequestScratchArray<int, 16> ordinals(blocks.size());
  for (const auto &name : columns) {
    if (name == LOCAL_ROW_ID) return nullptr;
    std::shared_ptr<arrow::Field> field;
    for (size_t i = 0; i < blocks.size(); ++i) {
      auto *store = blocks[i].store;
      std::shared_ptr<arrow::Field> candidate;
      if (store->bounded_file_) {
        auto projection = store->bounded_file_->project({name});
        if (!projection.ok()) return nullptr;
        ordinals[i] = projection->columns.front();
        candidate = projection->schema->field(0);
      } else {
        ordinals[i] = store->physic_schema_->GetFieldIndex(name);
        if (ordinals[i] < 0) return nullptr;
        candidate = store->physic_schema_->field(ordinals[i]);
      }
      if (field && !candidate->type()->Equals(field->type())) return nullptr;
      if (!field) field = std::move(candidate);
    }
    arrow::ArrayVector chunks;
    chunks.reserve(group_count);
    detail::RequestScratchArray<std::optional<ParquetBufferContextHandle>, 4>
        pins(group_count);
    size_t pin = 0;
    for (size_t group = 0; group < group_count; ++group) {
      const auto &key = groups[group];
      auto *store = blocks[key.block].store;
      const int column = ordinals[key.block];
      auto &id = identities[key.block];
      id.column = column;
      id.row_group = key.group;
      pins[pin].emplace(
          ParquetBufferPool::get_instance().try_acquire_buffer(id));
      const auto *borrowed = pins[pin++]->borrowed_data();
      if (!borrowed ||
          borrowed->length() !=
              (store->bounded_file_
                   ? store->bounded_file_->row_group_rows(key.group)
                   : store->row_group_row_nums_[key.group]))
        return nullptr;
      chunks.insert(chunks.end(), borrowed->chunks().begin(),
                    borrowed->chunks().end());
    }
    // The request owns every pin through the synchronous gather. Borrow the
    // arrays directly instead of cloning their entire Arrow metadata trees.
    // Only the selected, budgeted copies escape; a miss keeps the fallback.
    const arrow::ChunkedArray source(std::move(chunks), field->type());
    if (source.type()->id() == arrow::Type::STRING &&
        source.null_count() == 0) {
      auto gathered = GatherNonNullStrings(source, plan, pool);
      if (gathered.ok()) {
        arrays.push_back(std::move(*gathered));
        fields.push_back(field);
        continue;
      }
      if (!gathered.status().IsOutOfMemory()) return nullptr;
    }
    auto builder = arrow::MakeBuilder(field->type(), pool);
    if (!builder.ok() || !(*builder)->Reserve(row_count).ok() ||
        !AppendSelectedRows(source, plan, builder->get()).ok())
      return nullptr;
    auto result = (*builder)->Finish();
    if (!result.ok()) return nullptr;
    arrays.push_back(std::move(*result));
    fields.push_back(field);
  }
  return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(arrays),
                            row_count);
} catch (const std::bad_alloc &) {
  return nullptr;
}

TablePtr BufferPoolForwardStore::fetch(const std::vector<std::string> &columns,
                                       const std::vector<int> &indices) {
  return fetch(columns, indices, detail::GetParquetMemoryPool().get());
}

TablePtr BufferPoolForwardStore::fetch(const std::vector<std::string> &columns,
                                       const std::vector<int> &indices,
                                       arrow::MemoryPool *pool) {
  auto result = fetch_checked(columns, indices, pool);
  if (!result.ok()) {
    LOG_ERROR("Forward fetch failed: %s", result.status().ToString().c_str());
    return nullptr;
  }
  return std::move(result).ValueOrDie();
}

arrow::Result<TablePtr> BufferPoolForwardStore::fetch_checked(
    const std::vector<std::string> &columns, const std::vector<int> &indices,
    arrow::MemoryPool *pool) {
  return fetch_checked(columns, indices, pool, /*cache_cold_columns=*/true);
}

arrow::Result<TablePtr> BufferPoolForwardStore::fetch_checked(
    const std::vector<std::string> &columns, const std::vector<int> &indices,
    arrow::MemoryPool *pool, bool cache_cold_columns) try {
  if (!pool) pool = detail::GetParquetMemoryPool().get();
  ARROW_ASSIGN_OR_RAISE(auto projection, project_columns(columns));
  const auto &all_fields = projection.schema->fields();
  if (indices.empty()) {
    arrow::ArrayVector empty;
    for (const auto &field : all_fields) {
      ARROW_ASSIGN_OR_RAISE(auto array,
                            arrow::MakeEmptyArray(field->type(), pool));
      empty.push_back(std::move(array));
    }
    return arrow::Table::Make(projection.schema, empty, 0);
  }
  bool need_local_doc_id = false;
  std::vector<int> col_indices, data_column_positions;
  for (size_t i = 0; i < columns.size(); ++i) {
    if (projection.columns[i] < 0) {
      need_local_doc_id = true;
    } else {
      col_indices.push_back(projection.columns[i]);
      data_column_positions.push_back(static_cast<int>(i));
    }
  }
  using RowGroupRows = ailego::BudgetedVector<std::pair<size_t, uint64_t>>;
  using RowGroupEntry = std::pair<const int, RowGroupRows>;
  // Preserve increasing query row order and avoid an extra gather copy.
  std::map<int, RowGroupRows, std::less<int>,
           ailego::BudgetedAllocator<RowGroupEntry>>
      rg_to_local;
  size_t output_row = 0;
  if (indices.front() < 0 || indices.front() >= num_rows_)
    return arrow::Status::IndexError("Invalid forward row: ", indices.front());
  const int first_group = find_row_group_for_row(indices.front());
  const int64_t first_offset = get_row_group_offset(first_group);
  const int64_t first_end =
      first_offset + (bounded_file_ ? bounded_file_->row_group_rows(first_group)
                                    : row_group_row_nums_[first_group]);
  const bool single_group = std::all_of(
      indices.begin(), indices.end(),
      [&](int row) { return row >= first_offset && row < first_end; });
  if (single_group && !col_indices.empty()) {
    auto &rows = rg_to_local[first_group];
    rows.reserve(indices.size());
    for (int row : indices)
      rows.emplace_back(output_row++,
                        static_cast<uint64_t>(row - first_offset));
  }
  if (!single_group) {
    for (int global_row : indices) {
      if (global_row < 0 || global_row >= num_rows_) {
        LOG_ERROR("Invalid row index: %d, max: %lld", global_row,
                  static_cast<long long>(num_rows_));
        return arrow::Status::IndexError("Invalid forward row: ", global_row);
      }
      if (col_indices.empty()) continue;
      int rg_id = find_row_group_for_row(global_row);
      int64_t offset = get_row_group_offset(rg_id);
      if (offset == -1) {
        LOG_ERROR("Failed to get row group offset for row: %d", global_row);
        return arrow::Status::Invalid("Missing parquet row group for row: ",
                                      global_row);
      }
      uint64_t local_in_rg = global_row - offset;
      rg_to_local[rg_id].emplace_back(output_row++, local_in_rg);
    }
  }

  // Copy selected rows directly into budgeted builders. Keeping GetScalar
  // results either copies strings outside the pool or pins whole list columns.
  std::vector<std::unique_ptr<arrow::ArrayBuilder>> builders;
  for (int position : data_column_positions) {
    std::unique_ptr<arrow::ArrayBuilder> builder;
    ARROW_RETURN_NOT_OK(
        arrow::MakeBuilder(pool, all_fields[position]->type(), &builder));
    ARROW_RETURN_NOT_OK(builder->Reserve(indices.size()));
    builders.push_back(std::move(builder));
  }
  std::unique_ptr<arrow::Buffer> order_buffer;
  int64_t *order = nullptr;
  if (!col_indices.empty()) {
    ARROW_ASSIGN_OR_RAISE(
        order_buffer,
        arrow::AllocateBuffer(indices.size() * sizeof(int64_t), pool));
    order = reinterpret_cast<int64_t *>(order_buffer->mutable_data());
  }
  bool needs_reordering = false;

  // Refresh the opened descriptor once per request, then share that identity
  // across columns/groups. Repeated fstat calls on every hot column dominated
  // small projected reads. A subsequent request still detects in-place writes.
  const auto metadata =
      bounded_file_ ? nullptr : parquet_reader_->parquet_reader()->metadata();
  auto buffer_id = metadata_id_.for_column(0, 0);
  for (const auto &[rg_id, pairs] : rg_to_local) {
    detail::SelectedRowsPlan row_plan(pairs);
    for (size_t i = 0; i < col_indices.size(); ++i) {
      int col_idx = col_indices[i];
      if (i == 0) {
        int64_t appended = builders[i]->length();
        for (const auto &row : pairs) {
          order[row.first] = appended++;
          needs_reordering |=
              order[row.first] != static_cast<int64_t>(row.first);
        }
      }
      buffer_id.column = col_idx;
      buffer_id.row_group = rg_id;
      ARROW_ASSIGN_OR_RAISE(
          auto handle,
          bounded_file_
              ? ParquetBufferPool::get_instance().acquire_for_read(
                    buffer_id, *bounded_file_, cache_cold_columns)
              : AcquireReadColumn(buffer_id, *metadata, cache_cold_columns));
      const auto *col_chunked_array = handle.borrowed_data();
      if (!col_chunked_array) {
        ARROW_RETURN_NOT_OK(AppendStreamedSelectedRows(
            bounded_file_, file_, metadata, rg_id, col_idx, pairs, pool,
            builders[i].get()));
        continue;
      }

      if (col_chunked_array->num_chunks() == 0) {
        LOG_WARN(
            "No chunks in chunked array for file: %s, column: %d, row_group: "
            "%d",
            file_path_.c_str(), col_idx, rg_id);
        return arrow::Status::Invalid("Parquet column has no chunks");
      }

      ARROW_RETURN_NOT_OK(
          AppendSelectedRows(*col_chunked_array, row_plan, builders[i].get()));
    }
  }

  SelectedRows reordered;
  if (needs_reordering) {
    reordered.reserve(indices.size());
    for (size_t row = 0; row < indices.size(); ++row)
      reordered.emplace_back(row, static_cast<uint64_t>(order[row]));
  }
  detail::SelectedRowsPlan reorder_plan(reordered);
  std::vector<std::shared_ptr<arrow::Array>> result_arrays(columns.size());
  for (size_t i = 0; i < builders.size(); ++i) {
    std::shared_ptr<arrow::Array> arr;
    ARROW_RETURN_NOT_OK(builders[i]->Finish(&arr));
    const int position = data_column_positions[i];
    if (!needs_reordering) {
      result_arrays[position] = std::move(arr);
      continue;
    }
    ARROW_RETURN_NOT_OK(builders[i]->Reserve(indices.size()));
    const arrow::ChunkedArray gathered(arr);
    ARROW_RETURN_NOT_OK(
        AppendSelectedRows(gathered, reorder_plan, builders[i].get()));
    ARROW_RETURN_NOT_OK(builders[i]->Finish(&result_arrays[position]));
  }

  if (need_local_doc_id) {
    arrow::UInt64Builder rows(pool);
    ARROW_RETURN_NOT_OK(rows.Reserve(indices.size()));
    for (int row : indices) rows.UnsafeAppend(static_cast<uint64_t>(row));
    ARROW_ASSIGN_OR_RAISE(auto row_ids, rows.Finish());
    for (size_t i = 0; i < columns.size(); ++i) {
      if (columns[i] == LOCAL_ROW_ID) result_arrays[i] = row_ids;
    }
  }

  std::vector<std::shared_ptr<arrow::ChunkedArray>> result_columns;
  result_columns.reserve(result_arrays.size());
  for (auto &arr : result_arrays) {
    result_columns.emplace_back(std::make_shared<arrow::ChunkedArray>(arr));
  }

  auto out_schema = std::make_shared<arrow::Schema>(all_fields);
  return arrow::Table::Make(out_schema, result_columns,
                            static_cast<int64_t>(indices.size()));
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Forward fetch allocation failed");
}

ExecBatchPtr BufferPoolForwardStore::fetch(
    const std::vector<std::string> &columns, int index) {
  if (index < 0 || index >= num_rows_) return nullptr;
  auto projection = project_columns(columns);
  if (!projection.ok()) {
    detail::ThrowParquetReadError(projection.status());
    return nullptr;
  }
  const auto &col_indices = projection->columns;

  int rg_id = find_row_group_for_row(index);
  int64_t offset = get_row_group_offset(rg_id);

  std::vector<arrow::Datum> scalars;
  const auto metadata =
      bounded_file_ ? nullptr : parquet_reader_->parquet_reader()->metadata();
  auto buffer_id = metadata_id_.for_column(0, rg_id);
  for (size_t i = 0; i < col_indices.size(); ++i) {
    int col_idx = col_indices[i];
    // The scalar entry point only exposes physically stored fields.
    if (col_idx < 0) return nullptr;
    buffer_id.column = col_idx;
    auto acquired = bounded_file_
                        ? ParquetBufferPool::get_instance().acquire_for_read(
                              buffer_id, *bounded_file_)
                        : AcquireReadColumn(buffer_id, *metadata);
    if (!acquired.ok()) {
      LOG_ERROR("Failed to acquire parquet scalar: %s",
                acquired.status().ToString().c_str());
      return nullptr;
    }
    auto &buffer_handle = *acquired;
    const auto *col_chunked_array = buffer_handle.borrowed_data();
    if (!col_chunked_array) {
      scalars.clear();
      auto fetched =
          fetch_checked(columns, {index}, detail::GetParquetMemoryPool().get(),
                        /*cache_cold_columns=*/false);
      if (!fetched.ok()) {
        detail::ThrowParquetReadError(fetched.status());
        LOG_ERROR("Failed to stream parquet scalar: %s",
                  fetched.status().ToString().c_str());
        return nullptr;
      }
      for (const auto &column : (*fetched)->columns()) {
        auto scalar = detail::FetchScalarView(*column, 0);
        if (!scalar.ok()) {
          detail::ThrowParquetReadError(scalar.status());
          return nullptr;
        }
        scalars.emplace_back(std::move(scalar).ValueOrDie());
      }
      return std::make_shared<arrow::compute::ExecBatch>(std::move(scalars), 1);
    }

    // Resolve the row within its chunk instead of copying the entire decoded
    // row-group column for every scalar fetch.
    const int64_t local_index = index - offset;
    std::shared_ptr<arrow::Scalar> owned;
    int64_t row = local_index;
    for (const auto &chunk : col_chunked_array->chunks()) {
      if (row < chunk->length()) {
        owned = ReadOwnedScalar(*chunk, row);
        break;
      }
      row -= chunk->length();
    }
    auto scalar_result =
        owned ? arrow::Result<std::shared_ptr<arrow::Scalar>>(std::move(owned))
              : buffer_handle.data()->GetScalar(local_index);
    if (!scalar_result.ok()) {
      detail::ThrowParquetReadError(scalar_result.status());
      LOG_ERROR("Failed to get scalar for row %zu status: %s",
                static_cast<size_t>(local_index),
                scalar_result.status().ToString().c_str());
      return nullptr;
    }

    scalars.emplace_back(std::move(scalar_result.ValueOrDie()));
  }

  return std::make_shared<arrow::compute::ExecBatch>(std::move(scalars), 1);
}

std::shared_ptr<Doc> BufferPoolForwardStore::fetch_doc(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &schema, int index,
    std::optional<uint64_t> known_doc_id) {
  if (index < 0 || index >= num_rows_ || columns.size() < 2 || !schema ||
      schema->num_fields() != static_cast<int>(columns.size()) ||
      columns[0] != GLOBAL_DOC_ID || columns[1] != USER_ID) {
    return nullptr;
  }
  detail::BoundedParquetFile::Projection projection;
  if (bounded_file_) {
    auto result = bounded_file_->project(columns);
    if (!result.ok()) return nullptr;
    projection = std::move(*result);
  }
  detail::RequestScratchArray<int, 16> selected(columns.size());
  for (size_t i = 0; i < columns.size(); ++i) {
    const int column = bounded_file_
                           ? projection.columns[i]
                           : physic_schema_->GetFieldIndex(columns[i]);
    if (column < 0 || schema->field(i)->name() != columns[i]) return nullptr;
    const auto &physical_field = bounded_file_ ? projection.schema->field(i)
                                               : physic_schema_->field(column);
    if (!physical_field->type()->Equals(schema->field(i)->type()))
      return nullptr;
    selected[i] = column;
    const auto &field_type = schema->field(i)->type();
    const auto type = field_type->id();
    if ((i == 0 && type != arrow::Type::UINT64) ||
        (i == 1 && type != arrow::Type::STRING)) {
      return nullptr;
    }
    if (type == arrow::Type::LIST) {
      const auto &list_type = static_cast<const arrow::ListType &>(*field_type);
      if (!SupportsDirectDocValues(list_type.value_type()->id()))
        return nullptr;
    } else if (!SupportsDirectDocValues(type)) {
      return nullptr;
    }
  }
  const int group = find_row_group_for_row(index);
  const int64_t local_row = index - get_row_group_offset(group);
  detail::RequestScratchArray<std::optional<ParquetBufferContextHandle>, 8>
      pins(selected.size());
  detail::RequestScratchArray<std::pair<const arrow::Array *, int64_t>, 16>
      source_rows(selected.size());
  const auto metadata =
      bounded_file_ ? nullptr : parquet_reader_->parquet_reader()->metadata();
  auto key = metadata_id_.for_column(0, group);
  TablePtr streamed;
  for (size_t i = 0; i < selected.size(); ++i) {
    if (i == 0 && known_doc_id) continue;
    key.column = selected[i];
    bool attempted_cold = false;
    auto acquired = bounded_file_
                        ? ParquetBufferPool::get_instance().acquire_for_read(
                              key, *bounded_file_, true, &attempted_cold)
                        : AcquireReadColumn(key, *metadata);
    if (!acquired.ok()) return nullptr;
    pins[i].emplace(std::move(*acquired));
    const auto *column = pins[i]->borrowed_data();
    if (!column) {
      if (!attempted_cold) return nullptr;
      // A fitting cache fill lost a race with another reader or retirement.
      // Drop every source pin before streaming only this row into owned arrays.
      for (auto &pin : pins) pin.reset();
      const size_t first = known_doc_id ? 1 : 0;
      const std::vector<std::string> requested(columns.begin() + first,
                                               columns.end());
      auto result = fetch_checked(requested, {index},
                                  detail::GetParquetMemoryPool().get(), false);
      if (!result.ok()) return nullptr;
      streamed = std::move(*result);
      for (size_t j = first; j < selected.size(); ++j) {
        const auto &copied = streamed->column(j - first);
        if (copied->num_chunks() != 1 || copied->length() != 1) return nullptr;
        source_rows[j] = {copied->chunk(0).get(), 0};
      }
      break;
    }
    int64_t row = local_row;
    const arrow::Array *array = nullptr;
    for (const auto &chunk : column->chunks()) {
      if (row < chunk->length()) {
        array = chunk.get();
        break;
      }
      row -= chunk->length();
    }
    if (!array) return nullptr;
    source_rows[i] = {array, row};
  }
  detail::QueryResultEstimate estimate;
  estimate.add(sizeof(Doc) + 256);
  for (size_t i = 0; i < selected.size(); ++i) {
    estimate.add(192 + columns[i].size() * 2);
    if (i == 0 && known_doc_id) continue;
    const auto [array, row] = source_rows[i];
    if (i < 2 && array->IsNull(row)) return nullptr;
    estimate.value(*array, row);
  }
  // Match Segment's result-copy admission before allocating any Doc fields.
  auto memory = std::make_shared<detail::ResultMemoryAllowance::Lease>(
      &detail::SharedResultMemoryAllowance());
  detail::ResultMemoryAllowance::PendingCopy pending;
  memory->add_pending(estimate.bytes(), pending);
  pending.start();
  auto doc = detail::MakeQueryDocument(memory);
  for (size_t i = 0; i < source_rows.size(); ++i) {
    if (i == 0 && known_doc_id) {
      doc->set_doc_id(*known_doc_id);
      continue;
    }
    const auto [array, row] = source_rows[i];
    if (array->IsNull(row)) continue;
    if (i == 0) {
      doc->set_doc_id(
          static_cast<const arrow::UInt64Array *>(array)->Value(row));
    } else if (i == 1) {
      doc->set_pk(std::string(
          static_cast<const arrow::StringArray *>(array)->GetView(row)));
    } else {
      // Copies become owned Doc values before this column's pin is released.
      switch (array->type_id()) {
        case arrow::Type::BOOL:
          ReadDocField<arrow::BooleanArray>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::INT32:
          ReadDocField<arrow::Int32Array>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::INT64:
          ReadDocField<arrow::Int64Array>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::UINT32:
          ReadDocField<arrow::UInt32Array>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::UINT64:
          ReadDocField<arrow::UInt64Array>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::FLOAT:
          ReadDocField<arrow::FloatArray>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::DOUBLE:
          ReadDocField<arrow::DoubleArray>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::STRING:
          ReadDocField<arrow::StringArray>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::BINARY:
          ReadDocField<arrow::BinaryArray>(*array, row, columns[i], *doc);
          break;
        case arrow::Type::LIST:
          if (!ReadListDocField(static_cast<const arrow::ListArray &>(*array),
                                row, columns[i], *doc)) {
            return nullptr;
          }
          break;
        default:
          return nullptr;
      }
    }
  }
  return doc;
}

RecordBatchReaderPtr BufferPoolForwardStore::scan(
    const std::vector<std::string> &columns) try {
  if (bounded_file_) {
    auto projection = project_columns(columns);
    if (!projection.ok()) {
      detail::ThrowParquetReadError(projection.status());
      LOG_ERROR("Could not project Parquet columns: %s",
                projection.status().ToString().c_str());
      return nullptr;
    }
    return std::make_shared<BoundedForwardScan>(
        bounded_file_, std::move(*projection), metadata_id_,
        columns.size() != 1 || columns.front() != GLOBAL_DOC_ID);
  }
  if (!validate(columns)) {
    return nullptr;
  }

  // Create a new parquet reader for scanning
  std::unique_ptr<parquet::arrow::FileReader> parquet_reader;
  auto memory_pool = detail::GetParquetMemoryPool();
  if (columns.size() != 1 || columns.front() != GLOBAL_DOC_ID) {
    return std::make_shared<ParquetRecordBatchReader>(
        columns, physic_schema_, file_path_, std::move(memory_pool), file_,
        parquet_reader_->parquet_reader()->metadata(), metadata_id_,
        row_group_row_nums_);
  }
  // A cache miss may fall back to streaming. Do not prefetch an entire column
  // chunk before returning its first batch.
  parquet::ReaderProperties read_properties(
      detail::ParquetPagePool(memory_pool.get()));
  read_properties.enable_buffered_stream();
  read_properties.set_buffer_size(64 * 1024);
  auto parquet_file_reader = parquet::ParquetFileReader::Open(
      file_, read_properties, parquet_reader_->parquet_reader()->metadata());
  auto arrow_properties = detail::BudgetedParquetArrowProperties();
  arrow_properties.set_batch_size(8192);
  auto status = parquet::arrow::FileReader::Make(
      memory_pool.get(), std::move(parquet_file_reader), arrow_properties,
      &parquet_reader);
  if (!status.ok()) {
    LOG_ERROR("Failed to create parquet reader: %s", status.message().c_str());
    return nullptr;
  }

  // Segment initialization copies docids into its own paged map. Avoid caching
  // another full column; the streaming decoder still reserves its workspace.
  const bool with_cache =
      columns.size() != 1 || columns.front() != GLOBAL_DOC_ID;
  return std::make_shared<ParquetRecordBatchReader>(
      parquet_reader, columns, physic_schema_, file_path_, with_cache,
      /*stream_uncached=*/true, std::move(memory_pool), metadata_id_);
} catch (const std::bad_alloc &) {
  LOG_ERROR("Forward scan metadata budget exhausted");
  return nullptr;
}

}  // namespace zvec
