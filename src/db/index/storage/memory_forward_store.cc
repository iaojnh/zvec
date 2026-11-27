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

#include "memory_forward_store.h"
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <arrow/builder.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/util/async_generator.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/constants.h"
#include "db/common/typedef.h"
#include "db/index/storage/base_forward_store.h"
#include "fetch_memory.h"
#include "parquet_memory_pool.h"


namespace zvec {
namespace {

Status ForwardWriteFailure(const arrow::Status &status) {
  return Status(status.IsOutOfMemory() ? StatusCode::RESOURCE_EXHAUSTED
                                       : StatusCode::INTERNAL_ERROR,
                status.ToString());
}

}  // namespace

MemForwardStore::MemForwardStore(
    const std::shared_ptr<CollectionSchema> &collection_schema,
    const std::string &path, const FileFormat format,
    const uint32_t max_buffer_size)
    : cache_memory_(format == FileFormat::PARQUET
                        ? &detail::SharedResultMemoryAllowance()
                        : nullptr),
      schema_(collection_schema),
      path_(path),
      format_(format),
      max_cache_size_(max_buffer_size / 100),
      max_buffer_size_(max_buffer_size) {
  cache_memory_bytes_ = 128 * sizeof(Doc);
  cache_memory_.add(cache_memory_bytes_);
  cache_.reserve(128);
}

Status MemForwardStore::open() {
  arrow::FieldVector fields;
  auto status = ConvertCollectionSchemaToArrowFields(schema_, &fields);
  if (!status.ok()) {
    return Status::InternalError("convert schema to arrow fields failed ",
                                 status.ToString());
  }
  physic_schema_ = arrow::schema(fields);
  // Initialize file writer
  writer_ = ChunkedFileWriter::Open(path_, physic_schema_, format_);
  if (!writer_) {
    return Status::InternalError("failed to open forward store writer at [",
                                 path_, "]");
  }
  return Status::OK();
}

arrow::MemoryPool *MemForwardStore::query_memory_pool() const {
  return format_ == FileFormat::PARQUET ? detail::GetParquetMemoryPool().get()
                                        : arrow::default_memory_pool();
}

RecordBatchBuilderPtr MemForwardStore::create_builder(bool query) {
  auto result = arrow::RecordBatchBuilder::Make(
      physic_schema_, query || format_ == FileFormat::PARQUET
                          ? query_memory_pool()
                          : arrow::default_memory_pool());
  if (!result.ok()) {
    LOG_ERROR("failed to create RecordBatchBuilder: %s",
              result.status().ToString().c_str());
    return nullptr;
  }
  return std::move(result.ValueOrDie());
}


bool MemForwardStore::validate(const std::vector<std::string> &columns) const {
  if (columns.empty()) {
    LOG_ERROR("empty columns");
    return false;
  }
  for (auto &column : columns) {
    if (column == LOCAL_ROW_ID) {
      continue;
    }
    if (physic_schema_->GetFieldIndex(column) == -1) {
      LOG_ERROR("validate failed. unknown column: %s", column.c_str());
      return false;
    }
  }
  return true;
}


// Notice: This function just convert the docs to arrow::ArrayBuilder, not clean
// the cache_.
arrow::Status MemForwardStore::append_doc_to_builder(
    const Doc &doc, RecordBatchBuilderPtr &rb_builder,
    std::optional<uint64_t> doc_id) {
  auto &fields = physic_schema_->fields();

  // global doc_id
  auto gid_builder =
      dynamic_cast<arrow::UInt64Builder *>(rb_builder->GetField(0));
  ARROW_RETURN_NOT_OK(gid_builder->Append(doc_id.value_or(doc.doc_id())));

  // user id(pk)
  auto uid_builder =
      dynamic_cast<arrow::StringBuilder *>(rb_builder->GetField(1));
  ARROW_RETURN_NOT_OK(uid_builder->Append(doc.pk_ref()));

  // other fields
  for (size_t idx = 2; idx < fields.size(); ++idx) {
    auto field = fields[idx];
    auto builder = rb_builder->GetField(idx);
    ARROW_RETURN_NOT_OK(AppendFieldValueToBuilder(doc, field, builder));
  }
  return arrow::Status::OK();
}

arrow::Status MemForwardStore::convert_to_builder(
    RecordBatchBuilderPtr &rb_builder) {
  if (!rb_builder)
    return arrow::Status::OutOfMemory("Cannot allocate forward builder");
  for (const auto &doc : cache_) {
    ARROW_RETURN_NOT_OK(append_doc_to_builder(doc, rb_builder));
  }
  return arrow::Status::OK();
}

Status MemForwardStore::insert(const Doc &doc) {
  auto prepared = prepare_insert(doc, doc.doc_id());
  if (!prepared) return prepared.error();
  commit_insert(std::move(*prepared));
  return Status::OK();
}

Result<std::unique_ptr<MemForwardStore::PreparedInsert>>
MemForwardStore::prepare_insert(const Doc &doc, uint64_t doc_id) try {
  auto prepared = std::make_unique<PreparedInsert>(cache_mtx_);
  if (finalized_)
    return tl::make_unexpected(
        Status::FailedPrecondition("Forward file has been finalized"));
  const size_t bytes = doc.memory_usage();
  if (bytes > std::numeric_limits<size_t>::max() - total_cache_bytes_)
    throw std::bad_alloc();
  prepared->cache_bytes = total_cache_bytes_ + bytes;
  if (prepared->cache_bytes < max_cache_size_) {
    const size_t capacity =
        cache_.size() == cache_.capacity()
            ? std::max(cache_.size() + 1, cache_.capacity() * 2)
            : cache_.capacity();
    if (capacity >
        (std::numeric_limits<size_t>::max() - prepared->cache_bytes) /
            sizeof(Doc))
      throw std::bad_alloc();
    const size_t target = prepared->cache_bytes + capacity * sizeof(Doc);
    const size_t new_capacity_bytes =
        capacity == cache_.capacity() ? 0 : capacity * sizeof(Doc);
    cache_memory_.add(
        target > cache_memory_bytes_ ? target - cache_memory_bytes_ : 0,
        bytes + new_capacity_bytes);
    cache_memory_bytes_ = std::max(cache_memory_bytes_, target);
    // The forward schema excludes vectors: copying the complete Doc clones
    // vector payloads that are written separately by the vector indexer.
    // Select by field name, not Value type (scalar arrays can share a vector
    // representation). Keep the existing conservative admission/fullness
    // estimate so this change cannot enlarge batches or spend more budget.
    prepared->doc.set_pk(doc.pk_ref());
    prepared->doc.set_score(doc.score());
    prepared->doc.set_operator(doc.get_operator());
    prepared->doc.set_doc_id(doc_id);
    const auto &fields = physic_schema_->fields();
    for (size_t i = 2; i < fields.size(); ++i) {
      prepared->doc.copy_field_from(doc, fields[i]->name());
    }
    if (cache_.size() == cache_.capacity()) cache_.reserve(capacity);
    return prepared;
  }
  if (batches_.size() == batches_.capacity())
    batches_.reserve(std::max(batches_.size() + 1, batches_.capacity() * 2));
  auto rb_builder = create_builder();
  auto status = convert_to_builder(rb_builder);
  if (status.ok()) status = append_doc_to_builder(doc, rb_builder, doc_id);
  if (!status.ok())
    return tl::make_unexpected(Status(status.IsOutOfMemory()
                                          ? StatusCode::RESOURCE_EXHAUSTED
                                          : StatusCode::INTERNAL_ERROR,
                                      status.ToString()));
  auto result = rb_builder->Flush(false);
  if (!result.ok())
    return tl::make_unexpected(Status(result.status().IsOutOfMemory()
                                          ? StatusCode::RESOURCE_EXHAUSTED
                                          : StatusCode::INTERNAL_ERROR,
                                      result.status().ToString()));
  prepared->batch = std::move(result).ValueOrDie();
  prepared->batch_bytes = static_cast<size_t>(MemorySize(*prepared->batch));
  if (prepared->batch_bytes >
      std::numeric_limits<size_t>::max() - total_rb_bytes_)
    throw std::bad_alloc();
  return prepared;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(
      Status(StatusCode::RESOURCE_EXHAUSTED,
             "Insufficient forward write buffer budget"));
}

void MemForwardStore::commit_insert(std::unique_ptr<PreparedInsert> prepared) {
  if (prepared->batch) {
    total_rb_bytes_ += prepared->batch_bytes;
    batches_.push_back(std::move(prepared->batch));
    cache_.clear();
    total_cache_bytes_ = 0;
  } else {
    cache_.emplace_back(std::move(prepared->doc));
    total_cache_bytes_ = prepared->cache_bytes;
  }
  ++num_rows_;
}

arrow::Result<RecordBatchPtr> MemForwardStore::convert_to_record_batch(
    bool query) {
  auto rb_builder = create_builder(query);
  ARROW_RETURN_NOT_OK(convert_to_builder(rb_builder));
  ARROW_ASSIGN_OR_RAISE(auto batch, rb_builder->Flush(false));
  return batch;
}

arrow::Result<bool> MemForwardStore::locate_single_source(
    const std::vector<int> &indices, RecordBatchPtr *source,
    std::vector<int> *local_rows, ailego::MemoryReservation &row_memory) {
  if (indices.empty()) {
    return false;
  }

  // Row ids run over batches_ in order and then over the not-yet-batched
  // cache_, matching the order the full-store path below builds.
  int64_t base = 0;
  for (const auto &batch : batches_) {
    if (indices[0] < base + batch->num_rows()) {
      for (int idx : indices) {
        if (idx < base || idx >= base + batch->num_rows()) {
          return false;  // spans more than this batch
        }
      }
      ailego::ReserveVectorCapacity(*local_rows, row_memory, indices.size());
      for (int idx : indices) {
        local_rows->push_back(static_cast<int>(idx - base));
      }
      *source = batch;
      return true;
    }
    base += batch->num_rows();
  }

  for (int idx : indices) {
    if (idx < base || static_cast<size_t>(idx - base) >= cache_.size()) {
      return false;
    }
  }
  // Only a request spanning different sources may take the full-store
  // path. Propagate allocation refusal from this smaller, point-fetch path.
  ailego::ReserveVectorCapacity(*local_rows, row_memory, indices.size());
  ARROW_ASSIGN_OR_RAISE(auto builder, arrow::RecordBatchBuilder::Make(
                                          physic_schema_, query_memory_pool()));
  RecordBatchBuilderPtr rb_builder = std::move(builder);
  for (int idx : indices) {
    ARROW_RETURN_NOT_OK(append_doc_to_builder(
        cache_[static_cast<size_t>(idx - base)], rb_builder));
  }
  ARROW_ASSIGN_OR_RAISE(*source, rb_builder->Flush(false));
  for (size_t i = 0; i < indices.size(); ++i) {
    local_rows->push_back(static_cast<int>(i));
  }
  return true;
}

arrow::Result<TablePtr> MemForwardStore::apply_row_and_column_selection(
    const TablePtr &table, const std::vector<int> &indices,
    const std::vector<std::string> &columns) {
  std::shared_ptr<arrow::Table> filtered_table = table;
  // Project before Take: copying all payload columns for an ID-only fetch
  // multiplies memory by concurrent readers without improving the result.
  if (!columns.empty()) {
    std::vector<int> column_indices;
    for (const auto &name : columns) {
      if (name == LOCAL_ROW_ID) continue;
      const int column = table->schema()->GetFieldIndex(name);
      if (column < 0) {
        return arrow::Status::Invalid("Missing or ambiguous column '", name,
                                      "' in forward store table");
      }
      column_indices.push_back(column);
    }
    ARROW_ASSIGN_OR_RAISE(filtered_table, table->SelectColumns(column_indices));
  }
  if (!indices.empty()) {
    // Filter rows by indices if provided
    std::shared_ptr<arrow::Array> index_array;
    arrow::Int32Builder builder(query_memory_pool());
    ARROW_RETURN_NOT_OK(builder.AppendValues(indices));
    ARROW_RETURN_NOT_OK(builder.Finish(&index_array));

    arrow::Datum input_datum(filtered_table);
    arrow::Datum index_datum(index_array);

    arrow::compute::ExecContext ctx(query_memory_pool());
    arrow::Datum result_datum;
    ARROW_ASSIGN_OR_RAISE(
        result_datum,
        arrow::compute::Take(input_datum, index_datum,
                             arrow::compute::TakeOptions::Defaults(), &ctx));
    filtered_table = result_datum.table();
  }

  return filtered_table;
}

arrow::Result<TablePtr> MemForwardStore::convert_to_table(
    const std::vector<std::string> &columns, const std::vector<int> &indices) {
  for (int row : indices) {
    if (row < 0 || static_cast<uint32_t>(row) >= num_rows_)
      return arrow::Status::IndexError("Invalid forward row: ", row);
  }
  // Fast path: when every requested row sits in one source, only that source is
  // materialised, so point fetches do not grow with the store's size.
  RecordBatchPtr single_source;
  ailego::MemoryReservation row_memory;
  std::vector<int> single_rows;
  ARROW_ASSIGN_OR_RAISE(
      const bool single,
      locate_single_source(indices, &single_source, &single_rows, row_memory));
  if (single) {
    ARROW_ASSIGN_OR_RAISE(auto single_table, arrow::Table::FromRecordBatches(
                                                 {std::move(single_source)}));
    return apply_row_and_column_selection(single_table, single_rows, columns);
  }

  std::shared_ptr<arrow::RecordBatch> batch;
  ARROW_ASSIGN_OR_RAISE(batch, convert_to_record_batch(/*query=*/true));
  std::vector<std::shared_ptr<arrow::RecordBatch>> all_batches = batches_;
  if (batch->num_rows() > 0) {
    all_batches.push_back(batch);
  }

  if (all_batches.empty()) {
    return arrow::Table::MakeEmpty(physic_schema_, nullptr);
  }

  // Combine all batches into a single table
  std::shared_ptr<arrow::Table> combined_table;
  ARROW_ASSIGN_OR_RAISE(combined_table,
                        arrow::Table::FromRecordBatches(all_batches));

  return apply_row_and_column_selection(combined_table, indices, columns);
}

Status MemForwardStore::flush() {
  std::lock_guard lock(cache_mtx_);
  return flush_locked();
}

Status MemForwardStore::flush_locked() try {
  if (finalized_ || (cache_.empty() && batches_.empty())) {
    return Status::OK();
  }

  if (!writer_) {
    writer_ = ChunkedFileWriter::Open(path_, physic_schema_, format_);
    if (!writer_) {
      return Status::InternalError("Failed to reopen forward writer: ", path_);
    }
  }

  if (!cache_.empty()) {
    auto result = convert_to_record_batch();
    if (!result.ok()) return ForwardWriteFailure(result.status());
    auto cache_batch = std::move(result).ValueOrDie();
    const size_t bytes = static_cast<size_t>(MemorySize(*cache_batch));
    if (bytes > std::numeric_limits<size_t>::max() - total_rb_bytes_) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    "Forward batch size exceeds address space");
    }
    batches_.push_back(std::move(cache_batch));
    total_rb_bytes_ += bytes;
    cache_.clear();
    total_cache_bytes_ = 0;
  }

  bool has_incr = false;
  size_t start_index = flushed_batches_;

  while (start_index < batches_.size()) {
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches_to_merge;
    int64_t total_rows = 0;
    size_t end_index = start_index;

    while (end_index < batches_.size()) {
      auto &current_batch = batches_[end_index];
      int64_t current_rows = current_batch->num_rows();

      if (current_rows >= kMaxRecordBatchNumRows) {
        if (batches_to_merge.empty()) {
          batches_to_merge.push_back(current_batch);
          end_index++;
        }
        break;
      }

      if (!batches_to_merge.empty() &&
          total_rows + current_rows > kMaxRecordBatchNumRows) {
        break;
      }

      batches_to_merge.push_back(current_batch);
      total_rows += current_rows;
      end_index++;
    }

    if (!batches_to_merge.empty()) {
      if (format_ == FileFormat::PARQUET) {
        // The Parquet writer consumes chunked columns directly; concatenating
        // them first needlessly overlaps a full extra payload with the input.
        auto table = arrow::Table::FromRecordBatches(batches_to_merge);
        if (!table.ok()) return ForwardWriteFailure(table.status());
        auto written = writer_->write(**table);
        if (!written.ok()) {
          reset_writer();
          return ForwardWriteFailure(written);
        }
        flushed_batches_ = end_index;
        has_incr = true;
        start_index = end_index;
        continue;
      }
      std::shared_ptr<arrow::RecordBatch> batch_to_write;

      if (batches_to_merge.size() == 1) {
        batch_to_write = batches_to_merge[0];
      } else {
        std::shared_ptr<arrow::Table> table;
        auto status =
            arrow::Table::FromRecordBatches(batches_to_merge).Value(&table);
        if (!status.ok()) {
          return Status::InternalError("failed to merge batches: ",
                                       status.ToString());
        }

        auto result = table->CombineChunksToBatch();
        if (!result.ok()) {
          return Status::InternalError("failed to combine chunks: ",
                                       result.status().ToString());
        }
        batch_to_write = result.ValueOrDie();
      }

      auto status = writer_->write(*batch_to_write);
      if (!status.ok()) {
        reset_writer();
        return ForwardWriteFailure(status);
      }

      flushed_batches_ = end_index;
      has_incr = true;
    } else {
      break;
    }

    start_index = end_index;
  }

  if (has_incr) {
    LOG_INFO("successfully flushed %u batches to %s", flushed_batches_,
             path_.c_str());
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  reset_writer();
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient memory to flush forward store");
}

void MemForwardStore::reset_writer() {
  // A failed encoding or write may have consumed part of an input batch.
  // The file is still unpublished. Replay all retained batches on retry.
  writer_.reset();
  flushed_batches_ = 0;
}

Status MemForwardStore::finalize() {
  std::lock_guard lock(cache_mtx_);
  return finalize_locked();
}

Status MemForwardStore::finalize_locked() try {
  if (finalized_) return Status::OK();
  auto flushed = flush_locked();
  CHECK_RETURN_STATUS(flushed);
  if (writer_) {
    auto status = writer_->close();
    if (!status.ok()) {
      reset_writer();
      return ForwardWriteFailure(status);
    }
    writer_.reset();
  }
  finalized_ = true;
  return Status::OK();
} catch (const std::bad_alloc &) {
  reset_writer();
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient memory to finalize forward store");
}

Status MemForwardStore::close() {
  std::lock_guard lock(cache_mtx_);
  auto status = finalize_locked();
  CHECK_RETURN_STATUS(status);
  batches_.clear();
  cache_.clear();
  return Status::OK();
}

TablePtr MemForwardStore::get_table() {
  std::shared_lock<std::shared_mutex> lock(cache_mtx_);
  auto result = convert_to_record_batch(/*query=*/true);
  if (!result.ok()) return nullptr;
  auto batch = std::move(result).ValueOrDie();
  std::vector<std::shared_ptr<arrow::RecordBatch>> all_batches = batches_;
  if (batch->num_rows() > 0) {
    all_batches.push_back(batch);
  }

  if (all_batches.empty()) {
    return nullptr;
  }

  return arrow::Table::FromRecordBatches(all_batches).ValueOrDie();
}

TablePtr MemForwardStore::fetch(const std::vector<std::string> &columns,
                                const std::vector<int> &indices) {
  std::shared_lock<std::shared_mutex> lock(cache_mtx_);

  if (!validate(columns)) {
    return nullptr;
  }

  if (indices.empty()) {
    arrow::ArrayVector empty_arrays;
    auto fields = SelectFields(physic_schema_, columns);
    for (const auto &field : fields) {
      empty_arrays.push_back(arrow::MakeEmptyArray(field->type()).ValueOrDie());
    }
    return arrow::Table::Make(std::make_shared<arrow::Schema>(fields),
                              empty_arrays, 0);
  }

  bool need_local_doc_id = false;
  std::vector<std::string> data_columns;
  std::vector<bool> is_local_row_id(columns.size(), false);

  for (size_t i = 0; i < columns.size(); ++i) {
    if (columns[i] == LOCAL_ROW_ID) {
      need_local_doc_id = true;
      is_local_row_id[i] = true;
    } else {
      data_columns.push_back(columns[i]);
    }
  }

  auto result = convert_to_table(data_columns, indices);
  if (!result.ok()) {
    if (result.status().IsOutOfMemory()) throw std::bad_alloc();
    LOG_ERROR("failed to convert to table: %s",
              result.status().ToString().c_str());
    return nullptr;
  }

  auto data_table = result.ValueOrDie();
  if (!need_local_doc_id) {
    return data_table;
  }

  std::vector<std::shared_ptr<arrow::ChunkedArray>> result_columns(
      columns.size());
  std::vector<std::shared_ptr<arrow::Field>> result_fields(columns.size());

  size_t data_col_idx = 0;
  for (size_t i = 0; i < columns.size(); ++i) {
    if (is_local_row_id[i]) {
      continue;
    }

    result_columns[i] = data_table->column(data_col_idx);
    result_fields[i] = data_table->schema()->field(data_col_idx);
    data_col_idx++;
  }

  if (need_local_doc_id) {
    std::shared_ptr<arrow::Array> rowid_array;
    arrow::UInt64Builder builder(query_memory_pool());

    auto status = builder.Reserve(indices.size());

    if (!status.ok()) {
      if (status.IsOutOfMemory()) throw std::bad_alloc();
      LOG_ERROR("failed to reserve rowid values: %s",
                status.ToString().c_str());
      return nullptr;
    }
    for (int row : indices) builder.UnsafeAppend(static_cast<uint64_t>(row));

    status = builder.Finish(&rowid_array);
    if (!status.ok()) {
      if (status.IsOutOfMemory()) throw std::bad_alloc();
      LOG_ERROR("failed to finish rowid array: %s", status.ToString().c_str());
      return nullptr;
    }
    auto rowid_chunked = std::make_shared<arrow::ChunkedArray>(rowid_array);

    for (size_t i = 0; i < columns.size(); ++i) {
      if (is_local_row_id[i]) {
        result_columns[i] = rowid_chunked;
        result_fields[i] = arrow::field(LOCAL_ROW_ID, arrow::uint64());
      }
    }
  }

  auto new_schema = arrow::schema(result_fields);
  return arrow::Table::Make(new_schema, result_columns, data_table->num_rows());
}

ExecBatchPtr MemForwardStore::fetch(const std::vector<std::string> &columns,
                                    int index) {
  std::shared_lock<std::shared_mutex> lock(cache_mtx_);

  if (!validate(columns)) {
    return nullptr;
  }

  auto result = convert_to_table(columns, std::vector<int>{index});
  if (!result.ok()) {
    if (result.status().IsOutOfMemory()) throw std::bad_alloc();
    LOG_ERROR("failed to convert to table: %s",
              result.status().ToString().c_str());
    return nullptr;
  }

  auto table = result.ValueOrDie();

  // Extract scalars
  std::vector<arrow::Datum> scalars;
  scalars.reserve(columns.size());
  for (const auto &column : columns) {
    const auto &array = table->GetColumnByName(column);
    auto scalar_result = detail::FetchScalarView(*array, 0);
    if (!scalar_result.ok()) {
      LOG_ERROR("failed to get column %s scalar from array: %s", column.c_str(),
                scalar_result.status().ToString().c_str());
      return nullptr;
    }
    scalars.emplace_back(std::move(scalar_result.ValueOrDie()));
  }

  return std::make_shared<arrow::compute::ExecBatch>(std::move(scalars), 1);
}

RecordBatchReaderPtr MemForwardStore::scan(
    const std::vector<std::string> &columns) {
  std::shared_lock<std::shared_mutex> lock(cache_mtx_);

  if (!validate(columns)) {
    return nullptr;
  }

  auto result = convert_to_table(columns, {});
  if (!result.ok()) {
    LOG_ERROR("failed to convert to table: %s",
              result.status().ToString().c_str());
    return nullptr;
  }

  return std::make_shared<arrow::TableBatchReader>(result.ValueOrDie());
}

}  // namespace zvec
