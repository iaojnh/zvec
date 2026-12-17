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
#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <arrow/builder.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/byte_size.h>
#include <parquet/arrow/schema.h>
#include <parquet/column_writer.h>
#include <parquet/file_writer.h>
#include <parquet/metadata.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/constants.h"
#include "db/index/storage/base_forward_store.h"
#include "parquet_memory_pool.h"
#include "parquet_write_batch.h"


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
    : cache_(ailego::ConditionalBudgetedAllocator<Doc>(format ==
                                                       FileFormat::PARQUET)),
      batches_(ailego::ConditionalBudgetedAllocator<RecordBatchPtr>(
          format == FileFormat::PARQUET)),
      schema_(collection_schema),
      path_(path),
      format_(format),
      max_cache_size_(
          format == FileFormat::PARQUET
              ? std::min<size_t>(max_buffer_size / 100,
                                 detail::ParquetBatchWriter::target_bytes())
              : max_buffer_size / 100),
      max_buffer_size_(max_buffer_size) {
  if (format_ == FileFormat::IPC) cache_.reserve(128);
}

Status MemForwardStore::open() {
  arrow::FieldVector fields;
  auto status = ConvertCollectionSchemaToArrowFields(schema_, &fields);
  if (!status.ok()) {
    return Status::InternalError("convert schema to arrow fields failed ",
                                 status.ToString());
  }
  physic_schema_ = arrow::schema(fields);
  return open_writer();
}

// Normal checkpoints and private WAL replay use the same column encoder.
// Live writes retain their input for reads and retry. Recovery can transfer
// ownership and release each source column before assembling its last page.
struct MemForwardStore::ParquetEncoder {
  static constexpr int64_t kWindow = 4096;
  static constexpr int64_t kMaxRows = 8192;
  const int64_t target = detail::ParquetBatchWriter::target_bytes();

  arrow::Status open(std::shared_ptr<arrow::io::OutputStream> sink,
                     const arrow::Schema &schema) {
    out = std::move(sink);
    parquet::WriterProperties::Builder builder;
    builder.memory_pool(detail::parquet_memory_pool());
    builder.disable_dictionary();
    builder.disable_write_page_index();
    builder.write_batch_size(32);
    builder.data_pagesize(detail::ParquetBatchWriter::kPageBytes);
    regular = builder.build();
    // A large indivisible value can exceed a page. Defer assembly until
    // Close and avoid a second full-size copy in min/max statistics.
    builder.disable_statistics();
    builder.data_pagesize(std::numeric_limits<int32_t>::max());
    deferred = builder.build();
    ARROW_RETURN_NOT_OK(
        parquet::arrow::ToParquetSchema(&schema, *regular, &descr));
    if (descr->num_columns() != schema.num_fields())
      return arrow::Status::Invalid("Expected one leaf per forward field");
    PARQUET_CATCH_NOT_OK(
        metadata = parquet::FileMetaDataBuilder::Make(descr.get(), regular));
    return out->Write(parquet::kParquetMagic, sizeof(parquet::kParquetMagic));
  }

  // Forward schema fields have one primitive leaf, optionally repeated.
  // Limit the level window even within one row. A continuing list starts
  // with repetition level one, regardless of page or window boundaries.
  static arrow::Status write_column(parquet::ColumnWriter &writer,
                                    const arrow::Array &column,
                                    parquet::ArrowWriteContext &ctx) {
    const auto *desc = writer.descr();
    const int16_t present = desc->max_definition_level();
    if (!present)
      return writer.WriteArrow(nullptr, nullptr, column.length(), column, &ctx,
                               false);
    const auto *list = dynamic_cast<const arrow::ListArray *>(&column);
    if (desc->max_repetition_level() != (list ? 1 : 0))
      return arrow::Status::Invalid("Unsupported forward nesting");
    const auto &values = list ? *list->values() : column;
    const auto capacity = std::min<int64_t>(
        kWindow, list ? column.length() + values.length() : column.length());
    ailego::BudgetedVector<int16_t> def(capacity), rep(list ? capacity : 0);
    int64_t levels = 0, count = 0;
    int64_t offset = list ? list->value_offset(0) : 0;
    auto emit = [&]() -> arrow::Status {
      auto slice = values.Slice(offset, count);
      ARROW_RETURN_NOT_OK(writer.WriteArrow(
          def.data(), list ? rep.data() : nullptr, levels, *slice, &ctx, true));
      offset += count;
      levels = count = 0;
      return arrow::Status::OK();
    };
    for (int64_t row = 0; row < column.length(); ++row) {
      int64_t left = list ? list->value_length(row) : 1;
      if (!left) {
        def[levels] = column.IsNull(row) ? 0 : present - 2;
        rep[levels++] = 0;
        if (levels == capacity) ARROW_RETURN_NOT_OK(emit());
        continue;
      }
      bool first = true;
      while (left) {
        const auto n = std::min(left, capacity - levels);
        std::fill_n(def.data() + levels, n, column.IsNull(row) ? 0 : present);
        if (list) {
          std::fill_n(rep.data() + levels, n, 1);
          if (first) rep[levels] = 0;
        }
        first = false;
        count += n;
        levels += n;
        left -= n;
        if (levels == capacity) ARROW_RETURN_NOT_OK(emit());
      }
    }
    return levels ? emit() : arrow::Status::OK();
  }

  arrow::Status write(RecordBatchPtr batch) {
    if (!batch->num_rows()) return arrow::Status::OK();
    ARROW_ASSIGN_OR_RAISE(auto size, arrow::util::ReferencedBufferSize(*batch));
    // Keep splitting until the group fits or a single row remains. Release
    // the parent before encoding the final slice of a private replay batch.
    if (size > target && batch->num_rows() > 1) {
      const auto split = batch->num_rows() / 2;
      ARROW_RETURN_NOT_OK(write(batch->Slice(0, split)));
      auto tail = batch->Slice(split);
      batch.reset();
      return write(std::move(tail));
    }
    if (rows &&
        (rows + batch->num_rows() > kMaxRows || buffered + size > target))
      ARROW_RETURN_NOT_OK(finish_group());
    chunks.emplace_back(batch->columns().begin(), batch->columns().end());
    rows += batch->num_rows();
    buffered += size;
    batch.reset();
    if (buffered >= target || rows >= kMaxRows) return finish_group();
    return arrow::Status::OK();
  }

  arrow::Status finish_group() {
    if (!rows) return arrow::Status::OK();
    BEGIN_PARQUET_CATCH_EXCEPTIONS
    auto *group = metadata->AppendRowGroup();
    int64_t bytes = 0;
    for (int i = 0; i < descr->num_columns(); ++i) {
      auto *chunk = group->NextColumnChunk();
      // Defer only a single wide cell whose levels fit in one window.
      // Long repeated runs must keep draining into bounded pages.
      bool delay = false;
      if (rows == 1 && buffered > target) {
        const auto &cell = *chunks.front()[i];
        const auto *list = dynamic_cast<const arrow::ListArray *>(&cell);
        ARROW_ASSIGN_OR_RAISE(auto bytes_in_cell,
                              arrow::util::ReferencedBufferSize(cell));
        delay = bytes_in_cell > target &&
                (!list || list->value_length(0) <= kWindow);
      }
      const auto &props = delay ? deferred : regular;
      auto pager =
          parquet::PageWriter::Open(out, parquet::Compression::UNCOMPRESSED,
                                    chunk, -1, -1, props->memory_pool());
      auto writer =
          parquet::ColumnWriter::Make(chunk, std::move(pager), props.get());
      auto arrow_props = parquet::default_arrow_writer_properties();
      parquet::ArrowWriteContext ctx(props->memory_pool(), arrow_props.get());
      for (auto &columns : chunks) {
        ARROW_RETURN_NOT_OK(write_column(*writer, *columns[i], ctx));
        columns[i].reset();
      }
      if (writer->rows_written() != rows)
        return arrow::Status::Invalid("Forward column row count mismatch");
      bytes += writer->Close();
    }
    group->set_num_rows(rows);
    group->Finish(bytes);
    chunks.clear();
    rows = buffered = 0;
    END_PARQUET_CATCH_EXCEPTIONS
    return arrow::Status::OK();
  }

  arrow::Status close() {
    ARROW_RETURN_NOT_OK(finish_group());
    PARQUET_CATCH_NOT_OK(
        parquet::WriteFileMetaData(*metadata->Finish(), out.get()));
    return out->Close();
  }

  int64_t rows = 0;
  int64_t buffered = 0;
  ailego::BudgetedVector<ailego::BudgetedVector<std::shared_ptr<arrow::Array>>>
      chunks;
  std::shared_ptr<arrow::io::OutputStream> out;
  std::shared_ptr<parquet::SchemaDescriptor> descr;
  std::shared_ptr<parquet::WriterProperties> regular, deferred;
  std::unique_ptr<parquet::FileMetaDataBuilder> metadata;
};

Status MemForwardStore::open_writer() {
  if (format_ == FileFormat::PARQUET) {
    auto out = arrow::io::FileOutputStream::Open(path_);
    if (!out.ok()) return ForwardWriteFailure(out.status());
    auto encoder = std::make_shared<ParquetEncoder>();
    auto status = encoder->open(*out, *physic_schema_);
    if (!status.ok()) return ForwardWriteFailure(status);
    encoder_ = std::move(encoder);
    return Status::OK();
  }
  auto result = ChunkedFileWriter::OpenChecked(path_, physic_schema_, format_);
  if (!result.ok()) return ForwardWriteFailure(result.status());
  writer_ = std::move(result).ValueOrDie();
  return Status::OK();
}

RecordBatchBuilderPtr MemForwardStore::create_builder(bool writing) {
  auto *pool = writing && format_ == FileFormat::PARQUET
                   ? detail::parquet_memory_pool()
                   : arrow::default_memory_pool();
  auto result = arrow::RecordBatchBuilder::Make(physic_schema_, pool);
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
    const auto it = doc.fields_.find(field->name());
    const auto *value = it == doc.fields_.end() ? nullptr : &it->second;
    ARROW_RETURN_NOT_OK(AppendFieldValueToBuilder(value, field, builder));
  }
  return arrow::Status::OK();
}

arrow::Status MemForwardStore::convert_to_builder(
    RecordBatchBuilderPtr &rb_builder, const Doc *incoming, bool writing) {
  if (!rb_builder)
    return arrow::Status::OutOfMemory("Cannot allocate forward builder");
  // A logical shrink by Arrow keeps the original allocation charged in the
  // Parquet pool. Size variable-width buffers once, before appending values.
  if (writing && format_ == FileFormat::PARQUET) {
    for (int i = 1; i < physic_schema_->num_fields(); ++i) {
      const auto &field = physic_schema_->field(i);
      if (field->type()->id() != arrow::Type::STRING &&
          field->type()->id() != arrow::Type::BINARY)
        continue;
      auto length = [&](const Doc &doc) -> size_t {
        if (i == 1) return doc.pk_ref().size();
        auto it = doc.fields_.find(field->name());
        if (it == doc.fields_.end()) return 0;
        const auto *value = std::get_if<std::string>(&it->second);
        return value ? value->size() : 0;
      };
      int64_t bytes = incoming ? length(*incoming) : 0;
      for (const auto &doc : cache_) bytes += length(doc);
      auto *builder =
          static_cast<arrow::BinaryBuilder *>(rb_builder->GetField(i));
      ARROW_RETURN_NOT_OK(builder->ReserveData(bytes));
    }
  }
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

Result<MemForwardStore::Pending> MemForwardStore::prepare_insert(
    const Doc &doc, uint64_t doc_id) try {
  auto prepared = std::make_unique<PreparedInsert>(cache_mtx_);
  if (finalized_)
    return tl::make_unexpected(
        Status::FailedPrecondition("Forward file has been finalized"));
  // A replayed Doc has different container capacities. Only WAL-stable
  // quantities may determine which rows are grouped into an Arrow batch.
  const size_t bytes = format_ == FileFormat::PARQUET
                           ? doc.serialized_size() + sizeof(Doc)
                           : doc.memory_usage();
  if (bytes > std::numeric_limits<size_t>::max() - total_cache_bytes_)
    throw std::bad_alloc();
  prepared->cache_bytes = total_cache_bytes_ + bytes;
  if (prepared->cache_bytes < max_cache_size_ &&
      (format_ != FileFormat::PARQUET ||
       cache_.size() + 1 < ParquetEncoder::kMaxRows)) {
    if (format_ == FileFormat::PARQUET) {
      // The vector allocator charges the Doc slots. Charge the projected
      // fields separately, including nodes omitted by memory_usage().
      const auto &fields = physic_schema_->fields();
      auto payload_bytes = [](const Doc &row) {
        return row.memory_usage() - sizeof(Doc) +
               row.fields_.size() * sizeof(decltype(row.fields_)::value_type);
      };
      const size_t payload = payload_bytes(doc);
      detail::reclaim_parquet_budget(payload);
      prepared->memory.add_for_allocation<false>(payload, [&] {
        prepared->doc.set_pk(doc.pk_ref());
        prepared->doc.set_score(doc.score());
        prepared->doc.set_operator(doc.get_operator());
        for (size_t i = 2; i < fields.size(); ++i) {
          const auto it = doc.fields_.find(fields[i]->name());
          if (it != doc.fields_.end()) prepared->doc.fields_.insert(*it);
        }
      });
      prepared->memory.retain_at_most(payload_bytes(prepared->doc));
    } else {
      prepared->doc = doc;
    }
    prepared->doc.set_doc_id(doc_id);
    if (cache_.size() == cache_.capacity())
      cache_.reserve(std::max(cache_.size() + 1, cache_.capacity() * 2));
    return prepared;
  }
  if (batches_.size() == batches_.capacity())
    batches_.reserve(std::max(batches_.size() + 1, batches_.capacity() * 2));
  auto rb_builder = create_builder(/*writing=*/true);
  auto status = convert_to_builder(rb_builder, &doc, /*writing=*/true);
  if (status.ok()) status = append_doc_to_builder(doc, rb_builder, doc_id);
  if (!status.ok()) return tl::make_unexpected(ForwardWriteFailure(status));
  auto result = rb_builder->Flush(false);
  if (!result.ok())
    return tl::make_unexpected(ForwardWriteFailure(result.status()));
  prepared->batch = std::move(result).ValueOrDie();
  prepared->oversized = format_ == FileFormat::PARQUET &&
                        bytes > detail::ParquetBatchWriter::target_bytes();
  prepared->batch_bytes = format_ == FileFormat::PARQUET
                              ? arrow::util::TotalBufferSize(*prepared->batch)
                              : MemorySize(*prepared->batch);
  if (prepared->batch_bytes >
      std::numeric_limits<size_t>::max() - total_rb_bytes_)
    throw std::bad_alloc();
  return prepared;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(
      Status(StatusCode::RESOURCE_EXHAUSTED,
             "Insufficient forward write buffer budget"));
}

Status MemForwardStore::check_flush_workspace(const PreparedInsert *row,
                                              size_t wal_bytes) const try {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (!budget.capacity()) return Status::OK();
  // Keep a bounded working set for normal groups. Only one column, its
  // encoder and its page are live at once. Cache conversion and footer
  // reads happen separately. During replay the raw and decoded row overlap.
  using Writer = detail::ParquetBatchWriter;
  const uint64_t columns = physic_schema_->num_fields();
  const uint64_t groups = batches_.size() + 1;
  const uint64_t footer = (8 << 10) + groups * columns * (5 * 4096);
  const uint64_t tail =
      row ? (row->batch ? 0 : row->cache_bytes) : total_cache_bytes_;
  const uint64_t bounded =
      std::min<uint64_t>(Writer::target_bytes(),
                         total_rb_bytes_ + tail + (row ? row->batch_bytes : 0));
  const uint64_t conversion = 3 * tail + columns * Writer::kPageBytes;
  // This is an early rotation watermark for bounded groups only. Oversized
  // rows have their own empty block and must pass the actual encoding below.
  const uint64_t encoding =
      row && row->oversized ? 0 : 6 * bounded + Writer::kPageBytes;
  const uint64_t needed =
      std::max<uint64_t>({encoding, conversion, footer, wal_bytes});
  if (budget.available() < needed) detail::reclaim_parquet_budget(needed);
  if (budget.available() < needed || (row && row->oversized && num_rows_)) {
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Insufficient workspace to flush buffered write");
  }
  if (!row || !row->oversized) return Status::OK();

  // No size multiplier can predict an indivisible row's peak. Isolate it
  // between checkpoints and run the actual encoder before WAL append.
  // The discard sink retains no output. The input and WAL stay charged.
  ParquetEncoder trial;
  auto status = trial.open(std::make_shared<arrow::io::MockOutputStream>(),
                           *physic_schema_);
  if (status.ok()) status = trial.write(row->batch);
  if (status.ok()) status = trial.close();
  return status.ok() ? Status::OK() : ForwardWriteFailure(status);
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient memory for forward encoding");
}

void MemForwardStore::commit_insert(Pending prepared) {
  if (prepared->batch) {
    oversized_ |= prepared->oversized;
    total_rb_bytes_ += prepared->batch_bytes;
    batches_.push_back(std::move(prepared->batch));
    cache_.clear();
    cache_memory_.retain_at_most(0);
    total_cache_bytes_ = 0;
  } else {
    cache_.emplace_back(std::move(prepared->doc));
    cache_memory_.absorb(std::move(prepared->memory));
    total_cache_bytes_ = prepared->cache_bytes;
  }
  ++num_rows_;
}

arrow::Result<RecordBatchPtr> MemForwardStore::convert_to_record_batch(
    bool writing) {
  auto rb_builder = create_builder(writing);
  ARROW_RETURN_NOT_OK(convert_to_builder(rb_builder, nullptr, writing));
  ARROW_ASSIGN_OR_RAISE(auto batch, rb_builder->Flush(false));
  return batch;
}

bool MemForwardStore::locate_single_source(const std::vector<int> &indices,
                                           RecordBatchPtr *source,
                                           std::vector<int> *local_rows) {
  if (indices.empty()) {
    return false;
  }
  for (int idx : indices) {
    if (idx < 0) {
      return false;
    }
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
      local_rows->clear();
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
  // Build a batch out of just the requested cache rows.
  auto rb_builder = create_builder();
  if (rb_builder == nullptr) {
    return false;
  }
  for (int idx : indices) {
    if (!append_doc_to_builder(cache_[static_cast<size_t>(idx - base)],
                               rb_builder)
             .ok()) {
      return false;
    }
  }
  auto result = rb_builder->Flush(false);
  if (!result.ok()) {
    return false;
  }
  *source = result.ValueOrDie();
  local_rows->clear();
  for (size_t i = 0; i < indices.size(); ++i) {
    local_rows->push_back(static_cast<int>(i));
  }
  return true;
}

arrow::Result<TablePtr> MemForwardStore::apply_row_and_column_selection(
    const TablePtr &table, const std::vector<int> &indices,
    const std::vector<std::string> &columns) {
  // Take may concatenate chunks. Project first so it only copies requested
  // columns while the query holds the collection read lock.
  TablePtr selected_table = table;
  std::vector<int> column_indices;
  for (const auto &column_name : columns) {
    if (column_name == LOCAL_ROW_ID) continue;
    int index = table->schema()->GetFieldIndex(column_name);
    if (index == -1) {
      return arrow::Status::Invalid("Missing or ambiguous column '",
                                    column_name, "' in forward store table");
    }
    column_indices.push_back(index);
  }
  if (!column_indices.empty()) {
    ARROW_ASSIGN_OR_RAISE(selected_table, table->SelectColumns(column_indices));
  }
  if (indices.empty()) {
    return selected_table;
  }

  arrow::Int32Builder builder;
  ARROW_RETURN_NOT_OK(builder.AppendValues(indices));
  ARROW_ASSIGN_OR_RAISE(auto index_array, builder.Finish());
  ARROW_ASSIGN_OR_RAISE(auto result,
                        arrow::compute::Take(selected_table, index_array));
  return result.table();
}

arrow::Result<TablePtr> MemForwardStore::convert_to_table(
    const std::vector<std::string> &columns, const std::vector<int> &indices) {
  // Fast path: when every requested row sits in one source, only that source is
  // materialised, so point fetches do not grow with the store's size.
  RecordBatchPtr single_source;
  std::vector<int> single_rows;
  if (locate_single_source(indices, &single_source, &single_rows)) {
    ARROW_ASSIGN_OR_RAISE(auto single_table, arrow::Table::FromRecordBatches(
                                                 {std::move(single_source)}));
    return apply_row_and_column_selection(single_table, single_rows, columns);
  }

  std::shared_ptr<arrow::RecordBatch> batch;
  ARROW_ASSIGN_OR_RAISE(batch, convert_to_record_batch());
  std::vector<RecordBatchPtr> all_batches(batches_.begin(), batches_.end());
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

Status MemForwardStore::drain_replay_batches() {
  // Only private replay can release input before a checkpoint. A failed
  // Open abandons the file and retries from the original WAL.
  std::lock_guard lock(cache_mtx_);
  auto status = flush_locked(/*consume=*/true);
  batches_.clear();
  flushed_batches_ = 0;
  total_rb_bytes_ = 0;
  oversized_ = false;
  return status;
}

Status MemForwardStore::flush_locked(bool consume) try {
  if (finalized_ || (cache_.empty() && flushed_batches_ == batches_.size())) {
    return Status::OK();
  }

  if (!writer_ && !encoder_) {
    auto opened = open_writer();
    if (!opened.ok()) return opened;
  }

  if (!cache_.empty()) {
    auto result = convert_to_record_batch(/*writing=*/true);
    if (!result.ok()) return ForwardWriteFailure(result.status());
    auto cache_batch = std::move(result).ValueOrDie();
    const size_t bytes = format_ == FileFormat::PARQUET
                             ? arrow::util::TotalBufferSize(*cache_batch)
                             : MemorySize(*cache_batch);
    if (bytes > std::numeric_limits<size_t>::max() - total_rb_bytes_) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    "Forward batch size exceeds address space");
    }
    batches_.push_back(std::move(cache_batch));
    total_rb_bytes_ += bytes;
    cache_.clear();
    cache_memory_.retain_at_most(0);
    total_cache_bytes_ = 0;
  }

  if (format_ == FileFormat::PARQUET) {
    while (flushed_batches_ < batches_.size()) {
      auto &batch = batches_[flushed_batches_];
      auto status = encoder_->write(consume ? std::move(batch) : batch);
      if (!status.ok()) {
        reset_writer();
        return ForwardWriteFailure(status);
      }
      ++flushed_batches_;
    }
    if (!consume) {
      auto status = encoder_->finish_group();
      if (!status.ok()) {
        reset_writer();
        return ForwardWriteFailure(status);
      }
    }
    return Status::OK();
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
        return Status::InternalError("failed to write RecordBatch to file: ",
                                     status.ToString());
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
  if (format_ != FileFormat::PARQUET) return;
  // A failed encoding or write may have consumed part of an input batch.
  // The file is still unpublished. Replay all retained batches on retry.
  encoder_.reset();
  flushed_batches_ = 0;
}

Status MemForwardStore::close(bool keep_batches) {
  std::lock_guard lock(cache_mtx_);
  try {
    auto s = flush_locked();
    if (!s.ok()) return s;
    if (encoder_ || writer_) {
      auto status = encoder_ ? encoder_->close() : writer_->close();
      if (!status.ok()) {
        reset_writer();
        return ForwardWriteFailure(status);
      }
      encoder_.reset();
      writer_.reset();
      finalized_ = true;
    }
    if (!keep_batches) {
      batches_.clear();
      cache_.clear();
      cache_memory_.retain_at_most(0);
    }
    return Status::OK();
  } catch (const std::bad_alloc &) {
    reset_writer();
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Insufficient memory to close forward store");
  }
}

TablePtr MemForwardStore::get_table() {
  std::shared_lock<std::shared_mutex> lock(cache_mtx_);
  std::shared_ptr<arrow::RecordBatch> batch =
      convert_to_record_batch().ValueOrDie();
  std::vector<RecordBatchPtr> all_batches(batches_.begin(), batches_.end());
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
    arrow::UInt64Builder builder;

    std::vector<uint64_t> indices_i64(indices.begin(), indices.end());
    auto status = builder.AppendValues(indices_i64);

    if (!status.ok()) {
      LOG_ERROR("failed to append rowid values: %s", status.ToString().c_str());
      return nullptr;
    }

    status = builder.Finish(&rowid_array);
    if (!status.ok()) {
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
    auto scalar_result = array->GetScalar(0);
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
