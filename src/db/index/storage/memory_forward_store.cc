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
#include <arrow/util/byte_size.h>
#include <parquet/arrow/schema.h>
#include <parquet/column_writer.h>
#include <parquet/file_writer.h>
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

Status MemForwardStore::open_writer() {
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
  if (prepared->cache_bytes < max_cache_size_) {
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

bool MemForwardStore::has_flush_workspace(const PreparedInsert *row,
                                          size_t wal_bytes) const {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (!budget.capacity()) return true;

  // Measure *after* staging. The pool already accounts for the actual
  // backing of the live batches, the cache and the proposed row. Logical
  // sizes here estimate only the additional working set of a checkpoint.
  using Writer = detail::ParquetBatchWriter;
  const uint64_t batch = row ? row->batch_bytes : 0;
  const uint64_t tail =
      row ? (row->batch ? 0 : row->cache_bytes) : total_cache_bytes_;
  const uint64_t input = total_rb_bytes_ + batch + tail;
  const uint64_t target = Writer::target_bytes();
  // One oversized value cannot be split. Its enclosing batch is an upper
  // bound even for lists whose values live in child buffers.
  const uint64_t group = std::max<uint64_t>(
      std::min(target, input), std::max<uint64_t>(largest_batch_bytes_, batch));
  const uint64_t columns = physic_schema_->num_fields();
  // Plain encoding can overlap the values, assembled page, statistics and
  // the old/new buffered output during growth. The tail builder can hold
  // both old and new buffers before the Doc cache is released.
  const uint64_t encoding = 6 * group + columns * Writer::kPageBytes;
  const uint64_t conversion = 3 * tail + columns * Writer::kPageBytes;
  // The writer closes before the reader parses the footer. Allow for the
  // footer read and the reader's expanded metadata reservation per chunk.
  const uint64_t groups = 1 + 2 * input / target + num_rows_ / 8192;
  const uint64_t footer = (8 << 10) + groups * columns * (5 * 4096);
  // Replay holds both the wire payload and decoded Doc during decode.
  // One wire buffer is already live during normal admission.
  const uint64_t needed =
      std::max<uint64_t>({encoding, conversion, footer, wal_bytes});
  if (needed > budget.capacity()) return false;
  if (budget.available() < needed) detail::reclaim_parquet_budget(needed);
  return budget.available() >= needed;
}

void MemForwardStore::commit_insert(Pending prepared) {
  if (prepared->batch) {
    largest_batch_bytes_ =
        std::max(largest_batch_bytes_, prepared->batch_bytes);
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

// Older WALs may contain individual values too large to coexist with a
// buffered Parquet row group and page statistics. During private replay we
// can consume the Arrow columns: put the values into a plain encoder, drop
// the input column, then assemble its page directly into the file on Close.
// Nothing outside recovery can discard the input before a successful flush.
struct MemForwardStore::WideReplayWriter {
  arrow::Status open(const std::string &path, const arrow::Schema &schema) {
    parquet::WriterProperties::Builder builder;
    builder.memory_pool(detail::parquet_memory_pool());
    builder.disable_dictionary();
    builder.disable_statistics();
    builder.disable_write_page_index();
    // A forward batch holds at most one oversized row. Defer assembling its
    // page until the source array has been released.
    builder.data_pagesize(std::numeric_limits<int32_t>::max());
    auto properties = builder.build();
    std::shared_ptr<parquet::SchemaDescriptor> descr;
    ARROW_RETURN_NOT_OK(
        parquet::arrow::ToParquetSchema(&schema, *properties, &descr));
    ARROW_ASSIGN_OR_RAISE(out, arrow::io::FileOutputStream::Open(path));
    PARQUET_CATCH_NOT_OK(
        file = parquet::ParquetFileWriter::Open(
            out,
            std::static_pointer_cast<parquet::schema::GroupNode>(
                descr->schema_root()),
            properties));
    return arrow::Status::OK();
  }

  arrow::Status write(RecordBatchPtr batch) {
    auto schema = batch->schema();
    auto columns = batch->columns();
    batch.reset();
    BEGIN_PARQUET_CATCH_EXCEPTIONS
    auto props = parquet::default_arrow_writer_properties();
    parquet::ArrowWriteContext ctx(detail::parquet_memory_pool(), props.get());
    auto *group = file->AppendRowGroup();
    for (int i = 0; i < schema->num_fields(); ++i) {
      auto *writer = group->NextColumn();
      auto &values = columns[i];
      const bool nullable = schema->field(i)->nullable();
      ailego::BudgetedVector<int16_t> def, rep;
      int64_t count = values->length();
      bool leaf_nullable = nullable;
      if (values->type_id() == arrow::Type::LIST) {
        // Forward lists have a single nullable primitive leaf. Null and
        // empty lists each emit one level pair and no leaf value.
        const auto &list = static_cast<const arrow::ListArray &>(*values);
        leaf_nullable = true;
        for (int64_t row = 0; row < count; ++row) {
          const auto n = list.value_length(row);
          if (!n) {
            def.push_back(list.IsNull(row) ? 0 : nullable);
            rep.push_back(0);
          } else {
            def.insert(def.end(), n, nullable + 2);
            rep.push_back(0);
            rep.insert(rep.end(), n - 1, 1);
          }
        }
        count = def.size();
        values = list.values();
      } else if (nullable) {
        def.reserve(count);
        for (int64_t row = 0; row < count; ++row)
          def.push_back(values->IsValid(row));
      }
      ARROW_RETURN_NOT_OK(writer->WriteArrow(def.empty() ? nullptr : def.data(),
                                             rep.empty() ? nullptr : rep.data(),
                                             count, *values, &ctx,
                                             leaf_nullable));
      values.reset();
      writer->Close();
    }
    group->Close();
    END_PARQUET_CATCH_EXCEPTIONS
    return arrow::Status::OK();
  }

  arrow::Status close() {
    PARQUET_CATCH_NOT_OK(file->Close());
    return out->Close();
  }

  std::shared_ptr<arrow::io::FileOutputStream> out;
  std::unique_ptr<parquet::ParquetFileWriter> file;
};

Status MemForwardStore::drain_replay_batches(bool wide, bool finish) try {
  // Only called during the private replay pass. No readers can see this
  // store yet and the original WAL owns the complete retryable input.
  std::lock_guard lock(cache_mtx_);
  if (wide) {
    if (!wide_writer_) {
      writer_.reset();
      wide_writer_ = std::make_shared<WideReplayWriter>();
      auto status = wide_writer_->open(path_, *physic_schema_);
      if (!status.ok()) return ForwardWriteFailure(status);
    }
    if (!cache_.empty()) {
      auto tail = convert_to_record_batch(true);
      if (!tail.ok()) return ForwardWriteFailure(tail.status());
      batches_.push_back(std::move(tail).ValueOrDie());
      cache_.clear();
      cache_memory_.retain_at_most(0);
      total_cache_bytes_ = 0;
    }
    for (auto &batch : batches_) {
      auto status = wide_writer_->write(std::move(batch));
      if (!status.ok()) return ForwardWriteFailure(status);
    }
    if (finish) {
      auto status = wide_writer_->close();
      if (!status.ok()) return ForwardWriteFailure(status);
      wide_writer_.reset();
      finalized_ = true;
    }
  } else {
    auto status = flush_locked();
    if (!status.ok()) return status;
  }
  batches_.clear();
  flushed_batches_ = 0;
  total_rb_bytes_ = 0;
  largest_batch_bytes_ = 0;
  return Status::OK();
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient WAL replay workspace");
}

Status MemForwardStore::flush_locked() try {
  if (finalized_ || (cache_.empty() && flushed_batches_ == batches_.size())) {
    return Status::OK();
  }

  if (!writer_) {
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
    largest_batch_bytes_ = std::max(largest_batch_bytes_, bytes);
    total_rb_bytes_ += bytes;
    cache_.clear();
    cache_memory_.retain_at_most(0);
    total_cache_bytes_ = 0;
  }

  if (format_ == FileFormat::PARQUET) {
    // The writer coalesces small batches into byte-bounded row groups.
    // Avoid a full CombineChunks copy alongside the retained input.
    while (flushed_batches_ < batches_.size()) {
      auto status = writer_->write(*batches_[flushed_batches_]);
      if (!status.ok()) {
        reset_writer();
        return ForwardWriteFailure(status);
      }
      ++flushed_batches_;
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
  writer_.reset();
  flushed_batches_ = 0;
}

Status MemForwardStore::close(bool keep_batches) {
  std::lock_guard lock(cache_mtx_);
  if (wide_writer_) {
    // An incomplete private replay is discarded. It has no readers.
    wide_writer_.reset();
    batches_.clear();
    cache_.clear();
    finalized_ = true;
    return Status::OK();
  }
  try {
    auto s = flush_locked();
    if (!s.ok()) return s;
    if (writer_) {
      auto status = writer_->close();
      if (!status.ok()) {
        reset_writer();
        return ForwardWriteFailure(status);
      }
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
