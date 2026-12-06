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

#include <algorithm>
#include <arrow/api.h>
#include <zvec/db/doc_iterator.h>
#include "db/common/constants.h"
#include "db/common/parquet_read_status.h"
#include "db/common/query_result_memory.h"
#include "db/doc_iterator_internal.h"
#include "db/index/common/doc_field_converter.h"
#include "db/index/segment/filtering_reader.h"

namespace zvec {

namespace {

// Resolve and validate column indices from the reader's schema, once per
// segment reader (the schema is stable across all its batches).
Status resolve_reader_columns(DocIterator::Impl *impl,
                              const arrow::Schema &schema) {
  impl->uid_col = schema.GetFieldIndex(USER_ID);
  if (impl->uid_col < 0 ||
      schema.field(impl->uid_col)->type()->id() != arrow::Type::STRING) {
    return Status::InternalError(
        "Iterator reader is missing the string uid column");
  }
  impl->gdoc_col = schema.GetFieldIndex(GLOBAL_DOC_ID);
  if (impl->gdoc_col < 0 ||
      schema.field(impl->gdoc_col)->type()->id() != arrow::Type::UINT64) {
    return Status::InternalError(
        "Iterator reader is missing the uint64 global doc id column");
  }
  impl->row_id_col = -1;
  if (impl->include_vector && !impl->schema->vector_fields().empty()) {
    impl->row_id_col = schema.GetFieldIndex(LOCAL_ROW_ID);
    if (impl->row_id_col < 0 ||
        schema.field(impl->row_id_col)->type()->id() != arrow::Type::UINT64) {
      return Status::InternalError(
          "Iterator reader is missing the uint64 segment row-id column");
    }
  }
  impl->forward_cols.clear();
  for (const auto &field : impl->schema->forward_fields()) {
    int col = schema.GetFieldIndex(field->name());
    if (col >= 0) {
      impl->forward_cols.emplace_back(field.get(), col);
    }
  }
  return Status::OK();
}

// Materialize rows [begin, end) of the current batch column by column.
// Windows (not batches) bound doc memory, because a Parquet ReadNext
// returns a whole row group (up to ~1M rows).
Status materialize_window_once(DocIterator::Impl *impl, int64_t begin,
                               int64_t *end) try {
  const auto &batch = *impl->current_batch;
  int64_t num_rows = *end - begin;
  impl->batch_docs.clear();
  std::shared_ptr<detail::ResultMemoryAllowance::Lease> memory;
  detail::ResultMemoryAllowance::PendingCopy pending;
  if (impl->segments[impl->current_segment_index]->uses_buffer_storage()) {
    // Row limits alone do not bound string/list copies. Choose a window by
    // byte admission before materializing Docs, and retain the lease with
    // returned Docs even after the iterator advances or closes.
    memory = std::make_shared<detail::ResultMemoryAllowance::Lease>(
        &detail::SharedResultMemoryAllowance());
    while (true) {
      try {
        memory->add_pending(
            detail::EstimateQueryResult(*batch.Slice(begin, num_rows)),
            pending);
        break;
      } catch (const std::bad_alloc &) {
        if (num_rows <= 1) throw;
        num_rows = std::max<int64_t>(1, num_rows / 2);
      }
    }
    *end = begin + num_rows;
  }
  pending.start();
  impl->batch_docs.reserve(num_rows);
  for (int64_t i = 0; i < num_rows; i++) {
    impl->batch_docs.push_back(detail::MakeQueryDocument(memory));
  }

  const auto *uids = static_cast<const arrow::StringArray *>(
      batch.columns()[impl->uid_col].get());
  const auto *gdocs = static_cast<const arrow::UInt64Array *>(
      batch.columns()[impl->gdoc_col].get());
  for (int64_t i = 0; i < num_rows; i++) {
    impl->batch_docs[i]->set_pk(std::string(uids->GetView(begin + i)));
    impl->batch_docs[i]->set_doc_id(gdocs->Value(begin + i));
  }

  for (const auto &[field, col] : impl->forward_cols) {
    auto s = ConvertArrowColumnToDocFields(
        batch.columns()[col]->Slice(begin, num_rows).get(), *field,
        impl->batch_docs.begin());
    if (!s.ok()) {
      return s;
    }
  }

  pending.finish();
  if (impl->row_id_col >= 0) {
    const auto *row_ids = static_cast<const arrow::UInt64Array *>(
        batch.columns()[impl->row_id_col].get());
    const auto &seg = impl->segments[impl->current_segment_index];
    for (const auto &field : impl->schema->vector_fields()) {
      auto indexer = seg->get_combined_vector_indexer(field->name());
      if (!indexer) {
        return Status::InternalError("vector indexer missing for field: ",
                                     field->name());
      }
      for (int64_t i = 0; i < num_rows; i++) {
        auto fetched =
            indexer->fetch(static_cast<uint32_t>(row_ids->Value(begin + i)));
        if (!fetched.has_value()) {
          if (fetched.error().code() == StatusCode::RESOURCE_EXHAUSTED)
            return fetched.error();
          // Docs without a value for a vector field are accepted by insert
          // (the write path only warns and skips them, regardless of the
          // schema's nullable flag) — no placeholder, no presence bitmap,
          // and the engine folds "key has no vector" into the same error
          // as a corrupted index, so a missing vector cannot be told apart
          // here: iteration with include_vector fails on such docs
          // (fetch() likewise returns null for them).
          // TODO: propagate the engine's not-exist signal as
          // Status::NotFound and leave the vector field unset instead of
          // failing.
          return Status::InternalError(
              "vector fetch failed, field: ", field->name(), ": ",
              fetched.error().message());
        }
        auto s = ConvertVectorDataBufferToDocField(
            field, fetched.value(), impl->batch_docs[i].get(), memory.get());
        if (!s.ok()) {
          return s;
        }
      }
    }
  }

  return Status::OK();
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient shared budget for iterator result window");
}

Status materialize_window(DocIterator::Impl *impl, int64_t begin,
                          int64_t *end) {
  while (true) {
    auto status = materialize_window_once(impl, begin, end);
    if (status.code() != StatusCode::RESOURCE_EXHAUSTED || *end - begin <= 1)
      return status;
    // Vector payloads are fetched separately from the Arrow columns. Retry
    // a smaller window only after releasing every partially admitted Doc.
    impl->batch_docs.clear();
    *end = begin + (*end - begin) / 2;
  }
}

}  // namespace

DocIterator::DocIterator(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

DocIterator::~DocIterator() {
  close();
}

void DocIterator::close() {
  // Idempotent: teardown (slot release, then resources in reverse
  // declaration order) lives in ~Impl, see doc_iterator_internal.h.
  impl_.reset();
}

Result<Doc::Ptr> DocIterator::next() try {
  if (!impl_) {
    return tl::make_unexpected(Status::InternalError("Iterator is closed"));
  }
  if (!impl_->error.ok()) {
    return tl::make_unexpected(impl_->error);
  }

  // Materialize a new window when the current one is exhausted. Readers are
  // opened lazily, at most one segment's reader at a time.
  while (impl_->current_row >= impl_->batch_docs.size()) {
    // Consumed Docs must not overlap the next decoder batch. Escaped Docs
    // retain their own allowance independently of this vector.
    impl_->batch_docs.clear();
    if (!impl_->current_batch ||
        impl_->batch_offset >= impl_->current_batch->num_rows()) {
      impl_->current_batch.reset();
      bool loaded = false;
      while (impl_->current_segment_index < impl_->segments.size()) {
        if (!impl_->current_reader) {
          const auto &segment = impl_->segments[impl_->current_segment_index];
          auto scalar_reader = segment->scan(impl_->iterator_columns);
          if (!scalar_reader) {
            impl_->error =
                Status::InternalError("Segment::scan failed during iteration");
            return tl::make_unexpected(impl_->error);
          }
          // Deleted rows are filtered only when the snapshot's delete
          // bitmap is non-empty; otherwise read the segment as-is.
          if (impl_->filter) {
            impl_->current_reader =
                FilteringReader::Make(std::move(scalar_reader), impl_->filter,
                                      segment->query_memory_pool());
          } else {
            impl_->current_reader = std::move(scalar_reader);
          }
          auto rs = resolve_reader_columns(impl_.get(),
                                           *impl_->current_reader->schema());
          if (!rs.ok()) {
            impl_->error = rs;
            return tl::make_unexpected(rs);
          }
          impl_->replay_rows = impl_->accepted_rows;
        }
        std::shared_ptr<arrow::RecordBatch> batch;
        auto status = impl_->current_reader->ReadNext(&batch);
        if (!status.ok()) {
          if (status.IsOutOfMemory()) {
            // A decoder, row-ID builder, or filter may have consumed input
            // before refusing. Reopen the immutable snapshot and skip only
            // rows from batches we successfully accepted.
            impl_->current_reader.reset();
            return tl::make_unexpected(
                Status(StatusCode::RESOURCE_EXHAUSTED, status.ToString()));
          }
          impl_->error = detail::IsParquetRowLimit(status)
                             ? Status::InvalidArgument(status.message())
                             : Status::InternalError("ReadNext failed: ",
                                                     status.ToString());
          return tl::make_unexpected(impl_->error);
        }
        if (batch && batch->num_rows() > 0) {
          if (impl_->replay_rows >= batch->num_rows()) {
            impl_->replay_rows -= batch->num_rows();
            continue;
          }
          if (impl_->replay_rows != 0) {
            batch = batch->Slice(impl_->replay_rows);
            impl_->replay_rows = 0;
          }
          impl_->accepted_rows += batch->num_rows();
          impl_->current_batch = std::move(batch);
          impl_->batch_offset = 0;
          loaded = true;
          break;
        }
        if (!batch) {
          // EOF for this segment: release the reader and advance.
          if (impl_->replay_rows != 0) {
            impl_->error =
                Status::InternalError("Iterator snapshot changed on retry");
            return tl::make_unexpected(impl_->error);
          }
          impl_->current_reader.reset();
          impl_->current_segment_index++;
          impl_->accepted_rows = 0;
        }
      }
      if (!loaded) {
        return Doc::Ptr(nullptr);  // all segments consumed
      }
    }

    int64_t begin = impl_->batch_offset;
    int64_t end = std::min(begin + kMaxRecordBatchNumRows,
                           impl_->current_batch->num_rows());
    auto ms = materialize_window(impl_.get(), begin, &end);
    if (!ms.ok()) {
      // No window row was published and batch_offset is unchanged. Releasing
      // other results can make this same window admissible on the next call.
      impl_->batch_docs.clear();
      if (ms.code() != StatusCode::RESOURCE_EXHAUSTED) impl_->error = ms;
      return tl::make_unexpected(std::move(ms));
    }
    impl_->batch_offset = end;
    if (end >= impl_->current_batch->num_rows()) {
      impl_->current_batch.reset();
    }
    impl_->current_row = 0;
  }

  // The caller owns the returned document. Keep only unread documents in
  // the window if the caller releases its row before asking for another.
  return std::move(impl_->batch_docs[impl_->current_row++]);
} catch (const std::bad_alloc &) {
  impl_->batch_docs.clear();
  impl_->current_reader.reset();
  return tl::make_unexpected(
      Status(StatusCode::RESOURCE_EXHAUSTED,
             "Insufficient memory budget during iteration"));
}

}  // namespace zvec
