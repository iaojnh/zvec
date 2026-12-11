// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "topk_merge_node.h"
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <arrow/compute/api.h>
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"

namespace zvec::sqlengine {
namespace {

constexpr size_t kMinBatchRows = 1024;
constexpr size_t kMaxBatchRows = 32 * 1024;
// Soft memory target per materialized batch. Used as a sizing signal:
// narrow projections stay in a single batch (up to 32K rows) to avoid repeated
// Parquet row-group lookups, while wide projections split into smaller batches.
constexpr size_t kTargetBatchBytes = 16 * 1024 * 1024;
constexpr size_t kEstimatedPkBytes = 32;
constexpr size_t kEstimatedVarScalarBytes = 1536;
constexpr size_t kEstimatedSparseVectorBytes = 1024;

std::vector<std::string> DeduplicateFieldNames(
    const std::vector<std::string> &names) {
  std::vector<std::string> unique;
  unique.reserve(names.size());
  std::unordered_set<std::string_view> seen;
  seen.reserve(names.size());
  for (const auto &name : names) {
    if (seen.insert(name).second) {
      unique.push_back(name);
    }
  }
  return unique;
}

std::vector<FieldAndSchema> DeduplicateVectorFields(
    const std::vector<FieldAndSchema> &fields) {
  std::vector<FieldAndSchema> unique;
  unique.reserve(fields.size());
  std::unordered_set<std::string_view> seen;
  seen.reserve(fields.size());
  for (const auto &field : fields) {
    if (seen.insert(field.field_name).second) {
      unique.push_back(field);
    }
  }
  return unique;
}

size_t EstimateDenseVectorBytes(const FieldSchema &field) {
  const size_t dim = std::max<size_t>(1, field.dimension());
  switch (field.data_type()) {
    case DataType::VECTOR_FP64:
      return dim * 8;
    case DataType::VECTOR_FP32:
      return dim * 4;
    case DataType::VECTOR_FP16:
    case DataType::VECTOR_INT16:
      return dim * 2;
    case DataType::VECTOR_INT8:
    case DataType::VECTOR_UINT8:
      return dim;
    case DataType::VECTOR_INT4:
      return (dim + 1) / 2;
    case DataType::VECTOR_BINARY32:
    case DataType::VECTOR_BINARY64:
      return std::max<size_t>(1, (dim + 7) / 8);
    default:
      return dim * 4;
  }
}

size_t EstimateInitialBatchRows(
    const arrow::Schema &schema,
    const std::vector<FieldAndSchema> &vector_fields) {
  std::unordered_map<std::string_view, const FieldSchema *> vector_map;
  vector_map.reserve(vector_fields.size());
  for (const auto &vf : vector_fields) {
    vector_map.emplace(vf.field_name, vf.field_schema_ptr);
  }

  size_t estimated_row_bytes = 0;
  for (const auto &field : schema.fields()) {
    const std::string_view name = field->name();
    if (name == USER_ID) {
      estimated_row_bytes += kEstimatedPkBytes;
      continue;
    }
    if (name == FIELD_SCORE) {
      estimated_row_bytes += sizeof(float);
      continue;
    }
    if (auto it = vector_map.find(name); it != vector_map.end() && it->second) {
      if (it->second->is_dense_vector()) {
        estimated_row_bytes += EstimateDenseVectorBytes(*it->second);
      } else {
        estimated_row_bytes += kEstimatedSparseVectorBytes;
      }
      continue;
    }
    const int width = field->type()->byte_width();
    if (width > 0) {
      estimated_row_bytes += static_cast<size_t>(width);
    } else {
      estimated_row_bytes += kEstimatedVarScalarBytes;
    }
  }
  const size_t rows =
      kTargetBatchBytes / std::max<size_t>(1, estimated_row_bytes);
  return std::clamp(rows, kMinBatchRows, kMaxBatchRows);
}

size_t TotalArrayDataBytes(const arrow::ArrayData &data) {
  size_t total = 0;
  for (const auto &buf : data.buffers) {
    if (buf) total += static_cast<size_t>(buf->size());
  }
  for (const auto &child : data.child_data) {
    if (child) total += TotalArrayDataBytes(*child);
  }
  return total;
}

size_t TotalRecordBatchBytes(const arrow::RecordBatch &batch) {
  size_t total = 0;
  for (int i = 0; i < batch.num_columns(); ++i) {
    const auto &col = batch.column(i);
    if (col && col->data()) {
      total += TotalArrayDataBytes(*col->data());
    }
  }
  return total;
}

arrow::Status ToArrowError(const Status &error) {
  if (error.code() == StatusCode::RESOURCE_EXHAUSTED) {
    return arrow::Status::OutOfMemory(error.message());
  }
  return arrow::Status::ExecutionError(error.message());
}

}  // namespace

Result<std::shared_ptr<TopKMergeNode>> TopKMergeNode::Create(
    std::vector<RecallTask> recall_tasks, std::vector<Segment::Ptr> segments,
    QueryInfo::Ptr output, bool descending, ailego::ThreadPool *pool) {
  if (segments.empty()) {
    return tl::make_unexpected(
        Status::InternalError("Cannot build topK result schema: no segments"));
  }
  if (recall_tasks.size() != segments.size()) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot build topK merge node: recall task and segment count "
        "mismatch"));
  }
  auto scalar_fields =
      DeduplicateFieldNames(output->get_selected_scalar_field_names());
  auto table = segments.front()->fetch(scalar_fields, std::vector<int>{});
  if (!table) {
    return tl::make_unexpected(
        Status::InternalError("Cannot build topK result schema"));
  }
  auto schema =
      Util::append_field(*table->schema(), FIELD_SCORE, arrow::float32());
  std::vector<FieldAndSchema> vector_fields;
  if (!output->fts_cond_info() && output->is_include_vector()) {
    vector_fields = DeduplicateVectorFields(output->selected_vector_fields());
    for (const auto &field : vector_fields) {
      if (field.field_schema_ptr->is_dense_vector()) {
        schema = Util::append_field(*schema, field.field_name, arrow::binary());
      } else {
        schema =
            Util::append_field(*schema, field.field_name, Util::sparse_type());
      }
    }
  }
  const size_t initial_batch_rows =
      EstimateInitialBatchRows(*schema, vector_fields);
  try {
    return std::make_shared<TopKMergeNode>(
        PrivateTag{}, std::move(recall_tasks), std::move(segments),
        std::move(output), descending, pool, std::move(schema),
        std::move(scalar_fields), std::move(vector_fields), initial_batch_rows);
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(
        Status(StatusCode::RESOURCE_EXHAUSTED,
               "TopK merge workspace allocation failed"));
  }
}

TopKMergeNode::TopKMergeNode(PrivateTag, std::vector<RecallTask> recall_tasks,
                             std::vector<Segment::Ptr> segments,
                             QueryInfo::Ptr output, bool descending,
                             ailego::ThreadPool *pool,
                             std::shared_ptr<arrow::Schema> schema,
                             std::vector<std::string> scalar_fields,
                             std::vector<FieldAndSchema> vector_fields,
                             size_t initial_batch_rows)
    : tasks_(std::move(recall_tasks)),
      segments_(std::move(segments)),
      output_(std::move(output)),
      candidates_(output_->query_topn(), descending),
      pool_(pool),
      schema_(std::move(schema)),
      scalar_fields_(std::move(scalar_fields)),
      vector_fields_(std::move(vector_fields)),
      next_batch_rows_(initial_batch_rows) {}

arrow::Status TopKMergeNode::merge_result(size_t segment, IndexResults &results,
                                          uint32_t limit) {
  uint64_t ordinal = 0;
  if (const auto *fts = dynamic_cast<const FtsIndexResults *>(&results)) {
    const auto &rows = fts->results();
    const size_t n = std::min<size_t>(rows.size(), limit);
    for (size_t i = 0; i < n; ++i) {
      if (rows[i].doc_id >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return arrow::Status::Invalid("Local row ID overflow");
      }
      candidates_.offer(RankedDoc{segment, ordinal++,
                                  static_cast<int32_t>(rows[i].doc_id),
                                  rows[i].score});
    }
    return arrow::Status::OK();
  }
  auto iter = results.create_iterator();
  if (!iter) {
    return arrow::Status::OK();
  }
  for (; iter->valid() && ordinal < limit; iter->next()) {
    const idx_t doc_id = iter->doc_id();
    if (doc_id > static_cast<idx_t>(std::numeric_limits<int32_t>::max())) {
      return arrow::Status::Invalid("Local row ID overflow");
    }
    candidates_.offer(RankedDoc{segment, ordinal++,
                                static_cast<int32_t>(doc_id), iter->score()});
  }
  return arrow::Status::OK();
}

arrow::Status TopKMergeNode::prepare() {
  const uint32_t topn = output_->query_topn();
  if (!topn) {
    tasks_.clear();
    return arrow::Status::OK();
  }

  // Only run inline when there is no pool or the caller is already on this
  // pool (avoiding thread-pool starvation/deadlock). External callers always
  // go through the query pool so concurrency limits and CPU affinity apply.
  if (!pool_ || pool_->count() == 0 || pool_->indexof_this() >= 0) {
    for (size_t idx = tasks_.size(); idx > 0; --idx) {
      const size_t segment = idx - 1;
      auto task = std::move(tasks_[segment]);
      auto res = task();
      task = nullptr;
      if (!res) {
        return ToArrowError(res.error());
      }
      if (res.value()) {
        ARROW_RETURN_NOT_OK(merge_result(segment, *res.value(), topn));
      }
    }
    tasks_.clear();
    candidates_.finish();
    return arrow::Status::OK();
  }

  // Bounded sliding window: each slot covers the entire lifetime from segment
  // recall submission through merging and releasing that segment's
  // IndexResults. A new segment is refilled only after the previous slot's
  // results are released, bounding both concurrency and in-flight results to
  // pool_->count() while allowing fast segments to free slots for heavy ones.
  struct CompletedSlot {
    size_t segment{0};
    Result<IndexResults::Ptr> result{IndexResults::Ptr{nullptr}};
    std::exception_ptr exception{nullptr};
  };

  const size_t limit =
      std::min(tasks_.size(), std::max(size_t{1}, pool_->count()));
  std::mutex mu;
  std::condition_variable cv;
  std::vector<CompletedSlot> ready;
  ready.reserve(limit);
  size_t in_flight = 0;
  size_t next_segment = tasks_.size();
  bool failed = false;

  // Ensures all already-submitted workers finish and release their results
  // before stack-owned synchronization state is destroyed on any exception
  // path (e.g., pool_->execute() or TopKCandidates::offer() throwing).
  struct DrainGuard {
    std::mutex &mu;
    std::condition_variable &cv;
    std::vector<CompletedSlot> &ready;
    size_t &in_flight;
    bool &failed;

    ~DrainGuard() {
      std::unique_lock<std::mutex> lock(mu);
      failed = true;
      while (in_flight > 0) {
        cv.wait(lock, [&] { return !ready.empty(); });
        CompletedSlot slot = std::move(ready.back());
        ready.pop_back();
        lock.unlock();
        slot.result = IndexResults::Ptr{nullptr};
        slot.exception = nullptr;
        lock.lock();
        --in_flight;
      }
    }
  };

  DrainGuard drain{mu, cv, ready, in_flight, failed};

  auto submit_next = [&]() -> bool {
    size_t seg = 0;
    RecallTask task;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (failed || next_segment == 0) {
        return false;
      }
      seg = --next_segment;
      task = std::move(tasks_[seg]);
      ++in_flight;
    }
    try {
      pool_->execute([&, seg, task = std::move(task)]() mutable {
        CompletedSlot slot{seg, IndexResults::Ptr{nullptr}, nullptr};
        try {
          slot.result = task();
        } catch (...) {
          slot.exception = std::current_exception();
        }
        task = nullptr;
        const bool slot_failed =
            slot.exception != nullptr || !slot.result.has_value();
        {
          std::lock_guard<std::mutex> lock(mu);
          if (slot_failed) {
            failed = true;
          }
          ready.push_back(std::move(slot));
        }
        cv.notify_one();
      });
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu);
      --in_flight;
      failed = true;
      throw;
    }
    return true;
  };

  for (size_t i = 0; i < limit && submit_next(); ++i) {
  }

  arrow::Status first_error = arrow::Status::OK();
  std::exception_ptr first_exception;

  for (;;) {
    CompletedSlot slot;
    {
      std::unique_lock<std::mutex> lock(mu);
      if (in_flight == 0) {
        break;
      }
      cv.wait(lock, [&] { return !ready.empty(); });
      slot = std::move(ready.back());
      ready.pop_back();
    }

    if (slot.exception) {
      if (!first_exception && first_error.ok()) {
        first_exception = slot.exception;
      }
    } else if (!slot.result.has_value()) {
      if (!first_exception && first_error.ok()) {
        first_error = ToArrowError(slot.result.error());
      }
    } else if (!first_exception && first_error.ok() && slot.result.value()) {
      try {
        arrow::Status st =
            merge_result(slot.segment, *slot.result.value(), topn);
        if (!st.ok()) {
          first_error = std::move(st);
          std::lock_guard<std::mutex> lock(mu);
          failed = true;
        }
      } catch (...) {
        first_exception = std::current_exception();
        std::lock_guard<std::mutex> lock(mu);
        failed = true;
      }
    }

    // Release the segment's recall results before returning the slot and
    // admitting the next segment.
    slot.result = IndexResults::Ptr{nullptr};
    slot.exception = nullptr;

    bool should_refill = false;
    {
      std::lock_guard<std::mutex> lock(mu);
      --in_flight;
      should_refill = !failed && next_segment > 0;
    }
    if (should_refill) {
      submit_next();
    }
  }

  tasks_.clear();
  if (first_exception) {
    std::rethrow_exception(first_exception);
  }
  if (!first_error.ok()) {
    return first_error;
  }
  candidates_.finish();
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> TopKMergeNode::fetch(
    size_t segment, const std::vector<int> &rows,
    std::shared_ptr<arrow::Array> scores) const {
  auto table = segments_[segment]->fetch(scalar_fields_, rows);
  if (!table) return arrow::Status::ExecutionError("Cannot fetch topK winners");
  ARROW_ASSIGN_OR_RAISE(auto batch, table->CombineChunksToBatch());
  ARROW_ASSIGN_OR_RAISE(
      batch,
      batch->AddColumn(batch->num_columns(), FIELD_SCORE, std::move(scores)));
  for (const auto &field : vector_fields_) {
    Result<std::shared_ptr<arrow::Array>> array_res;
    if (field.field_schema_ptr->is_dense_vector()) {
      array_res = FetchVectorOp::fetch_dense_vector(*segments_[segment],
                                                    field.field_name, rows);
    } else {
      array_res = FetchVectorOp::fetch_sparse_vector(*segments_[segment],
                                                     field.field_name, rows);
    }
    if (!array_res) {
      return arrow::Status::ExecutionError("fetch vector failed:",
                                           array_res.error().c_str());
    }
    ARROW_ASSIGN_OR_RAISE(
        batch, batch->AddColumn(batch->num_columns(), field.field_name,
                                std::move(array_res.value())));
  }
  return batch;
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
TopKMergeNode::materialize() {
  auto *memory_pool = arrow::default_memory_pool();
  constexpr size_t kNoGroup = std::numeric_limits<size_t>::max();
  const auto &winners = this->winners();
  const size_t count = std::min(next_batch_rows_, winners.size() - offset_);

  struct SegmentGroup {
    size_t segment;
    std::vector<uint32_t> ranks;
  };
  std::vector<size_t> seg_to_group(segments_.size(), kNoGroup);
  std::vector<SegmentGroup> groups;
  groups.reserve(std::min(count, segments_.size()));
  bool interleaved = false;
  size_t prev_group = kNoGroup;
  for (uint32_t rank = 0; rank < count; ++rank) {
    const size_t segment = winners[offset_ + rank].segment;
    size_t group_idx = seg_to_group[segment];
    if (group_idx == kNoGroup) {
      group_idx = groups.size();
      seg_to_group[segment] = group_idx;
      groups.push_back(SegmentGroup{segment, {}});
    } else if (group_idx != prev_group) {
      interleaved = true;
    }
    groups[group_idx].ranks.push_back(rank);
    prev_group = group_idx;
  }

  std::vector<uint32_t> take_indices;
  if (interleaved) {
    take_indices.resize(count);
  }
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  std::vector<int> rows;
  batches.reserve(groups.size());
  rows.reserve(count);
  uint32_t fetched_position = 0;
  for (const auto &group : groups) {
    rows.clear();
    arrow::FloatBuilder scores(memory_pool);
    ARROW_RETURN_NOT_OK(scores.Reserve(group.ranks.size()));
    for (uint32_t rank : group.ranks) {
      const auto &winner = winners[offset_ + rank];
      rows.push_back(winner.row);
      ARROW_RETURN_NOT_OK(scores.Append(winner.score));
      if (interleaved) take_indices[rank] = fetched_position;
      ++fetched_position;
    }
    ARROW_ASSIGN_OR_RAISE(auto score_array, scores.Finish());
    ARROW_ASSIGN_OR_RAISE(auto batch,
                          fetch(group.segment, rows, std::move(score_array)));
    batches.push_back(std::move(batch));
  }

  ARROW_ASSIGN_OR_RAISE(auto table,
                        arrow::Table::FromRecordBatches(schema_, batches));
  batches.clear();
  std::shared_ptr<arrow::RecordBatch> result;
  if (!interleaved) {
    ARROW_ASSIGN_OR_RAISE(result, table->CombineChunksToBatch(memory_pool));
    table.reset();
  } else {
    arrow::UInt32Builder positions(memory_pool);
    ARROW_RETURN_NOT_OK(positions.AppendValues(take_indices.data(), count));
    ARROW_ASSIGN_OR_RAISE(auto indices, positions.Finish());
    arrow::compute::ExecContext context(memory_pool);
    ARROW_ASSIGN_OR_RAISE(
        auto sorted,
        arrow::compute::Take(
            table, indices, arrow::compute::TakeOptions::Defaults(), &context));
    table.reset();
    ARROW_ASSIGN_OR_RAISE(result,
                          sorted.table()->CombineChunksToBatch(memory_pool));
  }
  offset_ += count;
  if (count > 0 && offset_ < winners.size()) {
    const size_t batch_bytes = TotalRecordBatchBytes(*result);
    const size_t bytes_per_row = std::max<size_t>(1, batch_bytes / count);
    next_batch_rows_ = std::clamp(kTargetBatchBytes / bytes_per_row,
                                  kMinBatchRows, kMaxBatchRows);
  }
  return result;
}

arrow::AsyncGenerator<std::optional<arrow::compute::ExecBatch>>
TopKMergeNode::gen() {
  using Batch = std::optional<arrow::compute::ExecBatch>;
  auto oom_fallback = arrow::Future<Batch>::MakeFinished(
      arrow::Status::OutOfMemory("Global topK workspace allocation failed"));
  auto exec_fallback = arrow::Future<Batch>::MakeFinished(
      arrow::Status::ExecutionError("Global topK execution failed"));
  return [self = shared_from_this(), oom_fallback = std::move(oom_fallback),
          exec_fallback = std::move(exec_fallback)]() -> arrow::Future<Batch> {
    try {
      if (!self->prepared_) {
        auto status = self->prepare();
        self->tasks_.clear();
        if (!status.ok()) return arrow::Future<Batch>::MakeFinished(status);
        self->prepared_ = true;
      }
      if (self->offset_ == self->winners().size())
        return arrow::Future<Batch>::MakeFinished(std::nullopt);
      auto result = self->materialize();
      if (!result.ok())
        return arrow::Future<Batch>::MakeFinished(result.status());
      return arrow::Future<Batch>::MakeFinished(
          arrow::compute::ExecBatch(**result));
    } catch (const std::bad_alloc &) {
      self->tasks_.clear();
      return oom_fallback;
    } catch (const std::exception &error) {
      self->tasks_.clear();
      try {
        return arrow::Future<Batch>::MakeFinished(
            arrow::Status::ExecutionError(error.what()));
      } catch (...) {
        return oom_fallback;
      }
    } catch (...) {
      self->tasks_.clear();
      return exec_fallback;
    }
  };
}

}  // namespace zvec::sqlengine
