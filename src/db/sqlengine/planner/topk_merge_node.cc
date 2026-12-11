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

constexpr size_t kMinBatchRows = 64;
constexpr size_t kVarCalibrationRows = 256;
constexpr size_t kMaxVarBatchRows = 4096;
constexpr size_t kMaxBatchRows = 32 * 1024;
constexpr size_t kVarRampUpFactor = 4;
// Soft memory target per materialized batch. Used as a sizing signal:
// fixed-width narrow projections stay in a single batch (up to 32K rows) to
// avoid repeated Parquet row-group lookups, while variable-length projections
// start with a small reusable calibration batch and adapt from measured bytes.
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

struct InitialBatchPlan {
  size_t rows{kVarCalibrationRows};
  bool has_var_columns{false};
};

InitialBatchPlan EstimateInitialBatchPlan(
    const arrow::Schema &schema,
    const std::vector<FieldAndSchema> &vector_fields) {
  std::unordered_map<std::string_view, const FieldSchema *> vector_map;
  vector_map.reserve(vector_fields.size());
  for (const auto &vf : vector_fields) {
    vector_map.emplace(vf.field_name, vf.field_schema_ptr);
  }

  size_t estimated_row_bytes = 0;
  bool has_var_columns = false;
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
        has_var_columns = true;
      }
      continue;
    }
    // Use bit_width() so bit-packed fixed-width columns (e.g. boolean with
    // bit_width() == 1, byte_width() == 0) are not misclassified as variable
    // width. Include 1 bit per row for the validity bitmap.
    const int bits = field->type()->bit_width();
    if (bits > 0) {
      estimated_row_bytes +=
          std::max<size_t>(1, (static_cast<size_t>(bits) + 8) / 8);
    } else {
      estimated_row_bytes += kEstimatedVarScalarBytes;
      has_var_columns = true;
    }
  }
  const size_t rows =
      kTargetBatchBytes / std::max<size_t>(1, estimated_row_bytes);
  const size_t max_initial_rows =
      has_var_columns ? kVarCalibrationRows : kMaxBatchRows;
  return InitialBatchPlan{
      std::clamp(rows, kMinBatchRows, max_initial_rows),
      has_var_columns,
  };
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
    return arrow::Status(arrow::StatusCode::OutOfMemory, error.message());
  }
  return arrow::Status(arrow::StatusCode::ExecutionError, error.message());
}

}  // namespace

class TopKMergeNode::Reader : public arrow::RecordBatchReader {
 public:
  explicit Reader(std::shared_ptr<TopKMergeNode> node)
      : node_(std::move(node)),
        oom_status_(arrow::Status::OutOfMemory(
            "Global topK workspace allocation failed")),
        exec_status_(
            arrow::Status::ExecutionError("Global topK execution failed")) {}

  std::shared_ptr<arrow::Schema> schema() const override {
    return node_->schema();
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override {
    // Release any previous batch held by the caller before materializing the
    // next batch so transient Arrow buffers do not stack across iterations.
    *batch = nullptr;
    if (finished_) {
      return arrow::Status::OK();
    }
    try {
      if (!node_->prepared_) {
        auto st = node_->prepare();
        node_->tasks_.clear();
        if (!st.ok()) {
          finished_ = true;
          return st;
        }
        node_->prepared_ = true;
      }
      if (node_->offset_ == node_->winners().size()) {
        finished_ = true;
        return arrow::Status::OK();
      }
      auto res = node_->materialize();
      if (!res.ok()) {
        finished_ = true;
        if (res.status().IsOutOfMemory()) {
          return std::move(oom_status_);
        }
        return res.status();
      }
      *batch = res.MoveValueUnsafe();
      return arrow::Status::OK();
    } catch (const std::bad_alloc &) {
      node_->tasks_.clear();
      finished_ = true;
      return std::move(oom_status_);
    } catch (const std::exception &error) {
      node_->tasks_.clear();
      finished_ = true;
      try {
        return arrow::Status(arrow::StatusCode::ExecutionError, error.what());
      } catch (...) {
        return std::move(oom_status_);
      }
    } catch (...) {
      node_->tasks_.clear();
      finished_ = true;
      return std::move(exec_status_);
    }
  }

 private:
  std::shared_ptr<TopKMergeNode> node_;
  arrow::Status oom_status_;
  arrow::Status exec_status_;
  bool finished_{false};
};

Result<std::shared_ptr<TopKMergeNode>> TopKMergeNode::Create(
    std::vector<RecallTask> recall_tasks, std::vector<Segment::Ptr> segments,
    QueryInfo::Ptr output, bool descending, ailego::ThreadPool *pool,
    arrow::MemoryPool *memory_pool) {
  if (segments.empty()) {
    return tl::make_unexpected(
        Status::InternalError("Cannot build topK result schema: no segments"));
  }
  if (recall_tasks.size() != segments.size()) {
    return tl::make_unexpected(Status::InternalError(
        "Cannot build topK merge node: recall task and segment count "
        "mismatch"));
  }
  if (!memory_pool) {
    memory_pool = arrow::default_memory_pool();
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
  const InitialBatchPlan batch_plan =
      EstimateInitialBatchPlan(*schema, vector_fields);
  try {
    return std::make_shared<TopKMergeNode>(
        PrivateTag{}, std::move(recall_tasks), std::move(segments),
        std::move(output), descending, pool, memory_pool, std::move(schema),
        std::move(scalar_fields), std::move(vector_fields), batch_plan.rows,
        batch_plan.has_var_columns);
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(
        Status(StatusCode::RESOURCE_EXHAUSTED, std::string()));
  }
}

TopKMergeNode::TopKMergeNode(PrivateTag, std::vector<RecallTask> recall_tasks,
                             std::vector<Segment::Ptr> segments,
                             QueryInfo::Ptr output, bool descending,
                             ailego::ThreadPool *pool,
                             arrow::MemoryPool *memory_pool,
                             std::shared_ptr<arrow::Schema> schema,
                             std::vector<std::string> scalar_fields,
                             std::vector<FieldAndSchema> vector_fields,
                             size_t initial_batch_rows, bool has_var_columns)
    : tasks_(std::move(recall_tasks)),
      segments_(std::move(segments)),
      output_(std::move(output)),
      candidates_(output_->query_topn(), descending),
      pool_(pool),
      memory_pool_(memory_pool ? memory_pool : arrow::default_memory_pool()),
      schema_(std::move(schema)),
      scalar_fields_(std::move(scalar_fields)),
      vector_fields_(std::move(vector_fields)),
      next_batch_rows_(initial_batch_rows),
      has_var_columns_(has_var_columns) {}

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
  auto group = pool_->make_group();
  std::mutex mu;
  std::condition_variable cv;
  std::vector<CompletedSlot> ready;
  ready.reserve(limit);
  size_t in_flight = 0;
  size_t next_segment = tasks_.size();
  bool failed = false;

  // Ensures all already-submitted workers finish releasing their results and
  // completely exit their pool task (including cv.notify_one() and lambda
  // capture destruction) before stack-owned synchronization state is destroyed
  // on both normal and exception exit paths.
  struct DrainGuard {
    std::mutex &mu;
    std::condition_variable &cv;
    std::vector<CompletedSlot> &ready;
    size_t &in_flight;
    bool &failed;
    ailego::ThreadPool::TaskGroup::Pointer &group;

    ~DrainGuard() {
      {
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
      group->wait_finish();
    }
  };

  // Guarantees every dequeued slot releases its IndexResults outside mu and
  // decrements in_flight exactly once, even if post-dequeue work (such as
  // ToArrowError() or merge_result()) throws std::bad_alloc.
  struct PoppedSlotGuard {
    CompletedSlot &slot;
    std::mutex &mu;
    size_t &in_flight;
    bool &failed;
    bool released{false};

    bool release_and_check_refill(size_t next_segment) {
      slot.result = IndexResults::Ptr{nullptr};
      slot.exception = nullptr;
      std::lock_guard<std::mutex> lock(mu);
      --in_flight;
      released = true;
      return !failed && next_segment > 0;
    }

    ~PoppedSlotGuard() {
      if (!released) {
        slot.result = IndexResults::Ptr{nullptr};
        slot.exception = nullptr;
        std::lock_guard<std::mutex> lock(mu);
        failed = true;
        --in_flight;
      }
    }
  };

  DrainGuard drain{mu, cv, ready, in_flight, failed, group};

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
      group->execute([&, seg, task = std::move(task)]() mutable {
        CompletedSlot slot{seg, IndexResults::Ptr{nullptr}, nullptr};
        try {
          slot.result = task();
        } catch (...) {
          slot.exception = std::current_exception();
        }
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

    bool should_refill = false;
    {
      PoppedSlotGuard slot_guard{slot, mu, in_flight, failed};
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
      should_refill = slot_guard.release_and_check_refill(next_segment);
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
  ARROW_ASSIGN_OR_RAISE(auto batch, table->CombineChunksToBatch(memory_pool_));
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
    arrow::FloatBuilder scores(memory_pool_);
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
    ARROW_ASSIGN_OR_RAISE(result, table->CombineChunksToBatch(memory_pool_));
    table.reset();
  } else {
    arrow::UInt32Builder positions(memory_pool_);
    ARROW_RETURN_NOT_OK(positions.AppendValues(take_indices.data(), count));
    ARROW_ASSIGN_OR_RAISE(auto indices, positions.Finish());
    arrow::compute::ExecContext context(memory_pool_);
    ARROW_ASSIGN_OR_RAISE(
        auto sorted,
        arrow::compute::Take(
            table, indices, arrow::compute::TakeOptions::Defaults(), &context));
    table.reset();
    ARROW_ASSIGN_OR_RAISE(result,
                          sorted.table()->CombineChunksToBatch(memory_pool_));
  }
  offset_ += count;
  if (count > 0 && offset_ < winners.size()) {
    const size_t batch_bytes = TotalRecordBatchBytes(*result);
    const size_t bytes_per_row = std::max<size_t>(1, batch_bytes / count);
    const size_t max_rows = has_var_columns_ ? kMaxVarBatchRows : kMaxBatchRows;
    size_t target_rows =
        std::clamp(kTargetBatchBytes / bytes_per_row, kMinBatchRows, max_rows);
    if (has_var_columns_ && target_rows > count) {
      // Shrink immediately when rows get wider, but ramp up gradually to cap
      // overshoot when row widths jump mid-result.
      const size_t ramp_cap = std::min(max_rows, count * kVarRampUpFactor);
      target_rows = std::min(target_rows, ramp_cap);
    }
    next_batch_rows_ = target_rows;
  }
  return result;
}

std::unique_ptr<arrow::RecordBatchReader> TopKMergeNode::make_reader() {
  return std::make_unique<Reader>(shared_from_this());
}

}  // namespace zvec::sqlengine
