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
#include <arrow/array/array_binary.h>
#include <arrow/array/array_nested.h>
#include <arrow/array/builder_base.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/builder.h>
#include <arrow/compute/api.h>
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/sqlengine/common/util.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"

namespace zvec::sqlengine {
namespace {

constexpr size_t kMinBatchRows = 64;
constexpr size_t kVarCalibrationRows = 256;
constexpr size_t kMaxVarBatchRows = 4096;
constexpr size_t kMaxBatchRows = 32 * 1024;
constexpr size_t kVarRampUpFactor = 4;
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

size_t EstimateVectorRowBytes(
    const std::vector<FieldAndSchema> &vector_fields) {
  size_t total = 0;
  for (const auto &vf : vector_fields) {
    if (!vf.field_schema_ptr) continue;
    if (vf.field_schema_ptr->is_dense_vector()) {
      total += EstimateDenseVectorBytes(*vf.field_schema_ptr) + sizeof(int32_t);
    } else {
      total += kEstimatedSparseVectorBytes;
    }
  }
  return total;
}

struct InitialBatchPlan {
  size_t rows{kVarCalibrationRows};
  bool has_var_columns{false};
};

InitialBatchPlan EstimateInitialBatchPlan(
    const arrow::Schema &schema,
    const std::vector<FieldAndSchema> &vector_fields,
    size_t output_budget_bytes) {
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
      output_budget_bytes / std::max<size_t>(1, estimated_row_bytes);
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

size_t TotalChunkedArrayBytes(const arrow::ChunkedArray &chunked) {
  size_t total = 0;
  for (const auto &chunk : chunked.chunks()) {
    if (chunk && chunk->data()) {
      total += TotalArrayDataBytes(*chunk->data());
    }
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

// Measures the output byte contribution of a single Arrow value, accounting
// for payload data, offsets, validity overhead, and nested child arrays.
size_t MeasureArrayElementBytes(const arrow::Array &arr, int64_t idx) {
  constexpr size_t kValidityOverhead = 1;
  const auto &type = *arr.type();
  const int bits = type.bit_width();
  if (bits > 0) {
    return (static_cast<size_t>(bits) + 7) / 8 + kValidityOverhead;
  }
  switch (type.id()) {
    case arrow::Type::STRING:
    case arrow::Type::BINARY: {
      const auto &bin = static_cast<const arrow::BinaryArray &>(arr);
      const size_t len =
          bin.IsNull(idx) ? 0 : static_cast<size_t>(bin.value_length(idx));
      return sizeof(int32_t) + len + kValidityOverhead;
    }
    case arrow::Type::LARGE_STRING:
    case arrow::Type::LARGE_BINARY: {
      const auto &bin = static_cast<const arrow::LargeBinaryArray &>(arr);
      const size_t len =
          bin.IsNull(idx) ? 0 : static_cast<size_t>(bin.value_length(idx));
      return sizeof(int64_t) + len + kValidityOverhead;
    }
    case arrow::Type::LIST: {
      const auto &list = static_cast<const arrow::ListArray &>(arr);
      size_t bytes = sizeof(int32_t) + kValidityOverhead;
      if (!list.IsNull(idx)) {
        const int64_t start = list.value_offset(idx);
        const int64_t len = list.value_length(idx);
        const auto &values = *list.values();
        const int child_bits = values.type()->bit_width();
        if (child_bits > 0) {
          bytes += static_cast<size_t>(len) *
                       ((static_cast<size_t>(child_bits) + 7) / 8) +
                   (static_cast<size_t>(len) + 7) / 8;
        } else if (values.type_id() == arrow::Type::STRING ||
                   values.type_id() == arrow::Type::BINARY) {
          const auto &bin = static_cast<const arrow::BinaryArray &>(values);
          const size_t data_bytes = static_cast<size_t>(
              bin.value_offset(start + len) - bin.value_offset(start));
          bytes += static_cast<size_t>(len) * sizeof(int32_t) + data_bytes +
                   (static_cast<size_t>(len) + 7) / 8;
        } else {
          for (int64_t c = start; c < start + len; ++c) {
            bytes += MeasureArrayElementBytes(values, c);
          }
        }
      }
      return bytes;
    }
    case arrow::Type::LARGE_LIST: {
      const auto &list = static_cast<const arrow::LargeListArray &>(arr);
      size_t bytes = sizeof(int64_t) + kValidityOverhead;
      if (!list.IsNull(idx)) {
        const int64_t start = list.value_offset(idx);
        const int64_t len = list.value_length(idx);
        const auto &values = *list.values();
        for (int64_t c = start; c < start + len; ++c) {
          bytes += MeasureArrayElementBytes(values, c);
        }
      }
      return bytes;
    }
    case arrow::Type::FIXED_SIZE_LIST: {
      const auto &list = static_cast<const arrow::FixedSizeListArray &>(arr);
      size_t bytes = kValidityOverhead;
      if (!list.IsNull(idx)) {
        const int64_t start = list.value_offset(idx);
        const int64_t len = list.value_length(idx);
        const auto &values = *list.values();
        for (int64_t c = start; c < start + len; ++c) {
          bytes += MeasureArrayElementBytes(values, c);
        }
      }
      return bytes;
    }
    case arrow::Type::STRUCT: {
      const auto &st = static_cast<const arrow::StructArray &>(arr);
      size_t bytes = kValidityOverhead;
      for (int f = 0; f < st.num_fields(); ++f) {
        bytes += MeasureArrayElementBytes(*st.field(f), idx);
      }
      return bytes;
    }
    default:
      return kEstimatedVarScalarBytes + kValidityOverhead;
  }
}

struct ArrayCell {
  const arrow::Array *array{nullptr};
  int64_t offset{0};
};

bool LocateInChunkedArray(const arrow::ChunkedArray &chunked,
                          int64_t row_offset, ArrayCell *out) {
  if (row_offset < 0) return false;
  if (chunked.num_chunks() == 1) {
    const auto *arr = chunked.chunk(0).get();
    if (!arr || row_offset >= arr->length()) return false;
    out->array = arr;
    out->offset = row_offset;
    return true;
  }
  int64_t remaining = row_offset;
  for (const auto &chunk : chunked.chunks()) {
    if (remaining < chunk->length()) {
      out->array = chunk.get();
      out->offset = remaining;
      return true;
    }
    remaining -= chunk->length();
  }
  return false;
}

arrow::Status AppendArrayCell(arrow::ArrayBuilder &builder,
                              const ArrayCell &cell) {
  arrow::ArraySpan span(*cell.array->data());
  auto st = builder.AppendArraySlice(span, cell.offset, 1);
  if (!st.IsNotImplemented()) {
    return st;
  }
  ARROW_ASSIGN_OR_RAISE(auto scalar, cell.array->GetScalar(cell.offset));
  return builder.AppendScalar(*scalar);
}

// Physical Parquet chunk identity: keyed by the physical BufferPoolForwardStore
// pointer (kept alive via store_ref inside the entry for the duration of a
// single ReadNext() call), column index, and row group ID. Two Parquet files
// in the same segment both having row_group 0 map to distinct keys.
struct ParquetChunkKey {
  const BufferPoolForwardStore *store{nullptr};
  int col_idx{0};
  int rg_id{0};

  bool operator==(const ParquetChunkKey &other) const {
    return store == other.store && col_idx == other.col_idx &&
           rg_id == other.rg_id;
  }
};

struct ParquetChunkKeyHash {
  size_t operator()(const ParquetChunkKey &key) const {
    size_t h = std::hash<const void *>{}(key.store);
    h = h * 31 + std::hash<int>{}(key.col_idx);
    h = h * 31 + std::hash<int>{}(key.rg_id);
    return h;
  }
};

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
    arrow::MemoryPool *memory_pool, MaterializeOptions options) {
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
  options.output_budget_bytes =
      std::max<size_t>(1, options.output_budget_bytes);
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
  const InitialBatchPlan batch_plan = EstimateInitialBatchPlan(
      *schema, vector_fields, options.output_budget_bytes);
  try {
    return std::make_shared<TopKMergeNode>(
        PrivateTag{}, std::move(recall_tasks), std::move(segments),
        std::move(output), descending, pool, memory_pool, std::move(schema),
        std::move(scalar_fields), std::move(vector_fields), batch_plan.rows,
        batch_plan.has_var_columns, options);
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
                             size_t initial_batch_rows, bool has_var_columns,
                             MaterializeOptions options)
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
      has_var_columns_(has_var_columns),
      options_(options) {}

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

arrow::Result<std::vector<std::shared_ptr<arrow::Array>>>
TopKMergeNode::fetch_vector_arrays(size_t start_offset, size_t count) const {
  std::vector<std::shared_ptr<arrow::Array>> result_arrays;
  if (vector_fields_.empty()) {
    return result_arrays;
  }
  constexpr size_t kNoGroup = std::numeric_limits<size_t>::max();
  const auto &winners = this->winners();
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
    const size_t segment = winners[start_offset + rank].segment;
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
  std::vector<std::vector<int>> group_rows(groups.size());
  uint32_t fetched_pos = 0;
  for (size_t g = 0; g < groups.size(); ++g) {
    group_rows[g].reserve(groups[g].ranks.size());
    for (uint32_t rank : groups[g].ranks) {
      group_rows[g].push_back(winners[start_offset + rank].row);
      if (interleaved) take_indices[rank] = fetched_pos;
      ++fetched_pos;
    }
  }

  std::shared_ptr<arrow::Array> indices_array;
  if (interleaved) {
    arrow::UInt32Builder positions(memory_pool_);
    ARROW_RETURN_NOT_OK(positions.AppendValues(take_indices.data(), count));
    ARROW_ASSIGN_OR_RAISE(indices_array, positions.Finish());
  }

  result_arrays.reserve(vector_fields_.size());
  arrow::compute::ExecContext context(memory_pool_);
  for (const auto &field : vector_fields_) {
    arrow::ArrayVector chunks;
    chunks.reserve(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) {
      Result<std::shared_ptr<arrow::Array>> array_res;
      if (field.field_schema_ptr->is_dense_vector()) {
        array_res = FetchVectorOp::fetch_dense_vector(
            *segments_[groups[g].segment], field.field_name, group_rows[g]);
      } else {
        array_res = FetchVectorOp::fetch_sparse_vector(
            *segments_[groups[g].segment], field.field_name, group_rows[g]);
      }
      if (!array_res) {
        return arrow::Status::ExecutionError("fetch vector failed:",
                                             array_res.error().c_str());
      }
      chunks.push_back(std::move(array_res.value()));
    }
    auto chunked = std::make_shared<arrow::ChunkedArray>(std::move(chunks));
    if (!interleaved) {
      ARROW_ASSIGN_OR_RAISE(
          auto combined, arrow::Concatenate(chunked->chunks(), memory_pool_));
      result_arrays.push_back(std::move(combined));
    } else {
      ARROW_ASSIGN_OR_RAISE(
          auto taken, arrow::compute::Take(
                          chunked, indices_array,
                          arrow::compute::TakeOptions::Defaults(), &context));
      ARROW_ASSIGN_OR_RAISE(
          auto combined,
          arrow::Concatenate(taken.chunked_array()->chunks(), memory_pool_));
      result_arrays.push_back(std::move(combined));
    }
  }
  return result_arrays;
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
TopKMergeNode::materialize_via_fetch() {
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
    size_t target_rows = std::clamp(
        options_.output_budget_bytes / bytes_per_row, kMinBatchRows, max_rows);
    if (has_var_columns_ && target_rows > count) {
      const size_t ramp_cap = std::min(max_rows, count * kVarRampUpFactor);
      target_rows = std::min(target_rows, ramp_cap);
    }
    next_batch_rows_ = target_rows;
  }
  return result;
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
TopKMergeNode::materialize() {
  const auto &winners = this->winners();
  const size_t remaining = winners.size() - offset_;
  const size_t max_rows = std::min(remaining, kMaxBatchRows);
  const size_t num_scalar_cols = scalar_fields_.size();
  const size_t vector_row_bytes = EstimateVectorRowBytes(vector_fields_);

  // Single-ReadNext() read scope: holds segment forward-store snapshots and
  // borrowed Parquet column chunks strictly within this materialize() call.
  // Destroying `scope` before returning releases every ParquetBufferPool pin
  // so slow consumers never retain cache pins between ReadNext() calls.
  struct PinnedChunk {
    BaseForwardStore::Ptr store_ref;
    ParquetBufferContextHandle handle;
    size_t bytes{0};
  };
  struct CachedTable {
    BaseForwardStore::Ptr store_ref;
    TablePtr table;
  };
  struct ReadScope {
    std::vector<std::unique_ptr<Segment::ForwardStoreSnapshot>> snapshots;
    std::vector<bool> snapshot_attempted;
    std::unordered_map<ParquetChunkKey, PinnedChunk, ParquetChunkKeyHash>
        pinned;
    std::unordered_map<const BaseForwardStore *, CachedTable> tables;
    size_t pinned_bytes{0};

    explicit ReadScope(size_t num_segments)
        : snapshots(num_segments), snapshot_attempted(num_segments, false) {}

    void clear_pins() {
      pinned.clear();
      pinned_bytes = 0;
    }

    ~ReadScope() {
      clear_pins();
    }
  };

  std::vector<std::shared_ptr<arrow::Array>> output_arrays;
  size_t selected_count = 0;
  bool fallback_needed = false;

  {
    ReadScope scope(segments_.size());

    auto get_snapshot =
        [&](size_t seg_idx) -> const Segment::ForwardStoreSnapshot * {
      if (!scope.snapshot_attempted[seg_idx]) {
        scope.snapshot_attempted[seg_idx] = true;
        scope.snapshots[seg_idx] =
            segments_[seg_idx]->create_forward_store_snapshot();
      }
      return scope.snapshots[seg_idx].get();
    };

    std::vector<std::vector<ArrayCell>> selected_cells(num_scalar_cols);
    std::vector<ArrayCell> row_cells(num_scalar_cols);
    std::vector<bool> is_local_row_id_col(num_scalar_cols, false);
    for (size_t c = 0; c < num_scalar_cols; ++c) {
      is_local_row_id_col[c] = (scalar_fields_[c] == LOCAL_ROW_ID);
    }

    size_t batch_output_bytes = 0;
    bool first_row_pin_degrade = false;

    for (size_t rank = 0; rank < max_rows; ++rank) {
      const auto &winner = winners[offset_ + rank];
      const auto *snapshot = get_snapshot(winner.segment);
      if (!snapshot) {
        if (rank == 0) {
          fallback_needed = true;
        }
        break;
      }

      size_t row_bytes = sizeof(float) + vector_row_bytes;
      bool stop_scan = false;

      for (size_t c = 0; c < num_scalar_cols; ++c) {
        if (is_local_row_id_col[c]) {
          row_bytes += sizeof(uint64_t);
          continue;
        }
        BaseForwardStore::Ptr store;
        int block_row = -1;
        if (!snapshot->resolve(scalar_fields_[c], winner.row, &store,
                               &block_row) ||
            !store) {
          if (rank == 0) {
            fallback_needed = true;
          }
          stop_scan = true;
          break;
        }

        const auto *bp_store =
            dynamic_cast<const BufferPoolForwardStore *>(store.get());
        std::shared_ptr<arrow::ChunkedArray> chunked;
        int64_t row_offset = 0;
        if (bp_store) {
          int phys_col_idx = -1;
          int rg_id = -1;
          int64_t local_in_rg = -1;
          if (!bp_store->locate_parquet_cell(scalar_fields_[c], block_row,
                                             &phys_col_idx, &rg_id,
                                             &local_in_rg)) {
            if (rank == 0) {
              fallback_needed = true;
            }
            stop_scan = true;
            break;
          }
          ParquetChunkKey key{bp_store, phys_col_idx, rg_id};
          auto it = scope.pinned.find(key);
          if (it != scope.pinned.end()) {
            chunked = it->second.handle.data();
          } else {
            if (rank > 0 && scope.pinned_bytes >= options_.pin_budget_bytes) {
              stop_scan = true;
              break;
            }
            auto handle = bp_store->acquire_parquet_chunk(phys_col_idx, rg_id);
            chunked = handle.data();
            if (!chunked) {
              return arrow::Status::ExecutionError(
                  "Failed to acquire Parquet column chunk");
            }
            const size_t chunk_bytes = TotalChunkedArrayBytes(*chunked);
            if (scope.pinned_bytes + chunk_bytes > options_.pin_budget_bytes) {
              if (rank > 0) {
                // Drop newly acquired handle immediately and emit the already
                // selected prefix within pin_budget_bytes.
                stop_scan = true;
                break;
              }
              // First-row degradation (single or multi-column chunks exceed
              // pin_budget_bytes): release all held pins immediately and
              // materialize this single row one column at a time.
              scope.clear_pins();
              first_row_pin_degrade = true;
              stop_scan = true;
              break;
            }
            scope.pinned_bytes += chunk_bytes;
            scope.pinned.emplace(
                key,
                PinnedChunk{std::move(store), std::move(handle), chunk_bytes});
          }
          row_offset = local_in_rg;
        } else {
          auto it = scope.tables.find(store.get());
          if (it == scope.tables.end()) {
            auto table = store->get_table();
            if (!table) {
              if (rank == 0) {
                fallback_needed = true;
              }
              stop_scan = true;
              break;
            }
            it = scope.tables
                     .emplace(store.get(),
                              CachedTable{std::move(store), std::move(table)})
                     .first;
          }
          chunked = it->second.table->GetColumnByName(scalar_fields_[c]);
          row_offset = block_row;
        }

        ArrayCell cell;
        if (!chunked || !LocateInChunkedArray(*chunked, row_offset, &cell) ||
            !cell.array->type()->Equals(
                schema_->field(static_cast<int>(c))->type())) {
          if (rank == 0) {
            fallback_needed = true;
          }
          stop_scan = true;
          break;
        }
        row_bytes += MeasureArrayElementBytes(*cell.array, cell.offset);
        row_cells[c] = cell;
      }

      if (stop_scan) {
        break;
      }
      if (rank > 0 &&
          batch_output_bytes + row_bytes > options_.output_budget_bytes) {
        break;
      }
      for (size_t c = 0; c < num_scalar_cols; ++c) {
        if (!is_local_row_id_col[c]) {
          selected_cells[c].push_back(row_cells[c]);
        }
      }
      batch_output_bytes += row_bytes;
      selected_count = rank + 1;
      if (selected_count == 1 &&
          batch_output_bytes >= options_.output_budget_bytes) {
        // Oversized single row admitted to guarantee forward progress.
        break;
      }
    }

    if (!fallback_needed) {
      output_arrays.reserve(num_scalar_cols + 1 + vector_fields_.size());
      if (first_row_pin_degrade) {
        // Column-by-column borrow -> copy 1 row -> release pin so at most a
        // single column chunk is pinned at any point during first-row fallback.
        const auto &winner = winners[offset_];
        const auto *snapshot = get_snapshot(winner.segment);
        for (size_t c = 0; c < num_scalar_cols; ++c) {
          if (is_local_row_id_col[c]) {
            arrow::UInt64Builder id_builder(memory_pool_);
            ARROW_RETURN_NOT_OK(
                id_builder.Append(static_cast<uint64_t>(winner.row)));
            ARROW_ASSIGN_OR_RAISE(auto arr, id_builder.Finish());
            output_arrays.push_back(std::move(arr));
            continue;
          }
          BaseForwardStore::Ptr store;
          int block_row = -1;
          if (!snapshot ||
              !snapshot->resolve(scalar_fields_[c], winner.row, &store,
                                 &block_row) ||
              !store) {
            fallback_needed = true;
            break;
          }
          std::unique_ptr<arrow::ArrayBuilder> builder;
          ARROW_RETURN_NOT_OK(arrow::MakeBuilder(
              memory_pool_, schema_->field(static_cast<int>(c))->type(),
              &builder));
          ARROW_RETURN_NOT_OK(builder->Reserve(1));

          const auto *bp_store =
              dynamic_cast<const BufferPoolForwardStore *>(store.get());
          if (bp_store) {
            int phys_col_idx = -1;
            int rg_id = -1;
            int64_t local_in_rg = -1;
            if (!bp_store->locate_parquet_cell(scalar_fields_[c], block_row,
                                               &phys_col_idx, &rg_id,
                                               &local_in_rg)) {
              fallback_needed = true;
              break;
            }
            // Local handle destroyed at end of this block before next column.
            auto handle = bp_store->acquire_parquet_chunk(phys_col_idx, rg_id);
            auto chunked = handle.data();
            ArrayCell cell;
            if (!chunked ||
                !LocateInChunkedArray(*chunked, local_in_rg, &cell) ||
                !cell.array->type()->Equals(
                    schema_->field(static_cast<int>(c))->type())) {
              fallback_needed = true;
              break;
            }
            ARROW_RETURN_NOT_OK(AppendArrayCell(*builder, cell));
          } else {
            auto it = scope.tables.find(store.get());
            if (it == scope.tables.end()) {
              auto table = store->get_table();
              if (!table) {
                fallback_needed = true;
                break;
              }
              it = scope.tables
                       .emplace(store.get(),
                                CachedTable{std::move(store), std::move(table)})
                       .first;
            }
            auto chunked = it->second.table->GetColumnByName(scalar_fields_[c]);
            ArrayCell cell;
            if (!chunked || !LocateInChunkedArray(*chunked, block_row, &cell) ||
                !cell.array->type()->Equals(
                    schema_->field(static_cast<int>(c))->type())) {
              fallback_needed = true;
              break;
            }
            ARROW_RETURN_NOT_OK(AppendArrayCell(*builder, cell));
          }
          ARROW_ASSIGN_OR_RAISE(auto arr, builder->Finish());
          output_arrays.push_back(std::move(arr));
        }
        selected_count = 1;
      } else {
        for (size_t c = 0; c < num_scalar_cols; ++c) {
          if (is_local_row_id_col[c]) {
            arrow::UInt64Builder id_builder(memory_pool_);
            ARROW_RETURN_NOT_OK(id_builder.Reserve(selected_count));
            for (size_t r = 0; r < selected_count; ++r) {
              ARROW_RETURN_NOT_OK(id_builder.Append(
                  static_cast<uint64_t>(winners[offset_ + r].row)));
            }
            ARROW_ASSIGN_OR_RAISE(auto arr, id_builder.Finish());
            output_arrays.push_back(std::move(arr));
            continue;
          }
          std::unique_ptr<arrow::ArrayBuilder> builder;
          ARROW_RETURN_NOT_OK(arrow::MakeBuilder(
              memory_pool_, schema_->field(static_cast<int>(c))->type(),
              &builder));
          ARROW_RETURN_NOT_OK(builder->Reserve(selected_count));
          for (const auto &cell : selected_cells[c]) {
            ARROW_RETURN_NOT_OK(AppendArrayCell(*builder, cell));
          }
          ARROW_ASSIGN_OR_RAISE(auto arr, builder->Finish());
          output_arrays.push_back(std::move(arr));
        }
      }
    }
    // `scope` destructs here, releasing all ParquetBufferPool pins immediately.
  }

  if (fallback_needed) {
    return materialize_via_fetch();
  }

  arrow::FloatBuilder scores(memory_pool_);
  ARROW_RETURN_NOT_OK(scores.Reserve(selected_count));
  for (size_t r = 0; r < selected_count; ++r) {
    ARROW_RETURN_NOT_OK(scores.Append(winners[offset_ + r].score));
  }
  ARROW_ASSIGN_OR_RAISE(auto score_array, scores.Finish());
  output_arrays.push_back(std::move(score_array));

  if (!vector_fields_.empty()) {
    ARROW_ASSIGN_OR_RAISE(auto vec_arrays,
                          fetch_vector_arrays(offset_, selected_count));
    for (auto &arr : vec_arrays) {
      output_arrays.push_back(std::move(arr));
    }
  }

  offset_ += selected_count;
  return arrow::RecordBatch::Make(schema_, static_cast<int64_t>(selected_count),
                                  std::move(output_arrays));
}

std::unique_ptr<arrow::RecordBatchReader> TopKMergeNode::make_reader() {
  return std::make_unique<Reader>(shared_from_this());
}

}  // namespace zvec::sqlengine
