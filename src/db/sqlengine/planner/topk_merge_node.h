// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <arrow/util/async_generator.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include "db/index/column/common/index_results.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"
#include "db/sqlengine/planner/topk_candidates.h"

namespace zvec::sqlengine {

// Synchronous per-segment rank recall tasks feed a bounded global heap. Output
// fields (scalars and any requested vectors) are fetched only for the global
// winners, in memory-targeted batches, after selection is complete.
class TopKMergeNode : public std::enable_shared_from_this<TopKMergeNode> {
  struct PrivateTag {};

 public:
  using RecallTask = std::function<Result<IndexResults::Ptr>()>;

  static Result<std::shared_ptr<TopKMergeNode>> Create(
      std::vector<RecallTask> recall_tasks, std::vector<Segment::Ptr> segments,
      QueryInfo::Ptr output, bool descending, ailego::ThreadPool *pool);

  TopKMergeNode(PrivateTag, std::vector<RecallTask> recall_tasks,
                std::vector<Segment::Ptr> segments, QueryInfo::Ptr output,
                bool descending, ailego::ThreadPool *pool,
                std::shared_ptr<arrow::Schema> schema,
                std::vector<std::string> scalar_fields,
                std::vector<FieldAndSchema> vector_fields,
                size_t initial_batch_rows);

  std::shared_ptr<arrow::Schema> schema() const {
    return schema_;
  }
  arrow::AsyncGenerator<std::optional<arrow::compute::ExecBatch>> gen();

 private:
  arrow::Status prepare();
  arrow::Status merge_result(size_t segment, IndexResults &results,
                             uint32_t limit);
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> materialize();
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> fetch(
      size_t segment, const std::vector<int> &rows,
      std::shared_ptr<arrow::Array> scores) const;

  std::vector<RecallTask> tasks_;
  std::vector<Segment::Ptr> segments_;
  QueryInfo::Ptr output_;
  TopKCandidates candidates_;
  const auto &winners() const {
    return candidates_.rows();
  }
  ailego::ThreadPool *pool_;
  std::shared_ptr<arrow::Schema> schema_;
  std::vector<std::string> scalar_fields_;
  std::vector<FieldAndSchema> vector_fields_;
  size_t next_batch_rows_{1024};
  size_t offset_{0};
  bool prepared_{false};
};

}  // namespace zvec::sqlengine
