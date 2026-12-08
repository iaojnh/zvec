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

#include "plan_info.h"
#include <algorithm>
#include <functional>
#include <utility>
#include <vector>
#include <arrow/api.h>
#include <arrow/util/async_generator.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/pattern/expected.hpp>
#include "db/common/error_code.h"
#include "db/common/global_resource.h"
#include "db/common/parquet_read_status.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::sqlengine {

namespace {

arrow::acero::BackpressureOptions SourceBackpressure(size_t max_queued_bytes) {
  if (!max_queued_bytes) return {};
  const auto resume = std::max<size_t>(1, max_queued_bytes / 2);
  const auto pause = std::max<size_t>(resume, max_queued_bytes - 1);
  return {resume, pause};
}

arrow::Result<arrow::acero::QueryOptions> QueryOptions(arrow::MemoryPool *pool,
                                                       bool budgeted) {
  arrow::acero::QueryOptions options;
  options.memory_pool = pool;
  if (budgeted) {
    auto &resources = GlobalResource::Instance();
    options.custom_cpu_executor = resources.arrow_query_thread_pool();
    options.custom_io_executor = resources.arrow_io_thread_pool();
    if (!options.custom_cpu_executor || !options.custom_io_executor) {
      return arrow::Status::OutOfMemory("Managed Arrow executors unavailable");
    }
  } else {
    options.custom_cpu_executor = arrow::internal::GetCpuThreadPool();
  }
  return options;
}

void collect_finishers(const arrow::acero::Declaration &plan,
                       std::vector<std::function<arrow::Future<>()>> *out) {
  if (auto *async =
          dynamic_cast<const AsyncSourceNodeOptions *>(plan.options.get())) {
    if (async->finish) out->push_back(async->finish);
  }
  for (const auto &input : plan.inputs) {
    if (auto *child = std::get_if<arrow::acero::Declaration>(&input)) {
      collect_finishers(*child, out);
    }
  }
}

arrow::Future<> run_finishers(
    const std::vector<std::function<arrow::Future<>()>> &finishers) {
  if (finishers.empty()) return arrow::Future<>::MakeFinished();
  std::vector<arrow::Future<>> pending;
  pending.reserve(finishers.size());
  for (const auto &fn : finishers) {
    if (fn) pending.push_back(fn());
  }
  return arrow::AllComplete(pending);
}

class AsyncPlanStream {
 public:
  using Batch = std::optional<arrow::compute::ExecBatch>;
  ~AsyncPlanStream() {
    if (plan && started && !plan->finished().is_finished()) {
      plan->StopProducing();
      plan->finished().AddCallback(
          [keep = plan, fns = finishers](const arrow::Status &) {
            (void)run_finishers(fns);
          });
    }
  }
  std::shared_ptr<arrow::acero::ExecPlan> plan;
  arrow::AsyncGenerator<Batch> generator;
  std::vector<std::function<arrow::Future<>()>> finishers;
  bool started{false};
};

class BoundedPlanReader : public arrow::RecordBatchReader {
 public:
  static arrow::Result<std::unique_ptr<arrow::RecordBatchReader>> Make(
      const arrow::acero::Declaration &declaration, size_t max_queued_bytes,
      arrow::MemoryPool *pool, bool budgeted) {
    ARROW_ASSIGN_OR_RAISE(auto options, QueryOptions(pool, budgeted));
    arrow::compute::ExecContext context(pool, options.custom_cpu_executor);
    ARROW_ASSIGN_OR_RAISE(auto plan,
                          arrow::acero::ExecPlan::Make(options, context));
    std::vector<std::function<arrow::Future<>()>> finishers;
    collect_finishers(declaration, &finishers);
    arrow::AsyncGenerator<std::optional<arrow::compute::ExecBatch>> generator;
    std::shared_ptr<arrow::Schema> schema;
    auto with_sink = arrow::acero::Declaration::Sequence(
        {declaration,
         {"sink",
          arrow::acero::SinkNodeOptions{
              &generator, &schema, SourceBackpressure(max_queued_bytes)}}});
    ARROW_RETURN_NOT_OK(with_sink.AddToPlan(plan.get()));
    ARROW_RETURN_NOT_OK(plan->Validate());
    auto reader =
        arrow::acero::MakeGeneratorReader(schema, std::move(generator), pool);
    auto result = std::make_unique<BoundedPlanReader>(
        plan, std::move(reader), std::move(finishers));
    plan->StartProducing();
    result->started_ = true;
    return result;
  }

  BoundedPlanReader(std::shared_ptr<arrow::acero::ExecPlan> plan,
                    std::shared_ptr<arrow::RecordBatchReader> reader,
                    std::vector<std::function<arrow::Future<>()>> finishers)
      : plan_(std::move(plan)),
        reader_(std::move(reader)),
        schema_(reader_->schema()),
        finishers_(std::move(finishers)) {}

  ~BoundedPlanReader() override {
    if (started_) static_cast<void>(Close());
  }

  std::shared_ptr<arrow::Schema> schema() const override {
    return schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override {
    if (!reader_) return arrow::Status::Invalid("Document ID reader is closed");
    auto status = reader_->ReadNext(batch);
    if (!status.ok()) {
      static_cast<void>(Close());
      return status;
    }
    if (!*batch) {
      auto finish_status = plan_->finished().status();
      if (finish_status.ok()) finish_status = run_finishers(finishers_).status();
      return finish_status;
    }
    return status;
  }

  arrow::Status Close() override {
    if (!reader_) return arrow::Status::OK();
    auto finished = plan_->finished();
    if (!finished.is_finished()) plan_->StopProducing();
    auto status = finished.status();
    auto child_status = run_finishers(finishers_).status();
    reader_.reset();
    plan_.reset();
    finishers_.clear();
    if (status.IsCancelled()) status = arrow::Status::OK();
    return status.ok() ? child_status : status;
  }

 private:
  std::shared_ptr<arrow::acero::ExecPlan> plan_;
  std::shared_ptr<arrow::RecordBatchReader> reader_;
  std::shared_ptr<arrow::Schema> schema_;
  std::vector<std::function<arrow::Future<>()>> finishers_;
  bool started_{false};
};

}  // namespace

arrow::Result<std::shared_ptr<arrow::Table>> ExecuteManagedPlanToTable(
    arrow::acero::Declaration declaration, arrow::MemoryPool *pool) {
  arrow::acero::QueryOptions options;
  options.use_threads = false;
  options.memory_pool = pool;
  options.custom_io_executor =
      GlobalResource::Instance().arrow_io_thread_pool();
  if (!options.custom_io_executor) {
    return arrow::Status::OutOfMemory("Managed Arrow I/O executor unavailable");
  }
  return arrow::acero::DeclarationToTable(std::move(declaration), options);
}

Result<PlanStream> PlanInfo::execute_to_generator(size_t max_queued_bytes) {
  auto make = [&]() -> arrow::Result<PlanStream> {
    auto stream = std::make_shared<AsyncPlanStream>();
    auto *pool = budgeted_ ? detail::GetParquetQueryMemoryPool().get()
                           : arrow::default_memory_pool();
    ARROW_ASSIGN_OR_RAISE(auto options, QueryOptions(pool, budgeted_));
    collect_finishers(plan_, &stream->finishers);
    arrow::compute::ExecContext context(pool, options.custom_cpu_executor);
    ARROW_ASSIGN_OR_RAISE(stream->plan,
                          arrow::acero::ExecPlan::Make(options, context));
    auto with_sink = arrow::acero::Declaration::Sequence(
        {plan_,
         {"sink", arrow::acero::SinkNodeOptions{
                      &stream->generator, nullptr,
                      SourceBackpressure(max_queued_bytes)}}});
    ARROW_RETURN_NOT_OK(with_sink.AddToPlan(stream->plan.get()));
    ARROW_RETURN_NOT_OK(stream->plan->Validate());
    stream->started = true;
    stream->plan->StartProducing();
    PlanStream result;
    result.generator = [stream] {
      return stream->generator().Then(
          [stream](const AsyncPlanStream::Batch &batch)
              -> arrow::Future<AsyncPlanStream::Batch> {
            if (batch)
              return arrow::Future<AsyncPlanStream::Batch>::MakeFinished(batch);
            return stream->plan->finished().Then([stream] {
              return run_finishers(stream->finishers).Then([] {
                return AsyncPlanStream::Batch{};
              });
            });
          });
    };
    result.close = [stream] {
      stream->plan->StopProducing();
      return stream->plan->finished().Then(
          [stream] { return run_finishers(stream->finishers); },
          [stream](const arrow::Status &status) {
            return run_finishers(stream->finishers).Then([status] {
              return status.IsCancelled() ? arrow::Status::OK() : status;
            });
          });
    };
    return result;
  };
  auto result = make();
  if (!result.ok()) {
    return tl::make_unexpected(Status(detail::ReadStatusCode(result.status()),
                                      result.status().ToString()));
  }
  return std::move(*result);
}

Status PlanInfo::project(const std::vector<std::string> &columns) {
  if (schema_->field_names() == columns) return Status::OK();
  std::vector<arrow::compute::Expression> expressions;
  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (const auto &name : columns) {
    auto field = schema_->GetFieldIndex(name) >= 0
                     ? schema_->GetFieldByName(name)
                     : nullptr;
    if (!field) {
      return Status::InternalError("Segment output is missing field: ", name);
    }
    expressions.push_back(arrow::compute::field_ref(name));
    fields.push_back(std::move(field));
  }
  plan_ = arrow::acero::Declaration{
      "project",
      {std::move(plan_)},
      arrow::acero::ProjectNodeOptions{std::move(expressions), columns}};
  schema_ = arrow::schema(std::move(fields));
  return Status::OK();
}

Result<std::unique_ptr<arrow::RecordBatchReader>> PlanInfo::execute_to_reader(
    size_t max_queued_bytes) {
  auto *pool = budgeted_ ? detail::GetParquetQueryMemoryPool().get()
                         : arrow::default_memory_pool();
  if (budgeted_ && !max_queued_bytes) max_queued_bytes = 64 * 1024;
  std::vector<std::function<arrow::Future<>()>> finishers;
  collect_finishers(plan_, &finishers);
  auto res = max_queued_bytes || !finishers.empty()
                 ? BoundedPlanReader::Make(plan_, max_queued_bytes, pool,
                                           budgeted_)
                 : arrow::acero::DeclarationToReader(plan_, true, pool);
  if (!res.ok()) {
    if (detail::ReadStatusCode(res.status()) != StatusCode::INTERNAL_ERROR)
      return tl::make_unexpected(Status(detail::ReadStatusCode(res.status()),
                                        res.status().ToString()));
    return tl::make_unexpected(Status::InternalError(
        "execute plan_info failed: ", res.status().ToString()));
  }
  return res.MoveValueUnsafe();
}

}  // namespace zvec::sqlengine
