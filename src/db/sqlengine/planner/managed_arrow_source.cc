// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/sqlengine/planner/managed_arrow_source.h"
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <optional>
#include <utility>
#include <arrow/acero/options.h>
#include <arrow/acero/query_context.h>
#include <arrow/record_batch.h>
#include <arrow/util/align_util.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/thread_pool.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/managed_arrow.h"

namespace zvec::detail {
namespace {

using Pool = ailego::MemoryLimitPool;
using Batch = std::optional<arrow::compute::ExecBatch>;

// Deliver each batch inline on the plan's CPU executor. A downstream LIMIT
// can then stop the source before another read, and a paused sink does not
// leave an independent reader prefetching more batches.
class ManagedArrowSource : public arrow::acero::ExecNode {
 public:
  ManagedArrowSource(arrow::acero::ExecPlan *plan,
                     const arrow::acero::SourceNodeOptions &options)
      : ExecNode(plan, {}, {}, options.output_schema),
        generator_(options.generator),
        ordering_(options.ordering) {}

  ManagedArrowSource(arrow::acero::ExecPlan *plan,
                     std::shared_ptr<arrow::RecordBatchReader> reader)
      : ExecNode(plan, {}, {}, reader->schema()),
        generator_(ReadOnExecutor(
            std::move(reader), plan->query_context()->io_context()->executor(),
            &stopped_)),
        ordering_(arrow::compute::Ordering::Implicit()),
        reads_on_io_(true) {}

  const char *kind_name() const override {
    return "ZvecManagedSource";
  }

  const arrow::compute::Ordering &ordering() const override {
    return ordering_;
  }

  arrow::Status InputReceived(ExecNode *, arrow::compute::ExecBatch) override {
    return arrow::Status::Invalid("Managed source has no inputs");
  }

  arrow::Status InputFinished(ExecNode *, int) override {
    return arrow::Status::Invalid("Managed source has no inputs");
  }

  arrow::Status StartProducing() override {
    cpu_ = plan_->query_context()->executor();
    ARROW_ASSIGN_OR_RAISE(done_, plan_->query_context()->BeginExternalTask(
                                     "Managed Arrow source"));
    if (done_.is_valid()) {
      if (reads_on_io_) {
        pump();
      } else {
        schedule_cpu();
      }
    }
    return arrow::Status::OK();
  }

  void PauseProducing(ExecNode *, int32_t counter) override {
    std::lock_guard lock(mutex_);
    if (stopped_ || counter <= counter_) return;
    counter_ = counter;
    paused_ = true;
  }

  void ResumeProducing(ExecNode *, int32_t counter) override {
    wake_producer(counter);
  }

 protected:
  arrow::Status StopProducingImpl() override {
    read_context_->cancel();
    wake_producer(std::nullopt);
    return arrow::Status::OK();
  }

 private:
  static arrow::AsyncGenerator<Batch> ReadOnExecutor(
      std::shared_ptr<arrow::RecordBatchReader> reader,
      arrow::internal::Executor *executor, const std::atomic<bool> *stopped) {
    return [reader = std::move(reader), executor,
            stopped]() -> arrow::Future<Batch> {
      auto read = executor->Submit(
          [reader, stopped,
           read = Pool::CurrentReadAdmission()]() -> arrow::Result<Batch> {
            Pool::ScopedReadAdmission scope(read);
            if (stopped->load()) return Batch{};
            if (read->cancelled())
              return arrow::Status::Cancelled("Managed source stopped");
            try {
              auto batch = reader->Next();
              if (stopped->load()) return Batch{};
              if (!batch.ok()) {
                if (read->cancelled()) {
                  return arrow::Status::Cancelled("Managed source stopped");
                }
                return batch.status();
              }
              if (!*batch) return Batch{};
              return Batch{arrow::compute::ExecBatch(**batch)};
            } catch (const ParquetOpenError &error) {
              if (stopped->load()) return Batch{};
              if (read->cancelled()) {
                return arrow::Status::Cancelled("Managed source stopped");
              }
              return ArrowReadStatus(error.status());
            } catch (const std::bad_alloc &error) {
              if (stopped->load()) return Batch{};
              if (read->cancelled()) {
                return arrow::Status::Cancelled("Managed source stopped");
              }
              return ArrowReadAllocationError(error,
                                              "Managed source read allocation");
            } catch (const std::exception &error) {
              if (stopped->load()) return Batch{};
              if (read->cancelled()) {
                return arrow::Status::Cancelled("Managed source stopped");
              }
              return arrow::Status::ExecutionError(
                  "Managed source read failed: ", error.what());
            }
          });
      if (!read.ok()) return read.status();
      return std::move(*read);
    };
  }

  void wake_producer(std::optional<int32_t> counter) {
    bool wake;
    {
      std::lock_guard lock(mutex_);
      if (counter && *counter <= counter_) return;
      if (counter) counter_ = *counter;
      paused_ = false;
      wake = std::exchange(waiting_, false);
    }
    if (wake) schedule_cpu();
  }

  bool park_if_paused() {
    std::lock_guard lock(mutex_);
    if (stopped_ || !paused_) return false;
    waiting_ = true;
    return true;
  }

  // A successful enqueue hands completion to the queued task. A rejected
  // enqueue leaves completion with this caller, which has no successor.
  void schedule_cpu() {
    arrow::Status status;
    try {
      status = cpu_->Spawn([this] { pump(); });
    } catch (const std::bad_alloc &) {
      status = terminal_status_ && !terminal_status_->ok()
                   ? std::move(*terminal_status_)
                   : std::move(allocation_failure_);
    }
    if (!status.ok()) finish(std::move(status));
  }

  void resume_after_read(const arrow::Result<Batch> &read) {
    arrow::Status status;
    bool has_batch = false;
    try {
      status = set_pending(read, &has_batch);
    } catch (const std::bad_alloc &) {
      status = std::move(allocation_failure_);
    }
    if (!has_batch) terminal_status_.emplace(std::move(status));
    schedule_cpu();
  }

  arrow::Status take_cancelled() noexcept {
    if (!cancelled_failure_.ok()) {
      return std::move(cancelled_failure_);
    }
    try {
      return arrow::Status::Cancelled("Managed source stopped");
    } catch (const std::bad_alloc &) {
      return std::move(allocation_failure_);
    }
  }

  arrow::Status set_pending(const arrow::Result<Batch> &read, bool *has_batch) {
    if (stopped_) return arrow::Status::OK();
    if (!read.ok()) {
      if (read_context_->cancelled()) {
        return take_cancelled();
      }
      return read.status();
    }
    pending_ = *read;
    *has_batch = pending_.has_value();
    return arrow::Status::OK();
  }

  void pump() {
    arrow::Status status;
    bool handoff = false;
    try {
      while (!stopped_) {
        if (park_if_paused()) return;
        if (terminal_status_) {
          status = std::move(*terminal_status_);
          break;
        }
        if (pending_) {
          if (!cpu_->IsCurrentExecutor()) {
            handoff = true;
            break;
          }
          auto deliver_admission =
              std::make_shared<Pool::ReadAdmissionContext>(read_context_);
          Pool::ScopedReadAdmission scope(deliver_admission);
          if (deliver_admission->cancelled()) {
            status = stopped_ ? arrow::Status::OK() : take_cancelled();
            break;
          }
          status = deliver();
          if (!status.ok()) {
            if (stopped_) {
              status = arrow::Status::OK();
            } else if (!status.IsCancelled() &&
                       deliver_admission->cancelled()) {
              status = take_cancelled();
            }
            break;
          }
          continue;
        }

        auto read_admission =
            std::make_shared<Pool::ReadAdmissionContext>(read_context_);
        Pool::ScopedReadAdmission scope(read_admission);
        if (read_admission->cancelled()) {
          status = stopped_ ? arrow::Status::OK() : take_cancelled();
          break;
        }
        auto next = generator_();
        try {
          if (next.TryAddCallback([this] {
                return [this](const arrow::Result<Batch> &result) {
                  resume_after_read(result);
                };
              })) {
            return;
          }
        } catch (const std::bad_alloc &) {
          // The callback was never installed. A submitted reader still
          // holds its source until the independent I/O worker finishes.
          read_admission->cancel();
          if (reads_on_io_) next.Wait();
          throw;
        }
        bool has_batch = false;
        status = set_pending(next.result(), &has_batch);
        if (!status.ok() && !status.IsCancelled() && !stopped_ &&
            read_admission->cancelled()) {
          status = take_cancelled();
        }
        if (!has_batch) break;
      }
    } catch (const ParquetOpenError &error) {
      if (stopped_) {
        status = arrow::Status::OK();
      } else if (read_context_->cancelled()) {
        status = take_cancelled();
      } else {
        try {
          status = ArrowReadStatus(error.status());
        } catch (const std::bad_alloc &) {
          status = std::move(allocation_failure_);
        }
      }
    } catch (const std::bad_alloc &error) {
      if (stopped_) {
        status = arrow::Status::OK();
      } else if (read_context_->cancelled()) {
        status = take_cancelled();
      } else if (dynamic_cast<const ParquetRowTooLarge *>(&error)) {
        try {
          status = ArrowReadAllocationError(error, "Managed source allocation");
        } catch (const std::bad_alloc &) {
          status = std::move(allocation_failure_);
        }
      } else {
        status = std::move(allocation_failure_);
      }
    } catch (const std::exception &error) {
      if (stopped_) {
        status = arrow::Status::OK();
      } else if (read_context_->cancelled()) {
        status = take_cancelled();
      } else {
        try {
          status = arrow::Status::ExecutionError(
              "Managed source execution failed: ", error.what());
        } catch (const std::bad_alloc &) {
          status = std::move(allocation_failure_);
        }
      }
    }
    if (handoff) {
      schedule_cpu();
    } else if (!cpu_->IsCurrentExecutor() && status.ok() && !stopped_) {
      terminal_status_.emplace(std::move(status));
      schedule_cpu();
    } else {
      finish(std::move(status));
    }
  }

  void finish(arrow::Status status) {
    auto done = std::exchange(done_, {});
    pending_.reset();
    generator_ = {};
    if (status.ok() && !stopped_) {
      try {
        auto finish_admission =
            std::make_shared<Pool::ReadAdmissionContext>(read_context_);
        Pool::ScopedReadAdmission scope(finish_admission);
        if (finish_admission->cancelled()) {
          status = stopped_ ? arrow::Status::OK() : take_cancelled();
        } else {
          status = output_->InputFinished(this, produced_);
          if (!status.ok()) {
            if (stopped_) {
              status = arrow::Status::OK();
            } else if (!status.IsCancelled() && finish_admission->cancelled()) {
              status = take_cancelled();
            }
          }
        }
      } catch (const std::bad_alloc &) {
        if (stopped_) {
          status = arrow::Status::OK();
        } else if (read_context_->cancelled()) {
          status = take_cancelled();
        } else {
          status = std::move(allocation_failure_);
        }
      } catch (const std::exception &error) {
        if (stopped_) {
          status = arrow::Status::OK();
        } else if (read_context_->cancelled()) {
          status = take_cancelled();
        } else {
          try {
            status = arrow::Status::ExecutionError(
                "Managed source finish failed: ", error.what());
          } catch (const std::bad_alloc &) {
            status = std::move(allocation_failure_);
          }
        }
      }
    }
    auto failure = std::move(completion_failure_);
    try {
      done.MarkFinished(std::move(status));
    } catch (const std::bad_alloc &) {
      // Arrow allocates result storage before marking a Future finished.
      // Retry only before publication, while this task still owns completion.
      if (done.is_finished()) throw;
      done.MarkFinished(std::move(failure));
    }
  }

  arrow::Status deliver() {
    auto *context = plan_->query_context();
    const auto length = pending_->length;
    const auto size =
        context->options().use_legacy_batching
            ? length
            : std::min<int64_t>(length - offset_,
                                arrow::acero::ExecPlan::kMaxBatchSize);
    auto batch =
        size == length ? std::move(*pending_) : pending_->Slice(offset_, size);
    offset_ += size;
    if (offset_ == length) {
      offset_ = 0;
      pending_.reset();
    }
    if (!ordering_.is_unordered()) batch.index = produced_;
    ++produced_;
    ARROW_RETURN_NOT_OK(AlignBatch(batch, *context));
    return output_->InputReceived(this, std::move(batch));
  }

  static arrow::Status AlignBatch(arrow::compute::ExecBatch &batch,
                                  arrow::acero::QueryContext &context) {
    using Handling = arrow::acero::UnalignedBufferHandling;
    const auto handling = context.options().unaligned_buffer_handling.value_or(
        arrow::acero::GetDefaultUnalignedBufferHandling());
    if (handling == Handling::kIgnore) return arrow::Status::OK();
    for (auto &value : batch.values) {
      if (!value.is_array() ||
          arrow::util::CheckAlignment(*value.array(),
                                      arrow::util::kValueAlignment))
        continue;
      if (handling == Handling::kError) {
        return arrow::Status::Invalid("Unaligned managed source buffer");
      }
      if (handling == Handling::kReallocate) {
        ARROW_ASSIGN_OR_RAISE(
            value, arrow::util::EnsureAlignment(value.array(),
                                                arrow::util::kValueAlignment,
                                                context.memory_pool()));
      } else {
        LOG_WARN("Unaligned managed source buffer");
      }
    }
    return arrow::Status::OK();
  }

  // The source owns cancellation across its lifetime. Each pull starts a new
  // lazy wait budget, inheriting only cancellation and an explicit deadline.
  const std::shared_ptr<Pool::ReadAdmissionContext> read_context_ =
      std::make_shared<Pool::ReadAdmissionContext>(
          Pool::CurrentReadAdmission());
  arrow::AsyncGenerator<Batch> generator_;
  arrow::compute::Ordering ordering_;
  const bool reads_on_io_{false};
  arrow::internal::Executor *cpu_{nullptr};
  arrow::Future<> done_;
  arrow::Status allocation_failure_{
      arrow::Status::OutOfMemory("Managed source task allocation")};
  arrow::Status cancelled_failure_{
      arrow::Status::Cancelled("Managed source stopped")};
  arrow::Status completion_failure_{
      arrow::Status::OutOfMemory("Managed source completion allocation")};
  std::optional<arrow::Status> terminal_status_;
  Batch pending_;
  int64_t offset_{0};
  int produced_{0};
  std::mutex mutex_;
  int32_t counter_{0};
  bool paused_{false};
  bool waiting_{false};
};

constexpr char kManagedSource[] = "zvec_managed_source";

arrow::Result<arrow::acero::ExecNode *> MakeManagedSource(
    arrow::acero::ExecPlan *plan, std::vector<arrow::acero::ExecNode *> inputs,
    const arrow::acero::ExecNodeOptions &options) try {
  if (inputs.empty()) {
    if (auto *source =
            dynamic_cast<const arrow::acero::SourceNodeOptions *>(&options);
        source && source->generator && source->output_schema) {
      return plan->EmplaceNode<ManagedArrowSource>(plan, *source);
    }
    if (auto *source = dynamic_cast<
            const arrow::acero::RecordBatchReaderSourceNodeOptions *>(&options);
        source && source->reader) {
      return plan->EmplaceNode<ManagedArrowSource>(plan, source->reader);
    }
  }
  return arrow::Status::Invalid("Invalid managed Arrow source");
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Creating managed Arrow source");
}

}  // namespace

arrow::Status BindManagedArrowSources(arrow::acero::Declaration &declaration) {
  static const auto registered =
      arrow::acero::default_exec_factory_registry()->AddFactory(
          kManagedSource, MakeManagedSource);
  ARROW_RETURN_NOT_OK(registered);
  if (declaration.factory_name == "source" ||
      declaration.factory_name == "record_batch_reader_source") {
    declaration.factory_name = kManagedSource;
  }
  for (auto &input : declaration.inputs) {
    if (auto *child = std::get_if<arrow::acero::Declaration>(&input)) {
      ARROW_RETURN_NOT_OK(BindManagedArrowSources(*child));
    }
  }
  return arrow::Status::OK();
}

}  // namespace zvec::detail
