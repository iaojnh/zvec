// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include <arrow/record_batch.h>
#include <arrow/status.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/managed_arrow.h"

namespace zvec::detail {

// Only contended, required Parquet decodes enter this queue. Each turn lasts
// for one attempt to reconstruct a batch and never follows the returned batch.
class ParquetReadAdmission {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr auto kWaitBudget = std::chrono::milliseconds(100);

  class Turn {
   public:
    Turn() = default;
    explicit Turn(Clock::time_point deadline) : deadline_(deadline) {}
    ~Turn();

    Turn(const Turn &) = delete;
    Turn &operator=(const Turn &) = delete;

    bool contended() const noexcept;
    bool acquire();
    // The default deadline starts at the first acquisition attempt, after a
    // healthy read has had an opportunity to finish without queuing.
    Clock::time_point deadline() const noexcept {
      return deadline_.value_or(Clock::time_point::max());
    }

   private:
    enum class State { kUnused, kAcquired, kExpired };
    State state_{State::kUnused};
    std::optional<Clock::time_point> deadline_;
  };

 private:
  friend struct ParquetReadAdmissionTestAccess;
  struct Waiter {
    std::condition_variable ready;
    Waiter *previous{nullptr};
    Waiter *next{nullptr};
  };

  static ParquetReadAdmission &instance();
  void remove(Waiter &waiter);
  void wake_next();

  std::atomic<bool> busy_{false};
  std::mutex mutex_;
  bool held_{false};
  Waiter *head_{nullptr};
  Waiter *tail_{nullptr};
};

// Only a refused storage allocation enters the FIFO. Drop the unpublished
// decoder before queuing, so two readers cannot hold each other's headroom.
template <typename Attempt, typename Discard>
arrow::Status WithParquetAdmission(Attempt attempt, Discard discard,
                                   bool optional = false) {
  using Pool = ailego::MemoryLimitPool;
  const auto context = Pool::CurrentReadAdmission();
  const auto stopped = [&] { return context && context->cancelled(); };
  const auto cancelled = [] {
    return arrow::Status::Cancelled("Parquet read cancelled");
  };
  if (stopped()) {
    discard();
    return cancelled();
  }
  auto run = [&]() -> arrow::Status {
    if (stopped()) return cancelled();
    arrow::Status status;
    try {
      status = attempt();
    } catch (const std::bad_alloc &) {
      status =
          arrow::Status::OutOfMemory("Allocating Parquet reader workspace");
    }
    return stopped() ? cancelled() : status;
  };
  if (optional) {
    ailego::MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto status = run();
    if (!status.ok()) discard();
    return status;
  }
  ParquetReadAdmission::Turn turn;
  {
    ailego::MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto status = run();
    if (!status.IsOutOfMemory() || !immediate.denied()) {
      if (status.IsCancelled()) discard();
      return status;
    }
  }
  discard();
  if (!turn.acquire()) {
    if (stopped()) return cancelled();
    return arrow::Status::OutOfMemory(
        "Timed out waiting for Parquet decode memory");
  }
  ailego::MemoryLimitPool::ScopedAdmissionDeadline deadline(turn.deadline());
  auto status = run();
  if (!status.ok()) discard();
  return status;
}

class BudgetedParquetBatchReader final : public arrow::RecordBatchReader {
 public:
  static arrow::Result<std::unique_ptr<arrow::RecordBatchReader>> Make(
      parquet::arrow::FileReader &file, int group, std::vector<int> columns,
      int64_t batch_rows);

  std::shared_ptr<arrow::Schema> schema() const override {
    return schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override;

 private:
  BudgetedParquetBatchReader(parquet::arrow::FileReader &file, int group,
                             std::vector<int> columns, int64_t batch_rows)
      : file_(file),
        group_(group),
        columns_(std::move(columns)),
        batch_rows_(batch_rows) {}

  arrow::Status open();
  arrow::Status next(std::shared_ptr<arrow::RecordBatch> *batch);

  parquet::arrow::FileReader &file_;
  int group_;
  std::vector<int> columns_;
  int64_t batch_rows_;
  int64_t delivered_{0};
  arrow::Status failure_;
  std::unique_ptr<arrow::RecordBatchReader> reader_;
  std::shared_ptr<arrow::Schema> schema_;
};

}  // namespace zvec::detail
