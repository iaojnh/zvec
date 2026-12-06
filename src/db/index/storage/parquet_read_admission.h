// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <type_traits>
#include <arrow/status.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::detail {

// Only contended, required Parquet decodes enter this queue. Each turn lasts
// for one attempt to reconstruct a batch and never follows the returned batch.
class ParquetReadAdmission {
 public:
  using Clock = std::chrono::steady_clock;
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
template <typename Attempt, typename Discard,
          typename ContentionCheck = std::nullptr_t>
arrow::Status WithParquetAdmission(Attempt attempt, Discard discard,
                                   bool optional = false,
                                   ContentionCheck on_contention = nullptr) {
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
  if (!turn.contended()) {
    ailego::MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto status = run();
    if (!status.IsOutOfMemory() || !immediate.denied()) {
      if (status.IsCancelled()) discard();
      return status;
    }
  } else if constexpr (!std::is_same_v<ContentionCheck, std::nullptr_t>) {
    ARROW_RETURN_NOT_OK(on_contention());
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

}  // namespace zvec::detail
