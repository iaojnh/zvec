// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/storage/parquet_read_admission.h"
#include <algorithm>
#include <ailego/pattern/scope_guard.h>

namespace zvec::detail {

ParquetReadAdmission &ParquetReadAdmission::instance() {
  static ParquetReadAdmission queue;
  return queue;
}

bool ParquetReadAdmission::Turn::contended() const noexcept {
  return instance().busy_.load(std::memory_order_acquire);
}

bool ParquetReadAdmission::Turn::acquire() {
  if (state_ != State::kUnused) return state_ == State::kAcquired;
  state_ = State::kExpired;
  using Pool = ailego::MemoryLimitPool;
  using ReadAdmission = Pool::ReadAdmissionContext;
  const auto context = Pool::CurrentReadAdmission();
  const auto stopped = [&] { return context && context->cancelled(); };
  if (stopped()) return false;
  if (!deadline_) {
    deadline_ = context ? context->start_contention()
                        : Clock::now() + ReadAdmission::kWaitBudget;
  }
  *deadline_ = std::min(*deadline_, Pool::CurrentAdmissionDeadline());
  auto &queue = instance();
  Waiter waiter;
  ReadAdmission::WakeOnCancel wake(context.get(), queue.mutex_, waiter.ready);
  std::unique_lock lock(queue.mutex_);
  if (stopped() || Clock::now() >= *deadline_) return false;

  if (queue.held_ || queue.head_) {
    waiter.previous = queue.tail_;
    if (queue.tail_) {
      queue.tail_->next = &waiter;
    } else {
      queue.head_ = &waiter;
    }
    queue.tail_ = &waiter;
    auto unlink = ailego::ScopeGuard::Make([&] {
      const bool first = queue.head_ == &waiter;
      queue.remove(waiter);
      if (first && !queue.held_) queue.wake_next();
    });
    const bool ready = waiter.ready.wait_until(lock, *deadline_, [&] {
      return stopped() || (!queue.held_ && queue.head_ == &waiter);
    });
    if (!ready || stopped() || Clock::now() >= *deadline_) return false;
    queue.held_ = true;
  } else {
    queue.held_ = true;
  }

  queue.busy_.store(true, std::memory_order_release);
  state_ = State::kAcquired;
  return true;
}

ParquetReadAdmission::Turn::~Turn() {
  if (state_ != State::kAcquired) return;
  auto &queue = instance();
  std::lock_guard lock(queue.mutex_);
  queue.held_ = false;
  queue.wake_next();
}

void ParquetReadAdmission::remove(Waiter &waiter) {
  if (waiter.previous) {
    waiter.previous->next = waiter.next;
  } else {
    head_ = waiter.next;
  }
  if (waiter.next) {
    waiter.next->previous = waiter.previous;
  } else {
    tail_ = waiter.previous;
  }
}

void ParquetReadAdmission::wake_next() {
  if (head_) {
    head_->ready.notify_one();
  } else {
    busy_.store(false, std::memory_order_release);
  }
}

}  // namespace zvec::detail
