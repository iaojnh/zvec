// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include "parquet_read_admission_test_access.h"

namespace zvec::detail {


namespace {

using namespace std::chrono_literals;
using Turn = ParquetReadAdmission::Turn;
using Clock = std::chrono::steady_clock;

class Event {
 public:
  void Signal() {
    std::lock_guard lock(mutex_);
    signalled_ = true;
    changed_.notify_all();
  }

  bool Wait() {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, 3s, [&] { return signalled_; });
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool signalled_{false};
};

TEST(ParquetReadAdmissionTest, HealthyReadsNeedNoTurn) {
  const auto deadline = Clock::now() + 2s;
  Turn first(deadline);
  EXPECT_EQ(deadline, first.deadline());
  EXPECT_FALSE(first.contended());
  auto second = std::async(std::launch::async, [] {
    Turn turn;
    return turn.contended();
  });
  EXPECT_FALSE(second.get());

  EXPECT_TRUE(first.acquire());
  EXPECT_TRUE(first.acquire());
  EXPECT_EQ(deadline, first.deadline());
  auto blocked = std::async(std::launch::async, [] {
    Turn turn;
    return turn.contended();
  });
  EXPECT_TRUE(blocked.get());
}

TEST(ParquetReadAdmissionTest, DefaultDeadlineStartsAtFirstAcquire) {
  Turn turn;
  EXPECT_EQ(Clock::time_point::max(), turn.deadline());
  EXPECT_FALSE(turn.contended());
  EXPECT_EQ(Clock::time_point::max(), turn.deadline());

  const auto before_acquire = Clock::now();
  ASSERT_TRUE(turn.acquire());
  const auto acquired_deadline = turn.deadline();
  EXPECT_GT(acquired_deadline, before_acquire);
  EXPECT_LT(acquired_deadline, Clock::time_point::max());
  EXPECT_TRUE(turn.acquire());
  EXPECT_EQ(acquired_deadline, turn.deadline());
}

TEST(ParquetReadAdmissionTest, QueuedRecoveryIsFifoAndCannotBeOvertaken) {
  std::optional<Turn> owner(std::in_place, Clock::now() + 3s);
  ASSERT_TRUE(owner->acquire());
  Event first_acquired;
  Event release_first;
  std::mutex order_mutex;
  std::vector<int> order;
  auto record = [&](int id) {
    std::lock_guard lock(order_mutex);
    order.push_back(id);
  };

  auto waiter = [&](int id) {
    Turn turn(Clock::now() + 3s);
    if (!turn.acquire()) return false;
    record(id);
    if (id == 1) {
      first_acquired.Signal();
      return release_first.Wait();
    }
    return true;
  };

  auto first = std::async(std::launch::async, waiter, 1);
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  auto second = std::async(std::launch::async, waiter, 2);
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(2));
  owner.reset();
  EXPECT_TRUE(first_acquired.Wait());
  EXPECT_EQ(std::future_status::timeout, second.wait_for(0ms));

  auto late = std::async(std::launch::async, [&] {
    Turn turn(Clock::now() + 3s);
    if (!turn.contended() || !turn.acquire()) return false;
    record(3);
    return true;
  });
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(2));
  EXPECT_EQ(std::future_status::timeout, late.wait_for(0ms));
  release_first.Signal();

  EXPECT_TRUE(first.get());
  EXPECT_TRUE(second.get());
  EXPECT_TRUE(late.get());
  EXPECT_EQ((std::vector<int>{1, 2, 3}), order);
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(0));
  EXPECT_FALSE(Turn().contended());
}

TEST(ParquetReadAdmissionTest, ExpiredWaiterIsRemovedBeforeHandoff) {
  std::optional<Turn> owner(std::in_place, Clock::now() + 3s);
  ASSERT_TRUE(owner->acquire());
  auto expiring = std::async(std::launch::async, [&] {
    const auto deadline = Clock::now() + 500ms;
    Turn turn(deadline);
    const bool acquired = turn.acquire();
    EXPECT_EQ(deadline, turn.deadline());
    return acquired;
  });
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  auto remaining = std::async(std::launch::async, [] {
    Turn turn(Clock::now() + 3s);
    return turn.acquire();
  });
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(2));
  EXPECT_EQ(std::future_status::ready, expiring.wait_for(2s));
  EXPECT_FALSE(expiring.get());
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  EXPECT_EQ(std::future_status::timeout, remaining.wait_for(0ms));
  owner.reset();
  EXPECT_TRUE(remaining.get());
  EXPECT_FALSE(Turn().contended());
}

TEST(ParquetReadAdmissionTest, CancelledHeadLeavesSiblingWaitingForHandoff) {
  using Pool = ailego::MemoryLimitPool;
  using Context = Pool::ReadAdmissionContext;
  auto request = std::make_shared<Context>();
  auto source = std::make_shared<Context>(request);
  auto first_read = std::make_shared<Context>(source);
  auto sibling_read = std::make_shared<Context>(request);
  std::optional<Turn> owner(std::in_place, Clock::now() + 3s);
  ASSERT_TRUE(owner->acquire());

  const auto acquire = [](std::shared_ptr<Context> context) {
    Pool::ScopedReadAdmission scope(std::move(context));
    Turn turn(Clock::now() + 3s);
    return turn.acquire();
  };
  auto first = std::async(std::launch::async, acquire, first_read);
  ASSERT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  auto sibling = std::async(std::launch::async, acquire, sibling_read);
  ASSERT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(2));

  source->Cancel();
  EXPECT_EQ(std::future_status::ready, first.wait_for(1s));
  EXPECT_FALSE(first.get());
  EXPECT_TRUE(first_read->cancelled());
  EXPECT_FALSE(request->cancelled());
  EXPECT_FALSE(sibling_read->cancelled());
  EXPECT_TRUE(ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  EXPECT_EQ(std::future_status::timeout, sibling.wait_for(0ms));

  owner.reset();
  EXPECT_TRUE(sibling.get());
  EXPECT_FALSE(Turn().contended());
}

TEST(ParquetReadAdmissionTest, CancelledAttemptDiscardsUnpublishedResources) {
  using Pool = ailego::MemoryLimitPool;
  auto context = std::make_shared<Pool::ReadAdmissionContext>();
  Pool::ScopedReadAdmission scope(context);
  int attempts = 0;
  int discards = 0;
  auto status = WithParquetAdmission(
      [&] {
        ++attempts;
        context->Cancel();
        return arrow::Status::OK();
      },
      [&] { ++discards; });
  EXPECT_TRUE(status.IsCancelled()) << status;
  EXPECT_EQ(attempts, 1);
  EXPECT_EQ(discards, 1);
  EXPECT_EQ(Clock::time_point::max(), context->deadline());
}

}  // namespace
}  // namespace zvec::detail
