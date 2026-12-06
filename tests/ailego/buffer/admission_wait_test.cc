// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <memory>
#include <thread>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::ailego {
namespace {

constexpr size_t kMiB = size_t{1} << 20;
constexpr size_t kCapacity = 128 * kMiB;

struct ReleaseWorkspacePlan {
  size_t bytes;

  void operator()(MemoryLimitPool *pool) const {
    pool->release_workspace_plan(bytes);
  }
};

TEST(AdmissionWaitTest, NestedScopePreservesLimitsAndIsLocalToTheThread) {
  auto &pool = MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(kCapacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  const size_t occupied = std::max(pool.used(), pool.committed());
  ASSERT_GT(kCapacity, occupied + kMiB / 4);
  const size_t held = kCapacity - occupied - kMiB / 4;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  std::unique_ptr<MemoryLimitPool, ReleaseWorkspacePlan> plan(
      &pool, ReleaseWorkspacePlan{held});

  const auto expect_refusal_without_wait = [&] {
    const auto waits = pool.stats().capacity_waits;
    auto *buffer = pool.try_acquire_workspace_buffer(kMiB);
    EXPECT_EQ(nullptr, buffer);
    EXPECT_TRUE(pool.release_workspace_buffer(buffer));
    EXPECT_FALSE(pool.wait_for_available(kMiB, std::chrono::milliseconds(1)));
    EXPECT_EQ(waits, pool.stats().capacity_waits);
  };

  {
    MemoryLimitPool::ScopedNoAdmissionWait outer;
    EXPECT_FALSE(outer.denied());
    {
      MemoryLimitPool::ScopedNoAdmissionWait inner;
      EXPECT_FALSE(pool.wait_for_available(kMiB, std::chrono::milliseconds(1)));
      EXPECT_FALSE(inner.denied());
      expect_refusal_without_wait();
      EXPECT_TRUE(inner.denied());
      EXPECT_TRUE(outer.denied());
    }
    expect_refusal_without_wait();

    const auto waits = pool.stats().capacity_waits;
    std::thread other([&] {
      auto *buffer = pool.try_acquire_workspace_buffer(kMiB);
      EXPECT_EQ(nullptr, buffer);
      EXPECT_TRUE(pool.release_workspace_buffer(buffer));
    });
    other.join();
    EXPECT_GT(pool.stats().capacity_waits, waits);
  }

  const auto waits = pool.stats().capacity_waits;
  auto *buffer = pool.try_acquire_workspace_buffer(kMiB);
  EXPECT_EQ(nullptr, buffer);
  EXPECT_TRUE(pool.release_workspace_buffer(buffer));
  EXPECT_GT(pool.stats().capacity_waits, waits);

  plan.reset();
  MemoryLimitPool::ScopedNoAdmissionWait scope;
  buffer = pool.try_acquire_workspace_buffer(kMiB);
  ASSERT_NE(nullptr, buffer);
  EXPECT_FALSE(scope.denied());
  EXPECT_TRUE(pool.release_workspace_buffer(buffer));
}

TEST(AdmissionWaitTest, ReclaimsIdleBackingWithNoCapacityWait) {
  auto &pool = MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(kCapacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  auto *cached = pool.try_acquire_cache_buffer(kMiB);
  ASSERT_NE(nullptr, cached);
  pool.release_cache_buffer(cached);

  const size_t occupied = pool.committed();
  ASSERT_GT(occupied, pool.used() + kMiB / 2);
  ASSERT_GT(kCapacity, occupied + kMiB / 4);
  const size_t held = kCapacity - occupied - kMiB / 4;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  std::unique_ptr<MemoryLimitPool, ReleaseWorkspacePlan> plan(
      &pool, ReleaseWorkspacePlan{held});

  const auto waits = pool.stats().capacity_waits;
  MemoryLimitPool::ScopedNoAdmissionWait scope;
  auto *buffer = pool.try_acquire_workspace_buffer(kMiB / 2);
  ASSERT_NE(nullptr, buffer);
  EXPECT_FALSE(scope.denied());
  EXPECT_TRUE(pool.release_workspace_buffer(buffer));
  EXPECT_EQ(waits, pool.stats().capacity_waits);
}

TEST(AdmissionWaitTest, PreservesRssAdmission) {
  auto &pool = MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(kCapacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(512 * kMiB));
  pool.set_memory_pressure(ProcessRssBudget::PressureLevel::kCritical);
  const auto waits = pool.stats().capacity_waits;
  {
    MemoryLimitPool::ScopedNoAdmissionWait scope;
    auto *buffer = pool.try_acquire_workspace_buffer(kMiB);
    EXPECT_EQ(nullptr, buffer);
    EXPECT_TRUE(scope.denied());
    EXPECT_TRUE(pool.release_workspace_buffer(buffer));
    EXPECT_EQ(waits, pool.stats().capacity_waits);
  }
  pool.set_memory_pressure(ProcessRssBudget::PressureLevel::kNormal);
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
}

TEST(AdmissionWaitTest, ReusesEarliestDeadlineAcrossAllocations) {
  using Clock = std::chrono::steady_clock;
  using namespace std::chrono_literals;

  auto &pool = MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(kCapacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  const size_t occupied = std::max(pool.used(), pool.committed());
  ASSERT_GT(kCapacity, occupied + kMiB / 4);
  const size_t held = kCapacity - occupied - kMiB / 4;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  std::unique_ptr<MemoryLimitPool, ReleaseWorkspacePlan> plan(
      &pool, ReleaseWorkspacePlan{held});

  const auto start = Clock::now();
  const auto deadline = start + 25ms;
  MemoryLimitPool::ScopedAdmissionDeadline outer(deadline);
  {
    MemoryLimitPool::ScopedAdmissionDeadline inner(start + 2s);
    EXPECT_FALSE(pool.wait_for_available(kMiB, 2s));
    EXPECT_GE(Clock::now(), deadline);
    EXPECT_LT(Clock::now() - start, 1s);
  }

  const auto waits = pool.stats().capacity_waits;
  auto *buffer = pool.try_acquire_workspace_buffer(kMiB);
  EXPECT_EQ(nullptr, buffer);
  EXPECT_TRUE(pool.release_workspace_buffer(buffer));
  EXPECT_EQ(waits, pool.stats().capacity_waits);
  {
    MemoryLimitPool::ScopedNoAdmissionWait no_wait;
    buffer = pool.try_acquire_workspace_buffer(kMiB);
    EXPECT_EQ(nullptr, buffer);
    EXPECT_TRUE(no_wait.denied());
    EXPECT_TRUE(pool.release_workspace_buffer(buffer));
  }

  plan.reset();
  buffer = pool.try_acquire_workspace_buffer(kMiB);
  ASSERT_NE(nullptr, buffer);
  EXPECT_TRUE(pool.release_workspace_buffer(buffer));
  EXPECT_EQ(waits, pool.stats().capacity_waits);
}

}  // namespace
}  // namespace zvec::ailego
