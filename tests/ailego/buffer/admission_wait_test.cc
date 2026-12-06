// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/external_cache.h>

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

struct LoadState {
  std::promise<void> entered;
  std::shared_future<void> release;
  bool fail{false};
};

struct Loader {
  using Value = std::shared_ptr<int>;
  std::shared_ptr<LoadState> state;

  bool load(int key, Value &payload, size_t &size) {
    payload = std::make_shared<int>(key);
    size = sizeof(int);
    if (key == 2) {
      state->entered.set_value();
      state->release.wait();
    }
    if (state->fail) throw std::runtime_error("fixture load failed");
    return true;
  }

  Value value(const Value &payload) const {
    return payload;
  }
  void clear(Value &payload) const {
    payload.reset();
  }
};

using Cache = ExternalCache<int, Loader::Value, Loader, std::hash<int>,
                            std::equal_to<int>>;

TEST(ExternalCacheNoWaitTest, WarmHitSurvivesBusyLoaderAndColdMissDoesNotWait) {
  auto &budget = MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(64UL << 20));
  auto state = std::make_shared<LoadState>();
  std::promise<void> release;
  state->release = release.get_future().share();
  auto entered = state->entered.get_future();
  Cache cache(Loader{state}, /*max_concurrent_loads=*/1);
  auto warm = cache.acquire(1);
  ASSERT_TRUE(warm);
  cache.release(1);
  auto filling =
      std::async(std::launch::async, [&] { return cache.acquire(2); });
  if (entered.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
    release.set_value();
    FAIL() << "Required cache load never started";
  }

  auto optional = std::async(std::launch::async, [&] {
    auto resident = cache.try_acquire(1);
    if (resident) cache.release(1);
    auto same_flight = cache.try_acquire(2);
    if (same_flight) cache.release(2);
    auto another_flight = cache.try_acquire(3);
    if (another_flight) cache.release(3);
    return resident == warm && !same_flight && !another_flight;
  });
  const auto complete = optional.wait_for(std::chrono::seconds(1));
  release.set_value();
  EXPECT_EQ(std::future_status::ready, complete);
  EXPECT_TRUE(optional.get());

  auto filled = filling.get();
  ASSERT_TRUE(filled);
  cache.release(2);
  auto later = cache.try_acquire(3);
  ASSERT_TRUE(later);
  EXPECT_EQ(3, *later);
  cache.release(3);
}

TEST(ExternalCacheNoWaitTest, FailedColdLoadIsNotPublishedAndCanRetry) {
  auto &budget = MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(64UL << 20));
  auto state = std::make_shared<LoadState>();
  state->fail = true;
  Cache cache(Loader{state}, /*max_concurrent_loads=*/1);

  EXPECT_THROW(cache.try_acquire(1), std::runtime_error);
  EXPECT_FALSE(cache.retain(1));
  EXPECT_EQ(0U, cache.entry_count());
  state->fail = false;

  auto loaded = cache.try_acquire(1);
  ASSERT_TRUE(loaded);
  EXPECT_EQ(1, *loaded);
  cache.release(1);
}

}  // namespace
}  // namespace zvec::ailego
