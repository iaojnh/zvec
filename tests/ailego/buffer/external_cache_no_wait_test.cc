// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/external_cache.h>

namespace zvec::ailego {
namespace {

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

  Value value(const Value &payload) const { return payload; }
  void clear(Value &payload) const { payload.reset(); }
};

using Cache =
    ExternalCache<int, Loader::Value, Loader, std::hash<int>, std::equal_to<int>>;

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
  auto filling = std::async(std::launch::async, [&] { return cache.acquire(2); });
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
