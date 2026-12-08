// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <future>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/process_rss_budget.h>
#include <ailego/pattern/scope_guard.h>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace zvec::ailego {
struct QueueResidentSampleTestPeer {
  static ProcessRssBudget::ResidentSample foreground() {
    return MemoryLimitPool::read_slab_resident_sample();
  }
  static ProcessRssBudget::ResidentSample background() {
    return MemoryLimitPool::read_background_resident_sample();
  }
  static ProcessRssBudget &isolated_budget() {
    auto &pool = MemoryLimitPool::get_instance();
    pool.stop_background_evictor();
    return pool.process_rss_;
  }
  static std::mutex &directory_mutex() {
    return MemoryLimitPool::get_instance().queue_memory_mutex_;
  }
};
namespace {
constexpr size_t kMiB = 1UL << 20;
size_t rss = 0;
size_t ReadRss() {
  return rss;
}
class FootprintControllerTest : public ::testing::Test {
 protected:
  static size_t raw() {
    return sample.rss;
  }
  static ProcessRssBudget::ProcessSample read() {
    return sample;
  }
  void SetUp() override {
    sample = {3072 * kMiB, 3072 * kMiB};
    ASSERT_TRUE(budget.configure(4096 * kMiB, raw, nullptr, 0, nullptr, read));
  }
  void observe() {
    budget.refresh_after_reclaim(0);
  }
  inline static ProcessRssBudget::ProcessSample sample;
  ProcessRssBudget budget;
};

TEST_F(FootprintControllerTest, ReservationsAcrossTwoBatches) {
  ProcessRssBudget::FilledRange first, second;
  ASSERT_TRUE(budget.try_acquire(640 * kMiB));
  ASSERT_TRUE(budget.begin_fill(first, 640 * kMiB));
  observe();
  EXPECT_EQ(384 * kMiB, budget.available());
  budget.finish_fill(first, 640 * kMiB);
  EXPECT_FALSE(budget.try_acquire(512 * kMiB));
  ASSERT_TRUE(budget.try_acquire(128 * kMiB));
  ASSERT_TRUE(budget.begin_fill(second, 128 * kMiB));
  sample.rss += 640 * kMiB;
  observe();
  EXPECT_EQ(256 * kMiB, budget.available());
  budget.finish_fill(second, 128 * kMiB);
  budget.retire_fill(second);
  budget.release(128 * kMiB);
  EXPECT_EQ(384 * kMiB, budget.available());
}

TEST_F(FootprintControllerTest, LazyAllocationSurvivesSamples) {
  ASSERT_TRUE(budget.try_acquire(900 * kMiB));
  for (int i = 0; i < 3; ++i) observe();
  EXPECT_FALSE(budget.try_acquire(125 * kMiB));
  budget.release(900 * kMiB);
  EXPECT_EQ(1024 * kMiB, budget.available());
}

TEST_F(FootprintControllerTest, FootprintGrowthStopsOptionalWork) {
  sample.footprint = 3800 * kMiB;
  observe();
  EXPECT_FALSE(budget.pressure());
  sample.footprint += 256 * kMiB;
  observe();
  EXPECT_TRUE(budget.pressure());
  EXPECT_TRUE(budget.try_acquire(320));
}

TEST_F(FootprintControllerTest, SameTotalsAllowSmallGrowthAfterOwnershipSwap) {
  ProcessRssBudget::FilledRange range;
  ASSERT_TRUE(budget.try_acquire(256 * kMiB));
  ASSERT_TRUE(budget.begin_fill(range, 256 * kMiB));
  budget.finish_fill(range, 256 * kMiB);
  observe();
  observe();
  ASSERT_TRUE(budget.try_acquire(320));
  EXPECT_EQ(1024 * kMiB - 320, budget.available());
}

TEST_F(FootprintControllerTest, FailedSampleRetainsNewCommitments) {
  ASSERT_TRUE(budget.try_acquire(128 * kMiB));
  sample.rss = 0;
  observe();
  EXPECT_EQ(0u, budget.available());
  sample.rss = 3072 * kMiB;
  observe();
  EXPECT_EQ(896 * kMiB, budget.available());
}

TEST_F(FootprintControllerTest, ReleasedBeforeSampleDoesNotAccumulate) {
  ProcessRssBudget::FilledRange range;
  const size_t room = budget.available();
  for (unsigned i = 0; i < 4; ++i) {
    ASSERT_TRUE(budget.try_acquire(64 * kMiB));
    ASSERT_TRUE(budget.begin_fill(range, 64 * kMiB));
    budget.finish_fill(range, 64 * kMiB);
    budget.retire_fill(range);
    budget.release(64 * kMiB);
    EXPECT_EQ(room, budget.available());
  }
}


TEST_F(FootprintControllerTest, SamplingAloneDoesNotBackOffEviction) {
  sample.footprint = 4080 * kMiB;
  for (int i = 0; i < 4; ++i) observe();
  EXPECT_FALSE(budget.defer_optional_reclaim());
  budget.after_eviction(budget.before_eviction());
  EXPECT_FALSE(budget.defer_optional_reclaim());
  budget.after_eviction(budget.before_eviction());
  EXPECT_TRUE(budget.defer_optional_reclaim());
  std::this_thread::sleep_for(std::chrono::milliseconds(25));
  EXPECT_FALSE(budget.defer_optional_reclaim());
  auto before = budget.before_eviction();
  sample.footprint -= kMiB;
  budget.after_eviction(before);
  EXPECT_EQ(17 * kMiB, budget.available());
}

TEST_F(FootprintControllerTest, RejectingConfigurationPreservesCompletions) {
  ProcessRssBudget::FilledRange range;
  ASSERT_TRUE(budget.try_acquire(100 * kMiB));
  budget.finish_fill(range, 100 * kMiB);
  const auto room = budget.available();
  sample.footprint += 200 * kMiB;
  ASSERT_FALSE(budget.configure(
      8192 * kMiB, raw, +[](ProcessRssBudget::NativeSample *) { return false; },
      0, nullptr, read));
  EXPECT_EQ(room, budget.available());
  EXPECT_EQ(4096 * kMiB, budget.limit());
  ASSERT_TRUE(budget.configure(0, nullptr));
  budget.retire_fill(range);
  budget.release(100 * kMiB);
  ASSERT_TRUE(budget.configure(4096 * kMiB, raw, nullptr, 0, nullptr, read));
  EXPECT_EQ(824 * kMiB, budget.available());
}

TEST_F(FootprintControllerTest, EvictionResamplesEvenIfTheBeforeSampleFailed) {
  sample.rss = 0;
  const auto before = budget.before_eviction();
  ASSERT_EQ(0u, budget.available());
  sample.rss = 3072 * kMiB;
  budget.after_eviction(before);
  EXPECT_EQ(1024 * kMiB, budget.available());
}

TEST_F(FootprintControllerTest, FreshRefillReusesItsCurrentEpochDebit) {
  ProcessRssBudget::FilledRange range;
  ASSERT_TRUE(budget.try_acquire(1024 * kMiB));
  budget.finish_fill(range, 1024 * kMiB);
  ASSERT_EQ(0u, budget.available());
  ASSERT_TRUE(budget.begin_fill(range, 320));
  budget.finish_fill(range, 320);
  EXPECT_EQ(1024 * kMiB, range.bytes);
  EXPECT_EQ(0u, budget.available());
  budget.retire_fill(range);
  budget.release(1024 * kMiB);
  EXPECT_EQ(1024 * kMiB, budget.available());
}

TEST_F(FootprintControllerTest, ShortRefillReservesOnlyDisplacedSampledPrefix) {
  ProcessRssBudget::FilledRange range;
  ASSERT_TRUE(budget.try_acquire(512 * kMiB));
  budget.finish_fill(range, 512 * kMiB);
  sample.rss = 4080 * kMiB;
  observe();
  EXPECT_FALSE(budget.begin_fill(range, 17 * kMiB));
  EXPECT_EQ(512 * kMiB, range.bytes);
  ASSERT_TRUE(budget.begin_fill(range, 16 * kMiB));
  EXPECT_EQ(0u, budget.available());
  observe();
  EXPECT_EQ(0u, budget.available());
  budget.finish_fill(range, 4 * kMiB);
  EXPECT_EQ(512 * kMiB, range.bytes);
  EXPECT_EQ(0u, budget.available());
  budget.retire_fill(range, 128 * kMiB);
  budget.release(384 * kMiB);
  budget.retire_fill(range);
  budget.release(128 * kMiB);
  EXPECT_EQ(16 * kMiB, budget.available());
}

class ResidentSamplePublishTest : public testing::Test {
 protected:
  void SetUp() override {
    rss = 64 * kMiB;
    ASSERT_TRUE(budget.configure(512 * kMiB, ReadRss));
    ASSERT_TRUE(budget.try_acquire(256 * kMiB));
    rss = 320 * kMiB;
    budget.refresh(true);
    ASSERT_TRUE(budget.publish_resident_sample(budget.begin_resident_sample(),
                                               {rss, 256 * kMiB}));
    ASSERT_TRUE(budget.try_acquire(32 * kMiB));  // Untouched owner.
    budget.release(128 * kMiB);
    ASSERT_TRUE(budget.try_acquire(128 * kMiB));
    budget.release(8 * kMiB);
    ASSERT_TRUE(budget.try_acquire(8 * kMiB));
    ASSERT_TRUE(budget.pressure());
  }
  ProcessRssBudget budget;
};
TEST_F(ResidentSamplePublishTest, FreshProofRetainsUntouchedAndInFlightDebits) {
  auto token = budget.begin_resident_sample();
  ASSERT_TRUE(budget.try_reserve(8 * kMiB));
  ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 256 * kMiB}));
  EXPECT_FALSE(budget.pressure());
  EXPECT_EQ(144 * kMiB, budget.available());
  budget.finish_reservation(8 * kMiB, false);
  token = budget.begin_resident_sample();
  ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 256 * kMiB}));
  EXPECT_EQ(160 * kMiB, budget.available());
  EXPECT_FALSE(budget.try_acquire(161 * kMiB));
}
TEST_F(ResidentSamplePublishTest,
       RetiredWitnessCannotCoverUntouchedReplacement) {
  const auto token = budget.begin_resident_sample();
  budget.release(64 * kMiB);
  budget.account(64 * kMiB);  // A mandatory, still untouched replacement.
  // Total RSS can remain unchanged after the old owner has gone away.
  ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 256 * kMiB}));
  EXPECT_EQ(96 * kMiB, budget.available());
  EXPECT_FALSE(budget.try_acquire(97 * kMiB));
}
TEST_F(ResidentSamplePublishTest, CancelledPendingMappingInvalidatesOldProof) {
  const auto token = budget.begin_resident_sample();
  ASSERT_TRUE(budget.account_pending(64 * kMiB));
  budget.finish_reservation(64 * kMiB, false);
  // An address observed during a scan may have been reused and cancelled.
  ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 256 * kMiB}));
  EXPECT_EQ(96 * kMiB, budget.available());
}
TEST_F(ResidentSamplePublishTest,
       UnsampledMappingRetirementStillInvalidatesProof) {
  const auto token = budget.begin_resident_sample();
  ASSERT_TRUE(budget.try_reserve(8 * kMiB));
  const auto stamp = budget.finish_reservation(8 * kMiB, true);
  rss = 328 * kMiB;
  budget.release_unmapped(8 * kMiB, stamp);
  // This mapping was absent from the ordinary RSS epoch, but the concurrent
  // ownership scan could have observed it. Unchanged RSS cannot preserve it.
  ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 264 * kMiB}));
  EXPECT_EQ(152 * kMiB, budget.available());
}
TEST_F(ResidentSamplePublishTest,
       ReconfigurationAndReadFailuresRejectOldProof) {
  auto token = budget.begin_resident_sample();
  ASSERT_TRUE(budget.configure(1024 * kMiB, ReadRss));
  EXPECT_FALSE(budget.publish_resident_sample(token, {rss, 256 * kMiB}));
  token = budget.begin_resident_sample();
  rss = 0;
  EXPECT_FALSE(budget.publish_resident_sample(token, {320 * kMiB, 256 * kMiB}));
  budget.refresh(true);
  budget.refresh(true);
  EXPECT_EQ(0u, budget.available());
  rss = 320 * kMiB;
  budget.refresh(true);
  EXPECT_GT(budget.available(), 0u);
}

#if (defined(__linux__) && !defined(__ANDROID__)) || \
    (defined(__APPLE__) && TARGET_OS_OSX)
class QueueResidentSampleTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, MemoryLimitPool::get_instance().init(128 * kMiB));
  }
  void TearDown() override {
    EXPECT_EQ(0, MemoryLimitPool::get_instance().init(0));
  }
};

#if defined(__APPLE__) && TARGET_OS_OSX
TEST_F(QueueResidentSampleTest, OwnedMappingsSettleOnSampleAndRetireOnUnmap) {
  auto &pool = MemoryLimitPool::get_instance();
  auto &budget = QueueResidentSampleTestPeer::isolated_budget();
  auto read = +[]() -> ProcessRssBudget::ProcessSample {
    return {256 * kMiB, 256 * kMiB};
  };
  ASSERT_TRUE(budget.configure(512 * kMiB, nullptr, nullptr, 0, nullptr, read));
  const auto initial = budget.available();
  const size_t page = pool.page_buffer_size();

  auto *workspace = pool.try_acquire_workspace_buffer(4 * page);
  ASSERT_NE(nullptr, workspace);
  budget.refresh_after_reclaim(0);
  EXPECT_EQ(initial - sizeof(*workspace), budget.available());
  ASSERT_TRUE(pool.shrink_workspace_buffer(workspace, page));
  EXPECT_EQ(initial - sizeof(*workspace), budget.available());
  ASSERT_TRUE(pool.release_workspace_buffer(workspace));
  EXPECT_EQ(initial, budget.available());

  auto *queue = EvictionQueueTraits::malloc(2 * kMiB);
  ASSERT_NE(nullptr, queue);
  budget.refresh_after_reclaim(0);
  EXPECT_EQ(initial, budget.available());
  EvictionQueueTraits::free(queue);
  EXPECT_EQ(initial, budget.available());

  auto *retained = pool.acquire_retained_block(4 * kMiB);
  ASSERT_NE(nullptr, retained);
  budget.refresh_after_reclaim(0);
  EXPECT_EQ(initial, budget.available());
  pool.release_retained_block(retained);
  EXPECT_EQ(initial, budget.available());

  char *data = nullptr;
  ASSERT_TRUE(pool.try_acquire_buffer(page, data));
  ASSERT_NE(nullptr, data);
  budget.refresh_after_reclaim(0);
  EXPECT_EQ(initial, budget.available());  // Both slab header and data page.
  pool.release_buffer(data, page);
  EXPECT_EQ(initial, budget.available());
}
#endif

TEST_F(QueueResidentSampleTest, LargeMappingWitnessDisappearsAfterUnmap) {
  constexpr size_t bytes = 2 * kMiB;
  auto *value = EvictionQueueTraits::malloc(bytes);
  ASSERT_NE(nullptr, value);
  auto release = ScopeGuard::Make([&] {
    if (value) EvictionQueueTraits::free(value);
  });
  std::memset(value, 0x5a, bytes);
  const auto foreground = QueueResidentSampleTestPeer::foreground();
  const auto background = QueueResidentSampleTestPeer::background();
  EXPECT_GE(foreground.owned_resident, bytes);
  EXPECT_GE(background.owned_resident, bytes);
  EvictionQueueTraits::free(value);
  value = nullptr;
  const auto retired = QueueResidentSampleTestPeer::foreground();
  EXPECT_LE(retired.owned_resident + bytes, foreground.owned_resident);
}

TEST_F(QueueResidentSampleTest, UntouchedMappingDoesNotSupplyFullWitness) {
  constexpr size_t bytes = 32 * kMiB;
  const auto before_foreground = QueueResidentSampleTestPeer::foreground();
  const auto before_background = QueueResidentSampleTestPeer::background();
#if defined(__APPLE__) && TARGET_OS_OSX
  // Dedicated raw queue allocations are populated on handoff. A chunk
  // mapping awaiting its first read still has genuinely untouched backing.
  auto &pool = MemoryLimitPool::get_instance();
  auto *value = pool.try_acquire_cache_buffer(bytes);
  ASSERT_NE(nullptr, value);
  auto release = ScopeGuard::Make([&] { pool.release_cache_buffer(value); });
#else
  auto *value = EvictionQueueTraits::malloc(bytes);
  ASSERT_NE(nullptr, value);
  auto release = ScopeGuard::Make([&] { EvictionQueueTraits::free(value); });
#endif
  const auto foreground = QueueResidentSampleTestPeer::foreground();
  const auto background = QueueResidentSampleTestPeer::background();
  // The untouched payload cannot contribute a full witness.
  EXPECT_LT(foreground.owned_resident,
            before_foreground.owned_resident + bytes / 2);
  EXPECT_LT(background.owned_resident,
            before_background.owned_resident + bytes / 2);
}

TEST_F(QueueResidentSampleTest, FullSmallSlabsStillSupplyResidentWitness) {
  constexpr size_t count = 512, bytes = 512;
  std::vector<void *> values;
  auto release = ScopeGuard::Make([&] {
    for (void *value : values) EvictionQueueTraits::free(value);
  });
  for (size_t i = 0; i < count; ++i) {
    auto *value = EvictionQueueTraits::malloc(bytes);
    ASSERT_NE(nullptr, value);
    std::memset(value, 0x6b, bytes);
    values.push_back(value);
  }
  const auto foreground = QueueResidentSampleTestPeer::foreground();
  const auto background = QueueResidentSampleTestPeer::background();
  EXPECT_GE(foreground.owned_resident, count * bytes);
  EXPECT_GE(background.owned_resident, count * bytes);
  for (void *value : values) EvictionQueueTraits::free(value);
  values.clear();
  EXPECT_LT(QueueResidentSampleTestPeer::foreground().owned_resident,
            foreground.owned_resident);
}

TEST_F(QueueResidentSampleTest, BusyDirectoryDoesNotBlockResidentSampling) {
  std::promise<void> locked, done;
  auto release = done.get_future();
  std::thread holder([&] {
    std::lock_guard<std::mutex> lock(
        QueueResidentSampleTestPeer::directory_mutex());
    locked.set_value();
    release.wait();
  });
  locked.get_future().wait();
  const auto foreground = QueueResidentSampleTestPeer::foreground();
  const auto background = QueueResidentSampleTestPeer::background();
  done.set_value();
  holder.join();
  EXPECT_EQ(0u, foreground.owned_resident);
  EXPECT_EQ(0u, background.owned_resident);
}
#endif
}  // namespace
}  // namespace zvec::ailego
