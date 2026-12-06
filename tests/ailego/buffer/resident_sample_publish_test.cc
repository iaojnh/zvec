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
  static size_t raw() { return sample.rss; }
  static ProcessRssBudget::ProcessSample read() { return sample; }
  void SetUp() override {
    sample = {3072 * kMiB, 3072 * kMiB};
    ASSERT_TRUE(budget.configure(4096 * kMiB, raw, nullptr, 0, nullptr,
                                 nullptr, read));
  }
  void observe() {
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    budget.refresh(true);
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

TEST_F(FootprintControllerTest, SustainedHighWithoutProgressPausesEviction) {
  sample.footprint = 4080 * kMiB;
  observe();
  EXPECT_TRUE(budget.defer_optional_reclaim(320));
  observe();
  EXPECT_FALSE(budget.defer_optional_reclaim(320));
  observe();
  EXPECT_TRUE(budget.defer_optional_reclaim(320));
  EXPECT_TRUE(budget.pressure());
}

TEST(PairedObservationTest, OnlyCompletedProofEndsDeferral) {
  ProcessRssBudget budget;
  const auto raw =
      +[]() -> ProcessRssBudget::ResidentSample { return {rss, 0}; };
  const auto ranges =
      +[](size_t, size_t, uint64_t,
          std::unique_lock<std::mutex> &) -> ProcessRssBudget::ResidentSample {
    return {};
  };
  rss = 64 * kMiB;
  ASSERT_TRUE(budget.configure(512 * kMiB, ReadRss, nullptr, 0, raw, ranges));
  ASSERT_TRUE(budget.try_acquire(256 * kMiB));
  rss = 320 * kMiB;
  budget.refresh(true);
  const auto initial = budget.complete_resident_scan();
  EXPECT_TRUE(budget.await_resident_proof(320, initial));
  EXPECT_FALSE(budget.await_resident_proof(193 * kMiB, initial));
  ASSERT_TRUE(budget.publish_resident_sample(budget.begin_resident_sample(),
                                             {rss, 0, false}));
  EXPECT_TRUE(budget.await_resident_proof(320, initial));
  EXPECT_FALSE(budget.try_acquire(320));
  ASSERT_TRUE(budget.publish_resident_sample(budget.begin_resident_sample(),
                                             {rss, 0, true}));
  EXPECT_FALSE(budget.await_resident_proof(320, initial));
  EXPECT_FALSE(budget.try_acquire(320));
}

TEST(PairedObservationTest, CacheFillRequestsEnoughProofToLeavePressure) {
  ProcessRssBudget budget;
  const auto raw = +[]() -> ProcessRssBudget::ResidentSample { return {rss, 0}; };
  rss = 64 * kMiB;
  ASSERT_TRUE(budget.configure(512 * kMiB, ReadRss, nullptr, 0, raw));
  ASSERT_TRUE(budget.try_acquire(256 * kMiB));
  rss = 320 * kMiB;
  budget.refresh(true);
  constexpr size_t fill = 6 * kMiB;
  EXPECT_FALSE(budget.resident_confirmation_request());
  auto required = budget.cache_confirmation_request(fill);
  ASSERT_TRUE(required);
  EXPECT_EQ(fill + 2 * ProcessRssBudget::headroom(budget.limit()), *required);
  EXPECT_FALSE(budget.cache_confirmation_request(192 * kMiB));
  EXPECT_FALSE(budget.try_acquire(fill));
  auto token = budget.begin_resident_sample();
  ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 160 * kMiB}));
  EXPECT_FALSE(budget.pressure());
  EXPECT_FALSE(budget.cache_confirmation_request(fill));
  EXPECT_TRUE(budget.try_acquire(fill));
}

TEST(PairedObservationTest, OnlyALiveRecoverableRssDeficitRequestsProof) {
  ProcessRssBudget budget;
  rss = 64 * kMiB;
  const auto raw =
      +[]() -> ProcessRssBudget::ResidentSample { return {rss, 0}; };
  ASSERT_TRUE(budget.configure(512 * kMiB, ReadRss, nullptr, 0, raw));
  ASSERT_TRUE(budget.try_acquire(256 * kMiB));
  rss = 320 * kMiB;
  budget.refresh(true);
  ASSERT_TRUE(budget.needs_resident_confirmation());
  EXPECT_FALSE(budget.resident_confirmation_request());
  {
    ProcessRssBudget::RecoveryWatch impossible(budget, 193 * kMiB);
    ASSERT_TRUE(budget.observe_denial(193 * kMiB, impossible).rss_blocked);
    EXPECT_FALSE(budget.resident_confirmation_request());
    ProcessRssBudget::RecoveryWatch small(budget, 320);
    ASSERT_TRUE(budget.observe_denial(320, small).rss_blocked);
    EXPECT_EQ(std::optional<size_t>(320),
              budget.resident_confirmation_request());
    auto token = budget.begin_resident_sample();
    ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 160 * kMiB}));
    EXPECT_FALSE(budget.resident_confirmation_request());
    ASSERT_TRUE(budget.try_acquire(320));
  }
  budget.refresh(true);
  EXPECT_FALSE(budget.resident_confirmation_request());
}

TEST(PairedObservationTest, IncompleteRegistryKeepsTokenForOtherOwners) {
  const auto raw =
      +[]() -> ProcessRssBudget::ResidentSample { return {rss, 0}; };
  const auto partial =
      +[](size_t before, size_t, uint64_t, std::unique_lock<std::mutex> &) {
        return ProcessRssBudget::ResidentSample{before, 0};
      };
  ProcessRssBudget budget;
  rss = 64 * kMiB;
  ASSERT_TRUE(budget.configure(512 * kMiB, ReadRss, nullptr, 0, raw, partial));
  ASSERT_TRUE(budget.try_acquire(256 * kMiB));
  rss = 320 * kMiB;
  budget.refresh(true);
  auto token = budget.begin_resident_sample();
  EXPECT_FALSE(budget.refresh_owned_ranges(token).has_value());
  EXPECT_FALSE(budget.try_acquire(320));
  ASSERT_TRUE(budget.publish_resident_sample(token, {rss, 192 * kMiB}));
  EXPECT_TRUE(budget.try_acquire(320));
}

TEST(PairedObservationTest, PausedPageReaderLeavesBudgetOpenForProvenRequests) {
  static std::promise<void> *entered;
  static std::shared_future<void> resume;
  static std::mutex directory;
  static std::atomic<unsigned> calls;
  calls.store(0);
  const auto raw =
      +[]() -> ProcessRssBudget::ResidentSample { return {rss, 0}; };
  const auto paired = +[](size_t current, size_t, uint64_t,
                          std::unique_lock<std::mutex> &guard) {
    ++calls;
    entered->set_value();
    resume.wait();
    guard = std::unique_lock<std::mutex>(directory);
    return ProcessRssBudget::ResidentSample{current, 192 * kMiB};
  };
  ProcessRssBudget budget;
  rss = 64 * kMiB;
  ASSERT_TRUE(budget.configure(512 * kMiB, ReadRss, nullptr, 0, raw, paired));
  ASSERT_TRUE(budget.try_acquire(256 * kMiB));
  rss = 320 * kMiB;
  budget.refresh(true);
  EXPECT_EQ(0u, calls.load());
  ASSERT_TRUE(budget.publish_resident_sample(budget.begin_resident_sample(),
                                             {rss, 192 * kMiB}));
  std::promise<void> started, gate;
  entered = &started;
  resume = gate.get_future().share();
  auto token = budget.begin_resident_sample();
  auto scan = std::async(std::launch::async,
                         [&] { return budget.refresh_owned_ranges(token); });
  started.get_future().wait();
  auto small =
      std::async(std::launch::async, [&] { return budget.try_acquire(320); });
  auto progress = small.wait_for(std::chrono::milliseconds(50));
  gate.set_value();
  EXPECT_EQ(std::future_status::ready, progress);
  EXPECT_TRUE(small.get());
  EXPECT_EQ(true, scan.get());
  EXPECT_EQ(1u, calls.load());
}

TEST(PairedObservationTest, KnownTailAndUnknownSparseTailHaveBoundedLoss) {
  MemoryLimitPool::CacheBuffer mapping;
  mapping.overlap_observation = 5;
  mapping.scanned_end = 5 * kMiB;
  mapping.witnessed_bytes = 5 * kMiB;
  auto tail = mapping.trim_overlap(6 * kMiB);
  EXPECT_EQ(0u, tail.bytes);
  EXPECT_EQ(5u, tail.observation);
  EXPECT_EQ(kMiB, mapping.trim_overlap(4 * kMiB).bytes);
  EXPECT_EQ(4 * kMiB, mapping.trim_overlap(0).bytes);
  mapping.scanned_end = 8 * kMiB;
  mapping.witnessed_bytes = 3 * kMiB;
  EXPECT_EQ(2 * kMiB, mapping.trim_overlap(6 * kMiB).bytes);
  // The three witnessed MiB could all have been in the retained prefix.
  EXPECT_EQ(3 * kMiB, mapping.trim_overlap(0).bytes);
}

TEST(PairedObservationTest, OnlyCurrentPublicationCanNarrowRetiredCredit) {
  static uint64_t proof;
  static std::mutex directory;
  const auto raw =
      +[]() -> ProcessRssBudget::ResidentSample { return {rss, 0}; };
  const auto paired = +[](size_t current, size_t, uint64_t observation,
                          std::unique_lock<std::mutex> &guard) {
    guard = std::unique_lock<std::mutex>(directory);
    proof = observation;
    return ProcessRssBudget::ResidentSample{current, 192 * kMiB};
  };
  ProcessRssBudget budget;
  rss = 64 * kMiB;
  ASSERT_TRUE(budget.configure(512 * kMiB, ReadRss, nullptr, 0, raw, paired));
  ASSERT_TRUE(budget.try_acquire(256 * kMiB));
  rss = 320 * kMiB;
  budget.refresh(true);
  ASSERT_EQ(true, budget.refresh_owned_ranges(budget.begin_resident_sample()));
  ASSERT_EQ(128 * kMiB, budget.available());
  ProcessRssBudget::MappingProjection projection;
  projection.retired = {proof, 2 * kMiB};
  budget.release_projected_mapping(8 * kMiB, projection);
  EXPECT_EQ(134 * kMiB, budget.available());
  budget.refresh(true);
  ASSERT_EQ(true, budget.refresh_owned_ranges(budget.begin_resident_sample()));
  ASSERT_NE(proof, projection.retired.observation);
  const size_t before = budget.available();
  budget.release_projected_mapping(8 * kMiB, projection);
  EXPECT_EQ(before, budget.available());
}

TEST(PairedObservationTest, FreshOverlapAdmitsAndA256MiBSwapRevokesIt) {
  constexpr size_t cap = size_t{4096} * kMiB;
  constexpr size_t backing = size_t{3072} * kMiB;
  static size_t witnessed;
  static std::mutex directory;
  const auto raw =
      +[]() -> ProcessRssBudget::ResidentSample { return {rss, 0}; };
  const auto paired = +[](size_t current, size_t, uint64_t,
                          std::unique_lock<std::mutex> &guard) {
    guard = std::unique_lock<std::mutex>(directory);
    return ProcessRssBudget::ResidentSample{current, witnessed};
  };
  ProcessRssBudget budget;
  rss = 64 * kMiB;
  ASSERT_TRUE(budget.configure(cap, ReadRss, nullptr, 0, raw, paired));
  ASSERT_TRUE(budget.try_acquire(backing));
  rss = size_t{3072} * kMiB;
  // Without this observation's 2.25 GiB overlap, the projection is 6 GiB.
  witnessed = size_t{2304} * kMiB;
  budget.refresh(true);
  ASSERT_EQ(true, budget.refresh_owned_ranges(budget.begin_resident_sample()));
  ASSERT_EQ(256 * kMiB, budget.available());
  ASSERT_TRUE(budget.try_acquire(320));
  budget.release(320);
  // External memory replaces the same amount of cache residency at constant
  // RSS.
  witnessed -= 256 * kMiB;
  budget.refresh(true);
  ASSERT_EQ(true, budget.refresh_owned_ranges(budget.begin_resident_sample()));
  EXPECT_EQ(0u, budget.available());
  EXPECT_FALSE(budget.try_acquire(320));
  witnessed = 0;
  budget.refresh(true);
  ASSERT_EQ(true, budget.refresh_owned_ranges(budget.begin_resident_sample()));
  EXPECT_EQ(0u, budget.available());
  EXPECT_FALSE(budget.try_acquire(320));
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
  auto *value = EvictionQueueTraits::malloc(bytes);
  ASSERT_NE(nullptr, value);
  auto release = ScopeGuard::Make([&] { EvictionQueueTraits::free(value); });
  const auto foreground = QueueResidentSampleTestPeer::foreground();
  const auto background = QueueResidentSampleTestPeer::background();
  // Only the in-mapping header is touched; the payload remains demand-zero.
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
