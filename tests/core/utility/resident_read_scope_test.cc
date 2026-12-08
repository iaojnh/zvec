// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "utility/resident_read_scope.h"
#include <array>
#include <cstring>
#include <string>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_factory.h>
#include "../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core {
namespace {
class ResidentReadScopeTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(64UL << 20));
    path = "resident_read_scope_test.index";
    ailego::File::Delete(path);
    storage = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->init(ailego::Params{}));
    ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{true, false}));
    ASSERT_EQ(0, storage->append("payload", 8 * ailego::kVectorPageSize));
    segment = storage->get("payload");
    ASSERT_TRUE(segment);
    payload.assign(8 * ailego::kVectorPageSize, 'x');
    payload.replace(0, 16, "scope-owned-data");
    ASSERT_EQ(payload.size(),
              segment->write(0, payload.data(), payload.size()));
    capability = dynamic_cast<ResidentReadSegment *>(segment.get());
    ASSERT_NE(nullptr, capability);
  }
  void TearDown() override {
    segment.reset();
    if (storage) storage->close();
    storage.reset();
    ailego::File::Delete(path);
  }
  std::string path, payload;
  IndexStorage::Pointer storage;
  IndexStorage::Segment::Pointer segment;
  ResidentReadSegment *capability{nullptr};
};

TEST_F(ResidentReadScopeTest, DuplicatePageViewsOwnOnePinWithoutHeapAdmission) {
  ResidentReadScope scope;
  std::array<IndexStorage::Segment::BorrowedRead, 4> reads;
  for (auto &read : reads) read = {segment.get(), 0, 16, nullptr};
  IndexStorage::MemoryBlock warm;
  ASSERT_EQ(16U, segment->read_immutable(0, warm, 16));
  auto &memory = ailego::MemoryLimitPool::get_instance();
  ailego::MemoryReservation pressure;
  pressure.add(memory.available());
  const auto before = memory.used();
  ASSERT_TRUE(
      capability->try_read_resident_views(reads.data(), reads.size(), scope));
  EXPECT_EQ(1U, scope.pinned_count);
  EXPECT_EQ(before, ailego::MemoryLimitPool::get_instance().used());
  for (size_t i = 0; i < reads.size(); ++i)
    EXPECT_EQ(0, std::memcmp(scope.data(i), payload.data(), 16));
  scope.reset();
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_FALSE(scope.owner);
}

TEST_F(ResidentReadScopeTest, ReaderCacheOwnsSegmentsWithoutPinningPages) {
  ResidentReadScope scope;
  const auto owners = segment.use_count();
  EXPECT_EQ(capability, scope.resident_reader(segment, 7));
  EXPECT_EQ(owners + 1, segment.use_count());
  {
    auto &memory = ailego::MemoryLimitPool::get_instance();
    ailego::MemoryReservation pressure;
    pressure.add(memory.available());
    const auto used = memory.used();
    for (size_t i = 0; i < 128; ++i)
      EXPECT_EQ(capability, scope.resident_reader(segment, 7));
    EXPECT_EQ(used, memory.used());
  }
  scope.reset();
  EXPECT_FALSE(scope.owner);
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_EQ(owners + 1, segment.use_count());
  EXPECT_EQ(nullptr, scope.resident_reader({}, 7));
  EXPECT_EQ(owners, segment.use_count());
}

TEST_F(ResidentReadScopeTest,
       ViewsSurviveSourceCloseAndNewGenerationIsRejected) {
  ResidentReadScope retained;
  IndexStorage::Segment::BorrowedRead read{segment.get(), 0, 16, nullptr};
  ASSERT_TRUE(capability->try_read_resident_views(&read, 1, retained));
  ASSERT_EQ(0, storage->close());
  EXPECT_EQ(0, std::memcmp(retained.data(0), payload.data(), 16));
  ResidentReadScope stale;
  EXPECT_FALSE(capability->try_read_resident_views(&read, 1, stale));
  EXPECT_FALSE(stale.owner);
  ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{false, true}));
  auto reopened = storage->get("payload");
  auto *current = dynamic_cast<ResidentReadSegment *>(reopened.get());
  ASSERT_NE(nullptr, current);
  EXPECT_FALSE(current->try_read_resident_views(&read, 1, stale));
  EXPECT_EQ(0U, stale.pinned_count);
  EXPECT_EQ(0, std::memcmp(retained.data(0), payload.data(), 16));
}

TEST_F(ResidentReadScopeTest, PartialFailureReleasesPinsBeforeOwningFallback) {
  ResidentReadScope scope;
  std::array<IndexStorage::Segment::BorrowedRead, 2> reads{
      {{segment.get(), 0, 16, nullptr},
       {segment.get(), 0, 2 * ailego::kVectorPageSize, nullptr}}};
  EXPECT_FALSE(
      capability->try_read_resident_views(reads.data(), reads.size(), scope));
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_FALSE(scope.owner);
  IndexStorage::MemoryBlock fallback;
  ASSERT_EQ(reads[1].length, segment->read_immutable(reads[1].offset, fallback,
                                                     reads[1].length));
  EXPECT_EQ(0, std::memcmp(fallback.data(), payload.data(), reads[1].length));
  EXPECT_FALSE(capability->try_read_resident_views(
      reads.data(), ResidentReadScope::kMaxReads + 1, scope));
  EXPECT_EQ(0U, scope.pinned_count);
}

TEST_F(ResidentReadScopeTest, ColdMissRollsBackAndOwningBatchStillReads) {
  ASSERT_EQ(0, storage->close());
  segment.reset();
  ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{false, true}));
  segment = storage->get("payload");
  capability = dynamic_cast<ResidentReadSegment *>(segment.get());
  ASSERT_NE(nullptr, capability);
  size_t cold_offset = 0;
  for (size_t offset = ailego::kVectorPageSize; offset + 64 < payload.size();
       offset += ailego::kVectorPageSize) {
    const size_t page =
        (segment->data_offset() + offset) / ailego::kVectorPageSize;
    if (!storage->vec_buffer_pool()->is_page_resident(page)) {
      cold_offset = offset;
      break;
    }
  }
  ASSERT_NE(0U, cold_offset);
  IndexStorage::MemoryBlock first, second;
  ASSERT_EQ(16U, segment->read_immutable(0, first, 16));
  first.reset();
  std::array<IndexStorage::Segment::BorrowedRead, 2> reads{
      {{segment.get(), 0, 16, &first},
       {segment.get(), cold_offset, 64, &second}}};
  ResidentReadScope scope;
  EXPECT_FALSE(
      capability->try_read_resident_views(reads.data(), reads.size(), scope));
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_FALSE(scope.owner);
  ASSERT_TRUE(
      segment->read_borrowed_batch_immutable(reads.data(), reads.size()));
  EXPECT_EQ(0, std::memcmp(first.data(), payload.data(), 16));
  EXPECT_EQ(0, std::memcmp(second.data(), payload.data() + cold_offset, 64));
}

TEST_F(ResidentReadScopeTest, MixedStorageGenerationsReleaseEarlierPins) {
  const std::string second_path = path + ".second";
  ailego::File::Delete(second_path);
  auto other = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_TRUE(other);
  ASSERT_EQ(0, other->init(ailego::Params{}));
  ASSERT_EQ(0,
            other->open(second_path, IndexStorage::OpenOptions{true, false}));
  ASSERT_EQ(0, other->append("payload", 64));
  auto second = other->get("payload");
  ASSERT_TRUE(second);
  ResidentReadScope scope;
  std::array<IndexStorage::Segment::BorrowedRead, 2> reads{
      {{segment.get(), 0, 16, nullptr}, {second.get(), 0, 16, nullptr}}};
  EXPECT_FALSE(
      capability->try_read_resident_views(reads.data(), reads.size(), scope));
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_FALSE(scope.owner);
  second.reset();
  ASSERT_EQ(0, other->close());
  other.reset();
  ailego::File::Delete(second_path);
}

TEST_F(ResidentReadScopeTest,
       CrossPageCopiesPreserveCompleteRecordsAtFullBudget) {
  constexpr size_t bytes = 257;
  const size_t boundary = 2 * ailego::kVectorPageSize -
                          segment->data_offset() % ailego::kVectorPageSize;
  const size_t offset = boundary - 17;
  std::array<char, bytes> record;
  for (size_t i = 0; i < bytes; ++i) record[i] = static_cast<char>(i * 17U);
  ASSERT_EQ(bytes, segment->write(offset, record.data(), bytes));
  std::array<IndexStorage::Segment::BorrowedRead, 4> reads{
      {{segment.get(), offset, bytes, nullptr},
       {segment.get(), boundary, 64, nullptr},
       {segment.get(), offset, bytes, nullptr},
       {segment.get(), offset - 8, 8, nullptr}}};
  ResidentReadScope scope;
  auto &memory = ailego::MemoryLimitPool::get_instance();
  {
    IndexStorage::MemoryBlock first, second;
    ASSERT_EQ(1U, segment->read_immutable(offset, first, 1));
    ASSERT_EQ(1U, segment->read_immutable(boundary, second, 1));
    ailego::MemoryReservation pressure;
    pressure.add(memory.available());
    const auto before = memory.used();
    ASSERT_TRUE(
        capability->try_read_resident_views(reads.data(), reads.size(), scope));
    EXPECT_EQ(before, memory.used());
  }
  EXPECT_EQ(2U, scope.pinned_count);
  EXPECT_EQ(0, std::memcmp(scope.data(0), record.data(), bytes));
  EXPECT_EQ(0, std::memcmp(scope.data(1), record.data() + 17, 64));
  EXPECT_EQ(0, std::memcmp(scope.data(2), record.data(), bytes));
  EXPECT_EQ(0, std::memcmp(scope.data(3), payload.data() + offset - 8, 8));
  EXPECT_EQ(
      0U, reinterpret_cast<uintptr_t>(scope.data(0)) % AILEGO_CACHE_LINE_SIZE);
  ASSERT_EQ(0, storage->close());
  EXPECT_EQ(0, std::memcmp(scope.data(0), record.data(), bytes));
  EXPECT_EQ(0, std::memcmp(scope.data(1), record.data() + 17, 64));
  scope.reset();
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_EQ(0U, scope.copied_bytes);
  EXPECT_FALSE(scope.owner);
}

TEST_F(ResidentReadScopeTest, CopyLimitRollsBackBeforeOwningFallbackAndRetry) {
  constexpr size_t bytes = 1024;
  const size_t offset = 2 * ailego::kVectorPageSize -
                        segment->data_offset() % ailego::kVectorPageSize - 1;
  std::array<IndexStorage::Segment::BorrowedRead,
             ResidentReadScope::kCrossPageBytes / bytes + 1>
      reads;
  for (auto &read : reads) read = {segment.get(), offset, bytes, nullptr};
  ResidentReadScope scope;
  {
    auto &memory = ailego::MemoryLimitPool::get_instance();
    ailego::MemoryReservation pressure;
    pressure.add(memory.available());
    const auto before = memory.used();
    EXPECT_FALSE(
        capability->try_read_resident_views(reads.data(), reads.size(), scope));
    EXPECT_EQ(before, memory.used());
    EXPECT_EQ(0U, scope.pinned_count);
    EXPECT_EQ(0U, scope.copied_bytes);
    EXPECT_FALSE(scope.owner);
  }
  IndexStorage::MemoryBlock fallback;
  ASSERT_EQ(bytes, segment->read_immutable(offset, fallback, bytes));
  EXPECT_EQ(0, std::memcmp(fallback.data(), payload.data() + offset, bytes));
  fallback.reset();
  ASSERT_TRUE(capability->try_read_resident_views(reads.data(), 1, scope));
  EXPECT_EQ(0, std::memcmp(scope.data(0), payload.data() + offset, bytes));
}

TEST_F(ResidentReadScopeTest, CallerWorkspaceSupportsLargerBoundedCopies) {
  constexpr size_t bytes = 1024;
  const size_t offset = 2 * ailego::kVectorPageSize -
                        segment->data_offset() % ailego::kVectorPageSize - 1;
  std::array<IndexStorage::Segment::BorrowedRead, 17> reads;
  for (auto &read : reads) read = {segment.get(), offset, bytes, nullptr};
  ailego::BudgetedAlignedBuffer workspace(reads.size() * bytes,
                                          AILEGO_CACHE_LINE_SIZE);
  ResidentReadScope scope;
  scope.set_copy_buffer(workspace.data(), workspace.size());
  {
    auto &memory = ailego::MemoryLimitPool::get_instance();
    ailego::MemoryReservation pressure;
    pressure.add(memory.available());
    const auto used = memory.used();
    ASSERT_TRUE(
        capability->try_read_resident_views(reads.data(), reads.size(), scope));
    EXPECT_EQ(used, memory.used());
    EXPECT_EQ(reads.size() * bytes, scope.copied_bytes);
    for (size_t i = 0; i < reads.size(); ++i)
      EXPECT_EQ(0, std::memcmp(scope.data(i), payload.data() + offset, bytes));
    scope.reset();
  }
  scope.set_copy_buffer(workspace.data(), workspace.size() - 1);
  EXPECT_FALSE(
      capability->try_read_resident_views(reads.data(), reads.size(), scope));
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_FALSE(scope.owner);
  scope.set_copy_buffer(nullptr, 0);
  EXPECT_EQ(ResidentReadScope::kCrossPageBytes, scope.copy_capacity());
}

TEST_F(ResidentReadScopeTest, ColdSecondPageRollsBackCopiedAndDirectViews) {
  ASSERT_EQ(0, storage->close());
  segment.reset();
  ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{false, true}));
  segment = storage->get("payload");
  capability = dynamic_cast<ResidentReadSegment *>(segment.get());
  ASSERT_NE(nullptr, capability);
  size_t boundary = 0;
  for (size_t offset = ailego::kVectorPageSize; offset + 257 < payload.size();
       offset += ailego::kVectorPageSize) {
    const size_t page =
        (segment->data_offset() + offset) / ailego::kVectorPageSize;
    if (!storage->vec_buffer_pool()->is_page_resident(page)) {
      boundary = page * ailego::kVectorPageSize - segment->data_offset();
      break;
    }
  }
  ASSERT_GE(boundary, 8U);
  const size_t offset = boundary - 8;
  IndexStorage::MemoryBlock warm;
  ASSERT_EQ(8U, segment->read_immutable(offset, warm, 8));
  warm.reset();
  ASSERT_EQ(16U, segment->read_immutable(0, warm, 16));
  warm.reset();
  ASSERT_FALSE(storage->vec_buffer_pool()->is_page_resident(
      (segment->data_offset() + boundary) / ailego::kVectorPageSize));
  std::array<IndexStorage::Segment::BorrowedRead, 2> reads{
      {{segment.get(), 0, 16, nullptr}, {segment.get(), offset, 257, nullptr}}};
  ResidentReadScope scope;
  EXPECT_FALSE(
      capability->try_read_resident_views(reads.data(), reads.size(), scope));
  EXPECT_FALSE(scope.owner);
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_EQ(0U, scope.copied_bytes);
  IndexStorage::MemoryBlock fallback;
  ASSERT_EQ(257U, segment->read_immutable(offset, fallback, 257));
  EXPECT_EQ(0, std::memcmp(fallback.data(), payload.data() + offset, 257));
}
}  // namespace
}  // namespace zvec::core
