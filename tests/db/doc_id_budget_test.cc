// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/doc_id_buffer.h"
#include "db/common/file_helper.h"
#include "db/index/common/delete_store.h"
#include "db/index/common/doc_id_map.h"

namespace zvec {
namespace {

class DocIdBudgetTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64UL << 20));
  }
  static void TearDownTestSuite() {
    EXPECT_EQ(0, ailego::MemoryLimitPool::get_instance().init(0));
  }
};

TEST_F(DocIdBudgetTest, ContiguousAndGappedRanges) {
  DocIdMap ids;
  constexpr uint64_t start = uint64_t{1} << 32;
  for (size_t i = 0; i < 100000; ++i) {
    ASSERT_TRUE(ids.append(start + i).ok());
  }
  EXPECT_FALSE(ids.paged());
  EXPECT_EQ(1u, ids.range_count());
  ASSERT_TRUE(ids.prepare_append(start + 100123).ok());
  EXPECT_FALSE(ids.find(start + 100123));
  EXPECT_FALSE(ids.at(100000));
  // Abandon an unpublished range and reuse its slot.
  ASSERT_TRUE(ids.append(start + 100010).ok());
  ASSERT_TRUE(ids.append(start + 100011).ok());
  ASSERT_TRUE(ids.paged());
  EXPECT_EQ(2u, ids.range_count());
  ASSERT_TRUE(ids.at(100000));
  EXPECT_EQ(start + 100010, *ids.at(100000));
  ASSERT_TRUE(ids.find(start + 100011));
  EXPECT_EQ(100001u, *ids.find(start + 100011));
  ASSERT_FALSE(ids.find(start + 100001));
  EXPECT_EQ(StatusCode::NOT_FOUND, ids.find(start + 100001).error().code());
  EXPECT_EQ(50001u,
            ids.count_filtered([](uint64_t id) { return id % 2 == 0; }));
  EXPECT_FALSE(ids.append(start + 100011).ok());
}

TEST_F(DocIdBudgetTest, ReplayAcrossChunksAndStopOnFailure) {
  DocIdBuffer matches;
  constexpr size_t count = (1 << 17) + 7;
  std::vector<uint64_t> values(count);
  for (size_t i = 0; i < count; ++i) values[i] = 2 * i;
  ASSERT_TRUE(matches.append(values.data(), 123).ok());
  ASSERT_TRUE(matches.append(values.data() + 123, count - 123).ok());
  EXPECT_EQ(count, matches.size());
  size_t seen = 0;
  EXPECT_TRUE(matches
                  .for_each([&](uint64_t id) {
                    EXPECT_EQ(2 * seen++, id);
                    return Status::OK();
                  })
                  .ok());
  EXPECT_EQ(count, seen);
  seen = 0;
  EXPECT_FALSE(matches
                   .for_each([&](uint64_t) {
                     if (++seen == 513) return Status::InternalError("Stop");
                     return Status::OK();
                   })
                   .ok());
  EXPECT_EQ(513u, seen);
}

TEST_F(DocIdBudgetTest, CloneAndReloadHaveIndependentReservations) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const std::string path = "./doc_id_budget.bitmap";
  auto cleanup =
      ailego::ScopeGuard::Make([&] { FileHelper::RemoveFile(path); });
  const auto baseline = pool.external_used();
  {
    DeleteStore source("test", true);
    constexpr uint64_t high = (uint64_t{1} << 32) + 10;
    ASSERT_TRUE(source.prepare_mark_deleted(5).ok());
    auto prepared = pool.external_used();
    EXPECT_GT(prepared, baseline);
    ASSERT_TRUE(source.mark_deleted(5).ok());
    ASSERT_TRUE(source.mark_deleted(5).ok());
    EXPECT_EQ(prepared, pool.external_used());
    ASSERT_TRUE(source.mark_deleted(high).ok());
    ASSERT_TRUE(source.flush(path).ok());
    const auto held = pool.external_used();
    {
      auto copy = source.clone();
      EXPECT_GT(pool.external_used(), held);
      EXPECT_TRUE(copy->is_deleted(5));
      EXPECT_TRUE(copy->is_deleted(high));
      ASSERT_TRUE(copy->mark_deleted(8).ok());
      EXPECT_FALSE(source.is_deleted(8));
    }
    EXPECT_EQ(held, pool.external_used());
    DeleteStore reopened("test", true);
    ASSERT_TRUE(reopened.load(path).ok());
    EXPECT_TRUE(reopened.is_deleted(5));
    EXPECT_TRUE(reopened.is_deleted(high));
    EXPECT_GT(pool.external_used(), held);
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST_F(DocIdBudgetTest, RejectedSnapshotLeavesOldStateIntact) {
  const std::string path = "./doc_id_refusal.bitmap";
  auto cleanup =
      ailego::ScopeGuard::Make([&] { FileHelper::RemoveFile(path); });
  DeleteStore store("test", true);
  ASSERT_TRUE(store.mark_deleted(5).ok());
  ASSERT_TRUE(store.flush(path).ok());
  ASSERT_TRUE(store.mark_deleted(6).ok());
  {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t bytes = pool.available();
    ASSERT_TRUE(pool.try_charge_external(bytes));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(bytes); });
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, store.flush(path).code());
    EXPECT_TRUE(store.modified_since_last_flush());
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, store.load(path).code());
    EXPECT_TRUE(store.is_deleted(6));
    EXPECT_THROW(store.clone(), std::bad_alloc);
  }
  DeleteStore reopened("test", true);
  ASSERT_TRUE(reopened.load(path).ok());
  EXPECT_TRUE(reopened.is_deleted(5));
  EXPECT_FALSE(reopened.is_deleted(6));
  EXPECT_TRUE(store.flush(path).ok());
}

}  // namespace
}  // namespace zvec
