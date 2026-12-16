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

#include "db/common/global_resource.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <gtest/gtest.h>
#include <rocksdb/advanced_cache.h>
#include <rocksdb/write_buffer_manager.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/config.h>

using namespace zvec;

TEST(GlobalResource, UsesEffectiveCountsAndDisablesBindingByDefault) {
  GlobalConfig::ConfigData config;
  config.query_thread_count = 2;
  config.optimize_thread_count = 1;
  EXPECT_FALSE(config.query_thread_binding);
  EXPECT_FALSE(config.optimize_thread_binding);

  const auto status = GlobalConfig::Instance().initialize(config);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(0u, ailego::MemoryLimitPool::get_instance().process_rss_limit());
  EXPECT_FALSE(GlobalConfig::Instance().query_thread_binding());
  EXPECT_FALSE(GlobalConfig::Instance().optimize_thread_binding());

  const auto max_workers = std::max(std::thread::hardware_concurrency(), 1u);
  const auto expected_query_workers =
      std::min(GlobalConfig::Instance().query_thread_count(), max_workers);
  const auto expected_optimize_workers =
      std::min(GlobalConfig::Instance().optimize_thread_count(), max_workers);

  EXPECT_EQ(expected_query_workers,
            GlobalResource::Instance().query_thread_pool()->count());
  EXPECT_EQ(expected_optimize_workers,
            GlobalResource::Instance().optimize_thread_pool()->count());
}

TEST(GlobalResource, RocksdbAllowanceIsChargedOnce) {
  auto &resources = GlobalResource::Instance();
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_TRUE(resources.initialize_memory().ok());
  const auto cache = resources.rocksdb_cache();
  const auto manager = resources.write_buffer_manager();
  ASSERT_NE(nullptr, cache);
  ASSERT_NE(nullptr, manager);
  EXPECT_TRUE(manager->cost_to_cache());
  EXPECT_GT(manager->buffer_size(), 0u);
  EXPECT_LT(manager->buffer_size(), cache->GetCapacity());
  EXPECT_EQ(GlobalConfig::Instance().memory_limit_bytes(), pool.capacity());
  EXPECT_EQ(0u, pool.process_rss_limit());
  EXPECT_EQ(cache->GetCapacity(), pool.external_used());

  // A second initialization must neither allocate another cache nor make
  // the reserved capacity available to another user of the pool.
  ASSERT_TRUE(resources.initialize_memory(pool.capacity()).ok());
  EXPECT_FALSE(resources.initialize_memory(pool.capacity() - 1).ok());
  EXPECT_EQ(cache, resources.rocksdb_cache());
  EXPECT_EQ(manager, resources.write_buffer_manager());
  EXPECT_EQ(cache->GetCapacity(), pool.external_used());
  EXPECT_FALSE(pool.try_charge_external(pool.capacity() - pool.used() + 1));
}

TEST(GlobalResource, SwitchingModesKeepsOneRocksdbAllowance) {
  auto &resources = GlobalResource::Instance();
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_TRUE(resources.initialize_memory().ok());
  const auto cache = resources.rocksdb_cache();
  const auto charge = pool.external_used();
  for (int cycle = 0; cycle < 3; ++cycle) {
    GlobalResource::CollectionLease first, second;
    ASSERT_TRUE(first.acquire(true).ok());
    EXPECT_EQ(0u, pool.process_rss_limit());
    EXPECT_FALSE(second.acquire(false).ok());
    first.reset();
    ASSERT_TRUE(first.acquire(false).ok());
    ASSERT_TRUE(second.acquire(false).ok());
    EXPECT_EQ(pool.capacity(), pool.process_rss_limit());
    first.reset();
    EXPECT_EQ(pool.capacity(), pool.process_rss_limit());
    second.reset();
    EXPECT_EQ(0u, pool.process_rss_limit());
    EXPECT_EQ(cache, resources.rocksdb_cache());
    EXPECT_EQ(charge, pool.external_used());
  }
}

TEST(GlobalResource, PressureReclaimsOnlyUnpinnedRocksdbEntries) {
  auto &resources = GlobalResource::Instance();
  GlobalResource::CollectionLease lease;
  ASSERT_TRUE(lease.acquire(false).ok());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto cache = resources.rocksdb_cache();
  static const rocksdb::Cache::CacheItemHelper helper;
  rocksdb::Cache::Handle *pin = nullptr;
  ASSERT_TRUE(cache->Insert("pinned", nullptr, &helper, 4096, &pin).ok());
  ASSERT_NE(nullptr, pin);
  ASSERT_TRUE(cache->Insert("idle", nullptr, &helper, 4096).ok());
  EXPECT_GT(cache->GetUsage(), cache->GetPinnedUsage());

  using Pressure = ailego::ProcessRssBudget::PressureLevel;
  pool.set_memory_pressure(Pressure::kCritical);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (cache->GetUsage() > cache->GetPinnedUsage() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  pool.set_memory_pressure(Pressure::kNormal);
  EXPECT_GE(cache->GetPinnedUsage(), 4096u);
  EXPECT_EQ(cache->GetUsage(), cache->GetPinnedUsage());
  cache->Release(pin, /*erase_if_last_ref=*/true);
}
