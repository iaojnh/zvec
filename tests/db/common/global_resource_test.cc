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
#include <cstdlib>
#include <filesystem>
#include <future>
#include <thread>
#include <ailego/utility/memory_helper.h>
#include <arrow/io/interfaces.h>
#include <arrow/util/thread_pool.h>
#include <gtest/gtest.h>
#include <rocksdb/advanced_cache.h>
#include <rocksdb/write_buffer_manager.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/io/file.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>

using namespace zvec;

#if (defined(__linux__) || defined(__APPLE__) || defined(_WIN32)) && \
    GTEST_HAS_DEATH_TEST
namespace {

class DeferredConfigValidation : public GlobalConfig::ConsoleLogConfig {
 public:
  DeferredConfigValidation(std::promise<void> &entered,
                           std::future<void> resume)
      : entered_(entered), resume_(std::move(resume)) {}

  std::string get_logger_type() const override {
    entered_.set_value();
    resume_.wait();
    return GlobalConfig::ConsoleLogConfig::get_logger_type();
  }

 private:
  std::promise<void> &entered_;
  std::future<void> resume_;
};

}  // namespace

TEST(GlobalResourceStartupDeathTest, ExplicitStartupOwnsLazyPublication) {
  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      {
        GlobalConfig::ConfigData config;
        config.query_thread_binding = true;
        config.query_thread_count = config.optimize_thread_count = 1;
        std::promise<void> entered;
        std::promise<void> resume;
        auto validating = entered.get_future();
        config.log_config = std::make_shared<DeferredConfigValidation>(
            entered, resume.get_future());
        auto explicit_startup = std::async(std::launch::async, [&config] {
          return GlobalConfig::Instance().initialize(config);
        });
        validating.wait();
        auto lazy_startup = std::async(std::launch::async, [] {
          auto &resources = GlobalResource::Instance();
          return resources.initialize() == 0 &&
                 GlobalConfig::Instance().query_thread_binding() &&
                 resources.query_thread_pool()->count() == 1;
        });
        const bool waited =
            lazy_startup.wait_for(std::chrono::milliseconds(250)) ==
            std::future_status::timeout;
        resume.set_value();
        if (!explicit_startup.get().ok()) std::_Exit(1);
        if (!lazy_startup.get() || !waited) std::_Exit(2);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");
  ::testing::FLAGS_gtest_death_test_style = previous_style;
}



TEST(GlobalResourceStartupDeathTest, ExplicitStartupCompletesLazyMemoryPolicy) {
  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  for (const bool mmap : {false, true}) {
    EXPECT_EXIT(
        {
          auto &pool = ailego::MemoryLimitPool::get_instance();
          GlobalConfig::ConfigData config;
          config.memory_limit_bytes = 512ULL << 20;
          if (pool.init(config.memory_limit_bytes)) std::_Exit(1);
          const auto path = std::filesystem::temp_directory_path() /
                            ("zvec_late_rss_" +
                             std::to_string(std::chrono::steady_clock::now()
                                                .time_since_epoch()
                                                .count()));
          CollectionSchema schema("late_rss");
          if (!schema
                   .add_field(std::make_shared<FieldSchema>(
                       "payload", DataType::STRING, false))
                   .ok())
            std::_Exit(2);
          auto created = Collection::CreateAndOpen(path.u8string(), schema,
                                                   {false, mmap, 1024 * 1024});
          if (!created) std::_Exit(3);
          auto &resources = GlobalResource::Instance();
          auto *query = resources.query_thread_pool();
          auto *optimize = resources.optimize_thread_pool();
          if (!query || !optimize || pool.process_rss_limit() != 0)
            std::_Exit(4);
          if (!GlobalConfig::Instance().initialize(config).ok()) std::_Exit(5);
          if (pool.process_rss_limit() != config.memory_limit_bytes ||
              resources.query_thread_pool() != query ||
              resources.optimize_thread_pool() != optimize)
            std::_Exit(6);
          if (!GlobalConfig::Instance().initialize(config).ok() ||
              resources.initialize())
            std::_Exit(7);
          if (!GlobalConfig::Instance()
                   .set_memory_pressure(GlobalConfig::MemoryPressure::kCritical)
                   .ok())
            std::_Exit(8);
          bool refused = false;
          try {
            ailego::ThreadPool temporary(1, false);
          } catch (const std::bad_alloc &) {
            refused = true;
          }
          if (!refused) std::_Exit(9);
          if (!GlobalConfig::Instance()
                   .set_memory_pressure(GlobalConfig::MemoryPressure::kNormal)
                   .ok())
            std::_Exit(10);
          if (!created.value()->close().ok()) std::_Exit(11);
          std::filesystem::remove_all(path);
          std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), "");
  }
  ::testing::FLAGS_gtest_death_test_style = previous_style;
}

TEST(GlobalResourceStartupDeathTest, RealResidentPressureRefusesWorkerUntilReleased) {
  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      {
        auto &pool = ailego::MemoryLimitPool::get_instance();
        constexpr size_t kMiB = 1024 * 1024;
        constexpr size_t held_bytes = 64 * kMiB;
        if (pool.init(128 * kMiB) != 0) std::_Exit(1);
        const size_t baseline = ailego::MemoryHelper::SelfRSS();
        auto *memory = static_cast<char *>(ailego::File::MemoryMap(held_bytes, 0));
        if (!memory) std::_Exit(2);
        // Fault in real pages outside the cache budget, as a caller could.
        auto *resident = static_cast<volatile char *>(memory);
        const size_t page = ailego::MemoryHelper::PageSize();
        for (size_t offset = 0; offset < held_bytes; offset += page)
          resident[offset] = 1;
        const size_t loaded = ailego::MemoryHelper::SelfRSS();
        if (!baseline || loaded < baseline + held_bytes / 2) std::_Exit(3);
        if (!pool.configure_process_rss_limit(baseline + held_bytes / 2))
          std::_Exit(4);

        bool refused = false;
        try {
          ailego::ThreadPool worker(1, false);
        } catch (const std::bad_alloc &) {
          refused = true;
        }
        if (!refused) std::_Exit(5);
        if (!ailego::File::TryMemoryUnmap(memory, held_bytes)) std::_Exit(6);
        for (size_t attempt = 0; attempt < 60; ++attempt) {
          try {
            ailego::ThreadPool worker(1, false);
            bool executed = false;
            worker.execute_and_wait([&] { executed = true; });
            std::_Exit(executed ? 0 : 7);
          } catch (const std::bad_alloc &) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
          }
        }
        std::_Exit(8);
      },
      ::testing::ExitedWithCode(0), "");
  ::testing::FLAGS_gtest_death_test_style = previous_style;
}

#endif

TEST(GlobalResource, UsesEffectiveCountsAndDisablesBindingByDefault) {
  GlobalConfig::ConfigData config;
  config.query_thread_count = 2;
  config.optimize_thread_count = 1;
  EXPECT_FALSE(config.query_thread_binding);
  EXPECT_FALSE(config.optimize_thread_binding);

  const auto status = GlobalConfig::Instance().initialize(config);
  ASSERT_TRUE(status.ok()) << status.message();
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
  auto *arrow_pool = GlobalResource::Instance().arrow_query_thread_pool();
  ASSERT_NE(nullptr, arrow_pool);
  const auto expected_arrow_cpu_workers = arrow::GetCpuThreadPoolCapacity();
  const auto expected_arrow_io_workers = arrow::io::GetIOThreadPoolCapacity();
  EXPECT_EQ(expected_arrow_cpu_workers, arrow_pool->GetCapacity());
  EXPECT_NE(arrow::internal::GetCpuThreadPool(), arrow_pool);
  auto *io_pool = GlobalResource::Instance().arrow_io_thread_pool();
  ASSERT_NE(nullptr, io_pool);
  EXPECT_EQ(expected_arrow_io_workers, io_pool->GetCapacity());
  EXPECT_NE(arrow::io::default_io_context().executor(), io_pool);
  EXPECT_NE(arrow_pool, io_pool);
  auto task =
      arrow_pool->Submit([arrow_pool] { return arrow_pool->OwnsThisThread(); });
  ASSERT_TRUE(task.ok());
  ASSERT_TRUE(task->result().ok());
  EXPECT_TRUE(*task->result());

  const uint64_t total_capacity = config.memory_limit_bytes;
  const uint64_t expected_rocksdb_capacity =
      GlobalResource::calculate_rocksdb_memory_budget(total_capacity);
  const uint64_t expected_buffer_capacity =
      GlobalResource::calculate_buffer_pool_memory_budget(total_capacity);
  EXPECT_EQ(expected_buffer_capacity,
            ailego::MemoryLimitPool::get_instance().capacity());

  EXPECT_EQ(total_capacity,
            ailego::MemoryLimitPool::get_instance().process_rss_limit());
  EXPECT_GT(ailego::MemoryLimitPool::get_instance().process_rss(), 0u);

  const auto rocksdb_cache = GlobalResource::Instance().rocksdb_block_cache();
  const auto write_buffer_manager =
      GlobalResource::Instance().rocksdb_write_buffer_manager();
  ASSERT_NE(nullptr, rocksdb_cache);
  ASSERT_NE(nullptr, write_buffer_manager);
  EXPECT_EQ(expected_rocksdb_capacity, rocksdb_cache->GetCapacity());
  EXPECT_EQ(GlobalResource::calculate_rocksdb_write_buffer_budget(
                expected_rocksdb_capacity),
            write_buffer_manager->buffer_size());
  EXPECT_TRUE(write_buffer_manager->cost_to_cache());
}
