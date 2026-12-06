// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <ailego/utility/memory_helper.h>
#include <arrow/buffer.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/index/storage/parquet_memory_pool.h"

#if (defined(__linux__) && !defined(__ANDROID__)) || defined(__APPLE__)
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if !defined(__APPLE__) || TARGET_OS_OSX
namespace zvec {
namespace {

TEST(ParquetRssAdmissionTest, ResidentDecodeBufferWitnessesSharedBacking) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(512 * kMiB));
  ASSERT_TRUE(budget.configure_process_rss_limit(512 * kMiB));
  auto pool = detail::GetParquetMemoryPool();

  constexpr size_t kFirstBytes = 64 * kMiB;
  auto first = arrow::AllocateResizableBuffer(kFirstBytes, pool.get());
  ASSERT_TRUE(first.ok()) << first.status().ToString();
  // Make the complete payload resident before resetting the RSS observation.
  volatile uint8_t *pages = (*first)->mutable_data();
  for (size_t offset = 0; offset < kFirstBytes;
       offset += ailego::MemoryHelper::PageSize()) {
    pages[offset] = 7;
  }
  const size_t rss = ailego::MemoryHelper::SelfRSS();
  ASSERT_GT(rss, kFirstBytes);
  constexpr size_t kProbeBytes = 8 * kMiB;
  ASSERT_TRUE(budget.configure_process_rss_limit(rss + 32 * kMiB));

  // The sampler must recognize the live decode mapping so its resident bytes
  // aren't included in the RSS measurement and charged as new backing.
  auto second = arrow::AllocateBuffer(kProbeBytes, pool.get());
  ASSERT_TRUE(second.ok()) << second.status().ToString();

  const size_t charged = pool->charged_bytes();
  const uint8_t *const original = (*first)->data();
  auto resized = (*first)->Resize(kFirstBytes / 2);
  ASSERT_TRUE(resized.ok()) << resized.ToString();
  EXPECT_EQ(original, (*first)->data());
  EXPECT_EQ(charged - (kFirstBytes / 2), pool->charged_bytes());
  EXPECT_EQ(7, (*first)->data()[0]);
}

}  // namespace
}  // namespace zvec
#endif
#endif
