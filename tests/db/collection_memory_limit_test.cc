// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <memory>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include <zvec/db/options.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include <zvec/db/type.h>

namespace zvec {
namespace {

// Use a separate test executable because GlobalConfig is process-wide.
TEST(CollectionMemoryLimit, ExplicitDefaultBudgetRequiresBufferPool) {
  const char *path = "memory_limit_mmap";
  const char *other = "memory_limit_buffered";
  std::filesystem::remove_all(path);
  std::filesystem::remove_all(other);
  CollectionSchema schema("memory_limit");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "value", DataType::INT32, false))
                  .ok());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto &config = GlobalConfig::Instance();
  auto created = Collection::CreateAndOpen(path, schema, {false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  EXPECT_EQ(0u, pool.process_rss_limit());
  EXPECT_EQ(config.memory_limit_bytes(), pool.capacity());

  GlobalConfig::ConfigData explicit_limit;
  explicit_limit.memory_limit_bytes = config.memory_limit_bytes();
  EXPECT_EQ(StatusCode::FAILED_PRECONDITION,
            config.initialize(explicit_limit).code());
  ASSERT_TRUE(created.value()->close().ok());
  ASSERT_TRUE(config.initialize(explicit_limit).ok());
  EXPECT_EQ(0u, pool.process_rss_limit());

  auto blocked = Collection::CreateAndOpen(other, schema, {false, true});
  ASSERT_FALSE(blocked.has_value());
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT, blocked.error().code());
  EXPECT_FALSE(std::filesystem::exists(other));
  for (bool read_only : {true, false}) {
    auto result = Collection::Open(path, {read_only, false});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, result.error().code());
  }
  auto buffered = Collection::CreateAndOpen(other, schema, {false, false});
  ASSERT_TRUE(buffered.has_value()) << buffered.error().message();
  EXPECT_EQ(explicit_limit.memory_limit_bytes, pool.process_rss_limit());
  ASSERT_TRUE(buffered.value()->destroy().ok());
  EXPECT_EQ(0u, pool.process_rss_limit());
  EXPECT_FALSE(Collection::Open(path, {true, true}).has_value());
  std::filesystem::remove_all(path);
}

}  // namespace
}  // namespace zvec
