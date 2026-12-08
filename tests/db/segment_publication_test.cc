// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <filesystem>
#include <gtest/gtest.h>
#include <zvec/db/collection.h>
#include "../ailego/buffer/pool_payload_budget.h"

namespace zvec {
namespace {

class SegmentPublicationTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(256UL << 20));
    std::filesystem::remove_all(path_);
    CollectionSchema schema("publication");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false))
                    .ok());
    auto opened = Collection::CreateAndOpen(path_, schema, options_);
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = std::move(*opened);
    ASSERT_NO_FATAL_FAILURE(insert("key"));
  }

  void insert(const char *key) {
    std::vector<Doc> docs(1);
    docs.front().set_pk(key);
    ASSERT_TRUE(docs.front().set<int32_t>("value", 7));
    auto inserted = collection_->insert(docs);
    ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
    ASSERT_TRUE(inserted->front().ok());
  }

  void TearDown() override {
    collection_.reset();
    std::filesystem::remove_all(path_);
  }

  void block_next_manifest() {
    constexpr char prefix[] = "manifest.";
    uint64_t version = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_regular_file() &&
          name.compare(0, sizeof(prefix) - 1, prefix) == 0) {
        version = std::max<uint64_t>(
            version, std::stoull(name.substr(sizeof(prefix) - 1)));
      }
    }
    blocked_ =
        std::filesystem::path(path_) / (prefix + std::to_string(version + 1));
    ASSERT_TRUE(std::filesystem::create_directory(blocked_));
  }

  void unblock() {
    ASSERT_TRUE(std::filesystem::remove(blocked_));
  }

  void reopen() {
    collection_.reset();
    auto opened = Collection::Open(path_, options_);
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = std::move(*opened);
  }

  void expect_value(const std::string &field) {
    auto result =
        collection_->fetch({"key"}, std::vector<std::string>{field}, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_NE(nullptr, result->at("key"));
    EXPECT_EQ(7, result->at("key")->get<int32_t>(field));
  }

  const CollectionOptions options_{false, GetParam(), 32UL << 20};
  std::string path_ = GetParam() ? "publication_mmap" : "publication_buffer";
  std::filesystem::path blocked_;
  Collection::Ptr collection_;
};

TEST_P(SegmentPublicationTest, FailedFlushCanReadAndRetry) {
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
}

TEST_P(SegmentPublicationTest, RetryPublishesTheDeletionSnapshotWithTheBlock) {
  ASSERT_TRUE(collection_->flush().ok());
  auto deleted = collection_->delete_({"key"});
  ASSERT_TRUE(deleted.has_value());
  ASSERT_TRUE(deleted->front().ok());
  ASSERT_NO_FATAL_FAILURE(insert("kept"));
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery query;
  query.filter_ = "value = 7";
  query.topk_ = 10;
  auto rows = collection_->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(1u, rows->size());
  EXPECT_EQ("kept", rows->front()->pk_ref());
}

TEST_P(SegmentPublicationTest, FailedColumnChangePreservesSealedBlocks) {
  ASSERT_TRUE(collection_->optimize().ok());
  auto column =
      std::make_shared<FieldSchema>("original", DataType::INT32, false);
  ASSERT_TRUE(collection_->add_column(column, "value").ok());
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->alter_column("original", "renamed").ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_NO_FATAL_FAILURE(expect_value("original"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("original"));
  ASSERT_TRUE(collection_->alter_column("original", "renamed").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("renamed"));
}

INSTANTIATE_TEST_SUITE_P(StorageModes, SegmentPublicationTest, testing::Bool());

}  // namespace
}  // namespace zvec
