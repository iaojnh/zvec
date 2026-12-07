// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/stat.h>
#include <dirent.h>
#include <unistd.h>
#endif
#include <ailego/pattern/scope_guard.h>
#include <ailego/utility/memory_helper.h>
#include <arrow/io/api.h>
#include <arrow/util/thread_pool.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include <zvec/db/query.h>
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/index/storage/chunked_file_writer.h"
#include "db/index/storage/parquet_managed_reader.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec {

struct BufferPoolForwardStoreTestAccess {
  using FdAdoptFn = BufferPoolForwardStore::FdAdoptFn;
  static void set_fd_adopt_hook(FdAdoptFn fn) noexcept {
    BufferPoolForwardStore::set_fd_adopt_hook(fn);
  }
};

namespace {

#if !defined(_WIN32)
size_t CountOpenFds(bool directories_only = false) {
  const char *fd_dir =
#if defined(__APPLE__)
      "/dev/fd";
#else
      "/proc/self/fd";
#endif
  DIR *dir = ::opendir(fd_dir);
  if (!dir) {
    return 0;
  }
  const int dir_fd = ::dirfd(dir);
  size_t count = 0;
  while (struct dirent *entry = ::readdir(dir)) {
    if (entry->d_name[0] == '.') {
      continue;
    }
    char *end = nullptr;
    const long fd = std::strtol(entry->d_name, &end, 10);
    if (end == entry->d_name || *end != '\0' || fd == dir_fd) {
      continue;
    }
    if (directories_only) {
      struct stat st {};
      if (::fstat(static_cast<int>(fd), &st) != 0 || !S_ISDIR(st.st_mode)) {
        continue;
      }
    }
    ++count;
  }
  ::closedir(dir);
  return count;
}

std::atomic<int> g_bad_alloc_adopt_calls{0};

arrow::Result<std::shared_ptr<arrow::io::ReadableFile>> ThrowBadAllocOnAdopt(
    int /*fd*/, arrow::MemoryPool * /*pool*/) {
  g_bad_alloc_adopt_calls.fetch_add(1, std::memory_order_relaxed);
  throw std::bad_alloc();
}
#endif

void CheckExecutorAdmission(const std::string &path) {
  ASSERT_TRUE(arrow::SetCpuThreadPoolCapacity(1).ok());
  ASSERT_TRUE(arrow::io::SetIOThreadPoolCapacity(64).ok());
  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = 128UL << 20;
  config.process_rss_limit_bytes =
      std::max<uint64_t>(config.memory_limit_bytes,
                         ailego::MemoryHelper::SelfRSS() + (64UL << 20));
  config.query_thread_count = 1;
  config.optimize_thread_count = 1;
  auto configured = GlobalConfig::Instance().initialize(config);
  ASSERT_TRUE(configured.ok()) << configured.message();
  ASSERT_EQ(config.process_rss_limit_bytes,
            ailego::MemoryLimitPool::get_instance().process_rss_limit());
  CollectionSchema schema("bp_arrow_executor_admission");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created =
      Collection::CreateAndOpen(path, schema, {false, false, 1UL << 20});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  std::vector<Doc> docs(1);
  docs[0].set_pk("key");
  ASSERT_TRUE(docs[0].set<int32_t>("tag", 7));
  auto written = collection->insert(docs);
  ASSERT_TRUE(written.has_value()) << written.error().message();
  ASSERT_TRUE(written->front().ok()) << written->front().message();
  ASSERT_TRUE(collection->flush().ok());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto occupied = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 8UL << 20;
  ASSERT_GT(pool.capacity(), occupied + kHeadroom);
  const auto held = pool.capacity() - occupied - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  SearchQuery query;
  query.topk_ = 1;
  query.filter_ = "tag = 7";
  for (int attempt = 0; attempt < 3; ++attempt) {
    auto rows = collection->query(query);
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_EQ(1u, rows->size());
    ASSERT_EQ("key", rows->front()->pk_ref());
  }
  pool.release_workspace_plan(held);
  ASSERT_TRUE(collection->close().ok());
}

TEST(BpManagedExecutorDeathTest, AdmitsBothPoolsBeforeGrowingEither) {
  const std::string path = "bp_arrow_executor_admission";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  auto restore = ailego::ScopeGuard::Make(
      [&] { ::testing::FLAGS_gtest_death_test_style = previous_style; });
  EXPECT_EXIT(
      {
        CheckExecutorAdmission(path);
        std::_Exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
      },
      ::testing::ExitedWithCode(0), "");
}

std::vector<std::vector<uint8_t>> AllocateBallastAbove(size_t target_rss) {
  std::vector<std::vector<uint8_t>> chunks;
  constexpr size_t kChunkBytes = 16UL << 20;
  while (ailego::MemoryHelper::SelfRSS() < target_rss && chunks.size() < 32) {
    std::vector<uint8_t> chunk(kChunkBytes);
    for (size_t offset = 0; offset < chunk.size(); offset += 4096) {
      chunk[offset] =
          static_cast<uint8_t>((offset >> 12) ^ (chunks.size() * 31 + 7));
    }
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}

void CheckMmapWriteConsistency(const std::string &dir, bool use_bp_first,
                               bool explicit_rss_limit) {
  constexpr uint64_t kBudget = 192UL << 20;
  auto ballast = AllocateBallastAbove(kBudget + (32UL << 20));
  ASSERT_GT(ailego::MemoryHelper::SelfRSS(), kBudget);

  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = kBudget;
  config.process_rss_limit_bytes = explicit_rss_limit ? kBudget : 0;
  config.query_thread_count = 1;
  config.optimize_thread_count = 1;
  auto configured = GlobalConfig::Instance().initialize(config);
  ASSERT_TRUE(configured.ok()) << configured.message();
  auto &pool = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(config.process_rss_limit_bytes, pool.process_rss_limit());

  if (use_bp_first) {
    CollectionSchema bp_schema("bp_before_mmap");
    ASSERT_TRUE(bp_schema
                    .add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT32, false))
                    .ok());
    auto created = Collection::CreateAndOpen(dir + "/bp", bp_schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto bp = std::move(*created);
    std::vector<Doc> docs(1);
    docs[0].set_pk("bp_key");
    ASSERT_TRUE(docs[0].set<int32_t>("tag", 11));
    auto written = bp->insert(docs);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(written->front().ok()) << written->front().message();
    auto flushed = bp->flush();
    ASSERT_TRUE(flushed.ok()) << flushed.message();
    if (explicit_rss_limit) {
      auto fetched =
          bp->fetch({"bp_key"}, std::vector<std::string>{"tag"}, false);
      ASSERT_FALSE(fetched.has_value());
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, fetched.error().code())
          << fetched.error().message();
    } else {
      SearchQuery query;
      query.topk_ = 1;
      query.filter_ = "tag = 11";
      auto rows = bp->query(query);
      ASSERT_TRUE(rows.has_value()) << rows.error().message();
      ASSERT_EQ(1u, rows->size());
      EXPECT_EQ("bp_key", rows->front()->pk_ref());
    }
    ASSERT_TRUE(bp->close().ok());
    bp.reset();
    ASSERT_EQ(config.process_rss_limit_bytes, pool.process_rss_limit());
  }

  CollectionSchema mmap_schema("mmap_after_bp");
  ASSERT_TRUE(mmap_schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(mmap_schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  auto created = Collection::CreateAndOpen(dir + "/mmap", mmap_schema,
                                           CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto mmap_col = std::move(*created);
  std::vector<Doc> docs(1);
  docs[0].set_pk("mmap_key");
  ASSERT_TRUE(docs[0].set<int32_t>("tag", 22));
  ASSERT_TRUE(docs[0].set<std::vector<float>>("vec", {1.0f, 2.0f, 3.0f, 4.0f}));
  auto written = mmap_col->insert(docs);
  if (explicit_rss_limit) {
    ASSERT_TRUE(!written.has_value() || !written->front().ok());
  } else {
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(written->front().ok()) << written->front().message();
    ASSERT_TRUE(mmap_col->flush().ok());
    auto fetched =
        mmap_col->fetch({"mmap_key"}, std::vector<std::string>{"tag"}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at("mmap_key"));
    EXPECT_EQ(22, fetched->at("mmap_key")->get<int32_t>("tag"));
  }
  ASSERT_TRUE(mmap_col->close().ok());
  (void)ballast.size();
}

TEST(BpManagedExecutorDeathTest,
     MmapWriteMatchesWithAndWithoutPriorBufferPool) {
  const std::string root = "bp_mmap_rss_order";
  std::filesystem::remove_all(root);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(root); });
  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  auto restore = ailego::ScopeGuard::Make(
      [&] { ::testing::FLAGS_gtest_death_test_style = previous_style; });

  for (bool explicit_rss_limit : {false, true}) {
    for (bool use_bp_first : {false, true}) {
      const std::string dir = root + "/" +
                              (explicit_rss_limit ? "rss_" : "default_") +
                              (use_bp_first ? "bp_then_mmap" : "pure_mmap");
      std::filesystem::create_directories(dir);
      EXPECT_EXIT(
          {
            CheckMmapWriteConsistency(dir, use_bp_first, explicit_rss_limit);
            std::_Exit(::testing::Test::HasFailure() ? EXIT_FAILURE
                                                     : EXIT_SUCCESS);
          },
          ::testing::ExitedWithCode(0), "")
          << "explicit_rss_limit=" << explicit_rss_limit
          << " use_bp_first=" << use_bp_first;
    }
  }
}

TEST(BpManagedExecutorDeathTest,
     StaticCollectionExitsCleanlyAfterLeaseCacheInit) {
  const std::string path = "bp_static_collection_exit";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  auto restore = ailego::ScopeGuard::Make(
      [&] { ::testing::FLAGS_gtest_death_test_style = previous_style; });

  EXPECT_EXIT(
      {
        // Initialize MemoryLimitPool first, then create the collection before
        // declaring static Collection::Ptr so pre-existing globals (logger,
        // thread pools) are initialized, while ReaderLeaseCache is initialized
        // AFTER static g_static_col is registered.
        (void)ailego::MemoryLimitPool::get_instance();
        CollectionSchema schema("bp_static_col");
        if (!schema
                 .add_field(std::make_shared<FieldSchema>(
                     "tag", DataType::INT32, false))
                 .ok()) {
          std::_Exit(EXIT_FAILURE);
        }
        auto created = Collection::CreateAndOpen(path, schema, {false, false});
        if (!created.has_value()) std::_Exit(EXIT_FAILURE);
        std::vector<Doc> docs(1);
        docs[0].set_pk("k");
        if (!docs[0].set<int32_t>("tag", 7)) std::_Exit(EXIT_FAILURE);
        auto written = (*created)->insert(docs);
        if (!written.has_value() || !(*created)->flush().ok()) {
          std::_Exit(EXIT_FAILURE);
        }
        created->reset();

        static Collection::Ptr g_static_col;
        auto opened = Collection::Open(path, {true, false});
        if (!opened.has_value()) std::_Exit(EXIT_FAILURE);
        g_static_col = std::move(*opened);
        auto fetched =
            g_static_col->fetch({"k"}, std::vector<std::string>{"tag"}, false);
        if (!fetched.has_value() || !fetched->at("k") ||
            fetched->at("k")->get<int32_t>("tag") != 7) {
          std::_Exit(EXIT_FAILURE);
        }
        // Trigger normal C++ static destruction order.
        std::exit(EXIT_SUCCESS);
      },
      ::testing::ExitedWithCode(0), "");
}

class BpManagedReadTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    ASSERT_TRUE(arrow::SetCpuThreadPoolCapacity(1).ok());
    ASSERT_TRUE(arrow::io::SetIOThreadPoolCapacity(1).ok());
    GlobalConfig::ConfigData config;
    config.memory_limit_bytes = 512UL << 20;
    config.query_thread_count = 1;
    config.optimize_thread_count = 1;
    auto configured = GlobalConfig::Instance().initialize(config);
    ASSERT_TRUE(configured.ok()) << configured.message();
  }
};

class BpManagedRead : public BpManagedReadTest,
                      public testing::WithParamInterface<bool> {};

TEST_F(BpManagedReadTest, FirstQueryCanUseFewerArrowWorkers) {
  const std::string path = "bp_arrow_startup_budget";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_arrow_startup_budget");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  std::vector<Doc> docs(1);
  docs[0].set_pk("key");
  ASSERT_TRUE(docs[0].set<int32_t>("tag", 7));
  auto result = collection->insert(docs);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_TRUE(result->front().ok()) << result->front().message();
  ASSERT_TRUE(collection->flush().ok());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto configured_limit = pool.process_rss_limit();
  auto restore = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(pool.configure_process_rss_limit(configured_limit));
    EXPECT_TRUE(arrow::SetCpuThreadPoolCapacity(1).ok());
  });
  ASSERT_TRUE(arrow::SetCpuThreadPoolCapacity(64).ok());
  ASSERT_TRUE(pool.configure_process_rss_limit(ailego::MemoryHelper::SelfRSS() +
                                               (24UL << 20)));
  SearchQuery query;
  query.topk_ = 1;
  query.filter_ = "tag = 7";
  auto rows = collection->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(1u, rows->size());
  EXPECT_EQ("key", rows->front()->pk_ref());
}

TEST_F(BpManagedReadTest,
       FlushDefersReaderAndAlterPreservesDataOnBudgetRefusal) {
  const std::string path = "bp_publication_retry";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_publication_retry");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  std::vector<Doc> docs(1);
  docs[0].set_pk("key");
  ASSERT_TRUE(docs[0].set<int32_t>("tag", 7));
  auto written = collection->insert(docs);
  ASSERT_TRUE(written.has_value()) << written.error().message();
  ASSERT_TRUE(written->front().ok()) << written->front().message();

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto configured_limit = pool.process_rss_limit();
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(pool.configure_process_rss_limit(configured_limit)); });
  ASSERT_TRUE(pool.configure_process_rss_limit(1));
  const uint64_t opens_before_flush =
      BufferPoolForwardStore::total_reader_opens();
  ASSERT_TRUE(collection->flush().ok());
  EXPECT_EQ(opens_before_flush, BufferPoolForwardStore::total_reader_opens());
  auto pressured_fetch =
      collection->fetch({"key"}, std::vector<std::string>{"tag"}, false);
  ASSERT_FALSE(pressured_fetch.has_value());
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, pressured_fetch.error().code())
      << pressured_fetch.error().message();
  ASSERT_TRUE(pool.configure_process_rss_limit(configured_limit));
  auto expect_value = [&](const char *field, int32_t expected) {
    auto result =
        collection->fetch({"key"}, std::vector<std::string>{field}, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_NE(nullptr, result->at("key"));
    EXPECT_EQ(expected, result->at("key")->get<int32_t>(field));
  };
  ASSERT_NO_FATAL_FAILURE(expect_value("tag", 7));
  collection.reset();
  auto opened = Collection::Open(path, {false, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  ASSERT_NO_FATAL_FAILURE(expect_value("tag", 7));

  ASSERT_TRUE(collection->optimize().ok());
  ASSERT_TRUE(collection
                  ->add_column(std::make_shared<FieldSchema>(
                                   "original", DataType::INT32, false),
                               "42")
                  .ok());
  ASSERT_TRUE(pool.configure_process_rss_limit(1));
  auto failed_alter = collection->alter_column("original", "renamed");
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed_alter.code())
      << failed_alter.message();
  ASSERT_TRUE(pool.configure_process_rss_limit(configured_limit));
  ASSERT_NO_FATAL_FAILURE(expect_value("original", 42));
  collection.reset();
  opened = Collection::Open(path, {false, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  ASSERT_NO_FATAL_FAILURE(expect_value("original", 42));
  ASSERT_TRUE(collection->schema().has_value());
  EXPECT_TRUE(collection->schema().value().has_field("original"));
  EXPECT_FALSE(collection->schema().value().has_field("renamed"));

  ASSERT_TRUE(collection->alter_column("original", "renamed").ok());
  collection.reset();
  opened = Collection::Open(path, {true, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  ASSERT_NO_FATAL_FAILURE(expect_value("renamed", 42));
  ASSERT_TRUE(collection->schema().has_value());
  EXPECT_FALSE(collection->schema().value().has_field("original"));
  EXPECT_TRUE(collection->schema().value().has_field("renamed"));
}

TEST_F(BpManagedReadTest,
       CrossSegmentInsertDefersReaderWarmupUnderReadPressure) {
  const int segment_rows = MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD;
  const std::string path = "bp_cross_segment_retry";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_cross_segment_retry");
  schema.set_max_doc_count_per_segment(segment_rows);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  for (int start = 0; start < segment_rows; start += 512) {
    const int count = std::min(512, segment_rows - start);
    std::vector<Doc> batch(count);
    for (int i = 0; i < count; ++i) {
      const int row = start + i;
      batch[i].set_pk("pk_" + std::to_string(row));
      ASSERT_TRUE(batch[i].set<int32_t>("tag", row));
    }
    auto written = collection->insert(batch);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    for (const auto &status : *written)
      ASSERT_TRUE(status.ok()) << status.message();
  }

  std::vector<Doc> overflow(1);
  overflow[0].set_pk("pk_overflow");
  ASSERT_TRUE(overflow[0].set<int32_t>("tag", 777));

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto configured_limit = pool.process_rss_limit();
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(pool.configure_process_rss_limit(configured_limit)); });
  ASSERT_TRUE(pool.configure_process_rss_limit(1));
  const uint64_t opens_before = BufferPoolForwardStore::total_reader_opens();
  auto rolled = collection->insert(overflow);
  ASSERT_TRUE(rolled.has_value()) << rolled.error().message();
  ASSERT_TRUE(rolled->front().ok()) << rolled->front().message();
  EXPECT_EQ(opens_before, BufferPoolForwardStore::total_reader_opens());
  auto pressured =
      collection->fetch({"pk_0"}, std::vector<std::string>{"tag"}, false);
  ASSERT_FALSE(pressured.has_value());
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, pressured.error().code())
      << pressured.error().message();
  ASSERT_TRUE(pool.configure_process_rss_limit(configured_limit));

  const std::string last_seg0 = "pk_" + std::to_string(segment_rows - 1);
  auto expect_tag = [&](const std::string &pk, int32_t expected) {
    auto fetched =
        collection->fetch({pk}, std::vector<std::string>{"tag"}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at(pk));
    EXPECT_EQ(expected, fetched->at(pk)->get<int32_t>("tag"));
  };
  ASSERT_NO_FATAL_FAILURE(expect_tag("pk_0", 0));
  ASSERT_NO_FATAL_FAILURE(expect_tag(last_seg0, segment_rows - 1));
  ASSERT_NO_FATAL_FAILURE(expect_tag("pk_overflow", 777));
  ASSERT_TRUE(collection->flush().ok());
  collection.reset();

  size_t parquet_files = 0;
  for (const auto &file : std::filesystem::recursive_directory_iterator(path)) {
    if (file.path().extension() == ".parquet") ++parquet_files;
  }
  EXPECT_GE(parquet_files, 2u);

  auto opened = Collection::Open(path, {true, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  ASSERT_NO_FATAL_FAILURE(expect_tag("pk_0", 0));
  ASSERT_NO_FATAL_FAILURE(expect_tag(last_seg0, segment_rows - 1));
  ASSERT_NO_FATAL_FAILURE(expect_tag("pk_overflow", 777));
  ASSERT_TRUE(collection->schema().has_value());
  EXPECT_TRUE(collection->schema().value().has_field("tag"));
}

TEST_F(BpManagedReadTest, ClosePublishesPendingWritesWithoutServingReader) {
  const std::string path = "bp_close_without_reader";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_close_without_reader");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  auto insert = [&](const char *key) {
    std::vector<Doc> docs(1);
    docs[0].set_pk(key);
    ASSERT_TRUE(docs[0].set<int32_t>("tag", 7));
    auto written = collection->insert(docs);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(written->front().ok()) << written->front().message();
  };
  ASSERT_NO_FATAL_FAILURE(insert("deleted"));
  ASSERT_TRUE(collection->flush().ok());
  auto deleted = collection->delete_({"deleted"});
  ASSERT_TRUE(deleted.has_value()) << deleted.error().message();
  ASSERT_TRUE(deleted->front().ok()) << deleted->front().message();
  ASSERT_NO_FATAL_FAILURE(insert("kept"));

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto configured_limit = pool.process_rss_limit();
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(pool.configure_process_rss_limit(configured_limit)); });
  ASSERT_TRUE(pool.configure_process_rss_limit(1));
  auto closed = collection->close();
  ASSERT_TRUE(pool.configure_process_rss_limit(configured_limit));
  ASSERT_TRUE(closed.ok()) << closed.message();
  collection.reset();

  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  SearchQuery query;
  query.topk_ = 10;
  query.filter_ = "tag = 7";
  auto rows = (*reopened)->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(1u, rows->size());
  EXPECT_EQ("kept", rows->front()->pk_ref());
}

TEST_F(BpManagedReadTest, CachedPointAndForwardScanNeedNoWholeColumnCopy) {
  const std::string path = "bp_cached_read_budget";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_cached_read_budget");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  const std::string payload(128 * 1024, 'x');
  std::vector<Doc> docs(32);
  for (size_t i = 0; i < docs.size(); ++i) {
    docs[i].set_pk("key_" + std::to_string(i));
    ASSERT_TRUE(docs[i].set<std::string>("payload", payload));
  }
  auto written = collection->insert(docs);
  ASSERT_TRUE(written.has_value()) << written.error().message();
  for (const auto &status : *written)
    ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE(collection->flush().ok());

  auto assert_reads = [&] {
    auto fetched = collection->fetch(
        {"key_0"}, std::vector<std::string>{"payload"}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at("key_0"));
    EXPECT_EQ(payload, fetched->at("key_0")->get<std::string>("payload"));
    SearchQuery query;
    query.topk_ = 1;
    query.output_fields_ = std::vector<std::string>{"payload"};
    auto scanned = collection->query(query);
    ASSERT_TRUE(scanned.has_value()) << scanned.error().message();
    ASSERT_EQ(1u, scanned->size());
    EXPECT_EQ(payload, scanned->front()->get<std::string>("payload"));
  };
  ASSERT_NO_FATAL_FAILURE(assert_reads());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto occupied = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 1536 * 1024;
  ASSERT_GT(pool.capacity(), occupied + kHeadroom);
  const auto held = pool.capacity() - occupied - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });
  ASSERT_NO_FATAL_FAILURE(assert_reads());
}

TEST_F(BpManagedReadTest, ColdReadsStreamWhenDecodedColumnCannotFit) {
  const std::string path = "bp_cold_read_budget";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_cold_read_budget");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, false))
                  .ok());
  const CollectionOptions options{false, false, 64UL << 20};
  auto created = Collection::CreateAndOpen(path, schema, options);
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  const std::string padding(4 * 1024, 'a');
  const auto value = [&](int row) { return std::to_string(row) + padding; };
  // One row group with multiple data pages. Each page fits the decode
  // budget even when the cache cannot retain all of the decoded column.
  for (int start_row = 0; start_row < 4096; start_row += 512) {
    std::vector<Doc> docs(512);
    for (int i = 0; i < 512; ++i) {
      const int row = start_row + i;
      docs[i].set_pk("key_" + std::to_string(row));
      ASSERT_TRUE(docs[i].set<int32_t>("tag", row));
      ASSERT_TRUE(docs[i].set<std::string>("payload", value(row)));
    }
    auto written = collection->insert(docs);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    for (const auto &status : *written)
      ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE(collection->flush().ok());

  SearchQuery query;
  query.topk_ = 1;
  query.filter_ = "tag = 3500";
  query.output_fields_ = std::vector<std::string>{"tag"};
  auto warmup = collection->query(query);
  ASSERT_TRUE(warmup.has_value()) << warmup.error().message();
  ASSERT_EQ(1u, warmup->size());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto occupied = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 17UL << 20;
  ASSERT_GT(pool.capacity(), occupied + kHeadroom);
  const auto held = pool.capacity() - occupied - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  auto point =
      collection->fetch({"key_0"}, std::vector<std::string>{"payload"}, false);
  ASSERT_TRUE(point.has_value()) << point.error().message();
  ASSERT_NE(nullptr, point->at("key_0"));
  EXPECT_EQ(value(0), point->at("key_0")->get<std::string>("payload"));

  auto batch =
      collection->fetch({"key_3500", "key_0", "key_1500", "key_3500"},
                        std::vector<std::string>{"tag", "payload"}, false);
  ASSERT_TRUE(batch.has_value()) << batch.error().message();
  for (int row : {3500, 0, 1500}) {
    const auto &doc = batch->at("key_" + std::to_string(row));
    ASSERT_NE(nullptr, doc);
    EXPECT_EQ(row, doc->get<int32_t>("tag"));
    EXPECT_EQ(value(row), doc->get<std::string>("payload"));
  }

  query.output_fields_ = std::vector<std::string>{"payload"};
  auto scanned = collection->query(query);
  ASSERT_TRUE(scanned.has_value()) << scanned.error().message();
  ASSERT_EQ(1u, scanned->size());
  EXPECT_EQ("key_3500", scanned->front()->pk_ref());
  EXPECT_EQ(value(3500), scanned->front()->get<std::string>("payload"));
}

TEST_F(BpManagedReadTest, SmallColdFetchDoesNotQueueBehindHeldFifo) {
  const std::string path = "bp_small_cold_fetch_with_held_fifo";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_small_cold_fetch_with_held_fifo");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  const std::string payload(128 * 1024, 'q');
  std::vector<Doc> docs(32);
  for (size_t i = 0; i < docs.size(); ++i) {
    docs[i].set_pk("key_" + std::to_string(i));
    ASSERT_TRUE(docs[i].set<std::string>("payload", payload));
  }
  auto written = collection->insert(docs);
  ASSERT_TRUE(written.has_value()) << written.error().message();
  for (const auto &status : *written)
    ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE(collection->flush().ok());
  collection.reset();

  // Reopen cold so the 4 MiB column exceeds the ~2 MiB headroom and streams
  // through WithParquetAdmission while still fitting a single-row decode.
  auto opened = Collection::Open(path, {true, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto occupied = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 2UL << 20;
  ASSERT_GT(pool.capacity(), occupied + kHeadroom);
  const size_t held = pool.capacity() - occupied - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  detail::ParquetReadAdmission::Turn fifo_holder;
  ASSERT_TRUE(fifo_holder.acquire());
  ASSERT_TRUE(fifo_holder.contended());

  auto fetched =
      collection->fetch({"key_0"}, std::vector<std::string>{"payload"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(nullptr, fetched->at("key_0"));
  EXPECT_EQ(payload, fetched->at("key_0")->get<std::string>("payload"));
  EXPECT_TRUE(fifo_holder.contended());
}

TEST_F(BpManagedReadTest,
       StreamingAlterAndExpressionAddColumnUnderTightBudget) {
  const std::string path = "bp_streaming_ddl_budget";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  constexpr int kBlocks = 24;
  constexpr int kRowsPerBlock = 16384;  // 24 * 16384 * 8 B = 3 MiB DOUBLE col
  constexpr int kTotalRows = kBlocks * kRowsPerBlock;

  CollectionSchema schema("bp_streaming_ddl_budget");
  schema.set_max_doc_count_per_segment(kTotalRows + 1024);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "metric", DataType::DOUBLE, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  for (int block = 0; block < kBlocks; ++block) {
    for (int off = 0; off < kRowsPerBlock; off += 1024) {
      std::vector<Doc> batch(1024);
      for (int i = 0; i < 1024; ++i) {
        const int row = block * kRowsPerBlock + off + i;
        batch[i].set_pk("pk_" + std::to_string(row));
        ASSERT_TRUE(batch[i].set<double>("metric", static_cast<double>(row)));
      }
      auto written = collection->insert(batch);
      ASSERT_TRUE(written.has_value()) << written.error().message();
      for (const auto &status : *written)
        ASSERT_TRUE(status.ok()) << status.message();
    }
    ASSERT_TRUE(collection->flush().ok());
  }
  collection.reset();

  auto opened = Collection::Open(path, {false, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);

  const std::string first_pk = "pk_0";
  const std::string last_pk = "pk_" + std::to_string(kTotalRows - 1);
  auto expect_double = [&](const std::string &field, double first_expected,
                           double last_expected) {
    auto fetched = collection->fetch({first_pk, last_pk},
                                     std::vector<std::string>{field}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at(first_pk));
    ASSERT_NE(nullptr, fetched->at(last_pk));
    auto first_val = fetched->at(first_pk)->get<double>(field);
    auto last_val = fetched->at(last_pk)->get<double>(field);
    ASSERT_TRUE(first_val.has_value());
    ASSERT_TRUE(last_val.has_value());
    EXPECT_DOUBLE_EQ(first_expected, *first_val);
    EXPECT_DOUBLE_EQ(last_expected, *last_val);
  };

  auto count_parquet = [&] {
    size_t count = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (entry.is_regular_file() && entry.path().extension() == ".parquet")
        ++count;
    }
    return count;
  };
  auto count_ddl_markers = [&] {
    size_t count = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (!entry.is_regular_file()) continue;
      const auto name = entry.path().filename().string();
      if (name.size() > 8 && name.compare(name.size() - 8, 8, ".ddl.tmp") == 0)
        ++count;
    }
    return count;
  };
  ASSERT_EQ(static_cast<size_t>(kBlocks), count_parquet());

  // Leave ~1.27 MiB headroom: far below the 3 MiB whole column, while a single
  // streamed block/batch fits comfortably.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto occupied = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 1300 * 1024;
  ASSERT_GT(pool.capacity(), occupied + kHeadroom);
  const size_t held = pool.capacity() - occupied - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  ASSERT_NO_FATAL_FAILURE(
      expect_double("metric", 0.0, static_cast<double>(kTotalRows - 1)));

  // Rename 3 MiB column under ~1.27 MiB headroom.
  auto altered = collection->alter_column("metric", "metric_renamed");
  ASSERT_TRUE(altered.ok()) << altered.message();
  ASSERT_NO_FATAL_FAILURE(expect_double("metric_renamed", 0.0,
                                        static_cast<double>(kTotalRows - 1)));

  // Expression add_column reading the 3 MiB column under the same headroom.
  auto added = collection->add_column(
      std::make_shared<FieldSchema>("metric_doubled", DataType::DOUBLE, false),
      "metric_renamed * 2.0");
  ASSERT_TRUE(added.ok()) << added.message();
  ASSERT_NO_FATAL_FAILURE(expect_double(
      "metric_doubled", 0.0, static_cast<double>(kTotalRows - 1) * 2.0));

#if !defined(_WIN32)
  // Mid-stream failure: block a middle Parquet file of `metric_doubled` so
  // earlier blocks are written to staged files before the stream fails.
  if (::geteuid() != 0) {
    const size_t parquet_before = count_parquet();
    std::vector<std::pair<int, std::filesystem::path>> parquets;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (!entry.is_regular_file() || entry.path().extension() != ".parquet")
        continue;
      const auto name = entry.path().filename().string();
      // scalar.<block_id>.parquet
      const auto first_dot = name.find('.');
      const auto last_dot = name.rfind('.');
      if (first_dot != std::string::npos && last_dot > first_dot + 1) {
        parquets.emplace_back(
            std::stoi(name.substr(first_dot + 1, last_dot - first_dot - 1)),
            entry.path());
      }
    }
    std::sort(parquets.begin(), parquets.end());
    ASSERT_GE(parquets.size(), static_cast<size_t>(kBlocks * 3));
    // Target one of the single-column `metric_doubled` blocks in the middle.
    const auto blocked_file = parquets[kBlocks * 2 + kBlocks / 2].second;
    const auto orig_perms = std::filesystem::status(blocked_file).permissions();
    std::filesystem::permissions(blocked_file, std::filesystem::perms::none);
    auto restore_perms = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::permissions(blocked_file, orig_perms, ec);
    });
    auto failed_alter =
        collection->alter_column("metric_doubled", "metric_final");
    EXPECT_FALSE(failed_alter.ok());
    std::filesystem::permissions(blocked_file, orig_perms);
    ASSERT_EQ(parquet_before, count_parquet());
    ASSERT_EQ(0u, count_ddl_markers());
    ASSERT_NO_FATAL_FAILURE(expect_double(
        "metric_doubled", 0.0, static_cast<double>(kTotalRows - 1) * 2.0));
  }
#endif

  // Retry succeeds under the same tight headroom and persists cleanly.
  auto retried = collection->alter_column("metric_doubled", "metric_final");
  ASSERT_TRUE(retried.ok()) << retried.message();
  ASSERT_EQ(0u, count_ddl_markers());
  collection.reset();

  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  collection = std::move(*reopened);
  ASSERT_TRUE(collection->schema().has_value());
  EXPECT_TRUE(collection->schema().value().has_field("metric_renamed"));
  EXPECT_TRUE(collection->schema().value().has_field("metric_final"));
  EXPECT_FALSE(collection->schema().value().has_field("metric"));
  EXPECT_FALSE(collection->schema().value().has_field("metric_doubled"));
  ASSERT_NO_FATAL_FAILURE(expect_double("metric_renamed", 0.0,
                                        static_cast<double>(kTotalRows - 1)));
  ASSERT_NO_FATAL_FAILURE(expect_double(
      "metric_final", 0.0, static_cast<double>(kTotalRows - 1) * 2.0));
}

TEST_F(BpManagedReadTest, BudgetedParquetWriterFlushesRowGroupsAndBoundsPeak) {
  auto *query_pool = detail::GetParquetQueryMemoryPool().get();
  const std::string writer_path = "bp_writer_flush_check.parquet";
  std::filesystem::remove(writer_path);
  auto clean_writer =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove(writer_path); });

  {
    auto schema = arrow::schema({arrow::field("seq", arrow::int64(), false)});
    constexpr int kBatches = 64;
    constexpr int64_t kBatchRows = 8192;  // 64 KiB of INT64 per batch
    const int64_t query_before = query_pool->bytes_allocated();
    const int64_t default_before =
        arrow::default_memory_pool()->bytes_allocated();

    auto writer_result = ChunkedFileWriter::OpenResult(
        writer_path, schema, FileFormat::PARQUET, query_pool, kBatchRows);
    ASSERT_TRUE(writer_result.ok()) << writer_result.status().ToString();
    auto writer = std::move(*writer_result);

    int64_t after_first_batch = 0;
    for (int batch_idx = 0; batch_idx < kBatches; ++batch_idx) {
      {
        arrow::Int64Builder builder(query_pool);
        ASSERT_TRUE(builder.Reserve(kBatchRows).ok());
        const int64_t base = static_cast<int64_t>(batch_idx) * kBatchRows;
        for (int64_t i = 0; i < kBatchRows; ++i) {
          builder.UnsafeAppend((base + i) * 2654435761LL + 17LL);
        }
        std::shared_ptr<arrow::Array> array;
        ASSERT_TRUE(builder.Finish(&array).ok());
        auto batch = arrow::RecordBatch::Make(schema, kBatchRows, {array});
        ASSERT_TRUE(writer->write(*batch).ok());
      }
      if (batch_idx == 0) {
        after_first_batch = query_pool->bytes_allocated() - query_before;
      }
    }

    // Row groups must already be flushed to disk before close(), rather than
    // buffered in memory behind a 4-byte Parquet header.
    const auto flushed_size = std::filesystem::file_size(writer_path);
    const int64_t after_all_batches =
        query_pool->bytes_allocated() - query_before;
    EXPECT_GT(flushed_size, 3UL << 20);
    EXPECT_LE(after_all_batches, after_first_batch + 256 * 1024)
        << "after_first=" << after_first_batch
        << " after_all=" << after_all_batches;
    EXPECT_LT(after_all_batches, 1UL << 20)
        << "after_first=" << after_first_batch
        << " after_all=" << after_all_batches;
    EXPECT_LE(arrow::default_memory_pool()->bytes_allocated() - default_before,
              64 * 1024);
    ASSERT_TRUE(writer->close().ok());
    const int64_t after_close = query_pool->bytes_allocated() - query_before;
    writer.reset();
    const int64_t after_reset = query_pool->bytes_allocated() - query_before;
    EXPECT_EQ(0, after_reset)
        << "after_first=" << after_first_batch
        << " after_all=" << after_all_batches << " after_close=" << after_close
        << " after_reset=" << after_reset;
    EXPECT_LE(after_close, 256 * 1024)
        << "after_first=" << after_first_batch
        << " after_all=" << after_all_batches << " after_close=" << after_close;
  }

  const std::string path = "bp_large_block_high_card_ddl";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  constexpr int kTotalRows = 524288;  // single block, 4 MiB high-card INT64
  CollectionSchema schema("bp_large_block_high_card_ddl");
  schema.set_max_doc_count_per_segment(kTotalRows + 1024);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "seq", DataType::INT64, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  auto seq_value = [](int row) -> int64_t {
    return static_cast<int64_t>(row) * 2654435761LL + 17LL;
  };
  for (int start = 0; start < kTotalRows; start += 1024) {
    const int count = std::min(1024, kTotalRows - start);
    std::vector<Doc> batch(count);
    for (int i = 0; i < count; ++i) {
      const int row = start + i;
      batch[i].set_pk("pk_" + std::to_string(row));
      ASSERT_TRUE(batch[i].set<int64_t>("seq", seq_value(row)));
    }
    auto written = collection->insert(batch);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    for (const auto &status : *written)
      ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE(collection->flush().ok());
  collection.reset();

  auto opened = Collection::Open(path, {false, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);

  const std::string first_pk = "pk_0";
  const std::string last_pk = "pk_" + std::to_string(kTotalRows - 1);
  auto expect_int64 = [&](const std::string &field, int64_t first_expected,
                          int64_t last_expected) {
    auto fetched = collection->fetch({first_pk, last_pk},
                                     std::vector<std::string>{field}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at(first_pk));
    ASSERT_NE(nullptr, fetched->at(last_pk));
    auto first_val = fetched->at(first_pk)->get<int64_t>(field);
    auto last_val = fetched->at(last_pk)->get<int64_t>(field);
    ASSERT_TRUE(first_val.has_value());
    ASSERT_TRUE(last_val.has_value());
    EXPECT_EQ(first_expected, *first_val);
    EXPECT_EQ(last_expected, *last_val);
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto occupied = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 3UL << 20;
  ASSERT_GT(pool.capacity(), occupied + kHeadroom);
  const size_t held = pool.capacity() - occupied - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  const int64_t default_peak_before =
      arrow::default_memory_pool()->max_memory();
  const int64_t default_total_before =
      arrow::default_memory_pool()->total_bytes_allocated();

  auto altered = collection->alter_column("seq", "seq_renamed");
  ASSERT_TRUE(altered.ok()) << altered.message();
  const int64_t default_total_after_alter =
      arrow::default_memory_pool()->total_bytes_allocated();
  ASSERT_NO_FATAL_FAILURE(
      expect_int64("seq_renamed", seq_value(0), seq_value(kTotalRows - 1)));

  const int64_t default_total_before_add =
      arrow::default_memory_pool()->total_bytes_allocated();
  auto added = collection->add_column(
      std::make_shared<FieldSchema>("seq_plus", DataType::INT64, false),
      "seq_renamed + 1");
  ASSERT_TRUE(added.ok()) << added.message();
  const int64_t default_total_after_add =
      arrow::default_memory_pool()->total_bytes_allocated();
  ASSERT_NO_FATAL_FAILURE(expect_int64("seq_plus", seq_value(0) + 1,
                                       seq_value(kTotalRows - 1) + 1));

  // Writer page and dictionary buffers must stay on the shared managed pool,
  // not escape onto Arrow's default heap.
  EXPECT_LE(arrow::default_memory_pool()->max_memory(),
            default_peak_before + (64 * 1024));
  EXPECT_LE(default_total_after_alter - default_total_before, 64 * 1024);
  EXPECT_LE(default_total_after_add - default_total_before_add, 64 * 1024);

  // Drain evictable cache and tighten headroom so streaming DDL fails mid-way
  // with RESOURCE_EXHAUSTED, then verify old column remains readable and retry
  // succeeds.
  query_pool->ReleaseUnused();
  detail::GetParquetMemoryPool()->ReleaseUnused();
  size_t extra_held = 0;
  auto release_extra = ailego::ScopeGuard::Make([&] {
    if (extra_held > 0) {
      pool.release_workspace_plan(extra_held);
    }
  });
  for (size_t chunk : {4UL << 20, 1UL << 20, 256UL << 10, 64UL << 10}) {
    while (pool.try_charge_workspace_plan(chunk)) {
      extra_held += chunk;
    }
  }
  auto failed_alter = collection->alter_column("seq_plus", "seq_fail");
  pool.release_workspace_plan(extra_held);
  extra_held = 0;
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed_alter.code())
      << failed_alter.message();
  ASSERT_NO_FATAL_FAILURE(expect_int64("seq_plus", seq_value(0) + 1,
                                       seq_value(kTotalRows - 1) + 1));

  auto retried = collection->alter_column("seq_plus", "seq_final");
  ASSERT_TRUE(retried.ok()) << retried.message();
  collection.reset();

  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  collection = std::move(*reopened);
  ASSERT_NO_FATAL_FAILURE(
      expect_int64("seq_renamed", seq_value(0), seq_value(kTotalRows - 1)));
  ASSERT_NO_FATAL_FAILURE(expect_int64("seq_final", seq_value(0) + 1,
                                       seq_value(kTotalRows - 1) + 1));
}

TEST_F(BpManagedReadTest,
       ManyBlockAlterColumnAvoidsTwoGenerationReaderOverlap) {
  const std::string path = "bp_many_block_alter_overlap";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  constexpr int kBlocks = 112;
  constexpr int kRowsPerBlock = 256;
  constexpr int kTotalRows = kBlocks * kRowsPerBlock;

  CollectionSchema schema("bp_many_block_alter_overlap");
  schema.set_max_doc_count_per_segment(kTotalRows + 1024);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "seed", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  for (int block = 0; block < kBlocks; ++block) {
    std::vector<Doc> batch(kRowsPerBlock);
    for (int i = 0; i < kRowsPerBlock; ++i) {
      const int row = block * kRowsPerBlock + i;
      batch[i].set_pk("pk_" + std::to_string(row));
      ASSERT_TRUE(batch[i].set<int32_t>("seed", row));
    }
    auto written = collection->insert(batch);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    for (const auto &status : *written)
      ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_TRUE(collection->flush().ok());
  }
  // Create an independent single-column block set (112 Parquet blocks).
  ASSERT_TRUE(collection
                  ->add_column(std::make_shared<FieldSchema>(
                                   "indep", DataType::INT32, false),
                               "seed + 10")
                  .ok());
  collection.reset();

  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto opened = Collection::Open(path, {false, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  const auto occupied_open = std::max(pool.used(), pool.committed());
  // Reopening 224 Parquet blocks uses the bounded reader lease cache rather
  // than pinning all 224 readers in memory.
  EXPECT_LE(BufferPoolForwardStore::live_reader_count(), 16u);

  const std::string first_pk = "pk_0";
  const std::string last_pk = "pk_" + std::to_string(kTotalRows - 1);
  auto expect_int32 = [&](const std::string &field, int32_t first_expected,
                          int32_t last_expected) {
    auto fetched = collection->fetch({first_pk, last_pk},
                                     std::vector<std::string>{field}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at(first_pk));
    ASSERT_NE(nullptr, fetched->at(last_pk));
    auto first_val = fetched->at(first_pk)->get<int32_t>(field);
    auto last_val = fetched->at(last_pk)->get<int32_t>(field);
    ASSERT_TRUE(first_val.has_value());
    ASSERT_TRUE(last_val.has_value());
    EXPECT_EQ(first_expected, *first_val);
    EXPECT_EQ(last_expected, *last_val);
  };
  auto count_parquet = [&] {
    size_t count = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (entry.is_regular_file() && entry.path().extension() == ".parquet")
        ++count;
    }
    return count;
  };
  auto count_ddl_markers = [&] {
    size_t count = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (!entry.is_regular_file()) continue;
      const auto name = entry.path().filename().string();
      if (name.size() > 8 && name.compare(name.size() - 8, 8, ".ddl.tmp") == 0)
        ++count;
    }
    return count;
  };
  ASSERT_EQ(static_cast<size_t>(kBlocks * 2), count_parquet());

  // Leave 512 KiB headroom: fits a single batch, bounded reader leases, and
  // 224-block read-only reopen, while far below pinning 112+ readers (~1.1+ MiB).
  constexpr size_t kHeadroom = 512 * 1024;
  ASSERT_GT(pool.capacity(), occupied_open + kHeadroom);
  const size_t held = pool.capacity() - occupied_open - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  auto altered = collection->alter_column("indep", "indep_renamed");
  ASSERT_TRUE(altered.ok()) << altered.message();
  ASSERT_EQ(static_cast<size_t>(kBlocks * 2), count_parquet());
  ASSERT_EQ(0u, count_ddl_markers());
  ASSERT_NO_FATAL_FAILURE(
      expect_int32("indep_renamed", 10, (kTotalRows - 1) + 10));

#if !defined(_WIN32)
  // Verify rollback on mid-stream failure preserves the previous column.
  if (::geteuid() != 0) {
    std::vector<std::pair<int, std::filesystem::path>> parquets;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (!entry.is_regular_file() || entry.path().extension() != ".parquet")
        continue;
      const auto name = entry.path().filename().string();
      const auto first_dot = name.find('.');
      const auto last_dot = name.rfind('.');
      if (first_dot != std::string::npos && last_dot > first_dot + 1) {
        parquets.emplace_back(
            std::stoi(name.substr(first_dot + 1, last_dot - first_dot - 1)),
            entry.path());
      }
    }
    std::sort(parquets.begin(), parquets.end());
    ASSERT_EQ(static_cast<size_t>(kBlocks * 2), parquets.size());
    const auto blocked_file = parquets[kBlocks + kBlocks / 2].second;
    const auto orig_perms = std::filesystem::status(blocked_file).permissions();
    std::filesystem::permissions(blocked_file, std::filesystem::perms::none);
    auto restore_perms = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::permissions(blocked_file, orig_perms, ec);
    });
    auto failed_alter =
        collection->alter_column("indep_renamed", "indep_final");
    EXPECT_FALSE(failed_alter.ok());
    std::filesystem::permissions(blocked_file, orig_perms);
    ASSERT_EQ(static_cast<size_t>(kBlocks * 2), count_parquet());
    ASSERT_EQ(0u, count_ddl_markers());
    ASSERT_NO_FATAL_FAILURE(
        expect_int32("indep_renamed", 10, (kTotalRows - 1) + 10));
  }
#endif

  auto retried = collection->alter_column("indep_renamed", "indep_final");
  ASSERT_TRUE(retried.ok()) << retried.message();
  ASSERT_EQ(0u, count_ddl_markers());
  collection.reset();

  // Reopen read-only under the exact same workspace reservation to confirm the
  // final 224-block state fits in the configured budget.
  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  collection = std::move(*reopened);
  ASSERT_TRUE(collection->schema().has_value());
  EXPECT_TRUE(collection->schema().value().has_field("indep_final"));
  EXPECT_FALSE(collection->schema().value().has_field("indep_renamed"));
  EXPECT_FALSE(collection->schema().value().has_field("indep"));
  ASSERT_NO_FATAL_FAILURE(
      expect_int32("indep_final", 10, (kTotalRows - 1) + 10));
}

TEST_F(BpManagedReadTest,
       ConcurrentFirstFetchOnNewColumnReturnsCompleteRowsAndFailsClosed) {
  const std::string path = "bp_concurrent_first_fetch_new_col";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  constexpr int kBlocks = 16;
  CollectionSchema schema("bp_concurrent_first_fetch_new_col");
  schema.set_max_doc_count_per_segment(1024);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "seed", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  for (int block = 0; block < kBlocks; ++block) {
    std::vector<Doc> batch(1);
    batch[0].set_pk("pk_" + std::to_string(block));
    ASSERT_TRUE(batch[0].set<int32_t>("seed", 7 + block));
    auto written = collection->insert(batch);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(written->front().ok()) << written->front().message();
    ASSERT_TRUE(collection->flush().ok());
  }

  ASSERT_TRUE(
      collection
          ->add_column(std::make_shared<FieldSchema>("derived", DataType::INT32,
                                                     false),
                       "seed + 1")
          .ok());

  // Interleave concurrent first fetches on every deferred block and verify
  // both threads observe complete rows with non-null derived values.
  for (int block = 0; block < kBlocks; ++block) {
    const std::string pk = "pk_" + std::to_string(block);
    const int32_t expected_seed = 7 + block;
    const int32_t expected_derived = expected_seed + 1;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    std::vector<Result<DocPtrMap>> results(2);
    for (int t = 0; t < 2; ++t) {
      threads.emplace_back([&, t]() {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        results[t] = collection->fetch(
            {pk}, std::vector<std::string>{"seed", "derived"}, false);
      });
    }
    while (ready.load(std::memory_order_acquire) < 2) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto &th : threads) th.join();

    for (int t = 0; t < 2; ++t) {
      ASSERT_TRUE(results[t].has_value()) << results[t].error().message();
      ASSERT_NE(nullptr, results[t]->at(pk));
      auto seed_val = results[t]->at(pk)->get<int32_t>("seed");
      auto derived_val = results[t]->at(pk)->get<int32_t>("derived");
      ASSERT_TRUE(seed_val.has_value());
      ASSERT_TRUE(derived_val.has_value());
      EXPECT_EQ(expected_seed, *seed_val);
      EXPECT_EQ(expected_derived, *derived_val);
    }
  }

#if !defined(_WIN32)
  // Cross-block projection must fail closed (never return OK with a missing
  // field) when opening the new column block fails, and succeed on retry.
  if (::geteuid() != 0) {
    std::vector<std::pair<int, std::filesystem::path>> parquets;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (!entry.is_regular_file() || entry.path().extension() != ".parquet")
        continue;
      const auto name = entry.path().filename().string();
      const auto first_dot = name.find('.');
      const auto last_dot = name.rfind('.');
      if (first_dot != std::string::npos && last_dot > first_dot + 1) {
        parquets.emplace_back(
            std::stoi(name.substr(first_dot + 1, last_dot - first_dot - 1)),
            entry.path());
      }
    }
    std::sort(parquets.begin(), parquets.end());
    ASSERT_EQ(static_cast<size_t>(kBlocks * 2), parquets.size());
    const auto blocked_file = parquets[kBlocks].second;  // block 0 of derived
    const auto orig_perms = std::filesystem::status(blocked_file).permissions();
    std::filesystem::permissions(blocked_file, std::filesystem::perms::none);
    auto restore_perms = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::permissions(blocked_file, orig_perms, ec);
    });

    auto failed = collection->fetch(
        {"pk_0"}, std::vector<std::string>{"seed", "derived"}, false);
    EXPECT_FALSE(failed.has_value());

    std::filesystem::permissions(blocked_file, orig_perms);
    auto retried = collection->fetch(
        {"pk_0"}, std::vector<std::string>{"seed", "derived"}, false);
    ASSERT_TRUE(retried.has_value()) << retried.error().message();
    ASSERT_NE(nullptr, retried->at("pk_0"));
    EXPECT_EQ(7, retried->at("pk_0")->get<int32_t>("seed"));
    EXPECT_EQ(8, retried->at("pk_0")->get<int32_t>("derived"));
  }
#endif
}

TEST_F(BpManagedReadTest,
       LeasedReadersBoundPointReadsAndColdTopkQueryAcrossManyBlocks) {
  const std::string path = "bp_leased_readers_many_blocks";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  constexpr int kBlocks = 112;
  constexpr int kRowsPerBlock = 256;
  constexpr int kTotalRows = kBlocks * kRowsPerBlock;

  CollectionSchema schema("bp_leased_readers_many_blocks");
  schema.set_max_doc_count_per_segment(kTotalRows + 1024);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "seed", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  for (int block = 0; block < kBlocks; ++block) {
    std::vector<Doc> batch(kRowsPerBlock);
    for (int i = 0; i < kRowsPerBlock; ++i) {
      const int row = block * kRowsPerBlock + i;
      batch[i].set_pk("pk_" + std::to_string(row));
      ASSERT_TRUE(batch[i].set<int32_t>("seed", row));
    }
    auto written = collection->insert(batch);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    for (const auto &status : *written)
      ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_TRUE(collection->flush().ok());
  }
  collection.reset();

  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto opened = Collection::Open(path, {false, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  EXPECT_LE(BufferPoolForwardStore::live_reader_count(), 16u);

  // Add a derived column producing 112 deferred single-column Parquet blocks.
  ASSERT_TRUE(
      collection
          ->add_column(std::make_shared<FieldSchema>("derived", DataType::INT32,
                                                     false),
                       "seed + 10")
          .ok());

  // Leave 400 KiB headroom: fits bounded reader leases and active scan/fetch,
  // far below pinning 112 new-column readers (~1.1 MiB) or 224 total readers.
  const auto occupied_now = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 400 * 1024;
  ASSERT_GT(pool.capacity(), occupied_now + kHeadroom);
  const size_t held = pool.capacity() - occupied_now - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  // 1. Sequential point reads across all 112 blocks must succeed without
  // accumulating resident readers.
  for (int block = 0; block < kBlocks; ++block) {
    const int row = block * kRowsPerBlock;
    const std::string pk = "pk_" + std::to_string(row);
    auto fetched = collection->fetch(
        {pk}, std::vector<std::string>{"seed", "derived"}, false);
    ASSERT_TRUE(fetched.has_value())
        << "block=" << block << " err=" << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at(pk));
    EXPECT_EQ(row, fetched->at(pk)->get<int32_t>("seed"));
    EXPECT_EQ(row + 10, fetched->at(pk)->get<int32_t>("derived"));
    EXPECT_LE(BufferPoolForwardStore::live_reader_count(), 16u);
  }

  // 2. Querying only the old column must never open new-column readers.
  {
    const uint64_t opens_before = BufferPoolForwardStore::total_reader_opens();
    SearchQuery query;
    query.topk_ = 1;
    query.filter_ = "seed >= 0";
    query.output_fields_ = std::vector<std::string>{"seed"};
    auto rows = collection->query(query);
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_EQ(1u, rows->size());
    EXPECT_LE(BufferPoolForwardStore::total_reader_opens() - opens_before, 2u);
    EXPECT_LE(BufferPoolForwardStore::live_reader_count(), 16u);
  }

  // 3. Cold topk=1 query reading the new column must succeed twice without
  // eagerly opening all 112 new-column readers during planning.
  for (int attempt = 0; attempt < 2; ++attempt) {
    SearchQuery query;
    query.topk_ = 1;
    query.filter_ = "seed >= 0";
    query.output_fields_ = std::vector<std::string>{"seed", "derived"};
    auto rows = collection->query(query);
    ASSERT_TRUE(rows.has_value())
        << "attempt=" << attempt << " err=" << rows.error().message();
    ASSERT_EQ(1u, rows->size());
    auto seed_val = rows->front()->get<int32_t>("seed");
    auto derived_val = rows->front()->get<int32_t>("derived");
    ASSERT_TRUE(seed_val.has_value());
    ASSERT_TRUE(derived_val.has_value());
    EXPECT_EQ(*seed_val + 10, *derived_val);
    EXPECT_LE(BufferPoolForwardStore::live_reader_count(), 16u);
  }

  // 4. Read-only reopen of all 224 Parquet files under the same 400 KiB
  // headroom must succeed because reopen shares the bounded lease cache.
  collection.reset();
  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  collection = std::move(*reopened);
  EXPECT_LE(BufferPoolForwardStore::live_reader_count(), 16u);
  auto fetched = collection->fetch(
      {"pk_0"}, std::vector<std::string>{"seed", "derived"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(nullptr, fetched->at("pk_0"));
  EXPECT_EQ(0, fetched->at("pk_0")->get<int32_t>("seed"));
  EXPECT_EQ(10, fetched->at("pk_0")->get<int32_t>("derived"));
}

TEST_F(BpManagedReadTest,
       HotReadsReuseLeaseAndSurviveChdirAndVectorQueryErrors) {
  const std::string path = "bp_hot_lease_chdir_vector";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  CollectionSchema schema("bp_hot_lease_chdir_vector");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "seed", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  std::vector<Doc> batch(4);
  for (int i = 0; i < 4; ++i) {
    batch[i].set_pk("pk_" + std::to_string(i));
    ASSERT_TRUE(batch[i].set<int32_t>("seed", 10 + i));
    ASSERT_TRUE(batch[i].set<std::vector<float>>(
        "vec", {static_cast<float>(i), 1.0f, 2.0f, 3.0f}));
  }
  auto written = collection->insert(batch);
  ASSERT_TRUE(written.has_value()) << written.error().message();
  ASSERT_TRUE(collection->flush().ok());

  ASSERT_TRUE(
      collection
          ->add_column(std::make_shared<FieldSchema>("derived", DataType::INT32,
                                                     false),
                       "seed + 5")
          .ok());

  // 1. 128 hot reads on the same block must reuse the cached reader leases
  // (at most 1 open per touched block on the first fetch, 0 on the next 127).
  const uint64_t opens_before = BufferPoolForwardStore::total_reader_opens();
  uint64_t opens_after_first = 0;
  for (int i = 0; i < 128; ++i) {
    auto fetched =
        collection->fetch({"pk_0"}, std::vector<std::string>{"derived"}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at("pk_0"));
    EXPECT_EQ(15, fetched->at("pk_0")->get<int32_t>("derived"));
    if (i == 0) {
      opens_after_first = BufferPoolForwardStore::total_reader_opens();
    }
  }
  EXPECT_LE(opens_after_first - opens_before, 2u);
  EXPECT_EQ(opens_after_first, BufferPoolForwardStore::total_reader_opens());

  // 2. Switching working directory after DDL must not break leased reopens for
  // fetch, scalar query, or vector query with forward filter.
  const auto orig_cwd = std::filesystem::current_path();
  const auto alt_dir = orig_cwd / "bp_alt_cwd";
  std::filesystem::create_directories(alt_dir);
  auto restore_cwd = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::current_path(orig_cwd, ec);
    std::filesystem::remove_all(alt_dir, ec);
  });
  std::filesystem::current_path(alt_dir);

  auto fetched_after_chdir = collection->fetch(
      {"pk_1"}, std::vector<std::string>{"seed", "derived"}, false);
  ASSERT_TRUE(fetched_after_chdir.has_value())
      << fetched_after_chdir.error().message();
  EXPECT_EQ(16, fetched_after_chdir->at("pk_1")->get<int32_t>("derived"));

  {
    SearchQuery vq;
    vq.topk_ = 2;
    vq.filter_ = "derived >= 15";
    vq.output_fields_ = std::vector<std::string>{"seed", "derived"};
    const std::vector<float> qvec{0.0f, 1.0f, 2.0f, 3.0f};
    VectorClause clause;
    clause.query_vector_.assign(reinterpret_cast<const char *>(qvec.data()),
                                qvec.size() * sizeof(float));
    vq.target_ = QueryTarget{"vec", std::move(clause)};
    auto rows = collection->query(vq);
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_GE(rows->size(), 1u);
    EXPECT_EQ(15, rows->front()->get<int32_t>("derived"));
  }

  std::filesystem::current_path(orig_cwd);

#if !defined(_WIN32)
  // 3. Relative path containing symlink + ".." must preserve OS path
  // resolution on Collection::Open and survive a subsequent chdir().
  {
    const auto sym_root = orig_cwd / "bp_symlink_dotdot_root";
    std::filesystem::remove_all(sym_root);
    auto clean_sym = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::current_path(orig_cwd, ec);
      std::filesystem::remove_all(sym_root, ec);
    });
    const auto real_parent = sym_root / "real_parent";
    const auto real_sub = real_parent / "sub";
    const auto real_col = real_parent / "col";
    const auto link_sub = sym_root / "link_sub";
    std::filesystem::create_directories(real_sub);
    std::filesystem::create_directory_symlink(real_sub, link_sub);

    CollectionSchema sym_schema("bp_symlink_col");
    ASSERT_TRUE(sym_schema
                    .add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT32, false))
                    .ok());
    auto sym_created =
        Collection::CreateAndOpen(real_col.string(), sym_schema, {false, false});
    ASSERT_TRUE(sym_created.has_value()) << sym_created.error().message();
    std::vector<Doc> sym_docs(1);
    sym_docs[0].set_pk("k");
    ASSERT_TRUE(sym_docs[0].set<int32_t>("tag", 7));
    auto sym_written = (*sym_created)->insert(sym_docs);
    ASSERT_TRUE(sym_written.has_value()) << sym_written.error().message();
    ASSERT_TRUE((*sym_created)->flush().ok());
    sym_created->reset();

    // Open via relative "bp_symlink_dotdot_root/link_sub/../col":
    // lexically_normal() would collapse link_sub/.. to bp_symlink_dotdot_root/col
    // (wrong!), whereas OS resolution follows link_sub -> real_parent/sub ->
    // real_parent/col.
    const std::string rel_sym_path = "bp_symlink_dotdot_root/link_sub/../col";
    auto sym_opened = Collection::Open(rel_sym_path, {true, false});
    ASSERT_TRUE(sym_opened.has_value()) << sym_opened.error().message();

    // Switch cwd before the first cold read.
    std::filesystem::current_path(alt_dir);
    auto sym_fetched =
        (*sym_opened)->fetch({"k"}, std::vector<std::string>{"tag"}, false);
    ASSERT_TRUE(sym_fetched.has_value()) << sym_fetched.error().message();
    ASSERT_NE(nullptr, sym_fetched->at("k"));
    EXPECT_EQ(7, sym_fetched->at("k")->get<int32_t>("tag"));
    sym_opened->reset();
    std::filesystem::current_path(orig_cwd);
  }

  // 4. Deep directory where (cwd + relative path) exceeds PATH_MAX (1024 on
  // macOS) must still open and survive chdir() via openat(base_dir_fd_, ...).
  {
    const auto deep_root = orig_cwd / "bp_deep_dir_root";
    std::filesystem::remove_all(deep_root);
    auto clean_deep = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::current_path(orig_cwd, ec);
      std::filesystem::remove_all(deep_root, ec);
    });
    std::filesystem::create_directories(deep_root);
    std::filesystem::current_path(deep_root);
    // Descend step-by-step via relative paths so cwd is ~860 bytes (< 1024),
    // while (cwd + rel_col + "/0/scalar.0.parquet") exceeds PATH_MAX (1024).
    const std::string seg(80, 'd');
    for (int depth = 0; depth < 10; ++depth) {
      std::filesystem::create_directory(seg);
      std::filesystem::current_path(seg);
    }
    const std::string rel_sub = std::string(70, 'a') + "/" + std::string(70, 'b');
    std::filesystem::create_directories(rel_sub);
    const std::string rel_col = rel_sub + "/deep_col_rel";
    CollectionSchema deep_schema("bp_deep_col");
    ASSERT_TRUE(deep_schema
                    .add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT32, false))
                    .ok());
    auto deep_created =
        Collection::CreateAndOpen(rel_col, deep_schema, {false, false});
    ASSERT_TRUE(deep_created.has_value()) << deep_created.error().message();
    std::vector<Doc> deep_docs(1);
    deep_docs[0].set_pk("k");
    ASSERT_TRUE(deep_docs[0].set<int32_t>("tag", 7));
    auto deep_written = (*deep_created)->insert(deep_docs);
    ASSERT_TRUE(deep_written.has_value()) << deep_written.error().message();
    ASSERT_TRUE((*deep_created)->flush().ok());
    deep_created->reset();

    auto deep_opened = Collection::Open(rel_col, {true, false});
    ASSERT_TRUE(deep_opened.has_value()) << deep_opened.error().message();
    std::filesystem::current_path(alt_dir);
    auto deep_fetched =
        (*deep_opened)->fetch({"k"}, std::vector<std::string>{"tag"}, false);
    ASSERT_TRUE(deep_fetched.has_value()) << deep_fetched.error().message();
    ASSERT_NE(nullptr, deep_fetched->at("k"));
    EXPECT_EQ(7, deep_fetched->at("k")->get<int32_t>("tag"));
    deep_opened->reset();
    std::filesystem::current_path(orig_cwd);
  }
#endif
}

TEST_P(BpManagedRead, CollectionRequestsRetryAfterNativeAndRssPressure) {
  const bool multiple_segments = GetParam();
  const int segment_rows = MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD;
  const std::string path = "bp_managed_read_collection";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });
  CollectionSchema schema("bp_managed_read");
  schema.set_max_doc_count_per_segment(segment_rows);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "text", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>()))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  for (const auto *field : {"warm", "payload", "cold"}) {
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        field, DataType::STRING, false))
                    .ok());
  }
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  const std::string payload(64 * 1024, 'z');
  std::vector<Doc> docs;
  const int rows = multiple_segments ? segment_rows + 4 : 8;
  for (int i = 0; i < rows; ++i) {
    const bool match = i < 4 || i >= rows - 4;
    auto &doc = docs.emplace_back();
    doc.set_pk("pk_" + std::to_string(i));
    ASSERT_TRUE(
        doc.set<std::string>("text", match ? "needle in parquet" : "other"));
    ASSERT_TRUE(doc.set<int32_t>("tag", match ? 7 : 8));
    ASSERT_TRUE(doc.set<std::string>("warm", "small"));
    ASSERT_TRUE(doc.set<std::string>("payload", match ? payload : "unused"));
    ASSERT_TRUE(doc.set<std::string>("cold", match ? payload : "unused"));
  }
  auto written = collection->insert(docs);
  ASSERT_TRUE(written.has_value()) << written.error().message();
  ASSERT_EQ(docs.size(), written->size());
  for (const auto &status : *written) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE(collection->flush().ok());
  ASSERT_TRUE(collection->optimize().ok());
  collection.reset();
  size_t parquet_files = 0;
  for (const auto &file : std::filesystem::recursive_directory_iterator(path)) {
    if (file.path().extension() == ".parquet") ++parquet_files;
  }
  ASSERT_GE(parquet_files, multiple_segments ? 2u : 1u);
  auto opened = Collection::Open(path, {true, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);

  auto scan = [&](const std::string &field, bool fts) {
    SearchQuery query;
    query.topk_ = 8;
    query.filter_ = "tag = 7";
    query.output_fields_ = std::vector<std::string>{field};
    if (fts) {
      FtsClause clause;
      clause.query_string_ = "needle";
      query.target_.field_name_ = "text";
      query.target_.clause_ = std::move(clause);
    }
    return collection->query(query);
  };
  const auto last_key = "pk_" + std::to_string(rows - 1);
  auto fetch = [&](const std::string &field) {
    return collection->fetch({"pk_0", last_key},
                             std::vector<std::string>{field}, false);
  };
  auto assert_fetched = [&](const std::string &field,
                            const Result<DocPtrMap> &fetched) {
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(2u, fetched->size());
    ASSERT_NE(nullptr, fetched->at("pk_0"));
    ASSERT_NE(nullptr, fetched->at(last_key));
    const std::string expected = field == "warm" ? "small" : payload;
    EXPECT_EQ(expected, fetched->at("pk_0")->get<std::string>(field));
    EXPECT_EQ(expected, fetched->at(last_key)->get<std::string>(field));
  };
  auto assert_success = [&](const std::string &field) {
    ASSERT_NO_FATAL_FAILURE(assert_fetched(field, fetch(field)));
    const std::string expected = field == "warm" ? "small" : payload;
    for (bool fts : {false, true}) {
      SCOPED_TRACE(fts);
      auto result = scan(field, fts);
      ASSERT_TRUE(result.has_value()) << result.error().message();
      EXPECT_EQ(8u, result->size());
      for (const auto &doc : *result) {
        ASSERT_NE(nullptr, doc);
        EXPECT_EQ(expected, doc->get<std::string>(field));
      }
    }
  };

  // Initialize the managed executors while there is room for their stacks.
  ASSERT_NO_FATAL_FAILURE(assert_success("warm"));
  auto &pool = ailego::MemoryLimitPool::get_instance();
  constexpr size_t kHeadroom = 16UL << 20;
  {
    const size_t occupied = std::max(pool.used(), pool.committed());
    ASSERT_GT(pool.capacity(), occupied + kHeadroom);
    const size_t held = pool.capacity() - occupied - kHeadroom;
    ASSERT_TRUE(pool.try_charge_workspace_plan(held));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });
    ASSERT_NO_FATAL_FAILURE(assert_success("payload"));
  }

  const auto cap = pool.process_rss_limit();
  {
    auto restore = ailego::ScopeGuard::Make(
        [&] { EXPECT_TRUE(pool.configure_process_rss_limit(cap)); });
    ASSERT_TRUE(pool.configure_process_rss_limit(1));
    ASSERT_GT(pool.process_rss(), pool.process_rss_limit());
    const auto before = pool.external_used();
    auto expect_refused = [](const auto &result) {
      ASSERT_FALSE(result.has_value());
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, result.error().code())
          << result.error().message();
    };
    for (const std::string field : {"cold", "payload"}) {
      SCOPED_TRACE(field);
      auto fetched = fetch(field);
      if (field == "payload" && fetched) {
        // Per-segment point reads can hit already-admitted Arrow buffers.
        ASSERT_NO_FATAL_FAILURE(assert_fetched(field, fetched));
      } else {
        ASSERT_NO_FATAL_FAILURE(expect_refused(fetched));
      }
      EXPECT_LE(pool.external_used(), before);
      ASSERT_NO_FATAL_FAILURE(expect_refused(scan(field, false)));
      EXPECT_LE(pool.external_used(), before);
      ASSERT_NO_FATAL_FAILURE(expect_refused(scan(field, true)));
      EXPECT_LE(pool.external_used(), before);
    }
  }
  ASSERT_NO_FATAL_FAILURE(assert_success("payload"));
  ASSERT_NO_FATAL_FAILURE(assert_success("cold"));
}

#if !defined(_WIN32)
void CreateMultiBlockCollection(const std::string &path, int num_blocks) {
  CollectionSchema schema("bp_multi_block_fd");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  for (int i = 0; i < num_blocks; ++i) {
    std::vector<Doc> docs(1);
    docs[0].set_pk("pk_" + std::to_string(i));
    ASSERT_TRUE(docs[0].set<int32_t>("tag", 7 + i));
    auto written = collection->insert(docs);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(written->front().ok()) << written->front().message();
    ASSERT_TRUE(collection->flush().ok());
  }
  ASSERT_TRUE(collection->close().ok());
}

TEST_F(BpManagedReadTest, ManyBlocksShareSingleDirectoryAnchor) {
  const std::string path_small = "bp_dir_anchor_8_blocks";
  const std::string path_large = "bp_dir_anchor_48_blocks";
  std::filesystem::remove_all(path_small);
  std::filesystem::remove_all(path_large);
  auto clean = ailego::ScopeGuard::Make([&] {
    std::filesystem::remove_all(path_small);
    std::filesystem::remove_all(path_large);
  });

  ASSERT_NO_FATAL_FAILURE(CreateMultiBlockCollection(path_small, 8));
  ASSERT_NO_FATAL_FAILURE(CreateMultiBlockCollection(path_large, 48));
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());
  const size_t base_dir_fds = CountOpenFds(/*directories_only=*/true);

  size_t dir_fds_small = 0;
  {
    auto opened = Collection::Open(path_small, {true, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    EXPECT_EQ(1u, BufferPoolForwardStore::live_directory_anchor_count());
    dir_fds_small = CountOpenFds(/*directories_only=*/true);
  }
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());
  EXPECT_EQ(base_dir_fds, CountOpenFds(/*directories_only=*/true));

  size_t dir_fds_large = 0;
  {
    auto opened = Collection::Open(path_large, {true, false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    // All 48 Parquet blocks must share one POSIX directory anchor rather than
    // holding one directory descriptor per block.
    EXPECT_EQ(1u, BufferPoolForwardStore::live_directory_anchor_count());
    dir_fds_large = CountOpenFds(/*directories_only=*/true);

    auto first =
        (*opened)->fetch({"pk_0"}, std::vector<std::string>{"tag"}, false);
    ASSERT_TRUE(first.has_value()) << first.error().message();
    EXPECT_EQ(7, first->at("pk_0")->get<int32_t>("tag"));

    auto last =
        (*opened)->fetch({"pk_47"}, std::vector<std::string>{"tag"}, false);
    ASSERT_TRUE(last.has_value()) << last.error().message();
    EXPECT_EQ(54, last->at("pk_47")->get<int32_t>("tag"));
  }
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());
  EXPECT_EQ(base_dir_fds, CountOpenFds(/*directories_only=*/true));
  // Growing from 8 blocks to 48 blocks must keep directory fd count constant.
  EXPECT_EQ(base_dir_fds + 1u, dir_fds_small);
  EXPECT_EQ(dir_fds_small, dir_fds_large);
}

void CheckReopenUnderTightFdLimit(const std::string &path,
                                  const std::filesystem::path &alt_dir) {
  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = 128UL << 20;
  config.query_thread_count = 1;
  config.optimize_thread_count = 1;
  auto configured = GlobalConfig::Instance().initialize(config);
  ASSERT_TRUE(configured.ok()) << configured.message();

  ASSERT_NO_FATAL_FAILURE(CreateMultiBlockCollection(path, 48));
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());
  EXPECT_EQ(0u, BufferPoolForwardStore::live_reader_count());
  EXPECT_LT(CountOpenFds(), 20u);

  struct rlimit rl {};
  ASSERT_EQ(0, ::getrlimit(RLIMIT_NOFILE, &rl));
  const rlim_t tight_limit = std::min<rlim_t>(rl.rlim_max, 96);
  rl.rlim_cur = tight_limit;
  rl.rlim_max = tight_limit;
  ASSERT_EQ(0, ::setrlimit(RLIMIT_NOFILE, &rl)) << std::strerror(errno);

  auto opened = Collection::Open(path, {true, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  EXPECT_EQ(1u, BufferPoolForwardStore::live_directory_anchor_count());

  std::filesystem::current_path(alt_dir);
  auto first =
      (*opened)->fetch({"pk_0"}, std::vector<std::string>{"tag"}, false);
  ASSERT_TRUE(first.has_value()) << first.error().message();
  ASSERT_NE(nullptr, first->at("pk_0"));
  EXPECT_EQ(7, first->at("pk_0")->get<int32_t>("tag"));

  auto last =
      (*opened)->fetch({"pk_47"}, std::vector<std::string>{"tag"}, false);
  ASSERT_TRUE(last.has_value()) << last.error().message();
  ASSERT_NE(nullptr, last->at("pk_47"));
  EXPECT_EQ(54, last->at("pk_47")->get<int32_t>("tag"));

  opened->reset();
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());
}

TEST(BpManagedExecutorDeathTest, ReopenManyBlocksUnderTightFdLimit) {
  const std::string path = "bp_low_fd_48_blocks";
  const auto orig_cwd = std::filesystem::current_path();
  const auto alt_dir = orig_cwd / "bp_low_fd_alt_cwd";
  std::filesystem::remove_all(path);
  std::filesystem::remove_all(alt_dir);
  std::filesystem::create_directories(alt_dir);
  auto clean = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    std::filesystem::current_path(orig_cwd, ec);
    std::filesystem::remove_all(path, ec);
    std::filesystem::remove_all(alt_dir, ec);
  });

  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  auto restore = ailego::ScopeGuard::Make(
      [&] { ::testing::FLAGS_gtest_death_test_style = previous_style; });

  EXPECT_EXIT(
      {
        CheckReopenUnderTightFdLimit(path, alt_dir);
        std::_Exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(BpManagedReadTest, OpenAtBadAllocBeforeArrowAdoptionDoesNotLeakFd) {
  const std::string path = "bp_bad_alloc_fd_leak";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  // 9 blocks exceed the 8-slot ReaderLeaseCache so block 0 is evicted during
  // Collection::Open and forces a cold openat() on subsequent fetch("pk_0").
  ASSERT_NO_FATAL_FAILURE(CreateMultiBlockCollection(path, 9));
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());

  auto reset_hook = ailego::ScopeGuard::Make(
      [] { BufferPoolForwardStoreTestAccess::set_fd_adopt_hook(nullptr); });

  // 1. Allocation failure during Collection::Open before Arrow adopts the fd
  // must not leak the opened descriptor and must allow retry.
  const size_t fds_before_open = CountOpenFds();
  g_bad_alloc_adopt_calls.store(0, std::memory_order_relaxed);
  BufferPoolForwardStoreTestAccess::set_fd_adopt_hook(&ThrowBadAllocOnAdopt);
  auto failed_open = Collection::Open(path, {true, false});
  BufferPoolForwardStoreTestAccess::set_fd_adopt_hook(nullptr);
  ASSERT_FALSE(failed_open.has_value());
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed_open.error().code())
      << failed_open.error().message();
  EXPECT_GE(g_bad_alloc_adopt_calls.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());
  EXPECT_EQ(fds_before_open, CountOpenFds());

  auto opened = Collection::Open(path, {true, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto collection = std::move(*opened);

  // 2. Allocation failure on a cold read (block 0 evicted from the 8-slot
  // cache) must not leak the opened descriptor and must allow retry.
  const int calls_before_cold =
      g_bad_alloc_adopt_calls.load(std::memory_order_relaxed);
  BufferPoolForwardStoreTestAccess::set_fd_adopt_hook(&ThrowBadAllocOnAdopt);
  auto failed_fetch =
      collection->fetch({"pk_0"}, std::vector<std::string>{"tag"}, false);
  BufferPoolForwardStoreTestAccess::set_fd_adopt_hook(nullptr);
  ASSERT_FALSE(failed_fetch.has_value());
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed_fetch.error().code())
      << failed_fetch.error().message();
  EXPECT_GT(g_bad_alloc_adopt_calls.load(std::memory_order_relaxed),
            calls_before_cold);
  EXPECT_EQ(0u, BufferPoolForwardStore::live_reader_count());

  // With the lease cache now empty, repeat the cold-read failure and verify
  // the exact open fd count does not increase by even a single descriptor.
  const size_t fds_with_empty_cache = CountOpenFds();
  const int calls_before_repeat =
      g_bad_alloc_adopt_calls.load(std::memory_order_relaxed);
  BufferPoolForwardStoreTestAccess::set_fd_adopt_hook(&ThrowBadAllocOnAdopt);
  auto failed_fetch_repeat =
      collection->fetch({"pk_0"}, std::vector<std::string>{"tag"}, false);
  BufferPoolForwardStoreTestAccess::set_fd_adopt_hook(nullptr);
  ASSERT_FALSE(failed_fetch_repeat.has_value());
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed_fetch_repeat.error().code())
      << failed_fetch_repeat.error().message();
  EXPECT_GT(g_bad_alloc_adopt_calls.load(std::memory_order_relaxed),
            calls_before_repeat);
  EXPECT_EQ(fds_with_empty_cache, CountOpenFds());

  auto retried =
      collection->fetch({"pk_0"}, std::vector<std::string>{"tag"}, false);
  ASSERT_TRUE(retried.has_value()) << retried.error().message();
  ASSERT_NE(nullptr, retried->at("pk_0"));
  EXPECT_EQ(7, retried->at("pk_0")->get<int32_t>("tag"));

  collection.reset();
  EXPECT_EQ(0u, BufferPoolForwardStore::live_directory_anchor_count());
  EXPECT_EQ(fds_before_open, CountOpenFds());
}
#endif

TEST_F(BpManagedReadTest,
       ScatteredStreamedStringFetchDoesNotPinWholeDecodeBatches) {
  const std::string path = "bp_scattered_streamed_string";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  CollectionSchema schema("bp_scattered_streamed_string");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  constexpr int kRows = 16384;
  constexpr int kWriteBatch = 1024;
  for (int base = 0; base < kRows; base += kWriteBatch) {
    std::vector<Doc> batch;
    batch.reserve(kWriteBatch);
    for (int i = base; i < base + kWriteBatch; ++i) {
      Doc doc;
      doc.set_pk("pk_" + std::to_string(i));
      std::string value = "row_" + std::to_string(i) + "_";
      value.append(1024 - value.size(), static_cast<char>('a' + (i % 26)));
      ASSERT_TRUE(doc.set<std::string>("payload", value));
      batch.push_back(std::move(doc));
    }
    auto written = collection->insert(batch);
    ASSERT_TRUE(written.has_value()) << written.error().message();
  }
  ASSERT_TRUE(collection->flush().ok());
  collection.reset();

  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  collection = std::move(*reopened);

  // Leave 4 MiB headroom: far below caching the ~16 MiB column or pinning 16
  // full ~512 KiB decode batches (~8 MiB), while ample for detached 1 KiB rows.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t occupied = std::max(pool.used(), pool.committed());
  constexpr size_t kHeadroom = 4UL << 20;
  ASSERT_GT(pool.capacity(), occupied + kHeadroom);
  const size_t held = pool.capacity() - occupied - kHeadroom;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  std::vector<std::string> pks;
  for (int i = 0; i < kRows; i += 1024) {
    pks.push_back("pk_" + std::to_string(i));
  }
  auto fetched =
      collection->fetch(pks, std::vector<std::string>{"payload"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_EQ(pks.size(), fetched->size());
  for (int i = 0; i < kRows; i += 1024) {
    const std::string pk = "pk_" + std::to_string(i);
    ASSERT_NE(nullptr, fetched->at(pk));
    std::string expected = "row_" + std::to_string(i) + "_";
    expected.append(1024 - expected.size(), static_cast<char>('a' + (i % 26)));
    EXPECT_EQ(expected, fetched->at(pk)->get<std::string>("payload"));
  }
}

TEST_F(BpManagedReadTest, IdleReaderLeaseCacheEvictsUnderMemoryPressure) {
  const std::string path = "bp_lease_cache_eviction";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  CollectionSchema schema("bp_lease_cache_eviction");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  for (int i = 0; i < 8; ++i) {
    std::vector<Doc> docs(1);
    docs[0].set_pk("pk_" + std::to_string(i));
    ASSERT_TRUE(docs[0].set<int32_t>("tag", 10 + i));
    auto written = collection->insert(docs);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(collection->flush().ok());
  }
  collection.reset();

  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  collection = std::move(*reopened);
  EXPECT_EQ(8u, BufferPoolForwardStore::live_reader_count());

  ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(16UL << 20);
  EXPECT_EQ(0u, BufferPoolForwardStore::live_reader_count());

  auto fetched =
      collection->fetch({"pk_0"}, std::vector<std::string>{"tag"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(nullptr, fetched->at("pk_0"));
  EXPECT_EQ(10, fetched->at("pk_0")->get<int32_t>("tag"));
}

TEST_F(BpManagedReadTest, FailedStreamingDdlRemovesPartialOutputFiles) {
  const std::string path = "bp_failed_ddl_cleanup";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  CollectionSchema schema("bp_failed_ddl_cleanup");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  for (int i = 0; i < 2; ++i) {
    std::vector<Doc> docs(1);
    docs[0].set_pk("pk_" + std::to_string(i));
    ASSERT_TRUE(docs[0].set<int32_t>("tag", 10 + i));
    auto written = collection->insert(docs);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(collection->flush().ok());
  }

  std::vector<std::filesystem::path> parquet_files;
  auto list_parquet_files = [&]() {
    std::vector<std::filesystem::path> files;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (entry.is_regular_file() && entry.path().extension() == ".parquet") {
        files.push_back(entry.path());
      }
    }
    std::sort(files.begin(), files.end());
    return files;
  };
  parquet_files = list_parquet_files();
  ASSERT_EQ(2u, parquet_files.size());

  // Temporarily hide the second source block so StreamColumnInBlocks writes
  // block 0 to disk, opens block 1's output file, then fails opening block 1's
  // source and must remove both created output files.
  const auto hidden_src = parquet_files[1];
  const auto backup = hidden_src.string() + ".bak";
  std::filesystem::rename(hidden_src, backup);
  auto restore = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    if (std::filesystem::exists(backup, ec)) {
      std::filesystem::rename(backup, hidden_src, ec);
    }
  });

  auto failed = collection->add_column(
      std::make_shared<FieldSchema>("derived", DataType::INT32, false),
      "tag + 1");
  EXPECT_FALSE(failed.ok());
  EXPECT_EQ(1u, list_parquet_files().size());

  std::filesystem::rename(backup, hidden_src);
  auto retried = collection->add_column(
      std::make_shared<FieldSchema>("derived", DataType::INT32, false),
      "tag + 1");
  ASSERT_TRUE(retried.ok()) << retried.message();
  EXPECT_EQ(4u, list_parquet_files().size());
}

TEST_F(BpManagedReadTest,
       CompactionPreservesResourceExhaustedAndRetriesAfterPressure) {
  const std::string path = "bp_compact_pressure";
  std::filesystem::remove_all(path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  CollectionSchema schema("bp_compact_pressure");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  auto created = Collection::CreateAndOpen(path, schema, {false, false});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);

  auto insert_one = [&](const std::string &pk, int32_t tag) {
    std::vector<Doc> docs(1);
    docs[0].set_pk(pk);
    ASSERT_TRUE(docs[0].set<int32_t>("tag", tag));
    auto written = collection->insert(docs);
    ASSERT_TRUE(written.has_value()) << written.error().message();
    ASSERT_TRUE(written->front().ok()) << written->front().message();
  };
  ASSERT_NO_FATAL_FAILURE(insert_one("pk_0", 10));
  ASSERT_TRUE(collection->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(insert_one("pk_1", 20));
  // Roll writing segment into a second persisted segment without compacting.
  {
    auto iter = collection->create_iterator();
    ASSERT_TRUE(iter.has_value()) << iter.error().message();
  }

  auto count_tmp_dirs = [&]() {
    size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path)) {
      const auto name = entry.path().filename().string();
      if (entry.is_directory() && name.size() > 4 &&
          name.compare(name.size() - 4, 4, ".tmp") == 0) {
        ++count;
      }
    }
    return count;
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto configured_limit = pool.process_rss_limit();
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(pool.configure_process_rss_limit(configured_limit)); });
  ASSERT_TRUE(pool.configure_process_rss_limit(1));
  auto pressured = collection->optimize();
  ASSERT_TRUE(pool.configure_process_rss_limit(configured_limit));
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, pressured.code())
      << pressured.message();
  EXPECT_EQ(0u, count_tmp_dirs());

  ASSERT_TRUE(collection->optimize().ok());
  EXPECT_EQ(0u, count_tmp_dirs());

  collection.reset();
  auto reopened = Collection::Open(path, {true, false});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto fetched = (*reopened)->fetch(
      {"pk_0", "pk_1"}, std::vector<std::string>{"tag"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(nullptr, fetched->at("pk_0"));
  ASSERT_NE(nullptr, fetched->at("pk_1"));
  EXPECT_EQ(10, fetched->at("pk_0")->get<int32_t>("tag"));
  EXPECT_EQ(20, fetched->at("pk_1")->get<int32_t>("tag"));
}

INSTANTIATE_TEST_SUITE_P(SegmentLayouts, BpManagedRead, testing::Bool());

}  // namespace
}  // namespace zvec
