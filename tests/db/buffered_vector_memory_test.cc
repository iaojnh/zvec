// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <random>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/options.h>
#include <zvec/db/query.h>
#include <zvec/db/query_params.h>
#include <zvec/db/schema.h>

namespace zvec {
namespace {

// Run in its own process with the production RSS reader enabled. This covers
// the writable Flat index before optimize and the final reader after reopen.
TEST(BufferedVectorMemory, DenseWritersAndOptimizedReadersShareProcessLimit) {
  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = 512ULL << 20;
  config.query_thread_count = 2;
  config.optimize_thread_count = 1;
  ASSERT_TRUE(GlobalConfig::Instance().initialize(config).ok());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const std::string path = "buffered_vector_memory_collection";
  ailego::FileHelper::RemoveDirectory(path.c_str());
  constexpr int dim = 64;
  CollectionSchema schema("vectors");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "ivf", DataType::VECTOR_FP32, dim, false,
                      std::make_shared<IVFIndexParams>(
                          MetricType::L2, 8, 3, false, QuantizeType::FP16)))
                  .ok());
#if DISKANN_SUPPORTED
  ASSERT_TRUE(
      schema
          .add_field(std::make_shared<FieldSchema>(
              "disk", DataType::VECTOR_FP32, dim, false,
              std::make_shared<DiskAnnIndexParams>(MetricType::L2, 16, 48, 8)))
          .ok());
#endif
  const CollectionOptions options{false, false};
  auto created = Collection::CreateAndOpen(path, schema, options);
  ASSERT_TRUE(created) << created.error().message();
  auto collection = std::move(*created);
  ASSERT_EQ(pool.process_rss_limit(), config.memory_limit_bytes);

  std::mt19937 engine(42);
  std::vector<float> target;
  for (int batch = 0; batch < 16; ++batch) {
    std::vector<Doc> docs(64);
    for (size_t i = 0; i < docs.size(); ++i) {
      const auto row = batch * docs.size() + i;
      std::vector<float> values(dim);
      for (auto &v : values) v = static_cast<float>(engine() % 1024) / 1024;
      if (row == 513) target = values;
      docs[i].set_pk(std::to_string(row));
      ASSERT_TRUE(docs[i].set<std::vector<float>>("ivf", values));
#if DISKANN_SUPPORTED
      ASSERT_TRUE(docs[i].set<std::vector<float>>("disk", values));
#endif
    }
    auto inserted = collection->insert(docs);
    ASSERT_TRUE(inserted) << inserted.error().message();
    for (const auto &status : *inserted)
      ASSERT_TRUE(status.ok()) << status.message();
  }

  auto check = [&] {
    ASSERT_EQ(pool.process_rss_limit(), config.memory_limit_bytes);
    for (const auto &field : schema.vector_fields()) {
      SearchQuery query;
      query.topk_ = 5;
      query.target_.field_name_ = field->name();
      if (field->name() == "ivf")
        query.target_.query_params_ = std::make_shared<IVFQueryParams>(8);
      else
        query.target_.query_params_ = std::make_shared<DiskAnnQueryParams>(80);
      query.target_.set_vector(
          std::string(reinterpret_cast<const char *>(target.data()),
                      target.size() * sizeof(float)));
      auto hits = collection->query(query);
      ASSERT_TRUE(hits) << hits.error().message();
      ASSERT_EQ(5u, hits->size());
      EXPECT_EQ("513", hits->front()->pk()) << field->name();
    }
  };
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE(collection->flush().ok());
  auto status = collection->optimize(OptimizeOptions{1});
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE(collection->close().ok());
  collection.reset();
  EXPECT_EQ(0u, pool.process_rss_limit());
  auto opened = Collection::Open(path, options);
  ASSERT_TRUE(opened) << opened.error().message();
  collection = std::move(*opened);
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE(collection->destroy().ok());
  EXPECT_EQ(0u, pool.process_rss_limit());
}

}  // namespace
}  // namespace zvec
