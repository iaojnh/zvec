// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <memory>
#include <string>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/index/storage/parquet_memory_pool.h"
#include "db/sqlengine/executor/doc_materializer.h"
#include "db/sqlengine/executor/native_executor.h"
#include "db/sqlengine/query_result_memory.h"
#include "mock_segment.h"

namespace zvec::sqlengine {
namespace {

class QueryResultBudgetTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(512u << 20));
  }

  void SetUp() override {
    baseline = pool.external_used();
  }

  void TearDown() override {
    EXPECT_EQ(pool.external_used(), baseline);
  }

  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  size_t baseline{0};
};

TEST_F(QueryResultBudgetTest, ProjectedVectorUsesOneFieldSlot) {
  FieldSchema scalar("value", DataType::INT32, false);
  FieldSchema vector("embedding", DataType::VECTOR_FP32, 8, false);
  QueryInfo query;
  query.add_select_item_schema_ptr("value", &scalar);
  query.set_include_vector(true);
  query.add_select_item_schema_ptr("embedding", &vector);
  QueryResultBudget budget(true, query, 1);
  using Field = std::pair<const std::string, Doc::Value>;
  EXPECT_EQ(pool.external_used() - baseline,
            sizeof(QueryResultDoc) + sizeof(Doc::Ptr) + 2 * sizeof(Field));
}

class BufferedFetchSegment : public MockSegment {
 public:
  bool uses_buffer_storage() const override {
    return true;
  }

  arrow::Result<TablePtr> fetch(const std::vector<std::string> &,
                                const std::vector<int> &rows) const override {
    arrow::StringBuilder keys(detail::parquet_memory_pool());
    for (int row : rows) {
      ARROW_RETURN_NOT_OK(keys.Append(std::string(32u << 10, 'a' + row)));
    }
    ARROW_ASSIGN_OR_RAISE(auto array, keys.Finish());
    batches.push_back(rows.size());
    return arrow::Table::Make(
        arrow::schema({arrow::field(USER_ID, arrow::utf8())}), {array});
  }

  mutable std::vector<size_t> batches;
};

TEST_F(QueryResultBudgetTest, MergedResultsReleaseBudgetPerRow) {
  QueryInfo query;
  query.set_query_topn(5);
  auto recall = []() -> Result<IndexResults::Ptr> {
    return std::make_shared<MockIndexResult>(std::vector<idx_t>{0, 1, 2},
                                             std::vector<float>{3, 2, 1});
  };
  auto result = NativeExecutor::execute_ranked_tasks(
      {recall, recall},
      {std::make_shared<BufferedFetchSegment>(),
       std::make_shared<BufferedFetchSegment>()},
      query, true, nullptr);
  ASSERT_TRUE(result) << result.error().message();
  ASSERT_EQ(result->size(), 5u);
  const auto all = pool.external_used() - baseline;
  auto held = result->front();
  result->clear();
  const auto one = pool.external_used() - baseline;
  // The mock returns equally sized keys across both segments.
  EXPECT_GE(one, 32u << 10);
  EXPECT_EQ(all, 5 * one);
  held.reset();
  EXPECT_EQ(pool.external_used(), baseline);
}

TEST_F(QueryResultBudgetTest, ResultCopyRetriesWithSmallerSourceBatches) {
  auto segment = std::make_shared<BufferedFetchSegment>();
  QueryInfo query;
  query.set_query_topn(2);
  auto run = [&] {
    auto recall = []() -> Result<IndexResults::Ptr> {
      return std::make_shared<MockIndexResult>(std::vector<idx_t>{1, 0},
                                               std::vector<float>{2, 1});
    };
    return NativeExecutor::execute_ranked_tasks({recall}, {segment}, query,
                                                true, nullptr);
  };
  // Both keys fit, but their source and both copies cannot coexist.
  const auto pressure = pool.available() - (112u << 10);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  const auto waits = pool.stats().capacity_waits;
  auto result = run();
  ASSERT_TRUE(result) << result.error().message();
  ASSERT_EQ(result->size(), 2u);
  EXPECT_EQ(segment->batches, (std::vector<size_t>{2, 1, 1}));
  EXPECT_EQ(pool.stats().capacity_waits, waits);
  EXPECT_EQ(result->front()->pk(), std::string(32u << 10, 'b'));
  EXPECT_EQ(result->back()->pk(), std::string(32u << 10, 'a'));
  result->clear();
  EXPECT_EQ(pool.external_used(), baseline + pressure);

  // One source row still fits, but its copy does not. Retry must stop.
  const auto extra = pool.available() - (48u << 10);
  ASSERT_TRUE(pool.try_charge_external(extra));
  auto undo = ailego::ScopeGuard::Make([&] { pool.release_external(extra); });
  query.set_query_topn(1);
  segment->batches.clear();
  auto refused = run();
  ASSERT_FALSE(refused);
  EXPECT_EQ(segment->batches, (std::vector<size_t>{1}));
  EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(pool.external_used(), baseline + pressure + extra);
}

TEST_F(QueryResultBudgetTest, ScanChargesOnlyProjectedColumns) {
  BufferedFetchSegment segment;
  arrow::StringBuilder builder;
  ASSERT_TRUE(builder.Append("p").ok());
  auto keys = builder.Finish().ValueOrDie();
  ASSERT_TRUE(builder.Append(std::string(512u << 10, 'x')).ok());
  auto strings = builder.Finish().ValueOrDie();
  auto batch = arrow::RecordBatch::Make(
      arrow::schema({arrow::field(USER_ID, arrow::utf8()),
                     arrow::field("payload", arrow::utf8())}),
      1, {keys, strings});

  const auto pressure = pool.available() - (64u << 10);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  const uint32_t row = 0;
  DocPtrList docs;
  auto status = DocMaterializer::materialize_batch_rows(
      segment, QueryInfo{}, *batch, 0, &row, 1, &docs);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(docs.size(), 1u);
  EXPECT_EQ(docs.front()->pk(), "p");
  EXPECT_GT(pool.external_used(), baseline + pressure);
  docs.clear();

  FieldSchema field("payload", DataType::STRING, false);
  QueryInfo projected;
  projected.add_select_item_schema_ptr("payload", &field);
  status = DocMaterializer::materialize_batch_rows(segment, projected, *batch,
                                                   0, &row, 1, &docs);
  EXPECT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(pool.external_used(), baseline + pressure);
}

}  // namespace
}  // namespace zvec::sqlengine
