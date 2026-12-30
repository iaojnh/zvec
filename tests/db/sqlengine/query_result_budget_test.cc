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

class ArrayFetchSegment : public BufferedFetchSegment {
 public:
  explicit ArrayFetchSegment(DataType type) : type_(type) {}

  std::vector<std::string> items(int row) const {
    std::vector<std::string> result(32);
    result.front() = std::to_string(row);
    result.back() = type_ == DataType::ARRAY_BINARY ? std::string("a\0b", 3)
                                                   : "last";
    return result;
  }

  arrow::Result<TablePtr> fetch(const std::vector<std::string> &,
                                const std::vector<int> &rows) const override {
    arrow::StringBuilder keys;
    std::shared_ptr<arrow::BinaryBuilder> values;
    if (type_ == DataType::ARRAY_BINARY) {
      values = std::make_shared<arrow::BinaryBuilder>();
    } else {
      values = std::make_shared<arrow::StringBuilder>();
    }
    arrow::ListBuilder lists(arrow::default_memory_pool(), values);
    for (int row : rows) {
      ARROW_RETURN_NOT_OK(keys.Append(std::to_string(row)));
      ARROW_RETURN_NOT_OK(lists.Append());
      for (const auto &value : items(row)) {
        ARROW_RETURN_NOT_OK(values->Append(value));
      }
    }
    ARROW_ASSIGN_OR_RAISE(auto pk, keys.Finish());
    ARROW_ASSIGN_OR_RAISE(auto array, lists.Finish());
    batches.push_back(rows.size());
    return arrow::Table::Make(
        arrow::schema({arrow::field(USER_ID, pk->type()),
                       arrow::field("items", array->type())}),
        {pk, array});
  }

 private:
  DataType type_;
};

class ArrayResultBudgetTest : public QueryResultBudgetTest,
                              public testing::WithParamInterface<DataType> {};

TEST_P(ArrayResultBudgetTest, AdmitArrayElementsBeforeConversion) {
  CollectionSchema schema(
      "array_budget",
      {std::make_shared<FieldSchema>("id", DataType::INT32, false),
       std::make_shared<FieldSchema>("items", GetParam(), false),
       std::make_shared<FieldSchema>(
           "vec", DataType::VECTOR_FP32, 4, false,
           std::make_shared<FlatIndexParams>(MetricType::L2))});
  auto segment = std::make_shared<ArrayFetchSegment>(GetParam());
  ailego::ThreadPool workers(1, false);
  auto query = std::make_shared<QueryInfo>();
  query->set_query_topn(2);
  query->add_select_item_schema_ptr("items", schema.get_field("items"));
  const std::string vector(4 * sizeof(float), '\0');
  query->set_vector_cond_info(std::make_shared<QueryInfo::QueryVectorCondInfo>(
      schema.get_field("vec"), vector, core::IndexMeta::DataType::DT_FP32, 4,
      std::string_view{}, std::string_view{}, nullptr));
  auto grouped = std::make_shared<QueryInfo>(*query);
  grouped->set_group_by(std::make_shared<GroupBy>("id", 1, 2));
  grouped->set_group_by_schema_ptr(schema.get_field("id"));
  auto rank = [&] {
    return NativeExecutor::execute(schema, {segment}, query, &workers);
  };
  auto group = [&] {
    return NativeExecutor::execute_group_by(schema, {segment}, grouped,
                                             &workers);
  };

  // The Arrow buffers for both rows fit, but even one row needs 32 strings.
  ailego::MemoryReservation pressure;
  {
    QueryResultBudget rows(true, *query, 2);
    pressure.add(pool.available() - 24 * sizeof(std::string));
  }
  const auto held = pool.external_used();
  auto refused = rank();
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  // A late refusal at publish() would not retry the source in smaller batches.
  EXPECT_EQ(segment->batches, (std::vector<size_t>{2, 1}));
  EXPECT_EQ(pool.external_used(), held);
  segment->batches.clear();
  auto refused_group = group();
  ASSERT_FALSE(refused_group);
  EXPECT_EQ(refused_group.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(segment->batches, (std::vector<size_t>{2, 1}));
  EXPECT_EQ(pool.external_used(), held);

  pressure.retain_at_most(pressure.bytes() - (16u << 10));
  const auto before_retry = pool.external_used();
  auto docs = rank();
  ASSERT_TRUE(docs) << docs.error().message();
  ASSERT_EQ(docs->size(), 2u);
  const auto charged = pool.external_used();
  EXPECT_GE(charged, before_retry + 64 * sizeof(std::string));
  auto groups = group();
  ASSERT_TRUE(groups) << groups.error().message();
  ASSERT_EQ(groups->size(), 2u);
  EXPECT_EQ(pool.external_used(), charged);
  for (size_t i = 0; i < 2; ++i) {
    const auto &g = (*groups)[i];
    EXPECT_EQ(g.group_by_value_, "group_" + std::to_string(i));
    ASSERT_EQ(g.docs_.size(), 1u);
    const auto &doc = *(*docs)[i];
    EXPECT_EQ(doc.pk(), std::to_string(i + 1));
    EXPECT_FLOAT_EQ(doc.score(), 0.1f * (i + 1));
    EXPECT_EQ(g.docs_[0].pk(), doc.pk());
    EXPECT_FLOAT_EQ(g.docs_[0].score(), doc.score());
    const auto expected = segment->items(i + 1);
    EXPECT_EQ(doc.get<std::vector<std::string>>("items").value(), expected);
    EXPECT_EQ(g.docs_[0].get<std::vector<std::string>>("items").value(),
              expected);
  }
  docs->clear();
  EXPECT_EQ(pool.external_used(), before_retry);
}

INSTANTIATE_TEST_SUITE_P(VariableWidth, ArrayResultBudgetTest,
                         testing::Values(DataType::ARRAY_STRING,
                                         DataType::ARRAY_BINARY));

TEST_F(QueryResultBudgetTest, ArraySlotsFollowSelectedRowsAndChunks) {
  auto values = std::make_shared<arrow::StringBuilder>();
  arrow::ListBuilder lists(arrow::default_memory_pool(), values);
  ASSERT_TRUE(lists.Append().ok());
  ASSERT_TRUE(values->Append("outside slice").ok());
  ASSERT_TRUE(lists.Append().ok());
  ASSERT_TRUE(values->Append("").ok());
  ASSERT_TRUE(values->Append("x").ok());
  // Arrow permits a null list to span values that are never materialized.
  ASSERT_TRUE(lists.Append(false).ok());
  ASSERT_TRUE(values->Append("hidden").ok());
  auto array = lists.Finish().ValueOrDie();
  auto schema = arrow::schema({arrow::field("items", array->type())});
  auto batch = arrow::RecordBatch::Make(schema, 3, {array})->Slice(1, 2);
  auto table = arrow::Table::FromRecordBatches({batch, batch}).ValueOrDie();
  auto check = [&](const auto &data, size_t count) {
    QueryResultBudget budget(true, QueryInfo{}, data.num_rows());
    const auto before = pool.external_used();
    ASSERT_TRUE(budget.try_reserve_payload(data));
    const auto payload = arrow::util::ReferencedBufferSize(data).ValueOrDie();
    EXPECT_EQ(pool.external_used() - before,
              payload + count * sizeof(std::string));
  };
  check(*batch, 2);
  check(*table, 4);
}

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
