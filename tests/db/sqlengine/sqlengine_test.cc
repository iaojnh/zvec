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

#include "db/sqlengine/sqlengine.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <arrow/compute/api.h>
#include <arrow/compute/registry.h>
#include <gtest/gtest.h>
#include "db/common/managed_arrow.h"
#include "db/sqlengine/planner/doc_filter.h"
#include "zvec/db//schema.h"
#include "zvec/db/query_params.h"
#include "zvec/db/type.h"
#include "mock_segment.h"

namespace zvec::sqlengine {

class SqlEngineTest : public testing::Test {
 public:
  void SetUp() override {
    auto vector_params = std::make_shared<FlatIndexParams>(MetricType::IP);
    schema_ = std::make_shared<CollectionSchema>(
        "test_collection",
        std::vector<FieldSchema::Ptr>{
            std::make_shared<FieldSchema>("id", DataType::INT32, false, 0,
                                          nullptr),
            std::make_shared<FieldSchema>(
                "name", DataType::STRING, false, 0,  // nullptr
                std::make_shared<InvertIndexParams>(false)),
            std::make_shared<FieldSchema>("age", DataType::INT64, false, 0,
                                          nullptr),
            std::make_shared<FieldSchema>("score", DataType::DOUBLE, false, 0,
                                          nullptr),
            std::make_shared<FieldSchema>("tag_list", DataType::ARRAY_INT32,
                                          false, 0, nullptr),
            std::make_shared<FieldSchema>("vector",
                                          DataType::SPARSE_VECTOR_FP32, false,
                                          4, vector_params),
        });
  }

 protected:
  CollectionSchema::Ptr schema_;
};

TEST_F(SqlEngineTest, Forward) {
  std::vector<Segment::Ptr> segments = {std::make_shared<MockSegment>()};
  SearchQuery query;
  query.output_fields_ = {"id", "name", "age", "tag_list"};
  query.topk_ = 11;
  // query.filter_ = "id > 3 and score < 0.1";
  // query.filter_ = "name like 'name_2%'";
  // query.filter_ = "name not in ('name_2','name_4')";
  // query.filter_ = "tag_list contain_all (1,2,3,4)";
  query.filter_ = "tag_list is null";
  if (const char *env_var = std::getenv("FILTER"); env_var != nullptr) {
    query.filter_ = env_var;
  }
  query.include_vector_ = true;

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto ret = engine->execute(schema_, query, segments);
  if (!ret) {
    LOG_ERROR("execute failed: [%s]", ret.error().c_str());
  }
  EXPECT_TRUE(ret.has_value());
}

TEST_F(SqlEngineTest, Vector) {
  std::vector<Segment::Ptr> segments = {std::make_shared<MockSegment>()};
  SearchQuery query;
  query.output_fields_ = {"id", "name", "score"};
  query.topk_ = 11;
  query.filter_ = "id > 3 and score < 0.1";
  if (const char *env_var = std::getenv("FILTER"); env_var != nullptr) {
    query.filter_ = env_var;
  }
  // query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.set_sparse_vector("[0, 1, 2, 3]", "[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "vector";
  query.include_vector_ = true;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);


  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto ret = engine->execute(schema_, query, segments);
  if (!ret) {
    LOG_ERROR("execute failed: [%s]", ret.error().c_str());
  }
  EXPECT_TRUE(ret.has_value());
}

TEST_F(SqlEngineTest, Invert) {
  std::vector<Segment::Ptr> segments = {std::make_shared<MockSegment>()};
  SearchQuery query;
  query.output_fields_ = {"id", "age", "score"};
  query.topk_ = 11;
  // query.filter_ = "name = 'test_name'";
  query.filter_ = "name is not null";
  if (const char *env_var = std::getenv("FILTER"); env_var != nullptr) {
    query.filter_ = env_var;
  }
  query.include_vector_ = true;

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto ret = engine->execute(schema_, query, segments);
  if (!ret) {
    LOG_ERROR("execute failed: [%s]", ret.error().c_str());
  }
  EXPECT_TRUE(ret.has_value());
}

TEST_F(SqlEngineTest, ManagedScalarLimitStartsOnlyNeededSegments) {
  class CountingReader : public arrow::TableBatchReader {
   public:
    CountingReader(std::shared_ptr<arrow::Table> table,
                   std::atomic<int> &read_count)
        : arrow::TableBatchReader(std::move(table)), read_count_(read_count) {}

    arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *out) override {
      ++read_count_;
      return arrow::TableBatchReader::ReadNext(out);
    }

   private:
    std::atomic<int> &read_count_;
  };
  class BufferedSegment : public MockSegment {
   public:
    bool uses_buffer_storage() const override {
      return true;
    }
    const IndexFilter::Ptr get_filter() override {
      return nullptr;
    }
    RecordBatchReaderPtr scan(const std::vector<std::string> &) const override {
      return std::make_shared<CountingReader>(CreateTable(2).ValueOrDie(),
                                              read_count);
    }
    mutable std::atomic<int> read_count{0};
  };

  auto first = std::make_shared<BufferedSegment>();
  auto last = std::make_shared<BufferedSegment>();
  std::vector<Segment::Ptr> segments{first, last};
  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  SearchQuery query;
  query.output_fields_ = std::vector<std::string>{};
  query.topk_ = 1;
  auto one = engine->execute(schema_, query, segments);
  ASSERT_TRUE(one.has_value()) << one.error().message();
  ASSERT_EQ(1u, one->size());
  EXPECT_GT(last->read_count.load(), 0);
  EXPECT_EQ(0, first->read_count.load());

  query.topk_ = 3;
  auto three = engine->execute(schema_, query, segments);
  ASSERT_TRUE(three.has_value()) << three.error().message();
  EXPECT_EQ(3u, three->size());
  EXPECT_GT(first->read_count.load(), 0);
}

TEST_F(SqlEngineTest, MultiSegments) {
  std::vector<Segment::Ptr> segments = {std::make_shared<MockSegment>(),
                                        std::make_shared<MockSegment>()};
  SearchQuery query;
  query.output_fields_ = {"id", "name", "age", "score"};
  query.topk_ = 11;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "vector";
  // query.filter_ = "name = 'test_name'";
  if (const char *env_var = std::getenv("FILTER"); env_var != nullptr) {
    query.filter_ = env_var;
  }


  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto ret = engine->execute(schema_, query, segments);
  if (!ret) {
    LOG_ERROR("execute failed: [%s]", ret.error().c_str());
  }
  EXPECT_TRUE(ret.has_value());
}

TEST_F(SqlEngineTest, GroupBy) {
  std::vector<Segment::Ptr> segments = {std::make_shared<MockSegment>()};
  GroupByVectorQuery query;
  query.group_by_field_name_ = "name";
  query.group_count_ = 3;
  query.topk_per_group_ = 2;
  query.output_fields_ = {"id", "name", "score"};
  query.filter_ = "id > 3 and score < 0.1";
  if (const char *env_var = std::getenv("FILTER"); env_var != nullptr) {
    query.filter_ = env_var;
  }
  // query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.set_sparse_vector("[0, 1, 2, 3]", "[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "vector";
  query.include_vector_ = true;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);


  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto ret = engine->execute_group_by(schema_, query, segments);
  if (!ret) {
    LOG_ERROR("execute failed: [%s]", ret.error().c_str());
  }
  EXPECT_TRUE(ret.has_value());
}

TEST(DocFilterStatusTest, CaptureAndBindPreserveReadFailure) {
  namespace cp = arrow::compute;
  class FilterSegment : public MockSegment {
   public:
    const IndexFilter::Ptr get_filter() override {
      return nullptr;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      if (!failure.ok()) return failure;
      return ForwardReadState{arrow::schema({}), 1, nullptr, nullptr};
    }

    arrow::Status failure;
  };

  auto segment = std::make_shared<FilterSegment>();
  auto info = std::make_shared<QueryInfo>();
  auto evaluate = [&](cp::Expression expression) {
    DocFilter filter(segment, info, nullptr,
                     std::make_unique<cp::Expression>(std::move(expression)));
    return filter.compute_filter();
  };

  // Bind invokes the kernel initializer before any rows are evaluated.
  auto bind_failure = std::make_shared<arrow::Status>();
  auto predicate = std::make_shared<cp::ScalarFunction>(
      "zvec_test_filter_bind_failure", cp::Arity::Nullary(),
      cp::FunctionDoc::Empty());
  ASSERT_TRUE(
      predicate
          ->AddKernel(
              {}, arrow::boolean(), nullptr,
              [bind_failure](cp::KernelContext *, const cp::KernelInitArgs &)
                  -> arrow::Result<std::unique_ptr<cp::KernelState>> {
                if (!bind_failure->ok()) return *bind_failure;
                return std::unique_ptr<cp::KernelState>{};
              })
          .ok());
  ASSERT_TRUE(cp::GetFunctionRegistry()->AddFunction(predicate, true).ok());

  const std::vector<std::pair<arrow::Status, StatusCode>> failures{
      {arrow::Status::OutOfMemory("decode workspace"),
       StatusCode::RESOURCE_EXHAUSTED},
      {detail::ParquetRowReadStatus(
           detail::ParquetAllocationExceedsLimit(65, 64)),
       StatusCode::INVALID_ARGUMENT},
      {arrow::Status::Invalid("unknown column"), StatusCode::INTERNAL_ERROR}};
  for (const auto &[failure, expected] : failures) {
    segment->failure = failure;
    EXPECT_EQ(expected, evaluate(cp::literal(true)).code());
    segment->failure = arrow::Status::OK();
    *bind_failure = failure;
    EXPECT_EQ(expected, evaluate(cp::call(predicate->name(), {})).code());
  }
  *bind_failure = arrow::Status::OK();
  EXPECT_TRUE(evaluate(cp::call(predicate->name(), {})).ok());
}

}  // namespace zvec::sqlengine
