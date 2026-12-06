// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <arrow/compute/api.h>
#include <arrow/compute/registry.h>
#include <gtest/gtest.h>
#include "db/common/parquet_read_status.h"
#include "db/sqlengine/planner/doc_filter.h"
#include "mock_segment.h"

namespace zvec::test {
namespace {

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

TEST(DocFilterStatusTest, CaptureAndBindPreserveReadFailure) {
  auto segment = std::make_shared<FilterSegment>();
  auto info = std::make_shared<sqlengine::QueryInfo>();
  auto evaluate = [&](cp::Expression expression) {
    sqlengine::DocFilter filter(
        segment, info, nullptr,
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

}  // namespace
}  // namespace zvec::test
