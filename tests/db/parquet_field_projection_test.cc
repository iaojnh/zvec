// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/storage/parquet_field_projection.h"
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <gtest/gtest.h>
#include <parquet/arrow/writer.h>

namespace zvec::detail {
namespace {

using ailego::MemoryLimitPool;
using Shape = ParquetProjectionShape;

struct SchemaFile {
  std::shared_ptr<arrow::Buffer> data;

  ParquetFooterDirectory::Input input() {
    return {this, static_cast<uint64_t>(data->size()), Read};
  }

  static bool Read(void *context, uint64_t offset, void *out, size_t length) {
    const auto &file = *static_cast<const SchemaFile *>(context);
    if (offset > static_cast<uint64_t>(file.data->size()) ||
        length > static_cast<uint64_t>(file.data->size()) - offset)
      return false;
    std::memcpy(out, file.data->data() + offset, length);
    return true;
  }
};

arrow::Result<SchemaFile> WriteSchema(const arrow::Schema &schema) {
  ARROW_ASSIGN_OR_RAISE(auto out, arrow::io::BufferOutputStream::Create());
  ARROW_ASSIGN_OR_RAISE(auto writer,
                        parquet::arrow::FileWriter::Open(
                            schema, arrow::default_memory_pool(), out));
  ARROW_RETURN_NOT_OK(writer->Close());
  ARROW_ASSIGN_OR_RAISE(auto data, out->Finish());
  return SchemaFile{std::move(data)};
}

std::shared_ptr<arrow::Field> WideStruct(size_t name_bytes, int leaves) {
  arrow::FieldVector children;
  for (int i = 0; i < leaves; ++i) {
    children.push_back(
        arrow::field("child_" + std::to_string(i), arrow::int32()));
  }
  return arrow::field(std::string(name_bytes, 'p'),
                      arrow::struct_(std::move(children)));
}

class ParquetFieldProjectionTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(MemoryLimitPool::get_instance().init(16UL << 20), 0);
  }
};

TEST_F(ParquetFieldProjectionTest,
       EstimatesOnlyTheSelectedTreeAndAllLeafPaths) {
  const auto field = WideStruct(4096, 10);
  const auto schema =
      arrow::schema({arrow::field("id", arrow::int64()), field});
  auto file = WriteSchema(*schema);
  ASSERT_TRUE(file.ok()) << file.status().ToString();
  ParquetFooterDirectory directory;
  ASSERT_TRUE(directory.Open(file->input()).ok());
  auto scalar =
      EstimateParquetFieldProjection(directory, directory.top_level_node(0));
  ASSERT_TRUE(scalar.ok()) << scalar.status().ToString();
  EXPECT_EQ(scalar->nodes, 1u);
  EXPECT_EQ(scalar->leaves, 1u);
  EXPECT_EQ(scalar->path_name_bytes, 2u);

  auto nested =
      EstimateParquetFieldProjection(directory, directory.top_level_node(1));
  ASSERT_TRUE(nested.ok()) << nested.status().ToString();
  EXPECT_EQ(nested->nodes, 11u);
  EXPECT_EQ(nested->leaves, 10u);
  EXPECT_EQ(nested->path_segments, 20u);
  EXPECT_EQ(nested->name_bytes, 4096u + 70u);
  EXPECT_EQ(nested->path_name_bytes, 4096u * 10u + 70u);
  EXPECT_GT(nested->descriptor_bytes, nested->path_name_bytes);
  EXPECT_GT(nested->peak_bytes, scalar->peak_bytes);
}

TEST_F(ParquetFieldProjectionTest,
       DistinguishesTemporaryAndConfiguredPressure) {
  const auto schema = arrow::schema(
      {arrow::field("id", arrow::int64()), WideStruct(1u << 16, 128)});
  auto file = WriteSchema(*schema);
  ASSERT_TRUE(file.ok()) << file.status().ToString();
  ParquetFooterDirectory directory;
  ASSERT_TRUE(directory.Open(file->input()).ok());
  auto &budget = MemoryLimitPool::get_instance();
  const int scalar = directory.top_level_node(0);
  const int nested = directory.top_level_node(1);
  const auto model = EstimateParquetFieldProjection(directory, scalar);
  ASSERT_TRUE(model.ok()) << model.status().ToString();
  ASSERT_GT(budget.available(), model->peak_bytes);
  {
    const size_t held = budget.available() - model->peak_bytes + 1;
    ASSERT_TRUE(budget.try_charge_workspace_plan(held));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(held); });
    MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto result = ProjectParquetField(file->input(), directory, scalar);
    EXPECT_TRUE(IsParquetProjectionPressure(result.status()));
    EXPECT_FALSE(IsParquetProjectionOverCapacity(result.status()));
    EXPECT_TRUE(immediate.denied());
  }
  {
    const auto limit = budget.process_rss_limit();
    auto restore = ailego::ScopeGuard::Make(
        [&] { EXPECT_TRUE(budget.configure_process_rss_limit(limit)); });
    ASSERT_TRUE(budget.configure_process_rss_limit(1));
    MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto result = ProjectParquetField(file->input(), directory, scalar);
    EXPECT_TRUE(IsParquetProjectionPressure(result.status()));
    EXPECT_FALSE(IsParquetProjectionOverCapacity(result.status()));
    EXPECT_TRUE(immediate.denied());
  }
  {
    auto result = ProjectParquetField(file->input(), directory, scalar);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(result->field->name(), "id");
  }
  {
    MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto result = ProjectParquetField(file->input(), directory, scalar,
                                      budget.native_allocation_limit());
    EXPECT_TRUE(IsParquetProjectionOverCapacity(result.status()));
    EXPECT_FALSE(immediate.denied());
  }
  MemoryLimitPool::ScopedNoAdmissionWait immediate;
  auto result = ProjectParquetField(file->input(), directory, nested);
  EXPECT_TRUE(IsParquetProjectionPressure(result.status()));
  EXPECT_TRUE(IsParquetProjectionOverCapacity(result.status()));
  EXPECT_FALSE(IsParquetProjectionPressure(
      arrow::Status::OutOfMemory("actual Arrow allocation")));
  EXPECT_FALSE(IsParquetProjectionPressure(
      ProjectParquetField(file->input(), directory, 0).status()));
}

TEST_F(ParquetFieldProjectionTest,
       DescriptorAndTypeRetainIndependentEstimates) {
  const auto field = WideStruct(32, 3);
  auto file = WriteSchema(*arrow::schema({field}));
  ASSERT_TRUE(file.ok()) << file.status().ToString();
  ParquetFooterDirectory directory;
  ASSERT_TRUE(directory.Open(file->input()).ok());
  const int node = directory.top_level_node(0);
  const auto model = EstimateParquetFieldProjection(directory, node);
  ASSERT_TRUE(model.ok()) << model.status().ToString();
  const auto before = GetParquetProjectionHeapStats(Shape::Nested);
  auto &budget = MemoryLimitPool::get_instance();
  const size_t external = budget.external_used();
  auto result = ProjectParquetField(file->input(), directory, node);
  ASSERT_TRUE(result.ok()) << result.status().ToString();
  EXPECT_TRUE(result->field->Equals(*field));
  EXPECT_EQ(result->field_bytes, model->field_bytes);
  EXPECT_EQ(GetParquetProjectionHeapStats(Shape::Nested).live_estimated_bytes,
            before.live_estimated_bytes + model->field_bytes +
                model->descriptor_bytes);
  auto type = result->field->type();
  result->field.reset();
  result->descriptor.reset();
  EXPECT_EQ(budget.external_used(), external + model->field_bytes);
  EXPECT_EQ(GetParquetProjectionHeapStats(Shape::Nested).live_estimated_bytes,
            before.live_estimated_bytes + model->field_bytes);
  {
    const size_t peak = model->peak_bytes - model->field_bytes;
    const size_t room = budget.available();
    ASSERT_GT(room, peak);
    const size_t held = room - peak;
    ASSERT_TRUE(budget.try_charge_workspace_plan(held));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(held); });
    MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto full = ProjectParquetField(file->input(), directory, node);
    EXPECT_TRUE(IsParquetProjectionPressure(full.status()));
    auto compact = ProjectParquetDescriptor(file->input(), directory, node);
    ASSERT_TRUE(compact.ok()) << compact.status().ToString();
    EXPECT_FALSE(compact->field);
    EXPECT_EQ(compact->field_bytes, 0u);
    EXPECT_EQ(compact->descriptor->num_columns(), 3);
  }
  type.reset();
  EXPECT_EQ(budget.external_used(), external);
  const auto after = GetParquetProjectionHeapStats(Shape::Nested);
  EXPECT_EQ(after.live_estimated_bytes, before.live_estimated_bytes);
  EXPECT_EQ(after.active_builders, before.active_builders);
  EXPECT_EQ(after.attempts, before.attempts + 3);
  EXPECT_EQ(after.refusals, before.refusals + 1);
  EXPECT_GE(after.peak_estimated_bytes, model->peak_bytes);
  EXPECT_GE(after.peak_active_builders, 1u);
}

}  // namespace
}  // namespace zvec::detail
