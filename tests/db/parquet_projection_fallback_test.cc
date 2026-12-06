// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <gtest/gtest.h>
#include <parquet/arrow/writer.h>
#include <parquet/file_reader.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/parquet_read_status.h"
#include "db/index/storage/bounded_parquet_file.h"
#include "db/index/storage/parquet_field_projection.h"
#include "db/index/storage/parquet_memory_pool.h"
#include "db/index/storage/parquet_read_admission.h"

namespace zvec::detail {
namespace {
constexpr int kRows = 17103;
constexpr size_t kMiB = size_t{1} << 20;

arrow::Result<std::shared_ptr<arrow::Buffer>> MakeFile() {
  // Wide names make the peak for two retained physical descriptors exceed
  // the real two-column page/output working set on all supported page sizes.
  const auto schema = arrow::schema(
      {arrow::field(std::string(256 * 1024, 'a'), arrow::int32()),
       arrow::field(std::string(256 * 1024, 'b'), arrow::int32())});
  arrow::Int32Builder left, right;
  for (int i = 0; i < kRows; ++i) {
    ARROW_RETURN_NOT_OK(left.Append(i));
    if (i % 11) {
      ARROW_RETURN_NOT_OK(right.Append(3 * i));
    } else {
      ARROW_RETURN_NOT_OK(right.AppendNull());
    }
  }
  ARROW_ASSIGN_OR_RAISE(auto a, left.Finish());
  ARROW_ASSIGN_OR_RAISE(auto b, right.Finish());
  ARROW_ASSIGN_OR_RAISE(auto sink, arrow::io::BufferOutputStream::Create());
  auto properties = parquet::WriterProperties::Builder()
                        .disable_dictionary()
                        ->data_pagesize(4096)
                        ->build();
  ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
      *arrow::Table::Make(schema, {a, b}), arrow::default_memory_pool(), sink,
      kRows, properties));
  return sink->Finish();
}

bool BufferRead(void *input, uint64_t offset, void *output, size_t bytes) {
  auto &data = *static_cast<const arrow::Buffer *>(input);
  if (offset > static_cast<uint64_t>(data.size()) ||
      bytes > static_cast<uint64_t>(data.size()) - offset)
    return false;
  std::memcpy(output, data.data() + offset, bytes);
  return true;
}

struct Expected {
  std::vector<int32_t> left, right;
  std::vector<int64_t> batches;
};

arrow::Result<Expected> Collect(arrow::RecordBatchReader &reader) {
  Expected values;
  for (;;) {
    ARROW_ASSIGN_OR_RAISE(auto batch, reader.Next());
    if (!batch) break;
    ARROW_RETURN_NOT_OK(batch->ValidateFull());
    if (batch->num_columns() != 2 ||
        batch->column(0)->type_id() != arrow::Type::INT32 ||
        batch->column(1)->type_id() != arrow::Type::INT32)
      return arrow::Status::Invalid("Incorrect projection");
    const auto &left =
        static_cast<const arrow::Int32Array &>(*batch->column(0));
    const auto &right =
        static_cast<const arrow::Int32Array &>(*batch->column(1));
    values.batches.push_back(batch->num_rows());
    for (int64_t i = 0; i < batch->num_rows(); ++i) {
      values.left.push_back(left.Value(i));
      values.right.push_back(right.IsNull(i) ? -1 : right.Value(i));
    }
  }
  ARROW_RETURN_NOT_OK(reader.Close());
  return values;
}

class ParquetProjectionFallbackTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    auto &budget = ailego::MemoryLimitPool::get_instance();
    ASSERT_EQ(0, budget.init(128 * kMiB));
    ASSERT_TRUE(budget.configure_process_rss_limit(1024 * kMiB));
  }
};

TEST_F(ParquetProjectionFallbackTest, TwoColumnsShareTheBudgetAcrossBatches) {
  auto bytes = MakeFile().ValueOrDie();
  ParquetFooterDirectory dir;
  ASSERT_TRUE(
      dir.open({bytes.get(), static_cast<uint64_t>(bytes->size()), BufferRead})
          .ok());
  auto measured = EstimateParquetFieldProjection(dir, dir.top_level_node(0));
  ASSERT_TRUE(measured.ok()) << measured.status().ToString();
  const auto estimate = *measured;
  dir.reset();
  auto pool = GetParquetMemoryPool();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  const auto before_open = budget.stats().used;
  {
    auto file_result = BoundedParquetFile::Open(
        std::make_shared<arrow::io::BufferReader>(bytes), pool.get());
    ASSERT_TRUE(file_result.ok()) << file_result.status().ToString();
    auto file = std::move(*file_result);
    const auto live_before =
        GetParquetProjectionHeapStats(ParquetProjectionShape::Flat)
            .live_estimated_bytes;
    const auto baseline = budget.stats().used;
    auto before = file->compact_projection_fallbacks();
    auto ample = file->open_row_group(0, {0, 1}, pool.get());
    ASSERT_TRUE(ample.ok()) << ample.status().ToString();
    auto expected = Collect(**ample);
    ASSERT_TRUE(expected.ok()) << expected.status().ToString();
    ASSERT_GT(expected->batches.size(), 1u);
    ASSERT_EQ(expected->left.size(), kRows);
    EXPECT_EQ(file->compact_projection_fallbacks(), before);
    ample->reset();

    // One field remains live while projecting its sibling. Reserving a second
    // physical descriptor would need the entire first descriptor allowance.
    const size_t headroom = estimate.peak_bytes + estimate.field_bytes +
                            estimate.descriptor_bytes * 3 / 4;
    ASSERT_GT(budget.available(), headroom);
    const size_t held = budget.available() - headroom;
    RecordProperty("projection_live_field_bytes",
                   std::to_string(estimate.field_bytes));
    RecordProperty("projection_live_descriptor_bytes",
                   std::to_string(estimate.descriptor_bytes));
    RecordProperty("projection_peak_bytes",
                   std::to_string(estimate.peak_bytes));
    RecordProperty("headroom_bytes", std::to_string(headroom));
    RecordProperty("held_bytes", std::to_string(held));
    RecordProperty("output_batches", std::to_string(expected->batches.size()));
    ASSERT_TRUE(budget.try_charge_workspace_plan(held));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(held); });
    auto tight = file->open_row_group(0, {0, 1}, pool.get());
    ASSERT_TRUE(tight.ok()) << tight.status().ToString();
    ASSERT_EQ(file->compact_projection_fallbacks(), before + 1)
        << "headroom=" << headroom << " peak=" << estimate.peak_bytes
        << " field=" << estimate.field_bytes
        << " descriptor=" << estimate.descriptor_bytes;
    auto actual = Collect(**tight);
    ASSERT_TRUE(actual.ok()) << actual.status().ToString();
    EXPECT_EQ(actual->batches, expected->batches);
    EXPECT_EQ(actual->left, expected->left);
    EXPECT_EQ(actual->right, expected->right);
    tight->reset();
    EXPECT_EQ(live_before,
              GetParquetProjectionHeapStats(ParquetProjectionShape::Flat)
                  .live_estimated_bytes);
    EXPECT_EQ(baseline + held, budget.stats().used);
  }
  EXPECT_EQ(before_open, budget.stats().used);
}

TEST_F(ParquetProjectionFallbackTest,
       RequiredFieldPrefixDistinguishesHardLimitFromContention) {
  auto bytes = MakeFile().ValueOrDie();
  const auto names = std::vector<std::string>{std::string(256 * 1024, 'a'),
                                              std::string(256 * 1024, 'b')};
  ParquetFooterDirectory dir;
  ASSERT_TRUE(
      dir.open({bytes.get(), static_cast<uint64_t>(bytes->size()), BufferRead})
          .ok());
  auto estimate =
      EstimateParquetFieldProjection(dir, dir.top_level_node(0)).ValueOrDie();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  const size_t original_cap = budget.capacity();
  const size_t available_for_fields =
      estimate.peak_bytes + estimate.field_bytes / 2;
  const size_t small_cap = original_cap - budget.native_allocation_limit() +
                           dir.live_bytes() + available_for_fields;
  dir.reset();
  auto pool = GetParquetMemoryPool();
  auto open_file = [&] {
    return BoundedParquetFile::Open(
        std::make_shared<arrow::io::BufferReader>(bytes), pool.get());
  };
  ASSERT_EQ(budget.init(small_cap), 0);
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(budget.init(original_cap), 0); });
  size_t remaining;
  {
    auto opened = open_file();
    ASSERT_TRUE(opened.ok()) << opened.status().ToString();
    auto file = std::move(*opened);
    remaining = budget.available();
    for (const auto &name : names) {
      auto one = file->project({name});
      ASSERT_TRUE(one.ok()) << one.status().ToString();
      ASSERT_EQ(1, one->schema->num_fields());
    }
    const auto stats =
        GetParquetProjectionHeapStats(ParquetProjectionShape::Flat);
    const auto fallback = file->compact_projection_fallbacks();
    const auto both = file->project(names);
    ASSERT_TRUE(IsParquetRowLimit(both.status())) << both.status().ToString();
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, ReadStatusCode(both.status()));
    const auto after =
        GetParquetProjectionHeapStats(ParquetProjectionShape::Flat);
    EXPECT_EQ(after.over_capacity_refusals, stats.over_capacity_refusals + 1);
    EXPECT_EQ(after.live_estimated_bytes, stats.live_estimated_bytes);
    auto stream = file->open_row_group(0, {0, 1}, pool.get());
    EXPECT_TRUE(IsParquetRowLimit(stream.status()))
        << stream.status().ToString();
    EXPECT_EQ(file->compact_projection_fallbacks(), fallback);
    // A recovering reader owns the turn. The directory already proves that
    // this schema cannot fit, so no projection builder or FIFO wait is needed.
    ParquetReadAdmission::Turn recovering;
    ASSERT_TRUE(recovering.acquire());
    const auto attempts =
        GetParquetProjectionHeapStats(ParquetProjectionShape::Flat).attempts;
    auto queued = file->open_row_group(0, {0, 1}, pool.get());
    EXPECT_TRUE(IsParquetRowLimit(queued.status()))
        << queued.status().ToString();
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, ReadStatusCode(queued.status()));
    EXPECT_EQ(
        attempts,
        GetParquetProjectionHeapStats(ParquetProjectionShape::Flat).attempts);
    EXPECT_EQ(remaining, budget.available());
  }
  ASSERT_EQ(budget.init(original_cap), 0);
  auto opened = open_file();
  ASSERT_TRUE(opened.ok()) << opened.status().ToString();
  auto file = std::move(*opened);
  ASSERT_GT(budget.available(), remaining);
  const size_t hold = budget.available() - remaining;
  {
    ASSERT_TRUE(budget.try_charge_workspace_plan(hold));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(hold); });
    ASSERT_EQ(budget.available(), remaining);
    const auto before =
        GetParquetProjectionHeapStats(ParquetProjectionShape::Flat);
    auto refused = file->project(names);
    EXPECT_TRUE(refused.status().IsOutOfMemory())
        << refused.status().ToString();
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, ReadStatusCode(refused.status()));
    auto after = GetParquetProjectionHeapStats(ParquetProjectionShape::Flat);
    EXPECT_EQ(before.over_capacity_refusals, after.over_capacity_refusals);
    EXPECT_EQ(before.live_estimated_bytes, after.live_estimated_bytes);
  }
  auto recovered = file->open_row_group(0, {0, 1}, pool.get());
  ASSERT_TRUE(recovered.ok()) << recovered.status().ToString();
  auto actual = Collect(**recovered);
  ASSERT_TRUE(actual.ok()) << actual.status().ToString();
  EXPECT_EQ(actual->left.size(), kRows);
  RecordProperty("absolute_cap", std::to_string(small_cap));
  RecordProperty("same_remaining_bytes", std::to_string(remaining));
}

// Reject page backing from the same interface the decoder receives. Schema
// construction still uses the ample, real native budget in this test.
class DenyBuffer : public arrow::ProxyMemoryPool {
 public:
  DenyBuffer() : arrow::ProxyMemoryPool(arrow::default_memory_pool()) {}
  arrow::Status Allocate(int64_t size, int64_t align, uint8_t **ptr) override {
    if (size >= 1024) {
      ++denials;
      return arrow::Status::OutOfMemory("Page backing refused");
    }
    return ProxyMemoryPool::Allocate(size, align, ptr);
  }
  arrow::Status Reallocate(int64_t old, int64_t size, int64_t align,
                           uint8_t **ptr) override {
    if (size >= 1024) {
      ++denials;
      return arrow::Status::OutOfMemory("Page backing refused");
    }
    return ProxyMemoryPool::Reallocate(old, size, align, ptr);
  }
  int denials = 0;
};
TEST_F(ParquetProjectionFallbackTest, RefusedDataPageKeepsItsError) {
  auto bytes = MakeFile().ValueOrDie();
  auto pool = GetParquetMemoryPool();
  auto file = BoundedParquetFile::Open(
                  std::make_shared<arrow::io::BufferReader>(bytes), pool.get())
                  .ValueOrDie();
  DenyBuffer denied;
  const auto before = file->compact_projection_fallbacks();
  auto reader = file->open_row_group(0, {0, 1}, &denied);
  ASSERT_TRUE(reader.ok()) << reader.status().ToString();
  auto first = (*reader)->Next();
  EXPECT_TRUE(first.status().IsOutOfMemory()) << first.status().ToString();
  EXPECT_FALSE(IsParquetProjectionPressure(first.status()));
  EXPECT_GT(denied.denials, 0);
  EXPECT_EQ(file->compact_projection_fallbacks(), before);
}
TEST_F(ParquetProjectionFallbackTest, CorruptPageIsNotProjectionPressure) {
  auto valid = MakeFile().ValueOrDie();
  auto physical = parquet::ParquetFileReader::Open(
      std::make_shared<arrow::io::BufferReader>(valid));
  const auto chunk = physical->metadata()->RowGroup(0)->ColumnChunk(1);
  const auto offset = chunk->data_page_offset();
  ASSERT_GT(chunk->total_compressed_size(), 32);
  auto damaged = arrow::AllocateBuffer(valid->size()).ValueOrDie();
  std::memcpy(damaged->mutable_data(), valid->data(), valid->size());
  std::memset(damaged->mutable_data() + offset, 0xff, 32);
  auto source = std::make_shared<arrow::io::BufferReader>(
      std::shared_ptr<arrow::Buffer>(std::move(damaged)));
  auto pool = GetParquetMemoryPool();
  auto file = BoundedParquetFile::Open(source, pool.get()).ValueOrDie();
  const auto before = file->compact_projection_fallbacks();
  auto reader = file->open_row_group(0, {0, 1}, pool.get());
  ASSERT_TRUE(reader.ok()) << reader.status().ToString();
  auto first = (*reader)->Next();
  EXPECT_FALSE(first.ok());
  EXPECT_FALSE(IsParquetProjectionPressure(first.status()));
  EXPECT_EQ(file->compact_projection_fallbacks(), before);
}

}  // namespace
}  // namespace zvec::detail
