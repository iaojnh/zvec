// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/storage/parquet_footer_directory.h"
#include <cstring>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <gtest/gtest.h>
#include <parquet/arrow/writer.h>
#include "db/index/storage/bounded_parquet_file.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::detail {
namespace {
arrow::Result<std::shared_ptr<arrow::Buffer>> EncodeDirectoryFixture() {
  arrow::Int32Builder builder;
  for (int i = 0; i < 64; ++i) ARROW_RETURN_NOT_OK(builder.Append(i));
  ARROW_ASSIGN_OR_RAISE(auto values, builder.Finish());
  arrow::FieldVector fields;
  arrow::ArrayVector columns;
  for (int i = 0; i < 16; ++i) {
    fields.push_back(
        arrow::field("column" + std::to_string(i), values->type()));
    columns.push_back(values);
  }
  ARROW_ASSIGN_OR_RAISE(auto output, arrow::io::BufferOutputStream::Create());
  ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
      *arrow::Table::Make(arrow::schema(std::move(fields)), columns),
      arrow::default_memory_pool(), output, 4));
  return output->Finish();
}

struct FooterInput {
  const arrow::Buffer &data;
  size_t reads = 0;
  size_t fail_at = 0;

  ParquetFooterDirectory::Input input() {
    return {this, static_cast<uint64_t>(data.size()), Read};
  }
  static bool Read(void *opaque, uint64_t offset, void *out, size_t bytes) {
    auto &self = *static_cast<FooterInput *>(opaque);
    const auto size = static_cast<uint64_t>(self.data.size());
    if (++self.reads == self.fail_at || offset > size || bytes > size - offset)
      return false;
    std::memcpy(out, self.data.data() + offset, bytes);
    return true;
  }
};

TEST(ParquetFooterDirectoryTest, ReconcilesEstimateAtExactBackingLimit) {
  auto encoded = EncodeDirectoryFixture();
  ASSERT_TRUE(encoded.ok()) << encoded.status();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(32UL << 20));
  auto baseline = budget.stats().used;
  FooterInput input{**encoded};
  ParquetFooterDirectory directory;
  ASSERT_TRUE(directory.open(input.input()).ok());
  EXPECT_EQ(16, directory.num_groups());
  EXPECT_EQ(16, directory.num_columns());
  EXPECT_EQ(64, directory.num_rows());
  EXPECT_EQ(60, directory.group(15).first_row);
  const size_t peak = directory.peak_bytes();
  EXPECT_GT(peak, directory.live_bytes());
  EXPECT_EQ(baseline + directory.live_bytes(), budget.stats().used);
  directory.reset();
  EXPECT_EQ(baseline, budget.stats().used);

  for (auto estimate : {size_t{0}, SIZE_MAX}) {
    EXPECT_TRUE(directory.open(input.input(), peak, estimate).ok());
    EXPECT_EQ(peak, directory.peak_bytes());
    EXPECT_EQ(ParquetFooterDirectory::Code::too_large,
              directory.open(input.input(), peak - 1, estimate).code);
    EXPECT_EQ(0U, directory.live_bytes());
    EXPECT_EQ(baseline, budget.stats().used);
  }
}

TEST(ParquetFooterDirectoryTest, FailedReadsRefundPartiallyBuiltDirectory) {
  auto encoded = EncodeDirectoryFixture();
  ASSERT_TRUE(encoded.ok()) << encoded.status();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(32UL << 20));
  const auto baseline = budget.stats().used;
  FooterInput input{**encoded};
  ParquetFooterDirectory directory;
  ASSERT_TRUE(directory.open(input.input()).ok());
  const auto reads = input.reads;
  for (auto failure : {size_t{1}, size_t{2}, reads / 2, reads}) {
    input.reads = 0;
    input.fail_at = failure;
    EXPECT_EQ(ParquetFooterDirectory::Code::io,
              directory.open(input.input()).code);
    EXPECT_EQ(0U, directory.live_bytes());
    EXPECT_EQ(baseline, budget.stats().used);
    input.fail_at = 0;
    ASSERT_TRUE(directory.open(input.input()).ok());
  }
  directory.reset();
  EXPECT_EQ(baseline, budget.stats().used);
}

TEST(ParquetFooterDirectoryTest, FinalBatchOutlivesFileAndDecoder) {
  auto encoded = EncodeDirectoryFixture();
  ASSERT_TRUE(encoded.ok()) << encoded.status();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(32UL << 20));
  const auto baseline = budget.stats().used;
  auto pool = GetParquetMemoryPool();
  auto opened = BoundedParquetFile::Open(
      std::make_shared<arrow::io::BufferReader>(*encoded), pool.get());
  ASSERT_TRUE(opened.ok()) << opened.status();
  auto file = std::move(*opened);
  std::weak_ptr<BoundedParquetFile> weak = file;
  auto stream = file->open_row_group(0, {0}, pool.get());
  ASSERT_TRUE(stream.ok()) << stream.status();
  file.reset();
  ASSERT_FALSE(weak.expired());
  auto batch = (*stream)->Next();
  ASSERT_TRUE(batch.ok()) << batch.status();
  ASSERT_NE(nullptr, *batch);
  EXPECT_TRUE(weak.expired());
  ASSERT_NE(nullptr, (*stream)->schema());
  stream->reset();
  auto &values = static_cast<const arrow::Int32Array &>(*(*batch)->column(0));
  ASSERT_EQ(4, values.length());
  EXPECT_EQ(3, values.Value(3));
  batch->reset();
  EXPECT_EQ(baseline, budget.stats().used);
}
}  // namespace
}  // namespace zvec::detail
