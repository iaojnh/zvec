// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <filesystem>
#include <fstream>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <gtest/gtest.h>
#include <parquet/arrow/writer.h>
#include <parquet/file_reader.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/constants.h"
#include "db/common/parquet_read_mode.h"
#include "db/index/storage/bufferpool_forward_store.h"

namespace zvec {
namespace {

class ParquetForwardProjectionTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    auto &budget = ailego::MemoryLimitPool::get_instance();
    ASSERT_EQ(0, budget.init(128UL << 20));
    ASSERT_TRUE(budget.configure_process_rss_limit(1UL << 30));
  }
  void SetUp() override {
    static std::atomic<unsigned> next{0};
    path_ =
        std::string(
            ::testing::UnitTest::GetInstance()->current_test_info()->name()) +
        std::to_string(next++) + ".parquet";
  }
  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
    std::filesystem::remove(path_ + ".new", ec);
  }
  static arrow::Status Write(const std::string &path, int base) {
    arrow::Int32Builder left, right;
    for (int i = 0; i < 6; ++i) {
      ARROW_RETURN_NOT_OK(left.Append(base + i));
      ARROW_RETURN_NOT_OK(right.Append(200 + i));
    }
    ARROW_ASSIGN_OR_RAISE(auto a, left.Finish());
    ARROW_ASSIGN_OR_RAISE(auto b, right.Finish());
    const auto schema = arrow::schema({arrow::field("selected", arrow::int32()),
                                       arrow::field("other", arrow::int32())});
    const auto table = arrow::Table::Make(schema, {a, b});
    ARROW_ASSIGN_OR_RAISE(auto out, arrow::io::FileOutputStream::Open(path));
    auto props =
        parquet::WriterProperties::Builder().disable_dictionary()->build();
    ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
        *table, arrow::default_memory_pool(), out, 2, props));
    return out->Close();
  }
  std::string path_;
};

TEST_F(ParquetForwardProjectionTest,
       PointReadsKeepRepeatedFieldsRowsAndVirtualRowId) {
  ASSERT_TRUE(Write(path_, 10).ok());
  BufferPoolForwardStore store(path_);
  ASSERT_TRUE(store.open().ok());
  const std::vector<std::string> projection{"selected", LOCAL_ROW_ID,
                                            "selected"};
  const std::vector<int> rows{5, 1, 5, 3};
  auto table = store.fetch(projection, rows);
  ASSERT_NE(table, nullptr);
  ASSERT_EQ(table->schema()->field_names(), projection);
  ASSERT_EQ(table->num_rows(), static_cast<int64_t>(rows.size()));
  for (size_t i = 0; i < rows.size(); ++i) {
    for (int col : {0, 2}) {
      auto val = table->column(col)->GetScalar(i);
      ASSERT_TRUE(val.ok()) << val.status().ToString();
      EXPECT_EQ(static_cast<const arrow::Int32Scalar &>(**val).value,
                10 + rows[i]);
    }
    auto id = table->column(1)->GetScalar(i);
    ASSERT_TRUE(id.ok());
    EXPECT_EQ(static_cast<const arrow::UInt64Scalar &>(**id).value,
              static_cast<uint64_t>(rows[i]));
  }
  auto single = store.fetch({"other", "selected", "other"}, 4);
  ASSERT_NE(single, nullptr);
  for (int column : {0, 2})
    EXPECT_EQ(single->values[column].scalar_as<arrow::Int32Scalar>().value,
              204);
}

TEST_F(ParquetForwardProjectionTest, ScanOpenedBeforeReplaceReadsOriginal) {
  ASSERT_TRUE(Write(path_, 10).ok());
  ASSERT_TRUE(Write(path_ + ".new", 40).ok());
  BufferPoolForwardStore old(path_);
  ASSERT_TRUE(old.open().ok());
  auto reader = old.scan({"selected"});
  ASSERT_NE(reader, nullptr);
  std::error_code ec;
  std::filesystem::rename(path_ + ".new", path_, ec);
#if defined(_WIN32)
  if (ec == std::errc::permission_denied)
    GTEST_SKIP() << "Replacing a live file requires delete-sharing support";
#endif
  ASSERT_FALSE(ec) << ec.message();
  BufferPoolForwardStore fresh(path_);
  ASSERT_TRUE(fresh.open().ok());
  auto row = fresh.fetch({"selected"}, 0);
  ASSERT_NE(row, nullptr);
  EXPECT_EQ(row->values[0].scalar_as<arrow::Int32Scalar>().value, 40);
  int next = 10;
  for (;;) {
    auto batch = reader->Next();
    ASSERT_TRUE(batch.ok()) << batch.status().ToString();
    if (!*batch) break;
    const auto &column =
        static_cast<const arrow::Int32Array &>(*(*batch)->column(0));
    for (int64_t i = 0; i < column.length(); ++i)
      EXPECT_EQ(column.Value(i), next++);
  }
  EXPECT_EQ(next, 16);
}

TEST_F(ParquetForwardProjectionTest, NarrowScanSkipsCorruptSiblingPage) {
  ASSERT_TRUE(Write(path_, 10).ok());
  auto source = parquet::ParquetFileReader::OpenFile(path_, false);
  auto bad = source->metadata()->RowGroup(0)->ColumnChunk(1);
  const auto offset = bad->data_page_offset();
  const auto length = bad->total_compressed_size();
  ASSERT_GT(length, 0);
  source.reset();
  std::fstream write(path_, std::ios::binary | std::ios::out | std::ios::in);
  ASSERT_TRUE(write.is_open());
  write.seekp(offset);
  const std::string damage(static_cast<size_t>(length),
                           static_cast<char>(0xff));
  write.write(damage.data(), damage.size());
  ASSERT_TRUE(write.good());
  write.close();
  BufferPoolForwardStore store(path_);
  ASSERT_TRUE(store.open().ok());
  auto scan = store.scan({"selected"});
  ASSERT_NE(scan, nullptr);
  auto table = scan->ToTable();
  ASSERT_TRUE(table.ok()) << table.status().ToString();
  ASSERT_EQ((*table)->num_rows(), 6);
  for (int i = 0; i < 6; ++i) {
    auto value = (*table)->column(0)->GetScalar(i);
    ASSERT_TRUE(value.ok());
    EXPECT_EQ(static_cast<const arrow::Int32Scalar &>(**value).value, 10 + i);
  }
  auto bad_scan = store.scan({"other"});
  ASSERT_NE(bad_scan, nullptr);
  EXPECT_FALSE(bad_scan->Next().ok());
}

TEST_F(ParquetForwardProjectionTest, UnusedUnsupportedSchemaElementStaysLazy) {
  ASSERT_TRUE(Write(path_, 10).ok());
  // The two fields are plain INT32 leaves. Insert an unknown converted_type
  // into only the second SchemaElement, preserving all physical page offsets.
  std::ifstream input(path_, std::ios::binary);
  std::string contents((std::istreambuf_iterator<char>(input)), {});
  input.close();
  ASSERT_GT(contents.size(), 12u);
  const size_t trailer = contents.size() - 8;
  uint32_t length = 0;
  for (int i = 0; i < 4; ++i)
    length |= uint32_t(static_cast<uint8_t>(contents[trailer + i])) << (8 * i);
  ASSERT_LE(length, trailer - 4);
  const std::string name("\x18\x05other\0", 8);
  const auto pos = contents.find(name, trailer - length);
  ASSERT_NE(pos, std::string::npos);
  ASSERT_LT(pos, trailer);
  contents.insert(pos + name.size() - 1, "\x25\x7c", 2);
  length += 2;
  for (int i = 0; i < 4; ++i)
    contents[trailer + 2 + i] = static_cast<char>(length >> (8 * i));
  std::ofstream output(path_, std::ios::binary | std::ios::trunc);
  output.write(contents.data(), contents.size());
  ASSERT_TRUE(output.good());
  output.close();
  auto mode = detail::GetParquetReadMode();
  ASSERT_TRUE(mode.ok());
  if (*mode == detail::ParquetReadMode::kLegacy)
    GTEST_SKIP() << "The legacy Arrow reader resolves the full file schema";
  BufferPoolForwardStore store(path_);
  const auto status = store.open();
  ASSERT_TRUE(status.ok()) << status.message();
  auto reader = store.scan({"selected"});
  ASSERT_NE(reader, nullptr);
  auto table = reader->ToTable();
  ASSERT_TRUE(table.ok()) << table.status().ToString();
  ASSERT_EQ((*table)->num_rows(), 6);
  EXPECT_EQ((*table)->column(0)->GetScalar(5).ValueOrDie()->ToString(), "15");
  EXPECT_EQ(store.scan({"other"}), nullptr);
  EXPECT_EQ(store.physic_schema(), nullptr);
}

}  // namespace
}  // namespace zvec
