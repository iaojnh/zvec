// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <arrow/array.h>
#include <arrow/extension/json.h>
#include <arrow/extension/uuid.h>
#include <arrow/io/api.h>
#include <arrow/ipc/writer.h>
#include <arrow/table.h>
#include <arrow/util/base64.h>
#include <arrow/util/key_value_metadata.h>
#include <gtest/gtest.h>
#include <parquet/arrow/reader.h>
#include <parquet/column_writer.h>
#include <parquet/file_writer.h>
#include <parquet/schema.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/index/storage/bounded_parquet_file.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::detail {
namespace {

using parquet::LogicalType;
using parquet::Repetition;
using parquet::Type;
using parquet::schema::GroupNode;
using parquet::schema::PrimitiveNode;

arrow::Result<std::shared_ptr<arrow::Buffer>> WriteOverlayFixture() {
  const auto required = Repetition::REQUIRED;
  const auto optional = Repetition::OPTIONAL;
  const auto fields = arrow::field(
      "logical",
      arrow::struct_({
          arrow::field("large_text", arrow::large_utf8()),
          arrow::field("text_view", arrow::utf8_view()),
          arrow::field("large_bytes", arrow::large_binary()),
          arrow::field("bytes_view", arrow::binary_view()),
          arrow::field("time", arrow::timestamp(arrow::TimeUnit::MICRO,
                                                "Asia/Shanghai")),
          arrow::field("elapsed", arrow::duration(arrow::TimeUnit::NANO)),
          arrow::field(
              "amount", arrow::decimal256(10, 3), true,
              arrow::key_value_metadata({"unit", "large_field_metadata"},
                                        {"yuan", std::string(64 * 1024, 'p')})),
          arrow::field("document", arrow::extension::json(arrow::large_utf8())),
          arrow::field("identifier", arrow::extension::uuid()),
      }),
      false);
  const auto origin =
      arrow::schema({fields, arrow::field("unrelated", arrow::int32(), false)},
                    arrow::key_value_metadata({"source"}, {"embedded"}));
  ARROW_ASSIGN_OR_RAISE(auto ipc, arrow::ipc::SerializeSchema(*origin));

  auto physical = std::static_pointer_cast<GroupNode>(GroupNode::Make(
      "schema", required,
      {GroupNode::Make(
           "logical", required,
           {PrimitiveNode::Make("large_text", optional, LogicalType::String(),
                                Type::BYTE_ARRAY),
            PrimitiveNode::Make("text_view", optional, LogicalType::String(),
                                Type::BYTE_ARRAY),
            PrimitiveNode::Make("large_bytes", optional, Type::BYTE_ARRAY),
            PrimitiveNode::Make("bytes_view", optional, Type::BYTE_ARRAY),
            // Arrow writes this converted annotation with no logical type.
            PrimitiveNode::Make("time", optional, Type::INT64,
                                parquet::ConvertedType::TIMESTAMP_MICROS),
            PrimitiveNode::Make("elapsed", optional, Type::INT64),
            PrimitiveNode::Make("amount", optional, LogicalType::Decimal(9, 2),
                                Type::INT32),
            PrimitiveNode::Make("document", optional, LogicalType::JSON(),
                                Type::BYTE_ARRAY),
            PrimitiveNode::Make("identifier", optional, LogicalType::UUID(),
                                Type::FIXED_LEN_BYTE_ARRAY, 16)}),
       PrimitiveNode::Make("unrelated", required, Type::INT32)}));
  const auto metadata = arrow::key_value_metadata(
      {"source", "ARROW:schema"},
      {"footer", arrow::util::base64_encode(ipc->ToString())});
  ARROW_ASSIGN_OR_RAISE(auto out, arrow::io::BufferOutputStream::Create());
  auto writer = parquet::ParquetFileWriter::Open(
      out, physical, parquet::default_writer_properties(), metadata);

  const int16_t optional_defs[] = {1, 0, 1};
  for (int32_t i = 0; i < 2; ++i) {
    auto *group = writer->AppendRowGroup();
    const auto bytes = [&](std::string_view first, std::string_view last) {
      const parquet::ByteArray values[] = {
          {static_cast<uint32_t>(first.size()),
           reinterpret_cast<const uint8_t *>(first.data())},
          {static_cast<uint32_t>(last.size()),
           reinterpret_cast<const uint8_t *>(last.data())}};
      static_cast<parquet::ByteArrayWriter *>(group->NextColumn())
          ->WriteBatch(3, optional_defs, nullptr, values);
    };
    bytes("short", "long enough to use external storage");
    bytes("inline", "this is a non-inline UTF-8 view");
    bytes(std::string_view("\0\1\2", 3),
          "long binary value for a widening cast");
    bytes("small", std::string_view("binary-view-with-nul\0", 21));
    const int64_t times[] = {1700000000123456 + i, -1000000 + i};
    static_cast<parquet::Int64Writer *>(group->NextColumn())
        ->WriteBatch(3, optional_defs, nullptr, times);
    const int64_t elapsed[] = {-1250 - i, 90 + i};
    static_cast<parquet::Int64Writer *>(group->NextColumn())
        ->WriteBatch(3, optional_defs, nullptr, elapsed);
    const int32_t amounts[] = {-9234 - i, 11427 + i};
    static_cast<parquet::Int32Writer *>(group->NextColumn())
        ->WriteBatch(3, optional_defs, nullptr, amounts);
    bytes("{}", "{\"record\":12345,\"value\":null}");
    const std::array<uint8_t, 16> id1{0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<uint8_t, 16> id2{15, 14, 13, 12, 11, 10, 9, 8};
    const parquet::FixedLenByteArray ids[] = {
        parquet::FixedLenByteArray(id1.data()),
        parquet::FixedLenByteArray(id2.data())};
    static_cast<parquet::FixedLenByteArrayWriter *>(group->NextColumn())
        ->WriteBatch(3, optional_defs, nullptr, ids);
    const int32_t unrelated[] = {0, 3, 5};
    static_cast<parquet::Int32Writer *>(group->NextColumn())
        ->WriteBatch(3, nullptr, nullptr, unrelated);
    group->Close();
  }
  writer->Close();
  return out->Finish();
}

class ParquetProjectedScalarTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64UL << 20));
  }
};

TEST_F(ParquetProjectedScalarTest, RestoresEmbeddedTypesAndValuesInRealGroups) {
  auto buffer = WriteOverlayFixture();
  ASSERT_TRUE(buffer.ok()) << buffer.status();
  auto legacy = parquet::arrow::OpenFile(
      std::make_shared<arrow::io::BufferReader>(*buffer),
      arrow::default_memory_pool());
  ASSERT_TRUE(legacy.ok()) << legacy.status();
  const auto &timestamp = (*legacy)
                              ->parquet_reader()
                              ->metadata()
                              ->schema()
                              ->Column(4)
                              ->logical_type();
  ASSERT_TRUE(timestamp->is_timestamp());
  EXPECT_TRUE(static_cast<const parquet::TimestampLogicalType &>(*timestamp)
                  .is_from_converted_type());
  std::shared_ptr<arrow::Schema> legacy_schema;
  const auto legacy_status = (*legacy)->GetSchema(&legacy_schema);
  ASSERT_TRUE(legacy_status.ok()) << legacy_status;

  auto *pool = GetParquetQueryMemoryPool().get();
  auto bounded = BoundedParquetFile::Open(
      std::make_shared<arrow::io::BufferReader>(*buffer), pool);
  ASSERT_TRUE(bounded.ok()) << bounded.status();
  auto schema = (*bounded)->schema();
  ASSERT_TRUE(schema.ok()) << schema.status();
  EXPECT_TRUE((*schema)->Equals(*legacy_schema, true));
  const auto origin = (*schema)->metadata()->Get("source");
  ASSERT_TRUE(origin.ok()) << origin.status();
  EXPECT_EQ(*origin, "embedded");

  auto projection = (*bounded)->project({"logical"});
  ASSERT_TRUE(projection.ok()) << projection.status();
  const auto footer = projection->schema->metadata()->Get("source");
  ASSERT_TRUE(footer.ok()) << footer.status();
  EXPECT_EQ(*footer, "footer");
  ASSERT_EQ(2, (*bounded)->num_row_groups());
  for (int group = 0; group < (*bounded)->num_row_groups(); ++group) {
    SCOPED_TRACE(group);
    auto oracle = (*legacy)->GetRecordBatchReader(
        std::vector<int>{group}, std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8});
    ASSERT_TRUE(oracle.ok()) << oracle.status();
    auto reader = (*bounded)->open_row_group(group, projection->columns, pool);
    ASSERT_TRUE(reader.ok()) << reader.status();
    ASSERT_TRUE((*reader)->schema()->Equals(*(*oracle)->schema(), true));
    auto actual = (*reader)->Next();
    ASSERT_TRUE(actual.ok()) << actual.status();
    auto expected = (*oracle)->Next();
    ASSERT_TRUE(expected.ok()) << expected.status();
    ASSERT_NE(*actual, nullptr);
    ASSERT_NE(*expected, nullptr);
    const auto valid = (*actual)->ValidateFull();
    ASSERT_TRUE(valid.ok()) << valid;
    ASSERT_EQ((*actual)->num_rows(), (*expected)->num_rows());
    EXPECT_TRUE((*actual)->column(0)->Equals(*(*expected)->column(0)))
        << "actual " << (*actual)->column(0)->ToString() << "\nexpected "
        << (*expected)->column(0)->ToString();
  }
}

}  // namespace
}  // namespace zvec::detail
