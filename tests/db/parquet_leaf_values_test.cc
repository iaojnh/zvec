// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstring>
#include <optional>
#include <arrow/api.h>
#include <arrow/extension/json.h>
#include <arrow/extension/uuid.h>
#include <arrow/io/api.h>
#include <gtest/gtest.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <parquet/column_writer.h>
#include <parquet/file_writer.h>
#include "db/index/storage/bounded_parquet_file.h"
#include "db/index/storage/parquet_column_decode.h"

namespace zvec::detail {
namespace {

using parquet::LogicalType;
using parquet::Repetition;
using parquet::Type;
using parquet::schema::PrimitiveNode;
struct LogicalFile {
  std::shared_ptr<arrow::io::BufferReader> file;
  std::shared_ptr<parquet::FileMetaData> metadata;

  arrow::Result<std::unique_ptr<ParquetColumnDecoder>> open(
      int column, const std::shared_ptr<arrow::Field> &field,
      arrow::MemoryPool *pool) const {
    const auto chunk = metadata->RowGroup(0)->ColumnChunk(column);
    const auto first = chunk->has_dictionary_page()
                           ? chunk->dictionary_page_offset()
                           : chunk->data_page_offset();
    return ParquetColumnDecoder::Open(
        file, field, *metadata->schema()->Column(column),
        {first, chunk->total_compressed_size(), chunk->num_values(),
         chunk->compression()},
        4, pool, pool);
  }
};

// Construct the physical encodings explicitly, including BYTE_ARRAY DECIMAL,
// which Arrow's high-level writer does not select.
LogicalFile EncodeLogical(bool corrupt_decimal = false,
                          std::optional<std::string> encoded_decimal = {}) {
  auto schema = parquet::schema::GroupNode::Make(
      "s", Repetition::REQUIRED,
      {PrimitiveNode::Make("d32", Repetition::OPTIONAL,
                           LogicalType::Decimal(6, 2), Type::INT32),
       PrimitiveNode::Make("d64", Repetition::OPTIONAL,
                           LogicalType::Decimal(15, 4), Type::INT64),
       PrimitiveNode::Make("dbytes", Repetition::OPTIONAL,
                           LogicalType::Decimal(21, 3), Type::BYTE_ARRAY),
       PrimitiveNode::Make("dfixed", Repetition::OPTIONAL,
                           LogicalType::Decimal(50, 6),
                           Type::FIXED_LEN_BYTE_ARRAY, 24),
       PrimitiveNode::Make("uuid", Repetition::OPTIONAL, LogicalType::UUID(),
                           Type::FIXED_LEN_BYTE_ARRAY, 16),
       PrimitiveNode::Make("json", Repetition::OPTIONAL, LogicalType::JSON(),
                           Type::BYTE_ARRAY),
       PrimitiveNode::Make("bson", Repetition::OPTIONAL, LogicalType::BSON(),
                           Type::BYTE_ARRAY)});
  auto out = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer = parquet::ParquetFileWriter::Open(
      out, std::static_pointer_cast<parquet::schema::GroupNode>(schema));
  auto group = writer->AppendRowGroup();
  const int16_t defs[] = {1, 0, 1, 1};
  auto write = [&](auto *values, auto *column) {
    EXPECT_EQ(column->WriteBatch(4, defs, nullptr, values), 3);
    column->Close();
  };
  int32_t small[] = {-129, 128, corrupt_decimal ? 1000000 : 999999};
  write(small, static_cast<parquet::Int32Writer *>(group->NextColumn()));
  int64_t wide[] = {-12345678912345LL, 128, 0};
  write(wide, static_cast<parquet::Int64Writer *>(group->NextColumn()));
  std::array<std::string, 3> values = {std::string("\x80", 1),
                                       std::string("\x00\x80", 2),
                                       std::string("\xff\x7f", 2)};
  if (encoded_decimal) values[0] = std::move(*encoded_decimal);
  parquet::ByteArray binary[3];
  auto write_binary = [&] {
    for (size_t i = 0; i < values.size(); ++i)
      binary[i] = parquet::ByteArray(values[i]);
    write(binary, static_cast<parquet::ByteArrayWriter *>(group->NextColumn()));
  };
  write_binary();
  std::array<std::array<uint8_t, 24>, 3> fixed{};
  fixed[0].fill(0xff);
  fixed[0].back() = 0x80;
  fixed[1][3] = 1;  // 2^160 requires more than Decimal128.
  fixed[2].back() = 1;
  parquet::FixedLenByteArray fixed_values[3];
  for (size_t i = 0; i < fixed.size(); ++i)
    fixed_values[i].ptr = fixed[i].data();
  write(fixed_values,
        static_cast<parquet::FixedLenByteArrayWriter *>(group->NextColumn()));
  std::array<std::array<uint8_t, 16>, 3> uuid{};
  for (size_t i = 0; i < uuid.size(); ++i) {
    for (size_t j = 0; j < uuid[i].size(); ++j)
      uuid[i][j] = static_cast<uint8_t>(i * 100 + j);
    fixed_values[i].ptr = uuid[i].data();
  }
  write(fixed_values,
        static_cast<parquet::FixedLenByteArrayWriter *>(group->NextColumn()));
  values = {R"({"count":1})", "[]", R"("文字")"};
  write_binary();
  values = {std::string("\x05\0\0\0\0", 5),
            std::string("\x09\0\0\0\x08x\0\1\0", 9),
            std::string("\x05\0\0\0\0", 5)};
  write_binary();
  group->Close();
  writer->Close();
  return {std::make_shared<arrow::io::BufferReader>(out->Finish().ValueOrDie()),
          writer->metadata()};
}

TEST(ParquetLeafValues, DecimalAndCanonicalLogicalTypesMatchArrowReader) {
  auto data = EncodeLogical();
  for (bool extensions : {false, true}) {
    parquet::ArrowReaderProperties props;
    props.set_arrow_extensions_enabled(extensions);
    parquet::arrow::FileReaderBuilder oracle;
    ASSERT_TRUE(oracle.Open(data.file).ok());
    oracle.properties(props);
    auto reference = oracle.Build().ValueOrDie();
    std::shared_ptr<arrow::Table> table;
    ASSERT_TRUE(reference->ReadTable(&table).ok());
    ASSERT_EQ(table->column(3)->type()->id(), arrow::Type::DECIMAL256);
    ASSERT_EQ(
        table->column(4)->type()->id(),
        extensions ? arrow::Type::EXTENSION : arrow::Type::FIXED_SIZE_BINARY);
    ASSERT_EQ(table->column(5)->type()->id(),
              extensions ? arrow::Type::EXTENSION : arrow::Type::STRING);
    ASSERT_EQ(table->column(6)->type()->id(), arrow::Type::BINARY);
    if (extensions) {
      EXPECT_TRUE(table->column(4)->type()->Equals(*arrow::extension::uuid()));
      EXPECT_TRUE(table->column(5)->type()->Equals(*arrow::extension::json()));
    }
    arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
    for (int i = 0; i < table->num_columns(); ++i) {
      SCOPED_TRACE(table->field(i)->ToString());
      auto decoder = data.open(i, table->field(i), &pool).ValueOrDie();
      auto &expected = *table->column(i)->chunk(0);
      for (int64_t row = 0; row < 4;) {
        auto got = decoder->next_rows(row == 0 ? 1 : 3);
        ASSERT_TRUE(got.ok()) << got.status();
        ASSERT_TRUE(*got);
        ASSERT_TRUE((*got)->ValidateFull().ok());
        EXPECT_TRUE((*got)->Equals(*expected.Slice(row, (*got)->length())));
        row += (*got)->length();
      }
      EXPECT_FALSE(decoder->next_rows(1).ValueOrDie());
    }
    EXPECT_EQ(pool.bytes_allocated(), 0);
  }
  auto *pool = arrow::default_memory_pool();
  EXPECT_TRUE(data.open(2, arrow::field("d", arrow::decimal128(21, 2)), pool)
                  .status()
                  .IsInvalid());
}
void CompareProjection(const LogicalFile &file,
                       const std::vector<std::string> &columns) {
  auto *pool = arrow::default_memory_pool();
  auto legacy = parquet::arrow::OpenFile(file.file, pool).ValueOrDie();
  std::shared_ptr<arrow::Table> expected;
  ASSERT_TRUE(legacy->ReadTable(&expected).ok());
  auto bounded = BoundedParquetFile::Open(file.file, pool);
  ASSERT_TRUE(bounded.ok()) << bounded.status();
  auto projection = (*bounded)->project(columns);
  ASSERT_TRUE(projection.ok()) << projection.status();
  ASSERT_EQ(projection->columns.size(), columns.size());
  auto reader = (*bounded)->open_row_group(0, projection->columns, pool);
  ASSERT_TRUE(reader.ok()) << reader.status();
  int64_t pos = 0;
  for (;;) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = (*reader)->ReadNext(&batch);
    ASSERT_TRUE(status.ok()) << status;
    if (!batch) break;
    ASSERT_TRUE(batch->ValidateFull().ok());
    ASSERT_EQ(static_cast<size_t>(batch->num_columns()), columns.size());
    for (const auto &name : columns)
      ASSERT_GE(batch->schema()->GetFieldIndex(name), 0) << name;
    for (int i = 0; i < batch->num_columns(); ++i) {
      auto field = batch->schema()->field(i);
      auto ref = expected->GetColumnByName(field->name());
      ASSERT_TRUE(ref);
      ASSERT_TRUE(field->type()->Equals(*ref->type())) << field->ToString();
      ASSERT_TRUE(batch->column(i)->Equals(
          *ref->chunk(0)->Slice(pos, batch->num_rows())))
          << field->ToString();
    }
    pos += batch->num_rows();
  }
  EXPECT_EQ(pos, expected->num_rows());
}

TEST(ParquetLeafValues,
     BoundedFileProjectionMatchesLegacyWithAndWithoutEmbeddedExtensions) {
  auto plain = EncodeLogical();
  CompareProjection(plain,
                    {"bson", "dfixed", "uuid", "json", "d32", "dbytes", "d64"});
  auto uuid = arrow::extension::uuid(), json = arrow::extension::json();
  arrow::FixedSizeBinaryBuilder ids(arrow::fixed_size_binary(16));
  arrow::StringBuilder docs;
  std::array<uint8_t, 16> bytes{};
  ASSERT_TRUE(ids.Append(bytes.data()).ok());
  ASSERT_TRUE(docs.Append("{\"p\":7}").ok());
  ASSERT_TRUE(ids.AppendNull().ok());
  ASSERT_TRUE(docs.AppendNull().ok());
  bytes[15] = 0xff;
  ASSERT_TRUE(ids.Append(bytes.data()).ok());
  ASSERT_TRUE(docs.Append("[]").ok());
  auto schema =
      arrow::schema({arrow::field("id", uuid), arrow::field("doc", json)});
  auto table = arrow::Table::Make(
      schema,
      {arrow::ExtensionType::WrapArray(uuid, ids.Finish().ValueOrDie()),
       arrow::ExtensionType::WrapArray(json, docs.Finish().ValueOrDie())});
  auto out = arrow::io::BufferOutputStream::Create().ValueOrDie();
  parquet::ArrowWriterProperties::Builder props;
  props.store_schema();
  auto writer = parquet::arrow::FileWriter::Open(
                    *schema, arrow::default_memory_pool(), out,
                    parquet::default_writer_properties(), props.build())
                    .ValueOrDie();
  ASSERT_TRUE(writer->WriteTable(*table).ok());
  ASSERT_TRUE(writer->Close().ok());
  auto buffer =
      std::make_shared<arrow::io::BufferReader>(out->Finish().ValueOrDie());
  CompareProjection({buffer, writer->metadata()}, {"doc", "id"});
}

TEST(ParquetLeafValues, RejectsOutOfPrecisionDecimalAndCustomExtension) {
  auto file = EncodeLogical(true);
  auto *pool = arrow::default_memory_pool();
  auto decimal = arrow::field("d", arrow::decimal128(6, 2));
  auto reader = file.open(0, decimal, pool).ValueOrDie();
  ASSERT_TRUE(reader->next_rows(3).ok());
  EXPECT_TRUE(reader->next_rows(1).status().IsInvalid());
  for (const std::string &invalid : {std::string(), std::string(17, '\xff')}) {
    auto bad = EncodeLogical(false, invalid);
    auto source = bad.open(2, arrow::field("d", arrow::decimal128(21, 3)), pool)
                      .ValueOrDie();
    EXPECT_TRUE(source->next_rows(1).status().IsInvalid());
  }
  EXPECT_TRUE(file.open(6, arrow::field("bson", arrow::utf8()), pool)
                  .status()
                  .IsInvalid());
  EXPECT_TRUE(file.open(5, arrow::field("json", arrow::binary()), pool)
                  .status()
                  .IsInvalid());
  EXPECT_TRUE(file.open(2, arrow::field("decimal", arrow::binary()), pool)
                  .status()
                  .IsInvalid());
  class VendorType final : public arrow::extension::UuidType {
   public:
    std::string extension_name() const override {
      return "vendor.uuid";
    }
  };
  auto extension = std::make_shared<VendorType>();
  auto result = file.open(6, arrow::field("custom", extension), pool);
  EXPECT_TRUE(result.status().IsNotImplemented());
}
}  // namespace
}  // namespace zvec::detail
