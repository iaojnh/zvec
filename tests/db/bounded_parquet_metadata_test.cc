// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <string>
#include <vector>
#include <arrow/array.h>
#include <arrow/buffer.h>
#include <arrow/extension/bool8.h>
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

using Metadata = std::shared_ptr<const arrow::KeyValueMetadata>;
constexpr char kEmbeddedSchema[] = "ARROW:schema";

enum class AdditionalField { kNone, kNestedText, kSmallInt };

arrow::Result<std::shared_ptr<arrow::Buffer>> WriteParquet(
    Metadata metadata, AdditionalField extra = AdditionalField::kNone,
    int row_groups = 1) {
  ARROW_ASSIGN_OR_RAISE(auto out, arrow::io::BufferOutputStream::Create());
  using parquet::Repetition;
  using parquet::Type;
  using parquet::schema::GroupNode;
  using parquet::schema::PrimitiveNode;
  parquet::schema::NodeVector fields{
      PrimitiveNode::Make("value", Repetition::REQUIRED, Type::INT32)};
  if (extra == AdditionalField::kNestedText) {
    fields.push_back(
        GroupNode::Make("other", Repetition::REQUIRED,
                        {PrimitiveNode::Make("word", Repetition::REQUIRED,
                                             parquet::LogicalType::String(),
                                             Type::BYTE_ARRAY)}));
  }
  if (extra == AdditionalField::kSmallInt) {
    fields.push_back(PrimitiveNode::Make("other", Repetition::REQUIRED,
                                         parquet::LogicalType::Int(8, true),
                                         Type::INT32));
  }
  const auto physical = std::static_pointer_cast<GroupNode>(
      GroupNode::Make("schema", Repetition::REQUIRED, fields));
  auto writer = parquet::ParquetFileWriter::Open(
      out, physical, parquet::default_writer_properties(), std::move(metadata));
  for (int i = 0; i < row_groups; ++i) {
    auto *group = writer->AppendRowGroup();
    auto *column = static_cast<parquet::Int32Writer *>(group->NextColumn());
    const int32_t values[] = {7, 11, 13};
    column->WriteBatch(3, nullptr, nullptr, values);
    if (extra == AdditionalField::kNestedText) {
      auto *words =
          static_cast<parquet::ByteArrayWriter *>(group->NextColumn());
      const auto *bytes = reinterpret_cast<const uint8_t *>("aba");
      const parquet::ByteArray text[] = {
          {1, bytes}, {1, bytes + 1}, {1, bytes + 2}};
      words->WriteBatch(3, nullptr, nullptr, text);
    }
    if (extra == AdditionalField::kSmallInt) {
      auto *integers = static_cast<parquet::Int32Writer *>(group->NextColumn());
      const int32_t flags[] = {0, 1, 0};
      integers->WriteBatch(3, nullptr, nullptr, flags);
    }
    group->Close();
  }
  writer->Close();
  return out->Finish();
}

arrow::Result<std::string> EmbeddedSchema(bool matching) {
  auto label = arrow::key_value_metadata({"origin-field"}, {"preserved"});
  arrow::FieldVector fields{
      arrow::field("value", arrow::int32(), false, label)};
  if (!matching) fields.push_back(arrow::field("extra", arrow::utf8()));
  auto metadata = arrow::key_value_metadata({"owner", "ipc-only"},
                                            {"origin", "origin schema"});
  auto schema = arrow::schema(std::move(fields), std::move(metadata));
  ARROW_ASSIGN_OR_RAISE(auto message, arrow::ipc::SerializeSchema(*schema));
  return arrow::util::base64_encode(message->ToString());
}

void CheckMetadata(const Metadata &metadata, const Metadata &expected) {
  ASSERT_EQ(static_cast<bool>(metadata), static_cast<bool>(expected));
  if (!expected) return;
  EXPECT_EQ(metadata->keys(), expected->keys());
  EXPECT_EQ(metadata->values(), expected->values());
}

class BoundedParquetMetadataTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64UL << 20));
  }

  void check_schemas(const Metadata &input_metadata, const Metadata &full,
                     const Metadata &projected, bool restored_field) {
    auto buffer = WriteParquet(input_metadata);
    ASSERT_TRUE(buffer.ok()) << buffer.status();
    auto legacy = parquet::arrow::OpenFile(
        std::make_shared<arrow::io::BufferReader>(*buffer),
        arrow::default_memory_pool());
    ASSERT_TRUE(legacy.ok()) << legacy.status();
    std::shared_ptr<arrow::Schema> legacy_full;
    auto status = (*legacy)->GetSchema(&legacy_full);
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_NO_FATAL_FAILURE(CheckMetadata(legacy_full->metadata(), full));
    auto legacy_stream = (*legacy)->GetRecordBatchReader(std::vector<int>{0},
                                                         std::vector<int>{0});
    ASSERT_TRUE(legacy_stream.ok()) << legacy_stream.status();
    ASSERT_NO_FATAL_FAILURE(
        CheckMetadata((*legacy_stream)->schema()->metadata(), projected));
    std::shared_ptr<arrow::Table> legacy_table;
    status = (*legacy)->ReadTable({0}, &legacy_table);
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_NO_FATAL_FAILURE(
        CheckMetadata(legacy_table->schema()->metadata(), projected));

    auto *pool = GetParquetQueryMemoryPool().get();
    auto bounded = BoundedParquetFile::Open(
        std::make_shared<arrow::io::BufferReader>(*buffer), pool);
    ASSERT_TRUE(bounded.ok()) << bounded.status();
    auto bounded_full = (*bounded)->schema();
    ASSERT_TRUE(bounded_full.ok()) << bounded_full.status();
    ASSERT_NO_FATAL_FAILURE(CheckMetadata((*bounded_full)->metadata(), full));
    ASSERT_TRUE(legacy_full->Equals(**bounded_full, true));
    EXPECT_EQ((*bounded_full)->field(0)->HasMetadata(), restored_field);

    auto projection = (*bounded)->project({"value"});
    ASSERT_TRUE(projection.ok()) << projection.status();
    ASSERT_NO_FATAL_FAILURE(
        CheckMetadata(projection->schema->metadata(), projected));
    ASSERT_TRUE((*legacy_stream)->schema()->Equals(*projection->schema, true));
    auto bounded_stream =
        (*bounded)->open_row_group(0, projection->columns, pool);
    ASSERT_TRUE(bounded_stream.ok()) << bounded_stream.status();
    ASSERT_NO_FATAL_FAILURE(
        CheckMetadata((*bounded_stream)->schema()->metadata(), projected));
    auto batch = (*bounded_stream)->Next();
    ASSERT_TRUE(batch.ok()) << batch.status();
    ASSERT_NE(*batch, nullptr);
    ASSERT_TRUE((*batch)->schema()->Equals(*legacy_table->schema(), true));
    EXPECT_EQ((*batch)->num_rows(), legacy_table->num_rows());
    EXPECT_TRUE(
        (*batch)->column(0)->Equals(*legacy_table->column(0)->chunk(0)));
  }
};

TEST_F(BoundedParquetMetadataTest,
       PreservesFooterMetadataWithoutEmbeddedSchema) {
  ASSERT_NO_FATAL_FAILURE(check_schemas(nullptr, nullptr, nullptr, false));
  auto empty = arrow::key_value_metadata({}, {});
  ASSERT_NO_FATAL_FAILURE(check_schemas(empty, empty, empty, false));
  auto footer = arrow::key_value_metadata(
      {"owner", "owner", "binary"},
      {"external", "duplicate", std::string("a\0b", 3)});
  ASSERT_NO_FATAL_FAILURE(check_schemas(footer, footer, footer, false));
}

TEST_F(BoundedParquetMetadataTest,
       FullAndProjectedReadUseTheirArrowMetadataSources) {
  auto encoded = EmbeddedSchema(true);
  ASSERT_TRUE(encoded.ok()) << encoded.status();
  auto footer = arrow::key_value_metadata(
      {"owner", kEmbeddedSchema, "owner", kEmbeddedSchema},
      {"external", *encoded, "duplicate", "not another schema"});
  auto full = arrow::key_value_metadata({"owner", "ipc-only"},
                                        {"origin", "origin schema"});
  auto projected = arrow::key_value_metadata(
      {"owner", "owner", kEmbeddedSchema},
      {"external", "duplicate", "not another schema"});
  ASSERT_NO_FATAL_FAILURE(check_schemas(footer, full, projected, true));
}

TEST_F(BoundedParquetMetadataTest, MismatchUsesRawFooterForFullSchema) {
  auto encoded = EmbeddedSchema(false);
  ASSERT_TRUE(encoded.ok()) << encoded.status();
  auto footer = arrow::key_value_metadata({"owner", kEmbeddedSchema},
                                          {"external", *encoded});
  auto projected = arrow::key_value_metadata({"owner"}, {"external"});
  ASSERT_NO_FATAL_FAILURE(check_schemas(footer, footer, projected, false));
}

TEST_F(BoundedParquetMetadataTest, RejectsCorruptAndEmptyEmbeddedSchema) {
  for (const auto *payload : {"invalid IPC data", ""}) {
    auto buffer =
        WriteParquet(arrow::key_value_metadata({kEmbeddedSchema}, {payload}));
    ASSERT_TRUE(buffer.ok()) << buffer.status();
    auto legacy = parquet::arrow::OpenFile(
        std::make_shared<arrow::io::BufferReader>(*buffer),
        arrow::default_memory_pool());
    ASSERT_FALSE(legacy.ok()) << payload;
    auto bounded = BoundedParquetFile::Open(
        std::make_shared<arrow::io::BufferReader>(*buffer),
        GetParquetQueryMemoryPool().get());
    EXPECT_TRUE(bounded.status().IsInvalid()) << bounded.status();
  }
}

TEST_F(BoundedParquetMetadataTest, UnsupportedEmbeddedFieldsAreIsolated) {
  struct Case {
    std::shared_ptr<arrow::DataType> type;
    AdditionalField physical;
  };
  const Case fixtures[] = {
      {arrow::struct_({arrow::field(
           "word", arrow::dictionary(arrow::int8(), arrow::utf8()), false)}),
       AdditionalField::kNestedText},
      {arrow::extension::bool8(), AdditionalField::kSmallInt},
      {arrow::dense_union({arrow::field("number", arrow::int8())}),
       AdditionalField::kSmallInt},
      {arrow::run_end_encoded(arrow::int16(), arrow::int8()),
       AdditionalField::kSmallInt},
  };
  for (const auto &fixture : fixtures) {
    auto schema = arrow::schema({arrow::field("value", arrow::int32(), false),
                                 arrow::field("other", fixture.type, false)});
    auto message = arrow::ipc::SerializeSchema(*schema);
    ASSERT_TRUE(message.ok()) << message.status();
    auto buffer =
        WriteParquet(arrow::key_value_metadata(
                         {kEmbeddedSchema},
                         {arrow::util::base64_encode((*message)->ToString())}),
                     fixture.physical);
    ASSERT_TRUE(buffer.ok()) << buffer.status();
    auto legacy = parquet::arrow::OpenFile(
        std::make_shared<arrow::io::BufferReader>(*buffer),
        arrow::default_memory_pool());
    ASSERT_TRUE(legacy.ok()) << legacy.status();
    std::shared_ptr<arrow::Table> table;
    auto status = (*legacy)->ReadTable({0}, &table);
    ASSERT_TRUE(status.ok()) << status;

    auto *pool = GetParquetQueryMemoryPool().get();
    auto bounded = BoundedParquetFile::Open(
        std::make_shared<arrow::io::BufferReader>(*buffer), pool);
    ASSERT_TRUE(bounded.ok()) << bounded.status();
    auto projection = (*bounded)->project({"value"});
    ASSERT_TRUE(projection.ok()) << projection.status();
    EXPECT_TRUE(projection->schema->Equals(*table->schema(), true));
    auto reader = (*bounded)->open_row_group(0, projection->columns, pool);
    ASSERT_TRUE(reader.ok()) << reader.status();
    auto batch = (*reader)->Next();
    ASSERT_TRUE(batch.ok()) << batch.status();
    ASSERT_NE(*batch, nullptr);
    EXPECT_TRUE((*batch)->column(0)->Equals(*table->column(0)->chunk(0)));

    auto unsupported = (*bounded)->project({"other"});
    EXPECT_TRUE(unsupported.status().IsNotImplemented())
        << unsupported.status();
    auto full = (*bounded)->schema();
    EXPECT_TRUE(full.status().IsNotImplemented()) << full.status();
  }
}

TEST_F(BoundedParquetMetadataTest,
       RowGroupsShareMetadataChargeWithEscapingSchema) {
  constexpr size_t kPayload = 32 * 1024;
  constexpr int kGroups = 4;
  auto buffer = WriteParquet(
      arrow::key_value_metadata({"large"}, {std::string(kPayload, 'x')}),
      AdditionalField::kNone, kGroups);
  ASSERT_TRUE(buffer.ok()) << buffer.status();

  auto &budget = ailego::MemoryLimitPool::get_instance();
  const size_t baseline = budget.external_used();
  Metadata metadata;
  {
    auto *pool = GetParquetQueryMemoryPool().get();
    auto bounded = BoundedParquetFile::Open(
        std::make_shared<arrow::io::BufferReader>(*buffer), pool);
    ASSERT_TRUE(bounded.ok()) << bounded.status();
    ASSERT_EQ(kGroups, (*bounded)->num_row_groups());
    auto projection = (*bounded)->project({"value"});
    ASSERT_TRUE(projection.ok()) << projection.status();
    metadata = projection->schema->metadata();

    std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
    for (int group = 0; group < kGroups; ++group) {
      auto reader =
          (*bounded)->open_row_group(group, projection->columns, pool);
      ASSERT_TRUE(reader.ok()) << reader.status();
      auto batch = (*reader)->Next();
      ASSERT_TRUE(batch.ok()) << batch.status();
      ASSERT_NE(*batch, nullptr);
      batches.push_back(std::move(*batch));
    }
    for (const auto &batch : batches) {
      const auto &group_metadata = batch->schema()->metadata();
      EXPECT_EQ(metadata.get(), group_metadata.get());
      EXPECT_FALSE(metadata.owner_before(group_metadata));
      EXPECT_FALSE(group_metadata.owner_before(metadata));
    }

    std::weak_ptr<const arrow::KeyValueMetadata> old_owner = metadata;
    batches.clear();
    projection->schema.reset();
    metadata.reset();
    EXPECT_TRUE(old_owner.expired());

    auto reopened_projection = (*bounded)->project({"value"});
    ASSERT_TRUE(reopened_projection.ok()) << reopened_projection.status();
    metadata = reopened_projection->schema->metadata();
  }
  ASSERT_NE(metadata, nullptr);
  EXPECT_EQ(kPayload, metadata->value(0).size());
  EXPECT_GE(budget.external_used(), baseline + kPayload);
  metadata.reset();
  EXPECT_EQ(baseline, budget.external_used());
}

}  // namespace
}  // namespace zvec::detail
