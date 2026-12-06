// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/storage/parquet_embedded_schema.h"
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <arrow/extension/json.h>
#include <arrow/extension/uuid.h>
#include <arrow/io/api.h>
#include <arrow/ipc/writer.h>
#include <arrow/util/base64.h>
#include <gtest/gtest.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/schema.h>
#include <parquet/arrow/writer.h>
#include <parquet/file_reader.h>
#include <parquet/properties.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::detail {
namespace {

std::string Encode(const std::shared_ptr<arrow::Schema> &origin) {
  auto serialized = arrow::ipc::SerializeSchema(*origin).ValueOrDie();
  return arrow::util::base64_encode(serialized->ToString());
}

std::shared_ptr<arrow::Field> Original(const std::string &name,
                                       std::shared_ptr<arrow::DataType> type) {
  return arrow::field(name, std::move(type), false,
                      arrow::key_value_metadata({"test", "PARQUET:field_id"},
                                                {"embedded", "77"}));
}

TEST(ParquetEmbeddedSchema, AppliesCompatibleFieldsLikeArrow) {
  const auto storage = arrow::schema({
      arrow::field("zoned", arrow::timestamp(arrow::TimeUnit::MILLI, "UTC")),
      arrow::field("naive", arrow::timestamp(arrow::TimeUnit::MILLI)),
      arrow::field("mismatch", arrow::int64(), true,
                   arrow::key_value_metadata({"PARQUET:field_id"}, {"4"})),
      arrow::field("wide", arrow::binary()),
      arrow::field("fixed", arrow::fixed_size_binary(8)),
      arrow::field("wide_list", arrow::list(arrow::int64())),
      arrow::field("fixed_list", arrow::list(arrow::binary())),
      arrow::field("json", arrow::utf8()),
      arrow::field("uuid", arrow::fixed_size_binary(16)),
      arrow::field("extension_mismatch", arrow::int64()),
  });
  const auto origin = arrow::schema({
      Original("different",
               arrow::timestamp(arrow::TimeUnit::NANO, "Asia/Shanghai")),
      Original("different",
               arrow::timestamp(arrow::TimeUnit::NANO, "Asia/Shanghai")),
      Original("different", arrow::large_utf8()),
      Original("different", arrow::large_binary()),
      Original("different", arrow::fixed_size_binary(16)),
      Original("different",
               arrow::large_list(Original("child", arrow::int64()))),
      Original("different", arrow::fixed_size_list(
                                Original("child", arrow::large_binary()), 2)),
      Original("different", arrow::extension::json(arrow::large_utf8())),
      Original("different", arrow::extension::uuid()),
      Original("different", arrow::extension::uuid()),
  });
  std::shared_ptr<parquet::SchemaDescriptor> parquet_schema;
  ASSERT_TRUE(
      parquet::arrow::ToParquetSchema(
          storage.get(), *parquet::default_writer_properties(), &parquet_schema)
          .ok());
  std::shared_ptr<arrow::Schema> inferred;
  ASSERT_TRUE(
      parquet::arrow::FromParquetSchema(parquet_schema.get(), &inferred).ok());
  const auto base64 = Encode(origin);
  std::shared_ptr<arrow::Schema> reference;
  ASSERT_TRUE(parquet::arrow::FromParquetSchema(
                  parquet_schema.get(), parquet::ArrowReaderProperties{},
                  arrow::key_value_metadata({"ARROW:schema"}, {base64}),
                  &reference)
                  .ok());

  arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
  {
    auto parsed = ParquetEmbeddedSchema::Open(arrow::Buffer::FromString(base64),
                                              inferred->num_fields(), &pool);
    ASSERT_TRUE(parsed.ok()) << parsed.status().ToString();
    for (int i = 0; i < inferred->num_fields(); ++i) {
      SCOPED_TRACE(inferred->field(i)->name());
      auto field = (*parsed)->apply(i, inferred->field(i));
      ASSERT_TRUE(field.ok()) << field.status().ToString();
      EXPECT_TRUE((*field)->Equals(*reference->field(i), true))
          << (*field)->ToString(true) << " vs "
          << reference->field(i)->ToString(true);
    }
    EXPECT_GT(pool.bytes_allocated(), 0);
  }
  EXPECT_EQ(pool.bytes_allocated(), 0);
}

TEST(ParquetEmbeddedSchema, RestoresFieldsFromParquetWriterMetadata) {
  const auto schema = arrow::schema({
      Original("time",
               arrow::timestamp(arrow::TimeUnit::MICRO, "Asia/Shanghai"))
          ->WithNullable(true),
      Original("list", arrow::fixed_size_list(arrow::large_binary(), 2))
          ->WithNullable(true),
  });
  arrow::ArrayVector columns;
  for (const auto &field : schema->fields()) {
    auto array = arrow::MakeArrayOfNull(field->type(), 2);
    ASSERT_TRUE(array.ok()) << array.status().ToString();
    columns.push_back(std::move(*array));
  }
  const auto table = arrow::Table::Make(schema, std::move(columns));
  auto output = arrow::io::BufferOutputStream::Create();
  ASSERT_TRUE(output.ok()) << output.status().ToString();
  auto props =
      parquet::ArrowWriterProperties::Builder().store_schema()->build();
  auto written = parquet::arrow::WriteTable(
      *table, arrow::default_memory_pool(), *output, 2,
      parquet::default_writer_properties(), props);
  ASSERT_TRUE(written.ok()) << written.ToString();
  auto bytes = (*output)->Finish();
  ASSERT_TRUE(bytes.ok()) << bytes.status().ToString();
  auto input = std::make_shared<arrow::io::BufferReader>(*bytes);
  auto raw = parquet::ParquetFileReader::Open(input);
  const auto metadata = raw->metadata();
  auto encoded = metadata->key_value_metadata()->Get("ARROW:schema");
  ASSERT_TRUE(encoded.ok()) << encoded.status().ToString();
  std::shared_ptr<arrow::Schema> inferred;
  ASSERT_TRUE(
      parquet::arrow::FromParquetSchema(metadata->schema(), &inferred).ok());
  auto reference =
      parquet::arrow::OpenFile(input, arrow::default_memory_pool());
  ASSERT_TRUE(reference.ok()) << reference.status().ToString();
  std::shared_ptr<arrow::Schema> restored_schema;
  ASSERT_TRUE((*reference)->GetSchema(&restored_schema).ok());
  auto overlay = ParquetEmbeddedSchema::Open(
      arrow::Buffer::FromString(std::move(*encoded)), inferred->num_fields(),
      arrow::default_memory_pool());
  ASSERT_TRUE(overlay.ok()) << overlay.status().ToString();
  for (int i = 0; i < inferred->num_fields(); ++i) {
    auto restored = (*overlay)->apply(i, inferred->field(i));
    ASSERT_TRUE(restored.ok()) << restored.status().ToString();
    EXPECT_TRUE((*restored)->Equals(*restored_schema->field(i), true));
  }
}

TEST(ParquetEmbeddedSchema, BoundsInvalidIpcAndDiscardsMismatchedArity) {
  auto *pool = arrow::default_memory_pool();
  const auto parsed = [&](std::string input, int fields) {
    return ParquetEmbeddedSchema::Open(
        arrow::Buffer::FromString(std::move(input)), fields, pool);
  };
  EXPECT_TRUE(parsed("%%%%", 1).status().IsInvalid());
  EXPECT_TRUE(parsed("AAAA", 1).status().IsInvalid());

  auto schema = arrow::schema({Original("embedded", arrow::large_utf8())});
  auto field = arrow::field("physical", arrow::utf8());
  auto mismatch = parsed(Encode(schema), 2);
  ASSERT_TRUE(mismatch.ok()) << mismatch.status().ToString();
  auto unchanged = (*mismatch)->apply(0, field);
  ASSERT_TRUE(unchanged.ok());
  EXPECT_EQ(*unchanged, field);
  auto trailing = parsed(Encode(schema) + "!!!", 1);
  ASSERT_TRUE(trailing.ok()) << trailing.status().ToString();
  auto restored = (*trailing)->apply(0, field);
  ASSERT_TRUE(restored.ok()) << restored.status().ToString();
  EXPECT_TRUE((*restored)->type()->Equals(arrow::large_utf8()));

  auto nested = Original("leaf", arrow::int64());
  for (int i = 0; i < 20; ++i) nested = Original("nest", arrow::list(nested));
  auto levels = parsed(Encode(arrow::schema({nested})), 1);
  ASSERT_TRUE(levels.ok()) << levels.status().ToString();
  auto large_field = arrow::field(
      "embedded", arrow::utf8(), true,
      arrow::key_value_metadata({"value"}, {std::string(1 << 20, 'x')}));
  auto wide = parsed(Encode(arrow::schema({large_field})), 1);
  ASSERT_TRUE(wide.ok()) << wide.status().ToString();
  auto wide_result = (*wide)->apply(0, field);
  ASSERT_TRUE(wide_result.ok()) << wide_result.status().ToString();
  EXPECT_EQ((*wide_result)->metadata()->value(0).size(), 1u << 20);
}

TEST(ParquetEmbeddedSchema, RefusedProjectionCanRetryAfterQuotaReturns) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(budget.init(64UL << 20), 0);
  const auto external_before = budget.external_used();
  auto origin = arrow::schema({Original("origin", arrow::large_utf8())});
  auto field = arrow::field("physical", arrow::utf8());
  auto overlay =
      ParquetEmbeddedSchema::Open(arrow::Buffer::FromString(Encode(origin)), 1,
                                  arrow::default_memory_pool());
  ASSERT_TRUE(overlay.ok()) << overlay.status().ToString();
  {
    const size_t held = budget.capacity() - budget.used();
    ASSERT_TRUE(budget.try_charge_workspace_plan(held));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(held); });
    EXPECT_TRUE((*overlay)->apply(0, field).status().IsOutOfMemory());
  }
  {
    auto restored = (*overlay)->apply(0, field);
    ASSERT_TRUE(restored.ok()) << restored.status().ToString();
    EXPECT_TRUE((*restored)->type()->Equals(arrow::large_utf8()));
    EXPECT_GT(budget.external_used(), external_before);
  }
  overlay->reset();
  EXPECT_EQ(budget.external_used(), external_before);
}

}  // namespace
}  // namespace zvec::detail
