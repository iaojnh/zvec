// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <fstream>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <parquet/file_reader.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>

namespace zvec {
namespace {

void CorruptColdColumn(const std::filesystem::path &path) {
  size_t chunks = 0;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".parquet") {
      continue;
    }
    const auto reader =
        parquet::ParquetFileReader::OpenFile(entry.path().string());
    const auto metadata = reader->metadata();
    std::fstream file(entry.path(),
                      std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.is_open());
    for (int column = 0; column < metadata->num_columns(); ++column) {
      if (metadata->schema()->Column(column)->path()->ToDotString() != "cold") {
        continue;
      }
      for (int group = 0; group < metadata->num_row_groups(); ++group) {
        const auto chunk = metadata->RowGroup(group)->ColumnChunk(column);
        const auto offset = chunk->has_dictionary_page()
                                ? chunk->dictionary_page_offset()
                                : chunk->data_page_offset();
        const auto size = chunk->total_compressed_size();
        ASSERT_GT(offset, 0);
        ASSERT_GT(size, 0);
        ASSERT_LE(static_cast<uint64_t>(offset + size), entry.file_size());
        file.seekp(offset);
        // Leave the footer and every other column intact. An invalid page
        // header makes any attempted decode of this column fail.
        const std::string damaged(size, static_cast<char>(0xff));
        file.write(damaged.data(), size);
        ASSERT_TRUE(file.good());
        ++chunks;
      }
    }
  }
  ASSERT_GT(chunks, 0u);
}

TEST(ParquetDdlProjectionTest, ReadsOnlyColumnsNeededForRewrite) {
  const std::string path = "parquet_ddl_projection";
  std::filesystem::remove_all(path);
  auto cleanup =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(path); });

  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = 512UL << 20;
  config.query_thread_count = 1;
  config.optimize_thread_count = 1;
  const auto configured = GlobalConfig::Instance().initialize(config);
  ASSERT_TRUE(configured.ok()) << configured.message();

  auto field = [](const char *name, bool nullable = false) {
    return std::make_shared<FieldSchema>(name, DataType::INT32, nullable);
  };
  CollectionSchema schema("parquet_ddl_projection");
  ASSERT_TRUE(schema.add_field(field("tag")).ok());
  ASSERT_TRUE(schema.add_field(field("cold")).ok());
  const CollectionOptions options{false, false, 4UL << 20};
  auto created = Collection::CreateAndOpen(path, schema, options);
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(*created);
  std::vector<Doc> docs(4);
  for (int32_t i = 0; i < static_cast<int32_t>(docs.size()); ++i) {
    docs[i].set_pk("pk_" + std::to_string(i));
    ASSERT_TRUE(docs[i].set<int32_t>("tag", i));
    ASSERT_TRUE(docs[i].set<int32_t>("cold", i + 100));
  }
  auto written = collection->insert(docs);
  ASSERT_TRUE(written.has_value()) << written.error().message();
  for (const auto &status : *written) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE(collection->flush().ok());
  ASSERT_TRUE(collection->optimize().ok());
  ASSERT_TRUE(collection->close().ok());
  collection.reset();
  ASSERT_NO_FATAL_FAILURE(CorruptColdColumn(path));

  auto opened = Collection::Open(path, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  auto status = collection->add_column(field("plus"), "tag + 3");
  ASSERT_TRUE(status.ok()) << status.message();
  status = collection->add_column(field("constant"), "7");
  ASSERT_TRUE(status.ok()) << status.message();
  status = collection->add_column(field("nullable", true), "");
  ASSERT_TRUE(status.ok()) << status.message();
  status = collection->add_column(field("mixed"), "plus + tag");
  ASSERT_TRUE(status.ok()) << status.message();
  status = collection->alter_column("tag", "renamed");
  ASSERT_TRUE(status.ok()) << status.message();

  status = collection->add_column(field("broken"), "cold");
  EXPECT_EQ(StatusCode::INTERNAL_ERROR, status.code()) << status.message();
  auto unchanged = collection->schema();
  ASSERT_TRUE(unchanged.has_value()) << unchanged.error().message();
  EXPECT_FALSE(unchanged->has_field("broken"));
  EXPECT_TRUE(unchanged->has_field("cold"));

  status = collection->drop_column("cold");
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE(collection->close().ok());
  collection.reset();

  opened = Collection::Open(path, {true, false});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  collection = std::move(*opened);
  const auto final_schema = collection->schema();
  ASSERT_TRUE(final_schema.has_value()) << final_schema.error().message();
  EXPECT_FALSE(final_schema->has_field("tag"));
  EXPECT_FALSE(final_schema->has_field("cold"));
  EXPECT_FALSE(final_schema->has_field("broken"));
  EXPECT_TRUE(final_schema->has_field("nullable"));
  const auto rows = collection->fetch(
      {"pk_0", "pk_3"},
      std::vector<std::string>{"renamed", "plus", "constant", "mixed"}, false);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(rows->size(), 2u);
  ASSERT_NE(rows->at("pk_0"), nullptr);
  ASSERT_NE(rows->at("pk_3"), nullptr);
  EXPECT_EQ(rows->at("pk_0")->get<int32_t>("renamed"), 0);
  EXPECT_EQ(rows->at("pk_0")->get<int32_t>("plus"), 3);
  EXPECT_EQ(rows->at("pk_0")->get<int32_t>("constant"), 7);
  EXPECT_EQ(rows->at("pk_0")->get<int32_t>("mixed"), 3);
  EXPECT_EQ(rows->at("pk_3")->get<int32_t>("renamed"), 3);
  EXPECT_EQ(rows->at("pk_3")->get<int32_t>("plus"), 6);
  EXPECT_EQ(rows->at("pk_3")->get<int32_t>("constant"), 7);
  EXPECT_EQ(rows->at("pk_3")->get<int32_t>("mixed"), 9);
}

}  // namespace
}  // namespace zvec
