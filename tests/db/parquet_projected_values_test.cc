// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/index/storage/parquet_projected_values.h"
#include <array>
#include <limits>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <arrow/util/base64.h>
#include <arrow/util/bit_util.h>
#include <gtest/gtest.h>
#include <parquet/arrow/schema.h>
#include <parquet/column_page.h>
#include <parquet/column_writer.h>
#include <parquet/file_reader.h>
#include <parquet/file_writer.h>
#include "db/common/parquet_read_status.h"
#include "db/index/storage/bounded_parquet_file.h"
#include "db/index/storage/parquet_projected_reader.h"

namespace zvec::detail {
namespace {
using Array = std::shared_ptr<arrow::Array>;

void WriteInt32(std::string &out, int32_t value) {
  const int32_t le = arrow::bit_util::ToLittleEndian(value);
  out.append(reinterpret_cast<const char *>(&le), sizeof(le));
}
void WriteLevels(std::string &out, const std::vector<int16_t> &levels,
                 int16_t max_level) {
  if (levels.empty()) {
    WriteInt32(out, 0);
    return;
  }
  const int size = parquet::LevelEncoder::MaxBufferSize(
      parquet::Encoding::RLE, max_level, levels.size());
  std::vector<uint8_t> data(size);
  parquet::LevelEncoder enc;
  enc.Init(parquet::Encoding::RLE, max_level, levels.size(), data.data(),
           data.size());
  ASSERT_EQ(enc.Encode(levels.size(), levels.data()),
            static_cast<int>(levels.size()));
  WriteInt32(out, enc.len());
  out.append(reinterpret_cast<const char *>(data.data()), enc.len());
}
void Page(parquet::PageWriter &writer, const std::vector<int16_t> &def,
          const std::vector<int16_t> &rep, const std::vector<int32_t> &values) {
  std::string body;
  WriteLevels(body, rep, 1);
  WriteLevels(body, def, 3);
  for (auto v : values) WriteInt32(body, v);
  auto bytes = arrow::Buffer::FromString(body);
  parquet::DataPageV1 data(bytes, def.size(), parquet::Encoding::PLAIN,
                           parquet::Encoding::RLE, parquet::Encoding::RLE,
                           bytes->size());
  EXPECT_GT(writer.WriteDataPage(data), 0);
}
void EmptyV2(parquet::PageWriter &writer) {
  auto bytes = arrow::Buffer::FromString("");
  auto page = parquet::DataPageV2(bytes, 0, 0, 0, parquet::Encoding::PLAIN, 0,
                                  0, 0, false);
  EXPECT_GT(writer.WriteDataPage(page), 0);
}

// Write actual empty pages before, between and after records. The Arrow schema
// describes the fixed logical width and the physical LIST omits null children.
std::shared_ptr<arrow::io::BufferReader> FixedFile(int32_t width,
                                                   bool no_groups = false) {
  auto physical =
      arrow::schema({arrow::field("v", arrow::list(arrow::int32()))});
  auto expected = arrow::schema(
      {arrow::field("v", arrow::fixed_size_list(arrow::int32(), width))});
  auto props = parquet::default_writer_properties();
  std::shared_ptr<parquet::SchemaDescriptor> descriptor;
  auto s = parquet::arrow::ToParquetSchema(physical.get(), *props, &descriptor);
  EXPECT_TRUE(s.ok()) << s;
  auto builder = parquet::FileMetaDataBuilder::Make(descriptor.get(), props);
  auto out = arrow::io::BufferOutputStream::Create().ValueOrDie();
  EXPECT_TRUE(out->Write("PAR1", 4).ok());
  for (int group = 0; !no_groups && group < 4; ++group) {
    auto meta = builder->AppendRowGroup();
    auto writer = parquet::PageWriter::Open(
        out, parquet::Compression::UNCOMPRESSED, meta->NextColumnChunk());
    auto start = out->Tell().ValueOrDie();
    Page(*writer, {}, {}, {});
    int64_t rows = 0;
    if (group == 1) {
      rows = 2;
      Page(*writer, {0, 0}, {0, 0}, {});
    }
    if (group == 2) {
      rows = 3;
      Page(*writer, {0}, {0}, {});
      EmptyV2(*writer);
      if (width) {
        Page(*writer, {3, 2}, {0, 1}, {5});
        Page(*writer, {3, 3}, {0, 1}, {7, 8});
      } else {
        Page(*writer, {1, 1}, {0, 0}, {});
      }
    }
    EmptyV2(*writer);
    writer->Close(false, false);
    meta->set_num_rows(rows);
    meta->Finish(out->Tell().ValueOrDie() - start);
  }
  auto schema_bytes = arrow::ipc::SerializeSchema(*expected).ValueOrDie();
  auto kv = arrow::key_value_metadata(
      {"ARROW:schema"}, {arrow::util::base64_encode(schema_bytes->ToString())});
  auto md = builder->Finish(kv);
  parquet::WriteFileMetaData(*md, out.get());
  return std::make_shared<arrow::io::BufferReader>(out->Finish().ValueOrDie());
}

TEST(ParquetProjectedValues,
     FixedListSurvivesEmptyPagesGroupsAndAllNullBatches) {
  auto *pool = arrow::default_memory_pool();
  for (int32_t width : {0, 2}) {
    SCOPED_TRACE(width);
    auto bytes = FixedFile(width);
    auto file = BoundedParquetFile::Open(bytes, pool);
    auto reference = parquet::ParquetFileReader::Open(bytes)->metadata();
    ASSERT_TRUE(file.ok()) << file.status();
    ASSERT_EQ((*file)->num_row_groups(), 4);
    auto projection = (*file)->project({"v"}).ValueOrDie();
    ASSERT_TRUE(projection.schema->field(0)->type()->Equals(
        arrow::fixed_size_list(arrow::int32(), width)));
    for (int group = 0; group < 4; ++group) {
      auto reader = (*file)->open_row_group(group, projection.columns, pool);
      ASSERT_TRUE(reader.ok()) << reader.status();
      const auto row_group = reference->RowGroup(group);
      const auto meta = row_group->ColumnChunk(0);
      ParquetDecodeChunk chunk{meta->data_page_offset(),
                               meta->total_compressed_size(),
                               meta->num_values(), meta->compression()};
      chunk.data_page_offset = meta->data_page_offset();
      chunk.uncompressed_size = meta->total_uncompressed_size();
      auto projected = OpenProjectedParquetColumn(
          bytes, projection.schema->field(0), *reference->schema(), {chunk},
          row_group->num_rows(), pool, pool);
      ASSERT_TRUE(projected.ok()) << projected.status();
      int64_t consumed = 0;
      for (;;) {
        std::shared_ptr<arrow::RecordBatch> batch;
        auto status = (*reader)->ReadNext(&batch);
        ASSERT_TRUE(status.ok()) << status;
        if (!batch) break;
        ASSERT_TRUE(batch->ValidateFull().ok());
        const auto &list =
            static_cast<const arrow::FixedSizeListArray &>(*batch->column(0));
        const auto &child =
            static_cast<const arrow::Int32Array &>(*list.values());
        ASSERT_EQ(child.length(), list.length() * width);
        for (int64_t row = 0; row < list.length(); ++row) {
          auto one = (*projected)->next_rows(1);
          ASSERT_TRUE(one.ok()) << one.status();
          ASSERT_TRUE(*one);
          ASSERT_TRUE((*one)->ValidateFull().ok());
          ASSERT_TRUE((*one)->Equals(*list.Slice(row, 1)));
          bool missing = group == 1 || consumed + row == 0;
          EXPECT_EQ(list.IsNull(row), missing);
          if (width && !missing) {
            const auto at = list.value_offset(row);
            if (consumed + row == 1) {
              EXPECT_EQ(child.Value(at), 5);
              EXPECT_TRUE(child.IsNull(at + 1));
            } else {
              EXPECT_EQ(child.Value(at), 7);
              EXPECT_EQ(child.Value(at + 1), 8);
            }
          }
        }
        consumed += list.length();
      }
      constexpr std::array<int64_t, 4> sizes{0, 2, 3, 0};
      EXPECT_EQ(consumed, sizes[group]);
      auto end = (*projected)->next_rows(1);
      ASSERT_TRUE(end.ok()) << end.status();
      EXPECT_FALSE(*end);
    }
    auto empty = BoundedParquetFile::Open(FixedFile(width, true), pool);
    ASSERT_TRUE(empty.ok()) << empty.status();
    EXPECT_EQ((*empty)->num_row_groups(), 0);
    auto zero = (*empty)->project({"v"}).ValueOrDie();
    EXPECT_TRUE(zero.schema->Equals(*projection.schema, true));
  }
}

TEST(ParquetProjectedValues,
     RestoresOnlyVisibleChildrenOfSlicedNullableStruct) {
  auto *pool = arrow::default_memory_pool();
  auto nums = std::make_shared<arrow::Int32Builder>();
  arrow::ListBuilder lists(pool, nums);
  auto add = [&](std::initializer_list<int> values) {
    ASSERT_TRUE(lists.Append().ok());
    for (int n : values) ASSERT_TRUE(nums->Append(n).ok());
  };
  add({10});
  add({20, 21});
  add({30});
  add({40, 41});
  add({50});
  auto child = lists.Finish().ValueOrDie();
  auto valid = arrow::AllocateEmptyBitmap(5).ValueOrDie();
  for (int i : {0, 1, 3, 4}) arrow::bit_util::SetBit(valid->mutable_data(), i);
  auto f = arrow::field(
      "a", arrow::fixed_size_list(
               arrow::field("cell", arrow::int32(), true,
                            arrow::key_value_metadata({"unit"}, {"index"})),
               2));
  auto sibling = arrow::field("k", arrow::int32(), false);
  arrow::Int32Builder ints;
  ASSERT_TRUE(ints.AppendValues({0, 1, 2, 3, 4}).ok());
  auto keys = ints.Finish().ValueOrDie();
  auto metadata = arrow::key_value_metadata({"PARQUET:field_id"}, {"7"});
  auto expected =
      arrow::field("s", arrow::struct_({f, sibling}), true, metadata);
  auto as_list = ProjectedParquetReaderField(expected).ValueOrDie();
  EXPECT_EQ(as_list->metadata(), metadata);
  EXPECT_EQ(as_list->type()->field(1), sibling);
  EXPECT_EQ(as_list->type()->field(0)->type()->field(0), f->type()->field(0));
  auto input = std::make_shared<arrow::StructArray>(
      as_list->type(), 5, arrow::ArrayVector{child, keys}, valid, 1);
  auto got = RestoreProjectedParquetArray(input->Slice(1, 3), expected, pool);
  ASSERT_TRUE(got.ok()) << got.status();
  ASSERT_TRUE((*got)->ValidateFull().ok());
  ASSERT_TRUE((*got)->type()->Equals(*expected->type(), true));
  const auto &s = static_cast<const arrow::StructArray &>(**got);
  EXPECT_TRUE(s.IsNull(1));
  EXPECT_EQ(s.field(1)->data()->buffers[1], keys->data()->buffers[1]);
  EXPECT_EQ(ProjectedParquetReaderField(sibling).ValueOrDie(), sibling);
  const auto &fixed =
      static_cast<const arrow::FixedSizeListArray &>(*s.field(0));
  EXPECT_TRUE(fixed.IsNull(1));
  const auto &values = static_cast<const arrow::Int32Array &>(*fixed.values());
  EXPECT_EQ(values.length(), 6);
  EXPECT_EQ(values.Value(0), 20);
  EXPECT_EQ(values.Value(1), 21);
  EXPECT_TRUE(values.IsNull(2));
  EXPECT_TRUE(values.IsNull(3));
  EXPECT_EQ(values.Value(4), 40);
  EXPECT_EQ(values.Value(5), 41);
  EXPECT_TRUE(
      RestoreProjectedParquetArray(input, expected, pool).status().IsInvalid());
  auto empty = RestoreProjectedParquetArray(input->Slice(2, 0), expected, pool)
                   .ValueOrDie();
  EXPECT_EQ(empty->length(), 0);
  EXPECT_TRUE(empty->ValidateFull().ok());
}
TEST(ParquetProjectedValues, RejectsUnrepresentableNestedNullPadding) {
  constexpr int32_t width = std::numeric_limits<int32_t>::max();
  auto field = arrow::field(
      "v", arrow::fixed_size_list(arrow::fixed_size_list(arrow::int64(), width),
                                  width));
  auto native = ProjectedParquetReaderField(field).ValueOrDie();
  auto missing = arrow::MakeArrayOfNull(native->type(), 1).ValueOrDie();
  arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
  auto result = RestoreProjectedParquetArray(missing, field, &pool);
  EXPECT_TRUE(IsParquetAllocationLimit(result.status())) << result.status();
  EXPECT_TRUE(IsParquetRowLimit(ParquetRowReadStatus(result.status())));
  EXPECT_LT(pool.max_memory(), 4096);
  EXPECT_EQ(pool.bytes_allocated(), 0);
}
}  // namespace
}  // namespace zvec::detail
