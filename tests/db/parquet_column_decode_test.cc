// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/index/storage/parquet_column_decode.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <gtest/gtest.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <parquet/column_writer.h>
#include <parquet/file_writer.h>
#include <parquet/metadata.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/parquet_read_status.h"
#include "db/index/storage/parquet_projected_reader.h"

namespace zvec::detail {
namespace {

struct Encoded {
  std::shared_ptr<arrow::io::BufferReader> file;
  std::shared_ptr<parquet::FileMetaData> metadata;
  ParquetDecodeChunk chunk(int group, int leaf = 0) const {
    auto c = metadata->RowGroup(group)->ColumnChunk(leaf);
    ParquetDecodeChunk chunk{
        c->has_dictionary_page() ? c->dictionary_page_offset()
                                 : c->data_page_offset(),
        c->total_compressed_size(), c->num_values(), c->compression()};
    chunk.data_page_offset = c->data_page_offset();
    chunk.uncompressed_size = c->total_uncompressed_size();
    return chunk;
  }
};

arrow::Result<Encoded> Encode(
    const std::shared_ptr<arrow::Field> &field,
    const std::shared_ptr<arrow::Array> &array, int64_t group_size = 19,
    bool store_schema = false,
    parquet::Compression::type codec = parquet::Compression::UNCOMPRESSED,
    parquet::ParquetDataPageVersion version =
        parquet::ParquetDataPageVersion::V1) {
  auto schema = arrow::schema({field});
  ARROW_ASSIGN_OR_RAISE(auto sink, arrow::io::BufferOutputStream::Create());
  parquet::WriterProperties::Builder props;
  props.data_page_version(version)
      ->data_pagesize(64)
      ->write_batch_size(1)
      ->dictionary_pagesize_limit(64)
      ->compression(codec)
      ->disable_write_page_index();
  parquet::ArrowWriterProperties::Builder arrow_props;
  if (store_schema) arrow_props.store_schema();
  ARROW_ASSIGN_OR_RAISE(auto writer,
                        parquet::arrow::FileWriter::Open(
                            *schema, arrow::default_memory_pool(), sink,
                            props.build(), arrow_props.build()));
  ARROW_RETURN_NOT_OK(
      writer->WriteTable(*arrow::Table::Make(schema, {array}), group_size));
  ARROW_RETURN_NOT_OK(writer->Close());
  ARROW_ASSIGN_OR_RAISE(auto file, sink->Finish());
  return Encoded{std::make_shared<arrow::io::BufferReader>(std::move(file)),
                 writer->metadata()};
}

arrow::Result<std::shared_ptr<arrow::Array>> Sample(
    const std::shared_ptr<arrow::DataType> &type, const std::string &literal,
    bool lists, bool large_list = false) {
  ARROW_ASSIGN_OR_RAISE(auto scalar, arrow::Scalar::Parse(type, literal));
  ARROW_ASSIGN_OR_RAISE(
      auto builder,
      arrow::MakeBuilder(
          lists ? (large_list ? arrow::large_list(type) : arrow::list(type))
                : type));
  auto *values = builder.get();
  if (lists) {
    values =
        large_list
            ? static_cast<arrow::LargeListBuilder &>(*builder).value_builder()
            : static_cast<arrow::ListBuilder &>(*builder).value_builder();
  }
  for (int row = 0; row < 41; ++row) {
    if (row % 5 == 0) {
      ARROW_RETURN_NOT_OK(builder->AppendNull());
      continue;
    }
    if (lists) {
      ARROW_RETURN_NOT_OK(builder->AppendEmptyValue());
      if (row % 5 == 1) continue;
      ARROW_RETURN_NOT_OK(values->AppendNull());
    }
    const int count = lists ? row : 1;
    for (int i = 0; i < count; ++i) {
      ARROW_RETURN_NOT_OK(values->AppendScalar(*scalar));
    }
  }
  return builder->Finish();
}

arrow::Status Check(const std::shared_ptr<arrow::DataType> &type,
                    const std::string &literal, bool lists,
                    bool large_list = false) {
  ARROW_ASSIGN_OR_RAISE(auto expected,
                        Sample(type, literal, lists, large_list));
  auto field = arrow::field("value", expected->type());
  ARROW_ASSIGN_OR_RAISE(auto file, Encode(field, expected));
  arrow::ProxyMemoryPool output(arrow::default_memory_pool());
  arrow::ProxyMemoryPool pages(arrow::default_memory_pool());
  int64_t offset = 0;
  for (int g = 0; g < file.metadata->num_row_groups(); ++g) {
    const int64_t size = file.metadata->RowGroup(g)->num_rows();
    ARROW_ASSIGN_OR_RAISE(
        auto decoder, ParquetColumnDecoder::Open(
                          file.file, field, *file.metadata->schema()->Column(0),
                          file.chunk(g), size, &output, &pages));
    for (int64_t i = 0; i < size;) {
      const int64_t step = i % 2 == 0 ? 1 : 4;
      ARROW_ASSIGN_OR_RAISE(auto result, decoder->next_rows(step));
      if (!result || result->length() != std::min(step, size - i) ||
          !result->Equals(expected->Slice(offset + i, result->length()))) {
        return arrow::Status::Invalid("Decoded values differ in ",
                                      type->ToString(), " row group ", g,
                                      " row ", i);
      }
      ARROW_RETURN_NOT_OK(result->ValidateFull());
      i += result->length();
    }
    ARROW_ASSIGN_OR_RAISE(auto eof, decoder->next_rows(1));
    if (eof) return arrow::Status::Invalid("Missing EOF");
    offset += size;
  }
  if (offset != expected->length() || output.max_memory() <= 0 ||
      pages.max_memory() <= 0 || output.bytes_allocated() ||
      pages.bytes_allocated())
    return arrow::Status::Invalid(
        "Parquet row count or pool lifetime mismatch");
  return arrow::Status::OK();
}

TEST(ParquetColumnDecode, ScalarAndListValuesAcrossPagesBatchesAndGroups) {
  using Case = std::pair<std::shared_ptr<arrow::DataType>, std::string>;
  for (const auto &item :
       std::vector<Case>{{arrow::boolean(), "true"},
                         {arrow::int8(), "-128"},
                         {arrow::uint8(), "255"},
                         {arrow::int16(), "-32768"},
                         {arrow::uint16(), "65535"},
                         {arrow::int32(), "-2147483648"},
                         {arrow::int64(), "-9223372036854775808"},
                         {arrow::uint32(), "4294967295"},
                         {arrow::uint64(), "18446744073709551615"},
                         {arrow::float32(), "-1.25"},
                         {arrow::float64(), "2.65"},
                         {arrow::utf8(), "多字节 UTF-8"},
                         {arrow::binary(), std::string("\x00\xff", 2)}}) {
    for (bool lists : {false, true}) {
      auto s = Check(item.first, item.second, lists);
      ASSERT_TRUE(s.ok()) << s << " " << item.first->ToString()
                          << " list=" << lists;
    }
  }
}

TEST(ParquetColumnDecode, RejectsPhysicalValuesOutsideNarrowAnnotation) {
  // The low-level writer accepts INT32 physical values independently of the
  // unsigned 8-bit logical annotation. The first value is valid, the second
  // would silently wrap with an unchecked conversion.
  auto value = parquet::schema::PrimitiveNode::Make(
      "v", parquet::Repetition::REQUIRED, parquet::LogicalType::Int(8, false),
      parquet::Type::INT32);
  auto root = parquet::schema::GroupNode::Make(
      "s", parquet::Repetition::REQUIRED, {value});
  auto sink = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer = parquet::ParquetFileWriter::Open(
      sink, std::static_pointer_cast<parquet::schema::GroupNode>(root));
  auto *group = writer->AppendRowGroup();
  auto *col = static_cast<parquet::Int32Writer *>(group->NextColumn());
  const int32_t bytes[] = {255, 256};
  ASSERT_EQ(col->WriteBatch(2, nullptr, nullptr, bytes), 2);
  col->Close();
  group->Close();
  writer->Close();
  Encoded file{
      std::make_shared<arrow::io::BufferReader>(sink->Finish().ValueOrDie()),
      writer->metadata()};
  auto *pool = arrow::default_memory_pool();
  auto decoder =
      ParquetColumnDecoder::Open(
          file.file, arrow::field("v", arrow::uint8(), false),
          *file.metadata->schema()->Column(0), file.chunk(0), 2, pool, pool)
          .ValueOrDie();
  auto first = decoder->next_rows(1).ValueOrDie();
  ASSERT_EQ(static_cast<const arrow::UInt8Array &>(*first).Value(0), 255);
  EXPECT_TRUE(decoder->next_rows(1).status().IsInvalid());
}

TEST(ParquetColumnDecode, FixedSizeListsMatchStoredArrowSchema) {
  auto pool = arrow::default_memory_pool();
  auto child = std::make_shared<arrow::Int32Builder>();
  arrow::FixedSizeListBuilder fixed(pool, child, 2);
  ASSERT_TRUE(fixed.Append().ok());
  ASSERT_TRUE(child->Append(7).ok());
  ASSERT_TRUE(child->AppendNull().ok());
  ASSERT_TRUE(fixed.Append().ok());
  ASSERT_TRUE(child->Append(2).ok());
  ASSERT_TRUE(child->Append(-1).ok());
  auto input = fixed.Finish().ValueOrDie();
  auto field = arrow::field("v", input->type());
  auto data = Encode(field, input, 19, true).ValueOrDie();
  auto legacy = parquet::arrow::OpenFile(data.file, pool).ValueOrDie();
  std::shared_ptr<arrow::Table> table;
  ASSERT_TRUE(legacy->ReadTable(&table).ok());
  ASSERT_EQ(table->field(0)->type()->id(), arrow::Type::FIXED_SIZE_LIST);
  auto read = ParquetColumnDecoder::Open(data.file, table->field(0),
                                         *data.metadata->schema()->Column(0),
                                         data.chunk(0), 2, pool, pool)
                  .ValueOrDie();
  auto result = read->next_rows(2);
  ASSERT_TRUE(result.ok()) << result.status();
  ASSERT_TRUE((*result)->Equals(*table->column(0)->chunk(0)));
  auto wrong =
      ParquetColumnDecoder::Open(
          data.file,
          arrow::field("v", arrow::fixed_size_list(arrow::int32(), 3)),
          *data.metadata->schema()->Column(0), data.chunk(0), 2, pool, pool)
          .ValueOrDie();
  EXPECT_TRUE(wrong->next_rows(2).status().IsInvalid());

  // A missing Parquet list has no child slots. A fixed-width Arrow null list
  // reserves two child positions, maintaining alignment of the following row.
  child = std::make_shared<arrow::Int32Builder>();
  arrow::ListBuilder variable(pool, child);
  ASSERT_TRUE(variable.AppendNull().ok());
  ASSERT_TRUE(variable.Append().ok());
  ASSERT_TRUE(child->Append(5).ok());
  ASSERT_TRUE(child->Append(6).ok());
  auto array = variable.Finish().ValueOrDie();
  auto nullable = Encode(arrow::field("v", array->type()), array).ValueOrDie();
  auto projected =
      ParquetColumnDecoder::Open(nullable.file, field,
                                 *nullable.metadata->schema()->Column(0),
                                 nullable.chunk(0), 2, pool, pool)
          .ValueOrDie()
          ->next_rows(2);
  ASSERT_TRUE(projected.ok()) << projected.status();
  auto &lists = static_cast<const arrow::FixedSizeListArray &>(**projected);
  ASSERT_TRUE(lists.ValidateFull().ok());
  ASSERT_TRUE(lists.IsNull(0));
  auto &items = static_cast<const arrow::Int32Array &>(*lists.values());
  ASSERT_EQ(items.length(), 4);
  EXPECT_TRUE(items.IsNull(0));
  EXPECT_TRUE(items.IsNull(1));
  EXPECT_EQ(items.Value(2), 5);
  EXPECT_EQ(items.Value(3), 6);
  auto reopened =
      ParquetColumnDecoder::Open(nullable.file, field,
                                 *nullable.metadata->schema()->Column(0),
                                 nullable.chunk(0), 2, pool, pool)
          .ValueOrDie();
  auto first_null = reopened->next_rows(1).ValueOrDie();
  const auto &empty =
      static_cast<const arrow::FixedSizeListArray &>(*first_null);
  ASSERT_TRUE(empty.ValidateFull().ok());
  EXPECT_TRUE(empty.IsNull(0));
  EXPECT_EQ(empty.values()->length(), 2);
  EXPECT_EQ(empty.values()->null_count(), 2);
}

TEST(ParquetColumnDecode, LogicalTypesAndLargeOffsets) {
  using Case = std::pair<std::shared_ptr<arrow::DataType>, std::string>;
  for (const auto &item : std::vector<Case>{
           {arrow::date32(), "1969-01-02"},
           {arrow::date64(), "1969-01-02"},
           {arrow::timestamp(arrow::TimeUnit::SECOND), "1969-01-02T01:02:03"},
           {arrow::timestamp(arrow::TimeUnit::MILLI),
            "1969-01-02T01:02:03.456"},
           {arrow::timestamp(arrow::TimeUnit::MICRO, "UTC"),
            "1970-01-02T01:02:03.456789Z"},
           {arrow::timestamp(arrow::TimeUnit::NANO, "Asia/Shanghai"),
            "2020-01-02T01:02:03.456789123Z"},
           {arrow::large_utf8(), "多字节 UTF-8"},
           {arrow::large_binary(), std::string("\x00\xff", 2)}}) {
    for (bool lists : {false, true}) {
      auto s = Check(item.first, item.second, lists, true);
      ASSERT_TRUE(s.ok()) << s << " " << item.first->ToString()
                          << " list=" << lists;
    }
  }
}

class DeniedPool final : public arrow::ProxyMemoryPool {
 public:
  using ProxyMemoryPool::ProxyMemoryPool;
  arrow::Status Allocate(int64_t size, int64_t alignment,
                         uint8_t **out) override {
    if (size > 0)
      return arrow::Status::OutOfMemory("test allocation denied")
          .WithDetail(tag);
    return ProxyMemoryPool::Allocate(size, alignment, out);
  }
  arrow::Status Reallocate(int64_t old_size, int64_t size, int64_t alignment,
                           uint8_t **out) override {
    if (size > old_size)
      return arrow::Status::OutOfMemory("test allocation denied")
          .WithDetail(tag);
    return ProxyMemoryPool::Reallocate(old_size, size, alignment, out);
  }
  class Cause : public arrow::StatusDetail {
   public:
    const char *type_id() const override {
      return "test.denied_pool";
    }
    std::string ToString() const override {
      return type_id();
    }
  };
  const std::shared_ptr<Cause> tag = std::make_shared<Cause>();
};

TEST(ParquetColumnDecode, PageAndOutputPoolFailuresKeepOriginalStatus) {
  auto values = Sample(arrow::utf8(), "test string", false).ValueOrDie();
  auto field = arrow::field("test", values->type());
  auto file = Encode(field, values).ValueOrDie();
  auto pool = arrow::default_memory_pool();
  DeniedPool denied(pool);
  for (bool deny_page : {false, true}) {
    auto result = ParquetColumnDecoder::Open(
        file.file, field, *file.metadata->schema()->Column(0), file.chunk(0),
        file.metadata->RowGroup(0)->num_rows(), deny_page ? pool : &denied,
        deny_page ? &denied : pool);
    auto status =
        result.ok() ? (*result)->next_rows(5).status() : result.status();
    ASSERT_TRUE(status.IsOutOfMemory()) << status;
    EXPECT_EQ(status.detail(), denied.tag);
  }
}

TEST(ParquetColumnDecode, NestedLeafKeepsLevelsAndParentNullSlots) {
  auto *pool = arrow::default_memory_pool();
  auto ints = std::make_shared<arrow::Int32Builder>();
  auto type = arrow::struct_({arrow::field("x", arrow::int32(), false)});
  auto records = std::make_shared<arrow::StructBuilder>(
      type, pool, std::vector<std::shared_ptr<arrow::ArrayBuilder>>{ints});
  arrow::ListBuilder lists(pool, records);
  ASSERT_TRUE(lists.AppendNull().ok());  // null list
  ASSERT_TRUE(lists.Append().ok());      // []
  ASSERT_TRUE(lists.Append().ok());      // [null, {x: 7}]
  ASSERT_TRUE(records->AppendNull().ok());
  ASSERT_TRUE(records->Append().ok());
  ASSERT_TRUE(ints->Append(7).ok());
  ASSERT_TRUE(lists.Append().ok());  // [{x: 9}]
  ASSERT_TRUE(records->Append().ok());
  ASSERT_TRUE(ints->Append(9).ok());
  auto input = lists.Finish().ValueOrDie();
  auto encoded =
      Encode(arrow::field("list", input->type()), input).ValueOrDie();
  auto reader = ParquetLeafDecoder::Open(encoded.file, arrow::int32(),
                                         *encoded.metadata->schema()->Column(0),
                                         encoded.chunk(0), 4, pool, pool)
                    .ValueOrDie();
  std::weak_ptr<parquet::schema::Node> old =
      encoded.metadata->schema()->schema_root();
  encoded.metadata.reset();
  ASSERT_TRUE(old.expired());
  auto first = reader->next_rows(2).ValueOrDie();
  ASSERT_TRUE(first.values);
  EXPECT_EQ(first.num_rows, 2);
  ASSERT_EQ(first.num_levels, 2);
  EXPECT_EQ(first.values->length(), 0);
  EXPECT_EQ(first.definitions[0], 0);
  EXPECT_EQ(first.definitions[1], 1);
  auto second = reader->next_rows(2).ValueOrDie();
  EXPECT_EQ(second.num_rows, 2);
  ASSERT_EQ(second.num_levels, 3);
  EXPECT_EQ(std::vector<int16_t>(second.definitions, second.definitions + 3),
            (std::vector<int16_t>{2, 3, 3}));
  EXPECT_EQ(std::vector<int16_t>(second.repetitions, second.repetitions + 3),
            (std::vector<int16_t>{0, 1, 0}));
  auto &values = static_cast<const arrow::Int32Array &>(*second.values);
  ASSERT_EQ(values.length(), 3);
  EXPECT_TRUE(values.IsNull(0));
  EXPECT_EQ(values.Value(1), 7);
  EXPECT_EQ(values.Value(2), 9);
}

TEST(ParquetColumnDecode, KeepsBatchesBoundedWithoutAFileFooter) {
  constexpr int64_t rows = 2048;
  std::shared_ptr<arrow::Array> values;
  arrow::BinaryBuilder builder;
  std::string bytes(1024, 'x');
  for (int64_t i = 0; i < rows; ++i) {
    std::memcpy(bytes.data(), &i, sizeof(i));
    ASSERT_TRUE(builder.Append(bytes).ok());
  }
  ASSERT_TRUE(builder.Finish(&values).ok());
  auto field = arrow::field("v", arrow::binary(), false);
  auto file = Encode(field, values, rows).ValueOrDie();
  ASSERT_EQ(file.metadata->num_row_groups(), 1);
  auto c = file.chunk(0);
  auto body = std::make_shared<arrow::io::BufferReader>(
      file.file->ReadAt(0, c.offset + c.length).ValueOrDie());
  for (bool projected : {false, true}) {
    SCOPED_TRACE(projected);
    arrow::ProxyMemoryPool pages(arrow::default_memory_pool());
    arrow::ProxyMemoryPool output(arrow::default_memory_pool());
    auto opened =
        projected
            ? OpenProjectedParquetColumn(body, field, *file.metadata->schema(),
                                         {c}, rows, &output, &pages)
            : ParquetColumnDecoder::Open(body, field,
                                         *file.metadata->schema()->Column(0), c,
                                         rows, &output, &pages);
    ASSERT_TRUE(opened.ok()) << opened.status();
    auto decoder = std::move(*opened);
    int64_t offset = 0;
    while (offset < rows) {
      auto batch = decoder->next_rows(7).ValueOrDie();
      ASSERT_TRUE(batch);
      ASSERT_GT(batch->length(), 0);
      ASSERT_TRUE(batch->Equals(values->Slice(offset, batch->length())));
      offset += batch->length();
    }
    EXPECT_FALSE(decoder->next_rows(1).ValueOrDie());
    // The fixture has 2 MiB of values in one group, with ~1 KiB data pages.
    RecordProperty(
        projected ? "projected_page_peak_bytes" : "leaf_page_peak_bytes",
        std::to_string(pages.max_memory()));
    EXPECT_LT(pages.max_memory(), 256 << 10);
    EXPECT_LT(output.max_memory(), 256 << 10);
    EXPECT_EQ(output.bytes_allocated(), 0);
    EXPECT_EQ(pages.bytes_allocated(), 0);
  }
  auto *pool = arrow::default_memory_pool();
  c.num_values = 0;
  c.length = 0;
  auto empty =
      ParquetColumnDecoder::Open(
          body, field, *file.metadata->schema()->Column(0), c, 0, pool, pool)
          .ValueOrDie();
  EXPECT_FALSE(empty->next_rows(1).ValueOrDie());
}

TEST(ParquetColumnDecode, RejectsTruncationAndInconsistentMetadata) {
  auto values = Sample(arrow::int32(), "7", true).ValueOrDie();
  auto field = arrow::field("values", values->type());
  auto file = Encode(field, values).ValueOrDie();
  auto pool = arrow::default_memory_pool();
  const auto &descriptor = *file.metadata->schema()->Column(0);
  auto chunk = file.chunk(0);
  const auto rows = file.metadata->RowGroup(0)->num_rows();
  auto open = [&](ParquetDecodeChunk c, int64_t n) {
    return ParquetColumnDecoder::Open(file.file, field, descriptor, c, n, pool,
                                      pool);
  };
  for (int i = 0; i < 4; ++i) {
    auto c = chunk;
    if (i == 0) c.num_values++;
    if (i == 1) c.num_values--;
    if (i == 2) c.length /= 2;
    auto result = open(c, i == 3 ? rows - 1 : rows);
    ASSERT_TRUE(result.ok()) << result.status();
    const auto first = (*result)->next_rows(rows);
    ASSERT_FALSE(first.ok()) << i;
    ASSERT_EQ((*result)->next_rows(1).status(), first.status());
  }
  chunk.offset = std::numeric_limits<int64_t>::max();
  EXPECT_TRUE(open(chunk, rows).status().IsInvalid());
  auto wrong = ParquetColumnDecoder::Open(
      file.file, arrow::field("v", arrow::map(arrow::utf8(), arrow::int32())),
      descriptor, file.chunk(0), rows, pool, pool);
  EXPECT_TRUE(wrong.status().IsNotImplemented());
}

TEST(ParquetColumnDecode, NestedSiblingsAgreeAndOutliveProjectedSchema) {
  auto *pool = arrow::default_memory_pool();
  auto type =
      arrow::struct_({arrow::field("left", arrow::list(arrow::int32())),
                      arrow::field("right", arrow::list(arrow::int32()))});
  auto field = arrow::field("pairs", type);
  auto builder = arrow::MakeBuilder(type).ValueOrDie();
  auto &records = static_cast<arrow::StructBuilder &>(*builder);
  auto &left = *static_cast<arrow::ListBuilder *>(records.field_builder(0));
  auto &right = *static_cast<arrow::ListBuilder *>(records.field_builder(1));
  auto &left_values = *static_cast<arrow::Int32Builder *>(left.value_builder());
  auto &right_values =
      *static_cast<arrow::Int32Builder *>(right.value_builder());
  ASSERT_TRUE(records.Append().ok());
  ASSERT_TRUE(left.Append().ok());
  ASSERT_TRUE(left_values.AppendValues({1, 2}).ok());
  ASSERT_TRUE(right.Append().ok());
  ASSERT_TRUE(records.AppendNull().ok());
  ASSERT_TRUE(records.Append().ok());
  ASSERT_TRUE(left.AppendNull().ok());
  ASSERT_TRUE(right.Append().ok());
  ASSERT_TRUE(right_values.Append(3).ok());
  ASSERT_TRUE(records.Append().ok());
  ASSERT_TRUE(left.Append().ok());
  ASSERT_TRUE(right.AppendNull().ok());
  auto expected = records.Finish().ValueOrDie();
  auto encoded = Encode(field, expected, 2).ValueOrDie();

  auto open = [&](int left_group, int right_group) {
    return OpenProjectedParquetColumn(
               encoded.file, field, *encoded.metadata->schema(),
               {encoded.chunk(left_group, 0), encoded.chunk(right_group, 1)}, 2,
               pool, pool)
        .ValueOrDie();
  };
  DeniedPool denied(pool);
  auto refused = OpenProjectedParquetColumn(
      encoded.file, field, *encoded.metadata->schema(),
      {encoded.chunk(0, 0), encoded.chunk(0, 1)}, 2, &denied, pool);
  ASSERT_FALSE(refused.ok());
  EXPECT_EQ(denied.tag, refused.status().detail());
  auto first = open(0, 0);
  auto second = open(1, 1);
  auto inconsistent = open(0, 1);
  std::weak_ptr<parquet::schema::Node> root =
      encoded.metadata->schema()->schema_root();
  encoded.metadata.reset();
  ASSERT_TRUE(root.expired());
  for (int group = 0; group < 2; ++group) {
    auto &reader = group ? second : first;
    for (int row = 0; row < 2; ++row) {
      auto actual = reader->next_rows(1).ValueOrDie();
      ASSERT_TRUE(actual->ValidateFull().ok());
      EXPECT_TRUE(actual->Equals(expected->Slice(group * 2 + row, 1)));
    }
    EXPECT_FALSE(reader->next_rows(1).ValueOrDie());
  }
  auto failed = inconsistent->next_rows(2).status();
  EXPECT_TRUE(failed.IsInvalid()) << failed;
  EXPECT_EQ(failed, inconsistent->next_rows(1).status());
}

arrow::Result<std::shared_ptr<arrow::Array>> RepeatedStructLists(
    int group_rows, int divergent_row) {
  auto children =
      arrow::struct_({arrow::field("left", arrow::list(arrow::int32())),
                      arrow::field("right", arrow::list(arrow::int32()))});
  ARROW_ASSIGN_OR_RAISE(auto builder,
                        arrow::MakeBuilder(arrow::list(children)));
  auto &outer = static_cast<arrow::ListBuilder &>(*builder);
  auto &records = static_cast<arrow::StructBuilder &>(*outer.value_builder());
  auto &left = *static_cast<arrow::ListBuilder *>(records.field_builder(0));
  auto &right = *static_cast<arrow::ListBuilder *>(records.field_builder(1));
  auto &left_values = *static_cast<arrow::Int32Builder *>(left.value_builder());
  auto &right_values =
      *static_cast<arrow::Int32Builder *>(right.value_builder());
  for (int group = 0; group < 2; ++group) {
    for (int row = 0; row < group_rows; ++row) {
      if (row % 9 == 0) {
        ARROW_RETURN_NOT_OK(outer.AppendNull());
        continue;
      }
      ARROW_RETURN_NOT_OK(outer.Append());
      if (row % 9 == 1) continue;
      const bool extra_struct = group == 1 && row == divergent_row;
      for (int item = 0; item < 1 + row % 3 + extra_struct; ++item) {
        if ((row + item) % 13 == 0) {
          ARROW_RETURN_NOT_OK(records.AppendNull());
          continue;
        }
        ARROW_RETURN_NOT_OK(records.Append());
        if (row % 7 == 0) {
          ARROW_RETURN_NOT_OK(left.AppendNull());
        } else {
          ARROW_RETURN_NOT_OK(left.Append());
          if (row % 7 != 1) ARROW_RETURN_NOT_OK(left_values.Append(row));
        }
        ARROW_RETURN_NOT_OK(right.Append());
        for (int value = 0; value < 17 + row % 5; ++value)
          ARROW_RETURN_NOT_OK(right_values.Append(row * 100 + value));
      }
    }
  }
  return builder->Finish();
}

int64_t DataPageCount(const Encoded &encoded, int group, int leaf) {
  const auto column = encoded.metadata->RowGroup(group)->ColumnChunk(leaf);
  int64_t pages = 0;
  for (const auto &stats : column->encoding_stats()) {
    if (stats.page_type == parquet::PageType::DATA_PAGE ||
        stats.page_type == parquet::PageType::DATA_PAGE_V2) {
      pages += stats.count;
    }
  }
  return pages;
}

TEST(ParquetColumnDecode, RepeatedStructSiblingLevelsAcrossDifferentPages) {
  constexpr int kGroupRows = 64;
  constexpr int kDivergentRow = 47;
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(128UL << 20));
  const auto baseline = budget.external_used();
  arrow::ProxyMemoryPool output(arrow::default_memory_pool());
  arrow::ProxyMemoryPool pages(arrow::default_memory_pool());
  auto expected = RepeatedStructLists(kGroupRows, kDivergentRow);
  ASSERT_TRUE(expected.ok()) << expected.status();
  auto field = arrow::field("pairs", (*expected)->type());

  for (const auto version : {parquet::ParquetDataPageVersion::V1,
                             parquet::ParquetDataPageVersion::V2}) {
    SCOPED_TRACE(static_cast<int>(version));
    auto encoded = Encode(field, *expected, kGroupRows, false,
                          parquet::Compression::UNCOMPRESSED, version);
    ASSERT_TRUE(encoded.ok()) << encoded.status();
    ASSERT_EQ(2, encoded->metadata->num_row_groups());
    ASSERT_EQ(2, encoded->metadata->num_columns());
    auto open = [&](int left_group, int right_group) {
      return OpenProjectedParquetColumn(
          encoded->file, field, *encoded->metadata->schema(),
          {encoded->chunk(left_group, 0), encoded->chunk(right_group, 1)},
          kGroupRows, &output, &pages);
    };
    for (int group = 0; group < 2; ++group) {
      const auto left_pages = DataPageCount(*encoded, group, 0);
      const auto right_pages = DataPageCount(*encoded, group, 1);
      ASSERT_GT(left_pages, 1);
      ASSERT_GT(right_pages, 1);
      ASSERT_NE(left_pages, right_pages);

      auto reader = open(group, group);
      ASSERT_TRUE(reader.ok()) << reader.status();
      for (int row = 0; row < kGroupRows; row += 8) {
        auto batch = (*reader)->next_rows(8);
        ASSERT_TRUE(batch.ok()) << batch.status();
        ASSERT_TRUE(*batch);
        EXPECT_TRUE(
            (*batch)->Equals((*expected)->Slice(group * kGroupRows + row, 8)));
        batch->reset();
        if (row + 8 < kGroupRows) {
          EXPECT_GT(budget.external_used(), baseline);
          EXPECT_GT(output.bytes_allocated(), 0);
        }
      }
      EXPECT_EQ(output.bytes_allocated(), 0);
      EXPECT_EQ(pages.bytes_allocated(), 0);
      EXPECT_EQ(budget.external_used(), baseline);
    }

    auto inconsistent = open(0, 1);
    ASSERT_TRUE(inconsistent.ok()) << inconsistent.status();
    auto prefix = (*inconsistent)->next_rows(8);
    ASSERT_TRUE(prefix.ok()) << prefix.status();
    ASSERT_TRUE(*prefix);
    EXPECT_TRUE((*prefix)->Equals((*expected)->Slice(0, 8)));
    prefix->reset();
    arrow::Status failure;
    for (int row = 8; row < kGroupRows && failure.ok(); row += 8)
      failure = (*inconsistent)->next_rows(8).status();
    EXPECT_TRUE(failure.IsInvalid()) << failure;
    EXPECT_EQ((*inconsistent)->next_rows(1).status(), failure);
    EXPECT_EQ(output.bytes_allocated(), 0);
    EXPECT_EQ(pages.bytes_allocated(), 0);
    EXPECT_EQ(budget.external_used(), baseline);
  }
}

TEST(ParquetColumnDecode, ProjectedReaderSeparatesRetainedLimitFromPressure) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(32UL << 20));
  const auto limit = budget.native_allocation_limit();
  const auto baseline = budget.external_used();
  ASSERT_GT(limit, 1u << 20);

  const auto expected = RepeatedStructLists(4, -1).ValueOrDie();
  const auto field = arrow::field("pairs", expected->type());
  const auto encoded = Encode(field, expected, 4).ValueOrDie();
  auto *pool = arrow::default_memory_pool();
  auto open = [&](size_t retained) {
    return OpenProjectedParquetColumn(
        encoded.file, field, *encoded.metadata->schema(),
        {encoded.chunk(0, 0), encoded.chunk(0, 1)}, 4, pool, pool, retained,
        /*use_embedded_field=*/false);
  };
  {
    ailego::MemoryLimitPool::ScopedNoAdmissionWait check;
    const auto refused = open(limit);
    EXPECT_TRUE(IsParquetRowLimit(refused.status())) << refused.status();
    EXPECT_FALSE(check.denied());
  }
  {
    constexpr size_t kTooLittleForCursor = 4096;
    ASSERT_GT(budget.available(), kTooLittleForCursor);
    const auto occupied = budget.available() - kTooLittleForCursor;
    ASSERT_TRUE(budget.try_charge_workspace_plan(occupied));
    const auto release = ailego::ScopeGuard::Make(
        [&] { budget.release_workspace_plan(occupied); });
    ailego::MemoryLimitPool::ScopedNoAdmissionWait check;
    const auto refused = open(0);
    EXPECT_TRUE(refused.status().IsOutOfMemory()) << refused.status();
    EXPECT_TRUE(check.denied());
  }
  auto reader = open(0);
  ASSERT_TRUE(reader.ok()) << reader.status();
  auto batch = (*reader)->next_rows(4);
  ASSERT_TRUE(batch.ok()) << batch.status();
  ASSERT_TRUE(*batch);
  EXPECT_TRUE((*batch)->Equals(expected->Slice(0, 4)));
  batch->reset();
  EXPECT_EQ(budget.external_used(), baseline);
}

TEST(ParquetColumnDecode, ProjectedChildRetainsPublishedSchemaOwner) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(32UL << 20));
  const auto baseline = budget.external_used();
  auto *pool = arrow::default_memory_pool();

  arrow::Int32Builder numbers;
  ASSERT_TRUE(numbers.AppendValues({11, 12, 13}).ok());
  auto values = numbers.Finish().ValueOrDie();
  auto nested = arrow::StructArray::Make({values}, {"value"}).ValueOrDie();
  auto original =
      arrow::StructArray::Make({nested, values}, {"nested", "other"})
          .ValueOrDie();
  auto encoded =
      Encode(arrow::field("pairs", original->type()), original, 3).ValueOrDie();

  struct SchemaOwner {
    std::shared_ptr<arrow::Field> field;
  };
  auto owned = std::make_shared<SchemaOwner>(SchemaOwner{arrow::field(
      "pairs",
      arrow::struct_({arrow::field("nested", arrow::struct_({arrow::field(
                                                 "value", arrow::int32())})),
                      arrow::field("other", arrow::int32())}))});
  std::weak_ptr<SchemaOwner> weak = owned;
  std::shared_ptr<arrow::Field> projected(owned, owned->field.get());

  std::shared_ptr<arrow::Array> child;
  size_t reader_live = 0;
  {
    auto decoded = OpenProjectedParquetColumn(
        encoded.file, projected, *encoded.metadata->schema(),
        {encoded.chunk(0, 0), encoded.chunk(0, 1)}, 3, pool, pool);
    ASSERT_TRUE(decoded.ok()) << decoded.status();
    reader_live = budget.external_used();
    ASSERT_GT(reader_live, baseline);
    projected.reset();
    owned.reset();
    auto batch = (*decoded)->next_rows(3);
    ASSERT_TRUE(batch.ok()) << batch.status();
    ASSERT_TRUE(*batch);
    const auto &parent = static_cast<const arrow::StructArray &>(**batch);
    child = arrow::MakeArray(parent.field(0)->Slice(1, 1)->data()->Copy());
  }

  const auto child_live = budget.external_used();
  EXPECT_GE(child_live, baseline);
  EXPECT_LT(child_live, reader_live);
  ASSERT_FALSE(weak.expired());
  const auto &published = static_cast<const arrow::StructArray &>(*child);
  ASSERT_EQ(published.type()->field(0)->name(), "value");
  const auto &published_values =
      static_cast<const arrow::Int32Array &>(*published.field(0));
  ASSERT_EQ(published_values.length(), 1);
  EXPECT_EQ(published_values.Value(0), 12);
  child.reset();
  EXPECT_TRUE(weak.expired());
  EXPECT_EQ(budget.external_used(), baseline);
}

TEST(ParquetColumnDecode, IdleLeafAllowanceFollowsCursorAndIgnoresFieldNames) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(budget.init(32UL << 20), 0);
  const auto external = budget.external_used();
  auto type = arrow::utf8();
  arrow::ProxyMemoryPool output(arrow::default_memory_pool());
  arrow::ProxyMemoryPool pages(arrow::default_memory_pool());
  size_t plain_charge = 0;
  for (bool nested : {false, true}) {
    auto expected = Sample(type, "parquet", nested).ValueOrDie();
    for (size_t name_bytes : {1, 4096}) {
      auto field = arrow::field(std::string(name_bytes, 'n'), expected->type());
      auto file = Encode(field, expected).ValueOrDie();
      const auto rows = file.metadata->RowGroup(0)->num_rows();
      auto cursor = ParquetLeafDecoder::Open(
          file.file, type, *file.metadata->schema()->Column(0), file.chunk(0),
          rows, &output, &pages);
      ASSERT_TRUE(cursor.ok()) << cursor.status();
      const auto charged = budget.external_used() - external;
      ASSERT_GT(charged, 0u);
      if (!plain_charge) plain_charge = charged;
      EXPECT_EQ(charged, plain_charge);
      EXPECT_EQ(output.bytes_allocated(), 0);
      EXPECT_EQ(pages.bytes_allocated(), 0);
      cursor->reset();
      EXPECT_EQ(budget.external_used(), external);
    }
  }

  if (!parquet::IsCodecSupported(parquet::Compression::GZIP)) return;
  auto expected = Sample(type, "gzip", false).ValueOrDie();
  auto field = arrow::field("gzip", expected->type());
  auto file = Encode(field, expected, 19, false, parquet::Compression::GZIP)
                  .ValueOrDie();
  const auto open = [&] {
    return ParquetLeafDecoder::Open(
        file.file, type, *file.metadata->schema()->Column(0), file.chunk(0),
        file.metadata->RowGroup(0)->num_rows(), &output, &pages);
  };
  constexpr size_t kLessThanGzipPeak = 128UL << 10;
  {
    ASSERT_GT(budget.available(), kLessThanGzipPeak);
    const auto held = budget.available() - kLessThanGzipPeak;
    ASSERT_TRUE(budget.try_charge_workspace_plan(held));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(held); });
    ailego::MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto refused = open();
    EXPECT_TRUE(refused.status().IsOutOfMemory());
    EXPECT_TRUE(immediate.denied());
  }
  {
    const auto limit = budget.process_rss_limit();
    auto restore = ailego::ScopeGuard::Make(
        [&] { EXPECT_TRUE(budget.configure_process_rss_limit(limit)); });
    ASSERT_TRUE(budget.configure_process_rss_limit(1));
    ailego::MemoryLimitPool::ScopedNoAdmissionWait immediate;
    auto refused = open();
    EXPECT_TRUE(refused.status().IsOutOfMemory());
    EXPECT_FALSE(IsParquetAllocationLimit(refused.status()));
    EXPECT_TRUE(immediate.denied());
  }
  auto cursor = open();
  ASSERT_TRUE(cursor.ok()) << cursor.status();
  const auto gzip_charge = budget.external_used() - external;
  EXPECT_GT(gzip_charge, plain_charge);
  EXPECT_LT(gzip_charge, kLessThanGzipPeak);
  {
    auto decoded = (*cursor)->next_rows(3);
    ASSERT_TRUE(decoded.ok()) << decoded.status();
    EXPECT_TRUE(decoded->values->Equals(expected->Slice(0, 3)));
  }
  cursor->reset();
  EXPECT_EQ(budget.external_used(), external);
  EXPECT_EQ(output.bytes_allocated(), 0);
  EXPECT_EQ(pages.bytes_allocated(), 0);
}

}  // namespace
}  // namespace zvec::detail
