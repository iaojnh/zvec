// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <string>
#include <string_view>
#include <vector>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/util/compression.h>
#include <gtest/gtest.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <parquet/file_reader.h>
#include "db/index/storage/bounded_parquet_file.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::detail {
namespace {

parquet::Compression::type FixtureCodec() {
  for (const auto codec :
       {parquet::Compression::GZIP, parquet::Compression::SNAPPY,
        parquet::Compression::ZSTD}) {
    if (arrow::util::Codec::IsAvailable(codec)) return codec;
  }
  return parquet::Compression::UNCOMPRESSED;
}

struct Fixture {
  std::string data;
  std::shared_ptr<parquet::FileMetaData> metadata;

  std::shared_ptr<arrow::io::BufferReader> Open() const {
    return std::make_shared<arrow::io::BufferReader>(
        arrow::Buffer::FromString(data));
  }
};

arrow::Result<Fixture> WriteFile(const std::string &creator, bool compressed_v2,
                                 bool dictionary = false) {
  constexpr size_t kRows = 512;
  auto schema = arrow::schema({arrow::field("encoded", arrow::int64(), false),
                               arrow::field("other", arrow::int64(), false)});
  std::vector<int64_t> encoded(kRows, 17), other(kRows);
  for (size_t i = 0; i < kRows; ++i) other[i] = i + 100;
  arrow::Int64Builder left, right;
  ARROW_RETURN_NOT_OK(left.AppendValues(encoded));
  ARROW_RETURN_NOT_OK(right.AppendValues(other));
  ARROW_ASSIGN_OR_RAISE(auto a, left.Finish());
  ARROW_ASSIGN_OR_RAISE(auto b, right.Finish());
  auto table = arrow::Table::Make(schema, {std::move(a), std::move(b)});

  parquet::WriterProperties::Builder properties;
  properties.created_by(creator)
      ->disable_dictionary()
      ->disable_statistics()
      ->disable_write_page_index();
  if (compressed_v2) {
    properties.data_page_version(parquet::ParquetDataPageVersion::V2)
        ->compression("encoded", FixtureCodec());
  } else if (dictionary) {
    properties.enable_dictionary("encoded");
  }
  ARROW_ASSIGN_OR_RAISE(auto sink, arrow::io::BufferOutputStream::Create());
  ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
      *table, arrow::default_memory_pool(), sink, kRows, properties.build()));
  ARROW_ASSIGN_OR_RAISE(auto buffer, sink->Finish());
  auto file = std::make_shared<arrow::io::BufferReader>(buffer);
  auto metadata = parquet::ParquetFileReader::Open(file)->metadata();
  return Fixture{buffer->ToString(), std::move(metadata)};
}

std::string PositiveCompactI64(int64_t value) {
  auto wire = static_cast<uint64_t>(value) << 1;
  std::string output;
  while (wire >= 128) {
    output.push_back(static_cast<char>((wire & 127) | 128));
    wire >>= 7;
  }
  output.push_back(static_cast<char>(wire));
  return output;
}

void ShortenRecordedChunk(Fixture &file) {
  const auto group = file.metadata->RowGroup(0);
  const auto column = group->ColumnChunk(0);
  // Reproduce the recorded extent missing its last few bytes.
  constexpr auto kMissingBytes = 12;
  const auto old_size = PositiveCompactI64(column->total_compressed_size());
  ASSERT_GT(column->total_compressed_size(), kMissingBytes);
  const auto new_size =
      PositiveCompactI64(column->total_compressed_size() - kMissingBytes);
  ASSERT_EQ(old_size.size(), new_size.size());
  constexpr char kIncreasingI64Field = '\x16';
  std::string field_prefix(1, kIncreasingI64Field);
  field_prefix += PositiveCompactI64(column->total_uncompressed_size());
  field_prefix += kIncreasingI64Field;
  const auto footer = file.data.size() - 8 - file.metadata->size();
  // Field 9 follows compressed size (field 7) in this fixture. Its
  // data-page location distinguishes the two similarly sized plain columns.
  const auto signature = field_prefix + old_size + '\x26' +
                         PositiveCompactI64(column->data_page_offset());
  auto at = file.data.find(signature, footer);
  ASSERT_NE(at, std::string::npos);
  ASSERT_EQ(file.data.find(signature, at + 1), std::string::npos);
  file.data.replace(at + field_prefix.size(), old_size.size(), new_size);
}

void MarkCompressedV2PageUncompressed(Fixture &file) {
  const auto group = file.metadata->RowGroup(0);
  const auto column = group->ColumnChunk(0);
  ASSERT_FALSE(column->has_dictionary_page());
  ASSERT_EQ(column->compression(), FixtureCodec());
  const auto start = static_cast<size_t>(column->data_page_offset());
  // With a required leaf, the zero repetition-level byte length (field 6)
  // immediately precedes the true is_compressed bool (field 7).
  const std::string_view fields("\x15\0\x11", 3);
  const auto at = file.data.find(fields, start);
  ASSERT_NE(at, std::string::npos);
  ASSERT_LT(at - start, 64u);
  file.data[at + fields.size() - 1] = '\x12';
}

arrow::Result<std::shared_ptr<arrow::Table>> ReadBounded(const Fixture &fixture,
                                                         int column) {
  auto *pool = GetParquetMemoryPool().get();
  ARROW_ASSIGN_OR_RAISE(auto file,
                        BoundedParquetFile::Open(fixture.Open(), pool));
  ARROW_ASSIGN_OR_RAISE(auto reader, file->OpenRowGroup(0, {column}, pool));
  return reader->ToTable();
}

void ExpectArrowValues(const Fixture &fixture, int column) {
  auto reference =
      parquet::arrow::OpenFile(fixture.Open(), arrow::default_memory_pool());
  ASSERT_TRUE(reference.ok()) << reference.status();
  std::shared_ptr<arrow::Table> expected;
  auto status = (*reference)->ReadRowGroup(0, {column}, &expected);
  ASSERT_TRUE(status.ok()) << status;
  auto actual = ReadBounded(fixture, column);
  ASSERT_TRUE(actual.ok()) << actual.status();
  EXPECT_TRUE((*actual)->Equals(*expected));
}

TEST(ParquetWriterCompatibility, LegacyChunkTailStopsBeforeNextColumn) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(128UL << 20));
  for (const bool dictionary : {true, false}) {
    SCOPED_TRACE(dictionary);
    auto written = WriteFile("parquet-mr version 1.2.8 (build fixture)", false,
                             dictionary);
    ASSERT_TRUE(written.ok()) << written.status();
    const auto column = written->metadata->RowGroup(0)->ColumnChunk(0);
    ASSERT_EQ(column->has_dictionary_page(), dictionary);
    ASSERT_NO_FATAL_FAILURE(ShortenRecordedChunk(*written));
    ExpectArrowValues(*written, 0);
    ExpectArrowValues(*written, 1);
  }
}

TEST(ParquetWriterCompatibility, LegacyV2WithLongBuildNameUsesCompression) {
  if (FixtureCodec() == parquet::Compression::UNCOMPRESSED) GTEST_SKIP();
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(128UL << 20));
  const auto creator =
      "parquet-cpp version 1.5.0 (build " + std::string(5000, 'x') + ")";
  auto written = WriteFile(creator, true);
  ASSERT_TRUE(written.ok()) << written.status();
  ASSERT_NO_FATAL_FAILURE(MarkCompressedV2PageUncompressed(*written));
  ExpectArrowValues(*written, 0);
  ExpectArrowValues(*written, 1);
}

TEST(ParquetWriterCompatibility, UnknownVersionAffectsOnlyAmbiguousV2Pages) {
  if (FixtureCodec() == parquet::Compression::UNCOMPRESSED) GTEST_SKIP();
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(128UL << 20));
  // At the 4 KiB boundary the application name can itself be incomplete.
  for (const auto leading_spaces : {size_t{5000}, size_t{4096 - 8}}) {
    SCOPED_TRACE(leading_spaces);
    auto written = WriteFile(
        std::string(leading_spaces, ' ') + "parquet-cpp version 1.5.0", true);
    ASSERT_TRUE(written.ok()) << written.status();
    ExpectArrowValues(*written, 0);
    ASSERT_NO_FATAL_FAILURE(MarkCompressedV2PageUncompressed(*written));

    auto compressed = ReadBounded(*written, 0);
    EXPECT_TRUE(compressed.status().IsNotImplemented()) << compressed.status();
    ExpectArrowValues(*written, 1);
  }
}

}  // namespace
}  // namespace zvec::detail
