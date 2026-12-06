// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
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

// Apply strict read limits once the production reader has resolved projection.
class PageWindowFile final : public arrow::io::RandomAccessFile {
 public:
  explicit PageWindowFile(std::shared_ptr<arrow::io::BufferReader> source)
      : source_(std::move(source)) {}

  void set_page_windows(std::vector<arrow::io::ReadRange> windows) {
    windows_ = std::move(windows);
  }

  void reject_trailer(int64_t file_size) {
    trailer_ = file_size - 8;
  }
  size_t page_reads() const {
    return page_reads_.load(std::memory_order_relaxed);
  }
  bool closed() const override {
    return source_->closed();
  }
  arrow::Status Close() override {
    return source_->Close();
  }
  arrow::Result<int64_t> GetSize() override {
    return source_->GetSize();
  }
  arrow::Result<int64_t> Tell() const override {
    return source_->Tell();
  }
  arrow::Status Seek(int64_t pos) override {
    return source_->Seek(pos);
  }

  arrow::Result<int64_t> Read(int64_t count, void *out) override {
    ARROW_RETURN_NOT_OK(check_sequential());
    return source_->Read(count, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t count) override {
    ARROW_RETURN_NOT_OK(check_sequential());
    return source_->Read(count);
  }
  arrow::Result<int64_t> ReadAt(int64_t pos, int64_t count,
                                void *out) override {
    ARROW_RETURN_NOT_OK(check_window(pos, count));
    return source_->ReadAt(pos, count, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos,
                                                       int64_t count) override {
    ARROW_RETURN_NOT_OK(check_window(pos, count));
    return source_->ReadAt(pos, count);
  }

 private:
  arrow::Status check_sequential() const {
    if (trailer_ < 0) return arrow::Status::OK();
    return arrow::Status::IOError(
        "Sequential read while decoding projected pages");
  }
  arrow::Status check_window(int64_t pos, int64_t count) {
    if (count == 0) return arrow::Status::OK();
    if (trailer_ >= 0 && (pos >= trailer_ || count > trailer_ - pos))
      return arrow::Status::IOError("Already opened Parquet trailer requested");
    if (windows_.empty()) return arrow::Status::OK();
    constexpr int64_t kMaxRead = 64 << 10;
    for (const auto &window : windows_) {
      if (count > 0 && count <= kMaxRead && pos >= window.offset &&
          pos <= window.offset + window.length &&
          count <= window.offset + window.length - pos) {
        page_reads_.fetch_add(1, std::memory_order_relaxed);
        return arrow::Status::OK();
      }
    }
    return arrow::Status::IOError("Read outside projected page windows: ", pos,
                                  " + ", count);
  }

  std::shared_ptr<arrow::io::BufferReader> source_;
  std::vector<arrow::io::ReadRange> windows_;
  int64_t trailer_ = -1;
  std::atomic<size_t> page_reads_{0};
};

struct Fixture {
  std::string data;
  std::shared_ptr<parquet::FileMetaData> metadata;
  int64_t shortened_bytes = 0;

  std::shared_ptr<arrow::io::BufferReader> open() const {
    return std::make_shared<arrow::io::BufferReader>(
        arrow::Buffer::FromString(data));
  }

  std::vector<arrow::io::ReadRange> page_windows(const std::vector<int> &leaves,
                                                 int64_t padding,
                                                 int group_id = 0) const {
    const auto end_of_pages =
        static_cast<int64_t>(data.size()) - 8 - metadata->size();
    const auto group = metadata->RowGroup(group_id);
    std::vector<arrow::io::ReadRange> windows;
    for (const auto leaf : leaves) {
      const auto column = group->ColumnChunk(leaf);
      const auto data_start = column->data_page_offset();
      const auto dictionary_start = column->dictionary_page_offset();
      const auto start = dictionary_start >= 4 ? dictionary_start : data_start;
      const auto missing = leaf == 0 ? shortened_bytes : 0;
      const auto declared = column->total_compressed_size() - missing;
      windows.push_back(
          {start, std::min(declared + padding, end_of_pages - start)});
    }
    return windows;
  }
};

arrow::Result<Fixture> WriteFile(const std::string &creator, bool compressed_v2,
                                 bool dictionary = false, bool nested = false,
                                 int64_t rows = 512, int64_t group_rows = 512) {
  std::vector<int64_t> encoded(rows, 17), other(rows);
  for (int64_t i = 0; i < rows; ++i) other[i] = i + 100;
  arrow::Int64Builder left, right;
  ARROW_RETURN_NOT_OK(left.AppendValues(encoded));
  ARROW_RETURN_NOT_OK(right.AppendValues(other));
  ARROW_ASSIGN_OR_RAISE(auto a, left.Finish());
  ARROW_ASSIGN_OR_RAISE(auto b, right.Finish());
  std::string encoded_leaf = "encoded";
  if (nested) {
    arrow::FieldVector children{arrow::field("x", arrow::int64(), false),
                                arrow::field("y", arrow::int64(), false)};
    ARROW_ASSIGN_OR_RAISE(a, arrow::StructArray::Make({a, b}, children));
    encoded_leaf += ".x";
  }
  auto schema = arrow::schema({arrow::field("encoded", a->type(), false),
                               arrow::field("other", b->type(), false)});
  auto table = arrow::Table::Make(schema, {std::move(a), std::move(b)});

  parquet::WriterProperties::Builder properties;
  properties.created_by(creator)
      ->data_pagesize(4096)
      ->write_batch_size(256)
      ->disable_dictionary()
      ->disable_statistics()
      ->disable_write_page_index();
  if (compressed_v2) {
    properties.data_page_version(parquet::ParquetDataPageVersion::V2)
        ->compression(encoded_leaf, FixtureCodec());
  } else if (dictionary) {
    properties.enable_dictionary(encoded_leaf);
  }
  ARROW_ASSIGN_OR_RAISE(auto sink, arrow::io::BufferOutputStream::Create());
  ARROW_RETURN_NOT_OK(
      parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink,
                                 group_rows, properties.build()));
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
  file.shortened_bytes = kMissingBytes;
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

arrow::Result<std::shared_ptr<arrow::Table>> ReadBounded(
    const Fixture &fixture, int column,
    std::vector<arrow::io::ReadRange> windows = {}, int group = 0) {
  auto input = std::make_shared<PageWindowFile>(fixture.open());
  auto *pool = GetParquetMemoryPool().get();
  ARROW_ASSIGN_OR_RAISE(auto file, BoundedParquetFile::Open(input, pool));
  const bool verify_windows = !windows.empty();
  if (verify_windows) input->reject_trailer(fixture.data.size());
  ARROW_ASSIGN_OR_RAISE(auto reader,
                        file->open_row_group(group, {column}, pool));
  input->set_page_windows(std::move(windows));
  ARROW_ASSIGN_OR_RAISE(auto table, reader->ToTable());
  if (verify_windows && input->page_reads() == 0)
    return arrow::Status::Invalid("Expected projected page reads");
  return table;
}

void ExpectArrowValues(const Fixture &fixture, int column,
                       const std::vector<int> &leaves,
                       std::vector<arrow::io::ReadRange> windows = {},
                       int group = 0) {
  auto reference =
      parquet::arrow::OpenFile(fixture.open(), arrow::default_memory_pool());
  ASSERT_TRUE(reference.ok()) << reference.status();
  std::shared_ptr<arrow::Table> expected;
  auto status = (*reference)->ReadRowGroup(group, leaves, &expected);
  ASSERT_TRUE(status.ok()) << status;
  auto actual = ReadBounded(fixture, column, std::move(windows), group);
  ASSERT_TRUE(actual.ok()) << actual.status();
  EXPECT_TRUE((*actual)->Equals(*expected));
}

TEST(ParquetWriterCompatibility, LegacyChunkTailStopsBeforeNextColumn) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(128UL << 20));
  for (const bool dictionary : {true, false}) {
    SCOPED_TRACE(dictionary);
    auto written = WriteFile("parquet-mr version 1.2.8 (build fixture)", false,
                             dictionary, /*nested=*/true);
    ASSERT_TRUE(written.ok()) << written.status();
    const auto column = written->metadata->RowGroup(0)->ColumnChunk(0);
    ASSERT_EQ(column->has_dictionary_page(), dictionary);
    ASSERT_NO_FATAL_FAILURE(ShortenRecordedChunk(*written));
    constexpr int64_t kParquetMrTail = 100;
    ExpectArrowValues(*written, 0, {0, 1},
                      written->page_windows({0, 1}, kParquetMrTail));
    ExpectArrowValues(*written, 1, {2});
  }
}

TEST(ParquetWriterCompatibility, LegacyV2WithLongBuildNameUsesCompression) {
  if (FixtureCodec() == parquet::Compression::UNCOMPRESSED) GTEST_SKIP();
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(128UL << 20));
  const auto creator =
      "parquet-cpp version 1.5.0 (build " + std::string(5000, 'x') + ")";
  auto written = WriteFile(creator, true, false, /*nested=*/true);
  ASSERT_TRUE(written.ok()) << written.status();
  ASSERT_NO_FATAL_FAILURE(MarkCompressedV2PageUncompressed(*written));
  ExpectArrowValues(*written, 0, {0, 1},
                    written->page_windows({0, 1}, /*padding=*/0));
  ExpectArrowValues(*written, 1, {2});
}

TEST(ParquetWriterCompatibility, UnknownVersionAffectsOnlyAmbiguousV2Pages) {
  if (FixtureCodec() == parquet::Compression::UNCOMPRESSED) GTEST_SKIP();
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(128UL << 20));
  // At the 4 KiB boundary the application name can itself be incomplete.
  for (const auto leading_spaces : {size_t{5000}, size_t{4096 - 8}}) {
    for (const bool nested : {false, true}) {
      SCOPED_TRACE(leading_spaces);
      SCOPED_TRACE(nested);
      auto written = WriteFile(
          std::string(leading_spaces, ' ') + "parquet-cpp version 1.5.0", true,
          false, nested);
      ASSERT_TRUE(written.ok()) << written.status();
      const auto leaves = nested ? std::vector<int>{0, 1} : std::vector<int>{0};
      ExpectArrowValues(*written, 0, leaves);
      ASSERT_NO_FATAL_FAILURE(MarkCompressedV2PageUncompressed(*written));

      auto compressed = ReadBounded(*written, 0);
      EXPECT_TRUE(compressed.status().IsNotImplemented())
          << compressed.status();
      ExpectArrowValues(*written, 1, {nested ? 2 : 1});
    }
  }
}

TEST(ParquetWriterCompatibility, WideNestedProjectionReadsOnlyPageWindows) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(128UL << 20));
  auto written =
      WriteFile("parquet-cpp version 21.0.0", false, false,
                /*nested=*/true, /*rows=*/100000, /*group_rows=*/50000);
  ASSERT_TRUE(written.ok()) << written.status();
  ASSERT_EQ(2, written->metadata->num_row_groups());
  constexpr int kSecondGroup = 1;
  const auto windows =
      written->page_windows({0, 1}, /*padding=*/0, kSecondGroup);
  for (const auto &window : windows) ASSERT_GT(window.length, 256 << 10);
  ExpectArrowValues(*written, 0, {0, 1}, windows, kSecondGroup);
}

}  // namespace
}  // namespace zvec::detail
