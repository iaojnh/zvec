// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/common/parquet_read_mode.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <arrow/io/file.h>
#include <gtest/gtest.h>
#include <parquet/arrow/writer.h>
#include "db/index/storage/bounded_parquet_file.h"
#include "db/index/storage/parquet_buffer_pool.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::detail {
namespace {

TEST(ParquetReadModeTest, AcceptsOnlyExplicitModes) {
  const auto missing = ParseParquetReadMode(nullptr);
  const auto legacy = ParseParquetReadMode("legacy");
  const auto bounded = ParseParquetReadMode("bounded");
  ASSERT_TRUE(missing.ok());
  ASSERT_TRUE(legacy.ok());
  ASSERT_TRUE(bounded.ok());
  EXPECT_EQ(ParquetReadMode::kLegacy, *missing);
  EXPECT_EQ(ParquetReadMode::kLegacy, *legacy);
  EXPECT_EQ(ParquetReadMode::kBounded, *bounded);
  for (const char *value : {"", "reference", "auto", "BOUNDED"})
    EXPECT_TRUE(ParseParquetReadMode(value).status().IsInvalid()) << value;
}

#if GTEST_HAS_DEATH_TEST
bool SetMode(const char *value) {
#if defined(_WIN32)
  return _putenv_s("ZVEC_PARQUET_READER", value ? value : "") == 0;
#else
  return value ? setenv("ZVEC_PARQUET_READER", value, 1) == 0
               : unsetenv("ZVEC_PARQUET_READER") == 0;
#endif
}

int CheckPinnedMode(const char *initial, ParquetReadMode expected,
                    const char *later) {
  if (!SetMode(initial)) return 1;
  const auto first = GetParquetReadMode();
  if (!first.ok() || *first != expected || !SetMode(later)) return 1;
  const auto second = GetParquetReadMode();
  return second.ok() && *second == expected ? 0 : 1;
}

arrow::Status WriteCacheFixture(const std::string &path, int64_t offset) {
  arrow::Int64Builder values;
  for (int64_t value = 0; value < 192; ++value)
    ARROW_RETURN_NOT_OK(values.Append(offset + value));
  ARROW_ASSIGN_OR_RAISE(auto array, values.Finish());
  const auto schema = arrow::schema({arrow::field("value", arrow::int64())});
  const auto table = arrow::Table::Make(schema, {std::move(array)});
  ARROW_ASSIGN_OR_RAISE(auto output, arrow::io::FileOutputStream::Open(path));
  ARROW_RETURN_NOT_OK(parquet::arrow::WriteTable(
      *table, arrow::default_memory_pool(), output, /*chunk_size=*/64));
  return output->Close();
}

class CacheReadInput : public arrow::io::RandomAccessFile {
 public:
  explicit CacheReadInput(std::shared_ptr<arrow::io::ReadableFile> file)
      : file_(std::move(file)) {}

  arrow::Status Close() override {
    return file_->Close();
  }
  bool closed() const override {
    return file_->closed();
  }
  arrow::Result<int64_t> Tell() const override {
    return file_->Tell();
  }
  arrow::Status Seek(int64_t position) override {
    return file_->Seek(position);
  }
  arrow::Result<int64_t> GetSize() override {
    return file_->GetSize();
  }
  arrow::Result<int64_t> Read(int64_t bytes, void *out) override {
    return file_->Read(bytes, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t bytes) override {
    return file_->Read(bytes);
  }
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t bytes,
                                void *out) override {
    ARROW_RETURN_NOT_OK(allow_read());
    return file_->ReadAt(position, bytes, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position,
                                                       int64_t bytes) override {
    ARROW_RETURN_NOT_OK(allow_read());
    return file_->ReadAt(position, bytes);
  }

  std::atomic<int> read_calls{0};
  std::atomic<bool> fail_reads{false};
  std::atomic<int> failures{0};

 private:
  arrow::Status allow_read() {
    read_calls.fetch_add(1, std::memory_order_relaxed);
    if (!fail_reads.load(std::memory_order_relaxed)) return arrow::Status::OK();
    failures.fetch_add(1, std::memory_order_relaxed);
    return arrow::Status::IOError("fixture Parquet read failure");
  }

  std::shared_ptr<arrow::io::ReadableFile> file_;
};

TEST(ParquetReadModeTest, NarrowProjectionSkipsUnrelatedEqualLengthNames) {
  constexpr int columns = 128;
  const auto name = [](int i) {
    // Distinct 12-byte names with the same 32-bit FNV-1a fingerprint.
    if (i == 27) return std::string("74e489e2a4a5");
    if (i == 103) return std::string("aa5b3663be12");
    return std::to_string(100000000000LL + i);
  };
  ASSERT_EQ(ParquetFooterDirectory::NameFingerprint(name(27)),
            ParquetFooterDirectory::NameFingerprint(name(103)));
  arrow::FieldVector fields;
  std::vector<std::shared_ptr<arrow::Array>> values;
  for (int i = 0; i < columns; ++i) {
    fields.push_back(arrow::field(name(i), arrow::int32()));
    arrow::Int32Builder builder;
    ASSERT_TRUE(builder.Append(i).ok());
    values.push_back(builder.Finish().ValueOrDie());
  }
  const auto path =
      std::filesystem::temp_directory_path() /
      ("zvec-name-filter-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  auto cleanup =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove(path); });
  auto sink = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
  auto table =
      arrow::Table::Make(arrow::schema(std::move(fields)), std::move(values));
  ASSERT_TRUE(
      parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 1)
          .ok());
  ASSERT_TRUE(sink->Close().ok());
  auto source = std::make_shared<CacheReadInput>(
      arrow::io::ReadableFile::Open(path.string()).ValueOrDie());
  auto pool = GetParquetMemoryPool();
  auto file = BoundedParquetFile::Open(source, pool.get()).ValueOrDie();
  for (int i : {columns - 1, 27, 103}) {
    source->read_calls = 0;
    auto projection = file->project({name(i)}).ValueOrDie();
    EXPECT_LT(source->read_calls.load(), columns / 8);
    ASSERT_EQ(projection.columns, (std::vector<int>{i}));
    ASSERT_EQ(projection.schema->field(0)->name(), name(i));
    auto reader =
        file->open_row_group(0, projection.columns, pool.get()).ValueOrDie();
    auto batch = reader->Next().ValueOrDie();
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(
        static_cast<const arrow::Int32Array &>(*batch->column(0)).Value(0), i);
  }
  source->read_calls = 0;
  EXPECT_TRUE(file->project({"absent______"}).status().IsInvalid());
  EXPECT_LT(source->read_calls.load(), columns / 8);
}

void ExpectCacheColumn(const ParquetBufferContextHandle &handle,
                       int64_t first_value) {
  const auto *column = handle.borrowed_data();
  ASSERT_NE(nullptr, column);
  ASSERT_EQ(64, column->length());
  for (int64_t row : {int64_t{0}, int64_t{63}}) {
    const auto scalar = column->GetScalar(row);
    ASSERT_TRUE(scalar.ok()) << scalar.status();
    ASSERT_TRUE((*scalar)->is_valid);
    EXPECT_EQ(first_value + row,
              static_cast<const arrow::Int64Scalar &>(**scalar).value);
  }
}

void CheckRealCacheRead(const char *setting, bool bounded) {
  ASSERT_TRUE(SetMode(setting));
  constexpr size_t kMiB = size_t{1} << 20;
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(128 * kMiB));
  ASSERT_TRUE(budget.configure_process_rss_limit(512 * kMiB));

  const auto name =
      std::string("parquet-mode-") + setting + "-" +
      std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count());
  const std::string path = name + ".parquet";
  const std::string replacement = name + "-replacement.parquet";
  auto clean = ailego::ScopeGuard::Make([&] {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(replacement, ignored);
  });
  ASSERT_TRUE(WriteCacheFixture(path, 0).ok());
  ASSERT_TRUE(WriteCacheFixture(replacement, 1000).ok());
  auto *pool = GetParquetMemoryPool().get();
  auto opened = arrow::io::ReadableFile::Open(path, pool);
  ASSERT_TRUE(opened.ok()) << opened.status();
  auto input = std::make_shared<CacheReadInput>(std::move(*opened));

  ParquetBufferID origin(path, input, 0, 0);
  BoundedParquetFile::Ptr owner;
  if (bounded) {
    auto directory = BoundedParquetFile::Open(input, pool);
    ASSERT_TRUE(directory.ok()) << directory.status();
    owner = std::move(*directory);
    origin.bounded_metadata = owner;
  }

  auto &cache = ParquetBufferPool::get_instance();
  const auto first = origin.for_column(0, 0);
  bool attempted_cold = false;
  auto cold = owner
                  ? cache.acquire_for_read(first, *owner, true, &attempted_cold)
                  : cache.acquire_buffer_checked(first);
  ASSERT_TRUE(cold.ok()) << cold.status();
  EXPECT_EQ(bounded, attempted_cold);
  ExpectCacheColumn(*cold, 0);
  auto warm = cache.try_acquire_buffer(first);
  ASSERT_NE(nullptr, warm.borrowed_data());
  ExpectCacheColumn(warm, 0);

  const auto second = origin.for_column(0, 1);
  if (bounded) {
    auto no_fill =
        cache.acquire_for_read(second, *owner, false, &attempted_cold);
    ASSERT_TRUE(no_fill.ok()) << no_fill.status();
    EXPECT_FALSE(no_fill->borrowed_data());
    EXPECT_FALSE(attempted_cold);
    // Fail while reading the same opened file, then retry the exact same key.
    input->fail_reads.store(true, std::memory_order_relaxed);
    const auto failed_read =
        cache.acquire_for_read(second, *owner, true, &attempted_cold);
    input->fail_reads.store(false, std::memory_order_relaxed);
    EXPECT_TRUE(failed_read.status().IsIOError()) << failed_read.status();
    EXPECT_TRUE(attempted_cold);
    EXPECT_GT(input->failures.load(std::memory_order_relaxed), 0);
    auto after_io_error = cache.try_acquire_buffer(second);
    EXPECT_FALSE(after_io_error.data());

    using Pressure = ailego::ProcessRssBudget::PressureLevel;
    budget.set_memory_pressure(Pressure::kCritical);
    const auto waits = budget.stats().capacity_waits;
    const auto refused = cache.acquire_buffer_checked(second);
    EXPECT_TRUE(refused.status().IsOutOfMemory()) << refused.status();
    EXPECT_EQ(waits, budget.stats().capacity_waits);
    budget.set_memory_pressure(Pressure::kNormal);
    ASSERT_TRUE(budget.configure_process_rss_limit(512 * kMiB));
    auto absent = cache.try_acquire_buffer(second);
    EXPECT_FALSE(absent.data());
  }
  auto retry = cache.acquire_buffer_checked(second);
  ASSERT_TRUE(retry.ok()) << retry.status();
  ExpectCacheColumn(*retry, 64);

  owner.reset();
  EXPECT_TRUE(origin.bounded_metadata.expired());
  std::error_code error;
  std::filesystem::rename(replacement, path, error);
#if defined(_WIN32)
  // Windows can deny replacing an open file. The cold load must still be
  // able to recover the footer from the same descriptor without its owner.
  if (error == std::errc::permission_denied ||
      error == std::errc::device_or_resource_busy) {
    error.clear();
  }
#endif
  ASSERT_FALSE(error) << error.message();
  auto from_open_file = cache.acquire_buffer_checked(origin.for_column(0, 2));
  ASSERT_TRUE(from_open_file.ok()) << from_open_file.status();
  ExpectCacheColumn(*from_open_file, 128);
}

class ParquetReadModeDeathTest : public testing::Test {
 protected:
  void SetUp() override {
    previous_ = ::testing::FLAGS_gtest_death_test_style;
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  }

  void TearDown() override {
    ::testing::FLAGS_gtest_death_test_style = previous_;
  }

 private:
  std::string previous_;
};

TEST_F(ParquetReadModeDeathTest, EachProcessKeepsItsFirstReadMode) {
  EXPECT_EXIT(
      std::_Exit(CheckPinnedMode(nullptr, ParquetReadMode::kLegacy, "bounded")),
      ::testing::ExitedWithCode(0), "");
  EXPECT_EXIT(std::_Exit(CheckPinnedMode("legacy", ParquetReadMode::kLegacy,
                                         "bounded")),
              ::testing::ExitedWithCode(0), "");
  EXPECT_EXIT(std::_Exit(CheckPinnedMode("bounded", ParquetReadMode::kBounded,
                                         "legacy")),
              ::testing::ExitedWithCode(0), "");
}

TEST_F(ParquetReadModeDeathTest, InvalidStartupValueRemainsInvalid) {
  EXPECT_EXIT(
      {
        if (!SetMode("typographical-error")) std::_Exit(1);
        const auto first = GetParquetReadMode();
        if (!first.status().IsInvalid() || !SetMode("bounded")) std::_Exit(1);
        const auto second = GetParquetReadMode();
        std::_Exit(second.status().IsInvalid() ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(ParquetReadModeDeathTest, LegacyAndBoundedReadSameColdAndWarmValues) {
  EXPECT_EXIT(
      {
        CheckRealCacheRead("legacy", false);
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
  EXPECT_EXIT(
      {
        CheckRealCacheRead("bounded", true);
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}
#endif

}  // namespace
}  // namespace zvec::detail
