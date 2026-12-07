// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <ailego/utility/memory_helper.h>
#include <arrow/api.h>
#include <arrow/array/builder_binary.h>
#include <arrow/buffer.h>
#include <arrow/io/api.h>
#include <gtest/gtest.h>
#include <parquet/arrow/writer.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/managed_arrow.h"
#include "db/index/storage/bufferpool_forward_store.h"
#include "db/index/storage/parquet_managed_reader.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::detail {
struct ParquetReadAdmissionTestAccess {
  static bool WaitForQueueSize(size_t expected) {
    auto &admission = ParquetReadAdmission::instance();
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    do {
      {
        std::lock_guard lock(admission.mutex_);
        size_t queued = 0;
        for (auto *waiter = admission.head_; waiter; waiter = waiter->next) {
          ++queued;
        }
        if (queued == expected) return true;
      }
      std::this_thread::yield();
    } while (Clock::now() < deadline);
    return false;
  }
};
}  // namespace zvec::detail

namespace zvec {
namespace {

TEST(ParquetMemoryPoolShrink, CompletesStringBuilderWithoutAdditionalBacking) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(budget.init(64UL << 20), 0);
  ASSERT_TRUE(budget.configure_process_rss_limit(0));

  for (auto [first_size, second_size] :
       {std::pair{3000, 1024}, std::pair{12000, 4000}}) {
    SCOPED_TRACE(first_size);
    detail::ParquetMemoryPool pool(arrow::default_memory_pool(), true);
    const std::string first(first_size, 'a');
    const std::string second(second_size, 'b');
    arrow::StringBuilder builder(&pool);
    auto status = builder.Append(first);
    ASSERT_TRUE(status.ok()) << status.ToString();
    status = builder.Append(second);
    ASSERT_TRUE(status.ok()) << status.ToString();
    ASSERT_GT(builder.value_data_capacity(), first_size + second_size);
    const auto *data = builder.value_data();
    const auto charged = pool.charged_bytes();

    constexpr size_t kHeadroom = 4096;
    ASSERT_GT(budget.capacity(), budget.used() + kHeadroom);
    const size_t held = budget.capacity() - budget.used() - kHeadroom;
    ASSERT_TRUE(budget.try_charge_workspace_plan(held));
    auto release =
        ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(held); });

    std::shared_ptr<arrow::StringArray> result;
    status = builder.Finish(&result);
    ASSERT_TRUE(status.ok()) << status.ToString();
    ASSERT_EQ(result->length(), 2);
    EXPECT_EQ(result->GetView(0), first);
    EXPECT_EQ(result->GetView(1), second);
    EXPECT_EQ(result->value_data()->data(), data);
    EXPECT_GT(pool.charged_bytes(), 0u);
    EXPECT_LE(pool.charged_bytes(), charged);
    result.reset();
    EXPECT_EQ(pool.charged_bytes(), 0u);
    EXPECT_EQ(pool.bytes_allocated(), 0);
  }
}

#if (defined(__linux__) && !defined(__ANDROID__)) || defined(__APPLE__)
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#if !defined(__APPLE__) || TARGET_OS_OSX
TEST(ParquetRssAdmissionTest, ResidentDecodeBufferWitnessesSharedBacking) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(512 * kMiB));
  ASSERT_TRUE(budget.configure_process_rss_limit(512 * kMiB));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(budget.configure_process_rss_limit(0)); });
  auto pool = detail::GetParquetMemoryPool();

  constexpr size_t kFirstBytes = 64 * kMiB;
  auto first = arrow::AllocateResizableBuffer(kFirstBytes, pool.get());
  ASSERT_TRUE(first.ok()) << first.status().ToString();
  // Make the complete payload resident before resetting the RSS observation.
  volatile uint8_t *pages = (*first)->mutable_data();
  for (size_t offset = 0; offset < kFirstBytes;
       offset += ailego::MemoryHelper::PageSize()) {
    pages[offset] = 7;
  }
  const size_t rss = ailego::MemoryHelper::SelfRSS();
  ASSERT_GT(rss, kFirstBytes);
  constexpr size_t kProbeBytes = 8 * kMiB;
  ASSERT_TRUE(budget.configure_process_rss_limit(rss + 32 * kMiB));

  // The sampler must recognize the live decode mapping so its resident bytes
  // aren't included in the RSS measurement and charged as new backing.
  auto second = arrow::AllocateBuffer(kProbeBytes, pool.get());
  ASSERT_TRUE(second.ok()) << second.status().ToString();

  const size_t charged = pool->charged_bytes();
  const uint8_t *const original = (*first)->data();
  auto resized = (*first)->Resize(kFirstBytes / 2);
  ASSERT_TRUE(resized.ok()) << resized.ToString();
  EXPECT_EQ(original, (*first)->data());
  EXPECT_EQ(charged - (kFirstBytes / 2), pool->charged_bytes());
  EXPECT_EQ(7, (*first)->data()[0]);
}
#endif
#endif

TEST(ParquetReadLimit, UnsplittableRowReturnsPermanentErrorOnRepeatedScans) {
  constexpr size_t kLimit = 16UL << 20;
  const std::string path = "parquet_read_limit_test.parquet";
  struct Cleanup {
    const std::string &path;
    ~Cleanup() {
      std::filesystem::remove(path);
    }
  } cleanup{path};
  {
    arrow::StringBuilder values;
    ASSERT_TRUE(values.Append("valid").ok());
    ASSERT_TRUE(values.Append(std::string(kLimit + 1024, 'z')).ok());
    auto array = values.Finish();
    ASSERT_TRUE(array.ok());
    auto table = arrow::Table::Make(
        arrow::schema({arrow::field("value", arrow::utf8())}), {*array});
    auto output = arrow::io::FileOutputStream::Open(path);
    ASSERT_TRUE(output.ok());
    auto properties =
        parquet::WriterProperties::Builder().disable_dictionary()->build();
    // Write two row groups so the first read can succeed independently.
    auto written = parquet::arrow::WriteTable(
        *table, arrow::default_memory_pool(), *output, 1, properties);
    ASSERT_TRUE(written.ok()) << written.ToString();
    ASSERT_TRUE((*output)->Close().ok());
  }
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(kLimit));
  ASSERT_TRUE(budget.configure_process_rss_limit(1UL << 30));
  BufferPoolForwardStore store(path);
  ASSERT_TRUE(store.open().ok());
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto scan = store.scan({"value"});
    ASSERT_NE(nullptr, scan);
    std::shared_ptr<arrow::RecordBatch> first;
    ASSERT_TRUE(scan->ReadNext(&first).ok());
    ASSERT_NE(nullptr, first);
    ASSERT_EQ(1, first->num_rows());
    EXPECT_EQ("valid",
              static_cast<const arrow::StringArray &>(*first->column(0))
                  .GetString(0));
    first.reset();
    // A confirmed single-row refusal survives the reader and maps to the
    // same nonretryable classification at each public query boundary.
    auto status = scan->ReadNext(&first);
    ASSERT_TRUE(detail::IsParquetRowLimit(status)) << status.ToString();
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, detail::ReadStatusCode(status));
    const auto repeated = scan->ReadNext(&first);
    EXPECT_TRUE(detail::IsParquetRowLimit(repeated)) << repeated.ToString();
    EXPECT_EQ(nullptr, first);
  }
}

TEST(ParquetReadLimit, SplitsLaterBatchWithoutRepeatingDeliveredRows) {
  const std::string path = "parquet_read_limit_batch.parquet";
  struct Cleanup {
    const std::string &path;
    ~Cleanup() {
      std::filesystem::remove(path);
    }
  } cleanup{path};
  constexpr int kBatchRows = 256;
  constexpr int kRows = 2 * kBatchRows;
  const std::string value(128000, 'z');
  {
    arrow::StringBuilder values;
    arrow::Int32Builder ordinals;
    for (int row = 0; row < kRows; ++row) {
      ASSERT_TRUE(values.Append(row < kBatchRows ? "small" : value).ok());
      ASSERT_TRUE(ordinals.Append(row).ok());
    }
    auto array = values.Finish();
    ASSERT_TRUE(array.ok());
    auto ids = ordinals.Finish();
    ASSERT_TRUE(ids.ok());
    auto table = arrow::Table::Make(
        arrow::schema({arrow::field("value", arrow::utf8()),
                       arrow::field("ordinal", arrow::int32())}),
        {*array, *ids});
    auto output = arrow::io::FileOutputStream::Open(path);
    ASSERT_TRUE(output.ok());
    ASSERT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(),
                                           *output, kRows)
                    .ok());
    ASSERT_TRUE((*output)->Close().ok());
  }
  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(16UL << 20));
  ASSERT_TRUE(budget.configure_process_rss_limit(1UL << 30));
  auto *pool = detail::GetParquetMemoryPool().get();
  parquet::arrow::FileReaderBuilder builder;
  ASSERT_TRUE(
      builder.OpenFile(path, false, parquet::ReaderProperties(pool)).ok());
  auto file = builder.memory_pool(pool)->Build();
  ASSERT_TRUE(file.ok());
  auto reader =
      detail::BudgetedParquetBatchReader::Make(**file, 0, {0, 1}, kBatchRows);
  ASSERT_TRUE(reader.ok()) << reader.status();
  int64_t delivered = 0;
  for (;;) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = (*reader)->ReadNext(&batch);
    ASSERT_TRUE(status.ok()) << status;
    if (!batch) break;
    // The first multirow batch was returned before the wider values forced
    // the same row group to reopen at the smallest decode size.
    EXPECT_EQ(delivered == 0 ? kBatchRows : 1, batch->num_rows());
    const auto &ids = static_cast<const arrow::Int32Array &>(*batch->column(1));
    const auto &strings =
        static_cast<const arrow::StringArray &>(*batch->column(0));
    for (int64_t index = 0; index < batch->num_rows(); ++index) {
      EXPECT_EQ(delivered + index, ids.Value(index));
      EXPECT_EQ(delivered < kBatchRows ? "small" : value,
                strings.GetView(index));
    }
    delivered += batch->num_rows();
  }
  EXPECT_EQ(kRows, delivered);
}

class FailNextParquetAllocation final : public arrow::ProxyMemoryPool {
 public:
  FailNextParquetAllocation() : ProxyMemoryPool(arrow::default_memory_pool()) {}
  void arm(int64_t min_size = 1, bool hard_limit = false) {
    min_size_ = min_size;
    hard_limit_ = hard_limit;
    attempts = 0;
  }

  arrow::Status Allocate(int64_t size, int64_t alignment,
                         uint8_t **out) override {
    ARROW_RETURN_NOT_OK(check(size));
    return ProxyMemoryPool::Allocate(size, alignment, out);
  }
  arrow::Status Reallocate(int64_t previous, int64_t size, int64_t alignment,
                           uint8_t **out) override {
    ARROW_RETURN_NOT_OK(check(size));
    return ProxyMemoryPool::Reallocate(previous, size, alignment, out);
  }
  int attempts{0};

 private:
  arrow::Status check(int64_t size) {
    if (min_size_ > 0 && size >= min_size_ && ++attempts == 1) {
      if (hard_limit_)
        return detail::ParquetAllocationExceedsLimit(size, min_size_ - 1);
      return arrow::Status::OutOfMemory("injected allocation failure");
    }
    return arrow::Status::OK();
  }
  int64_t min_size_{0};
  bool hard_limit_{false};
};

TEST(ParquetReadLimit, DoesNotRetryOneRowOrLoseEmptyRowGroup) {
  arrow::StringBuilder values;
  ASSERT_TRUE(values.Append("single").ok());
  auto array = values.Finish();
  ASSERT_TRUE(array.ok());
  auto table = arrow::Table::Make(
      arrow::schema({arrow::field("value", arrow::utf8())}), {*array});
  auto output = arrow::io::BufferOutputStream::Create();
  ASSERT_TRUE(output.ok());
  auto writer = parquet::arrow::FileWriter::Open(
      *table->schema(), arrow::default_memory_pool(), *output);
  ASSERT_TRUE(writer.ok());
  ASSERT_TRUE((*writer)->WriteTable(*table->Slice(0, 0), 1).ok());
  ASSERT_TRUE((*writer)->WriteTable(*table, 1).ok());
  ASSERT_TRUE((*writer)->Close().ok());
  auto data = (*output)->Finish();
  ASSERT_TRUE(data.ok());
  FailNextParquetAllocation pool;
  parquet::arrow::FileReaderBuilder builder;
  ASSERT_TRUE(builder
                  .Open(std::make_shared<arrow::io::BufferReader>(*data),
                        parquet::ReaderProperties(&pool))
                  .ok());
  auto file = builder.memory_pool(&pool)->Build();
  ASSERT_TRUE(file.ok());
  ASSERT_EQ(2, (*file)->num_row_groups());
  auto empty = detail::BudgetedParquetBatchReader::Make(**file, 0, {0}, 256);
  ASSERT_TRUE(empty.ok());
  EXPECT_EQ(1, (*file)->properties().batch_size());
  std::shared_ptr<arrow::RecordBatch> batch;
  do {
    ASSERT_TRUE((*empty)->ReadNext(&batch).ok());
    if (batch) EXPECT_EQ(0, batch->num_rows());
  } while (batch);
  auto reader = detail::BudgetedParquetBatchReader::Make(**file, 1, {0}, 256);
  ASSERT_TRUE(reader.ok());
  EXPECT_EQ(1, (*file)->properties().batch_size());
  pool.arm();
  auto failed = (*reader)->ReadNext(&batch);
  EXPECT_TRUE(failed.IsOutOfMemory()) << failed;
  EXPECT_EQ(nullptr, batch);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, detail::ReadStatusCode(failed));
  // A new operation can make progress once this transient fault clears.
  auto retry = detail::BudgetedParquetBatchReader::Make(**file, 1, {0}, 256);
  ASSERT_TRUE(retry.ok());
  ASSERT_TRUE((*retry)->ReadNext(&batch).ok());
  ASSERT_NE(nullptr, batch);
  ASSERT_EQ(1, batch->num_rows());
  EXPECT_EQ(
      "single",
      static_cast<const arrow::StringArray &>(*batch->column(0)).GetView(0));
}

TEST(ParquetReadLimit, RequestsRefusedDictionaryPageOnceAtAnyBatchSize) {
  constexpr int kRows = 32;
  constexpr int64_t kPageThreshold = 256 * 1024;
  arrow::StringBuilder values;
  for (int row = 0; row < kRows; ++row) {
    ASSERT_TRUE(
        values.Append(std::string(16384, static_cast<char>('A' + row))).ok());
  }
  auto array = values.Finish();
  ASSERT_TRUE(array.ok());
  auto table = arrow::Table::Make(
      arrow::schema({arrow::field("value", arrow::utf8())}), {*array});
  auto output = arrow::io::BufferOutputStream::Create();
  ASSERT_TRUE(output.ok());
  ASSERT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(),
                                         *output, kRows)
                  .ok());
  auto data = (*output)->Finish();
  ASSERT_TRUE(data.ok());
  for (bool hard_limit : {false, true}) {
    FailNextParquetAllocation backing;
    detail::ParquetPageMemoryPool pages(&backing);
    parquet::ReaderProperties properties(&pages);
    properties.enable_buffered_stream();
    properties.set_buffer_size(4096);
    parquet::arrow::FileReaderBuilder builder;
    ASSERT_TRUE(
        builder
            .Open(std::make_shared<arrow::io::BufferReader>(*data), properties)
            .ok());
    parquet::ArrowReaderProperties output_properties(/*use_threads=*/false);
    output_properties.set_pre_buffer(false);
    auto file = builder.properties(output_properties)->Build();
    ASSERT_TRUE(file.ok());
    auto group = (*file)->parquet_reader()->metadata()->RowGroup(0);
    ASSERT_TRUE(group->ColumnChunk(0)->has_dictionary_page());
    auto reader =
        detail::BudgetedParquetBatchReader::Make(**file, 0, {0}, kRows);
    ASSERT_TRUE(reader.ok());
    backing.arm(kPageThreshold, hard_limit);
    std::shared_ptr<arrow::RecordBatch> batch;
    auto status = (*reader)->ReadNext(&batch);
    EXPECT_EQ(hard_limit ? StatusCode::INVALID_ARGUMENT
                         : StatusCode::RESOURCE_EXHAUSTED,
              detail::ReadStatusCode(status))
        << status;
    EXPECT_EQ(nullptr, batch);
    EXPECT_EQ(1, backing.attempts);
    EXPECT_EQ(kRows, (*file)->properties().batch_size());
  }
}

class DictionaryPageBarrier final : public arrow::ProxyMemoryPool {
 public:
  DictionaryPageBarrier(arrow::MemoryPool *pool, int64_t minimum)
      : ProxyMemoryPool(pool), minimum_(minimum) {}

  arrow::Status Allocate(int64_t size, int64_t alignment,
                         uint8_t **out) override {
    ARROW_RETURN_NOT_OK(ProxyMemoryPool::Allocate(size, alignment, out));
    if (size >= minimum_) {
      std::unique_lock lock(mutex_);
      ++pages_;
      ready_.notify_all();
      if (pages_ == 1 && !ready_.wait_for(lock, std::chrono::seconds(2),
                                          [&] { return pages_ >= 2; })) {
        timed_out_ = true;
      }
    }
    return arrow::Status::OK();
  }

  int pages() const {
    return pages_;
  }
  bool timed_out() const {
    return timed_out_;
  }

 private:
  const int64_t minimum_;
  std::mutex mutex_;
  std::condition_variable ready_;
  int pages_{0};
  bool timed_out_{false};
};

TEST(ParquetReadLimit, CompetingReadersReleasePartialDictionariesBeforeRetry) {
  constexpr int kRowsPerGroup = 32;
  constexpr int64_t kValueBytes = 64 * 1024;
  constexpr int64_t kDictionaryBytes = kRowsPerGroup * kValueBytes;
  arrow::StringBuilder values;
  for (int row = 0; row < 2 * kRowsPerGroup; ++row) {
    ASSERT_TRUE(
        values.Append(std::to_string(row) + std::string(kValueBytes, 'z'))
            .ok());
  }
  auto array = values.Finish();
  ASSERT_TRUE(array.ok());
  auto table = arrow::Table::Make(
      arrow::schema({arrow::field("value", arrow::utf8())}), {*array});
  auto output = arrow::io::BufferOutputStream::Create();
  ASSERT_TRUE(output.ok());
  auto props = parquet::WriterProperties::Builder()
                   .enable_dictionary()
                   ->compression(parquet::Compression::UNCOMPRESSED)
                   ->dictionary_pagesize_limit(2 * kDictionaryBytes)
                   ->build();
  ASSERT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(),
                                         *output, kRowsPerGroup, props)
                  .ok());
  auto data = (*output)->Finish();
  ASSERT_TRUE(data.ok());

  auto &budget = ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, budget.init(16UL << 20));
  ASSERT_TRUE(budget.configure_process_rss_limit(1UL << 30));
  // Two encoded dictionaries or one complete decode fit. A third dictionary-
  // sized buffer cannot be allocated while both readers hold their pages.
  constexpr size_t kHeadroom = 5UL << 20;
  const auto available =
      budget.capacity() - std::max(budget.used(), budget.committed());
  ASSERT_GT(available, kHeadroom);
  const size_t held = available - kHeadroom;
  ASSERT_TRUE(budget.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { budget.release_workspace_plan(held); });
  auto pool = detail::GetParquetMemoryPool();
  DictionaryPageBarrier pages(pool->page_pool(), kDictionaryBytes);
  auto read =
      [&](int group) -> arrow::Result<std::shared_ptr<arrow::RecordBatch>> {
    parquet::ReaderProperties props(&pages);
    props.enable_buffered_stream();
    props.set_buffer_size(4096);
    parquet::arrow::FileReaderBuilder builder;
    ARROW_RETURN_NOT_OK(
        builder.Open(std::make_shared<arrow::io::BufferReader>(*data), props));
    parquet::ArrowReaderProperties output_props(/*use_threads=*/false);
    output_props.set_pre_buffer(false);
    ARROW_ASSIGN_OR_RAISE(
        auto file,
        builder.memory_pool(pool.get())->properties(output_props)->Build());
    if (!file->parquet_reader()
             ->metadata()
             ->RowGroup(group)
             ->ColumnChunk(0)
             ->has_dictionary_page()) {
      return arrow::Status::Invalid(
          "Expected a dictionary page in the test input");
    }
    ARROW_ASSIGN_OR_RAISE(auto reader, detail::BudgetedParquetBatchReader::Make(
                                           *file, group, {0}, 1));
    return reader->Next();
  };
  auto first = std::async(std::launch::async, read, 0);
  auto second = std::async(std::launch::async, read, 1);
  auto a = first.get();
  auto b = second.get();
  EXPECT_FALSE(pages.timed_out());
  EXPECT_GT(pages.pages(), 2);
  ASSERT_TRUE(a.ok()) << a.status();
  ASSERT_TRUE(b.ok()) << b.status();
  ASSERT_NE(nullptr, *a);
  ASSERT_NE(nullptr, *b);
  EXPECT_TRUE((*a)->column(0)->Equals((*array)->Slice(0, 1)));
  EXPECT_TRUE((*b)->column(0)->Equals((*array)->Slice(kRowsPerGroup, 1)));
}

using namespace std::chrono_literals;
using Turn = detail::ParquetReadAdmission::Turn;
using Clock = std::chrono::steady_clock;

class AdmissionEvent {
 public:
  void signal() {
    std::lock_guard lock(mutex_);
    signalled_ = true;
    changed_.notify_all();
  }

  bool wait() {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, 3s, [&] { return signalled_; });
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool signalled_{false};
};

TEST(ParquetReadAdmissionTest, HealthyReadsNeedNoTurn) {
  const auto deadline = Clock::now() + 2s;
  Turn first(deadline);
  EXPECT_EQ(deadline, first.deadline());
  EXPECT_FALSE(first.contended());
  auto second = std::async(std::launch::async, [] {
    Turn turn;
    return turn.contended();
  });
  EXPECT_FALSE(second.get());

  EXPECT_TRUE(first.acquire());
  EXPECT_TRUE(first.acquire());
  EXPECT_EQ(deadline, first.deadline());
  auto blocked = std::async(std::launch::async, [] {
    Turn turn;
    return turn.contended();
  });
  EXPECT_TRUE(blocked.get());
}

TEST(ParquetReadAdmissionTest, DefaultDeadlineStartsAtFirstAcquire) {
  Turn turn;
  EXPECT_EQ(Clock::time_point::max(), turn.deadline());
  EXPECT_FALSE(turn.contended());
  EXPECT_EQ(Clock::time_point::max(), turn.deadline());

  const auto before_acquire = Clock::now();
  ASSERT_TRUE(turn.acquire());
  const auto acquired_deadline = turn.deadline();
  EXPECT_GT(acquired_deadline, before_acquire);
  EXPECT_LT(acquired_deadline, Clock::time_point::max());
  EXPECT_TRUE(turn.acquire());
  EXPECT_EQ(acquired_deadline, turn.deadline());
}

TEST(ParquetReadAdmissionTest, QueuedRecoveryIsFifoAndCannotBeOvertaken) {
  std::optional<Turn> owner(std::in_place, Clock::now() + 3s);
  ASSERT_TRUE(owner->acquire());
  AdmissionEvent first_acquired;
  AdmissionEvent release_first;
  std::mutex order_mutex;
  std::vector<int> order;
  auto record = [&](int id) {
    std::lock_guard lock(order_mutex);
    order.push_back(id);
  };

  auto waiter = [&](int id) {
    Turn turn(Clock::now() + 3s);
    if (!turn.acquire()) return false;
    record(id);
    if (id == 1) {
      first_acquired.signal();
      return release_first.wait();
    }
    return true;
  };

  auto first = std::async(std::launch::async, waiter, 1);
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  auto second = std::async(std::launch::async, waiter, 2);
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(2));
  owner.reset();
  EXPECT_TRUE(first_acquired.wait());
  EXPECT_EQ(std::future_status::timeout, second.wait_for(0ms));

  auto late = std::async(std::launch::async, [&] {
    Turn turn(Clock::now() + 3s);
    if (!turn.contended() || !turn.acquire()) return false;
    record(3);
    return true;
  });
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(2));
  EXPECT_EQ(std::future_status::timeout, late.wait_for(0ms));
  release_first.signal();

  EXPECT_TRUE(first.get());
  EXPECT_TRUE(second.get());
  EXPECT_TRUE(late.get());
  EXPECT_EQ((std::vector<int>{1, 2, 3}), order);
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(0));
  EXPECT_FALSE(Turn().contended());
}

TEST(ParquetReadAdmissionTest, ExpiredWaiterIsRemovedBeforeHandoff) {
  std::optional<Turn> owner(std::in_place, Clock::now() + 3s);
  ASSERT_TRUE(owner->acquire());
  auto expiring = std::async(std::launch::async, [&] {
    const auto deadline = Clock::now() + 500ms;
    Turn turn(deadline);
    const bool acquired = turn.acquire();
    EXPECT_EQ(deadline, turn.deadline());
    return acquired;
  });
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  auto remaining = std::async(std::launch::async, [] {
    Turn turn(Clock::now() + 3s);
    return turn.acquire();
  });
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(2));
  EXPECT_EQ(std::future_status::ready, expiring.wait_for(2s));
  EXPECT_FALSE(expiring.get());
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  EXPECT_EQ(std::future_status::timeout, remaining.wait_for(0ms));
  owner.reset();
  EXPECT_TRUE(remaining.get());
  EXPECT_FALSE(Turn().contended());
}

TEST(ParquetReadAdmissionTest, CancelledHeadLeavesSiblingWaitingForHandoff) {
  using Pool = ailego::MemoryLimitPool;
  using Context = Pool::ReadAdmissionContext;
  auto request = std::make_shared<Context>();
  auto source = std::make_shared<Context>(request);
  auto first_read = std::make_shared<Context>(source);
  auto sibling_read = std::make_shared<Context>(request);
  std::optional<Turn> owner(std::in_place, Clock::now() + 3s);
  ASSERT_TRUE(owner->acquire());

  const auto acquire = [](std::shared_ptr<Context> context) {
    Pool::ScopedReadAdmission scope(std::move(context));
    Turn turn(Clock::now() + 3s);
    return turn.acquire();
  };
  auto first = std::async(std::launch::async, acquire, first_read);
  ASSERT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  auto sibling = std::async(std::launch::async, acquire, sibling_read);
  ASSERT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(2));

  source->cancel();
  EXPECT_EQ(std::future_status::ready, first.wait_for(1s));
  EXPECT_FALSE(first.get());
  EXPECT_TRUE(first_read->cancelled());
  EXPECT_FALSE(request->cancelled());
  EXPECT_FALSE(sibling_read->cancelled());
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  EXPECT_EQ(std::future_status::timeout, sibling.wait_for(0ms));

  owner.reset();
  EXPECT_TRUE(sibling.get());
  EXPECT_FALSE(Turn().contended());
}

TEST(ParquetReadAdmissionTest, CancelledAttemptDiscardsUnpublishedResources) {
  using Pool = ailego::MemoryLimitPool;
  auto context = std::make_shared<Pool::ReadAdmissionContext>();
  Pool::ScopedReadAdmission scope(context);
  int attempts = 0;
  int discards = 0;
  auto status = detail::WithParquetAdmission(
      [&] {
        ++attempts;
        context->cancel();
        return arrow::Status::OK();
      },
      [&] { ++discards; });
  EXPECT_TRUE(status.IsCancelled()) << status;
  EXPECT_EQ(attempts, 1);
  EXPECT_EQ(discards, 1);
  EXPECT_EQ(Clock::time_point::max(), context->deadline());
}

}  // namespace
}  // namespace zvec
