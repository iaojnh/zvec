// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/sqlengine/planner/managed_arrow_source.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/util/thread_pool.h>
#include <gtest/gtest.h>
#include "db/common/managed_arrow.h"
#include "db/index/storage/parquet_managed_reader.h"
#include "db/sqlengine/planner/plan_info.h"
#include "db/sqlengine/planner/segment_node.h"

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

namespace zvec::sqlengine {
namespace {

class AdmissionReader : public arrow::RecordBatchReader {
 public:
  using Read =
      std::function<arrow::Status(std::shared_ptr<arrow::RecordBatch> *)>;
  explicit AdmissionReader(Read read) : read_(std::move(read)) {}
  std::shared_ptr<arrow::Schema> schema() const override {
    return arrow::schema({});
  }
  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override {
    return read_(batch);
  }

 private:
  Read read_;
};

PlanInfo::Ptr AdmissionPlan(const std::shared_ptr<AdmissionReader> &source) {
  return std::make_shared<PlanInfo>(
      arrow::acero::Declaration{
          "record_batch_reader_source",
          arrow::acero::RecordBatchReaderSourceNodeOptions{source}},
      source->schema(), true);
}

void CheckReadCancellation(bool native, arrow::internal::Executor *io) {
  using Pool = ailego::MemoryLimitPool;
  using Turn = detail::ParquetReadAdmission::Turn;
  using Clock = std::chrono::steady_clock;
  auto *workers = dynamic_cast<arrow::internal::ThreadPool *>(io);
  ASSERT_NE(nullptr, workers);
  const int previous_workers = workers->GetCapacity();
  ASSERT_TRUE(workers->SetCapacity(1).ok());
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(workers->SetCapacity(previous_workers).ok()); });
  constexpr size_t capacity = 128UL << 20;
  constexpr size_t request = 1UL << 20;
  auto &pool = Pool::get_instance();
  ASSERT_EQ(0, pool.init(capacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  std::optional<Turn> holder;
  const auto occupied = std::max(pool.used(), pool.committed());
  ASSERT_GT(capacity, occupied + request / 4);
  const size_t held = capacity - occupied - request / 4;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  if (!native) {
    holder.emplace();
    ASSERT_TRUE(holder->acquire());
  }
  auto release = ailego::ScopeGuard::Make([&] {
    if (held) pool.release_workspace_plan(held);
  });
  auto waits = pool.stats().capacity_waits;
  std::promise<arrow::Status> worker_result;
  auto result = worker_result.get_future();
  std::atomic<int> attempts{0};
  auto source = std::make_shared<AdmissionReader>([&](auto *) {
    auto status = detail::WithParquetAdmission(
        [&] {
          const int call = attempts.fetch_add(1);
          if (!native && call > 0)
            return arrow::Status::Invalid("FIFO ticket granted before Close");
          auto *buffer = pool.try_acquire_workspace_buffer(request);
          if (!buffer) return arrow::Status::OutOfMemory("Allocation denied");
          pool.release_workspace_buffer(buffer);
          return arrow::Status::Invalid("Blocked allocation succeeded");
        },
        [] {});
    worker_result.set_value(status);
    return status;
  });
  auto plan = AdmissionPlan(source);
  auto opened = plan->execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  if (native) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (pool.stats().capacity_waits == waits &&
           std::chrono::steady_clock::now() < end)
      std::this_thread::yield();
    ASSERT_GT(pool.stats().capacity_waits, waits);
    ASSERT_TRUE(Turn().contended());  // This read owns the retry turn.
  } else {
    ASSERT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  }
  const auto start = Clock::now();
  auto closed = (*opened)->Close();
  const auto close_time = Clock::now() - start;
  ::testing::Test::RecordProperty(
      "close_us",
      static_cast<int>(
          std::chrono::duration_cast<std::chrono::microseconds>(close_time)
              .count()));
  EXPECT_TRUE(closed.ok()) << closed.ToString();
  ASSERT_EQ(std::future_status::ready,
            result.wait_for(std::chrono::seconds(3)));
  const auto status = result.get();
  EXPECT_TRUE(status.IsCancelled()) << status.ToString();
  ASSERT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(0));
  // Close has joined the worker without releasing our ticket or native charge.
  ASSERT_EQ(1, workers->GetCapacity());
  auto marker = io->Submit([] { return Clock::now(); });
  ASSERT_TRUE(marker.ok()) << marker.status().ToString();
  ASSERT_TRUE(marker->Wait(3));
  ASSERT_TRUE(marker->status().ok());
  ::testing::Test::RecordProperty(
      "io_available_us",
      static_cast<int>(std::chrono::duration_cast<std::chrono::microseconds>(
                           *marker->result() - start)
                           .count()));
  holder.reset();
  EXPECT_FALSE(Turn().contended());
}

void CheckParentCancellation() {
  using Pool = ailego::MemoryLimitPool;
  constexpr size_t capacity = 128UL << 20;
  constexpr size_t request = 1UL << 20;
  auto &pool = Pool::get_instance();
  ASSERT_EQ(0, pool.init(capacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  const auto occupied = std::max(pool.used(), pool.committed());
  ASSERT_GT(capacity, occupied + request / 4);
  const size_t held = capacity - occupied - request / 4;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });
  auto request_ctx = std::make_shared<Pool::ReadAdmissionContext>();
  Pool::ScopedReadAdmission scope(request_ctx);
  detail::ParquetReadAdmission::Turn holder;
  ASSERT_TRUE(holder.acquire());
  std::atomic<int> attempts{0};
  auto source = std::make_shared<AdmissionReader>([&](auto *) {
    return detail::WithParquetAdmission(
        [&] {
          if (attempts.fetch_add(1) > 0) {
            return arrow::Status::Invalid(
                "Stopped read acquired a held FIFO turn");
          }
          auto *buffer = pool.try_acquire_workspace_buffer(request);
          if (!buffer) return arrow::Status::OutOfMemory("Allocation denied");
          pool.release_workspace_buffer(buffer);
          return arrow::Status::Invalid("Blocked allocation succeeded");
        },
        [] {});
  });
  auto plan = AdmissionPlan(source);
  auto opened = plan->execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  ASSERT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  request_ctx->cancel();
  auto result = (*opened)->Next();
  EXPECT_TRUE(result.status().IsCancelled()) << result.status().ToString();
  EXPECT_EQ(1, attempts.load());
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(0));
}

void CheckBatchReadDeadlines() {
  using Pool = ailego::MemoryLimitPool;
  using Read = Pool::ReadAdmissionContext;
  const auto limit = Read::Clock::now() + std::chrono::seconds(5);
  auto request = std::make_shared<Read>(nullptr, limit);
  Pool::ScopedReadAdmission request_scope(request);
  std::shared_ptr<Read> first;
  std::atomic<int> calls{0};
  auto source = std::make_shared<AdmissionReader>([&](auto *batch) {
    const auto read = Pool::CurrentReadAdmission();
    if (!read || read == request || read->deadline_limit() != limit)
      return arrow::Status::Invalid("Request deadline lost on I/O worker");
    if (!calls++) {
      first = read;
      first->start_contention();
      *batch =
          arrow::RecordBatch::Make(arrow::schema({}), 1, arrow::ArrayVector{});
    } else {
      std::this_thread::sleep_until(first->deadline());
      if (read == first || read->deadline() != limit ||
          read->start_contention() <= Read::Clock::now())
        return arrow::Status::Invalid("Separate batch inherited expired wait");
      batch->reset();
    }
    return arrow::Status::OK();
  });
  auto plan = AdmissionPlan(source);
  auto opened = plan->execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  auto first_batch = (*opened)->Next();
  ASSERT_TRUE(first_batch.ok()) << first_batch.status().ToString();
  ASSERT_NE(nullptr, *first_batch);
  auto end = (*opened)->Next();
  ASSERT_TRUE(end.ok()) << end.status().ToString();
  EXPECT_EQ(nullptr, *end);
  EXPECT_EQ(2, calls.load());
}

class FirstBatchReader : public arrow::RecordBatchReader {
 public:
  explicit FirstBatchReader(std::shared_ptr<arrow::RecordBatch> batch)
      : schema_(batch->schema()), batch_(std::move(batch)) {}

  std::shared_ptr<arrow::Schema> schema() const override {
    return schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override {
    if (reads.fetch_add(1) != 0) {
      return arrow::Status::OutOfMemory("Later batch exceeds memory budget");
    }
    *batch = std::move(batch_);
    return arrow::Status::OK();
  }

  std::atomic<int> reads{0};

 private:
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<arrow::RecordBatch> batch_;
};

std::shared_ptr<arrow::RecordBatch> MakeBatch(int64_t rows) {
  arrow::Int32Builder builder;
  EXPECT_TRUE(builder.AppendValues(std::vector<int32_t>(rows, 7)).ok());
  auto schema = arrow::schema({arrow::field("tag", arrow::int32())});
  return arrow::RecordBatch::Make(schema, rows,
                                  {builder.Finish().ValueOrDie()});
}

arrow::acero::Declaration ReaderSource(
    const std::shared_ptr<arrow::RecordBatchReader> &reader) {
  return {"record_batch_reader_source",
          arrow::acero::RecordBatchReaderSourceNodeOptions{reader}};
}

arrow::acero::Declaration LimitOne(
    const std::shared_ptr<arrow::RecordBatchReader> &reader) {
  return {
      "fetch", {ReaderSource(reader)}, arrow::acero::FetchNodeOptions{0, 1}};
}

class ManagedArrowSourceTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(arrow::SetCpuThreadPoolCapacity(1).ok());
    ASSERT_TRUE(arrow::io::SetIOThreadPoolCapacity(1).ok());
  }
};

TEST_F(ManagedArrowSourceTest, ClosingMergeWakesQueuedChildRead) {
  using Pool = ailego::MemoryLimitPool;
  using Turn = detail::ParquetReadAdmission::Turn;
  constexpr size_t capacity = 128UL << 20;
  constexpr size_t request = 1UL << 20;
  auto &pool = Pool::get_instance();
  ASSERT_EQ(0, pool.init(capacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  const auto occupied = std::max(pool.used(), pool.committed());
  ASSERT_GT(capacity, occupied + request / 4);
  const size_t held = capacity - occupied - request / 4;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });
  Turn holder;
  ASSERT_TRUE(holder.acquire());
  std::promise<arrow::Status> worker_result;
  auto result = worker_result.get_future();
  std::atomic<int> attempts{0};
  auto source = std::make_shared<AdmissionReader>([&](auto *) {
    auto status = detail::WithParquetAdmission(
        [&] {
          if (attempts.fetch_add(1) > 0) {
            return arrow::Status::Invalid(
                "Unexpected FIFO handoff to stopped segment");
          }
          auto *buffer = pool.try_acquire_workspace_buffer(request);
          if (!buffer) return arrow::Status::OutOfMemory("Allocation denied");
          pool.release_workspace_buffer(buffer);
          return arrow::Status::Invalid("Blocked allocation succeeded");
        },
        [] {});
    worker_result.set_value(status);
    return status;
  });
  auto child = AdmissionPlan(source);
  auto node =
      std::make_shared<SegmentNode>(std::vector<PlanInfo::Ptr>{child}, nullptr);
  PlanInfo merge(
      {"source",
       arrow::acero::SourceNodeOptions{node->schema(), node->gen(),
                                       arrow::compute::Ordering::Implicit()}},
      node->schema(), true, true, [node] { return node->close(); });
  auto opened = merge.execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  auto pending =
      std::async(std::launch::async, [&] { return (*opened)->Next(); });
  ASSERT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  const auto closed = (*opened)->Close();
  EXPECT_TRUE(closed.ok()) << closed.ToString();
  EXPECT_EQ(std::future_status::ready,
            pending.wait_for(std::chrono::seconds(3)));
  ASSERT_EQ(std::future_status::ready,
            result.wait_for(std::chrono::seconds(3)));
  const auto status = result.get();
  EXPECT_TRUE(status.IsCancelled()) << status.ToString();
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(0));
}

TEST_F(ManagedArrowSourceTest, CloseCancelsReadWaitingForFifo) {
  auto options = detail::ManagedArrowOptions(arrow::default_memory_pool());
  ASSERT_TRUE(options.ok()) << options.status().ToString();
  auto *io = options->custom_io_executor;
  CheckReadCancellation(false, io);
}

TEST_F(ManagedArrowSourceTest, CloseCancelsReadWaitingForNativeCapacity) {
  auto options = detail::ManagedArrowOptions(arrow::default_memory_pool());
  ASSERT_TRUE(options.ok()) << options.status().ToString();
  auto *io = options->custom_io_executor;
  CheckReadCancellation(true, io);
}

TEST_F(ManagedArrowSourceTest, ParentCancellationReachesConsumer) {
  CheckParentCancellation();
}

TEST_F(ManagedArrowSourceTest, LaterBatchGetsFreshWaitWithinRequestDeadline) {
  CheckBatchReadDeadlines();
}

TEST_F(ManagedArrowSourceTest, LimitStopsBeforeReadingNextBatch) {
  auto options = detail::ManagedArrowOptions(arrow::default_memory_pool());
  ASSERT_TRUE(options.ok()) << options.status().ToString();
  auto resume_cpu = arrow::Future<>::Make();
  ASSERT_TRUE(
      options->custom_cpu_executor->Spawn([resume_cpu] { resume_cpu.Wait(); })
          .ok());

  auto source = std::make_shared<FirstBatchReader>(MakeBatch(1));
  PlanInfo plan(LimitOne(source), source->schema(), /*managed=*/true);
  std::unique_ptr<arrow::RecordBatchReader> reader;
  auto resume = ailego::ScopeGuard::Make([&] {
    if (!resume_cpu.is_finished()) resume_cpu.MarkFinished();
  });
  auto opened = plan.execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  reader = std::move(*opened);

  // The first I/O task can finish while CPU delivery is blocked. A background
  // reader loop would also ask for the second batch before this marker runs.
  auto io_marker = options->custom_io_executor->Submit([] {});
  ASSERT_TRUE(io_marker.ok()) << io_marker.status().ToString();
  ASSERT_TRUE(io_marker->Wait(5));
  EXPECT_EQ(1, source->reads.load());
  resume_cpu.MarkFinished();

  auto batch = reader->Next();
  ASSERT_TRUE(batch.ok()) << batch.status().ToString();
  ASSERT_NE(nullptr, *batch);
  EXPECT_EQ(1, (*batch)->num_rows());
  auto end = reader->Next();
  ASSERT_TRUE(end.ok()) << end.status().ToString();
  EXPECT_EQ(nullptr, *end);
  EXPECT_EQ(1, source->reads.load());
}

TEST_F(ManagedArrowSourceTest, PausedSourceReleasesItsBuffersOnClose) {
  auto batch = MakeBatch(2 * arrow::acero::ExecPlan::kMaxBatchSize);
  std::weak_ptr<arrow::Buffer> values = batch->column(0)->data()->buffers[1];
  auto source = std::make_shared<FirstBatchReader>(std::move(batch));
  PlanInfo plan(ReaderSource(source), source->schema(), /*managed=*/true);
  auto opened = plan.execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();

  auto options = detail::ManagedArrowOptions(arrow::default_memory_pool());
  ASSERT_TRUE(options.ok()) << options.status().ToString();
  auto io_marker = options->custom_io_executor->Submit([] {});
  ASSERT_TRUE(io_marker.ok()) << io_marker.status().ToString();
  ASSERT_TRUE(io_marker->Wait(5));
  auto cpu_marker = options->custom_cpu_executor->Submit([] {});
  ASSERT_TRUE(cpu_marker.ok()) << cpu_marker.status().ToString();
  ASSERT_TRUE(cpu_marker->Wait(5));
  EXPECT_EQ(1, source->reads.load());
  EXPECT_FALSE(values.expired());

  const auto closed = (*opened)->Close();
  ASSERT_TRUE(closed.ok()) << closed.ToString();
  EXPECT_TRUE(values.expired());
  EXPECT_EQ(1, source->reads.load());
}

TEST_F(ManagedArrowSourceTest, SerialTableConsumerUsesManagedSource) {
  auto source = std::make_shared<FirstBatchReader>(MakeBatch(1));
  auto declaration = LimitOne(source);
  auto status = detail::BindManagedArrowSources(declaration);
  ASSERT_TRUE(status.ok()) << status.ToString();
  auto options = detail::ManagedArrowOptions(arrow::default_memory_pool(),
                                             /*use_threads=*/false);
  ASSERT_TRUE(options.ok()) << options.status().ToString();
  auto table =
      arrow::acero::DeclarationToTable(std::move(declaration), *options);
  ASSERT_TRUE(table.ok()) << table.status().ToString();
  EXPECT_EQ(1, (*table)->num_rows());
  EXPECT_EQ(1, source->reads.load());
}

TEST_F(ManagedArrowSourceTest, SerialSegmentReaderEarlyCloseReturnsOk) {
  auto source = std::make_shared<FirstBatchReader>(MakeBatch(1));
  auto child =
      std::make_shared<PlanInfo>(ReaderSource(source), source->schema(), true);
  auto node =
      std::make_shared<SegmentNode>(std::vector<PlanInfo::Ptr>{child}, nullptr);
  PlanInfo merge(
      {"source",
       arrow::acero::SourceNodeOptions{node->schema(), node->gen(),
                                       arrow::compute::Ordering::Implicit()}},
      node->schema(), true, true, [node] { return node->close(); });
  auto opened = merge.execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  const auto closed = (*opened)->Close();
  EXPECT_TRUE(closed.ok()) << closed.ToString();
}

TEST_F(ManagedArrowSourceTest, ReaderExceptionConvertsToStatusWithoutAborting) {
  auto source = std::make_shared<AdmissionReader>(
      [](auto *) -> arrow::Status { throw std::runtime_error("boom"); });
  PlanInfo plan(ReaderSource(source), source->schema(), /*managed=*/true);
  auto opened = plan.execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  auto next = (*opened)->Next();
  ASSERT_FALSE(next.ok());
  EXPECT_TRUE(next.status().IsExecutionError()) << next.status().ToString();
}

TEST_F(ManagedArrowSourceTest,
       MidReadParentCancellationReturnsCancelledNotOutOfMemory) {
  using Pool = ailego::MemoryLimitPool;
  constexpr size_t capacity = 128UL << 20;
  constexpr size_t request = 1UL << 20;
  auto &pool = Pool::get_instance();
  ASSERT_EQ(0, pool.init(capacity));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));
  const auto occupied = std::max(pool.used(), pool.committed());
  ASSERT_GT(capacity, occupied + request / 4);
  const size_t held = capacity - occupied - request / 4;
  ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_workspace_plan(held); });

  std::promise<void> waiting;
  auto entered = waiting.get_future();
  auto source = std::make_shared<AdmissionReader>([&](auto *) {
    waiting.set_value();
    auto *buffer = pool.try_acquire_workspace_buffer(request);
    if (!buffer) return arrow::Status::OutOfMemory("Allocation denied");
    pool.release_workspace_buffer(buffer);
    return arrow::Status::Invalid("Blocked allocation succeeded");
  });

  auto parent = std::make_shared<Pool::ReadAdmissionContext>();
  std::unique_ptr<arrow::RecordBatchReader> reader;
  {
    Pool::ScopedReadAdmission scope(parent);
    PlanInfo plan(ReaderSource(source), source->schema(), /*managed=*/true);
    auto opened = plan.execute_to_reader();
    ASSERT_TRUE(opened) << opened.error().message();
    reader = std::move(*opened);
  }
  ASSERT_EQ(std::future_status::ready,
            entered.wait_for(std::chrono::seconds(3)));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  parent->cancel();

  auto next = reader->Next();
  ASSERT_FALSE(next.ok());
  EXPECT_TRUE(next.status().IsCancelled()) << next.status().ToString();
}

}  // namespace
}  // namespace zvec::sqlengine
