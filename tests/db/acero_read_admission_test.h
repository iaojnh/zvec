// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <arrow/api.h>
#include <arrow/util/thread_pool.h>
#include <gtest/gtest.h>
#include "ailego/pattern/scope_guard.h"
#include "db/sqlengine/planner/plan_info.h"
#include "parquet_read_admission_test_access.h"

namespace zvec::sqlengine::test {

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

inline PlanInfo::Ptr AdmissionPlan(
    const std::shared_ptr<AdmissionReader> &source) {
  return std::make_shared<PlanInfo>(
      arrow::acero::Declaration{
          "record_batch_reader_source",
          arrow::acero::RecordBatchReaderSourceNodeOptions{source}},
      source->schema(), true);
}

inline void CheckReadCancellation(bool native, arrow::internal::Executor *io) {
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
  size_t held = 0;
  if (native) {
    const auto occupied = std::max(pool.used(), pool.committed());
    ASSERT_GT(capacity, occupied + request / 4);
    held = capacity - occupied - request / 4;
    ASSERT_TRUE(pool.try_charge_workspace_plan(held));
  } else {
    holder.emplace();
    ASSERT_TRUE(holder->acquire());
  }
  auto release = ailego::ScopeGuard::Make([&] {
    if (held) pool.release_workspace_plan(held);
  });
  auto waits = pool.stats().capacity_waits;
  std::promise<arrow::Status> worker_result;
  auto result = worker_result.get_future();
  auto source = std::make_shared<AdmissionReader>([&](auto *) {
    auto status = detail::WithParquetAdmission(
        [&] {
          if (!native)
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

inline void CheckParentCancellation() {
  using Pool = ailego::MemoryLimitPool;
  auto request = std::make_shared<Pool::ReadAdmissionContext>();
  Pool::ScopedReadAdmission scope(request);
  detail::ParquetReadAdmission::Turn holder;
  ASSERT_TRUE(holder.acquire());
  auto source = std::make_shared<AdmissionReader>([](auto *) {
    return detail::WithParquetAdmission(
        [] {
          return arrow::Status::Invalid(
              "Stopped read acquired a held FIFO turn");
        },
        [] {});
  });
  auto plan = AdmissionPlan(source);
  auto opened = plan->execute_to_reader();
  ASSERT_TRUE(opened) << opened.error().message();
  ASSERT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(1));
  request->cancel();
  auto result = (*opened)->Next();
  EXPECT_TRUE(result.status().IsCancelled()) << result.status().ToString();
  EXPECT_TRUE(detail::ParquetReadAdmissionTestAccess::WaitForQueueSize(0));
}

inline void CheckBatchReadDeadlines() {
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

}  // namespace zvec::sqlengine::test
