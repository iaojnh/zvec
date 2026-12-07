// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/storage/parquet_managed_reader.h"
#include <algorithm>
#include <ailego/pattern/scope_guard.h>

namespace zvec::detail {

ParquetReadAdmission &ParquetReadAdmission::instance() {
  static auto *queue = new ParquetReadAdmission();
  return *queue;
}

bool ParquetReadAdmission::Turn::contended() const noexcept {
  return instance().busy_.load(std::memory_order_acquire);
}

bool ParquetReadAdmission::Turn::acquire() {
  if (state_ != State::kUnused) return state_ == State::kAcquired;
  state_ = State::kExpired;
  using Pool = ailego::MemoryLimitPool;
  using ReadAdmission = Pool::ReadAdmissionContext;
  const auto context = Pool::CurrentReadAdmission();
  const auto stopped = [&] { return context && context->cancelled(); };
  if (stopped()) return false;
  if (!deadline_) {
    deadline_ = context ? context->start_contention()
                        : Clock::now() + ReadAdmission::kWaitBudget;
  }
  *deadline_ = std::min(*deadline_, Pool::CurrentAdmissionDeadline());
  auto &queue = instance();
  Waiter waiter;
  ReadAdmission::WakeOnCancel wake(context.get(), queue.mutex_, waiter.ready);
  std::unique_lock lock(queue.mutex_);
  if (stopped() || Clock::now() >= *deadline_) return false;

  if (queue.held_ || queue.head_) {
    waiter.previous = queue.tail_;
    if (queue.tail_) {
      queue.tail_->next = &waiter;
    } else {
      queue.head_ = &waiter;
    }
    queue.tail_ = &waiter;
    auto unlink = ailego::ScopeGuard::Make([&] {
      const bool first = queue.head_ == &waiter;
      queue.remove(waiter);
      if (first && !queue.held_) queue.wake_next();
    });
    const bool ready = waiter.ready.wait_until(lock, *deadline_, [&] {
      return stopped() || (!queue.held_ && queue.head_ == &waiter);
    });
    if (!ready || stopped() || Clock::now() >= *deadline_) return false;
    queue.held_ = true;
  } else {
    queue.held_ = true;
  }

  queue.busy_.store(true, std::memory_order_release);
  state_ = State::kAcquired;
  return true;
}

ParquetReadAdmission::Turn::~Turn() {
  if (state_ != State::kAcquired) return;
  auto &queue = instance();
  std::lock_guard lock(queue.mutex_);
  queue.held_ = false;
  queue.wake_next();
}

void ParquetReadAdmission::remove(Waiter &waiter) {
  if (waiter.previous) {
    waiter.previous->next = waiter.next;
  } else {
    head_ = waiter.next;
  }
  if (waiter.next) {
    waiter.next->previous = waiter.previous;
  } else {
    tail_ = waiter.previous;
  }
}

void ParquetReadAdmission::wake_next() {
  if (head_) {
    head_->ready.notify_one();
  } else {
    busy_.store(false, std::memory_order_release);
  }
}

arrow::Result<std::unique_ptr<arrow::RecordBatchReader>>
BudgetedParquetBatchReader::Make(parquet::arrow::FileReader &file, int group,
                                 std::vector<int> columns, int64_t batch_rows) {
  if (group >= 0 && group < file.num_row_groups()) {
    const auto rows =
        file.parquet_reader()->metadata()->RowGroup(group)->num_rows();
    batch_rows = std::max<int64_t>(1, std::min(batch_rows, rows));
  }
  auto result = std::unique_ptr<BudgetedParquetBatchReader>(
      new BudgetedParquetBatchReader(file, group, std::move(columns),
                                     batch_rows));
  ARROW_RETURN_NOT_OK(WithParquetAdmission([&] { return result->open(); },
                                           [&] { result->reader_.reset(); }));
  result->schema_ = result->reader_->schema();
  return std::unique_ptr<arrow::RecordBatchReader>(std::move(result));
}

arrow::Status BudgetedParquetBatchReader::ReadNext(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  batch->reset();
  if (!failure_.ok()) return failure_;
  auto discard = [&] {
    batch->reset();
    reader_.reset();
  };
  auto status = WithParquetAdmission(
      [&] {
        auto read = next(batch);
        if (batch_rows_ > 1 && CanSplitParquetBatch(read)) {
          discard();
          batch_rows_ = 1;
          read = next(batch);
        }
        return ParquetRowReadStatus(read);
      },
      discard);
  if (!status.ok()) {
    discard();
    failure_ = status;
  } else if (*batch) {
    delivered_ += (*batch)->num_rows();
  }
  return status;
}

arrow::Status BudgetedParquetBatchReader::open() {
  file_.set_batch_size(batch_rows_);
  auto opened = file_.GetRecordBatchReader({group_}, columns_);
  if (!opened.ok() && batch_rows_ > 1 &&
      CanSplitParquetBatch(opened.status())) {
    batch_rows_ = 1;
    file_.set_batch_size(1);
    opened = file_.GetRecordBatchReader({group_}, columns_);
  }
  if (!opened.ok()) return ParquetRowReadStatus(opened.status());
  reader_ = std::move(*opened);
  return arrow::Status::OK();
}

arrow::Status BudgetedParquetBatchReader::next(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  if (!reader_) {
    ARROW_RETURN_NOT_OK(open());
    // The old decoder could have delivered an arbitrary prefix. A reopened
    // reader may choose different chunk boundaries for the same rows.
    int64_t remaining = delivered_;
    while (remaining > 0) {
      ARROW_RETURN_NOT_OK(reader_->ReadNext(batch));
      if (!*batch)
        return arrow::Status::Invalid(
            "Unexpected end of reopened Parquet group");
      if ((*batch)->num_rows() > remaining) {
        *batch = (*batch)->Slice(remaining);
        return arrow::Status::OK();
      }
      remaining -= (*batch)->num_rows();
      batch->reset();
    }
  }
  return reader_->ReadNext(batch);
}

}  // namespace zvec::detail
