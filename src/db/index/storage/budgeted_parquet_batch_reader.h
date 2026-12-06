// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <utility>
#include <vector>
#include <arrow/record_batch.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/common/parquet_read_status.h"
#include "db/index/storage/parquet_read_admission.h"

namespace zvec::detail {

class BudgetedParquetBatchReader final : public arrow::RecordBatchReader {
 public:
  static arrow::Result<std::unique_ptr<arrow::RecordBatchReader>> Make(
      parquet::arrow::FileReader &file, int group, std::vector<int> columns,
      int64_t batch_rows) {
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

  std::shared_ptr<arrow::Schema> schema() const override {
    return schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override {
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

 private:
  arrow::Status open() {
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

  arrow::Status next(std::shared_ptr<arrow::RecordBatch> *batch) {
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

  BudgetedParquetBatchReader(parquet::arrow::FileReader &file, int group,
                             std::vector<int> columns, int64_t batch_rows)
      : file_(file),
        group_(group),
        columns_(std::move(columns)),
        batch_rows_(batch_rows) {}

  parquet::arrow::FileReader &file_;
  int group_;
  std::vector<int> columns_;
  int64_t batch_rows_;
  int64_t delivered_{0};
  arrow::Status failure_;
  std::unique_ptr<arrow::RecordBatchReader> reader_;
  std::shared_ptr<arrow::Schema> schema_;
};

}  // namespace zvec::detail
