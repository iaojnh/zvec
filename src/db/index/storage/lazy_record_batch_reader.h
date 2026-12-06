
// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include <optional>
#include <arrow/ipc/reader.h>
#include <parquet/arrow/reader.h>
#include "db/common/constants.h"
#include "parquet_buffer_pool.h"
#include "parquet_managed_reader.h"
#include "parquet_memory_pool.h"


namespace zvec {

class IPCRecordBatchReader : public arrow::RecordBatchReader {
 public:
  IPCRecordBatchReader(
      std::shared_ptr<arrow::ipc::RecordBatchFileReader> reader,
      const std::vector<std::string> &columns,
      std::shared_ptr<arrow::Schema> schema)
      : reader_(std::move(reader)),
        schema_(std::move(schema)),
        columns_(columns) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto &col : columns) {
      int index = schema_->GetFieldIndex(col);
      if (index != -1) {
        fields.push_back(schema_->field(index));
        col_indices_.push_back(index);
      }
    }
    projected_schema_ = arrow::schema(fields);
    num_record_batches_ = reader_->num_record_batches();
  }

  std::shared_ptr<arrow::Schema> schema() const override {
    return projected_schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override {
    if (current_batch_ >= num_record_batches_) {
      *batch = nullptr;
      return arrow::Status::OK();
    }

    ARROW_ASSIGN_OR_RAISE(auto full_batch,
                          reader_->ReadRecordBatch(current_batch_));
    current_batch_++;

    std::vector<std::shared_ptr<arrow::Array>> projected_arrays;
    for (int index : col_indices_) {
      projected_arrays.push_back(full_batch->column(index));
    }

    *batch = arrow::RecordBatch::Make(projected_schema_, full_batch->num_rows(),
                                      projected_arrays);
    return arrow::Status::OK();
  }

 private:
  std::shared_ptr<arrow::ipc::RecordBatchFileReader> reader_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<arrow::Schema> projected_schema_;
  std::vector<std::string> columns_;
  std::vector<int> col_indices_;
  int current_batch_ = 0;
  int num_record_batches_ = 0;
};


class ParquetRecordBatchReader : public arrow::RecordBatchReader {
 public:
  ParquetRecordBatchReader(
      std::unique_ptr<parquet::arrow::FileReader> &reader,
      const std::vector<std::string> &columns,
      std::shared_ptr<arrow::Schema> schema,
      std::optional<ParquetBufferID> metadata_id = std::nullopt)
      : reader_(std::move(reader)),
        schema_(std::move(schema)),
        columns_(columns),
        metadata_id_(std::move(metadata_id)) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto &col : columns) {
      int index = schema_->GetFieldIndex(col);
      if (index != -1) {
        fields.push_back(schema_->field(index));
        col_indices_.push_back(index);
      }
    }
    projected_schema_ = arrow::schema(fields);

    auto parquet_metadata = reader_->parquet_reader()->metadata();
    num_row_groups_ = parquet_metadata->num_row_groups();
    for (int64_t rg = 0; rg < num_row_groups_; ++rg) {
      auto row_group_metadata = parquet_metadata->RowGroup(rg);
      row_group_row_nums_.push_back(row_group_metadata->num_rows());
    }
  }

  std::shared_ptr<arrow::Schema> schema() const override {
    return projected_schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override
      try {
    batch->reset();
    if (metadata_id_) {
      return stream_uncached_ ? read_next_streamed(batch)
                              : read_next_cached(batch);
    }
    if (current_row_group_ >= num_row_groups_) {
      return arrow::Status::OK();
    }

    int64_t rg_id = current_row_group_;
    int64_t num_rows_in_rg = row_group_row_nums_[rg_id];

    std::shared_ptr<arrow::Table> rg_table;
    ARROW_RETURN_NOT_OK(
        reader_->RowGroup(rg_id)->ReadTable(col_indices_, &rg_table));
    std::vector<std::shared_ptr<arrow::Array>> chunks(col_indices_.size());
    for (size_t i = 0; i < col_indices_.size(); ++i) {
      ARROW_ASSIGN_OR_RAISE(chunks[i],
                            arrow::Concatenate(rg_table->column(i)->chunks()));
    }

    *batch =
        arrow::RecordBatch::Make(projected_schema_, num_rows_in_rg, chunks);
    current_row_group_++;
    return arrow::Status::OK();
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Parquet scan allocation refused");
  }

 private:
  arrow::Status read_next_cached(std::shared_ptr<arrow::RecordBatch> *batch) {
    const auto metadata = reader_->parquet_reader()->metadata();
    for (;;) {
      if (cached_batch_reader_) {
        ARROW_RETURN_NOT_OK(cached_batch_reader_->ReadNext(batch));
        if (*batch) return arrow::Status::OK();
        cached_batch_reader_.reset();
        cached_columns_.clear();
      }
      if (current_row_group_ == num_row_groups_) return arrow::Status::OK();

      arrow::ChunkedArrayVector columns;
      std::vector<ParquetBufferContextHandle> handles;
      columns.reserve(col_indices_.size());
      handles.reserve(col_indices_.size());
      const auto rows = row_group_row_nums_[current_row_group_];
      for (int index : col_indices_) {
        auto id = metadata_id_->for_column(index, current_row_group_);
        ARROW_ASSIGN_OR_RAISE(
            auto handle,
            ParquetBufferPool::get_instance().acquire_for_read(id, *metadata));
        auto column = handle.data();
        if (!column) {
          // Drop any partially pinned row group before opening its decoder.
          columns.clear();
          handles.clear();
          stream_uncached_ = true;
          return read_next_streamed(batch);
        }
        if (column->length() != rows) {
          return arrow::Status::Invalid("Invalid cached Parquet column");
        }
        columns.push_back(std::move(column));
        handles.push_back(std::move(handle));
      }
      // Align independently decoded Arrow chunks by slicing. A batch and
      // any downstream slices retain their underlying Arrow buffers.
      cached_batch_reader_ = std::make_unique<arrow::TableBatchReader>(
          arrow::Table::Make(projected_schema_, std::move(columns), rows));
      cached_columns_ = std::move(handles);
      ++current_row_group_;
    }
  }

  arrow::Status read_next_streamed(std::shared_ptr<arrow::RecordBatch> *batch) {
    while (current_row_group_ < num_row_groups_) {
      if (!stream_reader_) {
        const auto metadata = reader_->parquet_reader()->metadata();
        const auto leaves = detail::ParquetLeafColumns(*metadata, col_indices_);
        const auto group = static_cast<int>(current_row_group_);
        // Limit decoded Arrow output per batch. Parquet's current data or
        // dictionary page still needs its own admitted workspace.
        ARROW_ASSIGN_OR_RAISE(
            stream_reader_,
            detail::BudgetedParquetBatchReader::Make(
                *reader_, group, leaves,
                detail::ParquetDecodeBatchRows(*metadata, group, leaves)));
      }
      std::shared_ptr<arrow::RecordBatch> decoded;
      ARROW_RETURN_NOT_OK(stream_reader_->ReadNext(&decoded));
      if (!decoded) {
        stream_reader_.reset();
        ++current_row_group_;
        continue;
      }
      std::vector<std::shared_ptr<arrow::Array>> columns;
      columns.reserve(projected_schema_->num_fields());
      for (const auto &field : projected_schema_->fields()) {
        auto column = decoded->GetColumnByName(field->name());
        if (!column)
          return arrow::Status::Invalid("Missing scanned column: ",
                                        field->name());
        columns.push_back(std::move(column));
      }
      *batch = arrow::RecordBatch::Make(projected_schema_, decoded->num_rows(),
                                        std::move(columns));
      return arrow::Status::OK();
    }
    return arrow::Status::OK();
  }

  std::unique_ptr<parquet::arrow::FileReader> reader_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<arrow::Schema> projected_schema_;
  std::vector<std::string> columns_;
  std::vector<int> col_indices_;
  std::optional<ParquetBufferID> metadata_id_;

  int64_t current_row_group_ = 0;
  int64_t num_row_groups_ = 0;
  std::vector<int64_t> row_group_row_nums_;
  std::vector<ParquetBufferContextHandle> cached_columns_;
  std::unique_ptr<arrow::TableBatchReader> cached_batch_reader_;
  std::unique_ptr<arrow::RecordBatchReader> stream_reader_;
  bool stream_uncached_{false};
};


}  // namespace zvec
