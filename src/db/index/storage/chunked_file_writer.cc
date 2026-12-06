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

#include "chunked_file_writer.h"
#include <fstream>
#include <new>
#include <arrow/ipc/writer.h>
#include <parquet/arrow/writer.h>
#include <parquet/exception.h>
#include <zvec/ailego/logger/logger.h>


namespace zvec {

class IpcChunkedWriter : public ChunkedFileWriter {
 public:
  static arrow::Result<std::unique_ptr<IpcChunkedWriter>> Make(
      const std::string &path, const std::shared_ptr<arrow::Schema> &schema,
      arrow::MemoryPool *memory_pool) {
    ARROW_ASSIGN_OR_RAISE(auto out_file,
                          arrow::io::FileOutputStream::Open(path));

    auto options = arrow::ipc::IpcWriteOptions::Defaults();
    if (memory_pool) {
      options.memory_pool = memory_pool;
    }
    std::shared_ptr<arrow::ipc::RecordBatchWriter> writer;
    ARROW_ASSIGN_OR_RAISE(
        writer, arrow::ipc::MakeFileWriter(out_file, schema, options));

    return std::make_unique<IpcChunkedWriter>(schema, std::move(out_file),
                                              std::move(writer));
  }

  IpcChunkedWriter(std::shared_ptr<arrow::Schema> schema,
                   std::shared_ptr<arrow::io::FileOutputStream> out_file,
                   std::shared_ptr<arrow::ipc::RecordBatchWriter> writer)
      : ChunkedFileWriter(std::move(schema)),
        out_file_(std::move(out_file)),
        writer_(std::move(writer)) {}

  arrow::Status write(const arrow::RecordBatch &batch) override {
    return writer_->WriteRecordBatch(batch);
  }

  arrow::Status write(const arrow::Table &table) override {
    return writer_->WriteTable(table);
  }

  arrow::Status close() override {
    ARROW_RETURN_NOT_OK(writer_->Close());
    return out_file_->Close();
  }

 private:
  std::shared_ptr<arrow::io::FileOutputStream> out_file_;
  std::shared_ptr<arrow::ipc::RecordBatchWriter> writer_;
};


class ParquetChunkedWriter : public ChunkedFileWriter {
 public:
  static arrow::Result<std::unique_ptr<ParquetChunkedWriter>> Make(
      const std::string &path, const std::shared_ptr<arrow::Schema> &schema,
      arrow::MemoryPool *memory_pool, int64_t max_row_group_length) try {
    ARROW_ASSIGN_OR_RAISE(auto out_file,
                          arrow::io::FileOutputStream::Open(path));

    auto *writer_pool =
        memory_pool ? memory_pool : arrow::default_memory_pool();
    const int64_t row_group_length =
        max_row_group_length > 0 ? max_row_group_length
                                 : parquet::DEFAULT_MAX_ROW_GROUP_LENGTH;
    parquet::WriterProperties::Builder builder;
    builder.memory_pool(writer_pool);
    if (max_row_group_length > 0) {
      builder.max_row_group_length(max_row_group_length);
      builder.data_pagesize(128 * 1024);
      builder.dictionary_pagesize_limit(64 * 1024);
    }
    auto properties = builder.build();

    std::shared_ptr<parquet::arrow::FileWriter> writer;
    ARROW_ASSIGN_OR_RAISE(
        writer, parquet::arrow::FileWriter::Open(*schema, writer_pool, out_file,
                                                 properties));

    return std::make_unique<ParquetChunkedWriter>(
        schema, std::move(out_file), std::move(writer), row_group_length);
  } catch (const parquet::ParquetStatusException &error) {
    return error.status();
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Parquet writer budget exhausted");
  }

  ParquetChunkedWriter(std::shared_ptr<arrow::Schema> schema,
                       std::shared_ptr<arrow::io::FileOutputStream> out_file,
                       std::shared_ptr<parquet::arrow::FileWriter> writer,
                       int64_t max_row_group_length)
      : ChunkedFileWriter(std::move(schema)),
        out_file_(std::move(out_file)),
        writer_(std::move(writer)),
        max_row_group_length_(max_row_group_length) {}

  arrow::Status write(const arrow::RecordBatch &batch) override try {
    if (batch.num_rows() == 0) {
      return arrow::Status::OK();
    }
    // Use WriteTable so Parquet opens a non-buffered row group and flushes
    // encoded pages directly to the sink instead of buffering a whole row
    // group in memory until close().
    auto table = arrow::Table::Make(schema_, batch.columns(), batch.num_rows());
    return writer_->WriteTable(*table, max_row_group_length_);
  } catch (const parquet::ParquetStatusException &error) {
    return error.status();
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Parquet writer budget exhausted");
  }

  arrow::Status write(const arrow::Table &table) override try {
    if (table.num_rows() == 0) {
      return arrow::Status::OK();
    }
    return writer_->WriteTable(table, max_row_group_length_);
  } catch (const parquet::ParquetStatusException &error) {
    return error.status();
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Parquet writer budget exhausted");
  }

  arrow::Status close() override try {
    ARROW_RETURN_NOT_OK(writer_->Close());
    return out_file_->Close();
  } catch (const parquet::ParquetStatusException &error) {
    return error.status();
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Parquet writer budget exhausted");
  }

 private:
  std::shared_ptr<arrow::io::FileOutputStream> out_file_;
  std::shared_ptr<parquet::arrow::FileWriter> writer_;
  int64_t max_row_group_length_{parquet::DEFAULT_MAX_ROW_GROUP_LENGTH};
};


arrow::Result<std::unique_ptr<ChunkedFileWriter>> ChunkedFileWriter::OpenResult(
    const std::string &file_path, const std::shared_ptr<arrow::Schema> &schema,
    FileFormat format, arrow::MemoryPool *memory_pool,
    int64_t max_row_group_length) {
  switch (format) {
    case FileFormat::IPC: {
      ARROW_ASSIGN_OR_RAISE(
          auto writer, IpcChunkedWriter::Make(file_path, schema, memory_pool));
      return std::unique_ptr<ChunkedFileWriter>(std::move(writer));
    }
    case FileFormat::PARQUET: {
      ARROW_ASSIGN_OR_RAISE(auto writer, ParquetChunkedWriter::Make(
                                             file_path, schema, memory_pool,
                                             max_row_group_length));
      return std::unique_ptr<ChunkedFileWriter>(std::move(writer));
    }
    default:
      return arrow::Status::Invalid("Unsupported format");
  }
}

std::unique_ptr<ChunkedFileWriter> ChunkedFileWriter::Open(
    const std::string &file_path, const std::shared_ptr<arrow::Schema> &schema,
    FileFormat format, arrow::MemoryPool *memory_pool,
    int64_t max_row_group_length) {
  auto result =
      OpenResult(file_path, schema, format, memory_pool, max_row_group_length);
  if (!result.ok()) {
    LOG_ERROR("Failed to open chunked file writer: %s",
              result.status().ToString().c_str());
    return nullptr;
  }
  return std::move(result).ValueUnsafe();
}

}  // namespace zvec
