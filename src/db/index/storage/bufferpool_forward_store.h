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

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/filesystem.h>
#include <arrow/io/api.h>
#include <arrow/ipc/reader.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/span.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/db/status.h>
#include "db/index/storage/bounded_parquet_file.h"
#include "base_forward_store.h"
#include "parquet_buffer_pool.h"

namespace zvec {

class Doc;

/// BufferPoolForwardStore implements a forward store that uses a buffer pool
/// to efficiently manage data access from parquet files.
class BufferPoolForwardStore
    : public BaseForwardStore,
      public std::enable_shared_from_this<BufferPoolForwardStore> {
 public:
  /// Pointer type for BufferPoolForwardStore instances
  using Ptr = std::shared_ptr<BufferPoolForwardStore>;

  /// Constructor that initializes the store with a file URI
  /// \param uri The URI of the file to be accessed
  explicit BufferPoolForwardStore(const std::string &uri);

  virtual ~BufferPoolForwardStore();

  Status open() override;

  /// Fetch specific columns and row indices from the data source
  /// \param columns The list of column names to fetch
  /// \param indices The list of row indices to fetch
  /// \return A table containing the requested data or nullptr on failure
  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices) override;

  struct FetchBlock {
    BufferPoolForwardStore *store;
    ailego::BudgetedVector<std::pair<int, int>> rows;
    // Optional synchronous view into a caller-owned, batch-admitted row list.
    // The caller keeps it alive until fetch_blocks returns; results own copies.
    arrow::util::span<const std::pair<int, int>> row_view{};

    arrow::util::span<const std::pair<int, int>> selected_rows() const {
      return row_view.data() ? row_view
                             : arrow::util::span<const std::pair<int, int>>{
                                   rows.data(), rows.size()};
    }
  };
  // Resident source columns only. Output buffers use the caller's workspace;
  // allocation refusal selects the normal bounded-copy fallback.
  static TablePtr fetch_blocks(const std::vector<std::string> &columns,
                               const std::vector<FetchBlock> &blocks,
                               int row_count, arrow::MemoryPool *pool);

  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices, arrow::MemoryPool *pool);

  // Preserve allocation, I/O and format failures for status-aware callers.
  arrow::Result<TablePtr> fetch_checked(const std::vector<std::string> &columns,
                                        const std::vector<int> &indices,
                                        arrow::MemoryPool *pool);

  /// Fetch specific columns and row indices from the data source
  /// \param columns The list of column names to fetch
  /// \param index The row index to fetch
  /// \return An ExecBatch containing the requested data or nullptr on failure
  ExecBatchPtr fetch(const std::vector<std::string> &columns,
                     int index) override;

  // Supported scalar and array fields are copied into an admitted Doc.
  // Unsupported schemas retain the ordinary Arrow materialization path.
  // Only a caller with a validated row mapping may supply known_doc_id.
  std::shared_ptr<Doc> fetch_doc(
      const std::vector<std::string> &columns,
      const std::shared_ptr<arrow::Schema> &schema, int index,
      std::optional<uint64_t> known_doc_id = std::nullopt);

  /// Scan specified columns from the data source
  /// \param columns The list of column names to scan
  /// \return A RecordBatchReader for streaming the data or nullptr on failure
  RecordBatchReaderPtr scan(const std::vector<std::string> &columns) override;

  /// Get the physical schema of the file
  /// \return A shared pointer to the arrow schema representing the physical
  /// structure of the data
  const std::shared_ptr<arrow::Schema> physic_schema() const override;

  TablePtr get_table() override {
    return nullptr;
  }

 private:
  arrow::Result<TablePtr> fetch_checked(const std::vector<std::string> &columns,
                                        const std::vector<int> &indices,
                                        arrow::MemoryPool *pool,
                                        bool cache_cold_columns);

  arrow::Result<detail::BoundedParquetFile::Projection> project_columns(
      const std::vector<std::string> &columns) const;
  detail::BoundedParquetFile::Ptr bounded_file_;

  /// Validate that the requested columns exist in the schema
  /// \param columns The list of column names to validate
  /// \return true if all columns are valid, false otherwise
  bool validate(const std::vector<std::string> &columns) const;

  /// Open a parquet file and initialize metadata
  /// \param file The RandomAccessFile to read from
  /// \return arrow::Status indicating success or failure
  arrow::Status open_parquet(
      const std::shared_ptr<arrow::io::RandomAccessFile> &file);

  /// Find which row group contains a given row
  /// \param row The row index to locate
  /// \return The row group ID containing the row
  int find_row_group_for_row(int64_t row);

  /// Get the row offset for a given row group
  /// \param rg_id The row group ID
  /// \return The row offset of the row group, or -1 on error
  int64_t get_row_group_offset(int rg_id);

 private:
  /// Physical schema of the file
  std::shared_ptr<arrow::Schema> physic_schema_;

  /// Total number of rows in the file
  int64_t num_rows_ = 0;

  /// Path to the file
  std::string file_path_;

  // Parquet-specific members
  /// The RandomAccessFile for reading data
  std::shared_ptr<arrow::io::RandomAccessFile> file_;

  /// The parquet file reader
  std::unique_ptr<parquet::arrow::FileReader> parquet_reader_;
  ParquetBufferID metadata_id_;

  /// Number of row groups in the file
  int64_t num_row_groups_ = 0;

  /// Offsets of each row group
  std::vector<int64_t> row_group_offsets_;

  /// Number of rows in each row group
  std::vector<int64_t> row_group_row_nums_;
};

}  // namespace zvec
