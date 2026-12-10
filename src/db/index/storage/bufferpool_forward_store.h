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

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/filesystem.h>
#include <arrow/io/api.h>
#include <arrow/ipc/reader.h>
#include <arrow/util/async_generator.h>
#include <parquet/arrow/reader.h>
#include <zvec/db/status.h>
#include "base_forward_store.h"
#include "parquet_buffer_pool.h"

namespace zvec {

class DirectoryAnchor;
class ReaderLeaseCache;
struct BufferPoolForwardStoreTestAccess;

/// BufferPoolForwardStore implements a forward store that uses a buffer pool
/// to efficiently manage data access from parquet files.
class BufferPoolForwardStore
    : public BaseForwardStore,
      public std::enable_shared_from_this<BufferPoolForwardStore> {
 public:
  /// Pointer type for BufferPoolForwardStore instances
  using Ptr = std::shared_ptr<BufferPoolForwardStore>;

  struct ReaderState {
    ReaderState();
    ~ReaderState();

    ReaderState(const ReaderState &) = delete;
    ReaderState &operator=(const ReaderState &) = delete;

    int find_row_group_for_row(int64_t row) const;
    int64_t get_row_group_offset(int rg_id) const;

    std::string file_path;
    ParquetBufferID metadata_id;
    std::shared_ptr<arrow::io::RandomAccessFile> file;
    std::unique_ptr<parquet::arrow::FileReader> parquet_reader;
    int64_t num_rows{0};
    int64_t num_row_groups{0};
    std::vector<int64_t> row_group_offsets;
    std::vector<int64_t> row_group_row_nums;
  };

  /// Constructor that initializes the store with a file URI
  /// \param uri The URI of the file to be accessed
  explicit BufferPoolForwardStore(const std::string &uri);

  virtual ~BufferPoolForwardStore();

  Status open() override;

  /// Validate the Parquet footer and schema once, then release the reader and
  /// metadata budget reservation. Subsequent reads acquire a reclaimable lease.
  Status open_deferred();

  /// Initialize the store from a freshly finalized local Parquet file whose
  /// schema and row count are already known, deferring reader opening and
  /// footer budget reservation until the read path.
  Status open_deferred(std::shared_ptr<arrow::Schema> physic_schema,
                       int64_t num_rows);

  /// Release any cached Parquet reader and metadata reservation while keeping
  /// the validated schema, row count, and normalized URI for leased reopening.
  void release_reader();

  /// Acquire a live reader lease from the shared bounded lease cache.
  Result<std::shared_ptr<ReaderState>> acquire_reader();

  /// Number of currently live Parquet ReaderState instances across all stores.
  static size_t live_reader_count();

  /// Total number of Parquet file opens performed across all stores.
  static uint64_t total_reader_opens();

  /// Number of currently live shared POSIX directory anchors across all stores.
  static size_t live_directory_anchor_count();

  /// Fetch specific columns and row indices from the data source
  /// \param columns The list of column names to fetch
  /// \param indices The list of row indices to fetch
  /// \return A table containing the requested data or nullptr on failure
  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices) override;

  /// Fetch specific columns and row indices from the data source
  /// \param columns The list of column names to fetch
  /// \param index The row index to fetch
  /// \return An ExecBatch containing the requested data or nullptr on failure
  ExecBatchPtr fetch(const std::vector<std::string> &columns,
                     int index) override;

  /// Scan specified columns from the data source
  /// \param columns The list of column names to scan
  /// \return A RecordBatchReader for streaming the data or nullptr on failure
  RecordBatchReaderPtr scan(const std::vector<std::string> &columns) override;

  /// Get the physical schema of the file
  /// \return A shared pointer to the arrow schema representing the physical
  /// structure of the data
  const std::shared_ptr<arrow::Schema> physic_schema() const override {
    return physic_schema_;
  }

  TablePtr get_table() override {
    return nullptr;
  }

 private:
  friend struct BufferPoolForwardStoreTestAccess;
  using FdAdoptFn = arrow::Result<std::shared_ptr<arrow::io::ReadableFile>> (*)(
      int, arrow::MemoryPool *);
  static void set_fd_adopt_hook(FdAdoptFn fn) noexcept;

  Result<std::shared_ptr<ReaderState>> open_reader_locked(bool initialize);
  std::shared_ptr<ReaderState> acquire_reader_or_throw();

  /// Validate that the requested columns exist in the schema
  /// \param columns The list of column names to validate
  /// \return true if all columns are valid, false otherwise
  bool validate(const std::vector<std::string> &columns) const;

 private:
  /// Physical schema of the file (immutable once initialized)
  std::shared_ptr<arrow::Schema> physic_schema_;

  /// Total number of rows in the file (immutable once initialized)
  int64_t num_rows_ = 0;

  /// Original URI / relative or absolute local path to the file (immutable)
  std::string uri_;

  /// Shared directory anchor for relative local paths on POSIX (immutable until
  /// destruction)
  std::shared_ptr<DirectoryAnchor> dir_anchor_;

  /// Keeps the shared reader lease cache alive until the last store exits
  std::shared_ptr<ReaderLeaseCache> lease_cache_;

  mutable std::mutex open_mutex_;
  bool initialized_{false};
  std::weak_ptr<ReaderState> active_reader_;
};

}  // namespace zvec
