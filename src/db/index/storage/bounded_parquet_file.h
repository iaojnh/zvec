// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <arrow/io/interfaces.h>
#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <arrow/type.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include "db/index/storage/parquet_footer_directory.h"

namespace zvec::detail {

class ParquetEmbeddedSchema;
class BoundedRowGroupReader;
enum class ParquetWriterCompatibility : uint8_t;

// One immutable open file and its directory. Each row-group stream owns its
// cursor. Stores, cache misses and DDL can share the same directory safely.
class BoundedParquetFile
    : public std::enable_shared_from_this<BoundedParquetFile> {
 public:
  using Ptr = std::shared_ptr<BoundedParquetFile>;
  struct Projection {
    ailego::MemoryReservation column_memory;
    std::vector<int> columns;
    std::shared_ptr<arrow::Schema> schema;
  };

  static arrow::Result<Ptr> Open(
      std::shared_ptr<arrow::io::RandomAccessFile> file,
      arrow::MemoryPool *pool, bool optional = false);
  static uint64_t compact_projection_fallbacks();
  int64_t num_rows() const {
    return directory_.num_rows();
  }
  int num_row_groups() const {
    return directory_.num_groups();
  }
  int64_t row_group_rows(int group) const {
    return directory_.group(group).num_rows;
  }
  int64_t row_group_offset(int group) const;
  int64_t estimate_column_bytes(int group, int column) const;
  arrow::Result<Projection> project(
      const std::vector<std::string> &names) const;
  arrow::Result<std::shared_ptr<arrow::Schema>> schema() const;
  arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> open_row_group(
      int group, const std::vector<int> &columns, arrow::MemoryPool *pool,
      bool optional = false) const;

 private:
  friend class BoundedRowGroupReader;
  arrow::Result<std::shared_ptr<arrow::Schema>> resolve_schema(
      const std::vector<int> &columns, bool full_schema,
      size_t *retained_field_bytes = nullptr) const;
  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>>
  read_schema_metadata(bool full_schema) const;
  explicit BoundedParquetFile(std::shared_ptr<arrow::io::RandomAccessFile> file)
      : file_(std::move(file)) {}
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  int64_t size_ = 0;
  ParquetFooterDirectory directory_;
  ParquetWriterCompatibility writer_{};
  std::shared_ptr<ParquetEmbeddedSchema> embedded_schema_;
  // A projected schema owns the metadata allowance. Reuse it across row
  // groups without retaining it when the last projected schema is released.
  mutable std::mutex projected_metadata_mutex_;
  mutable std::weak_ptr<const arrow::KeyValueMetadata> projected_metadata_;
  mutable bool no_projected_metadata_{false};
};

}  // namespace zvec::detail
