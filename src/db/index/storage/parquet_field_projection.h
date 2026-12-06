// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <memory>
#include <arrow/result.h>
#include <arrow/type.h>
#include <parquet/schema.h>
#include "db/index/storage/parquet_footer_directory.h"

namespace zvec::detail {

struct ParquetFieldProjection {
  int first_leaf;
  std::shared_ptr<parquet::SchemaDescriptor> descriptor;
  std::shared_ptr<arrow::Field> field;
  size_t field_bytes = 0;
};

// Estimates for privately allocated Arrow/Parquet schema objects. Exact Arrow
// buffers and the footer directory use their own managed allocations.
struct ParquetProjectionEstimate {
  size_t nodes = 0;
  size_t leaves = 0;
  size_t name_bytes = 0;
  size_t path_segments = 0;
  size_t path_name_bytes = 0;
  size_t field_bytes = 0;
  size_t descriptor_bytes = 0;
  size_t peak_bytes = 0;
};

enum class ParquetProjectionShape { Flat, Nested };

struct ParquetProjectionHeapStats {
  size_t attempts;
  size_t refusals;
  size_t over_capacity_refusals;
  size_t live_estimated_bytes;
  size_t peak_estimated_bytes;
  size_t active_builders;
  size_t peak_active_builders;
};

arrow::Result<ParquetProjectionEstimate> EstimateParquetFieldProjection(
    const ParquetFooterDirectory &, int node_index);
ParquetProjectionHeapStats GetParquetProjectionHeapStats(
    ParquetProjectionShape);
// Allows a reader to switch to a compact plan on estimate pressure while
// preserving genuine allocation, I/O and schema failures.
bool IsParquetProjectionPressure(const arrow::Status &);
bool IsParquetProjectionOverCapacity(const arrow::Status &);
arrow::Result<ParquetFieldProjection> ProjectParquetField(
    ParquetFooterDirectory::Input, const ParquetFooterDirectory &,
    int node_index, size_t retained = 0);
// Reconstruct the physical descriptor for a reader which already owns the
// matching Arrow field. The field in this result is empty.
arrow::Result<ParquetFieldProjection> ProjectParquetDescriptor(
    ParquetFooterDirectory::Input, const ParquetFooterDirectory &,
    int node_index, size_t retained = 0);
arrow::Result<parquet::Compression::type> ParquetChunkCompression(int codec);
}  // namespace zvec::detail
