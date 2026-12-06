// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <arrow/result.h>
#include <arrow/type_fwd.h>
#include <parquet/type_fwd.h>

namespace zvec::detail {

// Arrow type of the raw values produced by Parquet's RecordReader.
arrow::Result<std::shared_ptr<arrow::DataType>> ParquetLeafStorage(
    const std::shared_ptr<arrow::DataType> &target,
    const parquet::ColumnDescriptor &descriptor);
arrow::Result<std::shared_ptr<arrow::Array>> ConvertParquetLeafValues(
    std::shared_ptr<arrow::Array> values,
    const std::shared_ptr<arrow::DataType> &target, arrow::MemoryPool *pool);

// Child slots are packed in order across present fixed-width parents. The
// validity bitmap starts at bit zero. The no-padding case retains the child.
arrow::Result<std::shared_ptr<arrow::ArrayData>> PadFixedParquetValues(
    std::shared_ptr<arrow::ArrayData> packed_child, int32_t width,
    int64_t parent_count, int64_t parent_null_count,
    const std::shared_ptr<arrow::Buffer> &parent_validity,
    arrow::MemoryPool *pool);

// Restore fixed-width child slots for a reconstructed standard Parquet LIST.
arrow::Result<std::shared_ptr<arrow::Array>> FixedParquetList(
    const arrow::ListArray &lists,
    const std::shared_ptr<arrow::DataType> &target, arrow::MemoryPool *pool);

}  // namespace zvec::detail
