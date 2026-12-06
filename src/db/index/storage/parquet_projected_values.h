// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>
#include <arrow/result.h>
#include <arrow/type_fwd.h>

namespace zvec::detail {

// Arrow's fixed-list reader expects width child slots even for missing parents.
// Read those levels as regular LIST and restore the missing slots after decode.
arrow::Result<std::shared_ptr<arrow::Field>> ProjectedParquetReaderField(
    const std::shared_ptr<arrow::Field> &expected);

// All types except fixed-list subtrees are supplied directly by Arrow.
arrow::Result<std::shared_ptr<arrow::Array>> RestoreProjectedParquetArray(
    std::shared_ptr<arrow::Array> array,
    const std::shared_ptr<arrow::Field> &expected, arrow::MemoryPool *pool);

}  // namespace zvec::detail
