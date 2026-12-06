// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <arrow/result.h>
#include <parquet/column_reader.h>

namespace zvec::detail {

// Adjacent physical leaves must describe the same occurrences of their shared
// ancestor. Arrow assembles the array using the levels of one descendant.
class ParquetSharedLevels {
 public:
  virtual ~ParquetSharedLevels() = default;

  static arrow::Result<std::shared_ptr<ParquetSharedLevels>> Make(
      const parquet::SchemaDescriptor &schema, arrow::MemoryPool *pool);
  virtual std::unique_ptr<parquet::PageReader> observe(
      int leaf, std::unique_ptr<parquet::PageReader> pages) = 0;
  virtual arrow::Status finish() const = 0;
};

}  // namespace zvec::detail
