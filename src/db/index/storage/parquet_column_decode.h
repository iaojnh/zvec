// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <arrow/io/type_fwd.h>
#include <arrow/result.h>
#include <arrow/type_fwd.h>
#include <parquet/type_fwd.h>
#include <parquet/types.h>

namespace parquet {
class PageReader;
}

namespace zvec::detail {

struct ParquetDecodeChunk {
  int64_t offset;
  int64_t length;
  int64_t num_values;
  parquet::Compression::type codec;
  bool always_compressed = false;
  int64_t legacy_tail_bytes = 0;
  bool unknown_dictionary_version = false;
  bool unknown_compression_version = false;
  // Used by the one-column metadata adapter. The checked page reader always
  // uses the bounded range above, including any writer-specific tail.
  int64_t data_page_offset = -1;
  int64_t uncompressed_size = -1;
};

arrow::Status ValidateParquetChunk(const ParquetDecodeChunk &chunk,
                                   const parquet::ColumnDescriptor &descriptor,
                                   int64_t file_size, int64_t group_rows);

// Parquet's page-reader interface reports allocation and I/O failures by
// exception. Its consumers translate these at their Arrow status boundary.
std::unique_ptr<parquet::PageReader> OpenBoundedParquetPages(
    std::shared_ptr<arrow::io::RandomAccessFile> file,
    const ParquetDecodeChunk &chunk,
    const parquet::ReaderProperties &properties);

// A batch of complete logical rows from one leaf. Its D/R arrays are borrowed
// until the decoder is destroyed or next_rows is called again. Flat required
// leaves omit definitions, and all flat leaves omit repetitions.
struct ParquetLeafBatch {
  std::shared_ptr<arrow::Array> values;
  const int16_t *definitions = nullptr;
  const int16_t *repetitions = nullptr;
  int64_t num_levels = 0;
  int64_t num_rows = 0;
};

class ParquetLeafDecoder {
 public:
  // Open copies only the primitive descriptor and its D/R levels.
  static arrow::Result<std::unique_ptr<ParquetLeafDecoder>> Open(
      std::shared_ptr<arrow::io::RandomAccessFile> file,
      std::shared_ptr<arrow::DataType> leaf_type,
      const parquet::ColumnDescriptor &descriptor, ParquetDecodeChunk chunk,
      int64_t group_rows, arrow::MemoryPool *output_pool,
      arrow::MemoryPool *page_pool, size_t required_retained = 0);
  virtual ~ParquetLeafDecoder() = default;
  virtual size_t cursor_bytes() const = 0;

  // Empty containers have no leaf slot. Optional ancestor structs retain a
  // null slot for each absent parent within the nearest repeated ancestor.
  // An empty batch with no values array signals EOF.
  virtual arrow::Result<ParquetLeafBatch> next_rows(int64_t max_rows) = 0;
};

// A single projected column in one row group. The caller can release its
// Parquet schema after Open. Returned arrays retain buffers from output_pool.
class ParquetColumnDecoder {
 public:
  static arrow::Result<std::unique_ptr<ParquetColumnDecoder>> Open(
      std::shared_ptr<arrow::io::RandomAccessFile> file,
      std::shared_ptr<arrow::Field> field,
      const parquet::ColumnDescriptor &descriptor, ParquetDecodeChunk chunk,
      int64_t group_rows, arrow::MemoryPool *output_pool,
      arrow::MemoryPool *page_pool, size_t required_retained = 0);
  virtual ~ParquetColumnDecoder() = default;
  // Charged cursor heap that must coexist with the next projected column.
  virtual size_t cursor_bytes() const = 0;

  // Returns min(max_rows, remaining rows) complete rows, or nullptr at EOF.
  virtual arrow::Result<std::shared_ptr<arrow::Array>> next_rows(
      int64_t max_rows) = 0;
};

}  // namespace zvec::detail
