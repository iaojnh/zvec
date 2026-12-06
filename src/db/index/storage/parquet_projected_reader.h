// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>
#include "db/index/storage/parquet_column_decode.h"

namespace zvec::detail {
// The one-field Parquet schema is only borrowed during Open. Chunks follow
// its physical leaf order; the decoder owns the state required by later
// batches. If the field is known to be inferred directly from this physical
// schema, the caller can omit the selected field's IPC overlay.
arrow::Result<std::unique_ptr<ParquetColumnDecoder>> OpenProjectedParquetColumn(
    std::shared_ptr<arrow::io::RandomAccessFile> file,
    std::shared_ptr<arrow::Field> field,
    const parquet::SchemaDescriptor &schema,
    const std::vector<ParquetDecodeChunk> &chunks, int64_t group_rows,
    arrow::MemoryPool *output_pool, arrow::MemoryPool *page_pool,
    size_t required_retained = 0, bool use_embedded_field = true);
}  // namespace zvec::detail
