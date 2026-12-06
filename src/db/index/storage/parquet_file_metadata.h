// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <arrow/result.h>
#include <arrow/type_fwd.h>
#include "db/index/storage/parquet_footer_directory.h"

namespace zvec::detail {

// Account for the private Arrow metadata object, its two vectors, and copies
// of each key and value before constructing them. The result owns the charge.
class ParquetMetadataSize {
 public:
  arrow::Status Add(uint64_t key_bytes, uint64_t value_bytes);
  using Fill = arrow::Status (*)(void *, arrow::KeyValueMetadata &);
  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> Build(
      void *context, Fill fill) const;
  size_t count() const {
    return count_;
  }
  size_t bytes() const {
    return bytes_;
  }

 private:
  size_t count_{0};
  size_t bytes_{256};
};

// Read only the file-level Thrift metadata. Arrow projected readers omit the
// first embedded schema entry, whereas a full schema can need the raw footer.
arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>>
ReadParquetFileMetadata(const ParquetFooterDirectory &directory,
                        ParquetFooterDirectory::Input input,
                        bool omit_arrow_schema);

}  // namespace zvec::detail
