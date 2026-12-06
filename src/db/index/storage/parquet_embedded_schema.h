// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <memory>
#include <arrow/result.h>
#include <zvec/ailego/buffer/memory_reservation.h>

namespace arrow {
class Buffer;
class Field;
class KeyValueMetadata;
class MemoryPool;
}  // namespace arrow

namespace zvec::detail {

// Immutable overlay for selected Parquet fields. The embedded IPC schema is
// validated once without materializing every field. The supplied pool must
// outlive this object. A missing schema or a different column count is OK.
class ParquetEmbeddedSchema {
 public:
  static arrow::Result<std::shared_ptr<ParquetEmbeddedSchema>> Open(
      const std::shared_ptr<arrow::Buffer> &encoded, int expected_fields,
      arrow::MemoryPool *pool);

  bool HasMatchingSchema() const {
    return static_cast<bool>(message_);
  }
  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> SchemaMetadata()
      const;

  arrow::Result<std::shared_ptr<arrow::Field>> Apply(
      int field_index, const std::shared_ptr<arrow::Field> &inferred) const;

 private:
  explicit ParquetEmbeddedSchema(int expected_fields)
      : expected_fields_(expected_fields) {}

  ailego::MemoryReservation reservation_;
  std::shared_ptr<arrow::Buffer> message_;
  size_t message_offset_{0};
  size_t message_size_{0};
  size_t fields_offset_{0};
  size_t metadata_offset_{0};
  int expected_fields_;
};

}  // namespace zvec::detail
