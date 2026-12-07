// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <arrow/acero/exec_plan.h>
#include <arrow/status.h>
#include <zvec/db/status.h>

namespace zvec::detail {

arrow::Result<arrow::acero::QueryOptions> ManagedArrowOptions(
    arrow::MemoryPool *pool, bool use_threads = true);

Status ArrowQueryError(const arrow::Status &status);

// Keep speculative allocation failures retryable until the reader has tried
// the smallest decode unit. Arrow preserves this detail through Parquet.
class ParquetAllocationLimit final : public arrow::StatusDetail {
 public:
  const char *type_id() const override {
    return "zvec.parquet.allocation_limit";
  }
  std::string ToString() const override {
    return type_id();
  }
};

inline const std::shared_ptr<arrow::StatusDetail> &ParquetLimitDetail() {
  static const std::shared_ptr<arrow::StatusDetail> detail =
      std::make_shared<ParquetAllocationLimit>();
  return detail;
}

inline arrow::Status ParquetAllocationExceedsLimit(size_t bytes, size_t limit) {
  return arrow::Status::OutOfMemory("Parquet buffer requires ", bytes,
                                    " bytes, maximum native allocation ", limit)
      .WithDetail(ParquetLimitDetail());
}

inline bool HasParquetLimitDetail(const arrow::Status &status) {
  return status.detail() &&
         dynamic_cast<const ParquetAllocationLimit *>(status.detail().get());
}

inline bool IsParquetRowLimit(const arrow::Status &status) {
  return status.IsCapacityError() && HasParquetLimitDetail(status);
}

// Preserve an already classified zvec InvalidArgument across an Acero plan.
inline arrow::Status PropagateReadInvalidArgument(const std::string &message) {
  return arrow::Status::Invalid(message).WithDetail(ParquetLimitDetail());
}

inline bool IsReadInvalidArgument(const arrow::Status &status) {
  return (status.IsCapacityError() || status.IsInvalid()) &&
         HasParquetLimitDetail(status);
}

inline StatusCode ReadStatusCode(const arrow::Status &status) {
  if (IsReadInvalidArgument(status)) return StatusCode::INVALID_ARGUMENT;
  if (status.IsOutOfMemory()) return StatusCode::RESOURCE_EXHAUSTED;
  return StatusCode::INTERNAL_ERROR;
}

inline arrow::Status ArrowReadStatus(const Status &status,
                                     const char *context = "") {
  if (status.code() == StatusCode::RESOURCE_EXHAUSTED)
    return arrow::Status::OutOfMemory(status.message());
  if (status.code() == StatusCode::INVALID_ARGUMENT)
    return PropagateReadInvalidArgument(status.message());
  return arrow::Status::ExecutionError(context, status.message());
}

inline bool IsParquetAllocationLimit(const arrow::Status &status) {
  return status.IsOutOfMemory() && HasParquetLimitDetail(status);
}

// Physical page bodies and their decompression buffers depend on the file's
// page header. Reducing the number of output rows cannot make them smaller.
class ParquetPageFailure final : public arrow::StatusDetail {
 public:
  explicit ParquetPageFailure(bool exceeds_limit)
      : exceeds_limit(exceeds_limit) {}
  const char *type_id() const override {
    return "zvec.parquet.page_allocation";
  }
  std::string ToString() const override {
    return type_id();
  }
  const bool exceeds_limit;
};

inline arrow::Status ParquetPageAllocationStatus(const arrow::Status &status) {
  if (!status.IsOutOfMemory()) return status;
  static const auto temporary = std::make_shared<ParquetPageFailure>(false);
  static const auto oversized = std::make_shared<ParquetPageFailure>(true);
  return status.WithDetail(IsParquetAllocationLimit(status) ? oversized
                                                            : temporary);
}

inline const ParquetPageFailure *GetParquetPageFailure(
    const arrow::Status &status) {
  return dynamic_cast<const ParquetPageFailure *>(status.detail().get());
}

inline bool CanSplitParquetBatch(const arrow::Status &status) {
  return status.IsOutOfMemory() && !GetParquetPageFailure(status);
}

inline arrow::Status ParquetRowReadStatus(const arrow::Status &status) {
  if (!status.IsOutOfMemory()) return status;
  const auto *page = GetParquetPageFailure(status);
  if (IsParquetAllocationLimit(status) || (page && page->exceeds_limit))
    return arrow::Status::CapacityError(
               "A single Parquet row or its page exceeds "
               "the configured capacity: ",
               status.message())
        .WithDetail(ParquetLimitDetail());
  return status;
}

// Legacy forward-store point reads expose a nullable value. Keep the reason
// until their enclosing Result/Arrow boundary can return a typed status.
class ParquetRowTooLarge : public std::bad_alloc {
 public:
  const char *what() const noexcept override {
    return "A single Parquet row or its page exceeds the configured capacity";
  }
};

class ParquetOpenError : public std::runtime_error {
 public:
  explicit ParquetOpenError(Status status)
      : std::runtime_error(status.message()), status_(std::move(status)) {}

  const Status &status() const noexcept {
    return status_;
  }

 private:
  Status status_;
};

inline void ThrowParquetReadError(const arrow::Status &status) {
  if (IsParquetRowLimit(status)) throw ParquetRowTooLarge();
  if (status.IsOutOfMemory()) throw std::bad_alloc();
}

inline Status ReadAllocationError(const std::bad_alloc &error,
                                  const char *message) {
  if (dynamic_cast<const ParquetRowTooLarge *>(&error))
    return Status::InvalidArgument(error.what());
  return Status(StatusCode::RESOURCE_EXHAUSTED, message);
}

inline arrow::Status ArrowReadAllocationError(const std::bad_alloc &error,
                                              const char *message) {
  if (dynamic_cast<const ParquetRowTooLarge *>(&error))
    return arrow::Status::CapacityError(error.what())
        .WithDetail(ParquetLimitDetail());
  return arrow::Status::OutOfMemory(message);
}

}  // namespace zvec::detail
