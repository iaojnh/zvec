// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <string_view>
#include <arrow/result.h>
#include <arrow/status.h>

namespace zvec::detail {

enum class ParquetReadMode { kLegacy, kBounded };

inline arrow::Result<ParquetReadMode> ParseParquetReadMode(
    const char *setting) {
  if (!setting || std::string_view(setting) == "legacy")
    return ParquetReadMode::kLegacy;
  if (std::string_view(setting) == "bounded") return ParquetReadMode::kBounded;
  return arrow::Status::Invalid(
      "ZVEC_PARQUET_READER must be set to legacy or bounded");
}

// Cache keys are shared by read paths in this process. Freeze the setting
// before the first reader opens so cached objects always use the same mode.
inline arrow::Result<ParquetReadMode> GetParquetReadMode() {
  static const auto mode =
      ParseParquetReadMode(std::getenv("ZVEC_PARQUET_READER"));
  return mode;
}

}  // namespace zvec::detail
