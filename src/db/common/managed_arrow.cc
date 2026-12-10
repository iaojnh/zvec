// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/common/managed_arrow.h"

namespace zvec::detail {

Status ArrowQueryError(const arrow::Status &status) {
  return Status(ReadStatusCode(status), status.ToString());
}

}  // namespace zvec::detail
