// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/core/framework/index_error.h>

namespace zvec::core {

// Keep retryable resource failures distinct from the caller's ordinary
// failure (e.g. unreadable data or a missing quantizer).
inline int NormalizeReadStatus(int status, int fallback) noexcept {
  if (status == 0 || status == IndexError_NoMemory || status == IndexError_Busy)
    return status;
  return fallback;
}

}  // namespace zvec::core
