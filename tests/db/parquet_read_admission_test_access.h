// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <thread>
#include "db/index/storage/parquet_read_admission.h"

namespace zvec::detail {
struct ParquetReadAdmissionTestAccess {
  static bool WaitForQueueSize(size_t expected) {
    auto &admission = ParquetReadAdmission::instance();
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    do {
      {
        std::lock_guard lock(admission.mutex_);
        size_t queued = 0;
        for (auto *waiter = admission.head_; waiter; waiter = waiter->next) {
          ++queued;
        }
        if (queued == expected) return true;
      }
      std::this_thread::yield();
    } while (Clock::now() < deadline);
    return false;
  }
};
}  // namespace zvec::detail
