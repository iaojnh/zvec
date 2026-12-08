// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace zvec::detail {

class MemoryBudgetTestPeer {
 public:
  static bool reset_idle_allowances() {
    return true;
  }
};

}  // namespace zvec::detail
