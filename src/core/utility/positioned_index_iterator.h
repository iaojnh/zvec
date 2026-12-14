// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

namespace zvec::core {

// Physical positions are stable across iterators on the same immutable input.
// Within a contiguous run, advancing one row increments its position by one.
class PositionedIndexIterator {
 public:
  virtual ~PositionedIndexIterator() = default;
  virtual uint64_t position() const = 0;
  // Restore a previously observed position and its unfiltered iterator rank.
  virtual int seek(uint64_t position, size_t rank) = 0;
};

}  // namespace zvec::core
