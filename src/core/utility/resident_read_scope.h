// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <memory>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

// Internal, non-escaping views. The scope owns the actual pool and one pin per
// distinct resident page; callers must finish using its pointers before reset.
// Cross-page records can use a bounded inline copy. No heap allocation or
// idle worker cache is needed for these reads.
class ResidentReadScope {
 public:
  static constexpr size_t kMaxReads = 512;
  static constexpr size_t kLookupSize = kMaxReads * 2;
  static constexpr size_t kCrossPageBytes = 16 * 1024;

  ResidentReadScope() = default;
  ResidentReadScope(const ResidentReadScope &) = delete;
  ResidentReadScope &operator=(const ResidentReadScope &) = delete;
  ~ResidentReadScope() {
    reset();
  }

  void reset() {
    if (owner && pinned_count) owner->release_pages(ids.data(), pinned_count);
    pinned_count = 0;
    copied_bytes = 0;
    owner.reset();
  }

  const void *data(size_t index) const {
    return values[index];
  }

  // Populated only after storage generation and range validation.
  std::shared_ptr<ailego::VecBufferPoolHandle> owner;
  std::array<ailego::block_id_t, kMaxReads> ids;
  std::array<char *, kMaxReads> pages;
  std::array<const void *, kMaxReads> values;
  std::array<uint16_t, kLookupSize> lookup;
  // Left uninitialized: only published copied ranges are read. Avoid clearing
  // the full workspace for each graph expansion.
  alignas(AILEGO_CACHE_LINE_SIZE) std::array<char, kCrossPageBytes> copies;
  size_t pinned_count{0};
  size_t copied_bytes{0};
};

// Optional resident-only capability. Unsupported, cold and oversized batches
// use their existing owning read path after the scope has released every pin.
class ResidentReadSegment {
 public:
  virtual ~ResidentReadSegment() = default;
  virtual bool try_read_resident_views(
      const IndexStorage::Segment::BorrowedRead *reads, size_t count,
      ResidentReadScope &scope) const = 0;
};

}  // namespace zvec::core
