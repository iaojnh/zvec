// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <memory>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {
class ResidentReadSegment;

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

  // Optional caller-owned, already-budgeted workspace. Its storage must
  // outlive every view; changing it first releases all existing pins.
  void set_copy_buffer(void *data, size_t bytes) {
    reset();
    copy_data_ = static_cast<char *>(data);
    copy_bytes_ = data ? bytes : 0;
  }
  char *copy_data() {
    return copy_data_ ? copy_data_ : copies.data();
  }
  size_t copy_capacity() const {
    return copy_data_ ? copy_bytes_ : copies.size();
  }

  const ResidentReadSegment *resident_reader(
      const IndexStorage::Segment::Pointer &segment, size_t hint = 0);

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

 private:
  char *copy_data_{nullptr};
  size_t copy_bytes_{0};
  // Search-local ownership prevents address reuse from confusing the cache.
  // No page is pinned by these four entries; reset still releases every pin.
  std::array<IndexStorage::Segment::Pointer, 4> reader_segments_;
  std::array<const ResidentReadSegment *, 4> readers_{};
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

inline const ResidentReadSegment *ResidentReadScope::resident_reader(
    const IndexStorage::Segment::Pointer &segment, size_t hint) {
  const size_t slot = hint & (reader_segments_.size() - 1);
  if (reader_segments_[slot] != segment) {
    reader_segments_[slot] = segment;
    readers_[slot] = dynamic_cast<const ResidentReadSegment *>(segment.get());
  }
  return readers_[slot];
}

}  // namespace zvec::core
