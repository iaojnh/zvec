// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <vector>
#include <zvec/db/status.h>
#include "db/common/doc_id_storage.h"

namespace zvec {

// Temporary matched IDs, not Doc objects or primary-key strings. When a pool is
// configured, the contents are pageable; replay uses fixed-size scratch. The
// caller finishes the complete scan before applying any mutations.
class DocIdBuffer {
 public:
  explicit DocIdBuffer(bool buffered = true) : buffered_(buffered) {}

  bool buffered() const {
    return buffered_;
  }

  // Gather non-contiguous scan hits without a second heap vector. Finish
  // each scan batch explicitly so a failed final write reaches the caller.
  class Writer {
   public:
    explicit Writer(DocIdBuffer &out) : out_(out) {}

    Status push(uint64_t id) {
      ids_[used_++] = id;
      if (used_ == ids_.size()) return flush();
      return Status::OK();
    }

    Status flush() {
      auto status = out_.append(ids_.data(), used_);
      if (status.ok()) used_ = 0;
      return status;
    }

   private:
    DocIdBuffer &out_;
    std::array<uint64_t, 512> ids_;
    size_t used_{0};
  };

  Status append(const uint64_t *ids, size_t count) {
    if (!ids && count) return Status::InvalidArgument("Null document IDs");
    if (count > std::numeric_limits<size_t>::max() / sizeof(uint64_t) - size_) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    "Matched document IDs overflow");
    }
    if (!count) return Status::OK();
    if (!buffered_) {
      raw_.insert(raw_.end(), ids, ids + count);
      size_ += count;
      return Status::OK();
    }
    int ret = buffer_.resize((size_ + count) * sizeof(uint64_t));
    if (ret == 0) {
      ret = buffer_.write(size_ * sizeof(uint64_t), ids,
                          count * sizeof(uint64_t));
    }
    if (ret != 0) return storage_error(ret);
    size_ += count;
    return Status::OK();
  }

  // Merge the ordered prefix of a parallel scan without materializing the
  // worker's whole result a second time.
  Status append_prefix(DocIdBuffer &&source, size_t limit) {
    const size_t count = std::min(limit, source.size());
    if (!count) return Status::OK();
    if (!size_ && count == source.size() && buffered_ == source.buffered_) {
      *this = std::move(source);
      return Status::OK();
    }
    return source.read_batches(
        count, [&](const uint64_t *ids, size_t n) { return append(ids, n); });
  }

  template <typename Consumer>
  Status for_each(const Consumer &consume) const {
    return read_batches(size_, [&](const uint64_t *ids, size_t count) {
      for (size_t i = 0; i < count; ++i) {
        auto status = consume(ids[i]);
        if (!status.ok()) return status;
      }
      return Status::OK();
    });
  }

  size_t size() const {
    return size_;
  }

 private:
  template <typename Consumer>
  Status read_batches(size_t limit, const Consumer &consume) const {
    if (!buffered_) return consume(raw_.data(), limit);
    std::array<uint64_t, 512> ids;
    for (size_t offset = 0; offset < limit;) {
      const size_t count = std::min(ids.size(), limit - offset);
      int ret = buffer_.read(offset * sizeof(uint64_t), ids.data(),
                             count * sizeof(uint64_t));
      if (ret != 0) return storage_error(ret);
      auto status = consume(ids.data(), count);
      if (!status.ok()) return status;
      offset += count;
    }
    return Status::OK();
  }

  static Status storage_error(int ret) {
    return Status(
        ret == core::IndexError_NoMemory ? StatusCode::RESOURCE_EXHAUSTED
                                         : StatusCode::INTERNAL_ERROR,
        "Cannot store/read matched document IDs: " + std::to_string(ret));
  }

  bool buffered_;
  std::vector<uint64_t> raw_;
  DocIdStorage buffer_;
  size_t size_{0};
};

}  // namespace zvec
