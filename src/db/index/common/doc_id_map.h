// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <zvec/db/status.h>
#include "db/common/doc_id_storage.h"

namespace zvec {

// Monotonic global IDs, addressed by dense segment-local position. Consecutive
// IDs need only one inline range. Keep a small budgeted prefix of gaps and
// page only the overflow. The owner provides synchronization.
class DocIdMap {
 public:
  explicit DocIdMap(bool buffered = true, size_t expected_rows = 0)
      : buffered_(buffered) {
    if (!buffered_) raw_.reserve(expected_rows);
  }

  class ReadError : public std::runtime_error {
   public:
    explicit ReadError(const Status &status)
        : std::runtime_error(status.message()), status_(status) {}
    const Status &status() const {
      return status_;
    }

   private:
    Status status_;
  };
  // Prepare all fallible storage work before publishing a document. A failed
  // insert can abandon this preparation; the next one overwrites the same slot.
  Status prepare_append(uint64_t id) {
    if (!buffered_) return Status::OK();
    if (size_ && id <= last_) {
      return Status::InvalidArgument(
          "Document IDs must be strictly increasing");
    }
    if (size_ == std::numeric_limits<size_t>::max()) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    "Document ID mapping is full");
    }
    if (size_ && id - last_ != 1) {
      Run run{size_, id};
      if (runs_ <= kSmallRuns) {
        try {
          // Only commit_append advances runs_. Reuse an abandoned slot.
          if (small_runs_.size() < runs_) small_runs_.resize(runs_);
          small_runs_[runs_ - 1] = run;
          return Status::OK();
        } catch (const std::bad_alloc &) {
          return Status(StatusCode::RESOURCE_EXHAUSTED,
                        "Insufficient document ID range budget");
        }
      }
      const size_t overflow = runs_ - kSmallRuns;
      if (overflow > std::numeric_limits<size_t>::max() / sizeof(Run)) {
        return Status(StatusCode::RESOURCE_EXHAUSTED,
                      "Document ID ranges overflow");
      }
      int ret = ranges_.resize(overflow * sizeof(Run));
      if (ret == 0)
        ret = ranges_.write((overflow - 1) * sizeof(Run), &run, sizeof(run));
      if (ret != 0)
        return Status(ret == core::IndexError_NoMemory
                          ? StatusCode::RESOURCE_EXHAUSTED
                          : StatusCode::INTERNAL_ERROR,
                      "Cannot store document ID range: " + std::to_string(ret));
    }
    return Status::OK();
  }

  // A buffered writer must prepare the same ID before publishing it.
  void commit_append(uint64_t id) {
    if (!buffered_) {
      raw_.push_back(id);
      return;
    }
    if (!size_) {
      first_ = id;
      runs_ = 1;
    } else if (id - last_ != 1) {
      ++runs_;
    }
    last_ = id;
    ++size_;
  }

  Status append(uint64_t id) {
    if (!buffered_) {
      raw_.push_back(id);
      return Status::OK();
    }
    auto status = prepare_append(id);
    if (status.ok()) commit_append(id);
    return status;
  }

  Result<uint64_t> at(size_t index) const {
    if (index >= size())
      return tl::make_unexpected(
          Status::InvalidArgument("Document position out of range"));
    if (!buffered_) return raw_[index];
    auto run = preceding(index, false);
    if (!run) return tl::make_unexpected(run.error());
    return run->global + (index - run->local);
  }

  Result<size_t> find(uint64_t id) const {
    if (!buffered_) {
      auto it = std::lower_bound(raw_.begin(), raw_.end(), id);
      if (it == raw_.end() || *it != id)
        return tl::make_unexpected(Status::NotFound("Document ID not found"));
      return static_cast<size_t>(it - raw_.begin());
    }
    if (!size_ || id < first_ || id > last_)
      return tl::make_unexpected(Status::NotFound("Document ID not found"));
    size_t end = size_;
    auto run = preceding(id, true, &end);
    if (!run) return tl::make_unexpected(run.error());
    const uint64_t delta = id - run->global;
    if (delta >= end - run->local)
      return tl::make_unexpected(Status::NotFound("Document ID lies in a gap"));
    return run->local + static_cast<size_t>(delta);
  }

  // Counting cannot report an I/O status through its legacy uint64_t API.
  // Fail explicitly rather than returning a false empty segment on read error.
  template <typename Filter>
  size_t count_filtered(const Filter &filter) const {
    if (empty()) return 0;
    if (!buffered_) return filter(raw_.data(), raw_.size());
    std::array<uint64_t, 256> ids;
    size_t used = 0;
    size_t count = 0;
    Run current{0, first_};
    for (size_t r = 1; r <= runs_; ++r) {
      Run next{size_, 0};
      if (r < runs_) {
        auto run = read_run(r);
        if (!run) throw ReadError(run.error());
        next = *run;
      }
      for (size_t i = current.local; i < next.local; ++i) {
        ids[used++] = current.global + (i - current.local);
        if (used == ids.size()) {
          count += filter(ids.data(), used);
          used = 0;
        }
      }
      current = next;
    }
    if (used) count += filter(ids.data(), used);
    return count;
  }

  size_t size() const {
    return buffered_ ? size_ : raw_.size();
  }
  bool empty() const {
    return size() == 0;
  }
  bool identity() const {
    if (buffered_) return empty() || (first_ == 0 && runs_ == 1);
    for (size_t i = 0; i < raw_.size(); ++i) {
      if (raw_[i] != i) return false;
    }
    return true;
  }
  size_t range_count() const {
    return runs_;
  }
  uint64_t front() const {
    return buffered_ ? first_ : raw_.front();
  }
  uint64_t back() const {
    return buffered_ ? last_ : raw_.back();
  }
  bool paged() const {
    return ranges_.paged();
  }

 private:
  static constexpr size_t kSmallRuns = 64;
  struct Run {
    size_t local;
    uint64_t global;
  };
  Result<Run> read_run(size_t index) const {
    if (!index) return Run{0, first_};
    if (index <= kSmallRuns) return small_runs_[index - 1];
    Run run{};
    int ret =
        ranges_.read((index - kSmallRuns - 1) * sizeof(Run), &run, sizeof(run));
    if (ret != 0)
      return tl::make_unexpected(Status(
          ret == core::IndexError_NoMemory ? StatusCode::RESOURCE_EXHAUSTED
                                           : StatusCode::INTERNAL_ERROR,
          "Cannot read document ID range: " + std::to_string(ret)));
    return run;
  }
  Result<Run> preceding(uint64_t value, bool global,
                        size_t *end = nullptr) const {
    Run found{0, first_};
    size_t lo = 1, hi = runs_;
    while (lo < hi) {
      size_t mid = lo + (hi - lo) / 2;
      auto run = read_run(mid);
      if (!run) return tl::make_unexpected(run.error());
      if ((global ? run->global : run->local) <= value) {
        found = *run;
        lo = mid + 1;
      } else {
        // The upper bound is the first local row outside the matching run.
        if (end) *end = run->local;
        hi = mid;
      }
    }
    return found;
  }
  bool buffered_;
  std::vector<uint64_t> raw_;  // Keep the mmap representation and lookup path.
  ailego::BudgetedVector<Run> small_runs_;
  DocIdStorage ranges_;
  size_t size_{0};
  size_t runs_{0};
  uint64_t first_{0};
  uint64_t last_{0};
};
}  // namespace zvec
