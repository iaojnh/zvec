// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

// Prepare every changed row before touching any visible adjacency. A failed
// preparation releases its pins without applying either direction of an edge.
class StagedGraphWrites {
 public:
  using Segment = IndexStorage::Segment;

  int add(Segment &segment, const IndexStorage::SegmentData *writes,
          size_t count) {
    std::unique_ptr<Segment::PreparedWrite> pending;
    const int ret = segment.prepare_write_batch(writes, count, &pending);
    if (ret != 0) return ret;
    writes_.push_back(std::move(pending));
    return 0;
  }

  void set_directory_update(std::function<void()> update) {
    update_directory_ = std::move(update);
  }

  void set_entry_update(std::function<void()> update) {
    update_entry_ = std::move(update);
  }

  void commit() {
    for (auto &write : writes_) write->commit();
    writes_.clear();
    if (update_directory_) update_directory_();
  }

  void publish_entry() {
    if (update_entry_) update_entry_();
  }

  using Build = std::function<int(uint32_t, StagedGraphWrites &)>;

 private:
  ailego::BudgetedVector<std::unique_ptr<Segment::PreparedWrite>> writes_;
  std::function<void()> update_directory_, update_entry_;
};

}  // namespace zvec::core
