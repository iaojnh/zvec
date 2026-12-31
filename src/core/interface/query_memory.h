// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "algorithm/diskann/diskann_read_memory.h"

namespace zvec::core_interface {

struct SearchResult;

// Streamers and reformers require standard containers. Keep one reservation
// per buffer, declared before it so the charge outlives the allocation.
class QueryReservation {
 public:
  template <typename T>
  void reserve(std::vector<T> &values, size_t count,
               ailego::AllocationBudget budget) {
    if (budget == ailego::AllocationBudget::kProcess) {
      process_.reserve(values, count);
    } else if (budget == ailego::AllocationBudget::kWorkspace) {
      ailego::ReserveVectorCapacity(values, workspace_, count);
    }
  }

  void reserve(std::string &value, size_t bytes,
               ailego::AllocationBudget budget) {
    if (budget == ailego::AllocationBudget::kProcess) {
      process_.resize(value, bytes);
      value.clear();
    } else if (budget == ailego::AllocationBudget::kWorkspace) {
      ailego::ReserveStringCapacity(value, workspace_, bytes);
    }
  }

 private:
  ailego::MemoryReservation workspace_;
  core::DiskAnnReadReservation process_;
};

// Result storage is created by the streamer. Hold admission until the
// documents take ownership or the search exits without publishing them.
class ResultReservation {
 public:
  explicit ResultReservation(ailego::AllocationBudget budget)
      : budget_(budget) {}
  ResultReservation(const ResultReservation &) = delete;
  ResultReservation &operator=(const ResultReservation &) = delete;
  ~ResultReservation();

  void reserve(size_t rows, size_t vector_bytes = 0);
  void retain(SearchResult &result);

 private:
  void reserve_process(size_t bytes);

  const ailego::AllocationBudget budget_;
  ailego::MemoryReservation workspace_;
  size_t pending_{0};
};

}  // namespace zvec::core_interface
