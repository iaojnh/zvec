// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <new>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/buffer/process_rss_budget.h>
#include <zvec/ailego/internal/platform.h>

// Include in exactly one translation unit per test binary. Faults are
// thread-local unless a test explicitly requests a single worker failure.
namespace {
thread_local size_t refused_aligned_size = 0;
thread_local bool driving_workers = false;
std::atomic<size_t> refused_worker_size{0};

size_t AllocationWithHeader(size_t bytes) {
  return bytes + sizeof(size_t) +
         sizeof(zvec::ailego::ProcessRssBudget::MaterializationStamp);
}
}  // namespace

void *operator new(size_t size, std::align_val_t alignment) {
  if (refused_aligned_size && size == refused_aligned_size)
    throw std::bad_alloc();
  if (!driving_workers && size && refused_worker_size.load() == size) {
    size_t expected = size;
    if (refused_worker_size.compare_exchange_strong(expected, 0))
      throw std::bad_alloc();
  }
  void *memory =
      ailego_aligned_malloc(size ? size : 1, static_cast<size_t>(alignment));
  if (!memory) throw std::bad_alloc();
  return memory;
}

void operator delete(void *memory, std::align_val_t) noexcept {
  ailego_aligned_free(memory);
}

void operator delete(void *memory, size_t,
                     std::align_val_t alignment) noexcept {
  ::operator delete(memory, alignment);
}

namespace zvec::test_util {

// Account for the aligned BudgetedAllocator header used even by an
// uncharged PQ model. Restrict each fault to the requested allocation.
template <class Run>
int RefusePqAllocation(size_t bytes, const Run &run) {
  refused_aligned_size = AllocationWithHeader(bytes);
  const auto restore =
      ailego::ScopeGuard::Make([] { refused_aligned_size = 0; });
  return run();
}

}  // namespace zvec::test_util
