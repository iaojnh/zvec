// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <new>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/buffer/process_rss_budget.h>
#include <zvec/ailego/internal/platform.h>

// Include in exactly one translation unit per test binary. Only the calling
// thread opts in, so background storage and worker allocations are unaffected.
namespace {
thread_local size_t refused_aligned_size = 0;
}  // namespace

void *operator new(size_t size, std::align_val_t alignment) {
  if (refused_aligned_size && size == refused_aligned_size)
    throw std::bad_alloc();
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
  refused_aligned_size = bytes + sizeof(size_t) +
                         sizeof(ailego::ProcessRssBudget::MaterializationStamp);
  const auto restore =
      ailego::ScopeGuard::Make([] { refused_aligned_size = 0; });
  return run();
}

}  // namespace zvec::test_util
