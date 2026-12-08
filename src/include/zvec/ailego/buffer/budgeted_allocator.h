// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <limits>
#include <memory>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::ailego {
// For live, non-evictable workspaces. Charge before allocating and reject
// pressure explicitly; never silently allocate beyond the configured pool.
template <typename T>
class BudgetedAllocator {
  struct alignas(alignof(T) > alignof(ProcessRssBudget::MaterializationStamp)
                     ? alignof(T)
                     : alignof(ProcessRssBudget::MaterializationStamp)) Header {
    size_t charged;
    ProcessRssBudget::MaterializationStamp creation;
  };

 public:
  using value_type = T;
  // sparsehash still uses the pre-allocator_traits interface.
  using pointer = T *;
  using const_pointer = const T *;
  using reference = T &;
  using const_reference = const T &;
  using size_type = size_t;
  using difference_type = ptrdiff_t;
  template <typename U>
  // The legacy allocator protocol requires this exact spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = BudgetedAllocator<U>;
  };
  size_t max_size() const noexcept {
    // T can be a pointer slot (e.g. a hash bucket), not the pointed-to object.
    // NOLINTNEXTLINE(bugprone-sizeof-expression)
    return (std::numeric_limits<size_t>::max() - sizeof(Header)) / sizeof(T);
  }
  using is_always_equal = std::true_type;
  BudgetedAllocator() = default;
  template <typename U>
  BudgetedAllocator(const BudgetedAllocator<U> &) {}
  static bool charged(const T *ptr) {
    return ptr && (reinterpret_cast<const Header *>(ptr) - 1)->charged != 0;
  }
  T *allocate(size_t n) {
    return allocate_with_policy(
        n, MemoryLimitPool::PendingAllocation::Kind::kWorkspace);
  }
  void deallocate(T *ptr, size_t) noexcept {
    if (!ptr) return;
    auto *header = reinterpret_cast<Header *>(ptr) - 1;
    const size_t charged = header->charged;
    const auto creation = header->creation;
    ::operator delete(header, std::align_val_t{alignof(Header)});
    if (charged) {
      MemoryLimitPool::get_instance().release_heap_external(
          charged, ProcessRssBudget::HeapProjection::Full(charged, creation));
    }
  }
  template <typename U>
  bool operator==(const BudgetedAllocator<U> &) const {
    return true;
  }
  template <typename U>
  bool operator!=(const BudgetedAllocator<U> &) const {
    return false;
  }

 protected:
  T *allocate_with_policy(size_t n,
                          MemoryLimitPool::PendingAllocation::Kind kind,
                          std::chrono::milliseconds wait = {}) {
    if (n > max_size()) throw std::bad_alloc();
    // Count T slots even when T itself is a pointer.
    // NOLINTNEXTLINE(bugprone-sizeof-expression)
    const size_t bytes = sizeof(Header) + n * sizeof(T);
    auto &pool = MemoryLimitPool::get_instance();
    const size_t charge = pool.capacity() ? bytes : 0;
    using Pending = MemoryLimitPool::PendingAllocation;
    Pending pending(pool, kind);
    if (!pending.reserve(charge) &&
        !(wait.count() != 0 && pool.wait_for_available(charge, wait) &&
          pending.reserve(charge))) {
      throw std::bad_alloc();
    }
    void *raw = ::operator new(bytes, std::align_val_t{alignof(Header)});
    const auto creation = pending.commit();
    auto *header = new (raw) Header{charge, creation};
    return reinterpret_cast<T *>(header + 1);
  }
  T *allocate_unbudgeted(size_t n) {
    if (n > max_size()) throw std::bad_alloc();
    // NOLINTNEXTLINE(bugprone-sizeof-expression)
    const size_t bytes = sizeof(Header) + n * sizeof(T);
    void *raw = ::operator new(bytes, std::align_val_t{alignof(Header)});
    auto *header = new (raw) Header{0, {}};
    return reinterpret_cast<T *>(header + 1);
  }
};

// Allocator that charges MemoryLimitPool only when enabled (e.g. BufferPool
// build paths) and falls back to plain heap allocation when disabled (MMAP).
template <typename T>
class ConditionalBudgetedAllocator : public BudgetedAllocator<T> {
 public:
  using is_always_equal = std::false_type;
  using propagate_on_container_copy_assignment = std::true_type;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;

  template <typename U>
  // The allocator protocol requires this exact spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = ConditionalBudgetedAllocator<U>;
  };

  explicit ConditionalBudgetedAllocator(bool enabled = true) noexcept
      : enabled_(enabled) {}
  template <typename U>
  ConditionalBudgetedAllocator(
      const ConditionalBudgetedAllocator<U> &other) noexcept
      : enabled_(other.enabled()) {}

  bool enabled() const noexcept {
    return enabled_;
  }

  T *allocate(size_t n) {
    if (!enabled_) {
      return this->allocate_unbudgeted(n);
    }
    return this->allocate_with_policy(
        n, MemoryLimitPool::PendingAllocation::Kind::kWorkspace);
  }

  template <typename U>
  bool operator==(const ConditionalBudgetedAllocator<U> &other) const noexcept {
    return enabled_ == other.enabled();
  }
  template <typename U>
  bool operator!=(const ConditionalBudgetedAllocator<U> &other) const noexcept {
    return enabled_ != other.enabled();
  }

 private:
  bool enabled_{true};
};

// For workspaces with a fallback when admission fails. May reclaim idle
// backing, without waiting for another owner to release memory.
template <typename T>
class NoWaitBudgetedAllocator : public BudgetedAllocator<T> {
 public:
  template <typename U>
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = NoWaitBudgetedAllocator<U>;
  };

  NoWaitBudgetedAllocator() = default;
  template <typename U>
  NoWaitBudgetedAllocator(const NoWaitBudgetedAllocator<U> &) {}

  T *allocate(size_t count) {
    using Pending = MemoryLimitPool::PendingAllocation;
    return this->allocate_with_policy(count, Pending::Kind::kExternal);
  }
};

// Used when a synchronous path can proceed with already admitted buffers.
template <typename T>
class OptionalBudgetedAllocator : public BudgetedAllocator<T> {
 public:
  template <typename U>
  // The allocator protocol requires this exact spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = OptionalBudgetedAllocator<U>;
  };

  OptionalBudgetedAllocator() = default;
  template <typename U>
  OptionalBudgetedAllocator(const OptionalBudgetedAllocator<U> &) {}
  T *allocate(size_t n) {
    return this->allocate_with_policy(
        n, MemoryLimitPool::PendingAllocation::Kind::kLockedExternal);
  }
};
template <typename T>
class ProcessRssAllocator {
  struct alignas(alignof(T) > alignof(ProcessRssBudget::MaterializationStamp)
                     ? alignof(T)
                     : alignof(ProcessRssBudget::MaterializationStamp)) Header {
    ProcessRssBudget::MaterializationStamp stamp;
  };

 public:
  using value_type = T;
  using is_always_equal = std::true_type;

  ProcessRssAllocator() = default;
  template <typename U>
  ProcessRssAllocator(const ProcessRssAllocator<U> &) {}

  size_t max_size() const noexcept {
    return (std::numeric_limits<size_t>::max() - sizeof(Header)) / sizeof(T);
  }

  static constexpr size_t allocation_size(size_t count) noexcept {
    return sizeof(Header) + count * sizeof(T);
  }

  T *allocate(size_t count) {
    if (count > max_size()) throw std::bad_alloc();
    const size_t bytes = allocation_size(count);
    auto &pool = MemoryLimitPool::get_instance();
    if (!pool.reserve_process_backing(bytes)) throw std::bad_alloc();
    void *raw;
    try {
      raw = ::operator new(bytes, std::align_val_t{alignof(Header)});
    } catch (...) {
      pool.finish_process_backing(bytes, false);
      throw;
    }
    auto *header = new (raw) Header{pool.finish_process_backing(bytes, true)};
    return reinterpret_cast<T *>(header + 1);
  }

  void deallocate(T *data, size_t count) noexcept {
    if (!data) return;
    auto *header = reinterpret_cast<Header *>(data) - 1;
    const auto stamp = header->stamp;
    ::operator delete(header, std::align_val_t{alignof(Header)});
    MemoryLimitPool::get_instance().release_heap_process_backing(
        allocation_size(count), stamp);
  }

  template <typename U>
  bool operator==(const ProcessRssAllocator<U> &) const noexcept {
    return true;
  }
  template <typename U>
  bool operator!=(const ProcessRssAllocator<U> &) const noexcept {
    return false;
  }
};

// Allocations in a shared container type can belong to different budgets.
// Propagate the selection with the storage across result handoff and swap.
template <typename T>
class WorkspaceAllocator {
 public:
  using value_type = T;
  using propagate_on_container_copy_assignment = std::true_type;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;

  WorkspaceAllocator() = default;
  explicit WorkspaceAllocator(bool process_rss) : process_rss_(process_rss) {}
  template <typename U>
  WorkspaceAllocator(const WorkspaceAllocator<U> &other) noexcept
      : process_rss_(other.process_rss()) {}

  bool process_rss() const noexcept {
    return process_rss_;
  }

  size_t max_size() const noexcept {
    return process_rss_ ? ProcessRssAllocator<T>{}.max_size()
                        : BudgetedAllocator<T>{}.max_size();
  }

  T *allocate(size_t count) {
    return process_rss_ ? ProcessRssAllocator<T>{}.allocate(count)
                        : BudgetedAllocator<T>{}.allocate(count);
  }

  void deallocate(T *data, size_t count) noexcept {
    if (process_rss_) {
      ProcessRssAllocator<T>{}.deallocate(data, count);
    } else {
      BudgetedAllocator<T>{}.deallocate(data, count);
    }
  }

  template <typename U>
  bool operator==(const WorkspaceAllocator<U> &other) const noexcept {
    return process_rss_ == other.process_rss();
  }
  template <typename U>
  bool operator!=(const WorkspaceAllocator<U> &other) const noexcept {
    return !(*this == other);
  }

 private:
  bool process_rss_{false};
};

}  // namespace zvec::ailego
