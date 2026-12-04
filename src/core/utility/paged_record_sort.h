// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_error.h>

namespace zvec::core {

// A failed large tile causes an immediate retry with a smaller one. Reclaim
// resident pages if possible, without waiting for a larger tile to fit.
template <typename T>
class PagedSortWorkspaceAllocator : public ailego::BudgetedAllocator<T> {
 public:
  template <typename U>
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = PagedSortWorkspaceAllocator<U>;
  };

  PagedSortWorkspaceAllocator() = default;
  template <typename U>
  PagedSortWorkspaceAllocator(const PagedSortWorkspaceAllocator<U> &) {}

  T *allocate(size_t n) {
    using Pending = ailego::MemoryLimitPool::PendingAllocation;
    return this->allocate_with_policy(n, Pending::Kind::kExternal);
  }
};

// External merge sort for fixed-width scratch records. Only three bounded
// tiles are on the heap; the runs and merge output share the same file.
// Reserve room for twice the record count so both sets of runs use one file.
// The sorted records always start at offset zero.
template <typename T, typename Compare, typename Buffer>
int SortPagedRecords(Buffer *records, Compare less, size_t count) {
  static_assert(std::is_trivially_copyable<T>::value,
                "Scratch records must be trivially copyable");
  if (count > records->size() / sizeof(T) / 2) {
    return IndexError_InvalidArgument;
  }
  if (count < 2) return 0;
  size_t tile = std::min(count, std::max<size_t>(1, 64 * 1024 / sizeof(T)));
  std::vector<T, PagedSortWorkspaceAllocator<T>> workspace;
  for (;;) {
    const bool merge = tile < count;
    try {
      workspace.resize(merge ? 3 * tile : tile);
      break;
    } catch (const std::bad_alloc &) {
      if (tile == 1) return IndexError_NoMemory;
      tile = std::max<size_t>(1, tile / (merge ? 2 : 3));
    }
  }
  T *left = workspace.data();
  for (size_t first = 0; first < count; first += tile) {
    const size_t n = std::min(tile, count - first);
    int ret = records->read(first * sizeof(T), left, n * sizeof(T));
    if (ret != 0) return ret;
    std::sort(left, left + n, less);
    ret = records->write(first * sizeof(T), left, n * sizeof(T));
    if (ret != 0) return ret;
  }
  if (count <= tile) return 0;
  size_t input_base = 0;
  size_t output_base = count * sizeof(T);
  int ret = 0;
  T *right = left + tile;
  T *merged = right + tile;
  for (size_t width = tile; width < count;) {
    for (size_t first = 0; first < count;) {
      const size_t middle = first + std::min(width, count - first);
      const size_t end = middle + std::min(width, count - middle);
      size_t left_offset = first, right_offset = middle;
      size_t left_count = 0, right_count = 0;
      size_t left_index = 0, right_index = 0;
      size_t written = first, pending = 0;
      while (left_offset < middle || right_offset < end ||
             left_index < left_count || right_index < right_count) {
        if (left_index == left_count && left_offset < middle) {
          left_count = std::min(tile, middle - left_offset);
          ret = records->read(input_base + left_offset * sizeof(T), left,
                              left_count * sizeof(T));
          if (ret != 0) return ret;
          left_offset += left_count;
          left_index = 0;
        }
        if (right_index == right_count && right_offset < end) {
          right_count = std::min(tile, end - right_offset);
          ret = records->read(input_base + right_offset * sizeof(T), right,
                              right_count * sizeof(T));
          if (ret != 0) return ret;
          right_offset += right_count;
          right_index = 0;
        }
        if (right_index == right_count ||
            (left_index < left_count &&
             !less(right[right_index], left[left_index]))) {
          merged[pending++] = left[left_index++];
        } else {
          merged[pending++] = right[right_index++];
        }
        if (pending == tile) {
          ret = records->write(output_base + written * sizeof(T), merged,
                               pending * sizeof(T));
          if (ret != 0) return ret;
          written += pending;
          pending = 0;
        }
      }
      if (pending) {
        ret = records->write(output_base + written * sizeof(T), merged,
                             pending * sizeof(T));
        if (ret != 0) return ret;
      }
      first = end;
    }
    std::swap(input_base, output_base);
    width = width > count / 2 ? count : width * 2;
  }
  if (input_base != 0) {
    for (size_t first = 0; first < count; first += tile) {
      const size_t bytes = std::min(tile, count - first) * sizeof(T);
      ret = records->read(input_base + first * sizeof(T), left, bytes);
      if (ret != 0) return ret;
      ret = records->write(first * sizeof(T), left, bytes);
      if (ret != 0) return ret;
    }
  }
  return 0;
}

struct KeyOrderRecord {
  uint64_t key{0};
  uint32_t id{0};
  uint32_t padding{0};
};

}  // namespace zvec::core
