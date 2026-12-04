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

#include <array>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>
#include "utility/appendable_build_buffer.h"
#include "utility/paged_record_sort.h"
#include "flat_utility.h"

namespace zvec::core {

// Collect keys in feature order. Consecutive ordinal keys, as used by IVF
// centroids, can emit both segments directly without a paged sort.
class FlatDumpKeys {
 public:
  explicit FlatDumpKeys(
      bool paged = ailego::MemoryLimitPool::get_instance().capacity() != 0,
      const IndexDumper *dumper = nullptr)
      : scratch_dumper_(dumper), paged_(paged) {}

  int append(uint64_t key) try {
    if (count_ >= std::numeric_limits<uint32_t>::max() ||
        count_ >=
            std::numeric_limits<size_t>::max() / (2 * sizeof(KeyOrderRecord)))
      return IndexError_IndexFull;
    if (!paged_) {
      keys_.push_back(key);
      ++count_;
      return 0;
    }
    if (ordinal_keys_ && key == count_) {
      ++count_;
      return 0;
    }
    const KeyOrderRecord record{key, static_cast<uint32_t>(count_), 0};
    if (disk_backed_ || !try_append_in_memory(record, memory_limit_)) {
      const int ret = append_to_disk(record);
      if (ret != 0) {
        if (disk_backed_ ||
            (ret != IndexError_OpenFile && ret != IndexError_CreateFile) ||
            !try_append_in_memory(record, memory_records_.max_size())) {
          return ret;
        }
        // Scratch is unavailable. Keep sorting in budgeted memory while
        // allocations fit, and retry spilling only if that budget runs out.
        memory_limit_ = memory_records_.max_size();
      }
    }
    ordinal_keys_ = false;
    ++count_;
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  size_t size() const {
    return count_;
  }

  int write_keys(IndexDumper *dumper,
                 const std::string &name = FLAT_SEGMENT_KEYS_SEG_ID) const {
    return write_values<uint64_t>(
        dumper, name, [](const auto &record) { return record.key; });
  }

  int write_mapping(IndexDumper *dumper,
                    const std::string &name = FLAT_SEGMENT_MAPPING_SEG_ID) try {
    if (!paged_) {
      mapping_.resize(count_);
      std::iota(mapping_.begin(), mapping_.end(), 0);
      std::sort(mapping_.begin(), mapping_.end(), [&](uint32_t a, uint32_t b) {
        return keys_[a] != keys_[b] ? keys_[a] < keys_[b] : a < b;
      });
    } else if (disk_backed_) {
      int ret = records_.resize(2 * count_ * sizeof(KeyOrderRecord));
      if (ret != 0) return ret;
      ret = SortPagedRecords<KeyOrderRecord>(&records_, key_order, count_);
      if (ret != 0) return ret;
    } else if (!ordinal_keys_) {
      std::sort(memory_records_.begin(), memory_records_.end(), key_order);
    }
    return write_values<uint32_t>(dumper, name,
                                  [](const auto &record) { return record.id; });
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

 private:
  static bool key_order(const KeyOrderRecord &a, const KeyOrderRecord &b) {
    return a.key != b.key ? a.key < b.key : a.id < b.id;
  }

  bool reserve_memory(size_t count) try {
    memory_records_.reserve(count);
    return true;
  } catch (const std::bad_alloc &) {
    return false;
  }

  bool try_append_in_memory(const KeyOrderRecord &record, size_t limit) {
    const size_t needed = count_ + 1;
    if (needed > limit) return false;
    const size_t capacity = memory_records_.capacity();
    if (needed > capacity) {
      const size_t grown = std::min(limit, std::max(needed, 2 * capacity));
      if (!reserve_memory(grown) &&
          (grown == needed || !reserve_memory(needed))) {
        return false;
      }
    }
    if (ordinal_keys_) {
      for (size_t i = 0; i < count_; ++i) {
        memory_records_.push_back({i, static_cast<uint32_t>(i), 0});
      }
    }
    memory_records_.push_back(record);
    return true;
  }

  int append_to_disk(const KeyOrderRecord &record) {
    const auto directory = !disk_backed_ && scratch_dumper_
                               ? scratch_dumper_->scratch_directory()
                               : std::string{};
    int ret = records_.resize((count_ + 1) * sizeof(record), directory);
    if (ret != 0) return ret;
    if (!disk_backed_) {
      ret = ordinal_keys_ ? materialize_ordinal_prefix()
                          : records_.write(0, memory_records_.data(),
                                           count_ * sizeof(record));
      if (ret != 0) return ret;
    }
    ret = records_.write(count_ * sizeof(record), &record, sizeof(record));
    if (ret != 0) return ret;
    if (!disk_backed_) {
      ailego::BudgetedVector<KeyOrderRecord>{}.swap(memory_records_);
      disk_backed_ = true;
    }
    return 0;
  }

  // The first non-ordinal key makes earlier rows part of the general sort.
  int materialize_ordinal_prefix() {
    std::array<KeyOrderRecord, 1024> records{};
    for (size_t first = 0; first < count_; first += records.size()) {
      const size_t n = std::min(records.size(), count_ - first);
      for (size_t i = 0; i < n; ++i) {
        const auto id = static_cast<uint32_t>(first + i);
        records[i] = {id, id, 0};
      }
      const int ret =
          records_.write(first * sizeof(KeyOrderRecord), records.data(),
                         n * sizeof(KeyOrderRecord));
      if (ret != 0) return ret;
    }
    return 0;
  }

  template <typename T, typename Extract>
  int write_values(IndexDumper *dumper, const std::string &name,
                   Extract extract) const {
    if (!dumper) return IndexError_InvalidArgument;
    std::array<KeyOrderRecord, 1024> records{};
    std::array<T, 1024> values{};
    for (size_t first = 0; first < count_; first += records.size()) {
      size_t n = std::min(records.size(), count_ - first);
      if (paged_ && ordinal_keys_) {
        std::iota(values.begin(), values.begin() + n, static_cast<T>(first));
      } else if (disk_backed_) {
        int ret = records_.read(first * sizeof(KeyOrderRecord), records.data(),
                                n * sizeof(KeyOrderRecord));
        if (ret != 0) return ret;
        for (size_t i = 0; i < n; ++i) values[i] = extract(records[i]);
      } else if (paged_) {
        for (size_t i = 0; i < n; ++i)
          values[i] = extract(memory_records_[first + i]);
      } else {
        for (size_t i = 0; i < n; ++i) {
          if constexpr (std::is_same_v<T, uint64_t>)
            values[i] = keys_[first + i];
          else
            values[i] = mapping_[first + i];
        }
      }
      if (dumper->write(values.data(), n * sizeof(T)) != n * sizeof(T))
        return IndexError_WriteData;
    }
    const size_t bytes = count_ * sizeof(T);
    const size_t padding_size = (32 - bytes % 32) % 32;
    const char padding[32]{};
    if (padding_size && dumper->write(padding, padding_size) != padding_size)
      return IndexError_WriteData;
    return dumper->append(name, bytes, padding_size, 0);
  }

  AppendableBuildBuffer records_;
  ailego::BudgetedVector<KeyOrderRecord> memory_records_;
  const IndexDumper *scratch_dumper_;
  size_t count_{0};
  size_t memory_limit_{64 * 1024 / sizeof(KeyOrderRecord)};
  bool disk_backed_{false};
  bool ordinal_keys_{true};
  const bool paged_;
  // Keep the in-memory layout at 8 bytes per key and 4 bytes per mapping.
  std::vector<uint64_t> keys_;
  std::vector<uint32_t> mapping_;
};

}  // namespace zvec::core
