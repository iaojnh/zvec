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
#include "flat_key_spill.h"
#include "flat_utility.h"

namespace zvec::core {

// Collect keys in feature order. Consecutive ordinal keys, as used by IVF
// centroids, can emit both segments directly without a paged sort.
class FlatDumpKeys {
 public:
  explicit FlatDumpKeys(
      bool paged = ailego::MemoryLimitPool::get_instance().capacity() != 0,
      const IndexDumper *dumper = nullptr, size_t expected_count = 0,
      size_t source_read_bytes = 0)
      : scratch_dumper_(dumper),
        expected_count_(expected_count),
        source_read_bytes_(source_read_bytes),
        paged_(paged) {}

  int append(uint64_t key) {
    return append(key, [](size_t &) { return 0; });
  }

  template <typename CountLiveKeys>
  int append(uint64_t key, CountLiveKeys count_live_keys) try {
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
    bool fits = !disk_backed_;
    if (fits && ordinal_keys_ && expected_count_ > count_) {
      // Check the full workspace at the first non-ordinal key, before
      // retaining keys that would compete with scratch if we need to spill.
      fits = reserve_memory(expected_count_);
      if (!fits) {
        size_t live_count = 0;
        const int ret = count_live_keys(live_count);
        if (ret != 0) return ret;
        // The row count can include holes that never enter the export.
        fits = live_count > count_ && live_count != expected_count_ &&
               reserve_memory(live_count);
      }
    }
    if (!fits || !try_append_in_memory(record)) {
      const int ret = append_to_disk(record);
      if (ret != 0) return ret;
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
                 const std::string &name = FLAT_SEGMENT_KEYS_SEG_ID) {
    if (disk_backed_) {
      const int ret = records_.finish_append();
      if (ret != 0) return ret;
    }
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
      int ret = records_.finish_append();
      if (ret != 0) return ret;
      ret = records_.resize(2 * count_ * sizeof(KeyOrderRecord));
      if (ret != 0) return ret;
      ret =
          SortPagedRecords<KeyOrderRecord, true>(&records_, key_order, count_);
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
  using MemoryRecords =
      std::vector<KeyOrderRecord,
                  ailego::NoWaitBudgetedAllocator<KeyOrderRecord>>;

  static bool key_order(const KeyOrderRecord &a, const KeyOrderRecord &b) {
    return a.key != b.key ? a.key < b.key : a.id < b.id;
  }

  bool reserve_memory(size_t count) try {
    if (count <= memory_records_.capacity()) return true;
    if (count > memory_records_.max_size()) return false;
    // Admit the key array together with the source read workspace. Release
    // the temporary charge before the iterator reads or counts another row.
    // Both reservations may reclaim pages. On pressure, proceed to the
    // live-count check or file spill without waiting for budget releases.
    auto &pool = ailego::MemoryLimitPool::get_instance();
    using Pending = ailego::MemoryLimitPool::PendingAllocation;
    Pending source_read(pool, Pending::Kind::kExternal);
    if (pool.capacity() && !source_read.reserve(source_read_bytes_))
      return false;
    memory_records_.reserve(count);
    return true;
  } catch (const std::bad_alloc &) {
    return false;
  }

  bool try_append_in_memory(const KeyOrderRecord &record) {
    const size_t needed = count_ + 1;
    const size_t limit = memory_records_.max_size();
    if (needed > limit) return false;
    const size_t capacity = memory_records_.capacity();
    if (needed > capacity) {
      const size_t grown = std::min(limit, std::max(needed, 2 * capacity));
      if (!reserve_memory(grown)) {
        // Admission accounts for both allocations during growth. Try a
        // smaller geometric step before moving the records to disk.
        const size_t smaller =
            std::min(grown, std::max(needed, capacity + capacity / 4));
        if (smaller == grown || !reserve_memory(smaller)) return false;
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

  int append_to_disk(const KeyOrderRecord &record) try {
    if (disk_backed_) return records_.append(record);

    // Publish scratch only after it holds every record. On failure the
    // temporary file is removed and its memory is released.
    FlatKeySpill scratch;
    const auto directory =
        scratch_dumper_ ? scratch_dumper_->scratch_directory() : std::string{};
    int ret = scratch.open(directory);
    if (ret != 0) return ret;
    ret = ordinal_keys_ ? materialize_ordinal_prefix(scratch)
                        : scratch.append(memory_records_.data(), count_);
    if (ret != 0) return ret;
    ret = scratch.append(&record, 1);
    if (ret != 0) return ret;
    records_ = std::move(scratch);
    MemoryRecords{}.swap(memory_records_);
    disk_backed_ = true;
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  // The first non-ordinal key makes earlier rows part of the general sort.
  int materialize_ordinal_prefix(FlatKeySpill &scratch) const {
    std::array<KeyOrderRecord, 1024> records{};
    for (size_t first = 0; first < count_; first += records.size()) {
      const size_t n = std::min(records.size(), count_ - first);
      for (size_t i = 0; i < n; ++i) {
        const auto id = static_cast<uint32_t>(first + i);
        records[i] = {id, id, 0};
      }
      const int ret = scratch.append(records.data(), n);
      if (ret != 0) return ret;
    }
    return 0;
  }

  template <typename T, typename Extract>
  int write_values(IndexDumper *dumper, const std::string &name,
                   Extract extract) {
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

  FlatKeySpill records_;
  MemoryRecords memory_records_;
  const IndexDumper *scratch_dumper_;
  const size_t expected_count_;
  const size_t source_read_bytes_;
  size_t count_{0};
  bool disk_backed_{false};
  bool ordinal_keys_{true};
  const bool paged_;
  // Keep the in-memory layout at 8 bytes per key and 4 bytes per mapping.
  std::vector<uint64_t> keys_;
  std::vector<uint32_t> mapping_;
};

}  // namespace zvec::core
