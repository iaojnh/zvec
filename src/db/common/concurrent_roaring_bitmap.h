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

#include <limits>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <utility>
#include <vector>
#include <roaring.hh>
#include <roaring64map.hh>
#include <roaring/roaring.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/status.h>
#include "durable_file.h"


namespace zvec {


/*
 * A thread-safe 32-bit Roaring bitmap implementation.
 */
class ConcurrentRoaringBitmap32 {
 public:
  using Ptr = std::shared_ptr<ConcurrentRoaringBitmap32>;

  explicit ConcurrentRoaringBitmap32()
      : identifier_("Roaring bitmap[32-bit]"),
        bitmap_(roaring_bitmap_create()) {}

  ~ConcurrentRoaringBitmap32() {
    roaring_bitmap_free(bitmap_);
  }

  ConcurrentRoaringBitmap32(const ConcurrentRoaringBitmap32 &) = delete;
  ConcurrentRoaringBitmap32 &operator=(const ConcurrentRoaringBitmap32 &) =
      delete;
  ConcurrentRoaringBitmap32 &operator=(ConcurrentRoaringBitmap32 &&) = delete;


  /*****  Serialization and Deserialization - Start  *****/
 public:
  Status serialize(std::string *out);

  Status deserialize(const std::string &in);
  /*****  Serialization and Deserialization - End  *****/


 public:
  bool contains(uint32_t pos) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return roaring_bitmap_contains(bitmap_, pos);
  }


  size_t cardinality() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return roaring_bitmap_get_cardinality(bitmap_);
  }


  size_t range_cardinality(uint32_t min_doc_id, uint32_t max_doc_id) const {
    if (ailego_unlikely(min_doc_id > max_doc_id)) {
      LOG_WARN("%s: input range min_doc_id[%u] > max_doc_id[%u]",
               identifier_.c_str(), min_doc_id, max_doc_id);
      return 0;
    }
    std::shared_lock<std::shared_mutex> lock(mutex_);
    uint64_t max_rank{0}, min_rank{0};
    max_rank = roaring_bitmap_rank(bitmap_, max_doc_id);
    min_rank =
        min_doc_id == 0 ? 0 : roaring_bitmap_rank(bitmap_, min_doc_id - 1);
    return max_rank - min_rank;
  }


  void add(uint32_t pos) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    roaring_bitmap_add(bitmap_, pos);
  }


  void clear() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    roaring_bitmap_clear(bitmap_);
  }


  //! Remove all values in the closed interval [min, max]
  void remove_range_closed(uint32_t min, uint32_t max) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    roaring_bitmap_remove_range_closed(bitmap_, min, max);
  }


  size_t storage_size_in_bytes() const {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    return roaring_bitmap_portable_size_in_bytes(bitmap_);
  }


  roaring_bitmap_t *bitmap() const {
    return bitmap_;
  }


  roaring_bitmap_t *copy() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return roaring_bitmap_copy(bitmap_);
  }


 private:
  std::string identifier_;
  roaring_bitmap_t *bitmap_{nullptr};
  mutable std::shared_mutex mutex_;
};


/*
 * A thread-safe Roaring bitmap implementation supporting both 32-bit and 64-bit
 * bitmaps with transparent conversion between them.
 */
class ConcurrentRoaringBitmap64 {
 public:
  using Ptr = std::shared_ptr<ConcurrentRoaringBitmap64>;


  explicit ConcurrentRoaringBitmap64()
      : is_32bit_(true),
        identifier_("Roaring bitmap[32-bit]"),
        bitmap32_(std::make_unique<roaring::Roaring>()) {}

  explicit ConcurrentRoaringBitmap64(const std::string &name,
                                     bool buffered = false)
      : name_(name),
        buffered_(buffered),
        is_32bit_(true),
        identifier_("Roaring bitmap[" + name_ + ", 32-bit]"),
        bitmap32_(std::make_unique<roaring::Roaring>()) {}

  ~ConcurrentRoaringBitmap64() = default;

  ConcurrentRoaringBitmap64 &operator=(const ConcurrentRoaringBitmap64 &other) {
    if (this != &other) {
      std::unique_lock<std::shared_mutex> lock(mutex_, std::defer_lock);
      std::shared_lock<std::shared_mutex> other_lock(other.mutex_,
                                                     std::defer_lock);
      std::lock(lock, other_lock);

      ailego::MemoryReservation memory;
      const bool empty = other.is_32bit_ ? other.bitmap32_->isEmpty()
                                         : other.bitmap64_->isEmpty();
      if (other.buffered_ && !empty)
        memory.add(memory_allowance(other.encoded_size()));
      std::unique_ptr<roaring::Roaring> bitmap32;
      std::unique_ptr<roaring::Roaring64Map> bitmap64;
      if (other.is_32bit_) {
        bitmap32 = std::make_unique<roaring::Roaring>(*other.bitmap32_);
      } else {
        bitmap64 = std::make_unique<roaring::Roaring64Map>(*other.bitmap64_);
      }
      buffered_ = other.buffered_;
      name_ = other.name_;
      identifier_ = other.identifier_;
      bitmap32_ = std::move(bitmap32);
      bitmap64_ = std::move(bitmap64);
      is_32bit_ = other.is_32bit_;
      memory_ = std::move(memory);
      reset_growth();
    }
    return *this;
  }

  /*****  Serialization and Deserialization - Start  *****/
 public:
  Status serialize(const std::string &file_path, bool overwrite) {
    return serialize_impl(file_path, overwrite, {});
  }

  Status deserialize(const std::string &file_path);

 private:
  friend class DeleteSnapshotTest;

  Status serialize_impl(const std::string &file_path, bool overwrite,
                        const DurableFile::Hook &hook);

  static const uint64_t roaring_magic_number{0x362DDA444AC1B99A};

  struct BitmapMetaHeader {
    uint64_t magic;
    uint32_t is_32bit;
    uint32_t checksum;
    uint64_t timestamp;
    uint32_t reserved_[10];
  };
  /*****  Serialization and Deserialization - End  *****/


 public:
  bool contains(size_t pos) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return contains_locked(pos);
  }

  // Checks membership for `ids[0..count)` under a single shared lock and
  // writes 1/0 into `out_present[0..count)`. Performs no heap allocation.
  void contains_batch(const uint64_t *ids, size_t count,
                      uint8_t *out_present) const {
    if (count == 0) {
      return;
    }
    std::shared_lock<std::shared_mutex> lock(mutex_);
    if (is_32bit_) {
      const auto &bm = *bitmap32_;
      for (size_t i = 0; i < count; ++i) {
        out_present[i] = (ids[i] <= std::numeric_limits<uint32_t>::max() &&
                          bm.contains(static_cast<uint32_t>(ids[i])))
                             ? uint8_t{1}
                             : uint8_t{0};
      }
    } else {
      const auto &bm = *bitmap64_;
      for (size_t i = 0; i < count; ++i) {
        out_present[i] = bm.contains(ids[i]) ? uint8_t{1} : uint8_t{0};
      }
    }
  }


  //! Count how many of `ids` are present in this bitmap. Acquires the shared
  //! lock once for the whole batch instead of once per id.
  size_t count_present(const uint64_t *ids, size_t size) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    size_t count = 0;
    if (is_32bit_) {
      for (size_t i = 0; i < size; ++i) {
        const uint64_t id = ids[i];
        // Skip ids a 32-bit bitmap can't hold; casting would truncate them to a
        // low id and produce a false positive.
        if (id > std::numeric_limits<uint32_t>::max()) {
          continue;
        }
        if (bitmap32_->contains(static_cast<uint32_t>(id))) ++count;
      }
    } else {
      for (size_t i = 0; i < size; ++i)
        if (bitmap64_->contains(ids[i])) ++count;
    }
    return count;
  }


  size_t cardinality() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    if (is_32bit_) {
      return bitmap32_->cardinality();
    } else {
      return bitmap64_->cardinality();
    }
  }


  size_t range_cardinality(uint64_t min_doc_id, uint64_t max_doc_id) const {
    if (ailego_unlikely(min_doc_id > max_doc_id)) {
      LOG_WARN("%s: input range min_doc_id[%zu] > max_doc_id[%zu]",
               identifier_.c_str(), static_cast<size_t>(min_doc_id),
               static_cast<size_t>(max_doc_id));
      return 0;
    }
    std::shared_lock<std::shared_mutex> lock(mutex_);
    uint64_t max_rank{0}, min_rank{0};
    if (is_32bit_) {
      // A 32-bit bitmap only holds ids in [0, UINT32_MAX]. Clamp the query so
      // rank() on out-of-range bounds (and the implicit truncation it would do)
      // can't alias high ids to low ones. Ids > UINT32_MAX are simply absent.
      const uint64_t kMax32 = std::numeric_limits<uint32_t>::max();
      if (min_doc_id > kMax32) {
        return 0;
      }
      if (max_doc_id > kMax32) {
        max_doc_id = kMax32;
      }
      max_rank = bitmap32_->rank(max_doc_id);
      min_rank = min_doc_id <= 0 ? 0 : bitmap32_->rank(min_doc_id - 1);
    } else {
      max_rank = bitmap64_->rank(max_doc_id);
      min_rank = min_doc_id <= 0 ? 0 : bitmap64_->rank(min_doc_id - 1);
    }
    return max_rank - min_rank;
  }


  // Dropping a staged write (including on WAL retry) releases both charges.
  class PendingAdd {
   public:
    PendingAdd() = default;
    PendingAdd(PendingAdd &&other) noexcept {
      *this = std::move(other);
    }
    PendingAdd &operator=(PendingAdd &&other) noexcept {
      owner_ = std::exchange(other.owner_, nullptr);
      generation_ = other.generation_;
      pos_ = other.pos_;
      remaining_ = other.remaining_;
      steady_delta_ = std::move(other.steady_delta_);
      transient_upgrade_ = std::move(other.transient_upgrade_);
      return *this;
    }
    explicit operator bool() const {
      return owner_ != nullptr;
    }

   private:
    friend class ConcurrentRoaringBitmap64;
    const ConcurrentRoaringBitmap64 *owner_{nullptr};
    uint64_t generation_{0};
    size_t pos_{0};
    size_t remaining_{0};
    ailego::MemoryReservation steady_delta_;
    ailego::MemoryReservation transient_upgrade_;
  };

  Result<PendingAdd> prepare_add(size_t pos) const;
  Status add(size_t pos, PendingAdd pending);
  Status add(size_t pos) {
    return add(pos, PendingAdd{});
  }

  void clear() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (is_32bit_) {
      bitmap32_ = std::make_unique<roaring::Roaring>();
      bitmap64_.reset();
    } else {
      bitmap64_ = std::make_unique<roaring::Roaring64Map>();
      bitmap32_.reset();
    }
    memory_.retain_at_most(0);
    reset_growth();
  }


  //! Remove all values in the closed interval [min, max]
  void remove_range_closed(uint64_t min, uint64_t max) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    reset_growth();

    if (!is_32bit_) {
      return bitmap64_->removeRangeClosed(min, max);
    }
    if (min > std::numeric_limits<uint32_t>::max()) {
      return;  // No valid values in the 32-bit range that can be removed
    }
    if (max > std::numeric_limits<uint32_t>::max()) {
      max = std::numeric_limits<uint32_t>::max();
    }
    bitmap32_->removeRangeClosed(min, max);
  }


  size_t storage_size_in_bytes() const {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (is_32bit_) {
      return bitmap32_->getSizeInBytes() + sizeof(BitmapMetaHeader);
    } else {
      return bitmap64_->getSizeInBytes() + sizeof(BitmapMetaHeader);
    }
  }


 private:
  using FILE = ailego::File;


  bool contains_locked(size_t pos) const {
    if (is_32bit_) {
      return pos <= std::numeric_limits<uint32_t>::max() &&
             bitmap32_->contains(static_cast<uint32_t>(pos));
    } else {
      return bitmap64_->contains(static_cast<uint64_t>(pos));
    }
  }

  size_t encoded_size() const {
    return is_32bit_ ? bitmap32_->getSizeInBytes()
                     : bitmap64_->getSizeInBytes();
  }

  // The steady allowance covers container capacities, directory growth and
  // map nodes. Retain the high-water charge after removals. The 32->64 copy
  // is admitted separately and lives only through the upgrade.
  static constexpr size_t kMultiplier = 16;
  static constexpr size_t kSlack = 64 * 1024;
  static size_t memory_allowance(size_t encoded) {
    if (encoded > (std::numeric_limits<size_t>::max() - kSlack) / kMultiplier)
      throw std::bad_alloc();
    return encoded * kMultiplier + kSlack;
  }

  PendingAdd prepare_locked(size_t pos) const;

  void reset_growth() {
    prepaid_adds_ = 0;
    ++generation_;
  }

  template <typename... Args>
  std::string debug_str(Args &&...args) {
    std::ostringstream oss;
    oss << identifier_ << ": ";
    (oss << ... << args);
    return oss.str();
  }


  std::string name_;
  bool buffered_{false};
  bool is_32bit_;
  std::string identifier_;
  ailego::MemoryReservation memory_;
  size_t prepaid_adds_{0};
  uint64_t generation_{0};
  std::unique_ptr<roaring::Roaring> bitmap32_{nullptr};
  std::unique_ptr<roaring::Roaring64Map> bitmap64_{nullptr};
  // Serialize snapshot I/O separately so readers can use the in-memory bitmap.
  std::mutex snapshot_mutex_;
  mutable std::shared_mutex mutex_;
};


}  // namespace zvec
