// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "ivf_index_provider.h"
#include <array>
#include "ivf_utility.h"

namespace zvec::core {
namespace {

using ListEnds = ailego::BudgetedVector<uint32_t>;

class OrdinalReaderState final : public OrdinalAccessHolder::ReaderState {
 public:
  explicit OrdinalReaderState(bool allow_batch_retry)
      : allow_batch_retry_(allow_batch_retry) {}

  int list_ends(const IVFEntity &entity, bool retry,
                std::shared_ptr<const ListEnds> *out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!ends_) {
      if (use_direct_rows_ && !(allow_batch_retry_ && retry))
        return IndexError_NoMemory;
      const int status = load(entity);
      if (status != 0) {
        if (status == IndexError_NoMemory) use_direct_rows_ = true;
        return status;
      }
      use_direct_rows_ = false;
    }
    *out = ends_;
    return 0;
  }

  bool release() override {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool reclaimed = ends_ && ends_.use_count() == 1;
    ends_.reset();
    use_direct_rows_ = true;
    return reclaimed;
  }

 private:
  int load(const IVFEntity &entity) try {
    const size_t block_rows = entity.block_vector_count();
    const size_t total = entity.vector_count();
    if (!block_rows) return IndexError_InvalidFormat;
    // Empty lists in older indexes can have id_offset == 0. Only nonempty
    // lists participate in the directory. Store one 32-bit end per list.
    auto ends =
        std::allocate_shared<ListEnds>(ailego::BudgetedAllocator<ListEnds>{});
    size_t next = 0;
    for (size_t i = 0; i < entity.inverted_list_count(); ++i) {
      InvertedListMeta list;
      int ret = entity.read_list_meta(i, &list);
      if (ret != 0) return ret;
      if (!list.vector_count) continue;
      if (list.id_offset != next || list.vector_count > total - next ||
          list.block_count != 1 + (list.vector_count - 1) / block_rows)
        return IndexError_InvalidFormat;
      next += list.vector_count;
      ends->push_back(static_cast<uint32_t>(next));
    }
    if (next != total) return IndexError_InvalidFormat;
    ends_ = std::move(ends);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  std::mutex mutex_;
  std::shared_ptr<const ListEnds> ends_;
  const bool allow_batch_retry_;
  bool use_direct_rows_{false};
};

}  // namespace

class IVFIndexProvider::OrdinalReader final
    : public OrdinalAccessHolder::BatchReader {
 public:
  OrdinalReader(IVFEntity::Pointer entity, std::shared_ptr<std::mutex> mutex,
                std::shared_ptr<OrdinalReaderState> state, size_t row_bytes)
      : entity_(std::move(entity)),
        mutex_(std::move(mutex)),
        state_(std::move(state)),
        width_(row_bytes) {}

  int read(size_t ordinal, uint64_t *key, const void **data) override try {
    if (!key || !data) return IndexError_InvalidArgument;
    *data = nullptr;
    if (ordinal >= entity_->vector_count()) return IndexError_OutOfRange;
    std::lock_guard<std::mutex> lock(*mutex_);
    try {
      row_.resize(width_);
    } catch (const std::bad_alloc &) {
      release_windows();
      row_.resize(width_);
    }
    const auto rank = static_cast<uint32_t>(ordinal);
    if (!direct_rows_) {
      int ret = read_windows(1, &rank, key, row_.data(), false);
      if (ret != IndexError_NoMemory) {
        if (ret == 0) *data = row_.data();
        return ret;
      }
    }

    uint32_t id;
    int ret = entity_->read_mapped_ids(rank, 1, &id);
    if (ret != 0) return ret;
    if (id >= entity_->vector_count()) return IndexError_InvalidFormat;
    ret = entity_->read_local_keys(id, 1, key);
    if (ret != 0) return ret;
    if (*key == kInvalidKey) return IndexError_ReadData;
    if (entity_->quantizer() && !entity_->has_orignal_feature()) {
      lane_.resize(entity_->meta().element_size());
      ret = entity_->fetch_local_row(id, lane_.data(), lane_.size());
      if (ret == 0) ret = copy_row(lane_.data(), row_.data(), false);
    } else {
      ret = entity_->fetch_local_row(id, row_.data(), width_);
    }
    if (ret == 0) *data = row_.data();
    return ret;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  int read_batch(size_t count, const uint32_t *ordinals, uint64_t *keys,
                 void *rows, size_t row_bytes) override {
    if (!count) return 0;
    if (!ordinals || !rows || !width_ || row_bytes != width_ ||
        count > SIZE_MAX / width_)
      return IndexError_InvalidArgument;

    // Segment implementations may reuse scratch between reads on one entity.
    std::lock_guard<std::mutex> lock(*mutex_);
    return read_windows(count, ordinals, keys, static_cast<uint8_t *>(rows),
                        true);
  }

  void reset() override {
    row_.clear();
  }

 private:
  // A batch is first sorted by rank to read the mapping, then by physical id
  // to group keys and postings. slot restores the caller's order and
  // duplicates.
  struct Request {
    uint32_t id;
    uint32_t slot;
  };
  static constexpr size_t kWindow = 1024;
  static constexpr size_t kCacheBytes = 128 * 1024;
  static constexpr size_t kReadBytes = 256 * 1024;
  struct CachedBlock {
    size_t begin = SIZE_MAX;
    uint64_t access = 0;
    ailego::OptionalBudgetedVector<uint8_t> rows;
  };

  void release_windows() {
    direct_rows_ = true;
    blocks_ = {};
    decltype(mapping_)().swap(mapping_);
    decltype(key_cache_)().swap(key_cache_);
    if (state_) state_->release();
    decltype(packed_)().swap(packed_);
    mapping_base_ = keys_base_ = packed_offset_ = SIZE_MAX;
    run_blocks_ = 0;
  }

  // Keep scalar reads on the direct path after a rejected window. An explicit
  // batch can retry the window and restore it for subsequent scalar reads.
  int read_windows(size_t count, const uint32_t *ordinals, uint64_t *keys,
                   uint8_t *out, bool retry_directory) try {
    const size_t stride =
        std::max<size_t>(width_, entity_->meta().element_size());
    const size_t window =
        std::min(kWindow, std::max<size_t>(1, kReadBytes / stride));
    for (size_t offset = 0; offset < count;) {
      const size_t n = std::min(window, count - offset);
      int ret =
          read_window(n, ordinals + offset, keys ? keys + offset : nullptr, out,
                      retry_directory);
      if (ret != 0) {
        if (ret == IndexError_NoMemory) release_windows();
        return ret;
      }
      offset += n;
      out += n * width_;
    }
    direct_rows_ = false;
    return 0;
  } catch (const std::bad_alloc &) {
    release_windows();
    return IndexError_NoMemory;
  }

  static void sort_requests(Request *requests, size_t count) {
    auto by_id = [](const Request &a, const Request &b) { return a.id < b.id; };
    if (!std::is_sorted(requests, requests + count, by_id))
      std::sort(requests, requests + count, by_id);
  }

  int read_window(size_t count, const uint32_t *ordinals, uint64_t *keys,
                  uint8_t *rows, bool retry_directory) {
    std::array<Request, kWindow> requests;
    const size_t total = entity_->vector_count();
    for (size_t i = 0; i < count; ++i) {
      if (ordinals[i] >= total) return IndexError_OutOfRange;
      requests[i] = {ordinals[i], static_cast<uint32_t>(i)};
    }
    std::shared_ptr<const ListEnds> list_ends;
    if (state_) {
      const int ret = state_->list_ends(*entity_, retry_directory, &list_ends);
      if (ret != 0) return ret;
    }

    sort_requests(requests.data(), count);
    for (size_t i = 0; i < count; ++i) {
      auto &id = requests[i].id;
      const size_t base = id / kWindow * kWindow;
      if (base != mapping_base_) {
        mapping_base_ = SIZE_MAX;
        const size_t n = std::min(kWindow, total - base);
        mapping_.resize(n);
        int ret = entity_->read_mapped_ids(base, n, mapping_.data());
        if (ret != 0) return ret;
        mapping_base_ = base;
      }
      id = mapping_[id - base];
      if (id >= total) return IndexError_InvalidFormat;
    }

    sort_requests(requests.data(), count);
    for (size_t i = 0; keys && i < count; ++i) {
      auto &request = requests[i];
      const size_t base = request.id / kWindow * kWindow;
      if (base != keys_base_) {
        keys_base_ = SIZE_MAX;
        const size_t n = std::min(kWindow, total - base);
        key_cache_.resize(n);
        int ret = entity_->read_local_keys(base, n, key_cache_.data());
        if (ret != 0) return ret;
        keys_base_ = base;
      }
      uint64_t key = key_cache_[request.id - base];
      if (key == kInvalidKey) return IndexError_ReadData;
      keys[request.slot] = key;
    }

    if (entity_->has_orignal_feature())
      return read_row_runs(requests.data(), count, rows, 0, 0, true);
    size_t prefetched_until = 0;
    for (size_t i = 0; i < count;) {
      const size_t id = requests[i].id;
      auto list = std::upper_bound(list_ends->begin(), list_ends->end(), id);
      if (list == list_ends->end()) return IndexError_InvalidFormat;
      size_t first = list == list_ends->begin() ? 0 : list[-1];
      size_t block_begin = id - (id - first) % entity_->block_vector_count();
      size_t n = std::min(entity_->block_vector_count(), *list - block_begin);
      size_t end = i + 1;
      while (end < count && requests[end].id < block_begin + n) ++end;
      if (i >= prefetched_until && n == entity_->block_vector_count() &&
          !entity_->quantizer() &&
          entity_->meta().major_order() == IndexMeta::MO_COLUMN) {
        // Consecutive requested full postings from the same inverted list form
        // a physically contiguous run, including each block's alignment
        // padding.
        const size_t block_bytes = entity_->inverted_block_size();
        const size_t max_blocks = block_bytes ? kReadBytes / block_bytes : 0;
        const size_t full_end = block_begin + (*list - block_begin) / n * n;
        size_t look = end, last_block = 0;
        while (look < count && requests[look].id < full_end) {
          const size_t b = (requests[look].id - block_begin) / n;
          if (b >= max_blocks || b > last_block + 1) break;
          last_block = b;
          ++look;
        }
        if (last_block) {
          prefetched_until = look;
          int ret = prefetch_run(block_begin, last_block + 1, n, block_bytes);
          if (ret != 0 && ret != IndexError_NoMemory) return ret;
        }
      }
      int ret = read_posting_group(requests.data() + i, end - i, rows,
                                   block_begin, n);
      if (ret != 0) return ret;
      i = end;
    }
    return 0;
  }

  int copy_row(const uint8_t *raw, uint8_t *out, bool original) {
    if (!original && entity_->quantizer()) {
      const void *decoded = DecodeVector(entity_, raw, &decoded_);
      if (!decoded || decoded_.size() != width_) return IndexError_ReadData;
      std::memcpy(out, decoded, width_);
    } else {
      if (!original && width_ != entity_->meta().element_size())
        return IndexError_Mismatch;
      std::memcpy(out, raw, width_);
    }
    return 0;
  }

  // In row-major storage two adjacent ids share one read. Sparse requests read
  // only the requested rows, including the row-major tail of a column list.
  int read_row_runs(const Request *requests, size_t count, uint8_t *out,
                    size_t block_begin, size_t base_offset, bool original) {
    const size_t stride = original ? width_ : entity_->meta().element_size();
    for (size_t i = 0; i < count;) {
      size_t end = i + 1;
      while (end < count &&
             size_t(requests[end].id) - requests[end - 1].id <= 1)
        ++end;
      const size_t first = requests[i].id;
      const size_t n = size_t(requests[end - 1].id) - first + 1;
      IndexStorage::MemoryBlock data;
      int ret = original ? entity_->read_original_rows(first, n, stride, data)
                         : entity_->read_posting_span(
                               base_offset + (first - block_begin) * stride,
                               n * stride, data);
      if (ret != 0) return ret;
      const auto *bytes = static_cast<const uint8_t *>(data.data());
      for (; i < end; ++i) {
        const auto &r = requests[i];
        ret = copy_row(bytes + (r.id - first) * stride, out + r.slot * width_,
                       original);
        if (ret != 0) return ret;
      }
    }
    return 0;
  }

  int prefetch_run(size_t first, size_t blocks, size_t n, size_t block_bytes) {
    const size_t stride = entity_->meta().element_size();
    if (!stride || n > block_bytes / stride) return 0;
    size_t first_offset = 0, verified = 0;
    for (; verified < blocks; ++verified) {
      InvertedVecLocation location(0, false);
      int ret = entity_->posting_location(first + verified * n, &location);
      if (ret != 0) return ret;
      if (!location.column_major) break;
      if (!verified) first_offset = location.offset;
      if (verified > (SIZE_MAX - first_offset) / block_bytes ||
          location.offset != first_offset + verified * block_bytes)
        break;
    }
    if (verified < 2) return 0;
    run_begin_ = first;
    run_blocks_ = verified;
    run_offset_ = first_offset;
    return fetch_packed(first_offset,
                        (verified - 1) * block_bytes + n * stride);
  }

  // The packed window retains no BP page pin. A failed optional lookahead
  // can be retried with the individual block the caller actually requested.
  int fetch_packed(size_t off, size_t bytes) try {
    if (packed_offset_ <= off && off - packed_offset_ <= packed_.size() &&
        bytes <= packed_.size() - (off - packed_offset_))
      return 0;
    packed_offset_ = SIZE_MAX;
    if (bytes > packed_.capacity()) packed_.reserve(bytes);
    packed_.resize(bytes);
    int ret = entity_->fetch_posting_span(off, bytes, packed_.data());
    if (ret == 0) packed_offset_ = off;
    return ret;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  template <size_t Unit>
  void gather(const Request *req, size_t count, uint8_t *out, size_t begin,
              const uint8_t *block, size_t n) {
    for (size_t j = 0; j < count; ++j) {
      const uint8_t *src = block + (req[j].id - begin) * Unit;
      uint8_t *dest = out + req[j].slot * width_;
      for (size_t pos = 0; pos < width_; pos += Unit)
        std::memcpy(dest + pos, src + pos * n, Unit);
    }
  }

  int read_posting_group(const Request *requests, size_t count, uint8_t *out,
                         size_t begin, size_t n) {
    const size_t stride = entity_->meta().element_size();
    if (!stride || n > SIZE_MAX / stride) return IndexError_InvalidFormat;
    const size_t bytes = n * stride;
    size_t slots = std::min(blocks_.size(), kCacheBytes / bytes);
    const uint8_t *decoded = nullptr;
    CachedBlock *victim = nullptr;
    for (size_t i = 0; i < slots; ++i) {
      auto &slot = blocks_[i];
      if (slot.begin == begin) {
        slot.access = ++clock_;
        decoded = slot.rows.data();
        break;
      }
      if (!victim || slot.access < victim->access) victim = &slot;
    }
    if (!decoded) {
      InvertedVecLocation location(0, false);
      int ret = 0;
      size_t block_rows = entity_->block_vector_count();
      if (run_blocks_ && begin >= run_begin_ &&
          begin - run_begin_ < run_blocks_ * block_rows) {
        size_t b = (begin - run_begin_) / block_rows;
        location = InvertedVecLocation(
            run_offset_ + b * entity_->inverted_block_size(), true);
      } else {
        ret = entity_->posting_location(begin, &location);
        if (ret != 0) return ret;
      }
      if (location.offset > SIZE_MAX - bytes) return IndexError_InvalidFormat;
      if (!location.column_major)
        return read_row_runs(requests, count, out, begin, location.offset,
                             false);

      const size_t unit = IndexMeta::AlignSizeof(entity_->meta().data_type());
      if (n != entity_->block_vector_count() ||
          (unit != 2 && unit != 4 && unit != 8) || stride % unit)
        return IndexError_InvalidFormat;
      // Very wide postings do not require a full decoded or packed block.
      if (bytes > kReadBytes) {
        lane_.resize(stride);
        for (size_t j = 0; j < count; ++j) {
          const auto &r = requests[j];
          ret = entity_->fetch_local_row(r.id, lane_.data(), stride);
          if (!ret) ret = copy_row(lane_.data(), out + r.slot * width_, false);
          if (ret != 0) return ret;
        }
        return 0;
      }
      // A posting can straddle BP pages. Fetch directly into one reusable
      // buffer instead of acquiring a new cross-page MemoryBlock per group.
      ret = fetch_packed(location.offset, bytes);
      if (ret != 0) return ret;
      const auto *packed = packed_.data() + (location.offset - packed_offset_);
      if (count <= n / 4 && !entity_->quantizer() && stride == width_) {
        switch (unit) {
          case 2:
            gather<2>(requests, count, out, begin, packed, n);
            break;
          case 4:
            gather<4>(requests, count, out, begin, packed, n);
            break;
          case 8:
            gather<8>(requests, count, out, begin, packed, n);
            break;
        }
        return 0;
      }
      if (victim) {
        try {
          victim->rows.resize(bytes);
        } catch (const std::bad_alloc &) {
          victim = nullptr;
        }
      }
      if (victim) {
        IVFUtility::ReverseTranspose(unit, packed, n, stride / unit,
                                     victim->rows.data());
        victim->begin = begin;
        victim->access = ++clock_;
        decoded = victim->rows.data();
      } else {
        // Wide blocks or a tight pool can forgo the decoded block cache.
        lane_.resize(stride);
        for (size_t j = 0; j < count; ++j) {
          const auto &r = requests[j];
          size_t lane = r.id - begin;
          for (size_t col = 0; col < stride / unit; ++col)
            std::memcpy(lane_.data() + col * unit,
                        packed + (col * n + lane) * unit, unit);
          ret = copy_row(lane_.data(), out + r.slot * width_, false);
          if (ret != 0) return ret;
        }
        return 0;
      }
    }
    for (size_t j = 0; j < count; ++j) {
      const auto &r = requests[j];
      int ret = copy_row(decoded + (r.id - begin) * stride,
                         out + r.slot * width_, false);
      if (ret != 0) return ret;
    }
    return 0;
  }

  IVFEntity::Pointer entity_;
  std::shared_ptr<std::mutex> mutex_;
  std::shared_ptr<OrdinalReaderState> state_;
  size_t width_;
  bool direct_rows_{false};
  ailego::BudgetedVector<uint32_t> mapping_;
  ailego::BudgetedVector<uint64_t> key_cache_;
  size_t mapping_base_{SIZE_MAX}, keys_base_{SIZE_MAX};
  std::array<CachedBlock, 16> blocks_;
  uint64_t clock_{0};
  size_t packed_offset_{SIZE_MAX};
  size_t run_begin_{0}, run_blocks_{0}, run_offset_{0};
  ailego::BudgetedVector<uint8_t> row_, lane_, packed_;
  std::string decoded_;
};

int IVFIndexProvider::create_ordinal_reader(
    OrdinalAccessHolder::Reader::Pointer *out) {
  return create_ordinal_reader_with_state(out, nullptr);
}

int IVFIndexProvider::create_ordinal_reader_with_state(
    OrdinalAccessHolder::Reader::Pointer *out,
    OrdinalAccessHolder::ReaderState::Pointer *state) try {
  if (!out) return IndexError_InvalidArgument;
  if (typeid(*this) != typeid(IVFIndexProvider) ||
      !entity_->has_key_order_mapping())
    return IndexError_NotImplemented;
  std::shared_ptr<OrdinalReaderState> directory_state;
  if (!entity_->has_orignal_feature()) {
    if (state && *state) {
      directory_state = std::dynamic_pointer_cast<OrdinalReaderState>(*state);
      if (!directory_state) return IndexError_Mismatch;
    } else {
      directory_state = std::make_shared<OrdinalReaderState>(state == nullptr);
    }
  }
  auto reader = std::make_unique<OrdinalReader>(
      entity_, read_mutex_, directory_state, element_size());
  if (state) *state = std::move(directory_state);
  *out = std::move(reader);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

}  // namespace zvec::core
