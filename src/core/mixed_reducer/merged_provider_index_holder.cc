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

#include "merged_provider_index_holder.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <utility>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_error.h>
#include "utility/positioned_index_iterator.h"

namespace zvec {
namespace core {

namespace {

constexpr size_t kBitsPerWord = sizeof(uint64_t) * 8;

void AppendBit(ailego::BudgetedVector<uint64_t> *bits, size_t ordinal,
               bool value) {
  if (ordinal % kBitsPerWord == 0) {
    bits->push_back(0);
  }
  if (value) {
    bits->back() |= uint64_t{1} << (ordinal % kBitsPerWord);
  }
}

constexpr size_t kRankGroupSize = 256;

int DecodeRow(const MergedProviderIndexHolder::Source &source, const void *data,
              size_t row_bytes, ailego::BudgetedStringWorkspace &scratch) {
  scratch.reserve(row_bytes);
  scratch.value.clear();
  const int ret =
      source.quantizer
          ? source.quantizer->dequantize(data, source.provider_meta,
                                         &scratch.value)
          : source.reformer->revert(data, source.provider_meta, &scratch.value);
  if (ret != 0) return ret;
  return scratch.value.size() == row_bytes ? 0 : IndexError_Mismatch;
}

int RetainProviderData(const IndexProvider::Pointer &provider,
                       std::shared_ptr<const void> *lifetime) {
  auto *stable = dynamic_cast<StableVectorHolder *>(provider.get());
  if (!stable) return IndexError_NotImplemented;
  int ret = stable->retain_stable_data(lifetime);
  if (ret == 0 && !*lifetime) return IndexError_Runtime;
  return ret;
}

}  // namespace

class MergedProviderIndexHolder::SnapshotRows {
 public:
  SnapshotRows(size_t row_bytes, size_t source_count)
      : row_bytes_(row_bytes),
        rows_per_block_(std::max<size_t>(
            1, std::min(source_count, kBlockBytes / row_bytes))) {}

  void append(const void *row) {
    const size_t bytes_per_block = rows_per_block_ * row_bytes_;
    if (blocks_.empty() || blocks_.back().size() == bytes_per_block) {
      // Growing the directory moves only block handles. Each payload is
      // allocated once and stays at the same address for the holder lifetime.
      auto &block = blocks_.emplace_back();
      if (bytes_per_block > block.max_size()) throw std::bad_alloc();
      block.reserve(bytes_per_block);
    }
    const auto *bytes = static_cast<const char *>(row);
    blocks_.back().insert(blocks_.back().end(), bytes, bytes + row_bytes_);
  }

  const void *row(size_t rank) const {
    return blocks_[rank / rows_per_block_].data() +
           (rank % rows_per_block_) * row_bytes_;
  }

 private:
  static constexpr size_t kBlockBytes = 64 * 1024;
  const size_t row_bytes_;
  const size_t rows_per_block_;
  ailego::BudgetedVector<ailego::BudgetedVector<char>> blocks_;
};

class MergedProviderIndexHolder::Iterator final : public IndexHolder::Iterator {
 public:
  explicit Iterator(MergedProviderIndexHolder *owner) : owner_(owner) {
    this->seek_to_kept();
  }

  const void *data() const override {
    // Consumers may read one record more than once before next(). Keep the
    // failure placeholder stable too, even though fail() invalidates us.
    if (data_prepared_) {
      return data_;
    }
    if (!this->is_valid()) {
      return nullptr;
    }
    return data_prepared_ ? data_ : prepare_data();
  }

  bool is_valid() const override {
    if (this->status() != 0 || source_index_ >= owner_->sources_.size() ||
        !source_iter_) {
      return false;
    }
    if (!source_iter_->is_valid() || this->status() != 0) return false;
    if (data_prepared_) return true;
    if (native_segment_) {
      data_ = source_iter_->data();
      data_prepared_ = true;
      return true;
    }
    // The BP path can exhaust its workspace while reading or decoding a row.
    // Resolve those errors before declaring the row valid for training.
    return !owner_->prefer_ordinal_reads_ || prepare_data() != nullptr;
  }

  int status() const override {
    if (source_iter_) {
      owner_->set_status(source_iter_->status());
    }
    return owner_->status();
  }

  uint64_t key() const override {
    return output_key_;
  }

  void next() override {
    if (!this->is_valid()) {
      return;
    }
    source_iter_->next();
    ++source_ordinal_;
    ++output_key_;
    data_ = nullptr;
    data_prepared_ = false;
    reverted_.value.clear();
    this->seek_to_kept();
  }

 private:
  const void *prepare_data() const try {
    if (owner_->canceled()) {
      return this->fail(IndexError_Canceled, "Read vector canceled");
    }

    const auto &source = owner_->sources_[source_index_];
    const void *source_data = source_iter_->data();
    if (source_iter_->status() != 0) {
      return this->fail(source_iter_->status(), "Failed to read source vector");
    }
    if (source_data == nullptr) {
      return this->fail(IndexError_Runtime,
                        "Source provider returned a null vector");
    }

    if (source.need_revert) {
      int ret =
          DecodeRow(source, source_data, owner_->element_size(), reverted_);
      if (ret != 0) return this->fail(ret, "Failed to revert source vector");
      source_data = reverted_.value.data();
    }
    data_ = source_data;
    data_prepared_ = true;
    return data_;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory, "Failed to allocate decoded vector");
  }

  void seek_to_kept() {
    while (owner_->status() == 0 && source_index_ < owner_->sources_.size()) {
      if (owner_->canceled()) {
        owner_->set_status(IndexError_Canceled);
        return;
      }

      const auto &source = owner_->sources_[source_index_];
      if (!source_iter_) {
        if (source.snapshot_rows && output_key_ == source.output_end) {
          ++source_index_;
          continue;
        }
        native_segment_ = (source.snapshot_rows || source.native_batches) &&
                          output_key_ < source.output_end;
        source_count_ = native_segment_ ? source.output_end - output_key_
                                        : source.iterated_count;
        if (native_segment_) {
          // This iterator already applies the saved filter and emits merged
          // ordinals. Other sources keep their ordinary sequential cursor.
          source_iter_ =
              owner_->create_native_iterator(output_key_, source.output_end);
        } else {
          source_provider_ = owner_->acquire_provider(source_index_, true);
          if (!source_provider_) return;
          source_iter_ = source_provider_->create_iterator();
        }
        source_ordinal_ = 0;
        if (!source_iter_) {
          LOG_ERROR("Failed to create source provider iterator, source=%zu",
                    source_index_);
          source_provider_.reset();
          owner_->set_status(IndexError_Runtime);
          return;
        }
      }

      while (source_iter_->is_valid()) {
        if (this->status() != 0) {
          return;
        }
        if (source_ordinal_ >= source_count_) {
          LOG_ERROR(
              "Source provider iteration grew after filter planning, "
              "source=%zu",
              source_index_);
          owner_->set_status(IndexError_Mismatch);
          return;
        }
        if (native_segment_ || owner_->keep(source_index_, source_ordinal_)) {
          return;
        }
        source_iter_->next();
        ++source_ordinal_;
      }

      if (this->status() != 0) {
        return;
      }
      if (source_ordinal_ != source_count_) {
        LOG_ERROR(
            "Source provider iteration changed after filter planning, "
            "source=%zu expected=%zu actual=%zu",
            source_index_, source_count_, source_ordinal_);
        owner_->set_status(IndexError_Mismatch);
        return;
      }
      source_iter_.reset();
      source_provider_.reset();
      ++source_index_;
    }
  }

  const void *fail(int status, const char *message) const {
    LOG_ERROR("%s, source=%zu ordinal=%zu ret=%d", message, source_index_,
              source_ordinal_, status);
    owner_->set_status(status);
    if (owner_->prefer_ordinal_reads_) return nullptr;

    // Existing IndexHolder consumers expect a valid pointer after data(). Give
    // them one safe value for the current call; the shared status makes all
    // subsequent is_valid() checks false and the reducer returns the error.
    try {
      reverted_.reserve(owner_->element_size());
      reverted_.value.assign(owner_->element_size(), 0);
      data_ = reverted_.value.data();
    } catch (const std::bad_alloc &) {
      data_ = nullptr;
    }
    data_prepared_ = true;
    return data_;
  }

  MergedProviderIndexHolder *owner_{nullptr};
  size_t source_index_{0};
  size_t source_ordinal_{0};
  size_t source_count_{0};
  bool native_segment_{false};
  uint64_t output_key_{0};
  IndexProvider::Pointer source_provider_{};
  IndexHolder::Iterator::Pointer source_iter_{};
  mutable ailego::BudgetedStringWorkspace reverted_;
  mutable const void *data_{nullptr};
  mutable bool data_prepared_{false};
};

size_t MergedProviderIndexHolder::Source::iterator_rank(size_t rank) const {
  if (kept_per_group.empty()) return rank;
  auto group =
      std::upper_bound(kept_per_group.begin(), kept_per_group.end(), rank);
  const size_t group_index = group - kept_per_group.begin();
  if (group_index) rank -= kept_per_group[group_index - 1];
  size_t word = group_index * (kRankGroupSize / kBitsPerWord);
  while (word < keep_bits.size()) {
    uint64_t bits = keep_bits[word];
    const size_t count = ailego_popcount32(static_cast<uint32_t>(bits)) +
                         ailego_popcount32(static_cast<uint32_t>(bits >> 32));
    if (rank < count) {
      while (rank != 0) {
        bits &= bits - 1;
        --rank;
      }
      return word * kBitsPerWord + ailego_ctz64(bits);
    }
    rank -= count;
    ++word;
  }
  return iterated_count;
}

struct MergedProviderIndexHolder::OrdinalMap {
  struct Run {
    std::pair<size_t, size_t> source_rank;
    uint64_t position;
  };
  ailego::BudgetedVector<uint64_t> keys;
  // Each source's first run is inline in Source. Allocate only for breaks
  // in physical continuity, such as crossing a storage segment.
  ailego::BudgetedVector<Run> runs;
  bool scan_keys{false};
};

int MergedProviderIndexHolder::prepare_ordinal_map() {
  std::lock_guard<std::mutex> lock(ordinal_mutex_);
  if (status() != 0) return status();
  if (ordinal_map_) return 0;
  try {
    auto map = std::make_shared<OrdinalMap>();
    const int ret = build_ordinal_map(*map);
    if (ret != 0 || canceled()) {
      set_status(ret != 0 ? ret : IndexError_Canceled);
      return status();
    }
    ordinal_map_ = std::move(map);
    return 0;
  } catch (const std::bad_alloc &) {
    set_status(IndexError_NoMemory);
  } catch (const std::exception &) {
    set_status(IndexError_Runtime);
  }
  return status();
}

int MergedProviderIndexHolder::build_ordinal_map(OrdinalMap &map) {
  if (key_count_ > map.keys.max_size()) return IndexError_Overflow;
  try {
    map.keys.reserve(key_count_);
  } catch (const std::bad_alloc &) {
    if (!prefer_ordinal_reads_) throw;
    // A source iterator can locate any rank even when a key table cannot fit.
    map.scan_keys = true;
  }
  for (size_t index = 0; index < sources_.size(); ++index) {
    const auto &source = sources_[index];
    if (source.native_ordinals || source.consecutive_keys ||
        (map.scan_keys && !source.positioned))
      continue;
    if (map.scan_keys &&
        source.output_end == (index ? sources_[index - 1].output_end : 0))
      continue;
    auto provider = acquire_provider(index, true);
    if (!provider) return status();
    auto iter = provider->create_iterator();
    if (!iter) return IndexError_Runtime;
    auto *cursor = dynamic_cast<PositionedIndexIterator *>(iter.get());
    if (map.scan_keys && !cursor) return IndexError_Mismatch;
    uint64_t expected = source.first_position;
    size_t ordinal = 0;
    for (; iter->is_valid(); iter->next(), ++ordinal) {
      if (iter->status() != 0) return iter->status();
      if (canceled()) return IndexError_Canceled;
      if (ordinal >= source.iterated_count) return IndexError_Mismatch;
      if (map.scan_keys) {
        const uint64_t position = cursor->position();
        if (ordinal == 0 && position != expected) return IndexError_Mismatch;
        if (position != expected)
          map.runs.push_back({{index, ordinal}, position});
        expected = position + 1;
      } else if (keep(index, ordinal)) {
        const uint64_t key = iter->key();
        if (iter->status() != 0) return iter->status();
        if (map.keys.size() >= key_count_) return IndexError_Mismatch;
        map.keys.push_back(key);
      }
    }
    if (iter->status() != 0) return iter->status();
    if (ordinal != source.iterated_count) return IndexError_Mismatch;
  }
  if (!map.scan_keys && map.keys.size() != key_count_)
    return IndexError_Mismatch;
  return 0;
}

class MergedProviderIndexHolder::OrdinalReader final
    : public OrdinalAccessHolder::BatchReader {
 public:
  OrdinalReader(MergedProviderIndexHolder *owner,
                std::shared_ptr<const OrdinalMap> map)
      : owner_(owner), map_(std::move(map)) {}

  ~OrdinalReader() override {
    reset();
  }

  int read(size_t ordinal, uint64_t *key, const void **data) override try {
    // Versioned providers own their reads and can reuse the previous row's
    // scratch. Release legacy providers' blocks before acquiring new pages.
    if (source_index_ >= owner_->sources_.size() ||
        !owner_->sources_[source_index_].version) {
      block_ = {};
    }
    if (data) *data = nullptr;
    if (!key || !data) return IndexError_InvalidArgument;
    if (ordinal >= owner_->count()) return IndexError_OutOfRange;
    if (const int ret = select_source(ordinal); ret != 0) return fail(ret);

    const auto &source = owner_->sources_[source_index_];
    const size_t rank = ordinal - source_begin_;
    if (source.snapshot_rows) {
      *data = source.snapshot_rows->row(rank);
      *key = ordinal;
      return 0;
    }
    const void *raw = nullptr;
    int ret;
    if (source_reader_) {
      uint64_t ignored_key;
      const size_t source_rank = source.iterator_rank(rank);
      ret = source_reader_->read(source_rank, &ignored_key, &raw);
      if (ret == IndexError_NoMemory && release_source_states()) {
        // A different source's directory may have kept this row from fitting.
        ret = source_reader_->read(source_rank, &ignored_key, &raw);
      }
    } else if (!source.consecutive_keys && map_->scan_keys) {
      ret = read_iterator_rank(source.iterator_rank(rank), &raw);
    } else {
      const uint64_t source_key =
          source.consecutive_keys
              ? source.first_key + source.iterator_rank(rank)
              : map_->keys[source.key_offset + rank];
      ret = provider_->get_vector(source_key, block_);
      if (ret == IndexError_NotImplemented) {
        block_ = {};
        raw = provider_->get_vector(source_key);
        ret = raw ? 0 : IndexError_Runtime;
      } else if (ret == 0) {
        if (block_.type_ == IndexStorage::MemoryBlock::MBT_HEAP_SCRATCH &&
            block_.scratch_size_ < source.provider_meta.element_size())
          return fail(IndexError_Mismatch);
        raw = block_.data();
      }
    }
    if (ret != 0) return fail(ret);
    if (!raw) return fail(IndexError_Runtime);
    if (source.need_revert) {
      ret = DecodeRow(source, raw, owner_->element_size(), scratch_);
      if (ret != 0) return fail(ret);
      raw = scratch_.value.data();
    }
    *data = raw;
    *key = ordinal;
    return 0;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory);
  }

  bool supports_batch() const override {
    return owner_->native_batches_;
  }

  int read_batch(size_t count, const uint32_t *ordinals, uint64_t *keys,
                 void *rows, size_t row_bytes) override try {
    block_ = {};
    if (count == 0) return 0;
    if (!ordinals || !rows || !row_bytes ||
        row_bytes != owner_->element_size() ||
        count > std::numeric_limits<size_t>::max() / row_bytes)
      return IndexError_InvalidArgument;
    // Only request a caller-owned window if a retained source can use it.
    if (!supports_batch()) return IndexError_NotImplemented;
    auto *out = static_cast<char *>(rows);
    std::array<uint32_t, 512> ranks;
    for (size_t i = 0; i < count;) {
      if (ordinals[i] >= owner_->count()) return IndexError_OutOfRange;
      if (const int ret = select_source(ordinals[i]); ret != 0)
        return fail(ret);
      const auto &source = owner_->sources_[source_index_];
      if (!source.native_batches || !source_batch_) {
        // A mixed window can include ordinary providers or converted rows.
        // Finish their reads before switching sources or invalidating a pin.
        do {
          uint64_t key;
          const void *data = nullptr;
          const int ret = read(ordinals[i], &key, &data);
          if (ret != 0) return ret;
          std::memcpy(out + i * row_bytes, data, row_bytes);
          if (keys) keys[i] = key;
          ++i;
        } while (i < count && ordinals[i] >= source_begin_ &&
                 ordinals[i] < source.output_end);
        block_ = {};
        continue;
      }
      // The first unfiltered source uses the caller's ranks verbatim. Give
      // its reader the full posting window for physical block grouping.
      const bool direct = source_begin_ == 0 && source.kept_per_group.empty();
      const uint32_t *source_ranks = ordinals + i;
      const size_t limit =
          std::min(count - i, direct ? size_t{1024} : ranks.size());
      size_t n = 0;
      while (n < limit && source_ranks[n] >= source_begin_ &&
             source_ranks[n] < source.output_end)
        ++n;
      if (!direct) {
        for (size_t j = 0; j < n; ++j) {
          const size_t rank =
              source.iterator_rank(source_ranks[j] - source_begin_);
          if (rank > std::numeric_limits<uint32_t>::max())
            return IndexError_NotImplemented;
          ranks[j] = static_cast<uint32_t>(rank);
        }
        source_ranks = ranks.data();
      }
      const int ret = source_batch_->read_batch(n, source_ranks, nullptr,
                                                out + i * row_bytes, row_bytes);
      if (ret == IndexError_NotImplemented) return ret;
      if (ret != 0) return fail(ret);
      if (keys) std::copy_n(ordinals + i, n, keys + i);
      i += n;
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return fail(IndexError_NoMemory);
  }

  void reset() override {
    block_ = {};
    positioned_ = nullptr;
    scanner_.reset();
    source_batch_ = nullptr;
    source_reader_.reset();
    provider_.reset();
    scratch_ = {};
    source_index_ = std::numeric_limits<size_t>::max();
  }

 private:
  int select_source(size_t ordinal) {
    if (owner_->status() != 0) return owner_->status();
    if (owner_->canceled()) return IndexError_Canceled;
    if (source_index_ < owner_->sources_.size() && ordinal >= source_begin_ &&
        ordinal < owner_->sources_[source_index_].output_end &&
        (provider_ || owner_->sources_[source_index_].snapshot_rows))
      return 0;
    reset();
    auto &sources = owner_->sources_;
    auto it = std::upper_bound(
        sources.begin(), sources.end(), ordinal,
        [](size_t n, const Source &s) { return n < s.output_end; });
    if (it == sources.end()) return IndexError_OutOfRange;
    source_index_ = it - sources.begin();
    source_begin_ = source_index_ ? sources[source_index_ - 1].output_end : 0;
    if (it->snapshot_rows) return 0;
    auto provider = owner_->acquire_provider(source_index_, true);
    if (!provider) return owner_->status();
    if (it->native_ordinals) {
      auto *access = dynamic_cast<OrdinalAccessHolder *>(provider.get());
      if (!access) return IndexError_Mismatch;
      auto state = it->ordinal_state;
      const int ret =
          access->create_ordinal_reader_with_state(&source_reader_, &state);
      if (ret != 0)
        return ret == IndexError_NotImplemented ? IndexError_Mismatch : ret;
      if (!source_reader_) return IndexError_Runtime;
      source_batch_ = dynamic_cast<OrdinalAccessHolder::BatchReader *>(
          source_reader_.get());
      if (source_batch_ && !source_batch_->supports_batch())
        source_batch_ = nullptr;
    }
    provider_ = std::move(provider);
    return 0;
  }

  int read_iterator_rank(size_t rank, const void **data) {
    const auto &source = owner_->sources_[source_index_];
    if (!scanner_ || (!source.positioned && rank < scanner_rank_)) {
      scanner_ = provider_->create_iterator();
      if (!scanner_) return IndexError_Runtime;
      positioned_ = dynamic_cast<PositionedIndexIterator *>(scanner_.get());
      if (source.positioned && !positioned_) return IndexError_Mismatch;
      scanner_rank_ = 0;
    }
    if (positioned_ && rank != scanner_rank_) {
      const auto key = std::make_pair(source_index_, rank);
      auto upper =
          std::upper_bound(map_->runs.begin(), map_->runs.end(), key,
                           [](const auto &wanted, const OrdinalMap::Run &run) {
                             return wanted < run.source_rank;
                           });
      uint64_t position = source.first_position;
      size_t first = 0;
      if (upper != map_->runs.begin()) {
        const auto &run = *std::prev(upper);
        if (run.source_rank.first == source_index_) {
          position = run.position;
          first = run.source_rank.second;
        }
      }
      const int ret = positioned_->seek(position + (rank - first), rank);
      if (ret != 0) return ret;
      scanner_rank_ = rank;
    }
    while (scanner_rank_ < rank && scanner_->is_valid()) {
      if (scanner_->status() != 0) return scanner_->status();
      if (owner_->canceled()) return IndexError_Canceled;
      scanner_->next();
      ++scanner_rank_;
    }
    if (!scanner_->is_valid()) {
      return scanner_->status() ? scanner_->status() : IndexError_Mismatch;
    }
    // Some providers first validate the key's backing storage on key().
    (void)scanner_->key();
    if (scanner_->status() != 0) return scanner_->status();
    *data = scanner_->data();
    return scanner_->status();
  }

  bool release_source_states() {
    bool reclaimed = false;
    for (const auto &source : owner_->sources_) {
      if (source.ordinal_state && source.ordinal_state->release()) {
        reclaimed = true;
      }
    }
    return reclaimed;
  }

  int fail(int status) {
    block_ = {};
    positioned_ = nullptr;
    scanner_.reset();
    if (source_reader_) source_reader_->reset();
    scratch_ = {};
    // Free shared optional metadata too before falling back to individual
    // rows. The source remembers this fallback across reader recreation.
    if (status == IndexError_NoMemory) {
      release_source_states();
    } else {
      owner_->set_status(status);
    }
    return status;
  }

  MergedProviderIndexHolder *owner_;
  std::shared_ptr<const OrdinalMap> map_;
  IndexProvider::Pointer provider_{};
  OrdinalAccessHolder::Reader::Pointer source_reader_;
  OrdinalAccessHolder::BatchReader *source_batch_{nullptr};
  IndexHolder::Iterator::Pointer scanner_;
  PositionedIndexIterator *positioned_{nullptr};
  size_t scanner_rank_{0};
  IndexStorage::MemoryBlock block_{};
  ailego::BudgetedStringWorkspace scratch_;
  size_t source_index_{std::numeric_limits<size_t>::max()};
  size_t source_begin_{0};
};

class MergedProviderIndexHolder::OrdinalIterator final
    : public IndexHolder::Iterator {
 public:
  OrdinalIterator(MergedProviderIndexHolder *owner, size_t begin, size_t end)
      : owner_(owner),
        reader_(owner, nullptr),
        try_batch_(reader_.supports_batch()),
        ordinal_(begin),
        end_(end) {}

  const void *data() const override {
    return read_current();
  }
  uint64_t key() const override {
    return ordinal_;
  }
  bool is_valid() const override {
    // Training consumers can use data() immediately after is_valid().
    // Resolve fallible source reads before exposing the current row.
    return status() == 0 && ordinal_ < end_ && read_current() != nullptr;
  }
  int status() const override {
    if (owner_->canceled()) owner_->set_status(IndexError_Canceled);
    return owner_->status();
  }
  void next() override {
    if (status() == 0 && ordinal_ < end_) {
      ++ordinal_;
      single_row_ = nullptr;
    }
  }

 private:
  const void *read_current() const try {
    // The fetched row remains valid until next(), even if another iterator
    // reports an error after this iterator has exposed it.
    if (single_row_) return single_row_;
    if (ordinal_ < window_end_) {
      return rows_.data() + (ordinal_ - window_begin_) * owner_->element_size();
    }
    if (status() != 0 || ordinal_ >= end_) return nullptr;
    constexpr size_t kMaxRows = 256;
    const size_t bytes = owner_->element_size();
    const size_t n =
        std::min({kMaxRows, end_ - ordinal_, size_t{64 * 1024} / bytes});
    if (try_batch_ && n > 1 &&
        ordinal_ + n - 1 <= std::numeric_limits<uint32_t>::max()) {
      std::array<uint32_t, kMaxRows> ordinals;
      for (size_t i = 0; i < n; ++i)
        ordinals[i] = static_cast<uint32_t>(ordinal_ + i);
      try {
        rows_.resize(n * bytes);
        const int ret = reader_.read_batch(n, ordinals.data(), nullptr,
                                           rows_.data(), bytes);
        if (ret == 0) {
          window_begin_ = ordinal_;
          window_end_ = ordinal_ + n;
          return rows_.data();
        }
        if (ret != IndexError_NotImplemented && ret != IndexError_NoMemory) {
          owner_->set_status(ret);
          return nullptr;
        }
      } catch (const std::bad_alloc &) {
        // The read-ahead window is optional; one row can still fit.
      }
      decltype(rows_)().swap(rows_);
      try_batch_ = false;
    }
    uint64_t key;
    const int ret = reader_.read(ordinal_, &key, &single_row_);
    if (ret != 0) owner_->set_status(ret);
    return single_row_;
  } catch (const std::bad_alloc &) {
    owner_->set_status(IndexError_NoMemory);
    return nullptr;
  }

  MergedProviderIndexHolder *owner_;
  mutable OrdinalReader reader_;
  mutable ailego::BudgetedVector<char> rows_;
  mutable size_t window_begin_{0}, window_end_{0};
  mutable bool try_batch_{true};
  mutable const void *single_row_{nullptr};
  size_t ordinal_{0};
  const size_t end_;
};

IndexHolder::Iterator::Pointer
MergedProviderIndexHolder::create_native_iterator(size_t begin, size_t end) {
  auto result = IndexHolder::Iterator::Pointer(
      new (std::nothrow) OrdinalIterator(this, begin, end));
  if (!result) set_status(IndexError_NoMemory);
  return result;
}

int MergedProviderIndexHolder::create_ordinal_reader(
    OrdinalAccessHolder::Reader::Pointer *reader) try {
  if (!reader || !initialized_) {
    return IndexError_InvalidArgument;
  }
  if (status() != 0) {
    return status();
  }
  // Builders on the ordinary path retain their established conversion policy.
  for (const auto &source : sources_) {
    if (source.need_revert && !source.snapshot_rows && !prefer_ordinal_reads_) {
      return IndexError_NotImplemented;
    }
  }
  if (canceled()) {
    set_status(IndexError_Canceled);
    return status();
  }
  int ret = prepare_ordinal_map();
  if (ret != 0) {
    set_status(ret);
    return ret;
  }
  std::unique_ptr<OrdinalReader> result(new (std::nothrow)
                                            OrdinalReader(this, ordinal_map_));
  if (!result) {
    return IndexError_NoMemory;
  }
  *reader = std::move(result);
  return 0;
} catch (const std::bad_alloc &) {
  set_status(IndexError_NoMemory);
  return status();
} catch (const std::exception &) {
  set_status(IndexError_Runtime);
  return status();
}

int MergedProviderIndexHolder::retain_stable_data(
    std::shared_ptr<const void> *lifetime) {
  if (!lifetime || !initialized_) return IndexError_InvalidArgument;
  if (status() != 0) return status();
  // Batched iterators reuse their window as they advance.
  if (native_batches_) return IndexError_NotImplemented;
  for (const auto &source : sources_) {
    if (!source.snapshot_rows && (native_iteration_ || source.need_revert)) {
      return IndexError_NotImplemented;
    }
  }
  auto owners =
      std::make_shared<ailego::BudgetedVector<std::shared_ptr<const void>>>();
  owners->reserve(sources_.size());
  for (size_t i = 0; i < sources_.size(); ++i) {
    if (canceled()) {
      set_status(IndexError_Canceled);
      return status();
    }
    if (const auto &rows = sources_[i].snapshot_rows) {
      owners->emplace_back(rows);
      continue;
    }
    auto provider = acquire_provider(i, true);
    if (!provider) return status();
    std::shared_ptr<const void> owner;
    int ret = RetainProviderData(provider, &owner);
    if (ret == IndexError_NotImplemented) return ret;
    if (ret != 0) {
      set_status(ret);
      return status();
    }
    owners->emplace_back(std::move(owner));
  }
  if (canceled()) {
    set_status(IndexError_Canceled);
    return status();
  }
  *lifetime = std::move(owners);
  return 0;
}

MergedProviderIndexHolder::MergedProviderIndexHolder(
    IndexQueryMeta output_meta, std::vector<Source> sources,
    ailego::MemoryReservation source_memory, bool prefer_ordinal_reads)
    : output_meta_(output_meta),
      source_memory_(std::move(source_memory)),
      prefer_ordinal_reads_(prefer_ordinal_reads) {
  // Reducers reserve before constructing the directory; direct callers hand
  // over a caller-owned vector, whose capacity becomes ours at this boundary.
  if (!source_memory_.bytes())
    source_memory_.add_array(sources.capacity(), sizeof(Source));
  sources_ = std::move(sources);
}

int MergedProviderIndexHolder::init(const IndexFilter &filter,
                                    std::atomic<bool> *stop_flag) try {
  if (status() != 0) return status();
  if (initialized_) {
    return IndexError_Logic;
  }
  if (output_meta_.meta_type() != IndexMeta::MetaType::MT_DENSE ||
      output_meta_.data_type() == IndexMeta::DataType::DT_UNDEFINED ||
      output_meta_.dimension() == 0 || output_meta_.element_size() == 0) {
    return IndexError_InvalidArgument;
  }

  stop_flag_ = stop_flag;
  has_filter_ = filter.is_valid();
  uint64_t logical_id_base = 0;
  bool all_native = prefer_ordinal_reads_ && !sources_.empty();

  for (size_t source_index = 0; source_index < sources_.size();
       ++source_index) {
    auto &source = sources_[source_index];
    if (!source.owner ||
        (source.need_revert && !source.reformer && !source.quantizer)) {
      this->set_status(IndexError_InvalidArgument);
      return this->status();
    }
    if (source.quantizer &&
        static_cast<int64_t>(source.quantizer->dim()) !=
            static_cast<int64_t>(output_meta_.dimension())) {
      this->set_status(IndexError_Mismatch);
      return this->status();
    }

    auto provider = this->acquire_provider(source_index, false);
    if (!provider) {
      return this->status();
    }
    source.native_ordinals = source.snapshot_required;
    source.native_batches = false;
    // A mapped provider can lend a stable row directly to graph builders.
    // Keep using that iterator even if the provider also offers an ordinal API.
    if (prefer_ordinal_reads_ && !source.snapshot_required) {
      if (auto *access = dynamic_cast<OrdinalAccessHolder *>(provider.get())) {
        std::shared_ptr<const void> lifetime;
        int ret = source.need_revert ? IndexError_NotImplemented
                                     : RetainProviderData(provider, &lifetime);
        if (ret == IndexError_NotImplemented) {
          OrdinalAccessHolder::Reader::Pointer reader;
          ret = access->create_ordinal_reader_with_state(&reader,
                                                         &source.ordinal_state);
          if (ret == 0 && !reader) ret = IndexError_Runtime;
          source.native_ordinals = ret == 0;
          auto *batch =
              dynamic_cast<OrdinalAccessHolder::BatchReader *>(reader.get());
          source.native_batches = source.native_ordinals &&
                                  !source.need_revert && batch &&
                                  batch->supports_batch();
        }
        if (ret != 0 && ret != IndexError_NotImplemented) {
          set_status(ret);
          return ret;
        }
      }
    }
    source.provider_count = provider->count();
    if (source.provider_count >
        std::numeric_limits<uint64_t>::max() - logical_id_base) {
      this->set_status(IndexError_Overflow);
      return this->status();
    }

    source.logical_id_base = logical_id_base;
    source.keep_bits.clear();
    const bool keep_filter_map = has_filter_ && !source.snapshot_required;
    if (keep_filter_map) {
      const size_t provider_count = source.provider_count;
      source.keep_bits.reserve(provider_count / kBitsPerWord +
                               (provider_count % kBitsPerWord != 0));
    }

    std::shared_ptr<SnapshotRows> snapshot;
    if (source.snapshot_required) {
      snapshot =
          std::make_shared<SnapshotRows>(element_size(), source.provider_count);
    }

    auto iter = provider->create_iterator();
    if (!iter) {
      LOG_ERROR("Failed to create source provider iterator, source=%zu",
                source_index);
      this->set_status(IndexError_Runtime);
      return this->status();
    }

    const size_t source_begin = count_;
    auto *positioned = dynamic_cast<PositionedIndexIterator *>(iter.get());
    source.positioned = positioned != nullptr;
    source.consecutive_keys = prefer_ordinal_reads_;
    size_t ordinal = 0;
    bool data_validated = false;
    ailego::BudgetedStringWorkspace decoded;
    for (; iter->is_valid(); iter->next(), ++ordinal) {
      if (iter->status() != 0) {
        this->set_status(iter->status());
        return this->status();
      }
      if (this->canceled()) {
        this->set_status(IndexError_Canceled);
        return this->status();
      }
      const uint64_t key = iter->key();
      if (iter->status() != 0) {
        this->set_status(iter->status());
        return this->status();
      }
      if (key > std::numeric_limits<uint64_t>::max() - source.logical_id_base) {
        this->set_status(IndexError_Overflow);
        return this->status();
      }

      if (ordinal == 0) {
        source.first_key = key;
        if (positioned) source.first_position = positioned->position();
      }
      if (key < ordinal || key - ordinal != source.first_key) {
        source.consecutive_keys = false;
      }
      bool keep_item = !has_filter_ || !filter(source.logical_id_base + key);
      if (keep_filter_map) {
        AppendBit(&source.keep_bits, ordinal, keep_item);
      }
      if (keep_item) {
        if (!data_validated || snapshot) {
          const void *source_data = iter->data();
          if (iter->status() != 0) {
            this->set_status(iter->status());
            return this->status();
          }
          if (source_data == nullptr) {
            LOG_ERROR("Source provider returned a null vector, source=%zu",
                      source_index);
            this->set_status(IndexError_Runtime);
            return this->status();
          }
          if (source.need_revert) {
            int ret = DecodeRow(source, source_data, element_size(), decoded);
            if (ret != 0) {
              LOG_ERROR("Failed to decode source vector, source=%zu ret=%d",
                        source_index, ret);
              this->set_status(ret);
              return this->status();
            }
            source_data = decoded.value.data();
          }
          if (snapshot) {
            snapshot->append(source_data);
          }
          data_validated = true;
        }
        if (count_ == std::numeric_limits<size_t>::max()) {
          this->set_status(IndexError_Overflow);
          return this->status();
        }
        ++count_;
      } else {
        ++filtered_count_;
      }
      if (prefer_ordinal_reads_ && keep_filter_map &&
          ordinal % kRankGroupSize == kRankGroupSize - 1)
        source.kept_per_group.push_back(count_ - source_begin);
    }
    if (iter->status() != 0) {
      this->set_status(iter->status());
      return this->status();
    }
    source.iterated_count = ordinal;
    source.output_end = count_;
    source.snapshot_rows = std::move(snapshot);
    if (source.snapshot_rows) {
      iter.reset();
      provider.reset();
      source.owner.reset();
      source.reformer.reset();
      source.quantizer.reset();
    }
    const size_t retained = count_ - source_begin;
    if (prefer_ordinal_reads_ && keep_filter_map) {
      if (retained == ordinal || retained == 0) {
        decltype(source.kept_per_group)().swap(source.kept_per_group);
      } else if (ordinal % kRankGroupSize != 0) {
        source.kept_per_group.push_back(retained);
      }
    }
    if (retained && !source.native_ordinals) all_native = false;
    if (retained && source.native_batches) native_batches_ = true;
    source.key_offset = key_count_;
    if (!source.native_ordinals && !source.consecutive_keys) {
      if (retained > std::numeric_limits<size_t>::max() - key_count_) {
        set_status(IndexError_Overflow);
        return status();
      }
      key_count_ += retained;
    }
    logical_id_base += source.provider_count;
  }

  native_iteration_ = all_native && count_ != 0;
  initialized_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  set_status(IndexError_NoMemory);
  return status();
}

size_t MergedProviderIndexHolder::count() const {
  return count_;
}

size_t MergedProviderIndexHolder::dimension() const {
  return output_meta_.dimension();
}

IndexMeta::DataType MergedProviderIndexHolder::data_type() const {
  return output_meta_.data_type();
}

size_t MergedProviderIndexHolder::element_size() const {
  return output_meta_.element_size();
}

bool MergedProviderIndexHolder::multipass() const {
  return true;
}

IndexHolder::Iterator::Pointer
MergedProviderIndexHolder::create_iterator() try {
  if (!initialized_) return nullptr;
  if (native_iteration_) {
    // All retained rows have native access, so a key map is unnecessary.
    // After an error a new cursor exposes the sticky status as an empty pass.
    return create_native_iterator(0, count_);
  }
  if (status() != 0 && !prefer_ordinal_reads_) return nullptr;
  auto result =
      IndexHolder::Iterator::Pointer(new (std::nothrow) Iterator(this));
  if (!result) set_status(IndexError_NoMemory);
  return result;
} catch (const std::bad_alloc &) {
  set_status(IndexError_NoMemory);
  return nullptr;
}

size_t MergedProviderIndexHolder::filtered_count() const {
  return filtered_count_;
}

int MergedProviderIndexHolder::status() const {
  return status_.load(std::memory_order_relaxed);
}

void MergedProviderIndexHolder::set_stop_flag(std::atomic<bool> *stop_flag) {
  stop_flag_ = stop_flag;
}

IndexProvider::Pointer MergedProviderIndexHolder::acquire_provider(
    size_t source_index, bool validate_planned_count) {
  if (source_index >= sources_.size()) {
    this->set_status(IndexError_OutOfRange);
    return nullptr;
  }

  const auto &source = sources_[source_index];
  if (!source.owner) {
    this->set_status(IndexError_InvalidArgument);
    return nullptr;
  }

  auto provider =
      source.version ? source.version : source.owner->create_provider();
  if (!provider) {
    LOG_ERROR("Failed to create source provider, source=%zu", source_index);
    this->set_status(IndexError_Runtime);
    return nullptr;
  }

  if (provider->data_type() != source.provider_meta.data_type() ||
      provider->dimension() != source.provider_meta.dimension() ||
      provider->element_size() != source.provider_meta.element_size()) {
    LOG_ERROR("Source provider meta changed, source=%zu", source_index);
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  if (source.quantizer &&
      (provider->data_type() != source.quantizer->meta().data_type() ||
       provider->dimension() != source.quantizer->meta().dimension() ||
       provider->element_size() != source.quantizer->meta().element_size())) {
    LOG_ERROR("Source provider meta does not match quantizer, source=%zu",
              source_index);
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  if (!source.need_revert &&
      (provider->data_type() != output_meta_.data_type() ||
       provider->dimension() != output_meta_.dimension() ||
       provider->element_size() != output_meta_.element_size())) {
    LOG_ERROR(
        "Source provider meta does not match merged holder output, source=%zu",
        source_index);
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  if (validate_planned_count && provider->count() != source.provider_count) {
    LOG_ERROR(
        "Source provider count changed after filter planning, "
        "source=%zu expected=%zu actual=%zu",
        source_index, source.provider_count, provider->count());
    this->set_status(IndexError_Mismatch);
    return nullptr;
  }

  return provider;
}

bool MergedProviderIndexHolder::keep(size_t source_index,
                                     size_t ordinal) const {
  if (!has_filter_) {
    return true;
  }
  const auto &bits = sources_[source_index].keep_bits;
  size_t word = ordinal / kBitsPerWord;
  return word < bits.size() &&
         ((bits[word] >> (ordinal % kBitsPerWord)) & uint64_t{1}) != 0;
}

bool MergedProviderIndexHolder::canceled() const {
  return stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed);
}

void MergedProviderIndexHolder::set_status(int status) {
  if (status == 0) {
    return;
  }
  int expected = 0;
  status_.compare_exchange_strong(expected, status, std::memory_order_relaxed);
}

}  // namespace core
}  // namespace zvec
