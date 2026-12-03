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

#include <numeric>
#include <zvec/core/framework/index_provider.h>
#include "utility/legacy_read_buffer.h"
#include "utility/merge_source_file_state.h"
#include "hnsw_chunk.h"
#include "hnsw_entity.h"

namespace zvec::core {

// Stable vector provider for graph indexes storing each vector and key at
// the start of a fixed-width record in a shared ChunkBroker layout.
class ChunkMergeSnapshot final
    : public IndexProvider,
      public std::enable_shared_from_this<ChunkMergeSnapshot> {
 public:
  using Preimage = std::shared_ptr<IndexStorage::MemoryBlock>;

  struct Layout {
    node_id_t count;
    size_t node_size;
    uint32_t nodes_per_chunk;
  };
  using FileState = MergeSourceFileState<ChunkMergeSnapshot>;

  template <typename Allocator>
  ChunkMergeSnapshot(const IndexMeta &meta, IndexStorage::Pointer storage,
                     const std::vector<Chunk::Pointer, Allocator> &chunks,
                     Layout layout,
                     std::shared_ptr<FileState> file_state)
      : storage_(std::move(storage)),
        chunks_(chunks.begin(), chunks.end()),
        file_state_(std::move(file_state)),
        layout_(layout),
        dimension_(meta.dimension()),
        data_type_(meta.data_type()),
        element_size_(meta.element_size()) {}

  // Capture only the published row range, chunk leases, and optional keys.
  // The caller holds the file mutation lock until the snapshot is registered.
  template <typename Allocator>
  static int Create(const IndexMeta &meta, IndexStorage::Pointer storage,
                    const std::vector<Chunk::Pointer, Allocator> &chunks,
                    Layout layout,
                    bool use_key_map, const std::shared_ptr<FileState> &state,
                    IndexProvider::Pointer *provider) {
    auto snapshot = std::allocate_shared<ChunkMergeSnapshot>(
        ailego::BudgetedAllocator<ChunkMergeSnapshot>{}, meta,
        std::move(storage), chunks, layout, state);
    if (use_key_map) {
      const int ret = snapshot->prepare_keys();
      if (ret != 0) return ret;
    }
    state->register_snapshot(snapshot);
    *provider = std::move(snapshot);
    return 0;
  }

  size_t count() const override {
    return layout_.count;
  }
  size_t dimension() const override {
    return dimension_;
  }
  IndexMeta::DataType data_type() const override {
    return data_type_;
  }
  size_t element_size() const override {
    return element_size_;
  }
  const std::string &owner_class() const override {
    static const std::string name("ChunkMergeSnapshot");
    return name;
  }
  const IndexStorage::Pointer &storage() const {
    return storage_;
  }

  int prepare_keys() {
    for (node_id_t id = 0; id < layout_.count; ++id) {
      key_t key;
      const int ret = fetch(id, element_size_, &key, sizeof(key));
      if (ret != 0) return ret;
      if (key == kInvalidKey || key == kInvalidNodeId) {
        return IndexError_NotImplemented;
      }
      if (keys_.empty()) {
        if (key == id) continue;
        keys_.reserve(layout_.count);
        keys_.resize(id);
        std::iota(keys_.begin(), keys_.end(), key_t{0});
      }
      keys_.push_back(key);
    }
    if (!std::is_sorted(keys_.begin(), keys_.end())) {
      key_order_.resize(layout_.count);
      std::iota(key_order_.begin(), key_order_.end(), node_id_t{0});
      std::sort(key_order_.begin(), key_order_.end(),
                [&](node_id_t a, node_id_t b) { return keys_[a] < keys_[b]; });
    }
    for (size_t i = 1; i < keys_.size(); ++i) {
      if (keys_[key_position(i - 1)] == keys_[key_position(i)]) {
        return IndexError_NotImplemented;
      }
    }
    return 0;
  }

  int preserve(node_id_t id, Preimage *copy) {
    if (id >= layout_.count || preimages_.find(id) != preimages_.end())
      return 0;
    if (!*copy) {
      auto old = std::allocate_shared<IndexStorage::MemoryBlock>(
          ailego::BudgetedAllocator<IndexStorage::MemoryBlock>{});
      int ret = fetch_vector(id, *old);
      if (ret != 0) return ret;
      *copy = std::move(old);
    }
    preimages_.emplace(id, *copy);
    return 0;
  }

  IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<Iterator>(shared_from_this());
  }

  const void *get_vector(uint64_t key) const override {
    static thread_local LegacyReadBuffer buffer;
    IndexStorage::MemoryBlock block;
    return get_vector(key, block) == 0 ? buffer.assign(block, element_size())
                                       : nullptr;
  }

  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    if (!keys_.empty()) {
      size_t first = 0;
      size_t last = count();
      while (first < last) {
        const size_t middle = first + (last - first) / 2;
        if (keys_[key_position(middle)] < key) {
          first = middle + 1;
        } else {
          last = middle;
        }
      }
      if (first < count() && keys_[key_position(first)] == key) {
        return read_vector(key_position(first), block);
      }
    } else if (key < count()) {
      return read_vector(static_cast<node_id_t>(key), block);
    }
    block.reset();
    return IndexError_NoExist;
  }

 private:
  class Iterator final : public IndexHolder::Iterator {
   public:
    explicit Iterator(std::shared_ptr<ChunkMergeSnapshot> provider)
        : provider_(std::move(provider)) {}

    const void *data() const override {
      if (!is_valid()) return nullptr;
      status_ = provider_->read_vector(id_, block_);
      return status_ == 0 ? block_.data() : nullptr;
    }

    bool is_valid() const override {
      return status_ == 0 && id_ < provider_->count();
    }

    int status() const override {
      return status_;
    }

    uint64_t key() const override {
      return provider_->keys_.empty() ? id_ : provider_->keys_[id_];
    }

    void next() override {
      ++id_;
    }

   private:
    std::shared_ptr<ChunkMergeSnapshot> provider_;
    node_id_t id_{0};
    mutable IndexStorage::MemoryBlock block_;
    mutable int status_{0};
  };

  node_id_t key_position(size_t ordinal) const {
    return key_order_.empty() ? static_cast<node_id_t>(ordinal)
                              : key_order_[ordinal];
  }

  int fetch(node_id_t id, size_t offset, void *out, size_t bytes) const {
    const size_t chunk = id / layout_.nodes_per_chunk;
    if (chunk >= chunks_.size()) return IndexError_ReadData;
    const size_t position =
        static_cast<size_t>(id % layout_.nodes_per_chunk) * layout_.node_size +
        offset;
    const auto &segment = chunks_[chunk];
    return segment->fetch(position, out, bytes) == bytes
               ? 0
               : segment->read_error();
  }

  int fetch_vector(node_id_t id, IndexStorage::MemoryBlock &block) const {
    if (!block.can_reuse_scratch(element_size_, AILEGO_CACHE_LINE_SIZE)) {
      block = IndexStorage::MemoryBlock::AllocateOwned(element_size_,
                                                       AILEGO_CACHE_LINE_SIZE);
    }
    const int ret = fetch(id, 0, block.data_, element_size_);
    if (ret != 0) {
      block.reset();
      return ret;
    }
    block.scratch_size_ = element_size_;
    return 0;
  }

  int read_vector(node_id_t id, IndexStorage::MemoryBlock &block) const try {
    std::lock_guard<std::mutex> lock(file_state_->mutex);
    auto it = preimages_.find(id);
    if (it == preimages_.end()) return fetch_vector(id, block);
    const auto &old = it->second;
    block = IndexStorage::MemoryBlock::MakeSharedView(old->data_, old);
    return 0;
  } catch (const std::bad_alloc &) {
    block.reset();
    return IndexError_NoMemory;
  }

  // Preserve the same storage session and chunk addresses after source close.
  const IndexStorage::Pointer storage_;
  const ailego::BudgetedVector<Chunk::Pointer> chunks_;
  const std::shared_ptr<FileState> file_state_;
  const Layout layout_;
  const size_t dimension_;
  const IndexMeta::DataType data_type_;
  const size_t element_size_;
  // The public index normally uses node IDs as keys. Store labels only when
  // their values differ, independently of vector payloads.
  ailego::BudgetedVector<key_t> keys_;
  ailego::BudgetedVector<node_id_t> key_order_;
  std::map<node_id_t, Preimage, std::less<node_id_t>,
           ailego::BudgetedAllocator<std::pair<const node_id_t, Preimage>>>
      preimages_;
};

}  // namespace zvec::core
