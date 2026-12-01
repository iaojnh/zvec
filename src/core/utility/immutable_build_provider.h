// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_provider.h>
#include "stable_vector_holder.h"

namespace zvec::core {

// Operation-bound acceleration for an immutable, dense positional source.
// The owner must join every build worker before deactivate(). Borrowed blocks
// must not escape that interval. Generic/mutable providers keep their existing
// snapshot semantics; idle build contexts may retain this facade, but not its
// pointer table or storage lease after deactivation.
class ImmutableBuildVectorProvider final : public IndexProvider {
 public:
  static int TryCreate(const IndexProvider::Pointer &source,
                       std::shared_ptr<ImmutableBuildVectorProvider> *out) try {
    if (!source || !out) return IndexError_InvalidArgument;
    if (source->data_type() != IndexMeta::DT_FP32 || !source->dimension() ||
        !source->count() || source->count() > UINT32_MAX)
      return IndexError_NotImplemented;
    auto *stable = dynamic_cast<StableVectorHolder *>(source.get());
    if (!stable) return IndexError_NotImplemented;
    std::shared_ptr<const void> lifetime;
    int ret = stable->retain_stable_data(&lifetime);
    if (ret != 0) return ret;
    if (!lifetime) return IndexError_Runtime;
    auto view = std::allocate_shared<ImmutableBuildVectorProvider>(
        ailego::OptionalBudgetedAllocator<ImmutableBuildVectorProvider>{},
        source);
    view->vectors_.resize(view->count_, nullptr);
    auto iterator = source->create_iterator();
    if (!iterator) return IndexError_Runtime;
    size_t seen = 0;
    for (; iterator->is_valid(); iterator->next()) {
      if (iterator->status() != 0) return iterator->status();
      const uint64_t key = iterator->key();
      if (iterator->status() != 0) return iterator->status();
      // Non-positional keys retain the original lookup and error behavior.
      if (key >= view->vectors_.size() || view->vectors_[key])
        return IndexError_NotImplemented;
      const void *data = iterator->data();
      if (iterator->status() != 0) return iterator->status();
      if (!data) return IndexError_ReadData;
      view->vectors_[key] = data;
      ++seen;
    }
    if (iterator->status() != 0) return iterator->status();
    if (seen != view->count_) return IndexError_NotImplemented;
    view->lifetime_ = std::move(lifetime);
    view->active_ = true;
    *out = std::move(view);
    return 0;
  } catch (const std::bad_alloc &) {
    // The table is optional. Drop its charges before the original provider
    // performs required reads or allocations. Explicit iterator errors above
    // still propagate instead of being mistaken for unsupported capability.
    return IndexError_NotImplemented;
  }

  explicit ImmutableBuildVectorProvider(IndexProvider::Pointer source)
      : source_(std::move(source)),
        count_(source_->count()),
        dimension_(source_->dimension()),
        bytes_(source_->element_size()),
        type_(source_->data_type()) {}

  void deactivate() noexcept {
    active_ = false;
    Pointers().swap(vectors_);
    lifetime_.reset();
  }

  Iterator::Pointer create_iterator() override {
    return source_->create_iterator();
  }
  size_t count() const override {
    return count_;
  }
  size_t dimension() const override {
    return dimension_;
  }
  size_t element_size() const override {
    return bytes_;
  }
  IndexMeta::DataType data_type() const override {
    return type_;
  }
  const std::string &owner_class() const override {
    return source_->owner_class();
  }
  const void *get_vector(uint64_t key) const override {
    if (active_ && key < vectors_.size()) return vectors_[key];
    return source_->get_vector(key);
  }
  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    if (!active_ || key >= vectors_.size())
      return source_->get_vector(key, block);
    block = IndexStorage::MemoryBlock::MakeBorrowedView(
        const_cast<void *>(vectors_[key]));
    return 0;
  }
  int get_vectors(
      const uint64_t *keys, uint32_t count,
      std::vector<IndexStorage::MemoryBlock> &blocks) const override {
    if (active_ && ailego::MemoryLimitPool::get_instance().capacity() &&
        count > blocks.capacity()) {
      blocks.clear();
      return IndexError_NoMemory;
    }
    return get_vectors_impl(keys, count, blocks);
  }
  int get_vectors(const uint64_t *keys, uint32_t count,
                  VectorBlocks &blocks) const override {
    return get_vectors_impl(keys, count, blocks);
  }

 private:
  template <typename Blocks>
  int get_vectors_impl(const uint64_t *keys, uint32_t count,
                       Blocks &blocks) const try {
    if (!active_) return source_->get_vectors(keys, count, blocks);
    for (uint32_t i = 0; i < count; ++i)
      if (keys[i] >= vectors_.size())
        return source_->get_vectors(keys, count, blocks);
    blocks.resize(count);
    for (uint32_t i = 0; i < count; ++i)
      blocks[i] = IndexStorage::MemoryBlock::MakeBorrowedView(
          const_cast<void *>(vectors_[keys[i]]));
    return 0;
  } catch (const std::bad_alloc &) {
    blocks.clear();
    return IndexError_NoMemory;
  }

  IndexProvider::Pointer source_;
  std::shared_ptr<const void> lifetime_;
  using Pointers = std::vector<const void *,
                               ailego::OptionalBudgetedAllocator<const void *>>;
  Pointers vectors_;
  size_t count_, dimension_, bytes_;
  IndexMeta::DataType type_;
  bool active_{false};
};
}  // namespace zvec::core
