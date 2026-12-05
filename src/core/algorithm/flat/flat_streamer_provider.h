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

#include "utility/reusable_read_scratch.h"
#include "utility/stable_vector_holder.h"
#include "flat_distance_matrix.h"
#include "flat_searcher.h"
#include "flat_streamer.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

/*! Brute Force Streamer Provider
 */

template <size_t BATCH_SIZE>
class FlatStreamerProvider : public IndexProvider, public StableVectorHolder {
 public:
  //! Constructor
  FlatStreamerProvider(const FlatStreamer<BATCH_SIZE> *owner) {
    total_vector_count_ = owner->entity().vector_count();
    owner_ = owner;
    directory_ =
        owner->entity().prepare_provider_directory(total_vector_count_);
  }

  //! Create a new iterator
  IndexProvider::Iterator::Pointer create_iterator() override {
    return owner_->entity().creater_iterator();
  }

  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    return owner_->entity().retain_stable_data(lifetime);
  }

  //! Retrieve count of vectors
  size_t count() const override {
    return total_vector_count_;
  }

  //! Retrieve dimension of vector
  size_t dimension() const override {
    return owner_->meta().dimension();
  }

  //! Retrieve type of vector
  IndexMeta::DataType data_type() const override {
    return owner_->meta().data_type();
  }

  //! Retrieve vector size in bytes
  size_t element_size() const override {
    return owner_->meta().element_size();
  }

  //! Retrieve a vector using a primary key
  const void *get_vector(uint64_t key) const override {
    return this->get_vector_by_key(key);
  }

  int get_vector(const uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    return this->get_vector_by_key(key, block);
  }

  int get_vectors(
      const uint64_t *keys, uint32_t count,
      std::vector<IndexStorage::MemoryBlock> &blocks) const override {
    return get_vectors_impl(keys, count, blocks);
  }
  int get_vectors(const uint64_t *keys, uint32_t count,
                  IndexProvider::VectorBlocks &blocks) const override {
    return get_vectors_impl(keys, count, blocks);
  }

 private:
  template <typename Blocks>
  int get_vectors_impl(const uint64_t *keys, uint32_t count,
                       Blocks &blocks) const try {
    const auto &entity = owner_->entity();
    auto *scratch = entity.supports_direct_snapshots() ? &snapshots_ : nullptr;
    int ret = IndexError_NotImplemented;
    if (directory_) {
      ret = entity.get_directory_vectors(keys, count, blocks, *directory_,
                                         scratch);
      if (ret == IndexError_NotImplemented) blocks.clear();
    }
    if (ret == IndexError_NotImplemented)
      ret = entity.get_vectors_by_key(keys, count, blocks, scratch);
    if (ret != 0) {
      blocks.clear();
      return ret;
    }
    if (!scratch) {
      FlatStreamerEntity::own_mapped_vectors(blocks.data(), count,
                                             element_size(), &snapshots_);
    }
    return 0;
  } catch (const std::bad_alloc &) {
    blocks.clear();
    return IndexError_NoMemory;
  }

 public:
  //! Retrieve the owner class
  const std::string &owner_class() const override {
    return owner_->name();
  }

 protected:
  //! Retrieve a vector via primary key
  const void *get_vector_by_key(uint64_t key) const {
    return owner_->get_vector_by_key(key);
  }

  int get_vector_by_key(const uint64_t key,
                        IndexStorage::MemoryBlock &block) const {
    return owner_->get_vector_by_key(key, block);
  }

 private:
  //! Members
  const FlatStreamer<BATCH_SIZE> *owner_{nullptr};
  std::unique_ptr<FlatStreamerEntity::ProviderDirectory> directory_;
  uint32_t total_vector_count_{0};
  mutable ReusableReadScratch snapshots_;
};

}  // namespace core
}  // namespace zvec
