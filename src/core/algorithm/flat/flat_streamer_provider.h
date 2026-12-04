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

#include <cstring>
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
  }

  //! Create a new iterator
  IndexProvider::Iterator::Pointer create_iterator() override {
    return owner_->is_open() ? owner_->entity().creater_iterator() : nullptr;
  }

  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!owner_->is_open()) return IndexError_NoReady;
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
                 IndexStorage::MemoryBlock &block) const override try {
    const int status = get_vector_by_key(key, block);
    if (status != 0) return status;
    if (block.type_ == IndexStorage::MemoryBlock::MBT_MMAP) {
      auto snapshot = IndexStorage::MemoryBlock::AllocateOwned(element_size());
      std::memcpy(snapshot.data_, block.data(), element_size());
      block = std::move(snapshot);
    }
    return 0;
  } catch (const std::bad_alloc &) {
    block.reset();
    return IndexError_NoMemory;
  }

  int get_vectors(
      const uint64_t *keys, uint32_t count,
      std::vector<IndexStorage::MemoryBlock> &blocks) const override {
    if (!owner_->is_open()) {
      blocks.clear();
      return IndexError_NoReady;
    }
    return owner_->entity().get_vectors_by_key(keys, count, blocks, scratch_);
  }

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
  uint32_t total_vector_count_{0};
  mutable ReusableReadScratch scratch_;
};

}  // namespace core
}  // namespace zvec
