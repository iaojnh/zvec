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
#include <cstring>
#include <string>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "utility/ordinal_access_holder.h"
#include "utility/temporary_buffer_storage.h"
#include "vector_mean.h"

namespace zvec::core {

// Reserve the input, optional batch priors and all worker rows together.
// Once the input fills the cache, opening another store for each iteration
// could fail even when enough pages can be evicted for the actual rows.
class PagedKmeansWorkspace {
 public:
  using Scratch = ailego::BudgetedVector<uint8_t>;

  int init(const std::string &path, size_t count, size_t width, size_t priors,
           size_t shards, size_t accumulator_bytes) {
    if (!width || !shards) return IndexError_InvalidArgument;
    if (count > SIZE_MAX / width || priors > SIZE_MAX - shards ||
        accumulator_bytes > SIZE_MAX - sizeof(size_t))
      return IndexError_Overflow;
    const size_t stride = sizeof(size_t) + accumulator_bytes;
    const size_t input_bytes = count * width;
    if (priors + shards > (SIZE_MAX - input_bytes) / stride)
      return IndexError_Overflow;
    const size_t total = input_bytes + (priors + shards) * stride;
    if (total > static_cast<size_t>(INT64_MAX)) return IndexError_Overflow;
    int ret = TemporaryBufferStorage::CreateWithDefault(path, "zvec-kmeans",
                                                        total, &storage_);
    if (ret != 0) return ret;
    width_ = width;
    count_ = count;
    stride_ = stride;
    priors_ = priors;
    shards_ = shards;
    return 0;
  }

  // Consume a possibly fallible, single-pass holder in iteration order.
  int stage(IndexHolder *holder) {
    IndexHolder::Iterator::Pointer it;
    int ret = CreateHolderIterator(holder, &it);
    if (ret != 0) return ret;
    size_t loaded = 0;
    for (; it->is_valid(); it->next()) {
      if (int error = it->status()) return error;
      if (loaded == count_) return IndexError_Mismatch;
      const void *row = it->data();
      if (int error = it->status()) return error;
      if (!row) return IndexError_ReadData;
      ret = storage_->write(loaded * width_, row, width_);
      if (ret != 0) return ret;
      ++loaded;
    }
    if (int error = it->status()) return error;
    if (loaded != count_) return IndexError_Mismatch;
    it.reset();
    return storage_->flush();
  }

  size_t feature_count() const {
    return count_;
  }

  int read_feature(size_t i, ailego::BudgetedAlignedBuffer *scratch,
                   const void **row) const {
    if (i >= count_) return IndexError_InvalidArgument;
    scratch->resize(width_, 64);
    int ret = storage_->read(i * width_, scratch->data(), width_);
    if (ret == 0) *row = scratch->data();
    return ret;
  }

  // Workers own disjoint (worker, centroid) rows until the reduction.
  // Batch priors remain unchanged across iterations.
  int clear_shards() {
    size_t pos = offset(priors_);
    size_t left = shards_ * stride_;
    const Scratch zeros(std::min<size_t>(left, 64 * 1024), 0);
    while (left != 0) {
      const size_t len = std::min(zeros.size(), left);
      int ret = storage_->write(pos, zeros.data(), len);
      if (ret != 0) return ret;
      pos += len;
      left -= len;
    }
    return 0;
  }

  size_t shard(size_t i) const {
    return priors_ + i;
  }

  int read(size_t row, VectorMean &mean, Scratch &scratch) const {
    auto state = mean.state();
    if (row >= priors_ + shards_ || state.bytes != stride_ - sizeof(size_t))
      return IndexError_InvalidArgument;
    scratch.resize(stride_);
    int ret = storage_->read(offset(row), scratch.data(), stride_);
    if (ret != 0) return ret;
    std::memcpy(&state.count, scratch.data(), sizeof(size_t));
    std::memcpy(state.data, scratch.data() + sizeof(size_t), state.bytes);
    return 0;
  }

  int write(size_t row, VectorMean &mean, Scratch &scratch) {
    auto state = mean.state();
    if (row >= priors_ + shards_ || state.bytes != stride_ - sizeof(size_t))
      return IndexError_InvalidArgument;
    scratch.resize(stride_);
    std::memcpy(scratch.data(), &state.count, sizeof(size_t));
    std::memcpy(scratch.data() + sizeof(size_t), state.data, state.bytes);
    return storage_->write(offset(row), scratch.data(), stride_);
  }

 private:
  size_t offset(size_t row) const {
    return count_ * width_ + row * stride_;
  }

  TemporaryBufferStorage::Pointer storage_;
  size_t width_{0};
  size_t count_{0};
  size_t stride_{0};
  size_t priors_{0};
  size_t shards_{0};
};

}  // namespace zvec::core
