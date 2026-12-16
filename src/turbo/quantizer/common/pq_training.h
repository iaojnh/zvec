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
#include <atomic>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include "pq_buffered_training.h"

namespace zvec::turbo {

class PqInt8Quantizer;

// Keep validation, sample ownership and model publication identical across
// codecs. Only the codec knows which derived tables to build before commit.
struct PqTraining {
  template <class Pq, class Finish>
  static int Train(Pq &pq, core::IndexHolder::Pointer holder, int thread_count,
                   const char *name, Finish finish) try {
    if (!pq.initialized_ || !holder) return kErrUnsupported;
    const size_t count = holder->count();
    const size_t stride =
        static_cast<size_t>(pq.original_dim_) * pq.element_size();
    const auto type = pq.input_data_type_ == DataType::kFp16
                          ? core::IndexMeta::DataType::DT_FP16
                          : core::IndexMeta::DataType::DT_FP32;
    const size_t num = std::min(count, Pq::kMaxTrainVectors);
    if (!num || count == std::numeric_limits<size_t>::max() || !stride ||
        num > std::numeric_limits<size_t>::max() / stride ||
        holder->dimension() != pq.original_dim_ ||
        holder->element_size() != stride || holder->data_type() != type) {
      return kErrUnsupported;
    }

    const uint32_t workers = thread_count > 0 ? thread_count : pq.thread_count_;
    // Another collection may have initialized the pool. Paging is opt-in.
    Quantizer::ScratchStorageFactory factory = nullptr;
    if (pq.buffered_training_ &&
        ailego::MemoryLimitPool::get_instance().capacity()) {
      factory = pq.resolve_scratch_storage_factory();
      if (!factory) return core::IndexError_NotImplemented;
    }

    typename Pq::ModelState candidate(pq.budget_memory_);
    candidate.opq = pq.model_.opq.make_training_copy();
    // First training can borrow the space reserved by init(). Retraining
    // must leave the live codebook and its pointer cache intact on failure.
    bool borrow = !pq.model_.has_model;
    if (!borrow) candidate.centroids.resize(pq.model_.centroids.size());
    auto rollback = ailego::ScopeGuard::Make([&] {
      if (borrow) {
        std::fill(candidate.centroids.begin(), candidate.centroids.end(), 0);
        pq.model_.centroids.swap(candidate.centroids);
      }
    });
    if (borrow) candidate.centroids.swap(pq.model_.centroids);
    auto refresh = [&] {
      if (candidate.centroid_ptrs_cache.empty()) {
        pq.build_centroid_ptrs_cache(candidate.centroids.data(),
                                     pq.budget_memory_,
                                     &candidate.centroid_ptrs_cache);
      }
    };

    int ret = factory ? Buffered(pq, candidate, holder, num, workers, name,
                                 factory, refresh)
                      : InMemory(pq, candidate, std::move(holder), num, stride,
                                 workers, name, refresh);
    if (ret != 0) return ret;
    // Release all training samples before allocating the optional SDC table.
    refresh();
    ret = finish(candidate);
    if (ret != 0) return ret;
    candidate.has_model = true;
    pq.model_.swap(candidate);
    borrow = false;
    return 0;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  }

  template <class TrainChunk>
  static void ForEachChunk(DataType type, const void *data, size_t chunks,
                           uint32_t workers, TrainChunk train) {
    auto threads =
        std::make_shared<core::SingleQueueIndexThreads>(workers, false);
    auto group = threads->make_group();
    std::atomic<bool> no_memory{false};
    const size_t lanes = threads->count();
    {
      // Join submitted tasks even if creating or submitting a later one fails.
      auto join = ailego::ScopeGuard::Make([&] { group->wait_finish(); });
      for (size_t i = 0; i < lanes; ++i) {
        group->submit(ailego::Closure::New([&, i] {
          try {
            for (size_t m = i; m < chunks; m += lanes) {
              if (no_memory.load(std::memory_order_relaxed)) break;
              if (type == DataType::kFp16) {
                train(static_cast<const ailego::Float16 *>(data), m);
              } else {
                train(static_cast<const float *>(data), m);
              }
            }
          } catch (const std::bad_alloc &) {
            no_memory.store(true, std::memory_order_relaxed);
          }
        }));
      }
    }
    if (no_memory.load(std::memory_order_relaxed)) throw std::bad_alloc();
  }

 private:
  template <class Pq, class Refresh>
  static int Buffered(Pq &pq, typename Pq::ModelState &model,
                      const core::IndexHolder::Pointer &holder, size_t num,
                      uint32_t workers, const char *name,
                      Quantizer::ScratchStorageFactory factory,
                      Refresh refresh) {
    ailego::ConditionalBudgetedVector<uint32_t> offsets(
        pq.num_chunk_ + 1, 0,
        ailego::ConditionalBudgetedAllocator<uint32_t>(true));
    for (size_t m = 0; m < pq.num_chunk_; ++m) {
      offsets[m + 1] = offsets[m] + pq.chunk_dim(m);
    }
    const PqBufferedTrainingOptions options{name,
                                            pq.original_dim_,
                                            std::move(offsets),
                                            Pq::kNumCentroids,
                                            Pq::kMaxTrainVectors,
                                            Pq::kMaxKmeansIters,
                                            workers,
                                            pq.markov_chain_length_,
                                            pq.epsilon_,
                                            pq.meta_.metric_name() == "Cosine",
                                            pq.use_zero_mean_,
                                            pq.training_scratch_prefix_,
                                            factory};
    auto reconstruct = [&](const float *rows, size_t count, float *out) {
      double error = 0.0;
      pq.encode_reconstruct_batch(rows, count, out, model.centroid_ptrs_cache,
                                  &error);
      return error;
    };
    return pq.input_data_type_ == DataType::kFp16
               ? TrainPqBuffered<ailego::Float16>(
                     holder, num, options, model.centroids, model.centroid,
                     model.opq, refresh, reconstruct)
               : TrainPqBuffered<float>(holder, num, options, model.centroids,
                                        model.centroid, model.opq, refresh,
                                        reconstruct);
  }

  template <class Pq, class Refresh>
  static int InMemory(Pq &pq, typename Pq::ModelState &model,
                      core::IndexHolder::Pointer holder, size_t num,
                      size_t stride, uint32_t workers, const char *name,
                      Refresh refresh) {
    const bool budget = pq.budget_memory_;
    const bool workspace = budget || core::ShouldBudgetWorkspace(holder.get());
    const bool normalize = pq.meta_.metric_name() == "Cosine";
    // Only PQ8 supports training directly from stable, non-contiguous rows.
    if constexpr (std::is_same_v<Pq, PqInt8Quantizer>) {
      if (!model.opq.enabled() && !pq.use_zero_mean_ && !normalize) {
        ailego::ConditionalBudgetedVector<const void *> rows{
            ailego::ConditionalBudgetedAllocator<const void *>(workspace)};
        std::shared_ptr<const void> lifetime;
        int ret = BorrowPqTrainingSamples(holder, Pq::kMaxTrainVectors, stride,
                                          &rows, &lifetime, workspace);
        if (ret == 0) {
          holder.reset();
          pq.train_all_chunks(nullptr, num, 0, Pq::kMaxKmeansIters, workers,
                              budget, &model.centroids, rows.data());
          return 0;
        }
        if (ret != core::IndexError_NotImplemented) return ret;
      }
    }

    ailego::ConditionalBudgetedVector<uint8_t> data{
        ailego::ConditionalBudgetedAllocator<uint8_t>(budget)};
    int ret = ReadPqTrainingSamples(holder, Pq::kMaxTrainVectors, stride, &data,
                                    workspace);
    if (ret != 0) return ret;
    holder.reset();
    auto prepare = [&](auto *rows) {
      if (normalize) pq.normalize_batch(rows, num);
      if (pq.use_zero_mean_)
        pq.compute_and_subtract_center(rows, num, &model.centroid);
    };
    if (pq.input_data_type_ == DataType::kFp16) {
      prepare(reinterpret_cast<ailego::Float16 *>(data.data()));
    } else {
      prepare(reinterpret_cast<float *>(data.data()));
    }

    auto train = [&](uint32_t iters) {
      pq.train_all_chunks(data.data(), num, stride, iters, workers, budget,
                          &model.centroids);
    };
    ret = model.opq.train(
        data.data(), num, name,
        [&](uint32_t iters) {
          train(iters);
          refresh();
        },
        [&](const float *rotated, size_t count, float *out) {
          return pq.encode_reconstruct_batch(rotated, count, out,
                                             model.centroid_ptrs_cache);
        },
        budget);
    if (ret != 0) return ret;
    train(Pq::kMaxKmeansIters);
    return 0;
  }
};

}  // namespace zvec::turbo
