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

#include "quantizer/pq_int8_quantizer/pq_int8_quantizer.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <ailego/pattern/defer.h>
#include <ailego/pattern/scope_guard.h>
#include <turbo/algorithm/kmeans.h>
#include <turbo/norm/normalizer.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_threads.h>
#include "core/utility/budgeted_input_policy.h"
#include "quantizer/common/pq_buffered_training.h"
#include "quantizer/common/pq_training_samples.h"

namespace zvec {
namespace turbo {

// ---------------------------------------------------------------------------
// PQ serialization payload (follows the QuantizerSerHeader).
// ---------------------------------------------------------------------------
// Version 1 retains the uniform layout byte for byte. Version 2 uses the same
// payload, but distributes original_dim % num_chunk dimensions to the leading
// chunks. Older readers must reject it instead of assuming a uniform stride.
constexpr uint16_t kPqInt8NonUniformSerVersion = 2;

struct PqInt8SerPayload {
  uint32_t original_dim;
  uint32_t num_chunk;
  uint32_t chunk_dim;      // base width: original_dim / num_chunk
  uint32_t num_centroids;  // always 256 for int8
  uint8_t use_zero_mean;
  uint8_t input_data_type;  // turbo DataType: kFp32=3, kFp16=2
  uint8_t rotate_type;      // RotateType, 0 = no rotation (was reserved)
  uint8_t reserved;
};

int PqInt8Quantizer::setup_functions() {
  const QuantizeType input_quantize_type = input_data_type_ == DataType::kFp16
                                               ? QuantizeType::kFp16
                                               : QuantizeType::kFp32;

  // Dispatch ISA kernels (scalar only for now).
  auto pq_k = get_pq_kernels(DataType::kInt8);
  adc_fn_ = pq_k.asymmetric_distance;
  sdc_fn_ = pq_k.symmetric_distance;
  batch_sdc_fn_ = pq_k.batch_symmetric_distance;
  batch_adc_fn_ = pq_k.batch_asymmetric_distance;

  // L2-only batch distance for encoding: the PQ codebook is trained in L2
  // space regardless of the search metric.  Data type matches input.
  l2_batch_fn_ =
      get_batch_distance_func(MetricType::kSquaredEuclidean, input_data_type_,
                              input_quantize_type, CpuArchType::kAuto);

  // Inner-product batch distance for the precomputed residual tables.
  // Metric-independent: the IP kernel returns -<a, b> per element.
  ip_batch_fn_ =
      get_batch_distance_func(MetricType::kInnerProduct, input_data_type_,
                              input_quantize_type, CpuArchType::kAuto);

  // The search LUT always reuses one of the two kernels above, so no third
  // dispatch is needed: Cosine = normalize + L2 is monotonic with
  // squared-Euclidean after normalization, and only InnerProduct needs the IP
  // kernel.  Metrics with no registered kernel leave batch_fn_ empty and are
  // rejected by the check below.  The metric is owned by the caller's
  // IndexMeta; serialize() stamps it into the header only as a sanity check
  // (deserialize() never restores it).
  switch (metric_from_name(meta_.metric_name())) {
    case MetricType::kInnerProduct:
      batch_fn_ = ip_batch_fn_;
      break;
    case MetricType::kSquaredEuclidean:
      batch_fn_ = l2_batch_fn_;
      break;
    case MetricType::kCosine:
      batch_fn_ = l2_batch_fn_;
      extra_meta_size_ = kExtraMetaSizeCosine;
      break;
    case MetricType::kMipsSquaredEuclidean:
    case MetricType::kUnknown:
      break;
  }

  if (!adc_fn_ || !sdc_fn_ || !batch_adc_fn_ || !l2_batch_fn_ ||
      !ip_batch_fn_ || !batch_fn_) {
    return kErrUnsupported;
  }
  return 0;
}

int PqInt8Quantizer::set_budget_memory(bool enabled) try {
  if (enabled == budget_memory_) return 0;
  ModelVector<uint32_t> next_offsets(chunk_offsets_.begin(),
                                     chunk_offsets_.end(),
                                     model_alloc<uint32_t>(enabled));
  ModelState next(enabled);
  next.centroids.assign(model_.centroids.begin(), model_.centroids.end());
  next.centroid.assign(model_.centroid.begin(), model_.centroid.end());
  // Entering the pool drops the optional SDC table. On leaving the pool,
  // prepare_build() can rebuild it before graph inserts.
  if (!model_.centroid_ptrs_cache.empty()) {
    build_centroid_ptrs_cache(next.centroids.data(), enabled,
                              &next.centroid_ptrs_cache);
  }
  next.has_model = model_.has_model;
  const int ret = model_.opq.set_budget_memory(enabled);
  if (ret != 0) return ret;
  next.opq.swap(model_.opq);
  chunk_offsets_.swap(next_offsets);
  model_.swap(next);
  budget_memory_ = enabled;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::init(const IndexMeta &meta,
                          const ailego::Params &params) try {
  initialized_ = false;
  auto clear_model = [this] {
    ModelVector<uint32_t>(model_alloc<uint32_t>()).swap(chunk_offsets_);
    ModelState empty(budget_memory_);
    empty.opq.set_budget_memory(budget_memory_);
    model_.swap(empty);
  };
  clear_model();
  auto rollback = ailego::ScopeGuard::Make([&] {
    if (!initialized_) clear_model();
  });
  if (!init_buffered_training(params)) return kErrUnsupported;
  meta_ = meta;

  // Map core IndexMeta::DataType to turbo DataType.
  if (meta.data_type() == IndexMeta::DataType::DT_FP16) {
    input_data_type_ = DataType::kFp16;
  } else if (meta.data_type() == IndexMeta::DataType::DT_FP32) {
    input_data_type_ = DataType::kFp32;
  } else {
    return kErrUnsupported;
  }

  uint32_t d = meta.dimension();
  original_dim_ = d;

  // Read num_chunk from params (required).
  uint32_t nsq = 0;
  if (!params.get("num_chunk", &nsq) || nsq == 0) {
    return kErrUnsupported;
  }
  if (d == 0 || nsq > d) {
    return kErrUnsupported;
  }

  num_chunk_ = nsq;

  setup_chunk_offsets();

  // Pre-allocate centroids as raw bytes in the original data type.
  model_.centroids.resize(static_cast<size_t>(original_dim_) * kNumCentroids *
                          element_size());

  // Dispatch kernels and batch distance functions.
  if (setup_functions() != 0) {
    return kErrUnsupported;
  }

  // Read optional training params (aligned with multi_chunk_cluster)
  params.get("thread_count", &thread_count_);
  params.get("markov_chain_length", &markov_chain_length_);
  params.get("epsilon", &epsilon_);
  params.get("use_zero_mean", &use_zero_mean_);
  precompute_sdc_ = true;
  if (params.has("precompute_sdc") &&
      !params.get<bool>("precompute_sdc", &precompute_sdc_)) {
    return kErrUnsupported;
  }

  int opq_ret = model_.opq.init(original_dim_, input_data_type_, params);
  if (opq_ret != 0) return opq_ret;

  if (use_zero_mean_ && meta_.metric_name() != "SquaredEuclidean" &&
      meta_.metric_name() != "Cosine") {
    use_zero_mean_ = false;
  }

  // Set output meta: the quantized representation is INT8 codes with
  // num_chunk_ bytes (+ extra_meta_size_ for Cosine norm storage).
  meta_.set_meta(IndexMeta::DataType::DT_INT8, num_chunk_);
  meta_.set_extra_meta_size(extra_meta_size_);
  initialized_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

void PqInt8Quantizer::setup_chunk_offsets() {
  const uint32_t base_dim = original_dim_ / num_chunk_;
  const uint32_t large_chunks = original_dim_ % num_chunk_;
  chunk_offsets_.resize(static_cast<size_t>(num_chunk_) + 1);
  chunk_offsets_[0] = 0;
  for (size_t m = 0; m < num_chunk_; ++m) {
    chunk_offsets_[m + 1] =
        chunk_offsets_[m] + base_dim + (m < large_chunks ? 1 : 0);
  }
}

// ---------------------------------------------------------------------------
// Simple Lloyd's KMeans for one chunk (templated on data type T).
// ---------------------------------------------------------------------------

template <typename T>
void PqInt8Quantizer::train_chunk(const T *data, size_t num, size_t stride,
                                  size_t sub_idx, uint32_t max_iters,
                                  const void *const *rows,
                                  bool budget_workspace,
                                  uint8_t *centroids_out) {
  const size_t k = kNumCentroids;
  const size_t d = chunk_dim(sub_idx);
  const size_t offset = chunk_offsets_[sub_idx];
  uint8_t *centroids_m = centroids_out + offset * k * sizeof(T);

  // Non-spherical L2 KMeans: the PQ codebook must minimize L2 reconstruction
  // error, so centroids are the true (magnitude-preserving) means.
  using Algorithm = turbo::NumericalKmeans<T, SingleQueueIndexThreads>;
  Algorithm algorithm(k, d,
                      budget_workspace
                          ? Algorithm::WorkspacePolicy::kBudgeted
                          : Algorithm::WorkspacePolicy::kUnbudgeted);

  // Append sub-vectors (NumericalKmeans handles transpose internally)
  for (size_t i = 0; i < num; ++i) {
    const T *row =
        rows ? static_cast<const T *>(rows[i])
             : reinterpret_cast<const T *>(
                   reinterpret_cast<const uint8_t *>(data) + i * stride);
    algorithm.append(row + offset, d);
  }

  // Single-threaded pool -- parallelism is at the chunk level.
  auto local_threads = std::make_shared<SingleQueueIndexThreads>(1, false);

  // KMC2 centroid initialization.
  turbo::Kmc2CentroidsGenerator<
      turbo::NumericalKmeans<T, SingleQueueIndexThreads>,
      SingleQueueIndexThreads>
      gen;
  gen.set_chain_length(markov_chain_length_);
  gen.set_assumption_free(false);
  algorithm.init_centroids(*local_threads, gen);

  // Lloyd iterations
  double cost = 0.0;
  for (uint32_t iter = 0; iter < max_iters; ++iter) {
    double old_cost = cost;
    bool result = algorithm.cluster_once(*local_threads, &cost);
    if (!result) {
      break;
    }
    double new_epsilon = std::abs(cost - old_cost);
    if (new_epsilon < epsilon_) {
      break;
    }
  }

  // Workspace failures in nested KMeans tasks are recorded instead of thrown.
  if (algorithm.matrix_status() != 0) throw std::bad_alloc();

  // Extract centroids into the flat centroids_ byte buffer
  const auto &cents = algorithm.centroids();
  for (size_t c = 0; c < cents.count(); ++c) {
    std::memcpy(centroids_m + c * d * sizeof(T), cents[c], d * sizeof(T));
  }
}

template <class T>
int PqInt8Quantizer::train_buffered(const IndexHolder::Pointer &holder,
                                    size_t num, uint32_t workers,
                                    ScratchStorageFactory factory,
                                    ModelState *candidate) {
  const PqBufferedTrainingOptions options{
      "PqInt8Quantizer",
      original_dim_,
      ModelVector<uint32_t>(chunk_offsets_.begin(), chunk_offsets_.end(),
                            model_alloc<uint32_t>(true)),
      kNumCentroids,
      kMaxTrainVectors,
      kMaxKmeansIters,
      workers,
      markov_chain_length_,
      epsilon_,
      meta_.metric_name() == "Cosine",
      use_zero_mean_,
      training_scratch_prefix_,
      factory};
  return TrainPqBuffered<T>(
      holder, num, options, candidate->centroids, candidate->centroid,
      candidate->opq,
      [this, candidate]() {
        if (candidate->centroid_ptrs_cache.empty()) {
          build_centroid_ptrs_cache(candidate->centroids.data(), budget_memory_,
                                    &candidate->centroid_ptrs_cache);
        }
      },
      [this, candidate](const float *rotated, size_t count, float *out) {
        double error = 0.0;
        pq_reconstruct_batch<kNumCentroids>(
            rotated, count, original_dim_, candidate->centroid_ptrs_cache,
            l2_batch_fn_, [this](size_t m) { return chunk_dim(m); }, out,
            &error);
        return error;
      });
}

int PqInt8Quantizer::train_impl(IndexHolder::Pointer holder,
                                bool precompute_sdc, int thread_count) try {
  if (!initialized_ || !holder) {
    return kErrUnsupported;
  }

  const size_t input_count = holder->count();
  const uint32_t elem_size = element_size();
  const size_t vec_bytes = static_cast<size_t>(original_dim_) * elem_size;
  if (!input_count || input_count == static_cast<size_t>(-1) ||
      holder->dimension() != original_dim_ ||
      holder->element_size() != vec_bytes ||
      holder->data_type() != (input_data_type_ == DataType::kFp16
                                  ? IndexMeta::DataType::DT_FP16
                                  : IndexMeta::DataType::DT_FP32)) {
    return kErrUnsupported;
  }
  size_t num = std::min(input_count, static_cast<size_t>(kMaxTrainVectors));
  if (num > std::numeric_limits<size_t>::max() / vec_bytes) {
    return kErrUnsupported;
  }

  const uint32_t workers =
      thread_count > 0 ? static_cast<uint32_t>(thread_count) : thread_count_;
  // Buffered builds retain bounded, pageable matrices. Mmap DiskANN builds
  // explicitly keep the upstream borrowed-sample/in-memory chunk path even
  // when another collection has initialized the process-wide memory pool.
  const bool use_buffered =
      buffered_training_ &&
      ailego::MemoryLimitPool::get_instance().capacity() != 0;
  ScratchStorageFactory factory = nullptr;
  if (use_buffered) {
    factory = resolve_scratch_storage_factory();
    if (!factory) return core::IndexError_NotImplemented;
  }

  ModelState candidate(budget_memory_);
  candidate.opq = model_.opq.make_training_copy();
  const bool reuse_preallocated = !model_.has_model;
  bool borrowed_centroids = false;
  bool committed = false;
  auto restore_guard = ailego::ScopeGuard::Make([&] {
    if (!committed && borrowed_centroids) {
      if (!candidate.centroids.empty()) {
        std::memset(candidate.centroids.data(), 0, candidate.centroids.size());
      }
      model_.centroids.swap(candidate.centroids);
    }
  });
  if (reuse_preallocated) {
    candidate.centroids.swap(model_.centroids);
    borrowed_centroids = true;
  } else {
    candidate.centroids.resize(model_.centroids.size(), 0);
  }

  auto refresh_candidate_cache = [&]() {
    if (candidate.centroid_ptrs_cache.empty()) {
      build_centroid_ptrs_cache(candidate.centroids.data(), budget_memory_,
                                &candidate.centroid_ptrs_cache);
    }
  };

  if (use_buffered) {
    int ret =
        input_data_type_ == DataType::kFp16
            ? train_buffered<ailego::Float16>(holder, num, workers, factory,
                                              &candidate)
            : train_buffered<float>(holder, num, workers, factory, &candidate);
    if (ret != 0) return ret;
  } else {
    const bool budget_sample_data = budget_memory_;
    const bool budget_sampling_workspace =
        budget_memory_ || core::ShouldBudgetWorkspace(holder.get());
    bool trained_from_borrowed = false;
    if (!candidate.opq.enabled() && !use_zero_mean_ &&
        meta_.metric_name() != "Cosine") {
      ailego::ConditionalBudgetedVector<const void *> rows{
          ailego::ConditionalBudgetedAllocator<const void *>(
              budget_sampling_workspace)};
      std::shared_ptr<const void> lifetime;
      int ret =
          BorrowPqTrainingSamples(holder, kMaxTrainVectors, vec_bytes, &rows,
                                  &lifetime, budget_sampling_workspace);
      if (ret == 0) {
        holder.reset();
        train_all_chunks(nullptr, num, 0, kMaxKmeansIters, workers,
                         budget_memory_, &candidate.centroids, rows.data());
        ailego::ConditionalBudgetedVector<const void *>(rows.get_allocator())
            .swap(rows);
        lifetime.reset();
        trained_from_borrowed = true;
      } else if (ret != IndexError_NotImplemented) {
        return ret;
      }
    }

    if (!trained_from_borrowed) {
      ailego::ConditionalBudgetedVector<uint8_t> all_data{
          ailego::ConditionalBudgetedAllocator<uint8_t>(budget_sample_data)};
      int input_status =
          ReadPqTrainingSamples(holder, kMaxTrainVectors, vec_bytes, &all_data,
                                budget_sampling_workspace);
      if (input_status != 0) return input_status;
      holder.reset();

      size_t data_stride = original_dim_ * elem_size;

      // For Cosine: normalize training data so centroids are learned in
      // normalized space (L2 minimization == maximizing cosine similarity).
      if (meta_.metric_name() == "Cosine") {
        switch (input_data_type_) {
          case DataType::kFp16:
            normalize(reinterpret_cast<ailego::Float16 *>(all_data.data()),
                      num);
            break;
          case DataType::kFp32:
            normalize(reinterpret_cast<float *>(all_data.data()), num);
            break;
          default:
            break;
        }
      }

      // Zero-mean centering: subtract the per-dimension mean; the centroid is
      // saved for quantize_data / quantize_query / dequantize.  For Cosine this
      // runs AFTER normalization, so all paths keep the same order
      // (normalize -> center; dequantize: un-center -> rescale).
      if (use_zero_mean_) {
        switch (input_data_type_) {
          case DataType::kFp16:
            compute_and_subtract_center(
                reinterpret_cast<ailego::Float16 *>(all_data.data()), num,
                &candidate.centroid);
            break;
          case DataType::kFp32:
            compute_and_subtract_center(
                reinterpret_cast<float *>(all_data.data()), num,
                &candidate.centroid);
            break;
          default:
            break;
        }
      }

      const int opq_status = candidate.opq.train(
          all_data.data(), num, "PqInt8Quantizer",
          [&](uint32_t max_iters) {
            train_all_chunks(all_data.data(), num, data_stride, max_iters,
                             workers, budget_memory_, &candidate.centroids);
            refresh_candidate_cache();
          },
          [this, &candidate](const float *rotated, size_t count, float *x_hat) {
            return encode_reconstruct_batch(rotated, count, x_hat,
                                            candidate.centroid_ptrs_cache);
          },
          budget_memory_);
      if (opq_status != 0) return opq_status;

      train_all_chunks(all_data.data(), num, data_stride, kMaxKmeansIters,
                       workers, budget_memory_, &candidate.centroids);

      // Training tasks have joined and the codebook owns its centroids. Do not
      // overlap the sampled vectors with the large derived SDC table below.
      ailego::ConditionalBudgetedVector<uint8_t>(all_data.get_allocator())
          .swap(all_data);
    }
  }

  refresh_candidate_cache();
  // Encoding and ADC do not need centroid-to-centroid distances.
  if (precompute_sdc) {
    int ret = compute_dist_table(candidate.centroid_ptrs_cache,
                                 &candidate.dist_table);
    if (ret != 0) return ret;
  }
  candidate.has_model = true;
  model_.swap(candidate);
  committed = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

void PqInt8Quantizer::train_all_chunks(const void *data, size_t num,
                                       size_t stride, uint32_t max_iters,
                                       uint32_t workers, bool budget_workspace,
                                       ModelVector<uint8_t> *centroids_out,
                                       const void *const *rows) {
  // Create thread pool.
  auto threads = std::make_shared<SingleQueueIndexThreads>(workers, false);
  auto task_group = threads->make_group();

  // Distribute chunks across threads, dispatched by data type.
  std::atomic<size_t> finished{0};
  std::atomic<bool> no_memory{false};
  // Join already submitted workers if a later task submission fails.
  AILEGO_DEFER([&] { task_group->wait_finish(); });
  size_t pool_count = threads->count();
  uint8_t *centroids_data = centroids_out->data();

  auto submit_training = [&](const auto *typed_data) {
    using T = std::remove_const_t<std::remove_pointer_t<decltype(typed_data)>>;
    for (size_t i = 0; i < pool_count; ++i) {
      task_group->submit(ailego::Closure::New(
          [this, typed_data, num, stride, rows, i, pool_count, max_iters,
           budget_workspace, centroids_data, &finished, &no_memory]() {
            try {
              for (uint32_t m = static_cast<uint32_t>(i); m < num_chunk_;
                   m += static_cast<uint32_t>(pool_count)) {
                if (no_memory.load(std::memory_order_relaxed)) break;
                train_chunk<T>(typed_data, num, stride, m, max_iters, rows,
                               budget_workspace, centroids_data);
                finished++;
              }
            } catch (const std::bad_alloc &) {
              no_memory.store(true, std::memory_order_relaxed);
            }
          }));
    }
  };

  switch (input_data_type_) {
    case DataType::kFp16:
      submit_training(reinterpret_cast<const ailego::Float16 *>(data));
      break;
    case DataType::kFp32:
      submit_training(reinterpret_cast<const float *>(data));
      break;
    default:
      break;
  }

  task_group->wait_finish();
  if (no_memory.load(std::memory_order_relaxed)) throw std::bad_alloc();
}

float PqInt8Quantizer::encode_reconstruct_batch(
    const float *rotated, size_t num, float *x_hat,
    const CentroidPtrCache &centroid_ptrs) const {
  return pq_reconstruct_batch<kNumCentroids>(
      rotated, num, original_dim_, centroid_ptrs, l2_batch_fn_,
      [this](size_t m) { return chunk_dim(m); }, x_hat);
}

void PqInt8Quantizer::build_centroid_ptrs_cache(const uint8_t *base,
                                                bool budgeted,
                                                CentroidPtrCache *out) const {
  const size_t k = kNumCentroids;
  const size_t type_size = element_size();

  CentroidPtrCache next(model_alloc<ModelVector<const void *>>(budgeted));
  next.reserve(num_chunk_);
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const size_t d = chunk_dim(m);
    const size_t offset = chunk_offsets_[m];
    next.emplace_back(k, nullptr, model_alloc<const void *>(budgeted));
    auto &ptrs = next.back();
    for (size_t c = 0; c < k; ++c) {
      ptrs[c] = base + (offset * k + c * d) * type_size;
    }
  }
  out->swap(next);
}

void PqInt8Quantizer::build_centroid_ptrs_cache() {
  if (!model_.centroid_ptrs_cache.empty()) return;
  build_centroid_ptrs_cache(model_.centroids.data(), budget_memory_,
                            &model_.centroid_ptrs_cache);
}

int PqInt8Quantizer::compute_dist_table(const CentroidPtrCache &centroid_ptrs,
                                        ModelVector<float> *out) const try {
  constexpr size_t k = kNumCentroids;
  const size_t count = static_cast<size_t>(num_chunk_) * k * k;
  ModelVector<float> table(count, 0.0f, model_alloc<float>());
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const size_t d = chunk_dim(m);
    const auto &ptrs = centroid_ptrs[m];
    for (size_t i = 0; i < k; ++i) {
      const size_t offset = (static_cast<size_t>(m) * k + i) * k;
      batch_fn_(const_cast<const void **>(ptrs.data()), ptrs[i], k, d,
                table.data() + offset, nullptr);
    }
  }
  out->swap(table);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::compute_dist_table() {
  return compute_dist_table(model_.centroid_ptrs_cache, &model_.dist_table);
}

ailego::ConditionalBudgetedVector<float>
PqInt8Quantizer::cosine_centroid_norms() const {
  ModelVector<float> norms(model_alloc<float>());
  if (supports_cosine_adc()) {
    norms.resize(static_cast<size_t>(num_chunk_) * kNumCentroids);
    compute_sub_centroid_norms(norms.data());
    cosine_centroid_norm_computations_.fetch_add(1, std::memory_order_relaxed);
  }
  return norms;
}

void PqInt8Quantizer::compute_sub_centroid_norms(float *norms) const {
  const size_t k = kNumCentroids;

  // ||c_m[j]||^2 = dist(zero, c_m[j]): reuse the L2 batch kernel with a
  // zero query vector instead of hand-rolling a norm loop.
  ModelVector<uint8_t> zero(chunk_dim(0) * element_size(), 0,
                            model_alloc<uint8_t>());
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
    // const_cast: see compute_dist_table for rationale.
    l2_batch_fn_(const_cast<const void **>(centroid_ptrs.data()), zero.data(),
                 k, chunk_dim(m), norms + m * k, nullptr);
  }
}

void PqInt8Quantizer::quantize_data(const void *input, void *output) const {
  QuantizeWorkspace workspace;
  workspace.set_budgeted(budget_memory_);
  const int ret = quantize_data(input, output, workspace);
  if (ret == core::IndexError_NoMemory) throw std::bad_alloc();
  if (ret != 0) throw std::runtime_error("Quantization failed");
}

int PqInt8Quantizer::prepare_encode_workspace(
    QuantizeWorkspace &workspace) const try {
  workspace.set_budgeted(budget_memory_);
  const size_t vec_bytes = static_cast<size_t>(original_dim_) * element_size();
  if (meta_.metric_name() == "Cosine") workspace.normalized.resize(vec_bytes);
  if (use_zero_mean_) workspace.centered.resize(vec_bytes);
  if (model_.opq.enabled()) workspace.rotated.resize(original_dim_);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::quantize_data(const void *input, void *output,
                                   QuantizeWorkspace &workspace) const try {
  uint8_t *code = reinterpret_cast<uint8_t *>(output);
  const uint32_t elem_size = element_size();

  // For Cosine: normalize FIRST (codebook is trained in normalized space);
  // the original norm is stored after the PQ code for dequantize().
  auto &norm_vec_storage = workspace.normalized;
  float vec_norm = 0.0f;
  const void *vec = input;

  if (meta_.metric_name() == "Cosine") {
    norm_vec_storage.resize(original_dim_ * elem_size);
    std::memcpy(norm_vec_storage.data(), input, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        normalize(reinterpret_cast<ailego::Float16 *>(norm_vec_storage.data()),
                  &vec_norm);
        break;
      case DataType::kFp32:
        normalize(reinterpret_cast<float *>(norm_vec_storage.data()),
                  &vec_norm);
        break;
      default:
        break;
    }
    vec = norm_vec_storage.data();
  }

  // Zero-mean centering: subtract centroid before encoding.
  auto &centered_vec_storage = workspace.centered;
  if (use_zero_mean_) {
    centered_vec_storage.resize(original_dim_ * elem_size);
    std::memcpy(centered_vec_storage.data(), vec, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        subtract_center(
            reinterpret_cast<ailego::Float16 *>(centered_vec_storage.data()));
        break;
      case DataType::kFp32:
        subtract_center(reinterpret_cast<float *>(centered_vec_storage.data()));
        break;
      default:
        break;
    }
    vec = centered_vec_storage.data();
  }

  // OPQ: rotate last, mirroring train().
  vec = model_.opq.apply(vec, &workspace.rotated);

  // Encode with L2-only batch distance (search-metric independent),
  // fusing argmin into the distance loop.
  float dists[kNumCentroids];
  const uint8_t *vec_bytes = reinterpret_cast<const uint8_t *>(vec);

  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const void *sub_vec =
        vec_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size;
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];

    // Compute L2 distances from this sub-vector to all 256 centroids.
    l2_batch_fn_(const_cast<const void **>(centroid_ptrs.data()), sub_vec,
                 kNumCentroids, chunk_dim(m), dists, nullptr);

    // Argmin: find nearest centroid.  Seeding with +infinity skips NaN
    // distances from dead centroids; a dists[0] seed would pin them to 0
    // because (x < NaN) is always false.
    float best_dist = std::numeric_limits<float>::infinity();
    uint32_t best_idx = 0;
    for (uint32_t j = 0; j < kNumCentroids; ++j) {
      if (dists[j] < best_dist) {
        best_dist = dists[j];
        best_idx = j;
      }
    }
    code[m] = static_cast<uint8_t>(best_idx);
  }

  // Store norm after PQ code for Cosine dequantize support.
  // memcpy: num_chunk_ is arbitrary, so code + num_chunk_ carries no float
  // alignment guarantee (dequantize() reads it back the same way).
  if (meta_.metric_name() == "Cosine") {
    std::memcpy(code + num_chunk_, &vec_norm, sizeof(vec_norm));
  }
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

void PqInt8Quantizer::quantize_query(const void *input, void *output) const {
  float *lut = reinterpret_cast<float *>(output);
  const uint32_t elem_size = element_size();

  // For Cosine: normalize FIRST (Cosine uses an L2 LUT on normalized data),
  // consistent with train() / quantize_data().
  ModelVector<uint8_t> norm_query_storage(model_alloc<uint8_t>());
  const void *query = input;

  if (meta_.metric_name() == "Cosine") {
    norm_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(norm_query_storage.data(), input, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        normalize(
            reinterpret_cast<ailego::Float16 *>(norm_query_storage.data()));
        break;
      case DataType::kFp32:
        normalize(reinterpret_cast<float *>(norm_query_storage.data()));
        break;
      default:
        break;
    }
    query = norm_query_storage.data();
  }

  // Zero-mean centering: subtract centroid before LUT computation.
  ModelVector<uint8_t> centered_query_storage(model_alloc<uint8_t>());
  if (use_zero_mean_) {
    centered_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(centered_query_storage.data(), query,
                original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        subtract_center(
            reinterpret_cast<ailego::Float16 *>(centered_query_storage.data()));
        break;
      case DataType::kFp32:
        subtract_center(
            reinterpret_cast<float *>(centered_query_storage.data()));
        break;
      default:
        break;
    }
    query = centered_query_storage.data();
  }

  // OPQ: rotate last, exactly as quantize_data() does.
  ModelVector<float> rotated_query_storage(model_alloc<float>());
  query = model_.opq.apply(query, &rotated_query_storage);

  // LUT[m][j] = distance(q_m, c_m[j]) via the metric-aware batch_fn_.
  // L2/Cosine: ||q_m - c_m[j]||^2   IP: -dot(q_m, c_m[j]).
  // const_cast: see compute_dist_table for rationale.
  const uint8_t *query_bytes = reinterpret_cast<const uint8_t *>(query);
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
    const void *sub_query =
        query_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size;
    batch_fn_(const_cast<const void **>(centroid_ptrs.data()), sub_query,
              kNumCentroids, chunk_dim(m), lut + m * kNumCentroids, nullptr);
  }

  // Cosine: the LUT holds ||q_m - c_m[j]||^2 on L2-normalized vectors, and
  // ||q - c||^2 = 2 - 2*cos_sim = 2*(1 - cos_sim).  Scale by 0.5 so the ADC
  // sum yields cosine distance (1 - cos_sim) directly on every ADC path.
  if (meta_.metric_name() == "Cosine") {
    const size_t lut_size = static_cast<size_t>(num_chunk_) * kNumCentroids;
    for (size_t i = 0; i < lut_size; ++i) {
      lut[i] *= 0.5f;
    }
  }
}

bool PqInt8Quantizer::quantize_cosine_query(const void *input, void *output,
                                            bool include_norms,
                                            const float *centroid_norms) const {
  if (!input || !output || !supports_cosine_adc()) return false;
  const auto *bytes = static_cast<const uint8_t *>(input);
  auto *lut = static_cast<float *>(output);
  float squared_norm = 0.0f;
  for (uint32_t i = 0; i < original_dim_; ++i) {
    const float value =
        input_data_type_ == DataType::kFp16
            ? static_cast<float>(static_cast<const ailego::Float16 *>(input)[i])
            : static_cast<const float *>(input)[i];
    squared_norm += value * value;
  }
  const float inverse_norm =
      squared_norm > 0.0f ? 1.0f / std::sqrt(squared_norm) : 0.0f;
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    ip_batch_fn_(
        const_cast<const void **>(model_.centroid_ptrs_cache[m].data()),
        bytes + static_cast<size_t>(chunk_offsets_[m]) * element_size(),
        kNumCentroids, chunk_dim(m), lut + m * kNumCentroids, nullptr);
  }
  if (!include_norms) {
    for (size_t i = 0; i < static_cast<size_t>(num_chunk_) * kNumCentroids; ++i)
      lut[i] *= inverse_norm;
    return true;
  }
  // Standalone callers may not have a reader cache. Keep their scratch local
  // so concurrent queries never mutate the shared codebook.
  ModelVector<float> scratch(model_alloc<float>());
  if (!centroid_norms) {
    scratch = cosine_centroid_norms();
    centroid_norms = scratch.data();
  }
  // Expand backward in the caller's double-sized buffer.
  for (size_t i = static_cast<size_t>(num_chunk_) * kNumCentroids; i-- > 0;) {
    lut[2 * i] = lut[i] * inverse_norm;
    lut[2 * i + 1] = centroid_norms[i];
  }
  return true;
}

bool PqInt8Quantizer::cosine_inverse_norms(const uint8_t *codes, size_t count,
                                           size_t stride, float *output) const {
  if (!codes || !output || stride < num_chunk_) return false;
  const auto norms = cosine_centroid_norms();
  if (norms.empty()) return false;
  const void *batch[256];
  for (size_t first = 0; first < count; first += 256) {
    const size_t n = std::min<size_t>(256, count - first);
    for (size_t i = 0; i < n; ++i) batch[i] = codes + (first + i) * stride;
    batch_adc_fn_(batch, norms.data(), n, num_chunk_, output + first, nullptr);
    for (size_t i = 0; i < n; ++i) {
      float &v = output[first + i];
      v = v > 0.0f ? 1.0f / std::sqrt(v) : 0.0f;
    }
  }
  return true;
}

void PqInt8Quantizer::cosine_distance_batch(const void *const *codes,
                                            const void *query_lut, size_t count,
                                            float *distances) const {
  const auto *lut = static_cast<const float *>(query_lut);
  for (size_t i = 0; i < count; ++i) {
    const auto *code = static_cast<const uint8_t *>(codes[i]);
    float dot = 0.0f, norm = 0.0f;
#if defined(AILEGO_ARM64_NEON)
    float32x2_t a = vdup_n_f32(0), b = a, c = a, d = a;
    size_t m = 0;
    for (; m + 4 <= num_chunk_; m += 4) {
      a = vadd_f32(a,
                   vld1_f32(lut + 2 * ((m + 0) * kNumCentroids + code[m + 0])));
      b = vadd_f32(b,
                   vld1_f32(lut + 2 * ((m + 1) * kNumCentroids + code[m + 1])));
      c = vadd_f32(c,
                   vld1_f32(lut + 2 * ((m + 2) * kNumCentroids + code[m + 2])));
      d = vadd_f32(d,
                   vld1_f32(lut + 2 * ((m + 3) * kNumCentroids + code[m + 3])));
    }
    auto sum = vadd_f32(vadd_f32(a, c), vadd_f32(b, d));
    for (; m < num_chunk_; ++m)
      sum = vadd_f32(sum, vld1_f32(lut + 2 * (m * kNumCentroids + code[m])));
    dot = vget_lane_f32(sum, 0);
    norm = vget_lane_f32(sum, 1);
#else
    for (size_t m = 0; m < num_chunk_; ++m) {
      const auto *pair = lut + 2 * (m * kNumCentroids + code[m]);
      dot += pair[0];
      norm += pair[1];
    }
#endif
    distances[i] = norm > 0.0f ? 1.0f + dot / std::sqrt(norm) : 1.0f;
  }
}

float PqInt8Quantizer::calc_distance_dp_query(const void *dp,
                                              const void *query) const {
  // dp = pq_code (uint8_t[num_chunk])
  // query = LUT (float[num_chunk * 256])
  float d = 0.0f;
  adc_fn_(reinterpret_cast<const uint8_t *>(dp),
          reinterpret_cast<const float *>(query), num_chunk_, &d);
  // Cosine LUT is pre-scaled by 0.5 in quantize_query, so the ADC sum is
  // already the cosine distance -- no conversion needed here.
  return d;
}

void PqInt8Quantizer::calc_distance_dp_query_batch(const void *const *dp_list,
                                                   int dp_num,
                                                   const void *query,
                                                   float *dist_list) const {
  // ISA-dispatched batch4 ADC kernel (4-way ILP + SIMD gather).
  // const_cast: batch_adc_fn_ expects const void**; kernel is read-only.
  batch_adc_fn_(const_cast<const void **>(dp_list), query,
                static_cast<size_t>(dp_num), num_chunk_, dist_list, nullptr);
  // Cosine LUT is pre-scaled by 0.5 in quantize_query, so the batch ADC sums
  // are already cosine distances -- no conversion applied here.
}

float PqInt8Quantizer::calc_distance_dp_query_unquantized(
    const void *dp, const void *query) const {
  // Build LUT on the fly, then use ADC.
  ModelVector<float> lut(static_cast<size_t>(num_chunk_) * kNumCentroids, 0.0f,
                         model_alloc<float>());
  quantize_query(query, lut.data());
  float d = 0.0f;
  adc_fn_(reinterpret_cast<const uint8_t *>(dp), lut.data(), num_chunk_, &d);
  return d;
}

void PqInt8Quantizer::calc_distance_dp_query_batch_unquantized(
    const void *const *dp_list, int dp_num, const void *query,
    float *dist_list) const {
  ModelVector<float> lut(static_cast<size_t>(num_chunk_) * kNumCentroids, 0.0f,
                         model_alloc<float>());
  quantize_query(query, lut.data());
  // Use ISA-dispatched batch4 ADC kernel (4-way ILP + SIMD gather).
  // const_cast: see calc_distance_dp_query_batch for rationale.
  batch_adc_fn_(const_cast<const void **>(dp_list), lut.data(),
                static_cast<size_t>(dp_num), num_chunk_, dist_list, nullptr);
}

float PqInt8Quantizer::calc_distance_dp_dp(const void *dp1,
                                           const void *dp2) const {
  if (model_.dist_table.empty()) {
    const auto *a = static_cast<const uint8_t *>(dp1);
    const auto *b = static_cast<const uint8_t *>(dp2);
    float distance = 0.0f;
    for (uint32_t m = 0; m < num_chunk_; ++m) {
      const void *candidate = model_.centroid_ptrs_cache[m][b[m]];
      float part = 0.0f;
      batch_fn_(&candidate, model_.centroid_ptrs_cache[m][a[m]], 1,
                chunk_dim(m), &part, nullptr);
      distance += part;
    }
    return distance;
  }
  float d = 0.0f;
  sdc_fn_(reinterpret_cast<const uint8_t *>(dp1),
          reinterpret_cast<const uint8_t *>(dp2), model_.dist_table.data(),
          num_chunk_, &d);
  return d;
}

int PqInt8Quantizer::quantize(const void *query, const IndexQueryMeta &qmeta,
                              std::string *out, IndexQueryMeta *ometa) const
    try {
  // Validate unit_size against the input data type.
  size_t expected_unit = 0;
  switch (input_data_type_) {
    case DataType::kFp16:
      expected_unit = sizeof(ailego::Float16);
      break;
    case DataType::kFp32:
      expected_unit = sizeof(float);
      break;
    default:
      break;
  }
  if (qmeta.unit_size() != expected_unit) {
    return kErrUnsupported;
  }

  size_t lut_bytes = quantized_query_vector_length();
  out->resize(lut_bytes);
  quantize_query(query, &(*out)[0]);

  *ometa = qmeta;
  ometa->set_meta(IndexMeta::DataType::DT_FP32, original_dim_,
                  static_cast<uint32_t>(type_), 0);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::build_centroid_distance_table(const void *centroids,
                                                   size_t centroid_num,
                                                   std::string *table) const
    try {
  //! The three-term decomposition below is pure L2 algebra.  IVF forces the
  //! residual meta's metric to L2 on both the build and the restore side, so
  //! any other metric here means that contract was broken.
  if (meta_.metric_name() != "SquaredEuclidean") {
    return kErrUnsupported;
  }
  //! Refuse zero-mean: the shift applied here (term2) and in
  //! quantize_precomputed_query() (term3) cancels on merge, so the scan would
  //! rank against ||q - c_i - c_m[j]||^2 and drop the mean the codes carry.
  if (use_zero_mean_) {
    return kErrUnsupported;
  }
  if (centroids == nullptr || centroid_num == 0 || table == nullptr ||
      num_chunk_ == 0 || model_.centroids.empty() ||
      model_.centroid_ptrs_cache.size() != num_chunk_) {
    return kErrInvalidArgument;
  }

  const size_t row_floats = static_cast<size_t>(num_chunk_) * kNumCentroids;
  //! Mimic faiss precomputed_table_max_bytes: refuse oversized tables so
  //! the caller can fall back to the per-list path.
  const size_t kMaxTableBytes = 1ULL << 30;
  if (!row_floats ||
      centroid_num > kMaxTableBytes / sizeof(float) / row_floats) {
    return kErrUnsupported;
  }

  ModelVector<float> norms(row_floats, 0.0f, model_alloc<float>());
  compute_sub_centroid_norms(norms.data());
  table->resize(centroid_num * row_floats * sizeof(float));
  float *tab = reinterpret_cast<float *>(&(*table)[0]);
  const uint32_t elem_size = element_size();

  auto build_for_type = [&](auto *typed_dummy) {
    using T = std::remove_pointer_t<decltype(typed_dummy)>;
    ModelVector<T> buf(original_dim_, T{}, model_alloc<T>());
    ModelVector<float> rotated(model_alloc<float>());
    float dists[kNumCentroids];
    const T *src = reinterpret_cast<const T *>(centroids);
    for (size_t i = 0; i < centroid_num; ++i) {
      std::memcpy(buf.data(), src + i * original_dim_,
                  original_dim_ * sizeof(T));
      //! Rotation is orthogonal, so L2 decomposition holds in the rotated
      //! space.  OPQ is gated to fp32 in init(), hence the constexpr branch.
      if constexpr (std::is_same_v<T, float>) {
        if (model_.opq.enabled()) {
          rotated.resize(original_dim_);
          model_.opq.rotate(buf.data(), rotated.data());
          std::memcpy(buf.data(), rotated.data(),
                      original_dim_ * sizeof(float));
        }
      }
      const uint8_t *buf_bytes = reinterpret_cast<const uint8_t *>(buf.data());
      float *row = tab + i * row_floats;
      for (uint32_t m = 0; m < num_chunk_; ++m) {
        //! term2 = ||c_m[j]||^2 + 2<c_i^m, c_m[j]>.  The IP kernel returns
        //! the negated inner product, i.e. dists[j] = -<c_i^m, c_m[j]>.
        const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
        // const_cast: see compute_dist_table for rationale.
        ip_batch_fn_(
            const_cast<const void **>(centroid_ptrs.data()),
            buf_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size,
            kNumCentroids, chunk_dim(m), dists, nullptr);
        const float *rn = norms.data() + m * kNumCentroids;
        float *out_m = row + m * kNumCentroids;
        for (uint32_t j = 0; j < kNumCentroids; ++j) {
          out_m[j] = rn[j] - 2.0f * dists[j];
        }
      }
    }
  };

  switch (input_data_type_) {
    case DataType::kFp16:
      build_for_type(static_cast<ailego::Float16 *>(nullptr));
      break;
    case DataType::kFp32:
      build_for_type(static_cast<float *>(nullptr));
      break;
    default:
      return kErrUnsupported;
  }
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::quantize_precomputed_query(const void *query,
                                                const IndexQueryMeta &qmeta,
                                                std::string *out,
                                                IndexQueryMeta *ometa) const
    try {
  //! Same L2-only contract as build_centroid_distance_table().
  if (meta_.metric_name() != "SquaredEuclidean") {
    return kErrUnsupported;
  }
  //! Same zero-mean restriction as build_centroid_distance_table().
  if (use_zero_mean_) {
    return kErrUnsupported;
  }

  // Validate unit_size against the input data type (same as quantize()).
  size_t expected_unit = 0;
  switch (input_data_type_) {
    case DataType::kFp16:
      expected_unit = sizeof(ailego::Float16);
      break;
    case DataType::kFp32:
      expected_unit = sizeof(float);
      break;
    default:
      break;
  }
  if (query == nullptr || out == nullptr ||
      qmeta.unit_size() != expected_unit || model_.centroids.empty()) {
    return kErrInvalidArgument;
  }

  const uint32_t elem_size = element_size();

  //! Preprocessing mirrors quantize_query() so the query lands in the same
  //! space as the codebook: Cosine normalization only (inert on the residual
  //! path, whose metric is intrinsically L2); zero-mean is gated out above.
  ModelVector<uint8_t> norm_query_storage(model_alloc<uint8_t>());
  const void *prep = query;
  if (meta_.metric_name() == "Cosine") {
    norm_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(norm_query_storage.data(), query, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        normalize(
            reinterpret_cast<ailego::Float16 *>(norm_query_storage.data()));
        break;
      case DataType::kFp32:
        normalize(reinterpret_cast<float *>(norm_query_storage.data()));
        break;
      default:
        break;
    }
    prep = norm_query_storage.data();
  }

  ModelVector<uint8_t> centered_query_storage(model_alloc<uint8_t>());
  if (use_zero_mean_) {
    centered_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(centered_query_storage.data(), prep, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        subtract_center(
            reinterpret_cast<ailego::Float16 *>(centered_query_storage.data()));
        break;
      case DataType::kFp32:
        subtract_center(
            reinterpret_cast<float *>(centered_query_storage.data()));
        break;
      default:
        break;
    }
    prep = centered_query_storage.data();
  }

  //! Rotation closes the preprocessing chain here as well, keeping this path
  //! in lockstep with quantize_query().
  ModelVector<float> rotated_query_storage(model_alloc<float>());
  prep = model_.opq.apply(prep, &rotated_query_storage);

  //! term3 LUT: -2<q^m, c_m[j]>.  The IP kernel returns the negated inner
  //! product, i.e. dists[j] = -<q^m, c_m[j]>, so LUT = 2 * dists.  The
  //! merged LUT keeps the plain float[num_chunk * 256] layout consumed by
  //! calc_distance_dp_query_batch().
  out->resize(quantized_query_vector_length());
  float *lut = reinterpret_cast<float *>(&(*out)[0]);
  const uint8_t *prep_bytes = reinterpret_cast<const uint8_t *>(prep);
  float dists[kNumCentroids];
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const uint8_t *sub =
        prep_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size;
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
    // const_cast: see compute_dist_table for rationale.
    ip_batch_fn_(const_cast<const void **>(centroid_ptrs.data()), sub,
                 kNumCentroids, chunk_dim(m), dists, nullptr);
    float *lut_m = lut + m * kNumCentroids;
    for (uint32_t j = 0; j < kNumCentroids; ++j) {
      lut_m[j] = 2.0f * dists[j];
    }
  }

  *ometa = qmeta;
  ometa->set_meta(IndexMeta::DataType::DT_FP32, original_dim_,
                  static_cast<uint32_t>(type_), 0);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::merge_query_distance_table(
    const void *query_table, const std::string &centroid_table,
    size_t centroid_id, std::string *out) const {
  const size_t row_bytes = quantized_query_vector_length();
  if (query_table == nullptr || out == nullptr || num_chunk_ == 0 ||
      centroid_table.size() < (centroid_id + 1) * row_bytes) {
    return kErrInvalidArgument;
  }

  out->resize(row_bytes);
  const float *qtab = reinterpret_cast<const float *>(query_table);
  const float *ctab = reinterpret_cast<const float *>(centroid_table.data()) +
                      centroid_id * (row_bytes / sizeof(float));
  float *merged = reinterpret_cast<float *>(&(*out)[0]);
  const size_t floats = row_bytes / sizeof(float);
  //! term2 + term3: element-wise sum; term1 is added back by the caller.
  for (size_t i = 0; i < floats; ++i) {
    merged[i] = qtab[i] + ctab[i];
  }
  return 0;
}

int PqInt8Quantizer::prepare_decode_workspace(
    QuantizeWorkspace &workspace) const try {
  workspace.set_budgeted(budget_memory_);
  if (model_.opq.enabled()) workspace.rotated.resize(original_dim_);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::dequantize(const void *in, const IndexQueryMeta &qmeta,
                                std::string *out) const {
  QuantizeWorkspace workspace;
  workspace.set_budgeted(budget_memory_);
  return dequantize(in, qmeta, out, workspace);
}

int PqInt8Quantizer::dequantize(const void *in, const IndexQueryMeta &qmeta,
                                std::string *out,
                                QuantizeWorkspace &workspace) const try {
  (void)qmeta;
  const uint8_t *code = reinterpret_cast<const uint8_t *>(in);
  size_t byte_size = static_cast<size_t>(original_dim_) * sizeof(float);
  out->resize(byte_size);
  float *result = reinterpret_cast<float *>(&(*out)[0]);

  // Reconstruct by concatenating the selected centroids per chunk,
  // converting from the original data type to float.
  const size_t k = kNumCentroids;
  const uint32_t elem_size = element_size();

  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const size_t d = chunk_dim(m);
    const size_t offset = chunk_offsets_[m];
    const uint8_t *centroids_m =
        model_.centroids.data() + offset * k * elem_size;
    const uint8_t *centroid =
        centroids_m + static_cast<size_t>(code[m]) * d * elem_size;

    switch (input_data_type_) {
      case DataType::kFp16: {
        const ailego::Float16 *src =
            reinterpret_cast<const ailego::Float16 *>(centroid);
        for (size_t j = 0; j < d; ++j) {
          result[offset + j] = static_cast<float>(src[j]);
        }
        break;
      }
      case DataType::kFp32:
        std::memcpy(result + offset, centroid, d * sizeof(float));
        break;
      default:
        break;
    }
  }

  // Undo the rotation first: codes live in the rotated space.
  if (model_.opq.enabled()) {
    workspace.rotated.resize(original_dim_);
    std::memcpy(workspace.rotated.data(), result,
                static_cast<size_t>(original_dim_) * sizeof(float));
    model_.opq.rotate_inverse(workspace.rotated.data(), result);
  }

  // Undo zero-mean centering: add the centroid back FIRST (centering was
  // applied in the original-type space during encode).
  if (use_zero_mean_) {
    for (uint32_t j = 0; j < original_dim_; ++j) {
      result[j] += model_.centroid[j];
    }
  }

  // For Cosine: rescale the un-centered unit-space vector back to the
  // original magnitude using the stored norm.
  if (meta_.metric_name() == "Cosine") {
    float norm = 0.0f;
    std::memcpy(&norm, code + num_chunk_, sizeof(float));
    for (uint32_t j = 0; j < original_dim_; ++j) {
      result[j] *= norm;
    }
  }
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

DistanceImpl PqInt8Quantizer::distance(const void *query,
                                       const IndexQueryMeta &qmeta) const {
  (void)qmeta;

  // ADC: CodebookAsymmetricDistanceFunc matches DistanceFunc directly (no
  // lambda needed).
  DistanceFunc adc_func = adc_fn_;

  // Batch ADC: ISA-dispatched batch4 kernel, no lambda needed.
  BatchDistanceFunc batch_func = batch_adc_fn_;

  // The query is already quantized (LUT) by the caller; copy it directly.
  size_t lut_bytes = quantized_query_vector_length();
  std::string lut_storage(static_cast<const char *>(query), lut_bytes);

  return DistanceImpl(std::move(adc_func), std::move(batch_func),
                      std::move(lut_storage), static_cast<size_t>(num_chunk_));
}

DistanceImpl PqInt8Quantizer::distance_borrowed(
    const void *query, const IndexQueryMeta &qmeta) const {
  (void)qmeta;
  return DistanceImpl::Borrowed(adc_fn_, batch_adc_fn_, query,
                                static_cast<size_t>(num_chunk_));
}

DistanceImpl PqInt8Quantizer::sym_distance(const void *query,
                                           const IndexQueryMeta &qmeta) const {
  (void)qmeta;

  if (model_.dist_table.empty()) {
    DistanceFunc direct = [this](const void *a, const void *b, size_t,
                                 float *out) {
      *out = calc_distance_dp_dp(a, b);
    };
    return DistanceImpl(std::move(direct),
                        std::string(static_cast<const char *>(query),
                                    quantized_datapoint_vector_length()),
                        static_cast<size_t>(num_chunk_));
  }

  // SDC kernel needs a lambda: 5 parameters (extra dist_table pointer)
  // vs DistanceFunc's 4.
  auto sdc = sdc_fn_;
  const void *dt = model_.dist_table.data();
  DistanceFunc sdc_func = [sdc, dt](const void *a, const void *b, size_t dim,
                                    float *out) { sdc(a, b, dt, dim, out); };

  // The query is a PQ code (uint8_t[num_chunk]), NOT a LUT: SDC compares two
  // PQ codes via the centroid-to-centroid dist_table_.
  size_t code_bytes = quantized_datapoint_vector_length();
  std::string code_storage(static_cast<const char *>(query), code_bytes);

  BatchDistanceFunc batch_func;
  if (batch_sdc_fn_) {
    batch_func = [batch_sdc = batch_sdc_fn_, dt](
                     const void *const *vectors, const void *query_code,
                     size_t count, size_t chunks, float *out,
                     const void *const *) {
      batch_sdc(vectors, query_code, dt, count, chunks, out);
    };
  }
  return DistanceImpl(std::move(sdc_func), std::move(batch_func),
                      std::move(code_storage), static_cast<size_t>(num_chunk_));
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------
int PqInt8Quantizer::serialize(std::string *out) const {
  if (!out || !initialized_) return kErrUnsupported;
  return SerializeString(
      serialized_size(),
      [this](const auto &sink) { return serialize_to(sink); }, out,
      budget_memory_);
}

size_t PqInt8Quantizer::serialized_size() const {
  if (!initialized_) return 0;
  return sizeof(QuantizerSerHeader) + sizeof(PqInt8SerPayload) +
         model_.centroids.size() +
         (use_zero_mean_ ? model_.centroid.size() * sizeof(float) : 0) +
         model_.opq.serialized_size();
}

int PqInt8Quantizer::serialize_to(const SerializationSink &sink) const {
  if (!sink || !initialized_) return kErrUnsupported;
  QuantizerSerHeader hdr{};
  hdr.magic = kQuantizerMagic;
  hdr.version = original_dim_ % num_chunk_ == 0 ? kQuantizerSerVersion
                                                : kPqInt8NonUniformSerVersion;
  hdr.quant_type = static_cast<uint16_t>(QuantizeType::kPQ);
  hdr.dim = original_dim_;
  hdr.metric = static_cast<uint32_t>(metric_from_name(meta_.metric_name()));
  hdr.data_type = static_cast<uint16_t>(DataType::kInt8);

  PqInt8SerPayload payload{};
  payload.original_dim = original_dim_;
  payload.num_chunk = num_chunk_;
  payload.chunk_dim = original_dim_ / num_chunk_;
  payload.num_centroids = kNumCentroids;
  payload.use_zero_mean = use_zero_mean_ ? 1 : 0;
  payload.input_data_type = static_cast<uint8_t>(input_data_type_);
  payload.rotate_type = model_.opq.rotate_type();

  const size_t centroids_bytes = model_.centroids.size();
  const size_t centroid_bytes =
      use_zero_mean_ ? model_.centroid.size() * sizeof(float) : 0;
  const uint64_t payload_bytes = uint64_t{sizeof(payload)} + centroids_bytes +
                                 centroid_bytes + model_.opq.serialized_size();
  if (payload_bytes > std::numeric_limits<uint32_t>::max())
    return kErrUnsupported;
  hdr.payload_size = static_cast<uint32_t>(payload_bytes);
  int ret = sink(&hdr, sizeof(hdr));
  if (ret == 0) ret = sink(&payload, sizeof(payload));
  if (ret == 0)
    ret = WriteSerialized(sink, model_.centroids.data(), centroids_bytes);
  if (ret == 0 && centroid_bytes)
    ret = WriteSerialized(sink, model_.centroid.data(), centroid_bytes);
  if (ret == 0) ret = model_.opq.serialize_to(sink);
  return ret;
}

int PqInt8Quantizer::deserialize(std::string &in) {
  return deserialize(in.data(), in.size());
}

//! Contract: init(meta) must run before deserialize(), enforced via
//! initialized_.  The metric policy (batch_fn_, extra_meta_size_) is taken from
//! meta_ and is intentionally NOT restored from hdr.metric: load paths (e.g.
//! IVFResidualCodec) own the metric via the persisted IndexMeta and may even
//! rewrite it before init().
int PqInt8Quantizer::deserialize(const void *data, size_t len) try {
  if (!initialized_ || data == nullptr) return kErrUnsupported;
  if (len < sizeof(QuantizerSerHeader) + sizeof(PqInt8SerPayload)) {
    return kErrUnsupported;
  }

  const char *ptr = reinterpret_cast<const char *>(data);
  QuantizerSerHeader hdr;
  std::memcpy(&hdr, ptr, sizeof(hdr));
  ptr += sizeof(hdr);

  if (hdr.magic != kQuantizerMagic) return kErrUnsupported;
  if (hdr.version != kQuantizerSerVersion &&
      hdr.version != kPqInt8NonUniformSerVersion) {
    return kErrUnsupported;
  }
  if (hdr.quant_type != static_cast<uint16_t>(QuantizeType::kPQ)) {
    return kErrUnsupported;
  }
  // Accept data_type == 0 for backward compat with indices serialized before
  // the field was populated (zero-initialized default → treat as kInt8).
  // Note: DataType::kInt4 also equals 0, so a raw kInt4 stamp is
  // indistinguishable from legacy; foreign PQ layouts must stamp a non-zero
  // data_type (see QuantizerSerHeader in quantizer.h).
  if (hdr.data_type != static_cast<uint16_t>(DataType::kInt8) &&
      hdr.data_type != 0) {
    return kErrUnsupported;
  }
  // The codebook is only decodable under the metric it was trained in.
  if (hdr.metric !=
      static_cast<uint32_t>(metric_from_name(meta_.metric_name()))) {
    return kErrUnsupported;
  }

  PqInt8SerPayload payload;
  std::memcpy(&payload, ptr, sizeof(payload));
  ptr += sizeof(payload);

  // Validate geometry before division, allocation or publishing any new state.
  // A v1 payload must remain uniform: treating a damaged v1 codebook as v2
  // would change the meaning of every code after the first enlarged chunk.
  if (payload.original_dim == 0 || payload.num_chunk == 0 ||
      payload.num_chunk > payload.original_dim ||
      hdr.dim != payload.original_dim ||
      payload.chunk_dim != payload.original_dim / payload.num_chunk ||
      payload.num_centroids != kNumCentroids || payload.use_zero_mean > 1 ||
      (hdr.version == kQuantizerSerVersion &&
       payload.original_dim % payload.num_chunk != 0)) {
    return kErrUnsupported;
  }

  // Restore input data type.  Old payloads have input_data_type == 0
  // (was reserved), which maps to kInt4 -- treat as kFp32 for compat.
  DataType restored_data_type;
  if (payload.input_data_type == 0 ||
      payload.input_data_type == static_cast<uint8_t>(DataType::kInt4) ||
      payload.input_data_type == static_cast<uint8_t>(DataType::kInt8)) {
    restored_data_type = DataType::kFp32;
  } else {
    restored_data_type = static_cast<DataType>(payload.input_data_type);
  }
  if (restored_data_type != DataType::kFp16 &&
      restored_data_type != DataType::kFp32) {
    return kErrUnsupported;
  }

  uint64_t preprocessor_bytes = 0;
  if (payload.rotate_type != 0) {
    if (payload.rotate_type != static_cast<uint8_t>(RotateType::kOpq) ||
        restored_data_type != DataType::kFp32 ||
        payload.original_dim >
            static_cast<uint32_t>(std::numeric_limits<int>::max())) {
      return kErrUnsupported;
    }
    preprocessor_bytes =
        sizeof(RotatorSerHeader) +
        uint64_t{payload.original_dim} * payload.original_dim * sizeof(float);
    if (preprocessor_bytes > std::numeric_limits<uint32_t>::max()) {
      return kErrUnsupported;
    }
  }

  // All chunk widths sum to original_dim, including when chunks are unequal.
  // Check sizes in 64 bits before narrowing to size_t on 32-bit platforms.
  const size_t unit = restored_data_type == DataType::kFp16
                          ? sizeof(ailego::Float16)
                          : sizeof(float);
  const uint64_t centroids_bytes64 =
      uint64_t{payload.original_dim} * kNumCentroids * unit;
  const uint64_t centroid_bytes64 =
      payload.use_zero_mean ? uint64_t{payload.original_dim} * sizeof(float)
                            : 0;
  const uint64_t payload_bytes = sizeof(payload) + centroids_bytes64 +
                                 centroid_bytes64 + preprocessor_bytes;
  if (hdr.payload_size != payload_bytes ||
      len - sizeof(QuantizerSerHeader) < payload_bytes) {
    return kErrUnsupported;
  }
  const size_t centroids_bytes = static_cast<size_t>(centroids_bytes64);
  const size_t centroid_bytes = static_cast<size_t>(centroid_bytes64);

  initialized_ = false;
  auto rollback = ailego::ScopeGuard::Make([&] {
    if (!initialized_) {
      ModelVector<uint32_t>(model_alloc<uint32_t>()).swap(chunk_offsets_);
      ModelState empty(budget_memory_);
      empty.opq.set_budget_memory(budget_memory_);
      model_.swap(empty);
    }
  });
  // A new layout can move the codebook or change the chunk boundaries.
  model_.centroid_ptrs_cache.clear();
  original_dim_ = payload.original_dim;
  num_chunk_ = payload.num_chunk;
  input_data_type_ = restored_data_type;
  setup_chunk_offsets();
  model_.centroids.resize(centroids_bytes);
  std::memcpy(model_.centroids.data(), ptr, centroids_bytes);
  ptr += centroids_bytes;

  // Restore zero-mean centroid if centering was enabled.
  use_zero_mean_ = payload.use_zero_mean != 0;
  if (use_zero_mean_) {
    model_.centroid.resize(original_dim_);
    std::memcpy(model_.centroid.data(), ptr, centroid_bytes);
    ptr += centroid_bytes;
  } else {
    ModelVector<float>(model_alloc<float>()).swap(model_.centroid);
  }
  int opq_ret = model_.opq.deserialize(payload.rotate_type, original_dim_, ptr,
                                       static_cast<size_t>(preprocessor_bytes));
  if (opq_ret != 0) return opq_ret;
  // ADC uses a query LUT. Only rebuild SDC on eligible writable opens.
  ModelVector<float>(model_alloc<float>()).swap(model_.dist_table);

  // Re-dispatch kernels and batch distance functions.
  if (setup_functions() != 0) {
    return kErrUnsupported;
  }

  // Set output meta: the quantized representation is INT8 codes with
  // num_chunk_ bytes (+ extra_meta_size_ for Cosine norm storage).
  meta_.set_meta(IndexMeta::DataType::DT_INT8, num_chunk_);
  meta_.set_extra_meta_size(extra_meta_size_);

  // Pre-build centroid pointer cache for fast encode/search.
  build_centroid_ptrs_cache();

  model_.has_model = true;
  initialized_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int PqInt8Quantizer::import_codebook(const void *data, size_t len) try {
  // init() owns the geometry, so the codebook size is fully determined; a
  // mismatch means the caller repacked against a different layout.
  if (!initialized_ || data == nullptr) return kErrUnsupported;
  if (len != model_.centroids.size()) return kErrUnsupported;

  // Replacing values in place does not move centroids_.data(); only allocate
  // the pointer cache when not yet built, before mutating any centroid bytes.
  if (model_.centroid_ptrs_cache.empty()) {
    CentroidPtrCache next_cache(model_alloc<ModelVector<const void *>>());
    build_centroid_ptrs_cache(model_.centroids.data(), budget_memory_,
                              &next_cache);
    std::memcpy(model_.centroids.data(), data, len);
    ModelVector<float>(model_alloc<float>()).swap(model_.dist_table);
    model_.centroid_ptrs_cache.swap(next_cache);
  } else {
    std::memcpy(model_.centroids.data(), data, len);
    ModelVector<float>(model_alloc<float>()).swap(model_.dist_table);
  }
  model_.has_model = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

INDEX_FACTORY_REGISTER_QUANTIZER(PqInt8Quantizer);

// ---------------------------------------------------------------------------
// Template helper implementations (type-dispatched at call sites)
// ---------------------------------------------------------------------------

template <typename T>
void PqInt8Quantizer::normalize(T *data, size_t num) const {
  for (size_t i = 0; i < num; ++i) {
    float norm = 0.0f;
    turbo::Normalizer<T>::L2(data + i * original_dim_, original_dim_, &norm);
  }
}

template <typename T>
void PqInt8Quantizer::compute_and_subtract_center(
    T *data, size_t num, ModelVector<float> *center_out) const {
  center_out->assign(original_dim_, 0.0f);
  for (size_t i = 0; i < num; ++i) {
    const T *v = data + i * original_dim_;
    for (uint32_t d = 0; d < original_dim_; ++d) {
      (*center_out)[d] += static_cast<float>(v[d]);
    }
  }
  for (uint32_t d = 0; d < original_dim_; ++d) {
    (*center_out)[d] /= static_cast<float>(num);
  }
  for (size_t i = 0; i < num; ++i) {
    T *v = data + i * original_dim_;
    for (uint32_t d = 0; d < original_dim_; ++d) {
      v[d] -= (*center_out)[d];
    }
  }
}

template <typename T>
void PqInt8Quantizer::normalize(T *vec, float *norm_out) const {
  float norm = 0.0f;
  turbo::Normalizer<T>::L2(vec, original_dim_, &norm);
  if (norm_out) {
    *norm_out = norm;
  }
}

template <typename T>
void PqInt8Quantizer::subtract_center(T *vec) const {
  for (uint32_t d = 0; d < original_dim_; ++d) {
    vec[d] -= model_.centroid[d];
  }
}

}  // namespace turbo
}  // namespace zvec
