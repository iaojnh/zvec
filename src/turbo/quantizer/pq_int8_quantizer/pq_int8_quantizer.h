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

#include <atomic>
#include <cstdint>
#include <limits>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_meta.h>
// Rooted at src/ so this header stays includable from core (ivf_entity).
#include <turbo/quantizer/common/pq_quantizer/pq_opq.h>
#include <turbo/quantizer/common/pq_quantizer/precompute_table_quantizer.h>
#include <turbo/quantizer/quantizer.h>

namespace zvec {
namespace turbo {

using namespace zvec::core;

//! Product Quantizer with 8-bit sub-codes (num_bits=8, 256 centroids).
//!
//! Datapoints are encoded as uint8_t[num_chunk] codes.
//! Queries are encoded as a float LUT of size [num_chunk * 256]
//! via quantize_query().  Distance between a PQ code and a
//! query uses ADC (LUT look-up); distance between two PQ codes uses
//! SDC (centroid-to-centroid distance table).
class PqInt8Quantizer : public Quantizer, public PrecomputeTableQuantizer {
 public:
  PqInt8Quantizer() : Quantizer(QuantizeType::kPQ) {}

  ~PqInt8Quantizer() override = default;

  int init(const IndexMeta &meta, const ailego::Params &params) override;

  int set_budget_memory(bool enabled) override;

  const IndexMeta &meta() const override {
    return meta_;
  }

  DataType input_data_type() const override {
    return input_data_type_;
  }

  QuantizeType type() const override {
    return type_;
  }

  int dim() const override {
    return static_cast<int>(original_dim_);
  }

  bool require_train() const override {
    return true;
  }

  int train(IndexHolder::Pointer holder) override {
    return train(std::move(holder), static_cast<int>(thread_count_));
  }

  int train(IndexHolder::Pointer holder, int thread_count) override {
    return train_impl(std::move(holder), use_sdc_table(), thread_count);
  }

  int train_for_encoding(IndexHolder::Pointer holder,
                         int thread_count) override {
    return train_impl(std::move(holder), /*precompute_sdc=*/false,
                      thread_count);
  }

  // A writable reopen can restore the codebook without a training session.
  int prepare_build() override {
    return use_sdc_table() && model_.dist_table.empty() ? compute_dist_table()
                                                        : 0;
  }

  size_t quantized_datapoint_vector_length() const override {
    return num_chunk_ + extra_meta_size_;
  }

  size_t quantized_query_vector_length() const override {
    return static_cast<size_t>(num_chunk_) * kNumCentroids * sizeof(float);
  }

  void quantize_data(const void *input, void *output) const override;

  int prepare_encode_workspace(QuantizeWorkspace &workspace) const override;
  int prepare_decode_workspace(QuantizeWorkspace &workspace) const override;
  int quantize_data(const void *input, void *output,
                    QuantizeWorkspace &workspace) const override;

  void quantize_query(const void *input, void *output) const override;

  // Optional cosine ADC for uncentered/unrotated codebooks. Its query LUT
  // uses two floats per centroid: negative dot/query norm and squared norm.
  // It does not change the regular metric, codes, or serialization format.
  // A cosine reader can reuse these norms for the lifetime of its codebook.
  ailego::ConditionalBudgetedVector<float> cosine_centroid_norms() const;
  uint64_t cosine_centroid_norm_computations() const noexcept {
    return cosine_centroid_norm_computations_.load(std::memory_order_relaxed);
  }
  bool quantize_cosine_query(const void *input, void *output,
                             bool include_norms = true,
                             const float *centroid_norms = nullptr) const;
  bool cosine_inverse_norms(const uint8_t *codes, size_t count, size_t stride,
                            float *output) const;
  void cosine_distance_batch(const void *const *codes, const void *query_lut,
                             size_t count, float *distances) const;

  float calc_distance_dp_query(const void *dp,
                               const void *query) const override;

  void calc_distance_dp_query_batch(const void *const *dp_list, int dp_num,
                                    const void *query,
                                    float *dist_list) const override;

  float calc_distance_dp_query_unquantized(const void *dp,
                                           const void *query) const override;

  void calc_distance_dp_query_batch_unquantized(
      const void *const *dp_list, int dp_num, const void *query,
      float *dist_list) const override;

  float calc_distance_dp_dp(const void *dp1, const void *dp2) const override;

  int quantize(const void *query, const IndexQueryMeta &qmeta, std::string *out,
               IndexQueryMeta *ometa) const override;

  //! Precomputed residual distance table support (see
  //! PrecomputeTableQuantizer).
  int build_centroid_distance_table(const void *centroids, size_t centroid_num,
                                    std::string *table) const override;

  int quantize_precomputed_query(const void *query, const IndexQueryMeta &qmeta,
                                 std::string *out,
                                 IndexQueryMeta *ometa) const override;

  int merge_query_distance_table(const void *query_table,
                                 const std::string &centroid_table,
                                 size_t centroid_id,
                                 std::string *out) const override;

  int dequantize(const void *in, const IndexQueryMeta &qmeta,
                 std::string *out) const override;
  int dequantize(const void *in, const IndexQueryMeta &qmeta, std::string *out,
                 QuantizeWorkspace &workspace) const override;

  DistanceImpl distance(const void *query,
                        const IndexQueryMeta &qmeta) const override;
  DistanceImpl distance_borrowed(const void *query,
                                 const IndexQueryMeta &qmeta) const override;

  DistanceImpl sym_distance(const void *query,
                            const IndexQueryMeta &qmeta) const;

  // IP kernels return a negated dot product for nearest-distance search.
  void normalize_score(float *score) const override {
    *score = -(*score);
  }

  void denormalize_score(float *score) const override {
    *score = -(*score);
  }

  bool support_score_normalization() const override {
    return meta_.metric_name() == "InnerProduct";
  }

  int serialize(std::string *out) const override;
  size_t serialized_size() const override;
  int serialize_to(const SerializationSink &sink) const override;

  int deserialize(std::string &in) override;

  int deserialize(const void *data, size_t len) override;

  //! Adopt an externally built codebook: `len` bytes laid out as
  //! consecutive [256][chunk_dim(m)] blocks in the input data type. The first
  //! original_dim % num_chunk chunks have one extra dimension.
  int import_codebook(const void *data, size_t len) override;

 private:
  // Test access must preserve member access levels: MSVC encodes them in
  // out-of-line member symbols.
  friend class PqInt8QuantizerTestAccess;

  template <typename T>
  using ModelVector = ailego::ConditionalBudgetedVector<T>;
  using CentroidPtrCache = ModelVector<ModelVector<const void *>>;

  struct ModelState {
    explicit ModelState(bool budgeted = false)
        : centroids(ailego::ConditionalBudgetedAllocator<uint8_t>(budgeted)),
          centroid(ailego::ConditionalBudgetedAllocator<float>(budgeted)),
          dist_table(ailego::ConditionalBudgetedAllocator<float>(budgeted)),
          centroid_ptrs_cache(
              ailego::ConditionalBudgetedAllocator<ModelVector<const void *>>(
                  budgeted)) {}

    void swap(ModelState &other) noexcept {
      centroids.swap(other.centroids);
      centroid.swap(other.centroid);
      dist_table.swap(other.dist_table);
      centroid_ptrs_cache.swap(other.centroid_ptrs_cache);
      opq.swap(other.opq);
      std::swap(has_model, other.has_model);
    }

    //! Centroids stored as raw bytes in the original data type:
    //! consecutive [kNumCentroids][chunk_dim(m)] blocks, totaling
    //! kNumCentroids * original_dim_ * sizeof(T) bytes.
    //! T = float for kFp32, ailego::Float16 for kFp16.
    ModelVector<uint8_t> centroids;

    //! Global centroid (per-dimension mean) for zero-mean centering.
    //! Size: original_dim_ floats.  Only populated when use_zero_mean_ = true.
    ModelVector<float> centroid;

    //! Centroid-to-centroid distance table for SDC:
    //! [num_chunk * kNumCentroids * kNumCentroids]
    ModelVector<float> dist_table;

    //! Pre-built centroid pointer arrays for each chunk.
    //! Layout: centroid_ptrs_cache[sub_idx][centroid_idx] -> centroid.
    CentroidPtrCache centroid_ptrs_cache;

    //! Shared OPQ training, rotation and persistence.
    PqOpq opq;

    //! True once a valid codebook has been trained, deserialized, or imported.
    bool has_model{false};
  };

  template <typename T>
  ailego::ConditionalBudgetedAllocator<T> model_alloc(bool budgeted) const {
    return ailego::ConditionalBudgetedAllocator<T>(budgeted);
  }

  template <typename T>
  ailego::ConditionalBudgetedAllocator<T> model_alloc() const {
    return model_alloc<T>(budget_memory_);
  }

  //! Match legacy DiskAnn chunking: distribute the remainder to leading chunks.
  //! original_dim_ and num_chunk_ must satisfy 1 <= num_chunk_ <=
  //! original_dim_.
  void setup_chunk_offsets();

  size_t chunk_dim(size_t m) const {
    return chunk_offsets_[m + 1] - chunk_offsets_[m];
  }

  //! Train a single chunk (KMeans, k=256) on the sub-vectors.
  //! Templated on the data type T (float or ailego::Float16) so that
  //! NumericalKmeans<T> operates natively in the input precision.
  //! sub_idx selects which chunk to train, max_iters caps the Lloyd
  //! iterations (the OPQ loop trains with a smaller cap per round).
  template <typename T>
  void train_chunk(const T *data, size_t num, size_t stride, size_t sub_idx,
                   uint32_t max_iters, const void *const *rows,
                   bool budget_workspace, uint8_t *centroids_out);

  //! Train every chunk of \p data in parallel (one KMeans per chunk).
  //! This is OPQ step 2: fix the rotation matrix, train the codebook.
  void train_all_chunks(const void *data, size_t num, size_t stride,
                        uint32_t max_iters, uint32_t workers,
                        bool budget_workspace,
                        ModelVector<uint8_t> *centroids_out,
                        const void *const *rows = nullptr);

  template <class T>
  int train_buffered(const IndexHolder::Pointer &holder, size_t num,
                     uint32_t workers, ScratchStorageFactory factory,
                     ModelState *candidate);

  //! Encode \p rotated with the given codebook pointers and write the
  //! reconstruction back into \p x_hat (num * original_dim floats, rotated
  //! space).  Returns the mean squared reconstruction error per vector.
  float encode_reconstruct_batch(const float *rotated, size_t num, float *x_hat,
                                 const CentroidPtrCache &centroid_ptrs) const;

  //! L2-normalize a batch of vectors in-place (train-time use).
  template <typename T>
  void normalize(T *data, size_t num) const;

  //! Compute the per-dimension mean (accumulated in float to avoid FP16
  //! overflow) and subtract it from all training vectors in-place.
  template <typename T>
  void compute_and_subtract_center(T *data, size_t num,
                                   ModelVector<float> *center_out) const;

  //! L2-normalize a single vector in-place; optionally writes the norm out.
  template <typename T>
  void normalize(T *vec, float *norm_out = nullptr) const;

  //! Subtract the pre-computed centroid from a single vector.
  template <typename T>
  void subtract_center(T *vec) const;

  int train_impl(IndexHolder::Pointer holder, bool precompute_sdc,
                 int thread_count);

  // Buffer Pool targets score centroid pairs directly even after falling
  // back to in-memory training or restoring a serialized codebook.
  bool use_sdc_table() const {
    return precompute_sdc_ && !budget_memory_ && !buffered_training_;
  }

  //! Compute the centroid-to-centroid distance table for SDC.
  int compute_dist_table();
  int compute_dist_table(const CentroidPtrCache &centroid_ptrs,
                         ModelVector<float> *out) const;

  //! Compute the squared norms of all sub-centroids ([num_chunk * 256]).
  void compute_sub_centroid_norms(float *norms) const;

  bool supports_cosine_adc() const {
    return initialized_ && num_chunk_ && !use_zero_mean_ &&
           !model_.opq.enabled() &&
           model_.centroid_ptrs_cache.size() == num_chunk_;
  }

  //! Build centroid_ptrs_cache from current centroids.
  //! Called after train() and deserialize() when centroids are available.
  void build_centroid_ptrs_cache();
  void build_centroid_ptrs_cache(const uint8_t *base, bool budgeted,
                                 CentroidPtrCache *out) const;

  //! Re-dispatch kernels and batch distance functions (init/deserialize).
  //! Yields kErrUnsupported if any of them is unavailable for the configured
  //! metric / data type.  Sets extra_meta_size_ but leaves pushing it into
  //! meta_ to the caller.
  int setup_functions();

  //! Byte size of one element in the original data type.
  uint32_t element_size() const {
    return (input_data_type_ == DataType::kFp16)
               ? static_cast<uint32_t>(sizeof(ailego::Float16))
               : static_cast<uint32_t>(sizeof(float));
  }

  static constexpr uint32_t kNumCentroids = 256;
  static constexpr uint32_t kMaxKmeansIters = 25;
  static constexpr size_t kMaxTrainVectors = 65536;
  static constexpr uint32_t kExtraMetaSizeCosine = sizeof(float);

  //! Actual input data type (kFp32 or kFp16).
  DataType input_data_type_{DataType::kFp32};

  //! Thread count for KMeans training (0 = hardware_concurrency).
  //! Read from params in init(), aligned with multi_chunk_cluster.
  uint32_t thread_count_{0};

  //! KMC2 Markov chain length (aligned with multi_chunk_cluster default 32).
  uint32_t markov_chain_length_{32};

  //! Cost-based convergence threshold (aligned with multi_chunk_cluster).
  double epsilon_{std::numeric_limits<float>::epsilon()};

  //! Whether to apply zero-mean centering before training/encoding.
  //! When enabled, the per-dimension mean of training data is subtracted
  //! from all vectors (train, encode, query) and added back on dequantize.
  bool use_zero_mean_{false};

  //! Encoding-only builders can skip the SDC table. The default preserves
  //! symmetric PQ distance support for other build-time consumers.
  bool precompute_sdc_{true};

  //! Set by a successful init().  deserialize() requires it: the metric policy
  //! comes from meta_, and a default-constructed IndexMeta silently reports
  //! "SquaredEuclidean", so its value cannot tell initialized from fresh.
  bool initialized_{false};

  IndexMeta meta_{};
  uint32_t original_dim_{0};
  uint32_t num_chunk_{0};
  ModelVector<uint32_t> chunk_offsets_{model_alloc<uint32_t>(false)};

  ModelState model_{false};
  mutable std::atomic<uint64_t> cosine_centroid_norm_computations_{0};

  //! ISA-dispatched kernel function pointers (ADC / SDC / Batch ADC).
  CodebookAsymmetricDistanceFunc adc_fn_{nullptr};
  CodebookSymmetricDistanceFunc sdc_fn_{nullptr};
  CodebookBatchSymmetricDistanceFunc batch_sdc_fn_{nullptr};
  CodebookBatchAsymmetricDistanceFunc batch_adc_fn_{nullptr};

  //! Metric-aware batch distance function for search-side LUT
  //! computation and SDC dist_table.  Data type matches input_data_type_.
  //! Obtained from get_batch_distance_func() with the configured metric.
  BatchDistanceFunc batch_fn_{};

  //! L2-only batch distance function for encoding (quantize_data).
  //! Data type matches input_data_type_.  PQ encoding always minimizes L2
  //! quantization error regardless of the search metric.
  BatchDistanceFunc l2_batch_fn_{};

  //! Inner-product batch distance function for the precomputed residual
  //! tables (build_centroid_distance_table / quantize_precomputed_query).
  //! Independent of the configured metric; returns -<a, b> per element.
  BatchDistanceFunc ip_batch_fn_{};
};

}  // namespace turbo
}  // namespace zvec
