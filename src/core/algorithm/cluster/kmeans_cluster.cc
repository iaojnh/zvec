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
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <ailego/container/reservoir.h>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_cluster.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "utility/budgeted_input_policy.h"
#include "budgeted_cluster_workspace.h"
#include "cluster_params.h"
#include "holder_cluster.h"
#include "linear_seeker.h"
#include "paged_kmeans_workspace.h"
#include "vector_mean.h"

namespace zvec {
namespace core {

/*! Kmeans Cluster
 */
class KmeansCluster : public IndexCluster,
                      public HolderCluster,
                      public BudgetedClusterWorkspace {
 public:
  //! Constructor
  KmeansCluster() = default;

  //! Constructor
  KmeansCluster(size_t iters, bool batch)
      : max_iterations_(iters), batch_(batch) {}

  //! Constructor
  KmeansCluster(bool batch) : batch_(batch) {}

  //! Destructor
  ~KmeansCluster() override = default;

  //! Initialize Cluster
  int init(const IndexMeta &meta, const ailego::Params &params) override;

  //! Cleanup Cluster
  int cleanup() override;

  //! Reset Cluster
  int reset() override;

  //! Update Cluster
  int update(const ailego::Params &params) override;

  //! Suggest dividing to K clusters
  void suggest(uint32_t k) override;

  //! Mount features
  int mount(IndexFeatures::Pointer feats) override;

  //! Cluster
  int cluster(IndexThreads::Pointer threads,
              IndexCluster::CentroidList &cents) override;

  int cluster_holder(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                     CentroidList &cents) override;

  void set_budget_workspace(bool enabled) noexcept override {
    budget_workspace_ = enabled;
  }

  bool budget_workspace() const noexcept override {
    return budget_workspace_;
  }

  //! Classify
  int classify(IndexThreads::Pointer threads,
               IndexCluster::CentroidList &cents) override;

  //! Label
  int label(IndexThreads::Pointer threads,
            const IndexCluster::CentroidList &cents,
            std::vector<uint32_t> *out) override;

 protected:
  //! Test if it is valid
  bool is_valid() const;

  void record_error(int error) {
    int expected = 0;
    workspace_error_.compare_exchange_strong(expected, error,
                                             std::memory_order_relaxed);
  }

  bool use_pages() const {
    return pages_.feature_count() || budget_workspace_ ||
           !training_path_.empty();
  }

  size_t feature_count() const {
    if (pages_.feature_count()) return pages_.feature_count();
    return features_ ? features_->count() : 0;
  }

  int read_feature(size_t i, OrdinalAccessHolder::Reader *reader,
                   ailego::BudgetedAlignedBuffer *scratch,
                   const void **row) const;
  int validate_dimension(size_t dimension) const;
  int cluster_impl(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                   CentroidList &cents);
  int train(IndexThreads::Pointer threads, CentroidList &cents);

  //! Cluster once
  int clustering(IndexThreads *threads, IndexCluster::CentroidList &cents,
                 double *cost);

  //! Update parameters
  void update_params(const ailego::Params &params);

  //! Init seeker
  int init_seeker();

  //! Build seeker
  int build_seeker(const IndexCluster::CentroidList &cents);

  //! Check Centroids
  bool check_centroids(const IndexCluster::CentroidList &cents);

  //! Initialize Centroids
  int init_centroids(size_t count, IndexCluster::CentroidList *out);

  //! Initialize Shard Containers
  void init_containers(size_t shard_count);

  //! Initialize Shard Features Containers
  void init_features_containers(size_t shard_count);

  //! Split Clusters
  int split_clusters(IndexThreads *threads,
                     const IndexCluster::CentroidList &cents);

  //! Update Centroids
  void update_centroids(IndexThreads *threads,
                        IndexCluster::CentroidList &cents);

  //! Update Clusters
  void update_clusters(IndexThreads *threads,
                       const IndexCluster::CentroidList &cents);

  //! Update Clusters' Features
  void update_features(IndexThreads *threads,
                       IndexCluster::CentroidList &cents);

  //! Update Labels
  void update_labels(IndexThreads *threads, std::vector<uint32_t> *labels);

  //! Split Clusters in Thread
  void split_clusters_thread(
      size_t index_begin, size_t index_end, const IndexThreads *threads,
      std::vector<OrdinalAccessHolder::Reader::Pointer> *readers);

  //! Update Centroid in Thread
  void update_centroid_thread(size_t column, IndexCluster::CentroidList *out);

  //! Update Cluster in Thread
  void update_cluster_thread(size_t index_begin, size_t index_end,
                             const IndexThreads *threads);

  //! Update Cluster's Features in Thread
  void update_features_thread(size_t column, IndexCluster::CentroidList *out);

  //! Update Labels in Thread
  void update_labels_thread(size_t index_begin, size_t index_end,
                            std::vector<uint32_t> *labels);

 protected:
  //! Members
  IndexMeta meta_{};
  IndexFeatures::Pointer features_{};
  LinearSeeker::Pointer seeker_{};
  bool budget_workspace_{false};
  std::string training_path_;
  PagedKmeansWorkspace pages_;
  std::atomic<int> workspace_error_{0};
  size_t cosine_dimensions_{0};
  std::vector<double> shard_cluster_scores_{};
  std::vector<std::vector<const void *>> shard_cluster_features_{};
  std::shared_ptr<VectorMeanArray> shard_cluster_means_{};
  std::shared_ptr<VectorMeanArray> batch_means_{};
  std::vector<double> batch_scores_{};
  double epsilon_{std::numeric_limits<float>::epsilon()};
  float shard_factor_{16.0f};
  uint32_t max_iterations_{20u};
  uint32_t cluster_count_{0u};
  uint32_t thread_count_{0u};
  bool batch_{false};
  bool purge_empty_{false};
};

/*! Centroid Features
 */
class KmeansCentroidFeatures : public IndexFeatures {
 public:
  //! Constructor
  KmeansCentroidFeatures(const IndexMeta &meta,
                         const IndexCluster::CentroidList &cents)
      : centroids_(cents),
        feature_size_(meta.element_size()),
        feature_dimension_(meta.dimension()),
        data_type_(meta.data_type()) {}

  size_t count() const override {
    return centroids_.size();
  }

  size_t dimension() const override {
    return feature_dimension_;
  }

  const void *element(size_t i) const override {
    return centroids_[i].feature();
  }

  IndexMeta::DataType data_type() const override {
    return data_type_;
  }

  size_t element_size() const override {
    return feature_size_;
  }

 private:
  const IndexCluster::CentroidList &centroids_;
  size_t feature_size_;
  size_t feature_dimension_;
  IndexMeta::DataType data_type_;
};

static inline std::shared_ptr<VectorMean> NewVectorMean(const IndexMeta &meta) {
  switch (meta.data_type()) {
    case IndexMeta::DataType::DT_FP16:
      return std::make_shared<NumericalVectorMean<ailego::Float16>>(
          meta.dimension());

    case IndexMeta::DataType::DT_FP32:
      return std::make_shared<NumericalVectorMean<float>>(meta.dimension());

    case IndexMeta::DataType::DT_FP64:
      return std::make_shared<NumericalVectorMean<double>>(meta.dimension());

    case IndexMeta::DataType::DT_INT8:
      return std::make_shared<NumericalVectorMean<int8_t>>(meta.dimension());

    case IndexMeta::DataType::DT_INT4:
      return std::make_shared<NibbleVectorMean<uint8_t>>(meta.dimension());

    case IndexMeta::DataType::DT_INT16:
      return std::make_shared<NumericalVectorMean<int16_t>>(meta.dimension());

    default:
      break;
  }
  // As binary default
  return std::make_shared<BinaryVectorMean>(meta.dimension());
}

static inline std::shared_ptr<VectorMeanArray> NewVectorMeanArray(
    const IndexMeta &meta) {
  switch (meta.data_type()) {
    case IndexMeta::DataType::DT_FP16:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<ailego::Float16>>>(
          meta.dimension());

    case IndexMeta::DataType::DT_FP32:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<float>>>(meta.dimension());

    case IndexMeta::DataType::DT_FP64:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<double>>>(
          meta.dimension());

    case IndexMeta::DataType::DT_INT8:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<int8_t>>>(
          meta.dimension());

    case IndexMeta::DataType::DT_INT4:
      return std::make_shared<
          GeneralVectorMeanArray<NibbleVectorMean<uint8_t>>>(meta.dimension());

    case IndexMeta::DataType::DT_INT16:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<int16_t>>>(
          meta.dimension());

    default:
      break;
  }
  // As binary default
  return std::make_shared<GeneralVectorMeanArray<BinaryVectorMean>>(
      meta.dimension());
}

static inline std::shared_ptr<VectorMeanArray> NewVectorMeanArray(
    const IndexMeta &meta, const IndexCluster::CentroidList &cents) {
  switch (meta.data_type()) {
    case IndexMeta::DataType::DT_FP16: {
      auto ptr = std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<ailego::Float16>>>(
          meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const ailego::Float16 *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_FP32: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NumericalVectorMean<float>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const float *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_FP64: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NumericalVectorMean<double>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const double *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_INT8: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NumericalVectorMean<int8_t>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const int8_t *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_INT4: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NibbleVectorMean<uint8_t>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const uint8_t *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_INT16: {
      auto ptr = std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<int16_t>>>(
          meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const int16_t *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    default:
      break;
  }

  // As binary default
  auto ptr = std::make_shared<GeneralVectorMeanArray<BinaryVectorMean>>(
      meta.dimension());

  for (const auto &it : cents) {
    ptr->emplace(it.feature(), meta.dimension(), it.follows());
  }
  return ptr;
}

static inline double CalculateSSE(const IndexCluster::CentroidList &cents) {
  double accum = 0.0;
  for (const auto &it : cents) {
    accum += it.score();
  }
  return accum;
}

static inline void PurgeCentroids(IndexCluster::CentroidList &cents,
                                  bool cutting) {
  size_t index = 0;
  size_t tamp = cents.size();

  while (index < tamp) {
    if (cents[index].follows() == 0) {
      size_t last_index = tamp - 1;

      if (index != last_index) {
        std::swap(cents[index], cents[last_index]);
      }
      tamp = last_index;
      continue;
    }
    ++index;
  }
  if (cutting) {
    cents.resize(tamp);
  }
}

// Cosine scores only the normalized coordinates. The trailing float carries
// the original norm and must never participate in the dot product or norm.
template <typename T>
static bool NormalizeCosineCentroid(void *data, size_t dimensions) {
  T *values = static_cast<T *>(data);
  double sum = 0.0;
  for (size_t i = 0; i < dimensions; ++i) {
    const double x = static_cast<float>(values[i]);
    sum += x * x;
  }
  const float norm = static_cast<float>(std::sqrt(sum));
  if (!(norm > 0) || !std::isfinite(norm)) return false;
  const float scale = 1.0f / norm;
  for (size_t i = 0; i < dimensions; ++i) {
    values[i] = static_cast<float>(values[i]) * scale;
  }
  constexpr float unit = 1.0f;
  std::memcpy(values + dimensions, &unit, sizeof(unit));
  return true;
}

int KmeansCluster::init(const IndexMeta &meta, const ailego::Params &params) {
  cosine_dimensions_ = 0;
  if (meta.metric_name() == "Cosine" &&
      (meta.data_type() == IndexMeta::DT_FP32 ||
       meta.data_type() == IndexMeta::DT_FP16)) {
    const size_t extra =
        sizeof(float) / IndexMeta::UnitSizeof(meta.data_type());
    if (meta.extra_meta_size() != 0 || meta.dimension() <= extra)
      return IndexError_InvalidArgument;
    cosine_dimensions_ = meta.dimension() - extra;
  }
  meta_ = meta;
  budget_workspace_ = false;
  training_path_.clear();
  this->update_params(params);

  return this->init_seeker();
}

int KmeansCluster::cleanup() {
  training_path_.clear();
  budget_workspace_ = false;
  return reset();
}

int KmeansCluster::reset() {
  features_.reset();
  shard_cluster_features_.clear();
  shard_cluster_means_.reset();
  batch_means_.reset();
  if (seeker_) seeker_->reset();
  return 0;
}

int KmeansCluster::update(const ailego::Params &params) {
  this->update_params(params);
  return 0;
}

void KmeansCluster::suggest(uint32_t k) {
  cluster_count_ = k;
}

int KmeansCluster::mount(IndexFeatures::Pointer feats) {
  if (!feats) {
    return IndexError_InvalidArgument;
  }
  if (!feats->is_matched(meta_)) {
    return IndexError_Mismatch;
  }

  int ret = validate_dimension(feats->dimension());
  if (ret != 0) return ret;
  features_ = std::move(feats);
  return 0;
}

int KmeansCluster::validate_dimension(size_t dimension) const {
  // Check dimension
  auto data_type = meta_.data_type();
  switch (data_type) {
    case IndexMeta::DataType::DT_INT4:
      if (dimension % 2 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of int4 "
            "must be an integer multiple of 2).",
            dimension);
        return IndexError_Mismatch;
      }
      break;
    case IndexMeta::DataType::DT_BINARY32:
      if (dimension % 32 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of binary32 "
            "must be an integer multiple of 32).",
            dimension);
        return IndexError_Mismatch;
      }
      break;
    case IndexMeta::DataType::DT_BINARY64:
      if (dimension % 64 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of binary64 "
            "must be an integer multiple of 64).",
            dimension);
        return IndexError_Mismatch;
      }
      break;
    default:
      break;
  }

  return 0;
}

int KmeansCluster::cluster_holder(IndexThreads::Pointer threads,
                                  IndexHolder::Pointer holder,
                                  CentroidList &cents) {
  if (!holder || !holder->count() || !meta_.element_size())
    return IndexError_InvalidArgument;
  const size_t count = holder->count();
  if (count == SIZE_MAX ||
      (!use_pages() && !ShouldBudgetWorkspace(holder.get())))
    return IndexError_NotImplemented;
  if (!holder->is_matched(meta_)) return IndexError_Mismatch;
  int ret = validate_dimension(meta_.dimension());
  if (ret != 0) return ret;
  return cluster_impl(std::move(threads), std::move(holder), cents);
}

int KmeansCluster::read_feature(size_t i, OrdinalAccessHolder::Reader *reader,
                                ailego::BudgetedAlignedBuffer *scratch,
                                const void **row) const {
  if (pages_.feature_count())
    return pages_.read_feature(i, reader, scratch, row);
  *row = features_->element(i);
  return *row ? 0 : IndexError_ReadData;
}

int KmeansCluster::cluster(IndexThreads::Pointer threads, CentroidList &cents) {
  return cluster_impl(std::move(threads), nullptr, cents);
}

int KmeansCluster::cluster_impl(IndexThreads::Pointer threads,
                                IndexHolder::Pointer holder,
                                CentroidList &cents) try {
  if (!check_centroids(cents)) return IndexError_InvalidArgument;
  const size_t count = holder ? holder->count() : feature_count();
  if (!seeker_ || !count || (cents.empty() && !cluster_count_))
    return IndexError_NoReady;
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
  }
  const size_t k =
      cents.empty() ? std::min<size_t>(cluster_count_, count) : cents.size();
  const size_t workers = threads->count();
  if (!workers) return IndexError_InvalidArgument;
  if (k > SIZE_MAX / workers) return IndexError_Overflow;
  if (!holder && !use_pages()) return train(std::move(threads), cents);

  // Reserve the non-pageable parts before staging the input. Only publish
  // the candidate when all workers have finished successfully.
  const bool binary = meta_.data_type() == IndexMeta::DT_BINARY32 ||
                      meta_.data_type() == IndexMeta::DT_BINARY64;
  const size_t unit = binary ? sizeof(size_t) : sizeof(double);
  if (meta_.dimension() > SIZE_MAX / unit) return IndexError_Overflow;
  const size_t accumulator_bytes = meta_.dimension() * unit;
  ailego::MemoryReservation workspace;
  workspace.add_array(k, sizeof(Centroid));
  workspace.add_array(k, meta_.element_size());
  workspace.add_array(workers * k, sizeof(double));
  if (batch_) workspace.add_array(k, sizeof(double));
  // Reduction uses a running sum and one worker row per thread.
  if (accumulator_bytes > SIZE_MAX / 2) return IndexError_Overflow;
  workspace.add_array(workers, 2 * accumulator_bytes);
  if (cosine_dimensions_) workspace.add_array(workers, meta_.element_size());
  if (batch_) workspace.add(meta_.element_size());

  OrdinalAccessHolder *ordinal_holder =
      holder ? dynamic_cast<OrdinalAccessHolder *>(holder.get()) : nullptr;
  bool direct_ordinal_input = false;
  if (ordinal_holder) {
    OrdinalAccessHolder::Reader::Pointer probe;
    const int probe_ret = ordinal_holder->create_ordinal_reader(&probe);
    if (probe_ret == 0) {
      if (!probe) return IndexError_Runtime;
      direct_ordinal_input = true;
    } else if (probe_ret != IndexError_NotImplemented) {
      return probe_ret;
    }
  }

  AILEGO_DEFER([&] { pages_ = {}; });
  const size_t staged_count = (holder && !direct_ordinal_input) ? count : 0;
  int ret = pages_.init(training_path_, staged_count, meta_.element_size(),
                        batch_ ? k : 0, workers * k, accumulator_bytes);
  if (ret != 0) return ret;
  if (direct_ordinal_input) {
    ret = pages_.bind_ordinal_input(std::move(holder), ordinal_holder, count);
    if (ret != 0) return ret;
  } else if (holder) {
    ret = pages_.stage(holder.get());
    if (ret != 0) return ret;
    holder.reset();
  }
  CentroidList candidate = cents;
  ret = train(std::move(threads), candidate);
  if (ret == 0) cents.swap(candidate);
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}

int KmeansCluster::train(IndexThreads::Pointer threads, CentroidList &cents) {
  ailego::ElapsedTime stamp;
  if (cents.empty()) {
    int ret = init_centroids(cluster_count_, &cents);
    if (ret != 0) return ret;
  }
  workspace_error_.store(0);
  AILEGO_DEFER([&] {
    seeker_->reset();
    shard_cluster_means_.reset();
    batch_means_.reset();
    decltype(shard_cluster_scores_)().swap(shard_cluster_scores_);
    decltype(batch_scores_)().swap(batch_scores_);
  });
  if (batch_) {
    if (use_pages()) {
      PagedKmeansWorkspace::Scratch scratch;
      for (size_t i = 0; i < cents.size(); ++i) {
        // Preserve the existing rounding and follow count for each seed.
        auto row = NewVectorMeanArray(meta_, CentroidList{cents[i]});
        int ret = pages_.write(i, row->at(0), scratch);
        if (ret != 0) return ret;
      }
    } else {
      batch_means_ = NewVectorMeanArray(meta_, cents);
    }
    batch_scores_.reserve(cents.size());
    for (const auto &it : cents) batch_scores_.push_back(it.score());
  }

  double cost = 0.0;

  // we need to do clustering and update the centroids' follows, even if
  // cents.size() == 1. Otherwise, the centroid with empty follows will be
  // removed if purge_empty enabled
  for (uint32_t i = 0; (i < max_iterations_) && (cents.size() > 0); ++i) {
    double new_cost, new_epsilon;

    int result = this->clustering(threads.get(), cents, &new_cost);
    if (result != 0) {
      LOG_ERROR("(%u) Failed to cluster.", i + 1);
      return result;
    }

    new_epsilon = new_cost - cost;
    LOG_DEBUG("(%u) Updated %zu Clusters, %zu Features: %zu ms, %f -> %f = %f",
              i, cents.size(), feature_count(), (size_t)stamp.milli_seconds(),
              cost, new_cost, new_epsilon);
    stamp.reset();

    new_epsilon = std::abs(new_epsilon);
    if (new_epsilon < epsilon_) {
      break;
    }
    cost = new_cost;
  }

  // Purge the empty centroids
  PurgeCentroids(cents, purge_empty_);
  return 0;
}

int KmeansCluster::classify(IndexThreads::Pointer threads,
                            IndexCluster::CentroidList &cents) {
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  if (cents.empty()) {
    LOG_ERROR("The input centroid's list is empty.");
    return IndexError_InvalidArgument;
  }

  if (!this->check_centroids(cents)) {
    LOG_ERROR("The input centroid's list includes some invalid centroids.");
    return IndexError_InvalidArgument;
  }

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  int result = this->build_seeker(cents);
  if (result != 0) {
    LOG_ERROR("Failed to build the seeker.");
    return result;
  }

  this->update_clusters(threads.get(), cents);
  this->update_features(threads.get(), cents);
  return 0;
}

int KmeansCluster::label(IndexThreads::Pointer threads,
                         const IndexCluster::CentroidList &cents,
                         std::vector<uint32_t> *out) {
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  if (cents.empty()) {
    LOG_ERROR("The input centroid's list is empty.");
    return IndexError_InvalidArgument;
  }

  if (!this->check_centroids(cents)) {
    LOG_ERROR("The input centroid's list includes some invalid centroids.");
    return IndexError_InvalidArgument;
  }

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  int result = this->build_seeker(cents);
  if (result != 0) {
    LOG_ERROR("Failed to build the seeker.");
    return result;
  }

  this->update_labels(threads.get(), out);
  return 0;
}

bool KmeansCluster::is_valid() const {
  return seeker_ && feature_count() != 0;
}

int KmeansCluster::clustering(IndexThreads *threads,
                              IndexCluster::CentroidList &cents, double *cost) {
  int result = this->build_seeker(cents);
  if (result != 0) {
    LOG_ERROR("Failed to build the seeker.");
    return result;
  }

  result = split_clusters(threads, cents);
  if (result != 0) return result;
  if (int error = workspace_error_.load()) return error;
  this->update_centroids(threads, cents);
  result = workspace_error_.load();
  if (result != 0) return result;
  *cost = CalculateSSE(cents);
  return 0;
}

void KmeansCluster::update_params(const ailego::Params &params) {
  params.get(GENERAL_THREAD_COUNT, &thread_count_);
  params.get(GENERAL_CLUSTER_COUNT, &cluster_count_);
  params.get(KMEANS_CLUSTER_COUNT, &cluster_count_);
  params.get(KMEANS_CLUSTER_SHARD_FACTOR, &shard_factor_);
  params.get(KMEANS_CLUSTER_EPSILON, &epsilon_);
  params.get(KMEANS_CLUSTER_MAX_ITERATIONS, &max_iterations_);
  params.get(KMEANS_CLUSTER_BATCH, &batch_);
  params.get(KMEANS_CLUSTER_PURGE_EMPTY, &purge_empty_);
  params.get(CLUSTER_BUDGET_WORKSPACE, &budget_workspace_);
  params.get(CLUSTER_TRAINING_STORAGE_PATH, &training_path_);
}

int KmeansCluster::init_seeker() {
  seeker_.reset(new (std::nothrow) LinearSeeker);
  if (!seeker_) {
    LOG_ERROR("Failed to create linear seeker.");
    return IndexError_NoMemory;
  }

  int result = seeker_->init(meta_);
  if (result != 0) {
    LOG_ERROR("Failed to initialize linear seeker.");
    return result;
  }

  return 0;
}

int KmeansCluster::build_seeker(const IndexCluster::CentroidList &cents) {
  int result =
      seeker_->mount(std::make_shared<KmeansCentroidFeatures>(meta_, cents));
  if (result != 0) {
    LOG_ERROR("Failed to mount features for linear seeker.");
    return result;
  }

  return 0;
}

bool KmeansCluster::check_centroids(const IndexCluster::CentroidList &cents) {
  for (const auto &it : cents) {
    if (it.size() != meta_.element_size()) {
      return false;
    }
  }
  return true;
}

int KmeansCluster::init_centroids(size_t count,
                                  IndexCluster::CentroidList *out) {
  size_t feature_size = meta_.element_size();
  size_t features_count = feature_count();
  size_t sample_count = std::min<size_t>(count, features_count);

  ailego::MemoryReservation seed_memory;
  if (use_pages()) seed_memory.add_array(sample_count, sizeof(size_t));
  ailego::Reservoir<size_t> sampler(sample_count);
  for (size_t i = 0; i < features_count; ++i) {
    sampler.fill(i);
  }

  // Save centroids
  out->reserve(sampler.pool().size());
  OrdinalAccessHolder::Reader::Pointer reader;
  if (pages_.uses_ordinal_input()) {
    const int reader_ret = pages_.create_feature_reader(&reader);
    if (reader_ret != 0) return reader_ret;
  }
  ailego::BudgetedAlignedBuffer scratch;
  for (auto i : sampler.pool()) {
    const void *row = nullptr;
    int ret = read_feature(i, reader.get(), &scratch, &row);
    if (ret != 0) return ret;
    out->emplace_back(row, feature_size);
  }
  return 0;
}

void KmeansCluster::init_containers(size_t shard_count) {
  shard_cluster_scores_.assign(shard_count, 0);
  if (use_pages()) return;
  if (!shard_cluster_means_) {
    shard_cluster_means_ = NewVectorMeanArray(meta_);
  }
  shard_cluster_means_->clear();
  shard_cluster_means_->resize(shard_count);
}

void KmeansCluster::init_features_containers(size_t shard_count) {
  shard_cluster_features_.resize(shard_count);
  for (auto &features : shard_cluster_features_) {
    features.clear();
  }
}

int KmeansCluster::split_clusters(IndexThreads *threads,
                                  const IndexCluster::CentroidList &cents) {
  const size_t count = threads->count() * cents.size();
  init_containers(count);
  if (use_pages()) {
    int ret = pages_.clear_shards();
    if (ret != 0) return ret;
  }
  std::vector<OrdinalAccessHolder::Reader::Pointer> readers;
  if (pages_.uses_ordinal_input()) {
    readers.resize(threads->count());
    for (auto &reader : readers) {
      int ret = pages_.create_feature_reader(&reader);
      if (ret != 0) return ret;
    }
  }
  auto task_group = threads->make_group();
  AILEGO_DEFER([&] { task_group->wait_finish(); });
  const size_t features_count = feature_count();
  size_t shard_count = std::max<size_t>(
      static_cast<size_t>(std::ceil(threads->count() * shard_factor_)), 1u);
  size_t fregment_count = (features_count + shard_count - 1) / shard_count;

  for (size_t i = 0, index = 0; (i != shard_count) && (index < features_count);
       ++i) {
    size_t next_index = index + fregment_count;
    if (next_index > features_count) {
      next_index = features_count;
    }

    // Process in work thread
    task_group->submit(
        ailego::Closure::New(this, &KmeansCluster::split_clusters_thread, index,
                             next_index, threads, &readers));

    // Next index
    index = next_index;
  }
  return 0;
}

void KmeansCluster::update_centroids(IndexThreads *threads,
                                     IndexCluster::CentroidList &cents) {
  auto task_group = threads->make_group();
  AILEGO_DEFER([&] { task_group->wait_finish(); });
  for (size_t i = 0; i < cents.size(); ++i) {
    task_group->submit(ailego::Closure::New(
        this, &KmeansCluster::update_centroid_thread, i, &cents));
  }
}

void KmeansCluster::update_clusters(IndexThreads *threads,
                                    const IndexCluster::CentroidList &cents) {
  // Initilize containers
  this->init_features_containers(threads->count() * cents.size());
  auto task_group = threads->make_group();

  size_t features_count = features_->count();
  size_t shard_count = std::max<size_t>(
      static_cast<size_t>(std::ceil(threads->count() * shard_factor_)), 1u);
  size_t fregment_count = (features_count + shard_count - 1) / shard_count;

  for (size_t i = 0, index = 0; (i != shard_count) && (index < features_count);
       ++i) {
    size_t next_index = index + fregment_count;
    if (next_index > features_count) {
      next_index = features_count;
    }
    // Process in work thread
    task_group->submit(
        ailego::Closure::New(this, &KmeansCluster::update_cluster_thread, index,
                             next_index, threads));

    // Next index
    index = next_index;
  }
  task_group->wait_finish();
}

void KmeansCluster::update_features(IndexThreads *threads,
                                    IndexCluster::CentroidList &cents) {
  auto task_group = threads->make_group();
  for (size_t i = 0; i < cents.size(); ++i) {
    // Process in work thread
    task_group->submit(ailego::Closure::New(
        this, &KmeansCluster::update_features_thread, i, &cents));
  }
  task_group->wait_finish();
}

void KmeansCluster::update_labels(IndexThreads *threads,
                                  std::vector<uint32_t> *labels) {
  size_t features_count = features_->count();
  size_t shard_count = std::max<size_t>(
      static_cast<size_t>(std::ceil(threads->count() * shard_factor_)), 1u);
  size_t fregment_count = (features_count + shard_count - 1) / shard_count;
  auto task_group = threads->make_group();

  // Prepare buffer
  labels->resize(features_count);

  for (size_t i = 0, index = 0; (i != shard_count) && (index < features_count);
       ++i) {
    size_t next_index = index + fregment_count;
    if (next_index > features_count) {
      next_index = features_count;
    }

    // Process in work thread
    task_group->submit(ailego::Closure::New(
        this, &KmeansCluster::update_labels_thread, index, next_index, labels));

    // Next index
    index = next_index;
  }
  task_group->wait_finish();
}

void KmeansCluster::split_clusters_thread(
    size_t index_begin, size_t index_end, const IndexThreads *threads,
    std::vector<OrdinalAccessHolder::Reader::Pointer> *readers) try {
  size_t feature_size = meta_.element_size();
  ailego::BudgetedAlignedBuffer feature_scratch;
  const size_t thread_idx = threads->indexof_this();
  OrdinalAccessHolder::Reader *reader = nullptr;
  if (readers && !readers->empty()) {
    if (thread_idx >= readers->size()) {
      record_error(IndexError_Logic);
      return;
    }
    reader = (*readers)[thread_idx].get();
  }
  size_t thread_offset = thread_idx * seeker_->original()->count();
  auto mean = use_pages() ? NewVectorMean(meta_) : nullptr;
  PagedKmeansWorkspace::Scratch scratch;
  size_t current = std::numeric_limits<size_t>::max();
  auto flush = [&]() {
    if (!mean || current == std::numeric_limits<size_t>::max()) return 0;
    return pages_.write(pages_.shard(current), *mean, scratch);
  };

  for (size_t i = index_begin; i != index_end; ++i) {
    if (workspace_error_.load(std::memory_order_relaxed) != 0) return;
    const void *feat = nullptr;
    const int read_status = read_feature(i, reader, &feature_scratch, &feat);
    if (read_status != 0) {
      record_error(read_status);
      return;
    }
    LinearSeeker::Document result(0, std::numeric_limits<float>::max());

    const int seek_status = seeker_->seek(feat, feature_size, &result);
    if (seek_status != 0) {
      record_error(seek_status);
      return;
    }

    size_t sel_column = thread_offset + result.index;
    shard_cluster_scores_[sel_column] += result.score;
    if (mean) {
      if (current != sel_column) {
        int ret = flush();
        if (ret == 0)
          ret = pages_.read(pages_.shard(sel_column), *mean, scratch);
        if (ret != 0) {
          record_error(ret);
          return;
        }
        current = sel_column;
      }
      if (!mean->plus(feat, feature_size)) {
        record_error(IndexError_Mismatch);
        return;
      }
    } else {
      shard_cluster_means_->at(sel_column).plus(feat, feature_size);
    }
  }
  const int ret = flush();
  if (ret != 0) record_error(ret);
} catch (const std::bad_alloc &) {
  record_error(IndexError_NoMemory);
} catch (const std::exception &) {
  record_error(IndexError_Runtime);
}

void KmeansCluster::update_centroid_thread(
    size_t column, IndexCluster::CentroidList *out) try {
  if (workspace_error_.load(std::memory_order_relaxed) != 0) return;
  const size_t cluster_count = out->size();
  double cluster_score = 0.0;

  // Create Accumulator
  std::shared_ptr<VectorMean> accum = NewVectorMean(meta_);
  auto row = use_pages() ? NewVectorMean(meta_) : nullptr;
  PagedKmeansWorkspace::Scratch scratch;
  if (batch_) {
    cluster_score += batch_scores_[column];
    if (row) {
      int ret = pages_.read(column, *row, scratch);
      if (ret != 0) {
        record_error(ret);
        return;
      }
      accum->merge(*row);
    } else {
      accum->merge(batch_means_->at(column));
    }
  }

  // Compute the score of centroid
  for (size_t i = column; i < shard_cluster_scores_.size();
       i += cluster_count) {
    cluster_score += shard_cluster_scores_[i];
    if (row) {
      int ret = pages_.read(pages_.shard(i), *row, scratch);
      if (ret != 0) {
        record_error(ret);
        return;
      }
      accum->merge(*row);
    } else {
      accum->merge(shard_cluster_means_->at(i));
    }
  }

  // Update centroid
  IndexCluster::Centroid *centroid = &(out->at(column));
  centroid->set_score(cluster_score);
  centroid->set_follows(accum->count());

  if (!cosine_dimensions_) {
    accum->mean(centroid->mutable_buffer());
    return;
  }

  // Preserve the previous direction for empty and zero-sum clusters.
  if (!accum->count()) return;
  std::string updated(centroid->size(), '\0');
  if (!accum->mean(updated.data(), updated.size())) {
    record_error(IndexError_Mismatch);
    return;
  }
  const bool valid =
      meta_.data_type() == IndexMeta::DT_FP32
          ? NormalizeCosineCentroid<float>(updated.data(), cosine_dimensions_)
          : NormalizeCosineCentroid<ailego::Float16>(updated.data(),
                                                     cosine_dimensions_);
  if (valid) centroid->mutable_buffer()->swap(updated);
} catch (const std::bad_alloc &) {
  record_error(IndexError_NoMemory);
} catch (const std::exception &) {
  record_error(IndexError_Runtime);
}

void KmeansCluster::update_cluster_thread(size_t index_begin, size_t index_end,
                                          const IndexThreads *threads) {
  size_t thread_offset = threads->indexof_this() * seeker_->original()->count();

  for (size_t i = index_begin; i != index_end; ++i) {
    const void *feat = features_->element(i);
    LinearSeeker::Document result(0, std::numeric_limits<float>::max());

    // ignore error
    seeker_->seek(feat, meta_.element_size(), &result);

    size_t sel_column = thread_offset + result.index;
    shard_cluster_features_[sel_column].emplace_back(feat);
  }
}

void KmeansCluster::update_features_thread(size_t column,
                                           IndexCluster::CentroidList *out) {
  size_t cluster_count = out->size();
  size_t cluster_follows = 0u;

  // Compute the follows of cluster
  for (size_t i = column; i < shard_cluster_features_.size();
       i += cluster_count) {
    cluster_follows += shard_cluster_features_[i].size();
  }

  // Merge all features in cluster
  std::vector<const void *> &cluster_features =
      *(out->at(column).mutable_similars());
  cluster_features.resize(cluster_follows);

  for (size_t i = column, j = 0; i < shard_cluster_features_.size();
       i += cluster_count) {
    const std::vector<const void *> &it = shard_cluster_features_[i];
    if (!it.empty()) {
      std::memcpy(&cluster_features[j], it.data(), it.size() * sizeof(void *));
      j += it.size();
    }
  }
}

void KmeansCluster::update_labels_thread(size_t index_begin, size_t index_end,
                                         std::vector<uint32_t> *labels) {
  for (size_t i = index_begin; i != index_end; ++i) {
    const void *feat = features_->element(i);
    LinearSeeker::Document result(0, std::numeric_limits<float>::max());

    // ignore error
    seeker_->seek(feat, meta_.element_size(), &result);
    (*labels)[i] = static_cast<uint32_t>(result.index);
  }
}

INDEX_FACTORY_REGISTER_CLUSTER_ALIAS(KmeansCluster, KmeansCluster, false);
INDEX_FACTORY_REGISTER_CLUSTER_ALIAS(BatchKmeansCluster, KmeansCluster, true);

}  // namespace core
}  // namespace zvec
