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
#include "stratified_cluster_trainer.h"
#include <cmath>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include "utility/budgeted_input_policy.h"
#include "utility/ordinal_access_holder.h"
#include "utility/reservoir_sample_holder.h"
#include "budgeted_cluster_workspace.h"
#include "cluster_params.h"
#include "holder_cluster.h"

namespace zvec {
namespace core {

namespace {

class BudgetedCompactIndexFeatures : public IndexFeatures {
 public:
  explicit BudgetedCompactIndexFeatures(const IndexMeta &meta)
      : features_(),
        feature_size_(meta.element_size()),
        feature_dimension_(meta.dimension()),
        data_type_(meta.data_type()) {}

  void emplace(const void *feat) {
    features_.append(reinterpret_cast<const char *>(feat), feature_size_);
  }

  void replace(size_t i, const void *feat) {
    std::memcpy(const_cast<char *>(features_.data()) + feature_size_ * i, feat,
                feature_size_);
  }

  void reserve(size_t n) {
    features_.reserve(feature_size_ * n);
  }

  void clear() {
    features_.clear();
  }

  size_t count() const override {
    return feature_size_ == 0 ? 0 : features_.size() / feature_size_;
  }

  size_t dimension() const override {
    return feature_dimension_;
  }

  const void *element(size_t i) const override {
    return features_.data() + feature_size_ * i;
  }

  IndexMeta::DataType data_type() const override {
    return data_type_;
  }

  bool is_compacted() const override {
    return true;
  }

  const void *data() const override {
    return features_.data();
  }

  size_t element_size() const override {
    return feature_size_;
  }

 private:
  ailego::BudgetedString features_;
  size_t feature_size_;
  size_t feature_dimension_;
  IndexMeta::DataType data_type_;
};

}  // namespace

const std::string StratifiedClusterTrainer::SEP_TOKEN = "*";
const std::string StratifiedClusterTrainer::DEFAULT_CLUSTER_CLASS =
    "OptKmeansCluster";

int StratifiedClusterTrainer::init_params(const ailego::Params &params) {
  params.get(STRATIFIED_TRAINER_SAMPLE_COUNT, &sample_count_);
  params.get(STRATIFIED_TRAINER_SAMPLE_RATIO, &sample_ratio_);
  params.get(STRATIFIED_TRAINER_THREAD_COUNT, &thread_count_);
  cluster_auto_tuning_ = params.get_as_bool(STRATIFIED_TRAINER_AUTOAUNE);

  std::string centroids_num =
      params.get_as_string(STRATIFIED_TRAINER_CLUSTER_COUNT);
  if (!centroids_num.empty()) {
    ailego::StringHelper::Split(centroids_num, SEP_TOKEN, &centroid_num_vec_);
    for (size_t i = 0; i < centroid_num_vec_.size(); ++i) {
      if (centroid_num_vec_[i] == 0) {
        LOG_ERROR("Invalid centroid num %s", centroids_num.c_str());
        return IndexError_InvalidArgument;
      }
    }
  } else {
    LOG_ERROR("No centroids_num configed.");
    return IndexError_InvalidArgument;
  }

  size_t level_cnt = centroid_num_vec_.size();
  for (size_t i = 1; i <= level_cnt; ++i) {
    std::string level_params_key =
        STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + std::to_string(i);
    ailego::Params level_params;
    params.get(level_params_key, &level_params);
    cluster_params_.push_back(level_params);
  }

  std::string cluster_class(DEFAULT_CLUSTER_CLASS);
  params.get(STRATIFIED_TRAINER_CLASS_NAME, &cluster_class);
  ailego::StringHelper::Split(cluster_class, SEP_TOKEN, &cluster_class_);
  if (cluster_class_.size() == 1) {
    // repeat the cluster class to level_cnt
    for (size_t i = 1; i < level_cnt; ++i) {
      cluster_class_.push_back(cluster_class_[0]);
    }
  } else if (cluster_class_.size() != level_cnt) {
    LOG_ERROR("Cluster class should be equal to level count");
    return IndexError_InvalidArgument;
  }
  return 0;
}

int StratifiedClusterTrainer::init(const IndexMeta &index_meta,
                                   const ailego::Params &params) {
  int err = init_params(params);
  if (err != 0) {
    LOG_ERROR("init params failed, errno:%d,%s", err, IndexError::What(err));
    return err;
  }

  meta_ = index_meta;
  ailego::Params cluster_params;
  if (centroid_num_vec_.size() == 0) {
    LOG_ERROR("invalid centroid num");
    return IndexError_InvalidArgument;
  } else if (centroid_num_vec_.size() == 1) {
    // one level clustering
    class_name_ = cluster_class_[0];
    cluster_params = cluster_params_[0];
    suggest_centriod_cnt_ = centroid_num_vec_[0];
  } else if (centroid_num_vec_.size() == 2) {
    // cluster level > 1
    class_name_ = "StratifiedCluster";
    int level_cnt = centroid_num_vec_.size();
    cluster_params.set(STRATIFIED_CLUSTER_FIRST_CLASS,
                       cluster_class_[level_cnt - 2]);
    cluster_params.set(STRATIFIED_CLUSTER_SECOND_CLASS,
                       cluster_class_[level_cnt - 1]);
    cluster_params.set(STRATIFIED_CLUSTER_FIRST_COUNT,
                       centroid_num_vec_[level_cnt - 2]);
    cluster_params.set(STRATIFIED_CLUSTER_SECOND_COUNT,
                       centroid_num_vec_[level_cnt - 1]);
    cluster_params.set(STRATIFIED_CLUSTER_FIRST_PARAMS,
                       cluster_params_[level_cnt - 2]);
    cluster_params.set(STRATIFIED_CLUSTER_SECOND_PARAMS,
                       cluster_params_[level_cnt - 1]);
    cluster_params.set(STRATIFIED_CLUSTER_AUTO_TUNING, cluster_auto_tuning_);
    suggest_centriod_cnt_ =
        centroid_num_vec_[level_cnt - 1] * centroid_num_vec_[level_cnt - 2];
  } else {
    LOG_ERROR("Unsupported more than 2 level clustering.");
    return IndexError_Unsupported;
  }

  budget_workspace_ = params.get_as_bool(CLUSTER_BUDGET_WORKSPACE);
  training_storage_path_ = params.get_as_string(CLUSTER_TRAINING_STORAGE_PATH);
  cluster_params.set(CLUSTER_BUDGET_WORKSPACE, budget_workspace_);
  cluster_params.set(CLUSTER_TRAINING_STORAGE_PATH, training_storage_path_);
  cluster_ = IndexFactory::CreateCluster(class_name_);
  if (!cluster_) {
    LOG_ERROR("Failed to create cluster[%s]", class_name_.c_str());
    return IndexError_InvalidArgument;
  }
  int result = cluster_->init(meta_, cluster_params);
  if (result != 0) {
    LOG_ERROR("Failed to initialize of cluster[%s], error: %d, %s",
              class_name_.c_str(), result, IndexError::What(result));
    return result;
  }
  if (suggest_centriod_cnt_ > 0) {
    cluster_->suggest(suggest_centriod_cnt_);
  }

  return 0;
}

int StratifiedClusterTrainer::cleanup() {
  cluster_ = nullptr;
  budget_workspace_ = false;
  training_storage_path_.clear();
  IndexCluster::CentroidList().swap(centroids_);
  return 0;
}

int StratifiedClusterTrainer::train(IndexThreads::Pointer threads,
                                    IndexHolder::Pointer holder) try {
  ailego::ElapsedTime timer;
  if (!holder) {
    return IndexError_InvalidArgument;
  }
  if (!holder->is_matched(meta_)) {
    return IndexError_Mismatch;
  }
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }

  size_t holder_count = holder->count();
  bool has_known_count = holder_count != static_cast<size_t>(-1);
  if (!std::isfinite(sample_ratio_) || sample_ratio_ < 0.0f ||
      (!has_known_count && sample_ratio_ > 0.0f)) {
    return IndexError_InvalidArgument;
  }
  size_t train_sample_count = sample_count_;
  if (has_known_count && sample_ratio_ > 0.0f) {
    size_t ratio_sample_count = holder_count;
    if (sample_ratio_ < 1.0f) {
      const float requested = sample_ratio_ * holder_count;
      // Preserve the existing sampling calculation, but clamp before converting
      // to an integer: rounded counts and ratios above one must not overflow.
      if (requested < static_cast<float>(holder_count)) {
        ratio_sample_count = static_cast<size_t>(requested);
      }
    }
    train_sample_count = std::max(train_sample_count, ratio_sample_count);
  }

  IndexCluster::CentroidList().swap(centroids_);
  auto streaming_cluster = dynamic_cast<HolderCluster *>(cluster_.get());
  const bool use_reservoir_holder =
      !training_storage_path_.empty() ||
      (budget_workspace_ &&
       ailego::MemoryLimitPool::get_instance().capacity() != 0);
  if (streaming_cluster && train_sample_count > 0 &&
      (!has_known_count || train_sample_count < holder_count) &&
      use_reservoir_holder) {
    // Keep the legacy reservoir order, but do not materialize a second heap
    // corpus before the streaming cluster creates its pageable matrix.
    IndexHolder::Pointer sample;
    const int ret = CreateReservoirSampleHolder(
        holder, train_sample_count, training_storage_path_, &sample);
    if (ret != 0) return ret;
    holder = std::move(sample);
    holder_count = holder->count();
    has_known_count = true;
    // An unsupported cluster may still use its legacy feature interface, but
    // must consume this completed sample, not resample or reread the source.
    train_sample_count = 0;
  }

  int result = IndexError_NotImplemented;
  // Reservoir sampling preserves every row in input order when its capacity
  // covers the known corpus. Such a request is full training, too.
  if (has_known_count &&
      (train_sample_count == 0 || train_sample_count >= holder_count)) {
    if (streaming_cluster) {
      // A previous fallback train may still have features mounted. They are
      // not needed by a new one-shot train and must not overlap its matrix.
      result = cluster_->reset();
      if (result != 0) {
        return result;
      }
      result = streaming_cluster->cluster_holder(threads, holder, centroids_);
      if (result == 0) {
        stats_.set_trained_count(holder_count);
        LOG_INFO("Trained directly from holder, HolderCount=%lu", holder_count);
      }
    }
  }

  // Only an unsupported capability may fall back. Real read/validation errors
  // must propagate, rather than retrying an already consumed holder.
  if (result == IndexError_NotImplemented) {
    const bool fallback_budgeted = budget_workspace_ ||
                                   !training_storage_path_.empty() ||
                                   ShouldBudgetWorkspace(holder.get());
    // Both fallback paths consume fallible holders. A lazy read can fail
    // after is_valid(), and advancing past the final row can report an error.
    auto collect = [&](auto &features) -> int {
      IndexHolder::Iterator::Pointer iter;
      if (const int iter_ret = CreateHolderIterator(holder.get(), &iter);
          iter_ret != 0) {
        return iter_ret;
      }
      for (; iter->is_valid(); iter->next()) {
        if (int error = iter->status()) return error;
        const void *row = iter->data();
        if (int error = iter->status()) return error;
        if (!row) return IndexError_ReadData;
        features.emplace(row);
      }
      return iter->status();
    };
    auto materialize = [&](auto tag) -> IndexFeatures::Pointer {
      using CompactFeatures = decltype(tag);
      if (train_sample_count > 0) {
        LOG_INFO(
            "Train sampling, SampleCount=%u, SampleRatio=%f, HolderCount=%lu, "
            "TrainCount=%lu",
            sample_count_, sample_ratio_, holder->count(), train_sample_count);

        auto sampler = std::make_shared<SampleIndexFeatures<CompactFeatures>>(
            meta_, train_sample_count);
        size_t pre_reserve = train_sample_count < holder->count()
                                 ? train_sample_count
                                 : holder->count();
        sampler->reserve(pre_reserve);
        result = collect(*sampler);
        return sampler;
      }
      LOG_INFO(
          "Do no sampling, SampleCount=%u, SampleRatio=%f, "
          "HolderCount=%lu, TrainCount=%lu",
          sample_count_, sample_ratio_, holder->count(), holder->count());

      auto no_sampler = std::make_shared<CompactFeatures>(meta_);
      // A multipass holder normally knows its size. Avoid repeatedly
      // reallocating the full training corpus as features are appended.
      if (holder->count() != static_cast<size_t>(-1)) {
        no_sampler->reserve(holder->count());
      }
      result = collect(*no_sampler);
      return no_sampler;
    };
    IndexFeatures::Pointer features =
        fallback_budgeted ? materialize(BudgetedCompactIndexFeatures(meta_))
                          : materialize(CompactIndexFeatures(meta_));

    if (result != 0) return result;

    // A requested sample may exceed the corpus, and an iterator's size may be
    // unknown until it has been consumed. Report the actual training input.
    stats_.set_trained_count(features->count());
    holder.reset();
    auto *budgeted_cluster =
        dynamic_cast<BudgetedClusterWorkspace *>(cluster_.get());
    const bool toggled_cluster_budget =
        budgeted_cluster != nullptr && fallback_budgeted != budget_workspace_;
    if (toggled_cluster_budget) {
      budgeted_cluster->set_budget_workspace(fallback_budgeted);
    }
    AILEGO_DEFER([budgeted_cluster, toggled_cluster_budget,
                  previous_budget = budget_workspace_]() {
      if (toggled_cluster_budget) {
        budgeted_cluster->set_budget_workspace(previous_budget);
      }
    });
    result = cluster_->mount(features);
    if (result != 0) {
      LOG_ERROR("Failed to mount features of cluster[%s], error: %d, %s",
                class_name_.c_str(), result, IndexError::What(result));
      return result;
    }
    result = cluster_->cluster(std::move(threads), centroids_);
  }

  holder.reset();
  if (result != 0) {
    LOG_ERROR("Failed to cluster features of cluster[%s], error: %d, %s",
              class_name_.c_str(), result, IndexError::What(result));
    return result;
  }
  stats_.set_discarded_count(0);

  // check build result
  std::vector<size_t> level_size;
  std::function<void(const IndexCluster::CentroidList &, size_t)>
      cal_centroid_cnt =
          [&cal_centroid_cnt, &level_size](
              const IndexCluster::CentroidList &cents, size_t level) {
            if (level > level_size.size()) {
              level_size.resize(level);
            }
            level_size[level - 1] += cents.size();
            for (const auto &it : cents) {
              if (!it.subitems().empty()) {
                cal_centroid_cnt(it.subitems(), level + 1);
              }
            }
          };
  cal_centroid_cnt(centroids_, 1);

  size_t centroids_num = level_size[level_size.size() - 1];
  if (centroids_num > suggest_centriod_cnt_) {
    LOG_WARN(
        "Built centroid(%zd level) count[%zd] bigger than expected "
        "count[%d]",
        level_size.size(), centroids_num, suggest_centriod_cnt_);
  } else {
    LOG_INFO("Built centroid(%zd level) count[%zd], expected count[%d]",
             level_size.size(), centroids_num, suggest_centriod_cnt_);
  }

  stats_.set_trained_costtime(timer.milli_seconds());

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int StratifiedClusterTrainer::load(IndexStorage::Pointer cntr) {
  if (!cntr) {
    LOG_ERROR("IndexStorage is nullptr.");
    return IndexError_InvalidArgument;
  }

  IndexMeta loaded_meta;
  int result = IndexHelper::DeserializeFromStorage(cntr.get(), &loaded_meta);
  if (result != 0) {
    LOG_ERROR("Failed to deserialize meta from container");
    return result;
  }

  result = IndexCluster::Load(loaded_meta, std::move(cntr), &centroids_);
  if (result != 0) {
    LOG_ERROR("Failed to deserialize index: %d", result);
    return result;
  }
  meta_ = std::move(loaded_meta);
  return 0;
}

int StratifiedClusterTrainer::dump(const IndexDumper::Pointer &dumper) {
  if (!dumper) {
    return IndexError_InvalidArgument;
  }
  for (const auto &it : centroids_) {
    if (!it.is_matched(meta_)) {
      return IndexError_Mismatch;
    }
  }
  int result = IndexHelper::SerializeToDumper(meta_, dumper.get());
  if (result != 0) {
    LOG_ERROR("Failed to serialize meta into dumper.");
    return result;
  }

  return IndexCluster::Dump(meta_, centroids_, dumper);
}

const IndexMeta &StratifiedClusterTrainer::meta() const {
  return meta_;
}

const IndexTrainer::Stats &StratifiedClusterTrainer::stats() const {
  return stats_;
}

IndexBundle::Pointer StratifiedClusterTrainer::indexes() const {
  IndexBundle::Pointer bundle;
  IndexCluster::Serialize(meta_, centroids_, &bundle);
  return bundle;
}

//! Register Cluster Trainer in Factory
INDEX_FACTORY_REGISTER_TRAINER(StratifiedClusterTrainer);

}  // namespace core
}  // namespace zvec
