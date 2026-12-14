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
#include "ivf_builder.h"
#include <algorithm>
#include <array>
#include <limits>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/utility/string_helper.h>
#include "algorithm/cluster/centroid_trainer.h"
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/cluster/stratified_cluster_trainer.h"
#include "turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h"
#include "turbo/quantizer/pq_int8_quantizer/pq_int8_quantizer.h"
#include "turbo/quantizer/quantizer.h"
#include "ivf_dumper.h"

namespace zvec {
namespace core {

/*! IndexHolder support filtered by vector labels
 */
class LabelFilteredIndexHolder : public IndexHolder {
 public:
  using ReadId = std::function<int(size_t, uint32_t *)>;
  /*! Index Holder Iterator
   */
  class Iterator : public IndexHolder::Iterator {
   public:
    //! Index Holder Iterator Pointer
    typedef std::unique_ptr<Iterator> Pointer;

    //! Constructor
    Iterator(const IVFBuilder::RandomAccessIndexHolder::Pointer &holder,
             size_t count, ReadId read)
        : holder_(holder), count_(count), read_(std::move(read)) {}

    //! Destructor
    ~Iterator() override = default;

    //! Retrieve pointer of data
    const void *data() const override {
      const void *data = nullptr;
      if (status_ == 0) {
        uint32_t id = 0;
        status_ = read_(index_, &id);
        if (status_ == 0) status_ = holder_->read_element(id, &buffer_, &data);
      }
      return data;
    }

    //! Test if the iterator is valid
    bool is_valid() const override {
      return status_ == 0 && index_ < count_;
    }

    int status() const override {
      return status_;
    }

    //! Retrieve primary key
    uint64_t key() const override {
      uint32_t id = 0;
      if (status_ == 0) status_ = read_(index_, &id);
      return id;
    }

    //! Next iterator
    void next() override {
      ++index_;
    }

   private:
    //! Members
    const IVFBuilder::RandomAccessIndexHolder::Pointer holder_{nullptr};
    size_t count_{0};
    ReadId read_;
    size_t index_{0};
    mutable ailego::BudgetedString buffer_{};
    mutable int status_{0};
  };

  //! Constructor
  LabelFilteredIndexHolder(
      const IVFBuilder::RandomAccessIndexHolder::Pointer &holder, size_t count,
      ReadId read)
      : holder_(holder), count_(count), read_(std::move(read)) {}

  //! Retrieve count of elements in holder (-1 indicates unknown)
  size_t count() const override {
    return count_;
  }

  //! Retrieve dimension
  size_t dimension() const override {
    return holder_->dimension();
  }

  //! Retrieve type information
  IndexMeta::DataType data_type() const override {
    return holder_->data_type();
  }

  //! Retrieve element size in bytes
  size_t element_size() const override {
    return holder_->element_size();
  }

  //! Retrieve if it can multi-pass
  bool multipass() const override {
    return true;
  }

  //! Create a new iterator
  IndexHolder::Iterator::Pointer create_iterator() override {
    return IndexHolder::Iterator::Pointer(
        new LabelFilteredIndexHolder::Iterator(holder_, count_, read_));
  }

 private:
  //! Members
  const IVFBuilder::RandomAccessIndexHolder::Pointer holder_{};
  size_t count_{0};
  ReadId read_;
};

IVFBuilder::IVFBuilder() = default;

IVFBuilder::~IVFBuilder() {
  this->cleanup();
}

int IVFBuilder::init(const IndexMeta &meta, const ailego::Params &params) {
  LOG_INFO("Begin IVFBuilder::init!");

  if (state_ != INIT) {
    LOG_ERROR("IVFBuilder state wrong. state=%d", state_);
    return IndexError_Logic;
  }

  meta_ = meta;
  converted_meta_ = meta;
  quantized_meta_ = meta;
  // Clear the converter/reformer params for external transforms
  converted_meta_.set_reformer(std::string(), 0, ailego::Params());
  converted_meta_.set_converter(std::string(), 0, ailego::Params());
  quantized_meta_.set_reformer(std::string(), 0, ailego::Params());
  quantized_meta_.set_converter(std::string(), 0, ailego::Params());
  params_ = params;

  if (!IndexFactory::HasMetric(meta_.metric_name())) {
    LOG_ERROR("Metric %s not exist", meta_.metric_name().c_str());
    return IndexError_NoExist;
  }

  int ret = parse_centroids_num(params);
  ivf_check_with_msg(ret, "Failed to parse centroids, ret=%d", ret);

  ret = parse_clustering_params(params);
  ivf_check_with_msg(ret, "Failed to parse clustering params, ret=%d", ret);

  ret = parse_general_params(params);
  ivf_check_with_msg(ret, "Failed to parse general params, ret=%d", ret);

  LOG_INFO("End IVFBuilder::init!");

  LOG_DEBUG(
      "Converter=%s Quantizer=%s Optimizer=%s "
      "OptimizerQuantizer=%s QuantizeByCentroid=%u StoreFeatures=%u "
      "ClusterClass=%s TrainSamplesCount=%u TrainSampleRatio=%f "
      "BlockVectorCount=%u",
      params.get_as_string(PARAM_IVF_BUILDER_CONVERTER_CLASS).c_str(),
      params.get_as_string(PARAM_IVF_BUILDER_QUANTIZER_CLASS).c_str(),
      params.get_as_string(PARAM_IVF_BUILDER_OPTIMIZER_CLASS).c_str(),
      params.get_as_string(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS).c_str(),
      params.get_as_bool(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID),
      params.get_as_bool(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES),
      params.get_as_string(PARAM_IVF_BUILDER_CLUSTER_CLASS).c_str(),
      params.get_as_uint32(PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT),
      params.get_as_float(PARAM_IVF_BUILDER_TRAIN_SAMPLE_RATIO),
      block_vector_count_);

  state_ = INITED;
  return 0;
}

int IVFBuilder::init(const IndexMeta &meta, const ailego::Params &params,
                     const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
  if (!quantizer) {
    return this->init(meta, params);
  }
  if (state_ != INIT) {
    LOG_ERROR("IVFBuilder state wrong. state=%d", state_);
    return IndexError_Logic;
  }
  if (meta.major_order() == IndexMeta::MO_COLUMN ||
      quantizer->meta().major_order() == IndexMeta::MO_COLUMN) {
    LOG_ERROR("Turbo IVF postings require row major order");
    return IndexError_Unsupported;
  }
  if (params.has(PARAM_IVF_BUILDER_QUANTIZER_CLASS) ||
      params.has(PARAM_IVF_BUILDER_QUANTIZER_PARAMS) ||
      params.get_as_bool(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID)) {
    LOG_ERROR("Turbo IVF cannot combine legacy posting quantizers");
    return IndexError_Unsupported;
  }

  // The descriptor is required to reconstruct the quantizer when loading.
  IndexMeta raw_meta = meta;
  if (raw_meta.quantizer_name().empty()) {
    raw_meta.set_quantizer(quantizer->meta().quantizer_name(),
                           quantizer->meta().quantizer_revision(),
                           quantizer->meta().quantizer_params());
  }
  if (raw_meta.quantizer_name().empty()) {
    LOG_ERROR("Turbo IVF requires a quantizer descriptor in index metadata");
    return IndexError_InvalidArgument;
  }

  bool matched_input =
      (meta.data_type() == IndexMeta::DT_FP32 &&
       quantizer->input_data_type() == turbo::DataType::kFp32) ||
      (meta.data_type() == IndexMeta::DT_FP16 &&
       quantizer->input_data_type() == turbo::DataType::kFp16);
  if (!matched_input || quantizer->dim() <= 0 ||
      meta.dimension() != static_cast<uint32_t>(quantizer->dim()) ||
      meta.extra_meta_size() != 0 ||
      meta.metric_name() != quantizer->meta().metric_name() ||
      quantizer->quantized_datapoint_vector_length() == 0 ||
      quantizer->meta().element_size() !=
          quantizer->quantized_datapoint_vector_length()) {
    LOG_ERROR("Turbo quantizer does not match IVF input metadata");
    return IndexError_Mismatch;
  }

  turbo_quantizer_ = quantizer;
  ailego::Params posting_params = params;
  if (dynamic_cast<turbo::PackedCodeQuantizer *>(quantizer.get())) {
    posting_params.set(PARAM_IVF_BUILDER_BLOCK_VECTOR_COUNT, uint32_t{32});
    posting_params.set(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES, true);
  }
  int ret = this->init(raw_meta, posting_params);
  if (ret != 0) {
    turbo_quantizer_.reset();
    return ret;
  }
  quantized_meta_ = quantizer->meta();
  quantized_meta_.set_quantizer(meta_.quantizer_name(),
                                meta_.quantizer_revision(),
                                meta_.quantizer_params());
  quantized_meta_.set_reformer(std::string(), 0, ailego::Params());
  quantized_meta_.set_converter(std::string(), 0, ailego::Params());
  quantized_meta_.set_major_order(IndexMeta::MO_ROW);
  return 0;
}

int IVFBuilder::cleanup() {
  LOG_INFO("Begin IVFBuilder::cleanup");

  state_ = INIT;
  stats_.clear_attributes();
  stats_.set_built_costtime(0u);
  stats_.set_built_count(0u);
  stats_.set_discarded_count(0u);
  stats_.set_dumped_costtime(0u);
  stats_.set_dumped_count(0u);
  stats_.set_trained_costtime(0u);
  stats_.set_trained_count(0u);

  centroid_num_vec_.clear();
  cluster_class_.clear();
  converter_class_.clear();
  cluster_params_.clear();

  decltype(labels_)().swap(labels_);
  label_records_ = PagedBuildBuffer();
  decltype(label_offsets_)().swap(label_offsets_);
  paged_labels_ = false;
  centroid_index_.reset();
  searcher_centroid_index_.reset();
  holder_.reset();
  source_reader_.reset();
  source_holder_.reset();
  stable_source_holder_.reset();
  ailego::BudgetedString().swap(read_buffer_);
  converted_meta_ = meta_;
  converter_.reset();
  quantized_meta_ = meta_;
  decltype(quantizers_)().swap(quantizers_);
  turbo_quantizer_.reset();

  err_code_ = 0;

  thread_count_ = 0;
  sample_count_ = 0;
  cluster_auto_tuning_ = false;
  store_original_features_ = false;
  quantize_by_centroid_ = false;
  block_vector_count_ = kDefaultBlockCount;

  LOG_INFO("End IVFBuilder::cleanup");

  return 0;
}

int IVFBuilder::train(IndexThreads::Pointer threads,
                      IndexHolder::Pointer holder) try {
  LOG_INFO("Begin IVFBuilder::train with holder");
  if (state_ != INITED) {
    LOG_ERROR("IVFBuilder train failed, wrong state=%d", state_);
    return IndexError_Runtime;
  }

  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  ailego::ElapsedTime timer;
  if (!holder || holder->count() == 0) {
    LOG_ERROR("Input holder is nullptr or empty while train index");
    return IndexError_InvalidArgument;
  }
  if (!holder->is_matched(meta_)) {
    LOG_ERROR("Input holder doesn't match index meta while train index");
    return IndexError_Mismatch;
  }

  if (converter_) {
    int ret = IndexConverter::TrainAndTransform(converter_, std::move(holder));
    ivf_check_with_msg(ret, "Failed to train or transform by converter %s",
                       converter_->name().c_str());
    converted_meta_ = converter_->meta();
    holder = converter_->result();
  }
  if (turbo_quantizer_) {
    converted_meta_.set_quantizer(std::string(), 0, ailego::Params());
  }

  ailego::Params train_params;
  int ret = prepare_trainer_params(train_params);
  ivf_check_with_msg(ret, "Failed to prepare trainer params, ret=%d", ret);

  IndexTrainer::Pointer trainer =
      IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ivf_assert_with_msg(trainer, IndexError_NoExist, "Failed to create trainer");

  ret = trainer->init(converted_meta_, train_params);
  ivf_check_with_msg(ret, "Trainer init failed with ret %d", ret);

  ret = trainer->train(std::move(threads), std::move(holder));
  ivf_check_with_msg(ret, "Trainer train failed with ret %d", ret);

  ret = this->train(trainer);
  ivf_check_error_code(ret);

  stats_.set_trained_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::train with holder");

  state_ = TRAINED;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::train(const IndexTrainer::Pointer &trainer) try {
  LOG_DEBUG("Begin IVFBuilder::train by trainer");
  ailego::ElapsedTime timer;

  if (state_ != INITED) {
    LOG_ERROR("IVFBuilder train failed, wrong state=%d", state_);
    return IndexError_Runtime;
  }

  if (!trainer) {
    LOG_ERROR("Input trainer is nullptr while train index");
    return IndexError_InvalidArgument;
  }

  IndexBundle::Pointer bundle;
  const auto *cluster_trainer =
      dynamic_cast<const StratifiedClusterTrainer *>(trainer.get());
  if (cluster_trainer) {
    const int ret = cluster_trainer->serialize_indexes(&bundle);
    ivf_check_with_msg(ret, "Failed to serialize trained centroids");
  } else {
    bundle = trainer->indexes();
  }
  const IndexMeta &meta = trainer->meta();
  IndexCluster::CentroidList centroid_list;
  int ret = IndexCluster::Deserialize(meta, std::move(bundle), &centroid_list);
  ivf_check_with_msg(ret, "Failed to deserialize index");

  if (meta.data_type() != converted_meta_.data_type() ||
      meta.metric_name().compare(converted_meta_.metric_name()) != 0 ||
      meta.element_size() != converted_meta_.element_size()) {
    if (meta.converter_name() != converter_class_) {
      LOG_ERROR("Input trainer doesn't match index meta while train index");
      return IndexError_Mismatch;
    }
    //! Create converter from trainer params
    LOG_INFO("Train IVFBuilder by trainer with converter");
    converter_ = CreateAndInitConverter(meta_, meta.converter_name(),
                                        meta.converter_params());
    ivf_assert(converter_, IndexError_Runtime);
    converted_meta_ = meta;
  }

  if (turbo_quantizer_) {
    converted_meta_.set_quantizer(std::string(), 0, ailego::Params());
  }
  auto centroid_index = std::make_shared<IVFCentroidIndex>();
  ret = centroid_index->init(converted_meta_, params_);
  ivf_check_error_code(ret);

  ret = centroid_index->build(centroid_list);
  ivf_check_with_msg(ret, "Failed to build centroid index");

  std::shared_ptr<IVFCentroidIndex> searcher_centroid_index;
  if (params_.has(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS)) {
    searcher_centroid_index = std::make_shared<IVFCentroidIndex>();
    ailego::Params params;
    params_.get(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_PARAMS, &params);
    searcher_centroid_index->set_quantizer(
        params_.get_as_string(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS),
        params);
    ret = searcher_centroid_index->init(converted_meta_, params_);
    ivf_check_error_code(ret);

    ret = searcher_centroid_index->build(centroid_list);
    ivf_check_with_msg(ret, "Failed to build centroid index");
  }

  centroid_index_ = std::move(centroid_index);
  searcher_centroid_index_ = std::move(searcher_centroid_index);
  stats_.set_trained_costtime(timer.milli_seconds());

  LOG_DEBUG("End IVFBuilder::train by trainer");

  state_ = TRAINED;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::build(IndexThreads::Pointer threads,
                      IndexHolder::Pointer holder) try {
  LOG_INFO("Begin IVFBuilder::build!");

  if (state_ != TRAINED) {
    LOG_ERROR("Train the index first before build");
    return IndexError_Runtime;
  }

  ailego::ElapsedTime timer;
  if (!holder || holder->count() == 0) {
    LOG_ERROR("Input holder is nullptr or empty while building index");
    return IndexError_InvalidArgument;
  }

  if (!holder->is_matched(meta_)) {
    LOG_ERROR("Input holder doesn't match index meta while building index");
    return IndexError_Mismatch;
  }
  if (holder->count() > std::numeric_limits<uint32_t>::max()) {
    return IndexError_Mismatch;
  }
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }

  holder_.reset();
  source_reader_.reset();
  source_holder_.reset();
  stable_source_holder_.reset();
  labels_.clear();
  label_records_ = PagedBuildBuffer();
  label_offsets_.clear();
  paged_labels_ = false;
  quantizers_.clear();
  err_code_ = 0;
  AILEGO_DEFER([&]() {
    if (state_ != BUILT) {
      holder_.reset();
      source_reader_.reset();
      source_holder_.reset();
      stable_source_holder_.reset();
    }
  });

  // Borrow only a holder with explicit ordinal-read semantics. Sequential
  // iterator pointers may be transient, so merely retaining them is unsafe.
  int ordinal_ret = IndexError_NotImplemented;
  auto *ordinal_holder = dynamic_cast<OrdinalAccessHolder *>(holder.get());
  if (ordinal_holder && !converter_ &&
      params_.get_as_string(PARAM_IVF_BUILDER_QUANTIZER_CLASS).empty() &&
      holder->count() <= std::numeric_limits<uint32_t>::max()) {
    ordinal_ret = ordinal_holder->create_ordinal_reader(&source_reader_);
    if (ordinal_ret != 0 && ordinal_ret != IndexError_NotImplemented) {
      return ordinal_ret;
    }
    if (ordinal_ret == 0) {
      if (!source_reader_) {
        return IndexError_Runtime;
      }
      source_holder_ = holder;
    }
  }

  IndexHolder::Pointer converted_holder = source_holder_;
  if (!source_holder_) {
    std::shared_ptr<const void> lifetime;
    auto *stable = dynamic_cast<StableVectorHolder *>(holder.get());
    int ret = stable ? stable->retain_stable_data(&lifetime)
                     : IndexError_NotImplemented;
    if (ret == 0) {
      if (!lifetime) return IndexError_Runtime;
      LOG_INFO(
          "Using stable source vectors for IVF: count=%zu, saved_bytes=%zu",
          holder->count(), holder->count() * meta_.element_size());
    } else if (ret != IndexError_NotImplemented) {
      return ret;
    }
    const bool borrows_source = (lifetime != nullptr);
    const bool budget_borrowed =
        borrows_source && stable != nullptr && stable->budget_borrowed_tables();
    holder_ = std::make_shared<RandomAccessIndexHolder>(
        meta_, std::move(lifetime), budget_borrowed);
    if (!holder_) {
      return IndexError_NoMemory;
    }
    std::string scratch =
        params_.get_as_string(PARAM_IVF_BUILDER_BUILD_STORAGE_PATH);
    if (scratch.empty() && ailego::MemoryLimitPool::get_instance().capacity()) {
      ret = TemporaryBufferStorage::DefaultPrefix("zvec-ivf", &scratch);
      if (ret != 0) return ret;
    }
    if (!scratch.empty() && !holder_->borrowed()) {
      ret = holder_->enable_buffered_storage(scratch + ".vectors",
                                             holder->count());
      if (ret != 0) return ret;
    }
    if (holder->count() > 0) {
      if (const int reserve_ret = holder_->reserve(holder->count());
          reserve_ret != 0) {
        return reserve_ret;
      }
    }
    IndexHolder::Iterator::Pointer iter;
    if (const int iter_ret = CreateHolderIterator(holder.get(), &iter);
        iter_ret != 0) {
      return iter_ret;
    }
    for (; iter->is_valid(); iter->next()) {
      if (iter->status() != 0) return iter->status();
      if (holder_->count() >= holder->count()) return IndexError_Mismatch;
      const uint64_t key = iter->key();
      if (iter->status() != 0) {
        return iter->status();
      }
      const void *data = iter->data();
      if (iter->status() != 0) {
        return iter->status();
      }
      if (!data) {
        return IndexError_ReadData;
      }
      ret = holder_->emplace(key, data);
      if (ret != 0) return ret;
    }
    if (iter->status() != 0) {
      return iter->status();
    }
    if (holder_->count() != holder->count()) return IndexError_Mismatch;
    if (borrows_source) {
      stable_source_holder_ = holder;
    }
    ret = holder_->flush();
    if (ret != 0) return ret;
    converted_holder = holder_;
  }

  holder.reset();
  if (converter_) {
    int ret = converter_->transform(holder_);
    ivf_check_with_msg(ret, "Failed to transform by converter %s",
                       converter_->name().c_str());
    converted_holder = converter_->result();
  }

  labels_.resize(centroid_index_->centroids_count());
  // Small label lists already use the pool allocator. Avoid keeping both
  // an inline record array and its full sort copy for these inputs.
  constexpr size_t kInlineLabelBytes = 64 * 1024;
  const bool budgeted = ailego::MemoryLimitPool::get_instance().capacity() != 0;
  paged_labels_ = budgeted && converted_holder->count() >
                                  kInlineLabelBytes / sizeof(KeyOrderRecord);
  if (paged_labels_) {
    if (converted_holder->count() >
        std::numeric_limits<size_t>::max() / sizeof(KeyOrderRecord))
      return IndexError_Overflow;
    int status =
        label_records_.init(converted_holder->count() * sizeof(KeyOrderRecord));
    if (status != 0) return status;
  }
  int ret = this->build_label_index(threads.get(), converted_holder);
  ivf_check_with_msg(ret, "Failed to build index for %s",
                     IndexError::What(ret));

  if (paged_labels_) {
    ret = SortPagedRecords<KeyOrderRecord>(
        &label_records_, [](const auto &a, const auto &b) {
          return a.key != b.key ? a.key < b.key : a.id < b.id;
        });
    if (ret != 0) return ret;
    label_offsets_.assign(labels_.size() + 1, 0);
    for (size_t i = 0; i < converted_holder->count(); ++i) {
      KeyOrderRecord record;
      ret = label_records_.read(i * sizeof(record), &record, sizeof(record));
      if (ret != 0) return ret;
      if (record.key >= labels_.size()) return IndexError_InvalidFormat;
      ++label_offsets_[record.key + 1];
    }
    for (size_t i = 1; i < label_offsets_.size(); ++i)
      label_offsets_[i] += label_offsets_[i - 1];
  } else if (source_reader_ || budgeted) {
    // Label workers finish out of order. Restore ordinal order within each
    // bucket so dump opens each source at most once per bucket, rather than
    // bouncing between providers for individual vectors.
    for (auto &label : labels_) {
      std::sort(label.begin(), label.end());
    }
  }

  ret = this->prepare_quantizer(threads.get());
  ivf_check_error_code(ret);

  stats_.set_built_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::build");

  state_ = BUILT;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::dump(const IndexDumper::Pointer &dumper) try {
  LOG_INFO("Begin IVFBuilder::dump");

  if (state_ != BUILT) {
    LOG_ERROR("Build the index before dump QC Index");
    return IndexError_Runtime;
  }

  ailego::ElapsedTime timer;
  int ret = this->dump_index(dumper);
  ivf_check_with_msg(ret, "Failed to dump index with ret=%d", ret);

  // the fitting function for the follow points: 1000000(0.02) 10000000(0.01)
  // 50000000(0.005) 100000000(0.001)
  float scan_ratio = -0.004 * std::log(stats_.built_count()) + 0.0751;
  scan_ratio = std::max(scan_ratio, 0.0001f);

  // Set Searcher Params
  ailego::Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, scan_ratio);
  meta_.set_searcher("IVFSearcher", 0, std::move(params));
  // Copy params_ so retrying dump() after a publish failure preserves the
  // serialized builder parameters.
  meta_.set_builder("IVFBuilder", 0, params_);

  ret = IndexHelper::SerializeToDumper(meta_, dumper.get());
  if (ret != 0) {
    LOG_ERROR("Failed to serialize meta into dumper.");
    return ret;
  }

  stats_.set_discarded_count(stats_.built_count() - stats_.dumped_count());
  stats_.set_dumped_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::dump");

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::check_and_update_major_order(IndexMeta &meta) {
  const std::string &metric_name = meta.metric_name();
  auto metric = IndexFactory::CreateMetric(metric_name);
  if (!metric) {
    LOG_ERROR("CreateMetric %s failed", metric_name.c_str());
    return IndexError_InvalidArgument;
  }
  int ret = metric->init(meta, meta.metric_params());
  ivf_check_with_msg(ret, "IndexMetric %s init failed", metric_name.c_str());

  bool support_column_major = true;
  for (size_t m = 32; m != 0; m /= 2) {
    for (size_t n = m; n != 0; n /= 2) {
      if (metric->distance_matrix(m, n) == nullptr) {
        support_column_major = false;
        break;
      }
    }
    if (!support_column_major) {
      break;
    }
  }
  support_column_major &=
      meta.element_size() % IndexMeta::AlignSizeof(meta.data_type()) == 0;

  if (meta.major_order() == IndexMeta::MO_UNDEFINED) {
    if (support_column_major && meta.dimension() <= 512) {
      meta.set_major_order(IndexMeta::MO_COLUMN);
    } else {
      meta.set_major_order(IndexMeta::MO_ROW);
    }
  } else {
    if (!support_column_major && meta.major_order() == IndexMeta::MO_COLUMN) {
      LOG_WARN(
          "Index Metric %s Unsupported "
          "Column Major Order",
          metric_name.c_str());
      return IndexError_Unsupported;
    }
  }

  if (block_vector_count_ * quantized_meta_.element_size() % 32 != 0) {
    LOG_ERROR(
        "block_vector_count * quantized_element_size not align with 32 bytes.");
    return IndexError_InvalidArgument;
  }

  return 0;
}

int IVFBuilder::parse_centroids_num(const ailego::Params &params) {
  std::string centroids_num =
      params.get_as_string(PARAM_IVF_BUILDER_CENTROID_COUNT);
  if (centroids_num.empty()) {
    LOG_ERROR("Param %s is required", PARAM_IVF_BUILDER_CENTROID_COUNT.c_str());
    return IndexError_InvalidArgument;
  }

  std::vector<std::string> centroid_str_vec;
  ailego::StringHelper::Split(centroids_num, CENTROID_SEPERATOR,
                              &centroid_str_vec);
  size_t level_cnt = centroid_str_vec.size();
  if ((level_cnt <= 0) || (level_cnt > 2)) {
    LOG_ERROR("Centroids level count must be [1,2]");
    return IndexError_InvalidArgument;
  }

  for (size_t idx = 0; idx < level_cnt; ++idx) {
    uint32_t centroid_cnt = 0;
    if (!ailego::StringHelper::ToUint32(centroid_str_vec[idx], &centroid_cnt)) {
      LOG_ERROR("Invalid centroids count %s", centroid_str_vec[idx].c_str());
      return IndexError_InvalidArgument;
    }
    centroid_num_vec_.push_back(centroid_cnt);
  }

  return 0;
}

int IVFBuilder::parse_clustering_params(const ailego::Params &params) {
  params.get(PARAM_IVF_BUILDER_CLUSTER_AUTO_TUNING, &cluster_auto_tuning_);

  cluster_class_ = params.get_as_string(PARAM_IVF_BUILDER_CLUSTER_CLASS);
  if (cluster_class_.empty()) {
    // OptKmeansCluster does not support custom metric
    cluster_class_ = (meta_.metric_name() == kMipsMetricName ||
                      (turbo_quantizer_ && meta_.metric_name() == "Cosine"))
                         ? "KmeansCluster"
                         : "OptKmeansCluster";
    LOG_INFO("Using [%s] as default cluster class", cluster_class_.c_str());
  }
  for (size_t i = 1; i <= centroid_num_vec_.size(); ++i) {
    std::string level_params_key =
        PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + std::to_string(i);
    ailego::Params level_params;
    params.get<ailego::Params>(level_params_key, &level_params);
    cluster_params_.push_back(level_params);
  }

  return 0;
}

int IVFBuilder::parse_general_params(const ailego::Params &params) {
  thread_count_ = params.get_as_uint32(PARAM_IVF_BUILDER_THREAD_COUNT);
  sample_count_ = params.get_as_uint32(PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT);
  sample_ratio_ = params.get_as_float(PARAM_IVF_BUILDER_TRAIN_SAMPLE_RATIO);

  params.get(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID, &quantize_by_centroid_);
  params.get(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES,
             &store_original_features_);

  //! Prepare Converter for training
  if (meta_.metric_name() == kIPMetricName) {
    converter_class_ = kMipsConverterName;
  } else if (turbo_quantizer_ && meta_.metric_name() == "Cosine") {
    // The centroid metric expects normalized components followed by the
    // original norm. Posting quantization still receives the raw holder.
    converter_class_ = meta_.data_type() == IndexMeta::DT_FP16
                           ? "CosineHalfFloatConverter"
                           : "CosineFp32Converter";
  }
  params.get(PARAM_IVF_BUILDER_CONVERTER_CLASS, &converter_class_);
  if (!converter_class_.empty()) {
    ailego::Params converter_params;
    params_.get(PARAM_IVF_BUILDER_CONVERTER_PARAMS, &converter_params);
    converter_ =
        CreateAndInitConverter(meta_, converter_class_, converter_params);
    ivf_assert(converter_, IndexError_NoExist);
    if (turbo_quantizer_ && meta_.metric_name() == "Cosine") {
      // Validate externally supplied trainers against the centroid layout,
      // rather than accepting a trainer fitted to unnormalized raw vectors.
      converted_meta_ = converter_->meta();
      converted_meta_.set_quantizer(std::string(), 0, ailego::Params());
    }
  }

  params_.get(PARAM_IVF_BUILDER_BLOCK_VECTOR_COUNT, &block_vector_count_);
  if (block_vector_count_ == 0) {
    block_vector_count_ = kDefaultBlockCount;
  }
  if (block_vector_count_ > kDefaultBlockCount ||
      block_vector_count_ & (block_vector_count_ - 1)) {
    LOG_ERROR("block_vector_count only can be [1|2|4|8|16|32].");
    return IndexError_InvalidArgument;
  }
  if (!turbo_quantizer_ &&
      block_vector_count_ * meta_.element_size() % 32 != 0) {
    LOG_ERROR("block_vector_count * element_size not align with 32 bytes.");
    return IndexError_InvalidArgument;
  }
  return 0;
}

int IVFBuilder::prepare_trainer_params(ailego::Params &params) {
  params.set(STRATIFIED_TRAINER_SAMPLE_COUNT, sample_count_);
  params.set(STRATIFIED_TRAINER_SAMPLE_RATIO, sample_ratio_);
  params.set(STRATIFIED_TRAINER_THREAD_COUNT, thread_count_);
  params.set(STRATIFIED_TRAINER_AUTOAUNE, cluster_auto_tuning_);
  if (centroid_num_vec_.empty()) {
    LOG_ERROR("Centroids no specified.");
    return IndexError_InvalidArgument;
  }
  std::string cluster_count = std::to_string(centroid_num_vec_[0]);
  if (centroid_num_vec_.size() > 1) {
    cluster_count +=
        (CENTROID_SEPERATOR + std::to_string(centroid_num_vec_[1]));
  }
  params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, cluster_count);

  for (size_t i = 1; i <= cluster_params_.size(); ++i) {
    std::string level_params_key =
        STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + std::to_string(i);
    auto level_params = cluster_params_[i - 1];
    const std::string scratch =
        params_.get_as_string(PARAM_IVF_BUILDER_BUILD_STORAGE_PATH);
    if (!scratch.empty()) {
      level_params.set(OPTKMEANS_CLUSTER_BUFFERED_STORAGE_PATH,
                       scratch + ".train" + std::to_string(i));
    }
    params.set(level_params_key, level_params);
  }
  params.set(STRATIFIED_TRAINER_CLASS_NAME, cluster_class_);

  return 0;
}

int IVFBuilder::build_label_index(IndexThreads *threads,
                                  const IndexHolder::Pointer &holder) {
  IndexHolder::Iterator::Pointer iter;
  if (const int iter_ret = CreateHolderIterator(holder.get(), &iter);
      iter_ret != 0) {
    LOG_ERROR("Create iterator for holder failed, ret=%d", iter_ret);
    return iter_ret;
  }

  auto task_group = threads->make_group();
  if (!task_group) {
    LOG_ERROR("Failed to create task group");
    return IndexError_Runtime;
  }

  // Keep the backing alive until every submitted task has joined, including
  // iterator errors and allocation failures while submitting a batch.
  ailego::BudgetedMappedBuffer vectors;
  size_t id = 0UL;
  AILEGO_DEFER([&]() {
    task_group->wait_finish();
    stats_.set_built_count(id);
    LOG_INFO("Finished building, total=%zu", id);
  });

  size_t elem_size = holder->element_size();
  if (elem_size == 0) {
    return IndexError_InvalidArgument;
  }
  // Bound copied vectors by bytes, including queued and running batches.
  // A single vector larger than the budget is still allowed to make progress.
  size_t window_size = std::min(
      holder->count(), std::max<size_t>(1, kLabelMemoryBudget / elem_size));
  // A large copy window is optional. Keep enough budget for the label worker
  // when the pool can only admit a smaller batch.
  if (ailego::MemoryLimitPool::get_instance().capacity() != 0) {
    while (window_size && !vectors.try_resize(window_size * elem_size)) {
      window_size /= 2;
    }
  }
  if (vectors.size() != window_size * elem_size)
    vectors.resize_or_throw(window_size * elem_size);
  size_t window_count = 0;
  size_t batch_start = 0;
  for (; iter && iter->is_valid(); iter->next()) {
    if (int ret = err_code_.load()) return ret;
    if (id >= holder->count() || id >= std::numeric_limits<uint32_t>::max()) {
      return IndexError_Mismatch;
    }
    const void *data = iter->data();
    if (iter->status() != 0) {
      return iter->status();
    }
    if (!data) {
      return IndexError_Runtime;
    }
    if (window_size == 0) {
      // Without a copy window, consume this row before advancing the iterator.
      label(static_cast<const char *>(data), elem_size,
            static_cast<uint32_t>(id), 1);
      ++id;
      continue;
    }
    // Iterator data may be transient. Copy into a single reusable mapping
    // instead of allocating and freeing a heap string for every vector.
    std::memcpy(vectors.data() + window_count * elem_size, data, elem_size);
    id++;
    ++window_count;
    const size_t batch_count = window_count - batch_start;
    if (batch_count == kBatchSize || window_count == window_size ||
        id == holder->count()) {
      auto task = ailego::Closure::New(
          this, &IVFBuilder::label, vectors.data() + batch_start * elem_size,
          elem_size, static_cast<uint32_t>(id - batch_count), batch_count);
      task_group->submit(std::move(task));
      batch_start = window_count;
    }
    if (window_count == window_size) {
      task_group->wait_finish();
      window_count = 0;
      batch_start = 0;
    }
    if (!(id & 0xFFFFF)) {
      LOG_INFO("Current built count:%zu", id);
    }
  }
  if (iter && iter->status() != 0) {
    return iter->status();
  }
  if (id != holder->count()) {
    return IndexError_Mismatch;
  }
  task_group->wait_finish();

  return err_code_;
}

int IVFBuilder::validate_borrowed_source(bool check_layout) const {
  if (!stable_source_holder_) {
    return 0;
  }
  if (auto *stable =
          dynamic_cast<StableVectorHolder *>(stable_source_holder_.get())) {
    return stable->validate_stable_data(check_layout);
  }
  return 0;
}

size_t IVFBuilder::label_count(size_t centroid) const {
  return paged_labels_ ? label_offsets_[centroid + 1] - label_offsets_[centroid]
                       : labels_[centroid].size();
}

int IVFBuilder::read_label(size_t centroid, size_t index, uint32_t *id) const {
  if (!id || centroid >= labels_.size() || index >= label_count(centroid))
    return IndexError_OutOfRange;
  if (!paged_labels_) {
    *id = labels_[centroid][index];
    return 0;
  }
  KeyOrderRecord record;
  int ret =
      label_records_.read((label_offsets_[centroid] + index) * sizeof(record),
                          &record, sizeof(record));
  if (ret != 0) return ret;
  if (record.key != centroid) return IndexError_InvalidFormat;
  *id = record.id;
  return 0;
}

IndexHolder::Pointer IVFBuilder::label_holder(size_t centroid) const {
  return std::make_shared<LabelFilteredIndexHolder>(
      holder_, label_count(centroid),
      [this, centroid](size_t index, uint32_t *id) {
        return read_label(centroid, index, id);
      });
}

int IVFBuilder::read_vector(size_t id, uint64_t *key, const void **data) {
  if (source_reader_) {
    return source_reader_->read(id, key, data);
  }
  if (const int valid_ret = validate_borrowed_source(/*check_layout=*/false);
      valid_ret != 0) {
    return valid_ret;
  }
  int ret = holder_->read_key(id, key);
  return ret == 0 ? holder_->read_element(id, &read_buffer_, data) : ret;
}

int IVFBuilder::dump_index(const IndexDumper::Pointer &dumper) {
  AILEGO_DEFER([&]() {
    if (source_reader_) {
      source_reader_->reset();
    }
  });
  if (!source_reader_ && source_holder_) {
    auto *ordinal_holder =
        dynamic_cast<OrdinalAccessHolder *>(source_holder_.get());
    if (!ordinal_holder) {
      return IndexError_Runtime;
    }
    const int reader_ret =
        ordinal_holder->create_ordinal_reader(&source_reader_);
    if (reader_ret != 0) {
      return reader_ret;
    }
    if (!source_reader_) {
      return IndexError_Runtime;
    }
  }
  if (const int valid_ret = validate_borrowed_source(/*check_layout=*/true);
      valid_ret != 0) {
    return valid_ret;
  }
  int ret = 0;
  if (!turbo_quantizer_) {
    ret = check_and_update_major_order(quantized_meta_);
    ivf_check_error_code(ret);
  }

  IndexMeta posting_meta = quantized_meta_;
  posting_meta.mutable_attributes()->erase(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE);
  if (turbo_quantizer_) {
    posting_meta.mutable_attributes()->set(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE,
                                           kIVFTurboFormatVersion);
  }
  IVFDumper::Pointer ivf_dumper = std::make_shared<IVFDumper>(
      posting_meta, dumper, centroid_index_->centroids_count(),
      block_vector_count_, turbo_quantizer_);
  if (!ivf_dumper) {
    LOG_ERROR("Alloc IVFDumper failed");
    return IndexError_NoMemory;
  }

  ret = ivf_dumper->reserve_keys(stats_.built_count());
  ivf_check_error_code(ret);

  //! Dump inverted vectors
  PagedBuildBuffer dumped_ids;
  size_t dumped_count = 0;
  if (store_original_features_ && !quantizers_.empty()) {
    ret = dumped_ids.init(stats_.built_count() * sizeof(uint32_t), 64 * 1024);
    ivf_check_error_code(ret);
  }
  // Read source windows in target posting order. Keep the existing pageable
  // label records and avoid materializing another full set of ordinals.
  constexpr size_t kMaxReadRows = 1024;
  constexpr size_t kReadBudget = 256 * 1024;
  const size_t row_bytes = meta_.element_size();
  auto *batch_reader =
      dynamic_cast<OrdinalAccessHolder::BatchReader *>(source_reader_.get());
  ailego::BudgetedVector<char> code;
  const auto *pq =
      dynamic_cast<const turbo::PqInt8Quantizer *>(turbo_quantizer_.get());
  turbo::PqInt8Quantizer::QuantizeWorkspace pq_workspace;
  if (turbo_quantizer_) {
    code.resize(turbo_quantizer_->quantized_datapoint_vector_length());
  }
  ailego::BudgetedMappedBuffer read_workspace;
  size_t batch_rows = 0;
  uint64_t *batch_keys = nullptr;
  if (batch_reader && batch_reader->supports_batch() && row_bytes != 0 &&
      row_bytes <= kReadBudget) {
    batch_rows =
        std::min<size_t>({kMaxReadRows, stats_.built_count(),
                          kReadBudget / (row_bytes + sizeof(uint64_t))});
    while (batch_rows > 1) {
      const size_t key_offset =
          ailego_align(batch_rows * row_bytes, alignof(uint64_t));
      if (read_workspace.try_resize(key_offset +
                                    batch_rows * sizeof(uint64_t))) {
        batch_keys =
            reinterpret_cast<uint64_t *>(read_workspace.data() + key_offset);
        break;
      }
      batch_rows /= 2;
    }
  }

  std::array<KeyOrderRecord, kMaxReadRows> label_window;
  std::array<uint32_t, kMaxReadRows> ordinals;
  auto read_batch = [&](size_t cid, size_t first, size_t count) -> int {
    const uint32_t *ids;
    if (paged_labels_) {
      const size_t offset =
          (label_offsets_[cid] + first) * sizeof(KeyOrderRecord);
      int status = label_records_.read(offset, label_window.data(),
                                       count * sizeof(KeyOrderRecord));
      if (status != 0) return status;
      for (size_t j = 0; j < count; ++j) {
        if (label_window[j].key != cid) return IndexError_InvalidFormat;
        ordinals[j] = label_window[j].id;
      }
      ids = ordinals.data();
    } else {
      ids = labels_[cid].data() + first;
    }
    return batch_reader->read_batch(count, ids, batch_keys,
                                    read_workspace.data(), row_bytes);
  };
  auto visit_rows = [&](size_t cid, auto consume) -> int {
    const size_t count = label_count(cid);
    size_t first = 0;
    while (first < count) {
      if (batch_keys && count - first > 1) {
        const size_t n = std::min(batch_rows, count - first);
        int status = read_batch(cid, first, n);
        if (status == 0) {
          for (size_t j = 0; j < n; ++j) {
            status =
                consume(batch_keys[j], read_workspace.data() + j * row_bytes);
            if (status != 0) return status;
          }
          first += n;
          continue;
        }
        if (status != IndexError_NotImplemented &&
            status != IndexError_NoMemory)
          return status;
        batch_keys = nullptr;
        read_workspace.clear();
      }
      uint32_t id;
      int status = read_label(cid, first, &id);
      if (status != 0) return status;
      uint64_t key = 0;
      const void *data = nullptr;
      status = read_vector(id, &key, &data);
      if (status != 0) return status;
      status = consume(key, data);
      if (status != 0) return status;
      ++first;
    }
    return 0;
  };

  if (turbo_quantizer_ || quantizers_.empty()) {
    for (size_t i = 0; i < labels_.size(); ++i) {
      ret = visit_rows(i, [&](uint64_t key, const void *data) -> int {
        if (pq) {
          const int status = pq->quantize_data(data, code.data(), pq_workspace);
          if (status != 0) return status;
          data = code.data();
        } else if (turbo_quantizer_) {
          turbo_quantizer_->quantize_data(data, code.data());
          data = code.data();
        }
        return ivf_dumper->dump_inverted_vector(i, key, data);
      });
      ivf_check_error_code(ret);
    }
  } else {
    for (size_t i = 0; i < centroid_index_->centroids_count(); ++i) {
      ailego_assert_with(i < labels_.size(), "Index Overflow");
      auto holder = label_holder(i);
      if (!holder) {
        return IndexError_NoMemory;
      }
      auto quantizer = quantize_by_centroid_ ? quantizers_[i] : quantizers_[0];
      ret = quantizer->transform(holder);
      ivf_check_error_code(ret);

      auto iter = quantizer->result()->create_iterator();
      for (; iter->is_valid(); iter->next()) {
        if (const int valid_ret =
                validate_borrowed_source(/*check_layout=*/false);
            valid_ret != 0) {
          return valid_ret;
        }
        uint32_t id = iter->key();
        if (iter->status() != 0) {
          return iter->status();
        }
        const void *data = iter->data();
        if (iter->status() != 0) {
          return iter->status();
        }
        if (!data) {
          return IndexError_ReadData;
        }
        if (store_original_features_) {
          ret = dumped_ids.write(dumped_count * sizeof(id), &id, sizeof(id));
          ivf_check_error_code(ret);
          ++dumped_count;
        }
        uint64_t key = std::numeric_limits<uint64_t>::max();
        ret = holder_->read_key(id, &key);
        ivf_check_error_code(ret);
        ret = ivf_dumper->dump_inverted_vector(i, key, data);
        ivf_check_error_code(ret);
      }
      if (iter->status() != 0) {
        return iter->status();
      }
    }
  }

  ret = ivf_dumper->dump_inverted_vector_finished();
  ivf_check_error_code(ret);

  ret = ivf_dumper->dump_quantizer_params(quantizers_);
  ivf_check_error_code(ret);

  if (turbo_quantizer_) {
    ret = ivf_dumper->dump_turbo_quantizer(turbo_quantizer_);
    ivf_check_error_code(ret);
  }

  auto centroid_index =
      searcher_centroid_index_ ? searcher_centroid_index_ : centroid_index_;
  ret = ivf_dumper->dump_centroid_index(
      centroid_index->size(), [&](size_t offset, void *out, size_t bytes) {
        return centroid_index->read_dump(offset, out, bytes);
      });
  ivf_check_with_msg(ret, "Failed to dump CentroidIndex");

  if (store_original_features_) {
    if (turbo_quantizer_ || quantizers_.empty()) {
      for (size_t cid = 0; cid < labels_.size(); ++cid) {
        ret = visit_rows(cid, [&](uint64_t, const void *data) {
          return ivf_dumper->dump_original_vector(data, row_bytes);
        });
        ivf_check_error_code(ret);
      }
    } else {
      for (size_t i = 0; i < dumped_count; ++i) {
        uint32_t id = 0;
        ret = dumped_ids.read(i * sizeof(id), &id, sizeof(id));
        ivf_check_error_code(ret);
        uint64_t key = 0;
        const void *data = nullptr;
        ret = read_vector(id, &key, &data);
        ivf_check_error_code(ret);
        ret = ivf_dumper->dump_original_vector(data, row_bytes);
        ivf_check_error_code(ret);
      }
    }
  }

  stats_.set_dumped_count(ivf_dumper->dumped_count());

  return 0;
}

int IVFBuilder::prepare_quantizer(IndexThreads *threads) {
  if (turbo_quantizer_) {
    if (turbo_quantizer_->require_train()) {
      int ret = turbo_quantizer_->train(
          source_holder_ ? source_holder_ : holder_, thread_count_);
      ivf_check_with_msg(ret, "Failed to train Turbo IVF posting quantizer");
    }
    quantized_meta_ = turbo_quantizer_->meta();
    if (quantized_meta_.element_size() !=
        turbo_quantizer_->quantized_datapoint_vector_length()) {
      LOG_ERROR("Turbo IVF posting metadata does not match encoded length");
      return IndexError_Mismatch;
    }
    quantized_meta_.set_quantizer(meta_.quantizer_name(),
                                  meta_.quantizer_revision(),
                                  meta_.quantizer_params());
    quantized_meta_.set_reformer(std::string(), 0, ailego::Params());
    quantized_meta_.set_converter(std::string(), 0, ailego::Params());
    quantized_meta_.set_major_order(IndexMeta::MO_ROW);
    return 0;
  }

  std::string quantizer_name;
  params_.get(PARAM_IVF_BUILDER_QUANTIZER_CLASS, &quantizer_name);
  if (quantizer_name.empty()) {
    return 0;
  }

  //! Prepare Quantizers for inverted index
  ailego::Params quantizer_params;
  params_.get(PARAM_IVF_BUILDER_QUANTIZER_PARAMS, &quantizer_params);
  if (((quantizer_name != kInt8QuantizerName &&
        quantizer_name != kInt4QuantizerName) ||
       meta_.metric_name() != kIPMetricName) &&
      quantize_by_centroid_) {
    LOG_WARN("%s is supported in InnerProduct only",
             PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID.c_str());
    quantize_by_centroid_ = false;
  }
  if (quantizer_name == kInt4QuantizerName && meta_.dimension() & 0x1) {
    LOG_ERROR("Unsupport quantizer=%s for dim=%u", kInt4QuantizerName,
              meta_.dimension());
    return IndexError_Unsupported;
  }

  int ret = 0;
  auto create_and_init_quantizer = [&]() {
    auto quantizer = IndexFactory::CreateConverter(quantizer_name);
    if (!quantizer) {
      LOG_ERROR("Failed to create converter %s", quantizer_name.c_str());
      ret = IndexError_NoExist;
      return IndexConverter::Pointer();
    }
    ret = quantizer->init(meta_, quantizer_params);
    if (ret != 0) {
      LOG_ERROR("Failed to initialize converter %s for %s",
                quantizer_name.c_str(), IndexError::What(ret));
      return IndexConverter::Pointer();
    }
    return quantizer;
  };
  for (size_t i = 0; i < centroid_index_->centroids_count(); ++i) {
    quantizers_.emplace_back(create_and_init_quantizer());
    ivf_check_error_code(ret);
    if (!quantize_by_centroid_) {
      break;
    }
  }

  //! Train the quantizers
  auto train_data = [&](size_t i) {
    try {
      IndexHolder::Pointer holder = holder_;
      size_t idx = 0;
      if (quantize_by_centroid_) {
        holder = label_holder(i);
        if (!holder) {
          record_error(IndexError_NoMemory);
          return;
        }
        idx = i;
      }
      if (holder->count() == 0) {
        return;
      }
      const int status = quantizers_[idx]->train(holder);
      if (status != 0) {
        record_error(status);
        LOG_ERROR("Failed to train converter %s for %s", quantizer_name.c_str(),
                  IndexError::What(status));
      }
    } catch (const std::bad_alloc &) {
      record_error(IndexError_NoMemory);
    }
  };

  auto task_group = threads->make_group();
  if (!task_group) {
    LOG_ERROR("Failed to create task group");
    return IndexError_Runtime;
  }

  AILEGO_DEFER([&] { task_group->wait_finish(); });
  for (size_t i = 0; i < quantizers_.size(); ++i) {
    if (err_code_.load() != 0) {
      task_group->wait_finish();
      return err_code_;
    }
    task_group->submit(ailego::Closure ::New(train_data, i));
  }

  task_group->wait_finish();
  if (int status = err_code_.load()) return status;
  if (quantizers_.size() > 0) {
    quantized_meta_ = quantizers_[0]->meta();
  }

  return 0;
}

INDEX_FACTORY_REGISTER_BUILDER(IVFBuilder);

}  // namespace core
}  // namespace zvec
