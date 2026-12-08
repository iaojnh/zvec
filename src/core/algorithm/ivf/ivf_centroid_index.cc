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
#include "ivf_centroid_index.h"
#include <core/quantizer/quantizer_params.h>
#include <zvec/core/framework/index_framework.h>
#include "algorithm/flat/flat_utility.h"
#include "metric/metric_params.h"
#include "quantizer/distance_quantizer.h"

namespace zvec {
namespace core {

/*! Fake Trainer to supply centroids in bundle
 */
class FakeClusterTrainer : public IndexTrainer {
 public:
  //! Constructor
  FakeClusterTrainer(const IndexMeta &imeta, const IndexBundle::Pointer &bundle)
      : meta_(imeta), bundle_(bundle) {}

  //! Destructor
  ~FakeClusterTrainer() override = default;

 protected:
  //! Initialize Trainer
  int init(const IndexMeta &, const ailego::Params &) override {
    return 0;
  }

  //! Cleanup Trainer
  int cleanup() override {
    return 0;
  }

  //! Train the data
  int train(IndexHolder::Pointer) override {
    return 0;
  }

  //! Train the data
  int train(IndexThreads::Pointer, IndexHolder::Pointer) override {
    return 0;
  }

  //! Load index from file path or dir
  int load(IndexStorage::Pointer) override {
    return 0;
  }

  //! Dump index into file path or dir
  int dump(const IndexDumper::Pointer &) override {
    return 0;
  }

  //! Retrieve Index Meta
  const IndexMeta &meta() const override {
    return meta_;
  }

  //! Retrieve statistics
  const IndexTrainer::Stats &stats() const override {
    return stats_;
  }

  //! Retrieve the output indexes
  IndexBundle::Pointer indexes() const override {
    return bundle_;
  }

 private:
  //! Members
  IndexMeta meta_{};
  Stats stats_{};
  IndexBundle::Pointer bundle_{};
};

/*! Int8QuantizerReformer for InnerProduct Measure
 */
class Int8QuantizerReformer4IP : public IndexReformer {
 public:
  //! Initialize Reformer
  int init(const ailego::Params &) override {
    return 0;
  }

  //! Cleanup Reformer
  int cleanup() override {
    return 0;
  }

  //! Load index from container
  int load(IndexStorage::Pointer) override {
    return 0;
  }

  //! Unload index
  int unload() override {
    return 0;
  }

  //! Transform query
  int transform(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                std::string * /*out*/,
                IndexQueryMeta * /*ometa*/) const override {
#if 0
        size_t dim = qmeta.dimension();
        out->resize(IndexMeta::ElementSizeof(
            IndexMeta::DataType::DT_INT8, dim));
        ometa->set_meta(IndexMeta::DataType::DT_INT8, dim);
        const float *ivec = reinterpret_cast<const float *>(query);
        int8_t *ovec = reinterpret_cast<int8_t *>(&(*out)[0]);
        float abs_max = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            auto abs = std::abs(ivec[i]);
            if (abs > abs_max) {
                abs_max = abs;
            }
        }
        if (abs_max > 0.0f) {
            float scale = 127 / abs_max;
            for (size_t i = 0; i < dim; ++i) {
                ovec[i] = static_cast<int8_t>(std::round(ivec[i] * scale));
            }
        } else {
            std::fill(ovec, ovec + dim, static_cast<int8_t>(1));
        }
        return 0;
#else
    return IndexError_NotImplemented;
#endif
  }

  //! Transform queries
  int transform(const void *query, const IndexQueryMeta &qmeta, uint32_t count,
                std::string *oquery, IndexQueryMeta *ometa) const override {
    size_t dim = qmeta.dimension();
    oquery->resize(count *
                   IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8, dim));
    ometa->set_meta(IndexMeta::DataType::DT_INT8, dim);
    const float *ivec = reinterpret_cast<const float *>(query);
    int8_t *ovec = reinterpret_cast<int8_t *>(&(*oquery)[0]);
    for (size_t q = 0; q < count; ++q) {
      float abs_max = 0.0f;
      const float *in = &ivec[q * dim];
      int8_t *out = &ovec[q * dim];
      for (size_t i = 0; i < dim; ++i) {
        auto abs = std::abs(in[i]);
        if (abs > abs_max) {
          abs_max = abs;
        }
      }
      if (abs_max > 0.0f) {
        float scale = 127 / abs_max;
        for (size_t i = 0; i < dim; ++i) {
          out[i] = static_cast<int8_t>(std::round(in[i] * scale));
        }
      } else {
        std::fill(out, out + dim, static_cast<int8_t>(1));
      }
    }
    return 0;
  }

  //! Normalize results
  int normalize(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                IndexDocumentList & /*result*/) const override {
    return 0;
  }
};

/*! Int4QuantizerReformer for InnerProduct Metric
 */
class Int4QuantizerReformer4IP : public IndexReformer {
 public:
  //! Initialize Reformer
  int init(const ailego::Params &) override {
    return 0;
  }

  //! Cleanup Reformer
  int cleanup() override {
    return 0;
  }

  //! Load index from container
  int load(IndexStorage::Pointer) override {
    return 0;
  }

  //! Unload index
  int unload() override {
    return 0;
  }

  //! Transform query
  int transform(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                std::string * /*out*/,
                IndexQueryMeta * /*ometa*/) const override {
    return IndexError_NotImplemented;
  }

  //! Transform queries
  int transform(const void *query, const IndexQueryMeta &qmeta, uint32_t count,
                std::string *oquery, IndexQueryMeta *ometa) const override {
    if (qmeta.dimension() & 0x1) {
      LOG_ERROR("Unsuuport dim=%u for transform", qmeta.dimension());
      return IndexError_Unsupported;
    }

    size_t dim = qmeta.dimension();
    oquery->resize(count *
                   IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT4, dim));
    ometa->set_meta(IndexMeta::DataType::DT_INT4, dim);
    const float *ivec = reinterpret_cast<const float *>(query);
    uint8_t *ovec = reinterpret_cast<uint8_t *>(&(*oquery)[0]);
    for (size_t q = 0; q < count; ++q) {
      float abs_max = 0.0f;
      float max = -std::numeric_limits<float>::max();
      const float *in = &ivec[q * dim];
      uint8_t *out = &ovec[q * dim / 2];
      for (size_t i = 0; i < dim; ++i) {
        float abs = std::abs(in[i]);
        abs_max = std::max(abs_max, abs);
        max = std::max(max, in[i]);
      }
      if (abs_max > 0.0f) {
        float scale = ((7 * abs_max > 8 * max) ? 8 : 7) / abs_max;
        for (size_t i = 0; i < dim; i += 2) {
          auto v1 = static_cast<int8_t>(std::round(in[i] * scale));
          auto v2 = static_cast<int8_t>(std::round(in[i + 1] * scale));
          out[i / 2] = (static_cast<uint8_t>(v1) << 4) |
                       (static_cast<uint8_t>(v2) & 0xF);
        }
      } else {
        std::fill(out, out + dim / 2, static_cast<uint8_t>(9));
      }
    }
    return 0;
  }

  //! Normalize results
  int normalize(const void * /*query*/, const IndexQueryMeta & /*qmeta*/,
                IndexDocumentList & /*result*/) const override {
    return 0;
  }
};

int IVFCentroidIndex::init(const IndexMeta &meta,
                           const ailego::Params &params) {
  meta_ = meta;

  params.get(PARAM_IVF_BUILDER_OPTIMIZER_CLASS, &builder_class_);
  params.get(PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, &builder_params_);
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER, &searcher_class_);
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER_PARAMS, &searcher_params_);

  return 0;
}

int IVFCentroidIndex::search(const void *query, const IndexQueryMeta &qmeta,
                             size_t count,
                             IndexSearcher::Context::Pointer &ctx) {
  int ret = 0;

  if (reformer_) {
    ailego::BudgetedStringWorkspace workspace;
    const size_t stride =
        std::max<size_t>(qmeta.element_size(), meta_.element_size());
    if (stride && count > SIZE_MAX / stride) return IndexError_Overflow;
    workspace.reserve(count * stride);
    auto &buffer = workspace.value;
    IndexQueryMeta ometa;
    ret = reformer_->transform(query, qmeta, count, &buffer, &ometa);
    if (ret == IndexError_Unsupported || ret == IndexError_NotImplemented) {
      // Cosine reformers normalize one query at a time. Preserve the batch
      // query layout when a centroid transform has no batch implementation.
      buffer.clear();
      const auto *input = static_cast<const char *>(query);
      for (size_t i = 0; i < count; ++i) {
        std::string transformed;
        ret = reformer_->transform(input + i * qmeta.element_size(), qmeta,
                                   &transformed, &ometa);
        if (ret != 0) break;
        buffer.append(transformed);
      }
    }
    if (ret != 0) {
      LOG_ERROR("Failed to transform querys by reformer");
      return ret;
    }
    ret = searcher_->search_impl(buffer.data(), ometa, count, ctx);
  } else {
    ret = searcher_->search_impl(query, qmeta, count, ctx);
  }

  ivf_check_with_msg(ret, "Failed to search in centroid index for %s",
                     IndexError::What(ret));

  return 0;
}

int IVFCentroidIndex::search_nearest_centroid(
    const void *query, size_t len, IndexSearcher::Context::Pointer &context,
    uint32_t *centroid) {
  if (len != meta_.element_size()) return IndexError_InvalidArgument;
  if (!context) {
    context = searcher_->create_context();
    if (!context) return IndexError_NoMemory;
  }
  context->set_topk(1);
  IndexQueryMeta qmeta(meta_.data_type(), meta_.dimension());
  int ret = searcher_->search_impl(query, qmeta, context);
  if (ret != 0) return ret;
  const auto &result = context->result();
  if (result.empty()) return IndexError_Runtime;
  *centroid = static_cast<uint32_t>(result.front().key());
  return 0;
}

int IVFCentroidIndex::transform_and_search_nearest_centroid(
    const void *record, const IndexQueryMeta &rmeta,
    IndexSearcher::Context::Pointer &ctx, uint32_t *id) const try {
  if (!record || !id || !ctx) return IndexError_InvalidArgument;
  *id = kInvalidID;
  int ret = 0;
  if (reformer_) {
    ailego::BudgetedStringWorkspace workspace;
    workspace.reserve(
        std::max<size_t>(rmeta.element_size(), meta_.element_size()));
    auto &buffer = workspace.value;
    IndexQueryMeta ometa;
    ret = reformer_->convert(record, rmeta, &buffer, &ometa);
    if (ret != 0) {
      LOG_ERROR("Failed to transform querys by reformer");
      return ret;
    }
    ret = searcher_->search_impl(buffer.data(), ometa, ctx);
  } else {
    ret = searcher_->search_impl(record, rmeta, ctx);
  }
  if (ret != 0) {
    LOG_ERROR("Failed to search in centroid index for %s",
              IndexError::What(ret));
    return ret;
  }

  if (ctx->result().empty()) return IndexError_Runtime;
  *id = static_cast<uint32_t>(ctx->result()[0].key());
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

IndexHolder::Pointer IVFCentroidIndex::quantize_holder(
    const IndexHolder::Pointer &holder) {
  auto input = holder;
  if (meta_.reformer_name() == kMipsReformerName &&
      meta_.metric_name() == kL2MetricName &&
      (quantizer_class_ == kInt8QuantizerName ||
       quantizer_class_ == kInt4QuantizerName)) {
    //! Reverse for Mips if do convert by integer quantizer
    auto reverse = IndexFactory::CreateConverter(kMipsRevConverterName);
    if (!reverse) {
      LOG_ERROR("Failed to create converter %s", kMipsRevConverterName);
      return nullptr;
    }
    ailego::Params params;
    auto p = meta_.reformer_params();
    params.set(MIPS_REVERSE_CONVERTER_M_VALUE,
               p.get_as_uint32(MIPS_REFORMER_M_VALUE));
    params.set(MIPS_REVERSE_CONVERTER_U_VALUE,
               p.get_as_float(MIPS_REFORMER_U_VALUE));
    params.set(MIPS_REVERSE_CONVERTER_L2_NORM,
               p.get_as_uint32(MIPS_REFORMER_L2_NORM));
    params.set(MIPS_REVERSE_CONVERTER_FORCED_SINGLE_FLOAT,
               p.get_as_float(MIPS_REFORMER_FORCED_HALF_FLOAT));
    int ret = reverse->init(meta_, params);
    if (ret != 0) {
      LOG_ERROR("Fail to init converter %s", kMipsRevConverterName);
      return nullptr;
    }
    ret = IndexConverter::TrainAndTransform(reverse, holder);
    if (ret != 0) {
      LOG_ERROR("Fail to transform converter %s", kMipsRevConverterName);
      return nullptr;
    }
    input = reverse->result();
    meta_ = reverse->meta();
    meta_.set_metric(kIPMetricName, 0, ailego::Params());
    meta_.set_reformer("", 0, ailego::Params());
  }

  auto converter = IndexFactory::CreateConverter(quantizer_class_);
  if (!converter) {
    LOG_ERROR("Failed to create converter %s", quantizer_class_.c_str());
    return nullptr;
  }
  int ret = converter->init(meta_, quantizer_params_);
  if (ret != 0) {
    LOG_ERROR("Fail to init converter %s", quantizer_class_.c_str());
    return nullptr;
  }

  ret = IndexConverter::TrainAndTransform(converter, input);
  if (ret != 0) {
    LOG_ERROR("Fail to tranform converter %s", quantizer_class_.c_str());
    return nullptr;
  }

  meta_ = converter->meta();
  return converter->result();
}

int IVFCentroidIndex::build_index(IndexHolder::Pointer holder,
                                  const IndexDumper::Pointer &dumper,
                                  bool paged) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder(builder_class_);
  if (!builder) {
    LOG_ERROR("Failed to create builder %s", builder_class_.c_str());
    return IndexError_NoExist;
  }

  centroids_count_ = holder->count();

  //! Set default params if not given
  auto count = std::to_string(
      static_cast<size_t>(std::ceil(std::sqrt(centroids_count_ / 10.0))));
  // if (IsHcBuilder(builder_class_) &&
  //     !builder_params_.has(hc::PARAM_HC_BUILDER_CENTROID_COUNT)) {
  //   builder_params_.set(hc::PARAM_HC_BUILDER_CENTROID_COUNT, count);
  // } else if (builder_class_ == "GcBuilder" &&
  //            !builder_params_.has(hc::PARAM_GC_BUILDER_CENTROID_COUNT)) {
  //   builder_params_.set(hc::PARAM_GC_BUILDER_CENTROID_COUNT, count);
  // }
  if (!quantizer_class_.empty()) {
    holder = this->quantize_holder(holder);
    if (!holder) {
      return IndexError_Runtime;
    }
  }

  const auto name = builder_class_.c_str();
  auto params = builder_params_;
  if (paged) params.set(PARAM_FLAT_PAGED_KEY_SORT, true);
  int ret = builder->init(meta_, params);
  ivf_check_with_msg(ret, "%s init failed, ret=%d", name, ret);

  // if (IsHcBuilder(builder_class_) && quantizer_class_.empty()) {
  //   auto trainer = this->prepare_trainer(centroid_list);
  //   ret = trainer ? builder->train(trainer) : builder->train(holder);
  // } else {
  //   ret = builder->train(holder);
  // }

  ret = builder->train(holder);
  ivf_check_with_msg(ret, "%s train failed, ret=%d", name, ret);

  ret = builder->build(holder);
  ivf_check_with_msg(ret, "%s build failed, ret=%d", name, ret);

  ret = builder->dump(dumper);
  ivf_check_with_msg(ret, "%s dump failed, ret=%d", name, ret);

  ret = dumper->close();
  ivf_check_error_code(ret);

  return 0;
}

bool IVFCentroidIndex::reserve_inline_dump(const IndexHolder &holder) try {
  // The default Flat builder writes just the feature, key and mapping rows.
  // Keep its small serialized indexes in memory when the pool can admit them.
  if (builder_class_ != kDefaultBuilder || !quantizer_class_.empty())
    return false;
  constexpr size_t kInlineDumpLimit = 64 * 1024;
  const size_t row_bytes =
      holder.element_size() + sizeof(uint64_t) + sizeof(uint32_t);
  if (holder.count() > kInlineDumpLimit / row_bytes) return false;

  std::string meta_bytes;
  meta_.serialize(&meta_bytes);
  std::string builder_params;
  ailego::Params::SerializeToBuffer(builder_params_, &builder_params);
  // Allow the Flat searcher/builder fields, segment table and alignment as
  // well as the contents serialized from the caller's parameters.
  const size_t metadata_bytes = meta_bytes.size() + builder_params.size() +
                                std::strlen(IndexVersion::Details()) + 1024;
  const size_t row_payload = holder.count() * row_bytes;
  if (metadata_bytes > kInlineDumpLimit - row_payload) return false;

  // Growing the MemoryDumper rope can retain an old and a new allocation
  // until the new buffer contains the full package.
  dump_memory_.add(3 * (row_payload + metadata_bytes));
  return true;
} catch (const std::bad_alloc &) {
  return false;
}

int IVFCentroidIndex::build(const IndexCluster::CentroidList &centroid_list) {
  index_building_ = true;
  auto holder = std::make_shared<CentroidsIndexHolder>(meta_, centroid_list);
  if (holder->count() == 0) {
    LOG_ERROR("No centroids to build");
    return IndexError_InvalidArgument;
  }

  const bool paged = ailego::MemoryLimitPool::get_instance().capacity() != 0 &&
                     !reserve_inline_dump(*holder);
  IndexDumper::Pointer dumper =
      IndexFactory::CreateDumper(paged ? "FileDumper" : "MemoryDumper");
  if (!dumper) {
    LOG_ERROR("Failed to create MemoryDumper");
    return IndexError_NoExist;
  }
  path_ = IVFUtility::GenerateRandomPath(kTempralPathPrefix);
  int ret = 0;
  if (paged) {
    std::string prefix;
    ret = TemporaryBufferStorage::DefaultPrefix("zvec-centroid-index", &prefix);
    if (ret == 0)
      ret = TemporaryBufferStorage::CreateEmpty(prefix, &dump_file_);
    if (ret != 0) return ret;
    // Reuse our exclusively owned file for the standard serialized format.
    ret = dump_file_->storage()->close();
    if (ret != 0) return ret;
    path_ = dump_file_->path();
  }
  ret = dumper->create(path_);
  if (ret != 0) {
    LOG_ERROR("IndexDumper create path %s failed", path_.c_str());
    return ret;
  }
  ret = this->build_index(std::move(holder), dumper, paged);
  ivf_check_error_code(ret);

  if (paged) {
    ailego::File file;
    if (!file.open(path_.c_str(), true, false)) return IndexError_OpenFile;
    size_ = file.size();
    data_ = nullptr;
  } else {
    auto rope = IndexMemory::Instance()->open(path_);
    if (!rope) {
      LOG_ERROR("Open memory path %s failed.", path_.c_str());
      return ret;
    }
    if (rope->count() != 1) {
      LOG_ERROR("Graph Rope block count not equal with 1.");
      return ret;
    }
    (*rope)[0].read(0, &data_, 0);
    size_ = (*rope)[0].size();
    dump_memory_.retain_at_most(2 * size_);
  }
  //! Load the index
  IndexStorage::Pointer container = IndexFactory::CreateStorage(
      paged ? "BufferReadStorage" : "MemoryReadStorage");
  if (!container) {
    LOG_ERROR("Failed to create MemoryReadStorage");
    return IndexError_NoExist;
  }
  ailego::Params storage_params;
  storage_params.set("proxima.buffer.read_storage.warmup_mode", "none");
  ret = container->init(storage_params);
  ivf_check_with_msg(ret, "Failed to initialize MemoryReadStorage for %s",
                     IndexError::What(ret));
  ret = container->open(path_, false);
  ivf_check_with_msg(ret, "Failed to load path in MemoryReadStorage for %s",
                     IndexError::What(ret));

  ailego::Params searcher_params;
  if (!searcher_class_.empty()) {
    searcher_params.set(PARAM_IVF_SEARCHER_OPTIMIZER, searcher_class_);
  }
  if (!searcher_params_.empty()) {
    searcher_params.set(PARAM_IVF_SEARCHER_OPTIMIZER_PARAMS, searcher_params_);
  }
  ret = this->load(container, searcher_params);
  ivf_check_with_msg(ret, "IVFCentroidIndex load failed with %s",
                     IndexError::What(ret));

  return 0;
}

int IVFCentroidIndex::load(const IndexStorage::Pointer &container,
                           const ailego::Params params) {
  if (!container) {
    LOG_ERROR("Invalid container");
    return IndexError_InvalidArgument;
  }

  int ret = IndexHelper::DeserializeFromStorage(container.get(), &meta_);
  if (ret != 0) {
    LOG_ERROR("Failed to deserialize meta from container");
    return ret;
  }

  auto reformer_name = meta_.reformer_name();
  if (!reformer_name.empty()) {
    LOG_DEBUG("Load CentroidIndex with reformer %s, metric %s",
              reformer_name.c_str(), meta_.metric_name().c_str());
    if ((reformer_name == kInt8ReformerName ||
         reformer_name == kInt4ReformerName) &&
        meta_.metric_name() == kIPMetricName) {
      if (reformer_name == kInt8ReformerName) {
        reformer_ = std::make_shared<Int8QuantizerReformer4IP>();
      } else {
        reformer_ = std::make_shared<Int4QuantizerReformer4IP>();
      }
      if (!reformer_) {
        return IndexError_NoMemory;
      }
    } else {
      reformer_ = IndexFactory::CreateReformer(reformer_name);
      if (!reformer_) {
        LOG_ERROR("Failed to create reformer %s", reformer_name.c_str());
        return IndexError_NoExist;
      }
    }
    ret = reformer_->init(meta_.reformer_params());
    ivf_check_with_msg(ret, "Failed to initialize reformer %s",
                       reformer_name.c_str());
  }

  searcher_class_ = meta_.searcher_name();
  {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    contexts_.clear();
  }
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER, &searcher_class_);
  params.get(PARAM_IVF_SEARCHER_OPTIMIZER_PARAMS, &searcher_params_);
  searcher_ = IndexFactory::CreateSearcher(searcher_class_);
  if (!searcher_) {
    LOG_ERROR("Failed to create searcher %s", searcher_class_.c_str());
    return IndexError_Runtime;
  }

  auto searcher_params = meta_.searcher_params();
  searcher_params.merge(searcher_params_);
  // Legacy centroid builders can preserve the input quantizer descriptor
  // without quantizing the stored records. Keep their metric path: injecting
  // a distance quantizer would make Flat require Turbo query metadata.
  auto distance_quantizer =
      meta_.quantizer_name().empty() ? CreateDistanceQuantizer(meta_) : nullptr;
  if (distance_quantizer) {
    ret = searcher_->init(searcher_params, distance_quantizer);
    if (ret == IndexError_NotImplemented)
      ret = searcher_->init(searcher_params);
  } else {
    ret = searcher_->init(searcher_params);
  }
  ivf_check_with_msg(ret, "Failed to initialize searcher %s",
                     searcher_class_.c_str());

  IndexMetric::Pointer metric;
  if (index_building_) {
    // Build assignment uses the index metric rather than its query metric.
    metric = IndexFactory::CreateMetric(meta_.metric_name());
    ivf_assert_with_msg(metric, IndexError_NoExist,
                        "Failed to create metric %s",
                        meta_.metric_name().c_str());
    ret = metric->init(meta_, meta_.metric_params());
    ivf_check_with_msg(ret, "Failed to initialize metric");
  }
  ret = searcher_->load(container, metric);
  ivf_check_with_msg(ret, "Failed to load searcher %s",
                     searcher_class_.c_str());

  return 0;
}

IndexTrainer::Pointer IVFCentroidIndex::prepare_trainer(
    const IndexCluster::CentroidList &centroid_list) {
  IndexCluster::CentroidList level1_centroids;
  bool two_level = false;
  for (auto &it : centroid_list) {
    auto centroid = it;
    if (!centroid.subitems().empty()) {
      two_level = true;
    }
    centroid.mutable_subitems()->clear();
    centroid.mutable_similars()->clear();
    level1_centroids.emplace_back(centroid);
  }
  if (!two_level) {
    return IndexTrainer::Pointer();
  }

  IndexBundle::Pointer bundle;
  IndexCluster::Serialize(meta_, level1_centroids, &bundle);
  return std::make_shared<FakeClusterTrainer>(meta_, bundle);
}

int IVFCentroidIndex::read_dump(size_t offset, void *out, size_t bytes) const {
  if (offset > size_ || bytes > size_ - offset || (!out && bytes))
    return IndexError_InvalidArgument;
  if (!bytes) return 0;
  if (!dump_file_) {
    std::memcpy(out, static_cast<const char *>(data_) + offset, bytes);
    return 0;
  }
  ailego::File file;
  if (!file.open(path_.c_str(), true, false)) return IndexError_OpenFile;
  return file.read(offset, out, bytes) == bytes ? 0 : IndexError_ReadData;
}

}  // namespace core
}  // namespace zvec
