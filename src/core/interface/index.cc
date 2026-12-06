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
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <new>
#include <thread>
#include <magic_enum/magic_enum.hpp>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_storage.h>
#include <zvec/core/interface/index.h>
#include "ailego/pattern/defer.h"
#include "indexes/buffered_input.h"
#include "mixed_reducer/mixed_reducer_params.h"
#include "utility/chunk_read_storage.h"
#include "utility/merge_source_snapshot.h"
#include "utility/utility_params.h"
#if DISKANN_SUPPORTED
#include "algorithm/diskann/diskann_builder.h"
#endif

namespace zvec::core_interface {

namespace {

bool has_group_by_search(const BaseIndexQueryParam::Pointer &search_param) {
  return search_param->group_by_param && search_param->group_by_param->group_by;
}

bool UsesRawFlatFp32(IndexType index_type, const turbo::Quantizer &quantizer) {
  return index_type == IndexType::kFlat &&
         quantizer.type() == turbo::QuantizeType::kFp32 &&
         quantizer.meta().extra_meta_size() == 0;
}

// A multipass training view over merge sources. Decode through each source's
// existing quantizer or reformer, just as the merge reducer does. This lets
// global quantizers train from FP16/UINT8 Flat references without materializing
// an additional full-dataset FP32 copy or adding input types to the quantizers.
class MergeSourceIndexHolder final : public core::IndexHolder {
 public:
  struct Source {
    core::IndexHolder::Pointer holder;
    core::IndexReformer::Pointer reformer;
    std::shared_ptr<turbo::Quantizer> quantizer;
    core::IndexQueryMeta stored_meta;
  };

  class Iterator final : public core::IndexHolder::Iterator {
   public:
    explicit Iterator(MergeSourceIndexHolder *owner) : owner_(owner) {
      advance_to_valid_source();
    }

    const void *data() const override {
      return data_;
    }

    bool is_valid() const override {
      if (owner_->error_ != 0 || !source_iter_) {
        return false;
      }
      const bool valid = source_iter_->is_valid();
      owner_->error_ = source_iter_->status();
      return owner_->error_ == 0 && valid;
    }

    int status() const override {
      return owner_->error_;
    }

    uint64_t key() const override {
      const uint64_t result = source_iter_->key();
      if (owner_->error_ == 0) {
        owner_->error_ = source_iter_->status();
      }
      return result;
    }

    void next() override {
      if (source_iter_) source_iter_->next();
      advance_to_valid_source();
    }

   private:
    void advance_to_valid_source() {
      data_ = nullptr;
      if (owner_->error_ != 0) return;
      while (!source_iter_ || !source_iter_->is_valid()) {
        if (source_iter_ && source_iter_->status() != 0) {
          owner_->error_ = source_iter_->status();
          return;
        }
        source_iter_.reset();
        if (source_index_ >= owner_->sources_.size()) return;
        source_ = &owner_->sources_[source_index_++];
        source_iter_ = source_->holder->create_iterator();
        if (!source_iter_) {
          owner_->error_ = core::IndexError_ReadData;
          return;
        }
      }
      if (source_iter_->status() != 0) {
        owner_->error_ = source_iter_->status();
        return;
      }
      data_ = source_iter_->data();
      if (source_iter_->status() != 0) {
        owner_->error_ = source_iter_->status();
        data_ = nullptr;
        return;
      }
      if (!data_) {
        owner_->error_ = core::IndexError_ReadData;
        return;
      }
      if (source_->quantizer || source_->reformer) {
        decoded_workspace_.reserve(owner_->element_size());
        auto &decoded = decoded_workspace_.value;
        const int ret = source_->quantizer
                            ? source_->quantizer->dequantize(
                                  data_, source_->stored_meta, &decoded)
                            : source_->reformer->revert(
                                  data_, source_->stored_meta, &decoded);
        if (ret != 0) {
          owner_->error_ = ret;
          return;
        }
        if (decoded.size() != owner_->element_size()) {
          owner_->error_ = core::IndexError_Mismatch;
          return;
        }
        data_ = decoded.data();
      }
    }

    MergeSourceIndexHolder *owner_;
    const Source *source_{nullptr};
    size_t source_index_{0};
    core::IndexHolder::Iterator::Pointer source_iter_{};
    ailego::BudgetedStringWorkspace decoded_workspace_;
    const void *data_{nullptr};
  };

  MergeSourceIndexHolder(ailego::BudgetedVector<Source> sources,
                         core::IndexQueryMeta source_meta)
      : sources_(std::move(sources)), source_meta_(std::move(source_meta)) {
    for (const auto &source : sources_) {
      if (source.holder->count() >
          (std::numeric_limits<size_t>::max)() - count_) {
        error_ = core::IndexError_InvalidArgument;
        return;
      }
      count_ += source.holder->count();
    }
  }

  size_t count() const override {
    return count_;
  }
  size_t dimension() const override {
    return source_meta_.dimension();
  }
  core::IndexMeta::DataType data_type() const override {
    return source_meta_.data_type();
  }
  size_t element_size() const override {
    return source_meta_.element_size();
  }
  bool multipass() const override {
    return true;
  }
  core::IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<Iterator>(this);
  }
  int error() const {
    return error_;
  }

 private:
  ailego::BudgetedVector<Source> sources_;
  core::IndexQueryMeta source_meta_;
  size_t count_{0};
  int error_{0};
};

int CreateReformerFromConverterMeta(
    const core::IndexConverter::Pointer &converter,
    core::IndexMeta *proxima_index_meta,
    core::IndexQueryMeta *streamer_vector_meta,
    core::IndexReformer::Pointer *reformer) {
  const auto &meta = converter->meta();
  if (meta.reformer_name().empty()) {
    LOG_ERROR("Trained converter did not provide a reformer");
    return core::IndexError_Runtime;
  }
  *proxima_index_meta = meta;
  streamer_vector_meta->set_meta(meta.data_type(), meta.dimension());
  streamer_vector_meta->set_meta_type(meta.meta_type());
  *reformer = core::IndexFactory::CreateReformer(meta.reformer_name());
  if (!*reformer || (*reformer)->init(meta.reformer_params()) != 0) {
    LOG_ERROR("Failed to create reformer '%s' from converter meta",
              meta.reformer_name().c_str());
    return core::IndexError_Runtime;
  }
  return core::IndexError_Success;
}

}  // namespace

// A deferred dump may need to open another provider on the same source.
// Keep the exact storage and streamer alive after the public handle closes.
struct MergeSourceSession {
  core::IndexStorage::Pointer storage;
  core::IndexStreamer::Pointer streamer;
};

struct IndexContextRegistry {
  struct Slot {
    core::IndexContext::Pointer context;
    size_t users{0};
    uint64_t serial{0};
    core::IndexDocumentList spare_documents;
  };
  using Entry = std::pair<const std::thread::id, Slot>;
  std::map<std::thread::id, Slot, std::less<std::thread::id>,
           ailego::BudgetedAllocator<Entry>>
      slots;
  std::mutex mutex;
  uint64_t last_serial{0};
  std::mutex merge_mutex;
  std::weak_ptr<MergeSourceSession> merge_source;
  bool restore_merge_pipeline{false};

  void erase_idle(const std::thread::id &thread) {
    auto entry = slots.find(thread);
    if (entry != slots.end() && entry->second.users == 0) slots.erase(entry);
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex);
    slots.clear();
  }
};

namespace {
struct ThreadContextRef {
  std::weak_ptr<IndexContextRegistry> registry;
  ~ThreadContextRef() {
    auto current = registry.lock();
    if (current) erase_idle(*current);
  }

  static void erase_idle(IndexContextRegistry &current) {
    std::lock_guard<std::mutex> lock(current.mutex);
    current.erase_idle(std::this_thread::get_id());
  }
};
thread_local std::array<ThreadContextRef,
                        (magic_enum::enum_count<IndexType>() - 1) * 2>
    thread_context_refs;

size_t context_index(IndexType type, bool sparse) {
  return (magic_enum::enum_integer(type) - 1) * 2 + static_cast<size_t>(sparse);
}
}  // namespace

Index::Index() : contexts_(std::make_shared<IndexContextRegistry>()) {}

Index::~Index() = default;

bool Index::needs_source_restore() const {
  return contexts_->restore_merge_pipeline;
}

int Index::initialize_merge_source(const BaseIndexParam &param) {
  const int ret = reset_build_pipeline(param);
  if (ret == 0) {
    contexts_->restore_merge_pipeline = false;
    streamer_needs_init_ = false;
  }
  return ret;
}

core::IndexStreamer::Pointer Index::borrow_merge_source() {
  // Independent merges may start from the same immutable source.
  std::lock_guard<std::mutex> lock(contexts_->merge_mutex);
  auto session = contexts_->merge_source.lock();
  if (!session || session->streamer != streamer_ ||
      session->storage != storage_) {
    session = std::make_shared<MergeSourceSession>();
    session->storage = storage_;
    session->streamer = streamer_;
    contexts_->merge_source = session;
  }
  return core::IndexStreamer::Pointer(session, session->streamer.get());
}

bool Index::init_context() {
  return static_cast<bool>(acquire_context());
}

core::IndexContext::Pointer &Index::acquire_context(bool active) {
  auto &cached =
      thread_context_refs[context_index(param_.index_type, is_sparse_)];
  if (auto current = cached.registry.lock(); current && current != contexts_) {
    // Keep only the current index's idle context for this thread and type.
    ThreadContextRef::erase_idle(*current);
  }
  std::lock_guard<std::mutex> lock(contexts_->mutex);
  auto &slot = contexts_->slots[std::this_thread::get_id()];
  cached.registry = contexts_;
  if (!slot.context && streamer_->create_context_with_status(slot.context) ==
                           core::IndexError_NoMemory) {
    contexts_->slots.erase(std::this_thread::get_id());
    throw std::bad_alloc();
  }
  if (!slot.serial && contexts_->last_serial < UINT64_MAX)
    slot.serial = ++contexts_->last_serial;
  if (active && slot.context && slot.spare_documents.capacity()) {
    auto *documents = slot.context->mutable_result(0);
    if (documents && documents->empty() && !documents->capacity() &&
        documents->get_allocator() == slot.spare_documents.get_allocator())
      documents->swap(slot.spare_documents);
  }
  slot.users += active;
  return slot.context;
}

Index::DocumentBufferReturn Index::document_buffer_return(
    const core::IndexDocumentList &documents) const {
  DocumentBufferReturn target;
  // Only keep small, already charged arrays from ordinary dense IVF.
  if (param_.index_type != IndexType::kIVF || is_sparse_ ||
      !dynamic_cast<const core::ChunkReadStorage *>(storage_.get()) ||
      (param_.quantizer_param &&
       param_.quantizer_param->type != QuantizerType::kNone) ||
      documents.empty() ||
      documents.capacity() > 8192 / sizeof(core::IndexDocument) ||
      documents.get_allocator().process_rss() ||
      !ailego::BudgetedAllocator<core::IndexDocument>::charged(
          documents.data()))
    return target;
  std::lock_guard<std::mutex> lock(contexts_->mutex);
  const auto thread = std::this_thread::get_id();
  auto it = contexts_->slots.find(thread);
  if (it != contexts_->slots.end() && it->second.context) {
    target.registry_ = contexts_;
    target.thread_ = thread;
    target.serial_ = it->second.serial;
  }
  return target;
}

void Index::DocumentBufferReturn::recycle(
    core::IndexDocumentList &documents) const {
  // Payloads can release page pins. Destroy them before acquiring the registry
  // lock.
  documents.clear();
  auto registry = registry_.lock();
  if (!registry || !serial_ || !documents.capacity() ||
      documents.capacity() > 8192 / sizeof(core::IndexDocument) ||
      documents.get_allocator().process_rss() ||
      !ailego::BudgetedAllocator<core::IndexDocument>::charged(
          documents.data()))
    return;
  std::lock_guard<std::mutex> lock(registry->mutex);
  auto it = registry->slots.find(thread_);
  if (it != registry->slots.end() && it->second.serial == serial_ &&
      !it->second.spare_documents.capacity())
    it->second.spare_documents.swap(documents);
}

void Index::release_context() {
  std::lock_guard<std::mutex> lock(contexts_->mutex);
  auto entry = contexts_->slots.find(std::this_thread::get_id());
  if (entry == contexts_->slots.end()) return;
  if (entry->second.users) --entry->second.users;
  auto &cached =
      thread_context_refs[context_index(param_.index_type, is_sparse_)];
  // A nested refiner may switch the thread cache to another index.
  if (!entry->second.users && cached.registry.lock() != contexts_)
    contexts_->slots.erase(entry);
}

// An idle DiskANN context belongs to its index and thread. Active contexts
// are owned by individual calls, including calls made from a query callback.
struct Index::DiskAnnContextRegistry {
  std::mutex mutex;
  std::map<std::thread::id, core::IndexContext::Pointer> idle;
};

struct Index::ThreadDiskAnnContexts {
  std::weak_ptr<DiskAnnContextRegistry> latest;

  void release(const std::shared_ptr<DiskAnnContextRegistry> &registry) {
    std::lock_guard<std::mutex> lock(registry->mutex);
    registry->idle.erase(std::this_thread::get_id());
  }

  ~ThreadDiskAnnContexts() {
    if (auto owner = latest.lock()) release(owner);
  }
};

Index::ThreadDiskAnnContexts &Index::thread_diskann_contexts() {
  thread_local ThreadDiskAnnContexts cache;
  return cache;
}

Index::QueryContext::QueryContext(Index &index) : index_(index) {
  const auto &registry = index_.diskann_contexts_;
  if (!registry) {
    context_ = &index_.acquire_context(true);
    status_ = *context_ ? 0 : core::IndexError_Runtime;
    return;
  }
  auto &cache = Index::thread_diskann_contexts();
  if (auto previous = cache.latest.lock(); previous && previous != registry) {
    cache.release(previous);
  }
  cache.latest = registry;
  {
    std::lock_guard<std::mutex> lock(registry->mutex);
    auto slot = registry->idle.find(std::this_thread::get_id());
    if (slot != registry->idle.end()) diskann_ = std::move(slot->second);
  }
  status_ =
      diskann_ ? 0 : index_.streamer_->create_context_with_status(diskann_);
}

Index::QueryContext::~QueryContext() {
  const auto &registry = index_.diskann_contexts_;
  if (!registry) {
    index_.release_context();
    return;
  }
  if (!reusable_ || !diskann_ || !registry ||
      Index::thread_diskann_contexts().latest.lock() != registry)
    return;
  try {
    std::lock_guard<std::mutex> lock(registry->mutex);
    auto &slot = registry->idle[std::this_thread::get_id()];
    if (!slot) slot = std::move(diskann_);
  } catch (const std::bad_alloc &) {
    // Reuse is optional. The result has already succeeded.
  }
}

int Index::train() {
  if (pending_quantizer_training_ ||
      (turbo_quantizer_ && turbo_quantizer_->requires_original_vectors() &&
       turbo_quantizer_->require_train()))
    return core::IndexError_NoReady;
  is_trained_ = true;
  return 0;
}

BaseIndexParam::Pointer Index::get_param() const {
  return std::make_shared<BaseIndexParam>(param_);
}

bool Index::is_trained() const {
  return is_trained_;
}

uint32_t Index::get_doc_count() const {
  if (buffered_input_ && !is_trained_) return buffered_input_->count();
  if (pending_quantizer_training_) return 0;
  if (streamer_ == nullptr) {
    return -1;
  }
  if (is_sparse_) {
    uint32_t count;
    return streamer_->get_sparse_doc_count(&count) == 0 ? count : UINT32_MAX;
  }
  return streamer_->create_provider()->count();
}

core::IndexStreamer::Pointer Index::index_searcher() {
  return streamer_;
}

core::IndexProvider::Pointer Index::create_index_provider() const {
  if (!is_open_ || pending_quantizer_training_ || !streamer_) return nullptr;
  return streamer_->create_provider();
}

int Index::parse_metric_name(const BaseIndexParam &param) {
  std::string metric_name;
  if (is_sparse_) {
    // only inner product is supported for sparse index
    switch (param.metric_type) {
      case MetricType::kInnerProduct:
        metric_name = "InnerProductSparse";
        break;
      case MetricType::kMIPSL2sq:
        metric_name = "MipsSquaredEuclideanSparse";
        break;
      default:
        LOG_ERROR("Unsupported metric type");
        return core::IndexError_Runtime;
    }
  } else {
    switch (param.metric_type) {
      case MetricType::kL2sq:
        metric_name = "SquaredEuclidean";
        break;
      case MetricType::kInnerProduct:
        metric_name = "InnerProduct";
        break;
      case MetricType::kCosine:
        metric_name = "Cosine";  // This is already the normalizedCosine
        break;
      case MetricType::kMIPSL2sq:
        metric_name = "MipsSquaredEuclidean";
        break;
      default:
        LOG_ERROR("Unsupported metric type");
        return core::IndexError_Runtime;
    }
  }
  // TODO: MIPS need to set some param
  // for streamer open()
  proxima_index_meta_.set_metric(metric_name, 0, ailego::Params());
  return 0;
}

int Index::create_and_init_metric(const BaseIndexParam & /*param*/) {
  auto &metric_name = proxima_index_meta_.metric_name();

  metric_ = core::IndexFactory::CreateMetric(metric_name);
  if (!metric_) {
    LOG_ERROR("Failed to create metric, name %s", metric_name.c_str());
    return core::IndexError_Runtime;
  }
  if (const auto ret = metric_->init(proxima_index_meta_,
                                     proxima_index_meta_.metric_params());
      ret != 0) {
    LOG_ERROR("Failed to create and init metric, name %s, code %d, desc: %s",
              metric_name.c_str(), ret, core::IndexError::What(ret));
    return core::IndexError_Runtime;
  }
  if (metric_->query_metric()) {
    metric_ = metric_->query_metric();
  }

  return core::IndexError_Success;
}

int Index::create_and_init_converter_reformer(
    const QuantizerParam &param, const BaseIndexParam &index_param) {
  ailego::Params converter_params;
  std::string converter_name;
  if (is_sparse_) {
    switch (param.type) {
      case QuantizerType::kNone:
        return core::IndexError_Success;
      case QuantizerType::kFP16:
        converter_name = "HalfFloatSparseConverter";
        break;
      default:
        LOG_ERROR("Unsupported quantizer type: ");
        return core::IndexError_Unsupported;
    }
  } else {
    if (index_param.metric_type == MetricType::kCosine) {
      switch (param.type) {
        case QuantizerType::kNone:
          if (index_param.data_type == DataType::DT_FP16) {
            converter_name = "CosineHalfFloatConverter";
          } else if (index_param.data_type == DataType::DT_FP32) {
            converter_name = "CosineNormalizeConverter";
          } else {
            LOG_ERROR("Unsupported data type: ");
            return core::IndexError_Unsupported;
          }
          break;
        case QuantizerType::kRabitq:
          if (index_param.data_type == DataType::DT_FP32) {
            converter_name = "CosineNormalizeConverter";
          } else {
            LOG_ERROR("Unsupported data type: ");
            return core::IndexError_Unsupported;
          }
          break;
        case QuantizerType::kFP16:
          converter_name = "CosineFp16Converter";
          break;
        case QuantizerType::kInt8:
          converter_name = "CosineInt8Converter";
          break;
        case QuantizerType::kInt4:
          converter_name = "CosineInt4Converter";
          break;
        default:
          LOG_ERROR("Unsupported quantizer type: ");
          return core::IndexError_Unsupported;
      }
    } else {
      switch (param.type) {
        case QuantizerType::kNone:
          return core::IndexError_Success;
        case QuantizerType::kFP16:
          converter_name = "HalfFloatConverter";
          break;
        case QuantizerType::kInt8:
          converter_name = "Int8StreamingConverter";
          break;
        case QuantizerType::kInt4:
          converter_name = "Int4StreamingConverter";
          break;
        case QuantizerType::kRabitq:
          // no converter here
          return 0;
        case QuantizerType::kUniformUint7:
          converter_name = "UniformUint7Converter";
          break;
        case QuantizerType::kUniformUint8:
          converter_name = "UniformUint8Converter";
          break;
        case QuantizerType::kUniformUint4:
          converter_name = "UniformUint4Converter";
          break;
        default:
          LOG_ERROR("Unsupported quantizer type: ");
          return core::IndexError_Unsupported;
      }
    }
  }

  // Pass enable_rotate to converter_params (effective for INT8 and INT4)
  if (param.enable_rotate) {
    if (param.type == QuantizerType::kInt8 ||
        param.type == QuantizerType::kInt4) {
      if (index_param.metric_type == MetricType::kCosine) {
        converter_params.set("cosine.converter.enable_rotate", true);
      } else {
        converter_params.set("integer_streaming.converter.enable_rotate", true);
      }
    } else {
      LOG_ERROR(
          "enable_rotate is only supported for INT8/INT4 quantizer, "
          "but got quantizer type: %d",
          static_cast<int>(param.type));
      return core::IndexError_Unsupported;
    }
  }

  return init_converter_reformer(converter_name, converter_params);
}

int Index::init_pq_quantizer(const QuantizerParam &param,
                             const BaseIndexParam &index_param,
                             std::shared_ptr<turbo::Quantizer> *quantizer) {
  const auto *pq = dynamic_cast<const PqQuantizerParam *>(&param);
  if (!pq || pq->num_chunk <= 0 || pq->num_chunk > index_param.dimension ||
      (pq->num_bits != 4 && pq->num_bits != 8) ||
      (pq->fast_scan &&
       (pq->num_bits != 4 || index_param.index_type != IndexType::kIVF)) ||
      (pq->num_bits == 4 && index_param.dimension % pq->num_chunk != 0) ||
      (pq->enable_rotate && (pq->opq_iter == 0 || pq->opq_pq_iter == 0))) {
    return core::IndexError_InvalidArgument;
  }
  const char *name = pq->fast_scan ? "PqFastQuantizer"
                                   : (pq->num_bits == 4 ? "PqInt4Quantizer"
                                                        : "PqInt8Quantizer");
  ailego::Params params;
  params.set("num_chunk", static_cast<uint32_t>(pq->num_chunk));
  params.set("rotate_type", std::string(pq->enable_rotate ? "opq" : "none"));
  params.set("opq_iter", pq->opq_iter);
  params.set("opq_pq_iter", pq->opq_pq_iter);
  proxima_index_meta_.set_quantizer(name, 0, params);
  *quantizer = core::IndexFactory::CreateQuantizer(name);
  return *quantizer ? (*quantizer)->init(proxima_index_meta_, params)
                    : core::IndexError_NoExist;
}

int Index::init_converter_reformer(const std::string &converter_name,
                                   const ailego::Params &converter_params) {
  proxima_index_meta_.set_converter(converter_name, 0, converter_params);
  converter_ = core::IndexFactory::CreateConverter(converter_name);
  if (converter_ == nullptr ||
      converter_->init(proxima_index_meta_, converter_params) != 0) {
    LOG_ERROR("Failed to create and init converter");
    return core::IndexError_Runtime;
  }

  proxima_index_meta_ = converter_->meta();

  if (!proxima_index_meta_.reformer_name().empty()) {
    reformer_ =
        core::IndexFactory::CreateReformer(proxima_index_meta_.reformer_name());
    if (reformer_ == nullptr ||
        reformer_->init(proxima_index_meta_.reformer_params()) != 0) {
      LOG_ERROR("Failed to create and init reformer");
      return core::IndexError_Runtime;
    }
  }

  streamer_vector_meta_.set_meta(proxima_index_meta_.data_type(),
                                 proxima_index_meta_.dimension());
  streamer_vector_meta_.set_meta_type(proxima_index_meta_.meta_type());

  return core::IndexError_Success;
}

int Index::init(const BaseIndexParam &param) {
  if (param.quantizer_param &&
      param.quantizer_param->type == QuantizerType::kRabitq) {
    switch (param.index_type) {
      case IndexType::kHNSW:
      case IndexType::kIVF:
      case IndexType::kDiskAnn:
        if (param.quantizer_param->enable_rotate) {
          LOG_ERROR("RABITQ does not support additional enable_rotate");
          return core::IndexError_Unsupported;
        }
        break;
      case IndexType::kHNSWRabitq:
      case IndexType::kIVFRabitq:
        break;  // Preserve the dedicated indexes' parameter handling.
      default:
        LOG_ERROR("RABITQ is unsupported for this index type");
        return core::IndexError_Unsupported;
    }
  }
  param_ = param;  // will lose the original type info
  if (param.index_type == IndexType::kDiskAnn && !diskann_contexts_) {
    try {
      diskann_contexts_ = std::make_shared<DiskAnnContextRegistry>();
    } catch (const std::bad_alloc &) {
      return core::IndexError_NoMemory;
    }
  }

  is_sparse_ = param.is_sparse;
  is_huge_page_ = param.is_huge_page;

  proxima_index_meta_.set_meta(param.data_type, param.dimension);
  proxima_index_meta_.set_meta_type(is_sparse_ ? IndexMeta::MetaType::MT_SPARSE
                                               : IndexMeta::MetaType::MT_DENSE);

  input_vector_meta_.set_meta(proxima_index_meta_.data_type(),
                              proxima_index_meta_.dimension());
  input_vector_meta_.set_meta_type(proxima_index_meta_.meta_type());
  streamer_vector_meta_ = input_vector_meta_;


  // when quantizer=int8/int4, the converter.init() will change the metric to
  // QuantizedInteger with params
  if (parse_metric_name(param) != 0) {
    LOG_ERROR("Failed to parse metric name");
    return core::IndexError_Runtime;
  }

  // an absent quantizer param behaves the same as a kNone one
  const auto quantizer_param = param.quantizer_param
                                   ? param.quantizer_param
                                   : std::make_shared<QuantizerParam>();
  if (create_and_init_converter_reformer(*quantizer_param, param) != 0) {
    LOG_ERROR("Failed to create and init converter");
    return core::IndexError_Runtime;
  }

  // must after quantizer handled. e.g., cosine doesn't support int8 quantizer
  if (turbo_quantizer_ == nullptr) {
    if (create_and_init_metric(param) != 0) {
      LOG_ERROR("Failed to create and init metric");
      return core::IndexError_Runtime;
    }
  }

  if (create_and_init_streamer(param) != 0) {
    LOG_ERROR("Failed to create and init streamer");
    return core::IndexError_Runtime;
  }
  return 0;
}


int Index::open_streamer(const StorageOptions &options) {
  if (!pending_quantizer_training_) {
    if (!streamer_) return core::IndexError_NoReady;
    const int ret = streamer_->open(storage_, options.read_only);
    if (ret != 0) return ret;
  }
  return finish_streamer_open(options);
}

int Index::open(const std::string &file_path,
                StorageOptions storage_options) try {
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
  if (is_open_) return core::IndexError_NoReady;
  if (needs_source_restore()) {
    const int ret = initialize_merge_source(*get_param());
    if (ret != 0) return ret;
  }
  bool opened = false;
  // Persisted metadata may replace the entire quantization pipeline. Keep
  // one consistent snapshot, including failures partway through preparation.
  auto previous_reformer = reformer_;
  auto previous_converter = converter_;
  auto previous_metric = metric_;
  auto previous_quantizer = turbo_quantizer_;
  auto previous_params = proxima_index_params_;
  auto previous_meta = proxima_index_meta_;
  const auto previous_input_meta = input_vector_meta_;
  const auto previous_streamer_meta = streamer_vector_meta_;
  const bool previous_pending_training = pending_quantizer_training_;
  ailego::File::Identity created_file;
  AILEGO_DEFER([&] {
    if (!opened) {
      contexts_->clear();
      if (reformer_) reformer_->unload();
      if (streamer_) streamer_->abort_open();
      if (storage_) storage_->close();
      streamer_.reset();
      storage_.reset();
      reformer_ = std::move(previous_reformer);
      converter_ = std::move(previous_converter);
      metric_ = std::move(previous_metric);
      turbo_quantizer_ = std::move(previous_quantizer);
      // Move the owned metadata back without allocating during OOM cleanup.
      proxima_index_params_ = std::move(previous_params);
      proxima_index_meta_ = std::move(previous_meta);
      input_vector_meta_ = previous_input_meta;
      streamer_vector_meta_ = previous_streamer_meta;
      pending_quantizer_training_ = previous_pending_training;
      if (created_file.valid) {
        if (!ailego::File::DeleteIfSame(file_path, created_file)) {
          LOG_ERROR("Failed to remove incomplete index file %s",
                    file_path.c_str());
        }
      }
      streamer_needs_init_ = true;
    }
  });
  if (streamer_needs_init_) {
    int ret = reinitialize_streamer();
    if (ret != 0) return ret;
    streamer_needs_init_ = false;
  }
  ailego::Params storage_params;
  if (storage_options.create_new &&
      storage_options.type == StorageOptions::StorageType::kMMAP &&
      param_.index_type == IndexType::kFlat) {
    // Flat indexes only need a small initial directory. DB segments can keep
    // many Flat blocks open, and each padded directory counts against the
    // shared memory budget. The directory can still grow through splits.
    storage_params.set(core::MMAPFILE_STORAGE_SEGMENT_META_CAPACITY, 4096u);
  }

  storage_params.set(core::MMAPFILE_STORAGE_COPY_ON_WRITE,
                     storage_options.copy_on_write);
  // force_flush must be enabled with copy_on_write so that
  // IndexMapping::flush() actually persists data written via file_.write() to
  // disk; without it, data would be lost. See IndexMapping::flush() in
  // index_mapping.cc.
  storage_params.set(core::MMAPFILE_STORAGE_FORCE_FLUSH,
                     storage_options.copy_on_write);

  switch (storage_options.type) {
    case StorageOptions::StorageType::kMMAP: {
      const char *storage_name =
          storage_options.read_only ? "MMapFileReadStorage" : "MMapFileStorage";
      storage_ = core::IndexFactory::CreateStorage(storage_name);
      if (storage_ == nullptr) {
        LOG_ERROR("Failed to create %s", storage_name);
        return core::IndexError_Runtime;
      }
      int ret = storage_->init(storage_params);
      if (ret != 0) {
        LOG_ERROR("Failed to init %s, path: %s, err: %s", storage_name,
                  file_path.c_str(), core::IndexError::What(ret));
        return ret;
      }
      break;
    }
    case StorageOptions::StorageType::kBufferPool: {
      storage_ = core::IndexFactory::CreateStorage("BufferStorage");
      if (storage_ == nullptr) {
        LOG_ERROR("Failed to create BufferStorage");
        return core::IndexError_Runtime;
      }
      int ret = storage_->init(storage_params);
      if (ret != 0) {
        LOG_ERROR("Failed to init BufferStorage, path: %s, err: %s",
                  file_path.c_str(), core::IndexError::What(ret));
        return ret;
      }
      break;
    }
    default:
      LOG_ERROR("Unsupported storage type");
      return core::IndexError_Unsupported;
  }

  const core::IndexStorage::OpenOptions open_options{
      storage_options.create_new, storage_options.read_only, &created_file,
      /*defer_publication=*/true};
  const bool read_only_mmap =
      storage_options.type == StorageOptions::StorageType::kMMAP &&
      storage_options.read_only;
  int ret = read_only_mmap ? storage_->open(file_path, false)
                           : storage_->open(file_path, open_options);
  if (ret != 0) {
    LOG_ERROR("Failed to open storage, path: %s, err: %s", file_path.c_str(),
              core::IndexError::What(ret));
    return ret;
  }
  ret = prepare_streamer_open(storage_options);
  if (ret != 0) {
    return ret;
  }
  ret = open_streamer(storage_options);
  if (ret != 0) {
    LOG_ERROR("Failed to open streamer, path: %s, ret=%d", file_path.c_str(),
              ret);
    return ret;
  }

  ret = storage_->publish_creation();
  if (ret != 0) return ret;
  opened = true;
  is_open_ = true;
  is_read_only_ = storage_options.read_only;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int Index::finish_streamer_open(const StorageOptions &storage_options) {
  // If a converter exists but reformer was not created during init() because
  // its params are only available after training, create it now from the
  // persisted meta loaded by the streamer. When there is no converter
  // (QuantizerType::kNone), reformer_ is nullptr by design.
  if (converter_ != nullptr && reformer_ == nullptr) {
    const auto &meta = streamer_->meta();
    if (meta.reformer_name().empty()) {
      if (!storage_options.create_new) {
        LOG_ERROR(
            "Index::open: converter exists but reformer not initialized and "
            "no reformer in persisted meta");
        return core::IndexError_Runtime;
      }
      // Global quantizers learn their parameters from merge sources after
      // the empty target is opened.
    } else {
      reformer_ = core::IndexFactory::CreateReformer(meta.reformer_name());
      if (!reformer_ || reformer_->init(meta.reformer_params()) != 0) {
        LOG_ERROR("Failed to create reformer '%s' from persisted meta",
                  meta.reformer_name().c_str());
        return core::IndexError_Runtime;
      }
    }
  }

  // converter/reformer/metric are created in IndexFactory::CreateIndex
  // TODO: init

  // Load reformer data from storage (e.g., rotation matrix for
  // IntegerStreaming)
  if (reformer_ != nullptr) {
    // When building a new index, dump converter state (e.g., rotator) to
    // storage so the reformer can load it.  This is needed for
    // enable_rotate with INT8 quantization.
    if (storage_options.create_new && converter_ != nullptr) {
      if (converter_->dump_to_storage(storage_) != 0) {
        LOG_ERROR("Failed to dump converter to storage, path: %s",
                  storage_->file_path().c_str());
        return core::IndexError_Runtime;
      }
    }
    const int ret = reformer_->load(storage_);
    if (ret != 0) {
      LOG_ERROR("Failed to load reformer, path: %s",
                storage_->file_path().c_str());
      return ret;
    }
  }

  // Flat admits its worker context when the first operation needs it.
  // Opening a storage handle alone does not need query scratch.
  if (!pending_quantizer_training_ && param_.index_type != IndexType::kFlat &&
      !init_context()) {
    LOG_ERROR("Failed to init context");
    return core::IndexError_Runtime;
  }

  return 0;
}

int Index::load_streamer() {
  int ret = streamer_->open(storage_);
  if (ret != 0) return ret;
  return reformer_ ? reformer_->load(storage_) : 0;
}

int Index::reset_build_pipeline(const BaseIndexParam &param) {
  // The previous file may have supplied trained quantizer parameters or an
  // encoding different from the configured input. A new build starts from
  // the original parameters, without holding parts of that previous pipeline.
  builder_.reset();
  streamer_.reset();
  converter_.reset();
  reformer_.reset();
  metric_.reset();
  turbo_quantizer_.reset();
  pending_quantizer_training_ = false;
  proxima_index_meta_ = core::IndexMeta{};
  return init(param);
}

int Index::open_trained_storage(const std::string &path) try {
  bool loaded = false;
  AILEGO_DEFER([&] {
    if (!loaded) {
      if (reformer_) reformer_->unload();
      if (streamer_) streamer_->close();
      if (storage_) storage_->close();
    }
  });
  if (!storage_ || !streamer_) return core::IndexError_NoReady;
  int ret = storage_->open(path, false);
  if (ret != 0) return ret;
  ret = load_streamer();
  if (ret != 0) return ret;
  loaded = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int Index::close() {
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }

  const bool abandon_build =
      !is_trained_ && (pending_quantizer_training_ || buffered_input_ ||
                       pending_merge_output_ ||
                       param_.index_type == IndexType::kIVF ||
                       param_.index_type == IndexType::kIVFRabitq ||
                       param_.index_type == IndexType::kDiskAnn);
  // Release idle pages and workspaces before flush needs budget. If flush
  // fails, the open index can recreate its query contexts on demand.
  contexts_->clear();
  if (diskann_contexts_) {
    std::lock_guard<std::mutex> lock(diskann_contexts_->mutex);
    diskann_contexts_->idle.clear();
  }
  if (!is_read_only_ && !abandon_build) {
    const int ret = flush();
    if (ret != 0) return ret;
  }

  streamer_needs_init_ = true;

  if (abandon_build) {
    // No final search index has been opened yet. Closing abandons the build;
    // drop builder readers first, then release input even if a holder still
    // references it. Failed train/dump alone deliberately retains this input.
    builder_.reset();
    converter_.reset();
    release_build_input();
    if (reformer_) reformer_->unload();
    if (buffered_input_) buffered_input_->clear();
    buffered_input_.reset();
    pending_merge_output_.reset();
    const int cleanup_ret = streamer_ ? streamer_->cleanup() : 0;
    const int close_ret = storage_->close();
    is_open_ = false;
    return cleanup_ret != 0 ? cleanup_ret : close_ret;
  }

  {
    std::lock_guard<std::mutex> lock(contexts_->merge_mutex);
    if (auto session = contexts_->merge_source.lock();
        session && session->streamer == streamer_ &&
        session->storage == storage_) {
      contexts_->restore_merge_pipeline = true;
      contexts_->merge_source.reset();
      streamer_.reset();
      storage_.reset();
      reformer_.reset();
      converter_.reset();
      turbo_quantizer_.reset();
      is_open_ = false;
      return 0;
    }
  }

  const int cleanup_ret = streamer_->cleanup();
  if (reformer_) reformer_->unload();
  const int close_ret = storage_->close();
  is_open_ = false;
  return cleanup_ret != 0 ? cleanup_ret : close_ret;
}

int Index::flush() {
  if (pending_quantizer_training_) return core::IndexError_NoReady;
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }

  if (is_read_only_) {
    LOG_ERROR("Cannot flush read-only index");
    return core::IndexError_Runtime;
  }

  if (buffered_input_ && !is_trained_) return buffered_input_->flush();
  if (const int ret = streamer_->flush(0); ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to flush streamer");
    return ret;
  }
  if (const int ret = storage_->flush(); ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to flush storage");
    return ret;
  }
  return 0;
}

bool Index::is_dirty() const {
  if (!storage_) {
    return false;
  }
  return storage_->is_dirty();
}

int Index::fetch(const uint32_t doc_id, VectorDataBuffer *vector_data_buffer) {
  if (pending_quantizer_training_) return core::IndexError_NoReady;
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }
  if (is_sparse_) {
    return _sparse_fetch(doc_id, vector_data_buffer);
  }
  return _dense_fetch(doc_id, vector_data_buffer);
}

int Index::add(const VectorData &vector_data, uint32_t doc_id) {
  return add_impl(vector_data, doc_id, nullptr);
}

int Index::prepare_add(
    const VectorData &vector_data, uint32_t doc_id,
    std::unique_ptr<core::IndexStreamer::PreparedAdd> *prepared) {
  if (!prepared) return core::IndexError_InvalidArgument;
  prepared->reset();
  return add_impl(vector_data, doc_id, prepared);
}

int Index::add_impl(
    const VectorData &vector_data, uint32_t doc_id,
    std::unique_ptr<core::IndexStreamer::PreparedAdd> *prepared) try {
  if (pending_quantizer_training_) return core::IndexError_NoReady;
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }

  if (is_read_only_) {
    LOG_ERROR("Cannot add to read-only index");
    return core::IndexError_Runtime;
  }

  auto &context = acquire_context(true);
  AILEGO_DEFER([&] { release_context(); });
  if (!context) {
    LOG_ERROR("Failed to acquire context");
    return core::IndexError_Runtime;
  }

  AILEGO_DEFER([&] { context->reset(); });
  int ret = 0;
  if (is_sparse_) {
    ret = _sparse_add(vector_data, doc_id, context, prepared);
  } else {
    ret = _dense_add(vector_data, doc_id, context, prepared);
  }
  return ret;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int Index::add_with_source(const VectorData & /*vector*/, uint32_t /*doc_id*/,
                           const core::VectorSource & /*src*/) {
  LOG_ERROR("AddWithSource is not supported by this index type");
  return core::IndexError_Unsupported;
}

int Index::search_with_source(
    const VectorData & /*query*/,
    const BaseIndexQueryParam::Pointer & /*search_param*/,
    const core::VectorSource & /*src*/, SearchResult * /*result*/) {
  LOG_ERROR("SearchWithSource is not supported by this index type");
  return core::IndexError_Unsupported;
}

int Index::search(const VectorData &vector_data,
                  const BaseIndexQueryParam::Pointer &search_param,
                  SearchResult *output) {
  if (!output || !search_param) return core::IndexError_InvalidArgument;
  // The query may borrow a vector from the previous output. Keep it alive
  // through normalization/decoding, then replace the whole result atomically.
  SearchResult pending;
  SearchResult *result = &pending;
  bool completed = false;
  AILEGO_DEFER([&] {
    if (completed)
      output->swap(pending);
    else if (!diskann_contexts_)
      output->clear();
  });
  try {
    if (!is_open_) {
      LOG_ERROR("Index is not open");
      return core::IndexError_Runtime;
    }

    const bool has_group_by = has_group_by_search(search_param);
    if (has_group_by && !supports_group_by()) {
      LOG_ERROR("group_by search is not supported for this index type");
      return core::IndexError_Unsupported;
    }

    if (search_param->refiner_param != nullptr && has_group_by) {
      LOG_ERROR("group_by search is not supported with refiner");
      return core::IndexError_Unsupported;
    }

    if (!is_trained_) {
      const int ret = this->train();
      if (ret != 0) return ret;
    }

    QueryContext acquired(*this);
    auto &context = acquired.get();
    if (acquired.status() != 0 || !context) return acquired.status();

    // Successful output retains its reservation after the context is reset.
    AILEGO_DEFER([&] {
      context->reset();
      // This interface owns one query per call. Lower-level reset() keeps
      // configured filters for callers reusing a context directly.
      context->reset_filter();
      context->reset_group_by();
    });
    int prepare_ret = _prepare_for_search(vector_data, search_param, context);
    if (prepare_ret != 0) {
      LOG_ERROR("Failed to prepare for search");
      return prepare_ret;
    }

    if (is_sparse_) {
      int ret = _sparse_search(vector_data, search_param, result, context);
      acquired.keep_on_success(ret);
      completed = ret == 0;
      return ret;
    }

    // dense supports refiner, but sparse doesn't
    int ret = 0;
    if (search_param->refiner_param == nullptr) {
      ret = _dense_search(vector_data, search_param, result, context);
    } else {
      auto &reference_index = search_param->refiner_param->reference_index;
      if (reference_index == nullptr) {
        LOG_ERROR("Reference index is not set");
        return core::IndexError_Runtime;
      }
      if (reference_index->param_.index_type != IndexType::kFlat &&
          reference_index->param_.index_type != IndexType::kIVF) {
        LOG_ERROR("Reference index must be Flat or IVF");
        return core::IndexError_Runtime;
      }

      const int coarse_topk = _get_coarse_search_topk(search_param);
      if (coarse_topk < 0) {
        return coarse_topk;
      }
      context->set_topk(coarse_topk);
      context->set_fetch_vector(false);  // no need to fetch vector
      ailego::BudgetedStringWorkspace transformed_vector;
      const void *query = nullptr;
      core::IndexQueryMeta query_meta;
      ret = _prepare_dense_query(vector_data, &transformed_vector, &query,
                                 &query_meta);
      if (ret != 0) {
        return ret;
      }
      // Refine replaces the coarse scores; only candidate membership and order
      // cross this boundary, not document/vector materialization or
      // normalization.
      ailego::MemoryReservation candidate_memory;
      candidate_memory.add_array(static_cast<size_t>(coarse_topk),
                                 sizeof(uint64_t));
      std::vector<std::vector<uint64_t>> keys(1);
      keys[0].reserve(coarse_topk);
      ret = _execute_dense_search(query, query_meta, search_param, context,
                                  &keys[0]);
      if (ret != 0) {
        LOG_ERROR("Failed to search");
        return ret;
      }
      ret = reference_index->_refine_dense_candidates(vector_data, search_param,
                                                      keys, result);
    }
    acquired.keep_on_success(ret);
    completed = ret == 0;
    return ret;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  }
}


int Index::_dense_fetch(const uint32_t doc_id,
                        VectorDataBuffer *vector_data_buffer) try {
  core::IndexStorage::MemoryBlock vector_block;
  int ret = streamer_->get_vector_by_id(doc_id, vector_block);
  if (ret != 0) {
    LOG_ERROR("Failed to fetch vector, doc_id: %u", doc_id);
    return ret;
  }
  const void *vector = vector_block.data();

  DenseVectorBuffer dense_vector_buffer;
  std::string &out_vector_buffer = dense_vector_buffer.data;
  // for int4, unit_size * dim != element_size
  dense_vector_buffer.reserve(
      std::max<size_t>(input_vector_meta_.element_size(),
                       size_t{input_vector_meta_.dimension()} * sizeof(float)));
  out_vector_buffer.resize(input_vector_meta_.element_size());

  if (turbo_quantizer_ != nullptr) {
    // Decode the quantizer's stored layout back to the original vector format.
    ret = turbo_quantizer_->dequantize(vector, streamer_vector_meta_,
                                       &out_vector_buffer);
    if (ret != 0) {
      LOG_ERROR("Failed to dequantize vector");
      return ret;
    }
  } else if (reformer_ != nullptr) {
    ret = reformer_->revert(vector, streamer_vector_meta_, &out_vector_buffer);
    if (ret != 0) {
      LOG_ERROR("Failed to convert vector");
      return ret;
    }
  } else {
    out_vector_buffer.assign(
        static_cast<const char *>(vector),
        input_vector_meta_.dimension() * input_vector_meta_.unit_size());
  }
  vector_data_buffer->vector_buffer = std::move(dense_vector_buffer);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}


int Index::_sparse_fetch(const uint32_t doc_id,
                         VectorDataBuffer *vector_data_buffer) try {
  core::IndexSparseDocument decoded;
  const int ret = streamer_->get_sparse_vector_by_id(doc_id, decoded);
  if (ret != core::IndexError_NotImplemented) {
    if (ret != 0) return ret;
    if (reformer_ != nullptr) {
      core::IndexSparseDocument reverted;
      reverted.reserve_sparse_buffers(
          decoded.sparse_indices().size(),
          size_t{decoded.sparse_count()} * input_vector_meta_.unit_size());
      *reverted.mutable_sparse_count() = decoded.sparse_count();
      *reverted.mutable_sparse_indices() = decoded.sparse_indices();
      const int error = reformer_->revert(
          decoded.sparse_count(),
          reinterpret_cast<const uint32_t *>(decoded.sparse_indices().data()),
          decoded.sparse_values().data(), streamer_vector_meta_,
          reverted.mutable_sparse_values());
      if (error != 0) return error;
      decoded = std::move(reverted);
    }
    vector_data_buffer->vector_buffer = SparseVectorBuffer(std::move(decoded));
    return 0;
  }

  SparseVectorBuffer sparse_vector_buffer;

  const int fetch_ret = streamer_->get_sparse_vector_by_id(
      doc_id, &sparse_vector_buffer.count, &sparse_vector_buffer.indices,
      &sparse_vector_buffer.values);
  if (fetch_ret != 0) {
    LOG_ERROR("Failed to fetch vector, doc_id: %u", doc_id);
    return fetch_ret;
  }

  if (reformer_ != nullptr) {
    std::string reverted_sparse_values_buffer;
    const int revert_ret = reformer_->revert(
        sparse_vector_buffer.count, sparse_vector_buffer.get_indices(),
        sparse_vector_buffer.get_values(), streamer_vector_meta_,
        &reverted_sparse_values_buffer);
    if (revert_ret != 0) {
      LOG_ERROR("Failed to convert vector");
      return revert_ret;
    }
    sparse_vector_buffer.values = std::move(reverted_sparse_values_buffer);
  }
  vector_data_buffer->vector_buffer = std::move(sparse_vector_buffer);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int Index::_dense_add(
    const VectorData &vector_data, uint32_t doc_id,
    core::IndexContext::Pointer &context,
    std::unique_ptr<core::IndexStreamer::PreparedAdd> *prepared) {
  if (!std::holds_alternative<DenseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const DenseVector &dense_vector = std::get<DenseVector>(vector_data.vector);
  const auto write = [&](const void *data, const core::IndexQueryMeta &meta) {
    return prepared ? streamer_->prepare_add_with_id(doc_id, data, meta,
                                                     context, prepared)
                    : streamer_->add_with_id_impl(doc_id, data, meta, context);
  };
  if (turbo_quantizer_ != nullptr) {
    const size_t encoded_bytes =
        turbo_quantizer_->quantized_datapoint_vector_length();
    auto *new_vector = context->mutable_features(encoded_bytes);
    core::IndexQueryMeta new_meta;
    if (turbo_quantizer_->requires_original_vectors()) {
      const int ret = turbo_quantizer_->quantize_datapoint(
          dense_vector.data, input_vector_meta_, new_vector, &new_meta);
      if (ret != 0) {
        LOG_ERROR("Failed to quantize vector with turbo quantizer");
        return ret;
      }
    } else {
      new_vector->resize(encoded_bytes);
      turbo_quantizer_->quantize_data(dense_vector.data, new_vector->data());
      new_meta = streamer_vector_meta_;
    }
    const int ret = write(new_vector->data(), new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to add vector");
      return ret;
    }
    return 0;
  }
  if (reformer_ != nullptr) {
    core::IndexQueryMeta new_meta;
    auto *new_vector = context->mutable_features(
        std::max<size_t>(input_vector_meta_.element_size(),
                         streamer_vector_meta_.element_size()));
    int ret;
    ret = reformer_->convert(dense_vector.data, input_vector_meta_, new_vector,
                             &new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to convert vector");
      return prepared || ret == core::IndexError_NoMemory
                 ? ret
                 : core::IndexError_Runtime;
    }
    ret = write(new_vector->data(), new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to add vector");
      return prepared || ret == core::IndexError_NoMemory
                 ? ret
                 : core::IndexError_Runtime;
    }
  } else {
    int ret = write(dense_vector.data, input_vector_meta_);
    if (ret != 0) {
      LOG_ERROR("Failed to add vector");
      return prepared || ret == core::IndexError_NoMemory
                 ? ret
                 : core::IndexError_Runtime;
    }
  }
  return 0;
}


int Index::_sparse_add(
    const VectorData &vector_data, uint32_t doc_id,
    core::IndexContext::Pointer &context,
    std::unique_ptr<core::IndexStreamer::PreparedAdd> *prepared) {
  if (!std::holds_alternative<SparseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const SparseVector &sparse_vector =
      std::get<SparseVector>(vector_data.vector);

  const auto write = [&](const void *values, const core::IndexQueryMeta &meta) {
    return prepared
               ? streamer_->prepare_add_with_id(doc_id, sparse_vector.count,
                                                sparse_vector.get_indices(),
                                                values, meta, context, prepared)
               : streamer_->add_with_id_impl(doc_id, sparse_vector.count,
                                             sparse_vector.get_indices(),
                                             values, meta, context);
  };

  if (reformer_ != nullptr) {
    ailego::BudgetedStringWorkspace sparse_workspace;
    sparse_workspace.reserve(size_t{sparse_vector.count} *
                             std::max(input_vector_meta_.unit_size(),
                                      streamer_vector_meta_.unit_size()));
    auto &converted_sparse_values_buffer = sparse_workspace.value;
    core::IndexQueryMeta new_meta;
    int ret;
    ret = reformer_->convert(sparse_vector.count, sparse_vector.get_indices(),
                             sparse_vector.get_values(), input_vector_meta_,
                             &converted_sparse_values_buffer, &new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to convert vector");
      return prepared || ret == core::IndexError_NoMemory
                 ? ret
                 : core::IndexError_Runtime;
    }
    ret = write(converted_sparse_values_buffer.data(), new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to add vector");
      return prepared || ret == core::IndexError_NoMemory
                 ? ret
                 : core::IndexError_Runtime;
    }
  } else {
    int ret = write(sparse_vector.get_values(), input_vector_meta_);
    if (ret != 0) {
      LOG_ERROR("Failed to add vector");
      return prepared || ret == core::IndexError_NoMemory
                 ? ret
                 : core::IndexError_Runtime;
    }
  }
  return 0;
}


int Index::_dense_search(const VectorData &vector_data,
                         const BaseIndexQueryParam::Pointer &search_param,
                         SearchResult *result,
                         core::IndexContext::Pointer &context) {
  ailego::BudgetedStringWorkspace transformed_vector;
  const void *query = nullptr;
  core::IndexQueryMeta query_meta;
  int ret = _prepare_dense_query(vector_data, &transformed_vector, &query,
                                 &query_meta);
  if (ret != 0) return ret;
  ret = _execute_dense_search(query, query_meta, search_param, context);
  if (ret != 0) return ret;
  return _collect_dense_result(vector_data, query_meta, search_param, result,
                               context);
}

int Index::_prepare_dense_query(
    const VectorData &vector_data,
    ailego::BudgetedStringWorkspace *query_workspace,
    const void **prepared_query, core::IndexQueryMeta *prepared_meta) {
  if (!std::holds_alternative<DenseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const DenseVector &dense_vector = std::get<DenseVector>(vector_data.vector);
  *prepared_query = dense_vector.data;
  // The raw FP32 Flat layout already matches the original query bytes.
  if (turbo_quantizer_ &&
      UsesRawFlatFp32(param_.index_type, *turbo_quantizer_)) {
    *prepared_meta = input_vector_meta_;
    prepared_meta->set_meta(core::IndexMeta::DT_FP32,
                            input_vector_meta_.dimension(),
                            static_cast<uint32_t>(turbo_quantizer_->type()), 0);
    return 0;
  }
  if (turbo_quantizer_ || reformer_) {
    size_t bytes = std::max<size_t>(input_vector_meta_.element_size(),
                                    streamer_vector_meta_.element_size());
    bytes =
        std::max(bytes, size_t{std::max(input_vector_meta_.dimension(),
                                        streamer_vector_meta_.dimension())} *
                            sizeof(float));
    if (turbo_quantizer_)
      bytes =
          std::max(bytes, turbo_quantizer_->quantized_query_vector_length());
    query_workspace->reserve(bytes);
  }
  auto *query_storage = &query_workspace->value;
  // A streamer may replace an incompatible pooled context before searching.
  // Keep the transformed query in caller-owned storage so its data remains
  // valid after this helper returns and throughout the complete search call.
  // Check if need to transform feature
  *prepared_meta = input_vector_meta_;
  if (turbo_quantizer_ != nullptr) {
    const int ret = turbo_quantizer_->quantize(
        dense_vector.data, input_vector_meta_, query_storage, prepared_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to quantize query with turbo quantizer");
      return ret;
    }
    *prepared_query = query_storage->data();
  } else if (reformer_ != nullptr) {
    const int ret = reformer_->transform(dense_vector.data, input_vector_meta_,
                                         query_storage, prepared_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to transform vector");
      return ret;
    }
    *prepared_query = query_storage->data();
  }
  return 0;
}

int Index::_execute_dense_search(
    const void *vector, const core::IndexQueryMeta &new_meta,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context,
    std::vector<uint64_t> *candidate_keys) {
  if (candidate_keys) candidate_keys->clear();
  if (search_param->bf_keys() != nullptr) {
    const int ret = streamer_->search_bf_by_keys_impl(
        vector, *search_param->bf_keys(), new_meta, context);
    if (ret != 0) {
      LOG_ERROR("Failed to search_bf_by_p_keys_impl vector");
      return ret;
    }
  } else if (search_param->is_linear) {
    const int ret = streamer_->search_bf_impl(vector, new_meta, 1, context);
    if (ret != 0) {
      LOG_ERROR("Failed to search vector");
      return ret;
    }
  } else if (candidate_keys) {
    return streamer_->search_candidates_impl(vector, new_meta, *candidate_keys,
                                             context);
  } else {
    const int ret = streamer_->search_impl(vector, new_meta, 1, context);
    if (ret != 0) {
      LOG_ERROR("Failed to search vector");
      return ret;
    }
  }

  if (candidate_keys) {
    const auto &documents = context->result();
    candidate_keys->reserve(documents.size());
    for (const auto &document : documents) {
      candidate_keys->push_back(document.key());
    }
  }
  return 0;
}

int Index::_refine_dense_candidates(
    const VectorData &vector_data,
    const BaseIndexQueryParam::Pointer &search_param,
    const std::vector<std::vector<uint64_t>> &keys, SearchResult *result) {
  if (param_.use_external_vector) return core::IndexError_Unsupported;
  if (!is_open_ || is_sparse_) {
    LOG_ERROR("Reference index must be open and dense");
    return core::IndexError_Runtime;
  }
  if (!is_trained_) {
    const int ret = this->train();
    if (ret != 0) return ret;
  }

  auto &context = acquire_context(true);
  AILEGO_DEFER([&] { release_context(); });
  if (!context) return core::IndexError_Runtime;
  AILEGO_DEFER([&] { context->reset(); });
  context->set_topk(search_param->topk);
  context->set_fetch_vector(search_param->fetch_vector);
  if (search_param->filter && search_param->filter->is_valid()) {
    context->set_filter(*search_param->filter);
  } else {
    context->reset_filter();
  }
  // The radius belongs to the coarse score space, not the refine metric.
  context->reset_threshold();
  _set_group_by_on_context(search_param, context);

  // Transform the original query with the reference index's own reformer.
  ailego::BudgetedStringWorkspace transformed_vector;
  const void *query = nullptr;
  core::IndexQueryMeta query_meta;
  int ret = _prepare_dense_query(vector_data, &transformed_vector, &query,
                                 &query_meta);
  if (ret != 0) {
    return ret;
  }
  ret =
      streamer_->search_bf_by_p_keys_impl(query, keys, query_meta, 1, context);
  if (ret != 0) {
    return ret;
  }
  ret = _collect_dense_result(vector_data, query_meta, search_param, result,
                              context);
  return ret;
}

int Index::_collect_dense_result(
    const VectorData &vector_data, const core::IndexQueryMeta &new_meta,
    const BaseIndexQueryParam::Pointer &search_param, SearchResult *result,
    core::IndexContext::Pointer &context) {
  const auto &dense_vector = std::get<DenseVector>(vector_data.vector);
  const auto result_vector =
      [](const core::IndexDocument &doc) -> const void * {
    if (const void *vector = doc.vector()) return vector;
    // DiskANN owns fetched bytes in a string payload rather than a raw view.
    const auto &bytes = doc.vector_string();
    return bytes.empty() ? nullptr : bytes.data();
  };

  // Retrieve group_by results if applicable
  bool has_group_by =
      (search_param->group_by_param && search_param->group_by_param->group_by);
  if (has_group_by) {
    auto *group_result = context->mutable_group_result();
    if (group_result == nullptr) {
      LOG_ERROR("Failed to retrieve group_by result");
      return core::IndexError_Runtime;
    }
    result->group_doc_list_ = std::move(*group_result);
  } else {
    // Transfer the final documents and release the caller's previous output.
    // Swapping would leave those old payloads charged in the pooled context.
    auto *documents = context->mutable_result(0);
    if (documents) {
      result->doc_list_ = std::move(*documents);
    } else {
      result->doc_list_ = context->result();
    }
  }

  if (metric_ != nullptr && metric_->support_normalize()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          metric_->normalize(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        metric_->normalize(doc.mutable_score());
      }
    }
  } else if (turbo_quantizer_ != nullptr &&
             turbo_quantizer_->support_score_normalization()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          turbo_quantizer_->normalize_score(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        turbo_quantizer_->normalize_score(doc.mutable_score());
      }
    }
  }
  if (turbo_quantizer_) {
    // External vectors and raw FP32 Flat results already hold input bytes.
    // Keep their owned vector blocks as the result payload.
    if (context->fetch_vector() && !param_.use_external_vector &&
        !UsesRawFlatFp32(param_.index_type, *turbo_quantizer_)) {
      int revert_err = 0;
      auto revert_one = [&](const void *vec, std::vector<std::string> *out) {
        if (revert_err) return;
        if (!vec) {
          revert_err = core::IndexError_ReadData;
          return;
        }
        // Turbo dequantizers return FP32 even for FP16 training input.
        result->reserve_reverted_vector(
            static_cast<size_t>(input_vector_meta_.dimension()) *
            sizeof(float));
        std::string reverted_vector;
        if (turbo_quantizer_->dequantize(vec, streamer_vector_meta_,
                                         &reverted_vector) != 0) {
          LOG_ERROR("Failed to dequantize vector");
          revert_err = core::IndexError_Runtime;
          return;
        }
        out->push_back(std::move(reverted_vector));
      };
      auto revert_docs = [&](auto &docs, std::vector<std::string> &out) {
        result->reserve_reverted_array(docs.size(), sizeof(std::string));
        out.reserve(docs.size());
        for (auto &doc : docs) {
          revert_one(result_vector(doc), &out);
        }
      };
      if (has_group_by) {
        result->reserve_reverted_array(result->group_doc_list_.size(),
                                       sizeof(std::vector<std::string>));
        result->group_reverted_vector_list_.reserve(
            result->group_doc_list_.size());
        for (auto &group : result->group_doc_list_) {
          std::vector<std::string> group_vectors;
          revert_docs(*group.mutable_docs(), group_vectors);
          result->group_reverted_vector_list_.push_back(
              std::move(group_vectors));
        }
      } else {
        revert_docs(result->doc_list_, result->reverted_vector_list_);
      }
      if (revert_err) return revert_err;
    }
    return 0;
  }
  if (reformer_) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        auto *docs = group.mutable_docs();
        if (reformer_->normalize(dense_vector.data, input_vector_meta_,
                                 *docs) != 0) {
          LOG_ERROR("Failed to normalize vector");
          return core::IndexError_Runtime;
        }
      }
    } else {
      if (reformer_->normalize(dense_vector.data, input_vector_meta_,
                               result->doc_list_) != 0) {
        LOG_ERROR("Failed to normalize vector");
        return core::IndexError_Runtime;
      }
    }
    if (context->fetch_vector() && reformer_->need_revert()) {
      int revert_err = 0;
      auto revert_one = [&](const void *vec, std::vector<std::string> *out) {
        if (revert_err) return;
        if (!vec) {
          revert_err = core::IndexError_ReadData;
          return;
        }
        result->reserve_reverted_vector(input_vector_meta_.element_size());
        std::string reverted_vector;
        reverted_vector.resize(input_vector_meta_.dimension() *
                               input_vector_meta_.unit_size());
        if (reformer_->revert(vec, new_meta, &reverted_vector) != 0) {
          LOG_ERROR("Failed to revert vector");
          revert_err = core::IndexError_Runtime;
          return;
        }
        out->push_back(std::move(reverted_vector));
      };
      auto revert_docs = [&](auto &docs, std::vector<std::string> &out) {
        result->reserve_reverted_array(docs.size(), sizeof(std::string));
        out.reserve(docs.size());
        for (auto &doc : docs) {
          revert_one(result_vector(doc), &out);
        }
      };
      if (has_group_by) {
        result->reserve_reverted_array(result->group_doc_list_.size(),
                                       sizeof(std::vector<std::string>));
        result->group_reverted_vector_list_.reserve(
            result->group_doc_list_.size());
        for (auto &group : result->group_doc_list_) {
          std::vector<std::string> group_vectors;
          revert_docs(*group.mutable_docs(), group_vectors);
          result->group_reverted_vector_list_.push_back(
              std::move(group_vectors));
        }
      } else {
        revert_docs(result->doc_list_, result->reverted_vector_list_);
      }
      if (revert_err) return revert_err;
    }
  }

  return 0;
}


int Index::_sparse_search(const VectorData &vector_data,
                          const BaseIndexQueryParam::Pointer &search_param,
                          SearchResult *result,
                          core::IndexContext::Pointer &context) {
  if (!std::holds_alternative<SparseVector>(vector_data.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const SparseVector &sparse_vector =
      std::get<SparseVector>(vector_data.vector);
  auto indices = sparse_vector.get_indices();
  auto values = sparse_vector.get_values();

  ailego::BudgetedStringWorkspace sparse_workspace;
  if (reformer_)
    sparse_workspace.reserve(size_t{sparse_vector.count} *
                             std::max(input_vector_meta_.unit_size(),
                                      streamer_vector_meta_.unit_size()));
  auto &converted_sparse_values_buffer = sparse_workspace.value;
  core::IndexQueryMeta new_meta = input_vector_meta_;
  if (reformer_ != nullptr) {
    const int ret = reformer_->transform(
        sparse_vector.count, indices, values, input_vector_meta_,
        &converted_sparse_values_buffer, &new_meta);
    if (ret != 0) {
      LOG_ERROR("Failed to transform vector");
      return ret;
    }
    values = converted_sparse_values_buffer.data();
  }

  int ret;
  if (const auto *keys = search_param->bf_keys()) {
    ret = streamer_->search_bf_by_keys_impl(sparse_vector.count, indices,
                                            values, *keys, new_meta, context);
  } else if (search_param->is_linear) {
    ret = streamer_->search_bf_impl(sparse_vector.count, indices, values,
                                    new_meta, context);
  } else {
    ret = streamer_->search_impl(sparse_vector.count, indices, values, new_meta,
                                 context);
  }
  if (ret != 0) {
    LOG_ERROR("Failed to search sparse vector: %s",
              core::IndexError::What(ret));
    return ret;
  }
  // Retrieve group_by results if applicable
  const bool has_group_by = has_group_by_search(search_param);
  if (has_group_by) {
    auto *group_result = context->mutable_group_result();
    if (group_result == nullptr) {
      LOG_ERROR("Failed to retrieve group_by result");
      return core::IndexError_Runtime;
    }
    result->group_doc_list_ = std::move(*group_result);
  } else {
    auto *documents = context->mutable_result(0);
    if (!documents) return core::IndexError_Runtime;
    result->doc_list_ = std::move(*documents);
  }

  if (metric_ != nullptr && metric_->support_normalize()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          metric_->normalize(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        metric_->normalize(doc.mutable_score());
      }
    }
  } else if (turbo_quantizer_ != nullptr &&
             turbo_quantizer_->support_score_normalization()) {
    if (has_group_by) {
      for (auto &group : result->group_doc_list_) {
        for (auto &doc : *group.mutable_docs()) {
          turbo_quantizer_->normalize_score(doc.mutable_score());
        }
      }
    } else {
      for (auto &doc : result->doc_list_) {
        turbo_quantizer_->normalize_score(doc.mutable_score());
      }
    }
  }
  if (reformer_) {
    // TODO: no need to call reformer_->normalize() when sparse?
    if (context->fetch_vector() && reformer_->need_revert()) {
      int revert_err = 0;
      auto revert_one = [&](const core::IndexDocument &doc,
                            std::vector<std::string> *out) {
        if (revert_err) return;
        auto &result_doc = doc.sparse_doc();
        const size_t count = result_doc.sparse_count();
        const size_t unit = input_vector_meta_.unit_size();
        if (unit && count > std::numeric_limits<size_t>::max() / unit)
          throw std::bad_alloc();
        result->reserve_reverted_vector(count * unit);
        std::string reverted_sparse_values;
        reverted_sparse_values.resize(result_doc.sparse_count() *
                                      input_vector_meta_.unit_size());
        revert_err = reformer_->revert(result_doc.sparse_count(),
                                       reinterpret_cast<const uint32_t *>(
                                           result_doc.sparse_indices().data()),
                                       result_doc.sparse_values().data(),
                                       new_meta, &reverted_sparse_values);
        if (revert_err != 0) {
          LOG_ERROR("Failed to revert sparse vector");
          return;
        }
        out->push_back(std::move(reverted_sparse_values));
      };
      auto revert_docs = [&](auto &docs, std::vector<std::string> &out) {
        result->reserve_reverted_array(docs.size(), sizeof(std::string));
        out.reserve(docs.size());
        for (auto &doc : docs) {
          revert_one(doc, &out);
        }
      };
      if (has_group_by) {
        result->reserve_reverted_array(result->group_doc_list_.size(),
                                       sizeof(std::vector<std::string>));
        result->group_reverted_sparse_values_list_.reserve(
            result->group_doc_list_.size());
        for (auto &group : result->group_doc_list_) {
          std::vector<std::string> group_sparse_values;
          revert_docs(*group.mutable_docs(), group_sparse_values);
          result->group_reverted_sparse_values_list_.push_back(
              std::move(group_sparse_values));
        }
      } else {
        revert_docs(result->doc_list_, result->reverted_sparse_values_list_);
      }
      if (revert_err) return revert_err;
    }
  }
  return 0;
}


int Index::merge(const std::vector<Index::Pointer> &indexes,
                 const IndexFilter &filter, const MergeOptions &options) try {
  if (!is_open_ || is_read_only_) {
    LOG_ERROR("Cannot merge into an index that is closed or read-only");
    return core::IndexError_Runtime;
  }
  if (indexes.empty()) {
    return core::IndexError_Success;
  }
  // External Flat providers contain IDs only; merge has no bound source.
  if (param_.index_type == IndexType::kFlat && param_.use_external_vector) {
    return core::IndexError_Unsupported;
  }
  for (const auto &index : indexes) {
    if (!index) return core::IndexError_InvalidArgument;
    if (!index->is_open_ || !index->streamer_) return core::IndexError_NoReady;
    if (index->param_.index_type == IndexType::kFlat &&
        index->param_.use_external_vector) {
      return core::IndexError_Unsupported;
    }
  }
  // ivf need builder
  auto reducer =
      core::IndexFactory::CreateStreamerReducer("MixedStreamerReducer");
  if (reducer == nullptr) {
    LOG_ERROR("Failed to create reducer");
    return core::IndexError_Runtime;
  }

  if (options.write_concurrency == 0) {
    LOG_ERROR("Write concurrency must be greater than 0");
    return core::IndexError_InvalidArgument;
  }
  // must declare here to ensure its lifespan can cover reducer->reduce()
  std::unique_ptr<ailego::ThreadPool> local_thread_pool = nullptr;
  uint32_t effective_write_concurrency = options.write_concurrency;
  if (options.pool != nullptr) {
    reducer->set_thread_pool(options.pool);
    effective_write_concurrency =
        std::min<uint32_t>(effective_write_concurrency, options.pool->count());
  } else {
    local_thread_pool =
        std::make_unique<ailego::ThreadPool>(options.write_concurrency, false);
    reducer->set_thread_pool(local_thread_pool.get());
    effective_write_concurrency =
        static_cast<uint32_t>(local_thread_pool->count());
  }

  const bool diskann_target = builder_ && builder_->name() == "DiskAnnBuilder";
  const bool reads_during_dump =
      diskann_target || (builder_ && builder_->name() == "IVFBuilder");
  std::vector<uint8_t> snapshot_sources;
  if (reads_during_dump) {
    snapshot_sources.reserve(indexes.size());
    for (const auto &index : indexes) {
      // Rebuilding a trained source may overwrite the bytes of a retained
      // session. IVF retains its serialized output when publication fails.
      // DiskANN retries the dump, so it must retain rows from the rebuildable
      // source even if this handle is read-only.
      const bool sealed = index->is_trained_ &&
                          (index->param_.index_type == IndexType::kIVF ||
                           index->param_.index_type == IndexType::kDiskAnn);
      snapshot_sources.push_back(sealed ? diskann_target
                                        : !index->is_read_only_);
    }
  }
  bool borrow_sources = reads_during_dump;
#if DISKANN_SUPPORTED
  if (std::find(snapshot_sources.begin(), snapshot_sources.end(), 1) !=
      snapshot_sources.end()) {
    auto *diskann = dynamic_cast<core::DiskAnnBuilder *>(builder_.get());
    if (diskann && diskann->retain_merge_graph_input()) {
      // The buffered graph already copies the complete merge input. Keep
      // that snapshot for dump and avoid copying source rows twice.
      std::fill(snapshot_sources.begin(), snapshot_sources.end(), 0);
      borrow_sources = false;
    }
  }
#endif
  ailego::Params reducer_params;
  if (reads_during_dump) {
    reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_SNAPSHOT_SOURCES,
                       snapshot_sources);
  }
  const bool prefer_ordinal_input =
      storage_ &&
      (storage_->name() == "BufferStorage" ||
       storage_->name() == "BufferReadStorage" ||
       storage_->name() == "ChunkReadStorage") &&
      ailego::MemoryLimitPool::get_instance().capacity() != 0;
  reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_ENABLE_PK_REWRITE,
                     true);
  reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS,
                     effective_write_concurrency);
  reducer_params.set(core::PARAM_MIXED_STREAMER_REDUCER_PREFER_ORDINAL_INPUT,
                     prefer_ordinal_input);
  if (reducer->init(reducer_params) != 0) {
    LOG_ERROR("Failed to init reducer");
    return core::IndexError_Runtime;
  }
  if (pending_quantizer_training_ ||
      (converter_ != nullptr && reformer_ == nullptr)) {
    ailego::BudgetedVector<MergeSourceIndexHolder::Source> sources;
    sources.reserve(indexes.size());
    for (const auto &index : indexes) {
      auto provider = index->create_index_provider();
      if (!provider || index->is_sparse_ ||
          index->input_vector_meta_.data_type() !=
              input_vector_meta_.data_type() ||
          index->input_vector_meta_.dimension() !=
              input_vector_meta_.dimension() ||
          (!index->reformer_ && !index->turbo_quantizer_ &&
           (provider->data_type() != input_vector_meta_.data_type() ||
            provider->dimension() != input_vector_meta_.dimension() ||
            provider->element_size() != input_vector_meta_.element_size()))) {
        LOG_ERROR("Merge-source vector type mismatch");
        return core::IndexError_Mismatch;
      }
      // Preserve the stored layout, including packed dimensions and norm tails.
      const auto &meta = index->streamer_->meta();
      core::IndexQueryMeta stored_meta{
          meta.meta_type(),
          provider->data_type(),
          meta.unit_size(),
          static_cast<uint32_t>(provider->dimension()),
          index->turbo_quantizer_
              ? static_cast<uint32_t>(index->turbo_quantizer_->type())
              : 0,
          meta.extra_meta_size()};
      sources.push_back({std::move(provider), index->reformer_,
                         index->turbo_quantizer_, std::move(stored_meta)});
    }
    auto holder = std::make_shared<MergeSourceIndexHolder>(std::move(sources),
                                                           input_vector_meta_);
    if (holder->error() != 0) return holder->error();
    if (holder->count() == 0) {
      LOG_ERROR("No vectors available to train quantization");
      return core::IndexError_InvalidArgument;
    }
    int ret = pending_quantizer_training_ ? turbo_quantizer_->train(holder)
                                          : converter_->train(holder);
    if (holder->error() != 0) return holder->error();
    if (ret != 0) {
      LOG_ERROR("Failed to train quantization from merge sources");
      return ret;
    }
    if (pending_quantizer_training_) {
      // Training may change the code layout. Persist the codebook before any
      // graph nodes are inserted, using the normal streamer open path.
      proxima_index_meta_ = turbo_quantizer_->meta();
      streamer_vector_meta_.set_meta(
          proxima_index_meta_.data_type(), proxima_index_meta_.dimension(),
          static_cast<uint32_t>(turbo_quantizer_->type()),
          proxima_index_meta_.extra_meta_size());
      ret = streamer_->init(proxima_index_meta_, proxima_index_params_,
                            turbo_quantizer_);
      if (ret != 0) return ret;
      ret = streamer_->open(storage_);
      if (ret != 0) return ret;
      pending_quantizer_training_ = false;
    } else {
      ret = CreateReformerFromConverterMeta(converter_, &proxima_index_meta_,
                                            &streamer_vector_meta_, &reformer_);
      if (ret != 0) return ret;
      streamer_->merge_trained_meta(proxima_index_meta_);
      // IVF serializes the builder's input metadata into the final file.
      // Its converter only knows the global scale and bias after training.
      if (auto *ivf = dynamic_cast<IVFIndex *>(this)) {
        ret = ivf->reset_builder();
        if (ret != 0) return ret;
      }
    }
  }
  if (reducer->set_target_streamer_wiht_info(builder_, streamer_, converter_,
                                             reformer_, input_vector_meta_,
                                             turbo_quantizer_) != 0) {
    LOG_ERROR("Failed to set target streamer");
    return core::IndexError_Runtime;
  }

  for (size_t i = 0; i < indexes.size(); ++i) {
    const auto &index = indexes[i];
    const bool versioned =
        prefer_ordinal_input &&
        dynamic_cast<const core::MergeSourceSnapshot *>(index->streamer_.get());
    auto source = borrow_sources && (!snapshot_sources[i] || versioned)
                      ? index->borrow_merge_source()
                      : index->streamer_;
    if (reducer->feed_streamer_with_reformer(source, index->reformer_,
                                             index->turbo_quantizer_) != 0) {
      LOG_ERROR("Failed to feed streamer");
      return core::IndexError_Runtime;
    }
  }
  const int status = reducer->reduce(filter);
  if (status != 0) {
    LOG_ERROR("Failed to reduce, ret=%d", status);
    return status;
  }
  is_trained_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int Index::_get_coarse_search_topk(
    const BaseIndexQueryParam::Pointer &search_param) {
  float scale_factor = search_param->refiner_param->scale_factor_;
  if (!std::isfinite(scale_factor) || scale_factor < 0) {
    LOG_ERROR("Invalid refine scale factor or candidate count");
    return core::IndexError_InvalidArgument;
  }
  if (scale_factor == 0) {
    scale_factor = 1;
  } else if (scale_factor < 1.0f) {
    LOG_WARN("Refine scale factor %f is less than 1, using 1 instead",
             scale_factor);
    scale_factor = 1;
  }
  const float count = std::floor(search_param->topk * scale_factor);
  if (!std::isfinite(count) ||
      static_cast<double>(count) > (std::numeric_limits<int>::max)()) {
    LOG_ERROR("Invalid refine scale factor or candidate count");
    return core::IndexError_InvalidArgument;
  }
  return static_cast<int>(count);
}

// Set or clear group-by state on a pooled context before each search.
//
// Set group-by state before topk so contexts can derive the effective candidate
// count from the active group parameters. This order also ensures pooled
// contexts restore the ordinary topk after stale group-by state is cleared.
void Index::_set_group_by_on_context(
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  if (search_param->group_by_param && search_param->group_by_param->group_by) {
    context->set_group_by(search_param->group_by_param->group_by);
    context->set_group_params(search_param->group_by_param->group_count,
                              search_param->group_by_param->group_topk);
  } else {
    context->set_group_params(0, 0);
    context->reset_group_by();
  }
}

std::string Index::get_metric_name(MetricType metric_type, bool is_sparse) {
  if (is_sparse) {
    switch (metric_type) {
      case MetricType::kInnerProduct:
        return "InnerProductSparse";
      case MetricType::kMIPSL2sq:
        return "MipsSquaredEuclideanSparse";
      default:
        return "";
    }
  } else {
    switch (metric_type) {
      case MetricType::kL2sq:
        return "SquaredEuclidean";
      case MetricType::kInnerProduct:
        return "InnerProduct";
      case MetricType::kCosine:
        return "Cosine";
      case MetricType::kMIPSL2sq:
        return "MipsSquaredEuclidean";
      default:
        return "";
    }
  }
}

}  // namespace zvec::core_interface
