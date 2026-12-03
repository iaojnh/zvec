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
#include "ivf_entity.h"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <core/quantizer/distance_quantizer.h>
#include <core/quantizer/quantizer_params.h>
#include <core/utility/chunk_read_storage.h>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
#include "metric/metric_params.h"
#include "ivf_utility.h"
namespace zvec {
namespace core {

namespace {

//! Cursor over a scatter read. IVF blocks and vectors are logical byte
//! ranges, so neither needs to be aligned with an underlying storage page.
class ScatterCursor {
 public:
  explicit ScatterCursor(const IndexStorage::Segment::ScatterBlock &block)
      : spans_(block.spans) {}

  const uint8_t *data() {
    normalize();
    return span_index_ < spans_.size() ? spans_[span_index_].data + span_offset_
                                       : nullptr;
  }

  size_t contiguous_size() {
    normalize();
    return span_index_ < spans_.size() ? spans_[span_index_].size - span_offset_
                                       : 0;
  }

  bool skip(size_t size) {
    while (size != 0) {
      normalize();
      if (span_index_ == spans_.size()) {
        return false;
      }
      const size_t available = spans_[span_index_].size - span_offset_;
      const size_t consumed = std::min(size, available);
      span_offset_ += consumed;
      size -= consumed;
    }
    return true;
  }

  bool copy(void *output, size_t size) {
    auto *dst = static_cast<uint8_t *>(output);
    while (size != 0) {
      normalize();
      if (span_index_ == spans_.size()) {
        return false;
      }
      const auto &span = spans_[span_index_];
      const size_t available = span.size - span_offset_;
      const size_t copied = std::min(size, available);
      std::memcpy(dst, span.data + span_offset_, copied);
      dst += copied;
      span_offset_ += copied;
      size -= copied;
    }
    return true;
  }

 private:
  void normalize() {
    while (span_index_ < spans_.size() &&
           span_offset_ == spans_[span_index_].size) {
      ++span_index_;
      span_offset_ = 0;
    }
  }

  const IndexStorage::Segment::ScatterBlock::Spans &spans_;
  size_t span_index_{0};
  size_t span_offset_{0};
};

//! Mapped and leased posting rows can both be cold in the CPU caches. Hint
//! one scoring block without allocating or copying an execution buffer.
void prefetch_posting_block(const uint8_t *data, size_t size) {
  for (size_t offset = 0; offset < size; offset += AILEGO_CACHE_LINE_SIZE) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(data + offset, 0, 2);
#else
    ailego_prefetch(data + offset);
#endif
  }
}

//! Calculate a row-major IVF block directly from its resident page spans.
//! Only a vector split by a page boundary is copied into scratch.
template <typename Distance>
bool calculate_row_major_block(ScatterCursor *cursor, const Distance &distance,
                               size_t vector_count, size_t element_size,
                               size_t serialized_size, uint8_t *scratch,
                               float *distances, bool calculate,
                               bool packed = false) {
  if (element_size == 0 ||
      vector_count > std::numeric_limits<size_t>::max() / element_size) {
    return false;
  }
  const size_t vector_bytes = vector_count * element_size;
  if (serialized_size < vector_bytes) {
    return false;
  }
  if (!calculate) {
    return cursor->skip(serialized_size);
  }

  if (packed) {
    if (cursor->contiguous_size() >= serialized_size) {
      distance(cursor->data(), vector_count, distances);
      return cursor->skip(serialized_size);
    }
    if (!scratch || !cursor->copy(scratch, serialized_size)) return false;
    distance(scratch, vector_count, distances);
    return true;
  }
  size_t processed = 0;
  while (processed < vector_count) {
    const size_t contiguous = cursor->contiguous_size();
    const size_t direct_count =
        std::min(vector_count - processed, contiguous / element_size);
    if (direct_count != 0) {
      distance(cursor->data(), direct_count, distances + processed);
      if (!cursor->skip(direct_count * element_size)) {
        return false;
      }
      processed += direct_count;
      continue;
    }

    if (!scratch || !cursor->copy(scratch, element_size)) {
      return false;
    }
    distance(scratch, 1, distances + processed);
    ++processed;
  }
  return cursor->skip(serialized_size - vector_bytes);
}

}  // namespace

//! Initialize
int IVFEntity::IVFReformerWrapper::init(const IndexMeta &imeta) {
  output_element_size_ = imeta.element_size();
  auto &name = imeta.reformer_name();

  if (name.empty()) {
    type_ = kReformerTpNone;
    return 0;
  }

  auto reformer = IndexFactory::CreateReformer(name);
  if (!reformer) {
    LOG_ERROR("Failed to create reformer %s", name.c_str());
    return IndexError_NoExist;
  }
  int ret = reformer->init(imeta.reformer_params());
  ivf_check_with_msg(ret, "Failed to init reformer %s", name.c_str());

  reformer_ = std::move(reformer);

  if (name == kInt8ReformerName) {
    if (imeta.metric_name() == kIPMetricName) {
      type_ = kReformerTpInnerProductInt8;
      return 0;
    }
    auto &key = INT8_QUANTIZER_REFORMER_SCALE;
    if (!imeta.reformer_params().has(key)) {
      LOG_ERROR("Missing param %s in reformer %s", key.c_str(), name.c_str());
      return IndexError_InvalidArgument;
    };
    float scale = imeta.reformer_params().get_as_float(key);
    reciprocal_ = scale == 0.0 ? 1.0 : (1.0 / scale);
    type_ = kReformerTpInt8;
  } else if (name == kInt4ReformerName) {
    if (imeta.metric_name() == kIPMetricName) {
      type_ = kReformerTpInnerProductInt4;
      return 0;
    }
    auto &key = INT4_QUANTIZER_REFORMER_SCALE;
    if (!imeta.reformer_params().has(key)) {
      LOG_ERROR("Missing param %s in reformer %s", key.c_str(), name.c_str());
      return IndexError_InvalidArgument;
    };
    float scale = imeta.reformer_params().get_as_float(key);
    reciprocal_ = scale == 0.0 ? 1.0 : (1.0 / scale);
    type_ = kReformerTpInt4;
  } else {
    type_ = kReformerTpDefault;
  }

  LOG_DEBUG("Init QcReformer with %s, type=%u", name.c_str(), type_);

  return 0;
}

//! Load reformer state (e.g. rotation matrix) from storage
int IVFEntity::IVFReformerWrapper::load(const IndexStorage::Pointer &storage) {
  if (!reformer_) {
    return 0;
  }
  int ret = reformer_->load(storage);
  ivf_check_with_msg(ret, "Failed to load reformer state");
  return 0;
}

//! Update the params, Called by gpu searcher only
int IVFEntity::IVFReformerWrapper::update(const IndexMeta &meta) {
  auto &name = meta.reformer_name();
  if (name == kInt4ReformerName && meta.metric_name() == kL2MetricName) {
    auto &key = INT4_QUANTIZER_REFORMER_SCALE;
    if (!meta.reformer_params().has(key)) {
      LOG_ERROR("Missing param %s in reformer %s", key.c_str(), name.c_str());
      return IndexError_InvalidArgument;
    };
    float scale = meta.reformer_params().get_as_float(key);
    reciprocal_ = scale == 0.0 ? 1.0 : (1.0 / scale / kNormalizeScaleFactor);
    type_ = kReformerTpInt8;

    ailego::Params params;
    float int8_scale = scale * kNormalizeScaleFactor;
    params.set(INT8_QUANTIZER_REFORMER_SCALE, int8_scale);
    float bias =
        meta.reformer_params().get_as_float(INT4_QUANTIZER_REFORMER_BIAS);
    params.set(INT8_QUANTIZER_REFORMER_BIAS, bias);
    params.set(
        INT4_QUANTIZER_REFORMER_METRIC,
        meta.reformer_params().get_as_string(INT4_QUANTIZER_REFORMER_METRIC));

    auto reformer = IndexFactory::CreateReformer(kInt8ReformerName);
    if (!reformer) {
      LOG_ERROR("Failed to create reformer %s", name.c_str());
      return IndexError_NoExist;
    }
    int ret = reformer->init(params);
    ivf_check_with_msg(ret, "Failed to init reformer %s", name.c_str());

    reformer_ = reformer;

    LOG_DEBUG("Init QcReformer with %s, type=%u", name.c_str(), type_);
  }

  return 0;
}

//! Transform a query
int IVFEntity::IVFReformerWrapper::transform(const void *query,
                                             const IndexQueryMeta &qmeta,
                                             const void **out,
                                             IndexQueryMeta *ometa) try {
  reserve_buffer(qmeta, 1);
  int ret = 0;

  switch (type_) {
    case kReformerTpNone:
      *out = query;
      *ometa = qmeta;
      break;

    case kReformerTpInnerProductInt8:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(1);
      buffer_.resize(IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8,
                                              qmeta.dimension()));
      this->transform(0, static_cast<const float *>(query), qmeta.dimension(),
                      reinterpret_cast<int8_t *>(&buffer_[0]));
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT8, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInnerProductInt4:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(1);
      buffer_.resize(IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT4,
                                              qmeta.dimension()));
      this->transform(0, static_cast<const float *>(query), qmeta.dimension(),
                      reinterpret_cast<uint8_t *>(&buffer_[0]));
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT4, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      /* FALLTHRU */
    case kReformerTpDefault:
      ret = reformer_->transform(query, qmeta, &buffer_, ometa);
      *out = buffer_.data();
      break;

    default:
      ret = IndexError_Unsupported;
      break;
  }

  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Transform querys
int IVFEntity::IVFReformerWrapper::transform(const void *query,
                                             const IndexQueryMeta &qmeta,
                                             uint32_t count, const void **out,
                                             IndexQueryMeta *ometa) try {
  reserve_buffer(qmeta, count);
  int ret = 0;

  switch (type_) {
    case kReformerTpNone:
      *out = query;
      *ometa = qmeta;
      break;

    case kReformerTpInnerProductInt8:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(count);
      buffer_.resize(count *
                     IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8,
                                              qmeta.dimension()));
      {
        const float *ivec = reinterpret_cast<const float *>(query);
        int8_t *ovec = reinterpret_cast<int8_t *>(&buffer_[0]);
        for (size_t i = 0; i < count; ++i) {
          this->transform(i, &ivec[i * qmeta.dimension()], qmeta.dimension(),
                          &ovec[i * qmeta.dimension()]);
        }
      }
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT8, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInnerProductInt4:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(count);
      buffer_.resize(count *
                     IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT4,
                                              qmeta.dimension()));
      {
        const float *ivec = reinterpret_cast<const float *>(query);
        uint8_t *ovec = reinterpret_cast<uint8_t *>(&buffer_[0]);
        for (size_t i = 0; i < count; ++i) {
          this->transform(i, &ivec[i * qmeta.dimension()], qmeta.dimension(),
                          &ovec[i * qmeta.dimension() / 2]);
        }
      }
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT4, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      /* FALLTHRU */
    case kReformerTpDefault:
      ret = reformer_->transform(query, qmeta, count, &buffer_, ometa);
      *out = buffer_.data();
      break;

    default:
      ret = IndexError_Unsupported;
      break;
  }

  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Transform querys
int IVFEntity::IVFReformerWrapper::transform_gpu(const void *query,
                                                 const IndexQueryMeta &qmeta,
                                                 uint32_t count,
                                                 const void **out,
                                                 IndexQueryMeta *ometa) try {
  if (type_ == kReformerTpInnerProductInt4 ||
      type_ == kReformerTpInnerProductInt8) {
    if (qmeta.dimension() && count > SIZE_MAX / qmeta.dimension())
      return IndexError_Overflow;
    ailego::ReserveStringCapacity(buffer_, buffer_memory_,
                                  size_t{count} * qmeta.dimension());
  }
  int ret = 0;

  switch (type_) {
    case kReformerTpNone:
    case kReformerTpDefault:
      *out = query;
      *ometa = qmeta;
      break;

    case kReformerTpInnerProductInt4:
    case kReformerTpInnerProductInt8:
      if (qmeta.data_type() != IndexMeta::DataType::DT_FP32) {
        return IndexError_Unsupported;
      }
      scales_.resize(count);
      buffer_.resize(count *
                     IndexMeta::ElementSizeof(IndexMeta::DataType::DT_INT8,
                                              qmeta.dimension()));
      {
        const float *ivec = reinterpret_cast<const float *>(query);
        int8_t *ovec = reinterpret_cast<int8_t *>(&buffer_[0]);
        for (size_t i = 0; i < count; ++i) {
          this->transform(i, &ivec[i * qmeta.dimension()], qmeta.dimension(),
                          &ovec[i * qmeta.dimension()]);
        }
      }
      *ometa = qmeta;
      ometa->set_meta(IndexMeta::DataType::DT_INT8, qmeta.dimension());
      *out = buffer_.data();
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      ret = reformer_->transform(query, qmeta, count, &buffer_, ometa);
      *out = buffer_.data();
      break;

    default:
      ret = IndexError_Unsupported;
      break;
  }

  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}


//! Convert a record
int IVFEntity::IVFReformerWrapper::convert(const void *record,
                                           const IndexQueryMeta &rmeta,
                                           const void **out,
                                           IndexQueryMeta *ometa) try {
  reserve_buffer(rmeta, 1);
  if (type_ == kReformerTpNone) {
    *out = record;
    *ometa = rmeta;
    return 0;
  }

  int ret = reformer_->convert(record, rmeta, &buffer_, ometa);
  *out = buffer_.data();
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Convert records
int IVFEntity::IVFReformerWrapper::convert(const void *records,
                                           const IndexQueryMeta &rmeta,
                                           uint32_t count, const void **out,
                                           IndexQueryMeta *ometa) try {
  reserve_buffer(rmeta, count);
  if (type_ == kReformerTpNone) {
    *out = records;
    *ometa = rmeta;
    return 0;
  }
  int ret = reformer_->convert(records, rmeta, count, &buffer_, ometa);
  *out = buffer_.data();
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! Normalize score
void IVFEntity::IVFReformerWrapper::normalize(size_t qidx,
                                              IndexCandidateHeap *heap) const {
  switch (type_) {
    case kReformerTpNone:
      return;

    case kReformerTpInnerProductInt8:
    case kReformerTpInnerProductInt4:
      ailego_assert_with(qidx < scales_.size(), "invalid index");
      {
        auto reciprocal = 1.0f / scales_[qidx];
        for (auto &it : heap->mutable_container()) {
          *it.mutable_score() *= reciprocal;
        }
      }
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      for (auto &it : heap->mutable_container()) {
        *it.mutable_score() *= reciprocal_;
      }
      break;

    default:
      // Not support
      break;
  }
}

//! Normalize score
void IVFEntity::IVFReformerWrapper::normalize(size_t qidx, const void *query,
                                              const IndexQueryMeta &qmeta,
                                              IndexCandidateHeap *heap) const {
  switch (type_) {
    case kReformerTpNone:
      return;

    case kReformerTpInnerProductInt8:
    case kReformerTpInnerProductInt4:
      ailego_assert_with(qidx < scales_.size(), "invalid index");
      {
        auto reciprocal = 1.0f / scales_[qidx];
        for (auto &it : heap->mutable_container()) {
          *it.mutable_score() *= reciprocal;
        }
      }
      break;

    case kReformerTpInt8:
    case kReformerTpInt4:
      for (auto &it : heap->mutable_container()) {
        *it.mutable_score() *= reciprocal_;
      }
      break;

    case kReformerTpDefault: {
      // Legacy normalizers accept full documents; bound that adapter scratch.
      auto &items = heap->mutable_container();
      IndexDocumentList batch;
      constexpr size_t kBatch = 256;
      batch.reserve(std::min(kBatch, items.size()));
      for (size_t first = 0; first < items.size(); first += kBatch) {
        size_t count = std::min(kBatch, items.size() - first);
        batch.assign(items.begin() + first, items.begin() + first + count);
        reformer_->normalize(query, qmeta, batch);
        for (size_t i = 0; i < count; ++i)
          *items[first + i].mutable_score() = batch[i].score();
      }
      break;
    }

    default:
      // Not support
      LOG_ERROR("Not a supported type in QC reformer, type: %u", type_);
      break;
  }
}

void IVFEntity::IVFReformerWrapper::transform(size_t qidx, const float *in,
                                              size_t dim, int8_t *out) {
  ailego_assert_with(qidx < scales_.size(), "invalid index");

  float abs_max = 0.0f;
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
    scales_[qidx] = scale;
  } else {
    std::fill(out, out + dim, static_cast<int8_t>(1));
    scales_[qidx] = std::numeric_limits<float>::max();
  }
}

void IVFEntity::IVFReformerWrapper::transform(size_t qidx, const float *in,
                                              size_t dim, uint8_t *out) {
  ailego_assert_with(qidx < scales_.size(), "invalid index");
  ailego_assert_with(dim % 2 == 0, "invalid dim");

  float abs_max = 0.0f;
  float max = -std::numeric_limits<float>::max();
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
      out[i / 2] =
          (static_cast<uint8_t>(v1) & 0xF) | (static_cast<uint8_t>(v2) << 4);
    }
    scales_[qidx] = scale;
  } else {
    std::fill(out, out + dim / 2, static_cast<uint8_t>(9));
    scales_[qidx] = std::numeric_limits<float>::max();
  }
}

int IVFEntity::load_header(const IndexStorage::Pointer &container) {
  //! Load the Header Segment
  auto header = container->get(IVF_INVERTED_HEADER_SEG_ID);
  if (!header) {
    LOG_ERROR("Failed to get segment %s", IVF_INVERTED_HEADER_SEG_ID.c_str());
    return IndexError_InvalidFormat;
  }
  if (header->data_size() < sizeof(header_)) {
    LOG_ERROR("Invalid format for segment %s",
              IVF_INVERTED_HEADER_SEG_ID.c_str());
    return IndexError_InvalidFormat;
  }
  IndexStorage::MemoryBlock data;
  if (header->read(0, data, header->data_size()) != header->data_size()) {
    LOG_ERROR("Failed to read data, segment %s",
              IVF_INVERTED_HEADER_SEG_ID.c_str());
    return header->read_error();
  }
  std::memcpy(&header_, data.data(), sizeof(header_));
  if (header_.header_size < sizeof(header_) + header_.index_meta_size ||
      header_.header_size > header->data_size()) {
    LOG_ERROR("Invalid header size %u", header_.header_size);
    return IndexError_InvalidFormat;
  }

  //! Load the index meta
  if (!meta_.deserialize(
          reinterpret_cast<const uint8_t *>(data.data()) + sizeof(header_),
          header_.index_meta_size)) {
    LOG_ERROR("Failed to deserialize index meta");
    return IndexError_InvalidFormat;
  }

  if (header_.block_vector_count == 0 || meta_.element_size() == 0 ||
      header_.block_size < static_cast<uint64_t>(header_.block_vector_count) *
                               meta_.element_size()) {
    LOG_ERROR("Invalid IVF posting block layout");
    return IndexError_InvalidFormat;
  }

  distance_quantizer_.reset();
  packed_quantizer_ = nullptr;
  packed_query_ = {};
  const auto &attributes = meta_.attributes();
  if (attributes.has(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE)) {
    uint32_t version = 0;
    if (!attributes.get(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE, &version) ||
        version != kIVFTurboFormatVersion) {
      LOG_ERROR("Unsupported Turbo IVF posting format");
      return IndexError_InvalidFormat;
    }
    // A marked Turbo index must have its state segment, even for FP32.
    return load_quantizer(container);
  }
  // Earlier Turbo indexes have no version attribute but always contain this
  // segment. Legacy indexes may have a quantizer descriptor without Turbo
  // codes.
  if (container->has(IVF_TURBO_QUANTIZER_SEG_ID)) {
    return load_quantizer(container);
  }
  quantizer_.reset();
  query_distance_ = turbo::DistanceImpl{};

  int ret = reformer_.init(meta_);
  ivf_check_error_code(ret);

  //! Route plain fp32/fp16 postings through the Turbo batch distance kernels
  //! when the stored layout matches the distance quantizer contract: dense
  //! row-major rows with no legacy reformer (e.g. int8/int4 scales, OPQ
  //! rotation). Legacy column-major and reformed indexes keep the metric
  //! calculator below.
  if (meta_.major_order() == IndexMeta::MajorOrder::MO_ROW &&
      meta_.reformer_name().empty()) {
    auto distance_quantizer = CreateDistanceQuantizer(meta_);
    if (distance_quantizer) {
      distance_quantizer_ = std::move(distance_quantizer);
      calculator_ = std::make_shared<IVFDistanceCalculator>(
          meta_, nullptr, header_.block_vector_count);
      if (!calculator_) {
        return IndexError_NoMemory;
      }
      return 0;
    }
  }

  //! Create the distance calculator
  auto metric = IndexFactory::CreateMetric(meta_.metric_name());
  if (!metric) {
    LOG_ERROR("Failed to create metric %s", meta_.metric_name().c_str());
    return IndexError_NoExist;
  }
  ret = metric->init(meta_, meta_.metric_params());
  if (ret != 0) {
    LOG_ERROR("Failed to initialize metric %s", meta_.metric_name().c_str());
    return ret;
  }
  calculator_ = std::make_shared<IVFDistanceCalculator>(
      meta_, metric->query_metric() ? metric->query_metric() : metric,
      header_.block_vector_count);
  if (!calculator_) {
    return IndexError_NoMemory;
  }

  return 0;
}

size_t IVFEntity::posting_read_size(size_t offset, size_t blocks,
                                    size_t items) const {
  const size_t full = blocks - 1;
  const size_t prefix_vectors = full * header_.block_vector_count;
  if (items <= prefix_vectors || offset >= header_.inverted_body_size) return 0;
  const size_t tail_bytes = (items - prefix_vectors) * meta_.element_size();
  const size_t prefix_bytes = full * header_.block_size;
  const size_t remaining = header_.inverted_body_size - offset;
  if (remaining < prefix_bytes + tail_bytes) return 0;
  // Plain tails have only live rows and alignment padding. Packed tails
  // occupy an entire block even when they contain just one row.
  const size_t tail =
      packed_quantizer_ ? header_.block_size : ailego_align(tail_bytes, 32);
  return std::min(prefix_bytes + tail, remaining);
}

int IVFEntity::load_quantizer(const IndexStorage::Pointer &container) {
  if (meta_.quantizer_name().empty() ||
      meta_.major_order() != IndexMeta::MajorOrder::MO_ROW ||
      !meta_.reformer_name().empty() || header_.block_vector_count > 64) {
    LOG_ERROR("Turbo IVF requires row-major codes without a legacy reformer");
    return IndexError_InvalidFormat;
  }

  IndexMeta raw_meta;
  int ret = IndexHelper::DeserializeFromStorage(container.get(), &raw_meta);
  ivf_check_error_code(ret);
  raw_meta.set_quantizer(meta_.quantizer_name(), meta_.quantizer_revision(),
                         meta_.quantizer_params());
  auto quantizer = IndexFactory::CreateQuantizer(meta_.quantizer_name());
  if (!quantizer) {
    LOG_ERROR("Failed to create Turbo quantizer %s",
              meta_.quantizer_name().c_str());
    return IndexError_NoExist;
  }
  ret = quantizer->init(raw_meta, meta_.quantizer_params());
  ivf_check_with_msg(ret, "Failed to initialize Turbo IVF quantizer");
  const bool matched_input =
      (raw_meta.data_type() == IndexMeta::DT_FP32 &&
       quantizer->input_data_type() == turbo::DataType::kFp32) ||
      (raw_meta.data_type() == IndexMeta::DT_FP16 &&
       quantizer->input_data_type() == turbo::DataType::kFp16);
  if (!matched_input || raw_meta.extra_meta_size() != 0) {
    LOG_ERROR("Turbo quantizer does not match IVF input metadata");
    return IndexError_InvalidFormat;
  }

  auto segment = container->get(IVF_TURBO_QUANTIZER_SEG_ID);
  if (!segment || (quantizer->require_train() && segment->data_size() == 0)) {
    LOG_ERROR("Missing Turbo IVF quantizer state");
    return IndexError_InvalidFormat;
  }
  if (segment->data_size() != 0) {
    IndexStorage::MemoryBlock data;
    if (segment->read(0, data, segment->data_size()) != segment->data_size()) {
      return IndexError_ReadData;
    }
    ret = quantizer->deserialize(data.data(), segment->data_size());
    ivf_check_with_msg(ret, "Failed to restore Turbo IVF quantizer");
  }

  if (quantizer->type() == turbo::QuantizeType::kRabit &&
      quantizer->require_train()) {
    return IndexError_NoReady;
  }
  const auto &output = quantizer->meta();
  if (output.data_type() != meta_.data_type() ||
      output.dimension() != meta_.dimension() ||
      output.element_size() != meta_.element_size() ||
      output.extra_meta_size() != meta_.extra_meta_size() ||
      output.metric_name() != meta_.metric_name() ||
      quantizer->quantized_datapoint_vector_length() != meta_.element_size() ||
      quantizer->dim() != static_cast<int>(raw_meta.dimension())) {
    LOG_ERROR("Turbo quantizer does not match the persisted IVF code layout");
    return IndexError_InvalidFormat;
  }

  packed_quantizer_ =
      dynamic_cast<turbo::PackedCodeQuantizer *>(quantizer.get());
  if (packed_quantizer_ &&
      (header_.block_vector_count != 32 ||
       header_.block_size != 32 * meta_.element_size() ||
       header_.inverted_body_size !=
           uint64_t{header_.block_count} * header_.block_size)) {
    return IndexError_InvalidFormat;
  }
  quantizer_ = std::move(quantizer);
  packed_query_ = {};
  query_distance_ = turbo::DistanceImpl{};
  calculator_ = std::make_shared<IVFDistanceCalculator>(
      meta_, nullptr, header_.block_vector_count);
  return 0;
}

int IVFEntity::bind_query(const void *query, const IndexQueryMeta &qmeta) {
  block_scanner_.reset();
  if (distance_quantizer_) {
    // The legacy pipeline has already converted the query to the posting
    // layout.
    query_distance_ = distance_quantizer_->distance(query, qmeta);
    return query_distance_.valid() ? 0 : IndexError_Unsupported;
  }
  if (!quantizer_) {
    return 0;
  }
  // Assigning an empty handle may retain its string capacity on libstdc++.
  // Destroy the moved-out owner before admitting the next query copy.
  (void)std::exchange(query_distance_, turbo::DistanceImpl{});
  packed_query_ = {};
  query_encoding_.reserve(quantizer_->quantized_query_vector_length());
  auto &encoded = query_encoding_.value;
  encoded.clear();
  IndexQueryMeta encoded_meta;
  int ret = quantizer_->quantize(query, qmeta, &encoded, &encoded_meta);
  ivf_check_with_msg(ret, "Failed to encode Turbo IVF query");
  if (encoded.size() != quantizer_->quantized_query_vector_length()) {
    LOG_ERROR("Unexpected Turbo IVF query code size");
    return IndexError_InvalidArgument;
  }
  if (packed_quantizer_) {
    packed_query_ = std::string_view(encoded.data(), encoded.size());
    return 0;
  }
  query_distance_ = quantizer_->distance(encoded.data(), encoded_meta);
  if (!query_distance_.valid()) {
    LOG_ERROR("Turbo quantizer does not support IVF posting distances");
    return IndexError_Unsupported;
  }
  if (scan_blocks_) block_scanner_ = quantizer_->block_scanner(query_distance_);
  if (block_scanner_) {
    if (!block_scanner_->set_reuse_coarse_dot(packed_scan_reuse_dot_))
      return IndexError_Unsupported;
  }
  return 0;
}

int IVFEntity::load(const IndexStorage::Pointer &container) try {
  block_scanner_.reset();
  scan_blocks_.reset();
  scan_list_offsets_.reset();
  int ret = this->load_header(container);
  ivf_check_error_code(ret);

  //! Load the remaining segments
  container_ = container;

  //! Load reformer state (e.g. rotation matrix) from the main container,
  //! which holds the rotator segment dumped at build time.
  ret = reformer_.load(container);
  ivf_check_error_code(ret);

  size_t expect_size = header_.inverted_body_size;
  inverted_ = load_segment(IVF_INVERTED_BODY_SEG_ID, expect_size);
  if (!inverted_) {
    LOG_ERROR("Failed to load segment, inverted_size=%zu block_count=%u",
              static_cast<size_t>(header_.inverted_body_size),
              header_.block_count);
    return IndexError_InvalidFormat;
  }

  expect_size = header_.inverted_list_count * sizeof(InvertedListMeta);
  inverted_meta_ = load_segment(IVF_INVERTED_META_SEG_ID, expect_size);
  if (!inverted_meta_) {
    LOG_ERROR("Failed to load segment, inverted_lists=%u",
              header_.inverted_list_count);
    return IndexError_InvalidFormat;
  }

  scan_blocks_ = container->get(IVF_TURBO_SCAN_SEG_ID);
  if (scan_blocks_) {
    if (!quantizer_ || !quantizer_->scan_block_size() ||
        header_.block_vector_count > 32 ||
        scan_blocks_->data_size() !=
            header_.block_count * quantizer_->scan_block_size())
      return IndexError_InvalidFormat;
    auto offsets = std::make_shared<std::vector<size_t>>();
    offsets->reserve(header_.inverted_list_count);
    size_t total = 0;
    for (size_t i = 0; i < header_.inverted_list_count; ++i) {
      IndexStorage::MemoryBlock meta_block;
      const auto *list = inverted_list_meta(i, meta_block);
      if (!list ||
          list->block_count != (static_cast<size_t>(list->vector_count) +
                                header_.block_vector_count - 1) /
                                   header_.block_vector_count)
        return IndexError_InvalidFormat;
      offsets->push_back(total);
      total += list->block_count;
    }
    if (total != header_.block_count) return IndexError_InvalidFormat;
    scan_list_offsets_ = std::move(offsets);
  }

  expect_size = header_.total_vector_count * sizeof(uint64_t);
  keys_ = load_segment(IVF_KEYS_SEG_ID, expect_size);
  if (!keys_) {
    return IndexError_InvalidFormat;
  }

  expect_size = header_.total_vector_count * sizeof(InvertedVecLocation);
  offsets_ = load_segment(IVF_OFFSETS_SEG_ID, expect_size);
  if (!offsets_) {
    return IndexError_InvalidFormat;
  }

  expect_size = header_.total_vector_count * sizeof(uint32_t);
  mapping_ = load_segment(IVF_MAPPING_SEG_ID, expect_size);
  if (!mapping_) {
    return IndexError_InvalidFormat;
  }

  norm_value_sqrt_ =
      meta_.metric_name() == "Euclidean" || meta_.metric_name() == "Manhattan";
  if (container_->get(IVF_INT8_QUANTIZED_PARAMS_SEG_ID) ||
      container->get(IVF_INT4_QUANTIZED_PARAMS_SEG_ID)) {
    expect_size =
        header_.inverted_list_count * sizeof(InvertedIntegerQuantizerParams);
    auto &seg_id = meta_.reformer_name() == kInt8ReformerName
                       ? IVF_INT8_QUANTIZED_PARAMS_SEG_ID
                       : IVF_INT4_QUANTIZED_PARAMS_SEG_ID;
    integer_quantizer_params_ = load_segment(seg_id, expect_size);
    if (!integer_quantizer_params_) {
      return IndexError_InvalidFormat;
    }
    norm_value_ = 0.0f;
  } else if (meta_.reformer_name() == kInt8ReformerName ||
             meta_.reformer_name() == kInt4ReformerName) {
    auto &scale_key = meta_.reformer_name() == kInt8ReformerName
                          ? INT8_QUANTIZER_REFORMER_SCALE
                          : INT4_QUANTIZER_REFORMER_SCALE;
    auto scale = meta_.reformer_params().get_as_float(scale_key);
    norm_value_ = this->convert_to_normalize_value(scale);
  } else {
    norm_value_ = 1.0f;
  }

  if (container_->get(IVF_FEATURES_SEG_ID)) {
    features_ = load_segment(IVF_FEATURES_SEG_ID, 0);
    if (!features_) {
      return IndexError_InvalidFormat;
    }
    if ((vector_count() == 0 && features_->data_size() != 0) ||
        (vector_count() != 0 && features_->data_size() % vector_count() != 0)) {
      LOG_ERROR("Invalid featureSegment size=%zu, totalVecs=%zu",
                features_->data_size(), vector_count());
      return IndexError_InvalidFormat;
    }
  }

  if (packed_quantizer_ &&
      (!features_ ||
       features_->data_size() !=
           vector_count() * quantizer_->dim() *
               (quantizer_->input_data_type() == turbo::DataType::kFp16
                    ? 2u
                    : 4u))) {
    LOG_ERROR("Packed IVF requires original vectors for fetch and merge");
    return IndexError_InvalidFormat;
  }

  if (inverted_->supports_read_chunks()) {
    IndexStorage::Segment::ReadChunks chunks;
    const size_t block_vecs = header_.block_vector_count;
    const size_t block_size = header_.block_size;
    for (size_t list_id = 0; list_id < header_.inverted_list_count; ++list_id) {
      IndexStorage::MemoryBlock meta_block;
      const auto *list = inverted_list_meta(list_id, meta_block);
      if (!list) return inverted_meta_->read_error();
      if (list->block_count !=
          (size_t(list->vector_count) + block_vecs - 1) / block_vecs)
        return IndexError_InvalidFormat;
      if (meta_.major_order() == IndexMeta::MO_ROW) {
        if (list->block_count) {
          const size_t tail =
              list->vector_count - (list->block_count - 1) * block_vecs;
          const size_t bytes =
              (list->block_count - 1) * block_size +
              (packed_quantizer_
                   ? block_size
                   : ailego_align(tail * meta_.element_size(), 32));
          if (list->offset > header_.inverted_body_size ||
              bytes > header_.inverted_body_size - list->offset)
            return IndexError_InvalidFormat;
          chunks.push_back({list->offset, bytes});
        }
        continue;
      }
      for (size_t i = 0; i < list->block_count; i += kBatchBlocks) {
        const size_t blocks = std::min(kBatchBlocks, list->block_count - i);
        const size_t items =
            std::min(blocks * block_vecs, list->vector_count - i * block_vecs);
        const size_t tail = items - (blocks - 1) * block_vecs;
        const size_t offset = list->offset + i * block_size;
        const size_t bytes =
            (blocks - 1) * block_size +
            (packed_quantizer_ ? block_size
                               : ailego_align(tail * meta_.element_size(), 32));
        if (offset > header_.inverted_body_size ||
            bytes > header_.inverted_body_size - offset)
          return IndexError_InvalidFormat;
        chunks.push_back({offset, bytes});
      }
    }
    std::sort(chunks.begin(), chunks.end(),
              [](const auto &a, const auto &b) { return a.offset < b.offset; });
    ret = inverted_->set_read_chunks(chunks);
    ivf_check_error_code(ret);
  }

  LOG_DEBUG(
      "Load inverted index done, docs=%u invertedListCnt=%u "
      "elementSize=%u metric=%s reformer=%s",
      header_.total_vector_count, header_.inverted_list_count,
      meta_.element_size(), meta_.metric_name().c_str(),
      meta_.reformer_name().c_str());
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

size_t IVFEntity::prefetch_list(size_t inverted_list_id, bool *accepted) const {
  if (accepted) *accepted = true;
  if (!inverted_->supports_read_chunks() ||
      meta_.major_order() != IndexMeta::MO_ROW ||
      inverted_list_id >= header_.inverted_list_count)
    return 0;
  IndexStorage::MemoryBlock meta;
  const auto *list = inverted_list_meta(inverted_list_id, meta);
  if (!list || !list->block_count) return 0;
  const size_t tail =
      list->vector_count - (list->block_count - 1) * header_.block_vector_count;
  const size_t bytes =
      (list->block_count - 1) * header_.block_size +
      (packed_quantizer_ ? header_.block_size
                         : ailego_align(tail * meta_.element_size(), 32));
  if (accepted) {
    *accepted = inverted_->try_prefetch(
        list->offset, bytes, IndexStorage::Segment::CachePriority::kLow);
  } else {
    inverted_->prefetch(list->offset, bytes,
                        IndexStorage::Segment::CachePriority::kLow);
  }
  return list->vector_count;
}

void IVFEntity::release_prefetch() const {
  ChunkReadStorage::release_prefetch(inverted_.get());
}

int IVFEntity::search(size_t inverted_list_id, const void *query,
                      const IndexFilter &filter, uint32_t *scan_count,
                      IndexCandidateHeap *heap,
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  if (block_scanner_)
    return search_packed(inverted_list_id, &filter, scan_count, heap,
                         context_stats, visitor);
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  IndexStorage::MemoryBlock meta_block;
  auto list_meta = this->inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, inverted_meta_->read_error());

  IndexStorage::MemoryBlock data;
  const size_t block_vecs = header_.block_vector_count;
  scatter_distances_.resize(block_vecs);
  auto &distances = scatter_distances_;
  const size_t batch_size = kBatchBlocks;
  const size_t block_size = header_.block_size;
  const size_t element_size = meta_.element_size();
  const auto distance = [this, query](const void *features, size_t count,
                                      float *out) {
    query_features_distance(query, features, count, out);
  };
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  if (row_major) {
    scatter_vector_.resize(packed_quantizer_ ? block_size : element_size);
  }
  float norm_val = 1.0f;
  const int norm_ret =
      inverted_list_normalize_value(inverted_list_id, &norm_val);
  if (norm_ret != 0) return norm_ret;
  IndexStorage::MemoryBlock list_data;
  if (row_major && inverted_->supports_read_chunks() &&
      list_meta->block_count) {
    const size_t tail =
        list_meta->vector_count - (list_meta->block_count - 1) * block_vecs;
    const size_t bytes =
        (list_meta->block_count - 1) * block_size +
        (packed_quantizer_ ? block_size
                           : ailego_align(tail * element_size, 32));
    inverted_->prefetch(list_meta->offset, bytes,
                        IndexStorage::Segment::CachePriority::kNormal);
    // One lease holds the entire chain through all scoring batches, including
    // transient reads that must not enter the long-lived cache.
    try {
      if (inverted_->read(list_meta->offset, list_data, bytes) != bytes)
        list_data.reset();
    } catch (const std::bad_alloc &) {
      list_data.reset();  // a tight budget may still execute in batch scratch
    }
  }
  for (size_t i = 0; i < list_meta->block_count; i += batch_size) {
    const size_t blocks = std::min(batch_size, list_meta->block_count - i);
    //! Read keys
    size_t items = std::min(blocks * block_vecs,
                            list_meta->vector_count - (i * block_vecs));
    IndexStorage::MemoryBlock keys_block;
    auto keys =
        get_keys(list_meta->id_offset + i * block_vecs, items, keys_block);
    if (!keys) {
      return keys_->read_error();
    }

    //! Borrow a slice of the complete-chain lease. If whole-chain admission
    //! failed, preserve the bounded batch-scatter execution path.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    auto &scatter_data = scatter_data_;
    auto release_scatter =
        ailego::ScopeGuard::Make([&] { scatter_data.reset(); });
    if (row_major) {
      if (list_data.data()) {
        scatter_data.reset();
        scatter_data.spans.push_back(
            {static_cast<const uint8_t *>(list_data.data()) + off -
                 list_meta->offset,
             size});
        scatter_data.size = size;
      } else if (inverted_->read_scatter(off, scatter_data, size) != size) {
        LOG_ERROR("Failed to scatter-read block, off=%zu, size=%zu", off, size);
        return inverted_->read_error();
      }
    } else if (inverted_->read(off, data, size) != size) {
      LOG_ERROR("Failed to read block, off=%zu, size=%zu", off, size);
      return inverted_->read_error();
    }
    ScatterCursor scatter_cursor(scatter_data);

    //! Compute distances for each block
    for (size_t b = 0; b < blocks; ++b) {
      const size_t vecs_count =
          std::min(block_vecs, list_meta->vector_count - (i + b) * block_vecs);
      auto block_keys = keys + b * block_vecs;
      size_t keeps = 0;
      ailego_assert_with(block_vecs <= sizeof(keeps) * 8, "bits overflow");
      for (size_t k = 0; k < vecs_count; ++k) {
        if (!filter(block_keys[k])) {
          keeps |= (1ULL << k);
        } else {
          ++(*context_stats->mutable_filtered_count());
        }
      }
      const size_t block_offset = b * block_size;
      if (block_offset > size) {
        LOG_ERROR("Invalid IVF block range, off=%zu, size=%zu", block_offset,
                  size);
        return IndexError_ReadData;
      }
      const size_t serialized_size = std::min(block_size, size - block_offset);
      if (keeps == 0) {
        if (row_major &&
            !calculate_row_major_block(&scatter_cursor, distance, vecs_count,
                                       element_size, serialized_size,
                                       scatter_vector_.data(), distances.data(),
                                       false, packed_quantizer_ != nullptr)) {
          LOG_ERROR("Invalid scatter-read IVF block, off=%zu, size=%zu",
                    off + block_offset, serialized_size);
          return IndexError_ReadData;
        }
        continue;
      }

      if (row_major) {
        if (!packed_quantizer_ && scatter_data.spans.size() == 1 &&
            (list_data.data() || inverted_->base_data())) {
          prefetch_posting_block(scatter_data.spans[0].data + block_offset,
                                 serialized_size);
        }
        if (!calculate_row_major_block(&scatter_cursor, distance, vecs_count,
                                       element_size, serialized_size,
                                       scatter_vector_.data(), distances.data(),
                                       true, packed_quantizer_ != nullptr)) {
          LOG_ERROR("Invalid scatter-read IVF block, off=%zu, size=%zu",
                    off + block_offset, serialized_size);
          return IndexError_ReadData;
        }
      } else {
        const void *block_data =
            static_cast<const char *>(data.data()) + block_offset;
        query_features_distance(query, block_data, vecs_count,
                                distances.data());
      }

      *(context_stats->mutable_dist_calced_count()) += vecs_count;

      uint32_t id_off = list_meta->id_offset + (i + b) * block_vecs;
      for (size_t k = 0; k < vecs_count; ++k) {
        if (keeps & (1ULL << k)) {
          if (block_keys[k] != kInvalidKey) {
            if (visitor)
              visitor(block_keys[k], distances[k] * norm_val);
            else
              heap->emplace(block_keys[k], distances[k] * norm_val, id_off + k);
          }
        }
      }
    }
  }

  *scan_count = list_meta->vector_count;
  return 0;
}

//! search in inverted list without filter
int IVFEntity::search(size_t inverted_list_id, const void *query,
                      uint32_t *scan_count, IndexCandidateHeap *heap,
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid() &&
      packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  if (block_scanner_)
    return search_packed(inverted_list_id, nullptr, scan_count, heap,
                         context_stats, visitor);
  ailego_assert_with(inverted_list_id < header_.inverted_list_count,
                     "invalid id");
  IndexStorage::MemoryBlock meta_block;
  auto list_meta = inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, inverted_meta_->read_error());

  IndexStorage::MemoryBlock data;
  const size_t block_vecs = header_.block_vector_count;
  scatter_distances_.resize(block_vecs);
  auto &distances = scatter_distances_;
  const size_t batch_size = kBatchBlocks;
  const size_t block_size = header_.block_size;
  const size_t element_size = meta_.element_size();
  const auto distance = [this, query](const void *features, size_t count,
                                      float *out) {
    query_features_distance(query, features, count, out);
  };
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  if (row_major) {
    scatter_vector_.resize(packed_quantizer_ ? block_size : element_size);
  }
  float norm_val = 1.0f;
  const int norm_ret =
      inverted_list_normalize_value(inverted_list_id, &norm_val);
  if (norm_ret != 0) return norm_ret;
  IndexStorage::MemoryBlock list_data;
  if (row_major && inverted_->supports_read_chunks() &&
      list_meta->block_count) {
    const size_t tail =
        list_meta->vector_count - (list_meta->block_count - 1) * block_vecs;
    const size_t bytes =
        (list_meta->block_count - 1) * block_size +
        (packed_quantizer_ ? block_size
                           : ailego_align(tail * element_size, 32));
    inverted_->prefetch(list_meta->offset, bytes,
                        IndexStorage::Segment::CachePriority::kNormal);
    try {
      if (inverted_->read(list_meta->offset, list_data, bytes) != bytes)
        list_data.reset();
    } catch (const std::bad_alloc &) {
      list_data.reset();
    }
  }
  for (size_t i = 0; i < list_meta->block_count; i += batch_size) {
    const size_t blocks = std::min(batch_size, list_meta->block_count - i);
    //! Read keys
    size_t items = std::min(blocks * block_vecs,
                            list_meta->vector_count - (i * block_vecs));
    IndexStorage::MemoryBlock keys_block;
    auto keys =
        get_keys(list_meta->id_offset + i * block_vecs, items, keys_block);
    if (!keys) {
      return keys_->read_error();
    }

    //! The whole-chain lease spans all batches; fallback pins only this batch.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    auto &scatter_data = scatter_data_;
    auto release_scatter =
        ailego::ScopeGuard::Make([&] { scatter_data.reset(); });
    if (row_major) {
      if (list_data.data()) {
        scatter_data.reset();
        scatter_data.spans.push_back(
            {static_cast<const uint8_t *>(list_data.data()) + off -
                 list_meta->offset,
             size});
        scatter_data.size = size;
      } else if (inverted_->read_scatter(off, scatter_data, size) != size) {
        LOG_ERROR("Failed to scatter-read block, off=%zu, size=%zu", off, size);
        return inverted_->read_error();
      }
    } else if (inverted_->read(off, data, size) != size) {
      LOG_ERROR("Failed to read block, off=%zu, size=%zu", off, size);
      return inverted_->read_error();
    }
    ScatterCursor scatter_cursor(scatter_data);

    //! Compute distances for each block
    for (size_t b = 0; b < blocks; ++b) {
      const size_t vecs_count =
          std::min(block_vecs, list_meta->vector_count - (i + b) * block_vecs);
      auto block_keys = keys + b * block_vecs;
      const size_t block_offset = b * block_size;
      if (block_offset > size) {
        LOG_ERROR("Invalid IVF block range, off=%zu, size=%zu", block_offset,
                  size);
        return IndexError_ReadData;
      }
      const size_t serialized_size = std::min(block_size, size - block_offset);
      if (row_major) {
        if (!packed_quantizer_ && scatter_data.spans.size() == 1 &&
            (list_data.data() || inverted_->base_data())) {
          prefetch_posting_block(scatter_data.spans[0].data + block_offset,
                                 serialized_size);
        }
        if (!calculate_row_major_block(&scatter_cursor, distance, vecs_count,
                                       element_size, serialized_size,
                                       scatter_vector_.data(), distances.data(),
                                       true, packed_quantizer_ != nullptr)) {
          LOG_ERROR("Invalid scatter-read IVF block, off=%zu, size=%zu",
                    off + block_offset, serialized_size);
          return IndexError_ReadData;
        }
      } else {
        const void *block_data =
            static_cast<const char *>(data.data()) + block_offset;
        query_features_distance(query, block_data, vecs_count,
                                distances.data());
      }
      for (size_t k = 0; k < vecs_count; ++k) {
        if (block_keys[k] != kInvalidKey) {
          uint32_t id = list_meta->id_offset + (i + b) * block_vecs + k;
          if (visitor)
            visitor(block_keys[k], distances[k] * norm_val);
          else
            heap->emplace(block_keys[k], distances[k] * norm_val, id);
        }
      }
      *(context_stats->mutable_dist_calced_count()) += vecs_count;
    }
  }

  *scan_count = list_meta->vector_count;
  return 0;
}

int IVFEntity::search_packed(size_t list_id, const IndexFilter *filter,
                             uint32_t *scan_count, IndexCandidateHeap *heap,
                             IndexContext::Stats *stats,
                             const CandidateVisitor &visitor) const {
  if (filter && filter->is_valid()) {
    return visitor ? search_packed_impl<true, true>(list_id, filter, scan_count,
                                                    heap, stats, visitor)
                   : search_packed_impl<true, false>(
                         list_id, filter, scan_count, heap, stats, visitor);
  }
  return visitor ? search_packed_impl<false, true>(list_id, nullptr, scan_count,
                                                   heap, stats, visitor)
                 : search_packed_impl<false, false>(
                       list_id, nullptr, scan_count, heap, stats, visitor);
}

// Stable mappings are scanned in place. Other backends fetch coarse codes and
// keys into bounded, reusable windows, releasing page pins before refinement.
// Full posting pages are still read only for blocks with surviving candidates.
template <bool HasFilter, bool HasVisitor>
int IVFEntity::search_packed_impl(size_t list_id, const IndexFilter *filter,
                                  uint32_t *scan_count,
                                  IndexCandidateHeap *heap,
                                  IndexContext::Stats *stats,
                                  const CandidateVisitor &visitor) const {
  if (list_id >= header_.inverted_list_count) return IndexError_OutOfRange;
  IndexStorage::MemoryBlock meta_block;
  const auto *stored_meta = inverted_list_meta(list_id, meta_block);
  if (!stored_meta) return IndexError_ReadData;
  const auto list = *stored_meta;
  meta_block.reset();
  *scan_count = 0;
  if (!list.vector_count) return 0;
  const size_t packed_size = quantizer_->scan_block_size();
  const size_t stride = meta_.element_size();
  const size_t block_vecs = header_.block_vector_count;
  const size_t coarse_offset = (*scan_list_offsets_)[list_id] * packed_size;
  const size_t key_offset = size_t(list.id_offset) * sizeof(uint64_t);
  const size_t row_bytes =
      size_t(list.block_count - 1) * header_.block_size +
      (size_t(list.vector_count) - size_t(list.block_count - 1) * block_vecs) *
          stride;
  const auto fits = [](size_t offset, size_t length, size_t total) {
    return offset <= total && length <= total - offset;
  };
  // The direct path bypasses Segment::read's range checks, so validate all
  // three list ranges once before constructing any mapped pointers.
  if (!fits(coarse_offset, size_t(list.block_count) * packed_size,
            scan_blocks_->data_size()) ||
      !fits(key_offset, size_t(list.vector_count) * sizeof(uint64_t),
            keys_->data_size()) ||
      !fits(list.offset, row_bytes, inverted_->data_size()))
    return IndexError_InvalidFormat;
  const auto *coarse_base = scan_blocks_->base_data();
  const auto *key_base = keys_->base_data();
  const auto *row_base = inverted_->base_data();
  const bool mapped_unfiltered = row_base && !HasFilter && !HasVisitor;
  const bool fused_candidates = mapped_unfiltered && packed_scan_pruning_;
  // At most 32 blocks and 64 KiB of coarse data. A single larger block is
  // allowed by the capability contract; RaBitQ blocks fit within 17 KiB.
  const size_t window_blocks =
      std::min(size_t(32), std::max(size_t(1), size_t(65536) / packed_size));
  if (!coarse_base) scan_buffer_.resize(window_blocks * packed_size);
  if (!key_base) scan_keys_.resize(window_blocks * block_vecs);
  if (!row_base) scatter_vector_.resize(stride);
  float worst = heap->full() ? heap->begin()->score()
                             : std::numeric_limits<float>::infinity();
  const auto rejected = [&](uint64_t key, float lower_bound) {
    if (!packed_scan_pruning_) return false;
    if constexpr (HasVisitor) {
      return visitor.threshold && lower_bound > visitor.threshold(key);
    } else {
      return lower_bound > worst;
    }
  };
  for (size_t first = 0; first < list.block_count; first += window_blocks) {
    const size_t blocks = std::min(window_blocks, list.block_count - first);
    const size_t items =
        std::min(blocks * block_vecs, list.vector_count - first * block_vecs);
    const size_t key_off = key_offset + first * block_vecs * sizeof(uint64_t);
    const uint64_t *window_keys;
    if (key_base) {
      window_keys = reinterpret_cast<const uint64_t *>(key_base + key_off);
    } else {
      const size_t bytes = items * sizeof(uint64_t);
      if (keys_->fetch(key_off, scan_keys_.data(), bytes) != bytes)
        return IndexError_ReadData;
      window_keys = scan_keys_.data();
    }
    // Delay coarse I/O until the first unfiltered candidate in the window.
    bool coarse_loaded = false;
    for (size_t b = 0; b < blocks; ++b) {
      const size_t block_id = first + b;
      const size_t id = list.id_offset + block_id * block_vecs;
      const size_t count = std::min(block_vecs, items - b * block_vecs);
      const uint64_t *keys = window_keys + b * block_vecs;
      uint32_t keeps = 0;
      for (size_t i = 0; i < count; ++i) {
        if (keys[i] == kInvalidKey) continue;
        // Mapped unfiltered scans can defer key checks until after pruning.
        // Stop at the first live key, retaining the all-deleted-block skip
        // without building a per-row mask for every live block.
        if (mapped_unfiltered) {
          keeps = 1;
          break;
        }
        if constexpr (HasFilter) {
          if ((*filter)(keys[i])) {
            ++(*stats->mutable_filtered_count());
            continue;
          }
        }
        keeps |= uint32_t(1) << i;
      }
      if (!keeps) {
        continue;
      }
      const void *packed;
      if (coarse_base) {
        packed = coarse_base + coarse_offset + block_id * packed_size;
      } else {
        if (!coarse_loaded) {
          const size_t bytes = blocks * packed_size;
          if (scan_blocks_->fetch(coarse_offset + first * packed_size,
                                  scan_buffer_.data(), bytes) != bytes)
            return IndexError_ReadData;
          coarse_loaded = true;
        }
        packed = scan_buffer_.data() + b * packed_size;
      }
      std::array<turbo::DistanceEstimate, 32> estimates;
      uint32_t candidates = 0;
      int ret = fused_candidates
                    ? block_scanner_->estimate_candidates(
                          packed, count, worst, estimates.data(), &candidates)
                    : block_scanner_->estimate(packed, count, estimates.data());
      if (ret != 0) return IndexError_InvalidFormat;
      *(stats->mutable_dist_calced_count()) += count;
      const auto consume = [&](const void *row, size_t i) {
        const float score = block_scanner_->refine(row, estimates[i]);
        if constexpr (HasVisitor) {
          visitor(keys[i], score);
        } else {
          heap->emplace(keys[i], score, id + i);
          if (heap->full()) worst = heap->begin()->score();
        }
      };
      const size_t off = list.offset + block_id * header_.block_size;
      if (row_base) {
        // No preliminary mask pass is needed when row access has no I/O cost.
        if (mapped_unfiltered) {
          if (packed_scan_pruning_) {
            while (candidates) {
              const size_t i = ailego_ctz32(candidates);
              candidates &= candidates - 1;
              if (estimates[i].lower_bound > worst) continue;
              if (keys[i] != kInvalidKey)
                consume(row_base + off + i * stride, i);
            }
          } else {
            for (size_t i = 0; i < count; ++i) {
              if (keys[i] != kInvalidKey)
                consume(row_base + off + i * stride, i);
            }
          }
        } else {
          for (size_t i = 0; i < count; ++i) {
            if ((keeps & (uint32_t(1) << i)) &&
                !rejected(keys[i], estimates[i].lower_bound))
              consume(row_base + off + i * stride, i);
          }
        }
      } else {
        for (size_t i = 0; i < count; ++i) {
          if ((keeps & (uint32_t(1) << i)) &&
              rejected(keys[i], estimates[i].lower_bound))
            keeps &= ~(uint32_t(1) << i);
        }
        if (!keeps) {
          continue;
        }
        IndexStorage::Segment::ScatterBlock rows;
        if (inverted_->read_scatter(off, rows, count * stride) !=
            count * stride)
          return IndexError_ReadData;
        ScatterCursor cursor(rows);
        for (size_t i = 0; i < count; ++i) {
          if (!(keeps & (uint32_t(1) << i)) ||
              rejected(keys[i], estimates[i].lower_bound)) {
            if (!cursor.skip(stride)) return IndexError_ReadData;
          } else if (cursor.contiguous_size() >= stride) {
            consume(cursor.data(), i);
            if (!cursor.skip(stride)) return IndexError_ReadData;
          } else {
            if (!cursor.copy(scatter_vector_.data(), stride))
              return IndexError_ReadData;
            consume(scatter_vector_.data(), i);
          }
        }
      }
    }
  }
  *scan_count = list.vector_count;
  return 0;
}

turbo::ManyToManyDistanceFunc IVFEntity::many_distance() const {
  const auto &quantizer = quantizer_ ? quantizer_ : distance_quantizer_;
  if (!quantizer || meta_.major_order() != IndexMeta::MO_ROW ||
      packed_quantizer_ || !query_distance_.batch_valid())
    return {};
  const auto type = quantizer->type();
  if (type != turbo::QuantizeType::kFp16 && type != turbo::QuantizeType::kFp32)
    return {};
  return quantizer->many_distance();
}

int IVFEntity::search_many(
    size_t inverted_list_id,
    const std::vector<const turbo::DistanceImpl *> &queries,
    const turbo::ManyToManyDistanceFunc &distance,
    const std::vector<IndexCandidateHeap *> &heaps,
    const std::vector<IndexContext::Stats *> &stats,
    uint32_t *scan_count) const {
  IndexStorage::MemoryBlock meta_block;
  const auto list_meta = inverted_list_meta(inverted_list_id, meta_block);
  ivf_assert(list_meta, IndexError_ReadData);
  const size_t block_vecs = header_.block_vector_count;
  const size_t block_size = header_.block_size;
  const size_t element_size = meta_.element_size();
  const size_t n = queries.size();
  const bool row_major = meta_.major_order() == IndexMeta::MO_ROW;
  std::vector<float> distances(block_vecs * n), tile;
  std::vector<const void *> rows(block_vecs), query_ptrs;
  for (const auto *q : queries) query_ptrs.push_back(q->query_storage().data());
  scatter_vector_.resize(element_size);
  const auto calculate = [&](const void *features, size_t m, float *out) {
    for (size_t i = 0; i < m; ++i) {
      rows[i] = static_cast<const char *>(features) + i * element_size;
    }
    if (n == 1) {
      queries[0]->batch(rows.data(), m, out);
      return;
    }
    // Full blocks already have the query-major output stride the kernel
    // expects. Only page fragments and the final partial block need a tile.
    if (m == block_vecs) {
      distance(rows.data(), query_ptrs.data(), m, n, queries[0]->dim(), out,
               nullptr);
      return;
    }
    tile.resize(m * n);
    distance(rows.data(), query_ptrs.data(), m, n, queries[0]->dim(),
             tile.data(), nullptr);
    const size_t offset = out - distances.data();
    for (size_t q = 0; q < n; ++q) {
      std::copy_n(tile.data() + q * m, m,
                  distances.data() + q * block_vecs + offset);
    }
  };
  float norm = 1.0f;
  const int norm_ret = inverted_list_normalize_value(inverted_list_id, &norm);
  if (norm_ret != 0) return norm_ret;
  for (size_t i = 0; i < list_meta->block_count; i += kBatchBlocks) {
    const size_t blocks = std::min(kBatchBlocks, list_meta->block_count - i);
    const size_t items =
        std::min(blocks * block_vecs, list_meta->vector_count - i * block_vecs);
    IndexStorage::MemoryBlock keys_block;
    const auto keys =
        get_keys(list_meta->id_offset + i * block_vecs, items, keys_block);
    if (!keys) return IndexError_ReadData;
    // Keep the existing key-before-vector pin lifetime for paged storage.
    const size_t off = list_meta->offset + i * block_size;
    const size_t size = posting_read_size(off, blocks, items);
    if (!size) return IndexError_InvalidFormat;
    IndexStorage::Segment::ScatterBlock data;
    IndexStorage::MemoryBlock column_data;
    if (row_major ? inverted_->read_scatter(off, data, size) != size
                  : inverted_->read(off, column_data, size) != size) {
      return IndexError_ReadData;
    }
    ScatterCursor cursor(data);
    for (size_t b = 0; b < blocks; ++b) {
      const size_t vecs =
          std::min(block_vecs, list_meta->vector_count - (i + b) * block_vecs);
      const size_t offset = b * block_size;
      if (offset > size) return IndexError_ReadData;
      if (!row_major) {
        // Full legacy blocks are interleaved; their partial tail is row-major.
        // Joint kernels consume the block directly and keep queries contiguous.
        // Unsupported metrics and partial blocks retain their M x 1 dispatch.
        const void *features =
            static_cast<const char *>(column_data.data()) + offset;
        calculator_->column_queries_distance(query_ptrs.data(), n, features,
                                             vecs, distances.data());
      } else if (!calculate_row_major_block(
                     &cursor, calculate, vecs, element_size,
                     std::min(block_size, size - offset),
                     scatter_vector_.data(), distances.data(), true, false))
        return IndexError_ReadData;
      for (size_t q = 0; q < n; ++q) {
        for (size_t k = 0; k < vecs; ++k) {
          const auto key = keys[b * block_vecs + k];
          if (key != kInvalidKey) {
            heaps[q]->emplace(key, distances[q * block_vecs + k] * norm,
                              list_meta->id_offset + (i + b) * block_vecs + k);
          }
        }
        *stats[q]->mutable_dist_calced_count() += vecs;
      }
    }
  }
  *scan_count = list_meta->vector_count;
  return 0;
}

int IVFEntity::search_by_keys(const std::vector<uint64_t> &keys,
                              const IndexFilter &filter,
                              IndexCandidateHeap *heap,
                              IndexContext::Stats *stats) const {
  if (!quantizer_) return IndexError_Unsupported;
  if (!query_distance_.valid() && packed_query_.empty()) {
    return IndexError_InvalidArgument;
  }
  scatter_distances_.resize(header_.block_vector_count);
  auto &distances = scatter_distances_;
  // Consecutive candidates in the same packed block reuse its distance scan.
  uint64_t cached_block = std::numeric_limits<uint64_t>::max();
  for (uint64_t key : keys) {
    if (key == kInvalidKey) continue;
    if (filter.is_valid() && filter(key)) {
      ++(*stats->mutable_filtered_count());
      continue;
    }
    uint32_t id;
    int ret = resolve_key(key, &id);
    if (ret == IndexError_NoExist) continue;
    ivf_check_error_code(ret);
    if (id >= vector_count()) continue;
    InvertedVecLocation loc(0, false);
    if (offsets_->fetch(id * sizeof(loc), &loc, sizeof(loc)) != sizeof(loc)) {
      return IndexError_ReadData;
    }
    if (loc.column_major) return IndexError_InvalidFormat;
    float score = 0;
    IndexStorage::MemoryBlock data;
    if (packed_quantizer_) {
      // Packed offsets retain logical row positions for locating block/lane.
      const uint64_t block =
          loc.offset / header_.block_size * header_.block_size;
      const size_t lane = (loc.offset - block) / meta_.element_size();
      if (lane >= header_.block_vector_count) return IndexError_InvalidFormat;
      if (block != cached_block) {
        if (inverted_->read(block, data, header_.block_size) !=
            header_.block_size) {
          return IndexError_ReadData;
        }
        query_features_distance(nullptr, data.data(),
                                header_.block_vector_count, distances.data());
        *stats->mutable_dist_calced_count() += header_.block_vector_count;
        cached_block = block;
      }
      score = distances[lane];
    } else {
      if (inverted_->read(loc.offset, data, meta_.element_size()) !=
          meta_.element_size()) {
        return IndexError_ReadData;
      }
      query_features_distance(nullptr, data.data(), 1, &score);
      ++(*stats->mutable_dist_calced_count());
    }
    heap->emplace(key, score, id);
  }
  return 0;
}

//! search all inverted list with filter
int IVFEntity::search(const void *query, const IndexFilter &filter,
                      IndexCandidateHeap *heap,
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  for (size_t i = 0; i < header_.inverted_list_count; ++i) {
    uint32_t scan_count;
    int ret = this->search(i, query, filter, &scan_count, heap, context_stats,
                           visitor);
    if (ret != 0) {
      return ret;
    }
  }

  return 0;
}

//! search all inverted list without filter
int IVFEntity::search(const void *query, IndexCandidateHeap *heap,
                      IndexContext::Stats *context_stats,
                      const CandidateVisitor &visitor) const {
  for (size_t i = 0; i < header_.inverted_list_count; ++i) {
    uint32_t scan_count;
    int ret = this->search(i, query, &scan_count, heap, context_stats, visitor);
    if (ret != 0) {
      return ret;
    }
  }

  return 0;
}

int IVFEntity::search_by_p_keys(const void *query,
                                const std::vector<uint64_t> &p_keys,
                                const IndexFilter &filter,
                                IndexCandidateHeap *heap,
                                IndexContext::Stats *context_stats,
                                const CandidateVisitor &visitor) const {
  if (packed_quantizer_) {
    return search_by_keys(p_keys, filter, heap, context_stats);
  }
  if ((quantizer_ || distance_quantizer_) && !query_distance_.valid()) {
    return IndexError_InvalidArgument;
  }
  for (uint64_t key : p_keys) {
    if (key == kInvalidKey) {
      continue;
    }
    if (filter.is_valid() && filter(key)) {
      ++(*context_stats->mutable_filtered_count());
      continue;
    }
    uint32_t id;
    int ret = resolve_key(key, &id);
    if (ret == IndexError_NoExist) continue;
    ivf_check_error_code(ret);
    float norm_value;
    ret = key_normalize_value(id, &norm_value);
    ivf_check_error_code(ret);
    IndexStorage::MemoryBlock vector;
    ret = read_posting_vector(id, vector);
    ivf_check_error_code(ret);
    float distance;
    if (block_scanner_) {
      distance = block_scanner_->score_row(vector.data(), query_distance_);
    } else if (quantizer_ || distance_quantizer_) {
      calculator_->query_features_distance(query_distance_, vector.data(), 1,
                                           &distance);
    } else {
      // Column-major postings have been gathered into one row by the reader.
      calculator_->query_features_distance(query, vector.data(), false, 1,
                                           &distance);
    }
    ++(*context_stats->mutable_dist_calced_count());
    if (visitor)
      visitor(key, distance * norm_value);
    else
      heap->emplace(key, distance * norm_value, id);
  }
  return 0;
}

int IVFEntity::key_normalize_value(uint32_t id, float *value) const {
  if (quantizer_ || !integer_quantizer_params_) {
    *value = quantizer_ ? 1.0f : norm_value_;
    return 0;
  }
  // Legacy per-centroid integer quantization uses a different posting scale
  // for each list. Local IDs are contiguous within each inverted list.
  size_t begin = 0;
  size_t end = inverted_list_count();
  while (begin < end) {
    const size_t mid = begin + (end - begin) / 2;
    size_t list_id = mid;
    IndexStorage::MemoryBlock list_block;
    const auto *list = inverted_list_meta(list_id, list_block);
    // Empty lists have no ID range; old indexes may retain id_offset=0.
    while (list && list->vector_count == 0 && list_id > begin) {
      list_block.reset();
      list = inverted_list_meta(--list_id, list_block);
    }
    if (!list) {
      return inverted_meta_->read_error();
    }
    if (list->vector_count == 0) {
      begin = mid + 1;
      continue;
    }
    if (id < list->id_offset) {
      end = list_id;
    } else if (id - list->id_offset >= list->vector_count) {
      begin = mid + 1;
    } else {
      list_block.reset();
      return inverted_list_normalize_value(list_id, value);
    }
  }
  return IndexError_InvalidFormat;
}

int IVFEntity::read_mapped_ids(size_t first, size_t count,
                               uint32_t *ids) const {
  if (!mapping_ || first > vector_count() || count > vector_count() - first)
    return IndexError_OutOfRange;
  const size_t bytes = count * sizeof(*ids);
  return mapping_->fetch(first * sizeof(*ids), ids, bytes) == bytes
             ? 0
             : mapping_->read_error();
}

int IVFEntity::read_local_keys(size_t first, size_t count,
                               uint64_t *keys) const {
  if (first > vector_count() || count > vector_count() - first)
    return IndexError_OutOfRange;
  const size_t bytes = count * sizeof(*keys);
  return keys_->fetch(first * sizeof(*keys), keys, bytes) == bytes
             ? 0
             : keys_->read_error();
}

int IVFEntity::read_list_meta(size_t list, InvertedListMeta *meta) const {
  if (list >= inverted_list_count()) return IndexError_OutOfRange;
  return inverted_meta_->fetch(list * sizeof(*meta), meta, sizeof(*meta)) ==
                 sizeof(*meta)
             ? 0
             : inverted_meta_->read_error();
}

int IVFEntity::read_original_rows(size_t id, size_t count, size_t row_bytes,
                                  IndexStorage::MemoryBlock &data) const {
  if (!features_ || !count || id >= vector_count() ||
      count > vector_count() - id || !row_bytes ||
      features_->data_size() / vector_count() != row_bytes) {
    return IndexError_InvalidFormat;
  }
  const size_t bytes = count * row_bytes;
  return features_->read(id * row_bytes, data, bytes) == bytes
             ? 0
             : features_->read_error();
}

int IVFEntity::fetch_local_row(size_t id, void *out, size_t row_bytes) const {
  if (id >= vector_count() || !out || !row_bytes)
    return IndexError_InvalidArgument;
  if (features_) {
    if (features_->data_size() / vector_count() != row_bytes)
      return IndexError_Mismatch;
    return features_->fetch(id * row_bytes, out, row_bytes) == row_bytes
               ? 0
               : features_->read_error();
  }
  if (row_bytes != meta_.element_size()) return IndexError_Mismatch;
  InvertedVecLocation location(0, false);
  int ret = posting_location(id, &location);
  if (ret != 0) return ret;
  if (!location.column_major)
    return inverted_->fetch(location.offset, out, row_bytes) == row_bytes
               ? 0
               : inverted_->read_error();
  const size_t unit = IndexMeta::AlignSizeof(meta_.data_type());
  if (!unit || row_bytes % unit || !block_vector_count() ||
      row_bytes > (SIZE_MAX - location.offset) / block_vector_count())
    return IndexError_InvalidFormat;
  auto *dest = static_cast<uint8_t *>(out);
  for (size_t pos = 0; pos < row_bytes; pos += unit) {
    if (inverted_->fetch(location.offset + pos * block_vector_count(),
                         dest + pos, unit) != unit)
      return inverted_->read_error();
  }
  return 0;
}

int IVFEntity::posting_location(size_t id,
                                InvertedVecLocation *location) const {
  if (id >= vector_count()) return IndexError_OutOfRange;
  const size_t size = sizeof(*location);
  return offsets_->fetch(id * size, location, size) == size
             ? 0
             : offsets_->read_error();
}

int IVFEntity::fetch_posting_span(size_t offset, size_t size, void *out) const {
  if (offset > inverted_->data_size() || size > inverted_->data_size() - offset)
    return IndexError_InvalidFormat;
  return inverted_->fetch(offset, out, size) == size ? 0
                                                     : inverted_->read_error();
}

int IVFEntity::read_posting_span(size_t offset, size_t size,
                                 IndexStorage::MemoryBlock &data) const {
  if (offset > inverted_->data_size() || size > inverted_->data_size() - offset)
    return IndexError_InvalidFormat;
  return inverted_->read(offset, data, size) == size ? 0
                                                     : inverted_->read_error();
}

int IVFEntity::get_vector(size_t id, IndexStorage::MemoryBlock &block) const
    try {
  if (!features_) return read_posting_vector(id, block);
  if (id >= vector_count()) return IndexError_OutOfRange;
  const size_t bytes = features_->data_size() / vector_count();
  auto output = IndexStorage::MemoryBlock::AllocateOwned(bytes);
  auto *dst = const_cast<void *>(output.data());
  if (features_->fetch(id * bytes, dst, bytes) != bytes)
    return features_->read_error();
  block = std::move(output);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFEntity::read_posting_vector(size_t id,
                                   IndexStorage::MemoryBlock &block) const try {
  if (id >= vector_count()) return IndexError_OutOfRange;
  const size_t bytes = meta_.element_size();
  auto output = IndexStorage::MemoryBlock::AllocateOwned(bytes);
  auto *dst = static_cast<uint8_t *>(const_cast<void *>(output.data()));
  InvertedVecLocation loc(0, false);
  if (offsets_->fetch(id * sizeof(loc), &loc, sizeof(loc)) != sizeof(loc))
    return offsets_->read_error();
  if (!loc.column_major) {
    if (inverted_->fetch(loc.offset, dst, bytes) != bytes)
      return inverted_->read_error();
  } else {
    const size_t unit = IndexMeta::AlignSizeof(meta_.data_type());
    if (!unit || !bytes || bytes % unit) return IndexError_InvalidFormat;
    const size_t columns = bytes / unit;
    const size_t step = size_t{block_vector_count()} * unit;
    const size_t read_size = step * (columns - 1) + unit;
    IndexStorage::Segment::ScatterBlock source;
    if (inverted_->read_scatter(loc.offset, source, read_size) != read_size)
      return inverted_->read_error();
    ScatterCursor cursor(source);
    for (size_t c = 0; c < columns; ++c) {
      if (!cursor.copy(dst + c * unit, unit)) return IndexError_ReadData;
      if (c + 1 < columns && !cursor.skip(step - unit))
        return IndexError_ReadData;
    }
  }
  block = std::move(output);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

uint32_t IVFEntity::key_to_id(uint64_t key) const {
  uint32_t id = std::numeric_limits<uint32_t>::max();
  resolve_key(key, &id);
  return id;
}

int IVFEntity::resolve_key(uint64_t key, uint32_t *id) const try {
  *id = std::numeric_limits<uint32_t>::max();
  //! Do binary search
  uint32_t start = 0UL;
  uint32_t end = vector_count();
  IndexStorage::MemoryBlock data;
  uint32_t idx = 0u;
  while (start < end) {
    idx = start + (end - start) / 2;
    if (ailego_unlikely(mapping_->read(idx * sizeof(uint32_t), data,
                                       sizeof(uint32_t)) != sizeof(uint32_t))) {
      LOG_ERROR("Failed to read mapping segment, idx=%u", idx);
      return mapping_->read_error();
    }
    IndexStorage::MemoryBlock key_block;
    uint32_t local_id = *reinterpret_cast<const uint32_t *>(data.data());
    data.reset();
    if (local_id >= vector_count()) return IndexError_InvalidFormat;
    if (ailego_unlikely(keys_->read(local_id * sizeof(uint64_t), key_block,
                                    sizeof(uint64_t)) != sizeof(uint64_t))) {
      LOG_ERROR("Read key from segment failed");
      return keys_->read_error();
    }
    const auto mkey = *static_cast<const uint64_t *>(key_block.data());
    if (mkey < key) {
      start = idx + 1;
    } else if (mkey > key) {
      end = idx;
    } else {
      *id = local_id;
      return 0;
    }
  }
  return IndexError_NoExist;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFEntity::get_vector_by_key(uint64_t key,
                                 IndexStorage::MemoryBlock &block) const {
  uint32_t id = 0;
  const int ret = resolve_key(key, &id);
  return ret != 0 ? ret : get_vector(id, block);
}

IVFEntity::Pointer IVFEntity::clone() const {
  auto entity = std::make_shared<IVFEntity>();
  return clone(entity);
}

IVFEntity::Pointer IVFEntity::clone(const IVFEntity::Pointer &entity) const {
  if (!entity) {
    LOG_ERROR("Failed to alloc IVFEntity");
    return nullptr;
  }

  auto inverted = inverted_->clone();
  ivf_assert_with_msg(inverted, nullptr, "Failed to clone inverted segment");

  auto inverted_meta = inverted_meta_->clone();
  ivf_assert_with_msg(inverted_meta, nullptr,
                      "Failed to clone inverted meta segment");

  auto keys = keys_->clone();
  ivf_assert_with_msg(keys, nullptr, "Failed to clone keys segment");

  auto offsets = offsets_->clone();
  ivf_assert_with_msg(offsets, nullptr, "Failed to clone offsets segment");

  auto mapping = mapping_->clone();
  ivf_assert_with_msg(mapping, nullptr, "Failed to clone mapping segment");

  IndexStorage::Segment::Pointer integer_quantizer_params;
  if (integer_quantizer_params_) {
    integer_quantizer_params = integer_quantizer_params_->clone();
    if (!integer_quantizer_params) {
      LOG_ERROR("Failed to clone integer quantizer params segment");
      return nullptr;
    }
  }
  IndexStorage::Segment::Pointer features;
  if (features_) {
    features = features_->clone();
    if (!features) {
      LOG_ERROR("Failed to clone features segment");
      return nullptr;
    }
  }

  entity->meta_ = this->meta_;
  entity->reformer_ = this->reformer_;
  entity->calculator_ = this->calculator_;
  entity->quantizer_ = this->quantizer_;
  entity->distance_quantizer_ = this->distance_quantizer_;
  entity->query_distance_ = turbo::DistanceImpl{};
  entity->block_scanner_.reset();
  entity->packed_scan_pruning_ = packed_scan_pruning_;
  entity->packed_scan_reuse_dot_ = packed_scan_reuse_dot_;
  entity->scan_blocks_ = scan_blocks_ ? scan_blocks_->clone() : nullptr;
  if (scan_blocks_ && !entity->scan_blocks_) return nullptr;
  entity->scan_list_offsets_ = scan_list_offsets_;
  entity->packed_quantizer_ = packed_quantizer_;
  entity->packed_query_ = {};
  entity->header_ = this->header_;
  entity->container_ = this->container_;

  entity->inverted_ = inverted;
  entity->inverted_meta_ = inverted_meta;
  entity->keys_ = keys;
  entity->offsets_ = offsets;
  entity->mapping_ = mapping;
  entity->integer_quantizer_params_ = integer_quantizer_params;
  entity->features_ = features;
  entity->norm_value_ = this->norm_value_;
  entity->norm_value_sqrt_ = this->norm_value_sqrt_;

  return entity;
}

IndexStorage::Segment::Pointer IVFEntity::load_segment(
    const std::string &seg_id, size_t expect_size) const {
  auto segment = container_->get(seg_id);
  if (!segment) {
    LOG_ERROR("Failed to get segment %s", seg_id.c_str());
    return nullptr;
  }
  if (expect_size && segment->data_size() != expect_size) {
    LOG_ERROR("Invalid segment %s size=%zu, total_vecs=%u", seg_id.c_str(),
              segment->data_size(), header_.total_vector_count);
    return nullptr;
  }
  return segment;
}

}  // namespace core
}  // namespace zvec
