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

#include "flat_streamer_entity.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <shared_mutex>
#include <zvec/core/framework/index_error.h>
#include "utility/legacy_read_buffer.h"
#include "utility/reusable_read_scratch.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

// Shared by writable Buffer Pool readers and overwrites.
class FlatOverwriteState {
 public:
  std::shared_mutex mutex;
  std::atomic<uint64_t> revision{0};
};

namespace {
template <typename Header>
int FetchFlatHeader(const IndexStorage::Segment::Pointer &segment,
                    size_t offset, Header &header) {
  if (!segment) return IndexError_ReadData;
  if (segment->fetch(offset, &header, sizeof(header)) == sizeof(header)) {
    return 0;
  }
  return segment->read_error();
}

ailego_force_inline int ReadFlatVector(
    IndexStorage::Segment &segment, size_t offset, size_t bytes, bool snapshot,
    IndexStorage::MemoryBlock &out,
    const IndexStorage::MemoryBlock *arena = nullptr, size_t arena_offset = 0) {
  if (snapshot) {
    auto owned = arena ? arena->share_scratch_slice(arena_offset, bytes)
                       : IndexStorage::MemoryBlock::AllocateOwned(bytes);
    if (segment.fetch(offset, owned.data_, bytes) != bytes)
      return segment.read_error();
    out = std::move(owned);
  } else if (segment.read(offset, out, bytes) != bytes) {
    const int status = segment.read_error();
    out.reset();
    return status;
  }
  return 0;
}

// A search may add to a caller-owned heap. Bound the new selection using its
// current worst score, then merge only the winners through the existing heap.
void ResetBatchTopK(turbo::BatchTopK *topk, const IndexDocumentHeap &heap) {
  float bound = heap.threshold();
  bool strict = false;
  if (heap.full() && heap.front().score() <= bound) {
    bound = heap.front().score();
    strict = true;
  }
  topk->reset(heap.limit(), bound, strict);
}

void MergeBatchTopK(turbo::BatchTopK *topk, IndexDocumentHeap *heap) {
  topk->finish();
  for (size_t i = 0; i < topk->size(); ++i) {
    const auto candidate = topk->result(i);
    heap->emplace(candidate.id, candidate.score);
  }
}
}  // namespace

int FlatContiguousStreamerEntity::evaluate_distances(
    const ContiguousStorage &storage, const void *query,
    const std::vector<uint64_t> *p_keys, const IndexFilter &filter,
    size_t batch_size, FlatSearchScratch *scratch,
    IndexContext::Stats *context_stats, IndexDocumentHeap *heap) const {
  if (!storage.vector_memory || !query || !scratch || batch_size == 0 ||
      !heap) {
    return IndexError_InvalidArgument;
  }

  auto &vector_ptrs = scratch->vector_ptrs;
  auto &extra_values = scratch->extra_values;
  auto &vector_keys = scratch->vector_keys;
  auto &distances = scratch->distances;
  auto &query_buffer = scratch->query_buffer;
  const size_t extra_size = extra_values_size();
  const bool has_extra_values = extra_size != 0;
  const size_t vector_data_size = meta().element_size() - extra_size;
  const void *batch_query = query;
  if (const auto &preprocess = batch_query_preprocess();
      preprocess != nullptr) {
    const size_t query_size = meta().element_size();
    query_buffer.resize(query_size);
    std::memcpy(query_buffer.data(), query, query_size);
    preprocess(query_buffer.data(), meta().dimension());
    batch_query = query_buffer.data();
  }
  vector_ptrs.clear();
  extra_values.clear();
  vector_keys.clear();
  vector_ptrs.reserve(batch_size);
  if (has_extra_values) extra_values.reserve(batch_size);
  vector_keys.reserve(batch_size);
  const size_t candidate_count =
      p_keys ? p_keys->size() : storage.vector_count - storage.deleted_count;
  const bool use_topk = heap->limit() < candidate_count;
  auto &topk = scratch->batch_topk;
  if (use_topk) ResetBatchTopK(&topk, *heap);

  auto evaluate_batch = [&]() {
    if (vector_ptrs.empty()) {
      return;
    }
    distances.resize(vector_ptrs.size());
    if (quantizer()) {
      quantizer()->calc_distance_dp_query_batch(
          vector_ptrs.data(), static_cast<int>(vector_ptrs.size()), query,
          distances.data());
    } else {
      const auto &batch_distance_func = batch_distance();
      if (batch_distance_func) {
        batch_distance_func(vector_ptrs.data(), batch_query, vector_ptrs.size(),
                            meta().dimension(), distances.data(),
                            has_extra_values ? extra_values.data() : nullptr);
      } else {
        const auto &distance_func = distance();
        for (size_t i = 0; i < vector_ptrs.size(); ++i) {
          distance_func(query, vector_ptrs[i], meta().dimension(),
                        distances.data() + i);
        }
      }
    }
    if (context_stats) {
      *context_stats->mutable_dist_calced_count() += vector_ptrs.size();
    }
    if (use_topk) {
      topk.push_block(distances.data(), vector_keys.data(), vector_ptrs.size());
    } else {
      for (size_t i = 0; i < vector_ptrs.size(); ++i) {
        heap->emplace(vector_keys[i], distances[i]);
      }
    }
    vector_ptrs.clear();
    extra_values.clear();
    vector_keys.clear();
  };

  auto append = [&](uint64_t key, const void *vector) {
    vector_ptrs.push_back(vector);
    if (has_extra_values) {
      extra_values.push_back(static_cast<const char *>(vector) +
                             vector_data_size);
    }
    vector_keys.push_back(key);
    if (vector_ptrs.size() == batch_size) {
      evaluate_batch();
    }
  };

  if (p_keys) {
    for (uint64_t key : *p_keys) {
      if (filter.is_valid() && filter(key)) {
        continue;
      }
      if (const void *vector = get_vector_ptr_by_key(storage, key)) {
        append(key, vector);
      }
    }
  } else {
    for (size_t position = 0; position < storage.vector_count; ++position) {
      if (storage.is_deleted(position)) continue;
      const uint64_t vector_key = storage.position_to_key.empty()
                                      ? position
                                      : storage.position_to_key[position];
      // Reject invalid keys before the user filter and count each rejection.
      if (vector_key == kInvalidKey ||
          (filter.is_valid() && filter(vector_key))) {
        if (context_stats) {
          ++(*context_stats->mutable_filtered_count());
        }
        continue;
      }
      const void *vector = get_vector_ptr(storage, position);
      if (!vector) {
        if (context_stats) {
          ++(*context_stats->mutable_filtered_count());
        }
        continue;
      }
      append(vector_key, vector);
    }
  }
  evaluate_batch();
  if (use_topk) MergeBatchTopK(&topk, heap);
  return 0;
}

FlatStreamerEntity::FlatStreamerEntity(IndexStreamer::Stats &stats)
    : stats_(stats) {}

std::shared_lock<std::shared_mutex> FlatStreamerEntity::lock_overwrite_reads()
    const {
  if (!overwrite_state_) return {};
  return std::shared_lock(overwrite_state_->mutex);
}

int FlatStreamerEntity::open(IndexStorage::Pointer storage,
                             const IndexMeta & /*mt*/) try {
  if (storage_) {
    LOG_ERROR("An storage instance is already opened");
    return IndexError_Duplicate;
  }
  // segments_[0] store the meta information of the linear list
  ailego_assert_with(segments_.size() == 0, "Invalid Size");

  key_info_map_lock_ = std::make_shared<ailego::SharedMutex>();
  if (const auto pool = storage->vec_buffer_pool(); pool && pool->writable()) {
    overwrite_state_ = std::allocate_shared<FlatOverwriteState>(
        ailego::BudgetedAllocator<FlatOverwriteState>{});
  }

  vec_unit_size_ = IndexMeta::AlignSizeof(index_meta_.data_type());
  vec_cols_ = index_meta_.element_size() / vec_unit_size_;
  meta_.header.block_size =
      ailego_align(sizeof(BlockHeader) + sizeof(DeletionMap) +
                       (stored_vector_size() + sizeof(uint64_t)) *
                           meta_.header.block_vector_count,
                   32);

  if (storage->get(FLAT_LINEAR_LIST_HEAD_SEG_ID) ||
      storage->get(FLAT_LINEAR_META_SEG_ID)) {
    int ret = this->load_storage(storage);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to load storage index");
      return ret;
    }
  } else {
    int ret = this->init_storage(storage);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to init storage");
      return ret;
    }
  }

  //! Create the distance calculator
  if (!quantizer_) {
    auto metric = IndexFactory::CreateMetric(index_meta_.metric_name());
    if (!metric) {
      LOG_ERROR("Failed to create metric %s",
                index_meta_.metric_name().c_str());
      return IndexError_NoExist;
    }
    int ret = metric->init(index_meta_, index_meta_.metric_params());
    if (ret != 0) {
      LOG_ERROR("Failed to initialize metric %s",
                index_meta_.metric_name().c_str());
      return ret;
    }
    row_distance_ = metric->distance();
    column_distance_ =
        metric->distance_matrix(meta_.header.block_vector_count, 1);
    batch_distance_ = metric->batch_distance();
    batch_query_preprocess_ = metric->get_query_preprocess_func();
    extra_values_size_ = metric->extra_values_size_per_vector();
    if (extra_values_size_ != 0 &&
        extra_values_size_ >= index_meta_.element_size()) {
      LOG_ERROR("Invalid Flat vector layout, vector_size=%u extra_size=%zu",
                index_meta_.element_size(), extra_values_size_);
      return IndexError_InvalidArgument;
    }
    metric_ = std::move(metric);
  }

  storage_ = storage;
  published_count_.store(meta_.header.total_vector_count,
                         std::memory_order_release);
  LOG_DEBUG("Open storage %s done, metric=%s", storage_->name().c_str(),
            index_meta_.metric_name().c_str());

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  published_count_.store(0, std::memory_order_release);
  decltype(segments_)().swap(segments_);
  decltype(segment_first_id_)().swap(segment_first_id_);
  storage_.reset();
  overwrite_state_.reset();
  key_info_map_lock_.reset();
  decltype(key_info_map_)().swap(key_info_map_);
  decltype(id_key_vector_)().swap(id_key_vector_);
  has_nonpositional_rows_ = false;
  has_deleted_rows_ = false;
  meta_.create_time = 0;
  meta_.update_time = 0;
  meta_.segment_count = 0;
  meta_.header.total_vector_count = 0;
  meta_.header.block_count = 0;
  meta_.header.block_size = 0;
  meta_.header.linear_body_size = 0;
  row_distance_ = nullptr;
  column_distance_ = nullptr;
  batch_distance_ = nullptr;
  batch_query_preprocess_ = nullptr;
  metric_.reset();
  extra_values_size_ = 0;
  meta_dirty_ = false;

  return 0;
}

int FlatStreamerEntity::flush_linear_meta() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!storage_ || !meta_dirty_) {
    return 0;
  }

  meta_.update_time = ailego::Realtime::Seconds();
  meta_.revision_id = stats_.revision_id();
  stats_.set_update_time(meta_.update_time);
  auto segment = storage_->get(FLAT_LINEAR_META_SEG_ID);
  if (ailego_unlikely(!segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (segment->write(0, &meta_, sizeof(meta_)) != sizeof(meta_)) {
    LOG_ERROR("Failed to write segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return IndexError_WriteData;
  }

  meta_dirty_ = false;

  return 0;
}

int FlatStreamerEntity::flush(uint64_t checkpoint) {
  int ret = this->flush_linear_meta();
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  if (checkpoint != 0) {
    storage_->refresh(checkpoint);
  }
  ret = storage_->flush();
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to refresh storage for %s", IndexError::What(ret));
    return ret;
  }
  if (checkpoint != 0) {
    stats_.set_check_point(checkpoint);
  }

  return 0;
}

int FlatStreamerEntity::add(uint64_t key, const void *vec, size_t size) try {
  std::lock_guard<std::mutex> lock(mutex_);
  if (assume_dense_positional_keys_ && key != vector_count()) {
    return IndexError_InvalidArgument;
  }
  if (filter_same_key_) {
    ResolvedRow existing;
    std::shared_lock<ailego::SharedMutex> key_lock(*key_info_map_lock_);
    const int status = resolve_key_locked(key, &existing);
    if (status == 0) {
      LOG_WARN("Try to add duplicate key, drop it");
      return IndexError_Duplicate;
    }
    if (status != IndexError_NoExist) return status;
  }
  if (size != static_cast<size_t>(index_meta_.element_size())) {
    LOG_ERROR("Failed to add, mismatch size %zu vs elemsize %u", size,
              index_meta_.element_size());
    return IndexError_Mismatch;
  }

  BlockLocation block;
  const int head_status = FetchFlatHeader(get_segment(0), 0, block);
  if (head_status != 0) return head_status;

  meta_dirty_ = true;
  if (!this->is_valid_block(block)) {
    int ret = this->alloc_block(block, &block);
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
  }

  int ret = this->add_to_block(block, key, vec, size);
  if (ret == IndexError_IndexFull) {
    ret = this->alloc_block(block, &block);
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
    ret = this->add_to_block(block, key, vec, size);
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
  }
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  (*stats_.mutable_added_count())++;
  stats_.set_revision_id(meta_.revision_id + 1);

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::search(const void *query, const IndexFilter &filter,
                               uint32_t *scan_count, IndexDocumentHeap *heap,
                               IndexContext::Stats *context_stats,
                               FlatSearchScratch *scratch,
                               size_t batch_size) const {
  if (use_external_vector_) return IndexError_Unsupported;
  if ((quantizer_ || batch_distance_) &&
      index_meta_.major_order() == IndexMeta::MO_ROW &&
      heap->limit() < vector_count()) {
    if (scratch) {
      return search_batch_rows(query, filter, scan_count, heap, context_stats,
                               scratch, batch_size);
    }
    FlatSearchScratch local_scratch;
    return search_batch_rows(query, filter, scan_count, heap, context_stats,
                             &local_scratch, batch_size);
  }
  IndexStorage::MemoryBlock head_block;
  this->get_head_block(head_block);
  const BlockLocation *bl =
      reinterpret_cast<const BlockLocation *>(head_block.data());
  if (ailego_unlikely(bl == nullptr)) {
    LOG_ERROR("Failed to get block loc");
    return IndexError_ReadData;
  }

  BlockLocation block = *bl;

  while (this->is_valid_block(block)) {
    IndexStorage::MemoryBlock block_header_block;
    this->get_block_header(block, block_header_block);
    const BlockHeader *hd =
        reinterpret_cast<const BlockHeader *>(block_header_block.data());
    if (ailego_unlikely(hd == nullptr)) {
      LOG_ERROR("Failed to get block header");
      return IndexError_ReadData;
    }

    if (hd->vector_count > 0) {
      *scan_count += hd->vector_count;
      IndexStorage::MemoryBlock deletion_map_block;
      this->get_block_deletion_map(block, deletion_map_block);
      const DeletionMap *deletion_map =
          reinterpret_cast<const DeletionMap *>(deletion_map_block.data());
      int status;
      if (filter.is_valid() || deletion_map->is_dirty()) {
        status = this->search_block(query, block, hd, 1.0, filter, deletion_map,
                                    heap, context_stats);
      } else {
        *(context_stats->mutable_dist_calced_count()) += hd->vector_count;
        status = this->search_block(query, block, hd, 1.0, heap);
      }
      if (status != 0) return status;
    }
    block = hd->next;
  }
  return 0;
}

int FlatStreamerEntity::search_batch_rows(
    const void *query, const IndexFilter &filter, uint32_t *scan_count,
    IndexDocumentHeap *heap, IndexContext::Stats *context_stats,
    FlatSearchScratch *scratch, size_t batch_size) const {
  const size_t stride = index_meta_.element_size();
  const size_t block_rows = block_vector_count();
  const size_t block_size = linear_block_size();
  const size_t metadata_size = sizeof(DeletionMap) + sizeof(BlockHeader);
  if (stride == 0 || block_rows == 0 || block_rows > 32 ||
      block_size < metadata_size ||
      block_rows > (block_size - metadata_size) / (stride + sizeof(uint64_t))) {
    return IndexError_InvalidFormat;
  }
  BlockLocation block;
  {
    IndexStorage::MemoryBlock head;
    if (get_head_block(head) != 0 || !head.data()) return IndexError_ReadData;
    std::memcpy(&block, head.data(), sizeof(block));
  }
  if (!is_valid_block(block)) return 0;

  const size_t capacity =
      std::max(size_t{1},
               std::min(batch_size ? batch_size : block_rows, vector_count()));
  auto &pointers = scratch->vector_ptrs;
  auto &keys = scratch->vector_keys;
  auto &distances = scratch->distances;
  auto &extra_values = scratch->extra_values;
  const bool has_extra_values = !quantizer_ && extra_values_size_ != 0;
  const size_t vector_data_size = stride - extra_values_size_;
  const void *batch_query = query;
  if (!quantizer_ && batch_query_preprocess_) {
    auto &query_buffer = scratch->query_buffer;
    query_buffer.resize(stride);
    std::memcpy(query_buffer.data(), query, stride);
    batch_query_preprocess_(query_buffer.data(), index_meta_.dimension());
    batch_query = query_buffer.data();
  }
  if (pointers.size() < capacity) pointers.resize(capacity);
  if (keys.size() < capacity) keys.resize(capacity);
  if (distances.size() < capacity) distances.resize(capacity);
  if (has_extra_values && extra_values.size() < capacity)
    extra_values.resize(capacity);
  auto &topk = scratch->batch_topk;
  ResetBatchTopK(&topk, *heap);
  size_t count = 0;
  auto flush = [&]() {
    if (count == 0) return;
    if (quantizer_) {
      if (count == 1) {
        distances[0] = quantizer_->calc_distance_dp_query(pointers[0], query);
      } else {
        quantizer_->calc_distance_dp_query_batch(
            pointers.data(), static_cast<int>(count), query, distances.data());
      }
    } else {
      batch_distance_(pointers.data(), batch_query, count,
                      index_meta_.dimension(), distances.data(),
                      has_extra_values ? extra_values.data() : nullptr);
    }
    *context_stats->mutable_dist_calced_count() += count;
    topk.push_block(distances.data(), keys.data(), count);
    count = 0;
  };

  IndexStorage::Segment::Pointer segment;
  uint32_t segment_id = 0;
  const uint8_t *base = nullptr;
  while (is_valid_block(block)) {
    if (block.segment_id != segment_id) {
      segment_id = block.segment_id;
      segment = get_segment(segment_id);
      if (!segment) return IndexError_ReadData;
      base = segment->base_data();
    }
    const size_t offset = get_block_offset(block.block_index);
    if (offset > segment->data_size() ||
        block_size > segment->data_size() - offset) {
      return IndexError_ReadData;
    }
    IndexStorage::MemoryBlock data;
    const uint8_t *body = base ? base + offset : nullptr;
    if (!body) {
      const auto lock = lock_overwrite_reads();
      if (segment->read(offset, data, block_size) != block_size || !data.data())
        return IndexError_ReadData;
      body = static_cast<const uint8_t *>(data.data());
    }
    BlockHeader header;
    DeletionMap deleted;
    std::memcpy(&header, body + block_size - sizeof(header), sizeof(header));
    std::memcpy(deleted.bitset.data(), body + block_size - metadata_size,
                sizeof(deleted));
    if (header.vector_count > block_rows) return IndexError_ReadData;
    *scan_count += header.vector_count;
    for (size_t row = 0; row < header.vector_count; ++row) {
      uint64_t key;
      std::memcpy(&key, body + block_rows * stride + row * sizeof(key),
                  sizeof(key));
      // User filters see only live, valid keys. Each rejected row contributes
      // once to filtered_count; only accepted rows reach the distance counter.
      if (key == kInvalidKey || deleted.test(row) ||
          (filter.is_valid() && filter(key))) {
        ++(*context_stats->mutable_filtered_count());
        continue;
      }
      pointers[count] = body + row * stride;
      if (has_extra_values) {
        extra_values[count] = body + row * stride + vector_data_size;
      }
      keys[count] = key;
      if (++count == capacity) flush();
    }
    // Stable mappings are owned by the entity's segment cache. Other rows
    // must be consumed before this MemoryBlock is released; never copy them
    // into an arena just to fill a batch.
    if (!base) flush();
    block = header.next;
  }
  flush();
  MergeBatchTopK(&topk, heap);
  return 0;
}

int FlatStreamerEntity::search_by_p_keys(const void *query,
                                         const std::vector<uint64_t> &p_keys,
                                         const IndexFilter &filter,
                                         IndexDocumentHeap *heap,
                                         FlatSearchScratch * /*scratch*/,
                                         size_t /*batch_size*/) const {
  if (use_external_vector_) return IndexError_Unsupported;
  for (uint64_t key : p_keys) {
    if (filter.is_valid() && filter(key)) {
      continue;
    }
    IndexStorage::MemoryBlock block;
    const int status = get_vector_by_key(key, block);
    if (status == IndexError_NoExist) continue;
    if (status != 0) return status;
    dist_t distance = 0;
    row_major_distance(query, block.data(), 1, &distance);
    heap->emplace(key, distance);
  }
  return 0;
}

int FlatStreamerEntity::read_block_payload(
    const BlockLocation &block, IndexStorage::MemoryBlock &vectors,
    IndexStorage::MemoryBlock &keys) const {
  const auto overwrite = lock_overwrite_reads();
  const auto segment = get_segment(block.segment_id);
  if (!segment) return IndexError_ReadData;
  const size_t rows = block_vector_count();
  const size_t vector_bytes = rows * index_meta_.element_size();
  const size_t key_bytes = rows * sizeof(uint64_t);
  if (segment->read(get_block_vector_offset(block.block_index, 0), vectors,
                    vector_bytes) != vector_bytes ||
      segment->read(get_block_key_offset(block.block_index, 0), keys,
                    key_bytes) != key_bytes)
    return segment->read_error();
  return 0;
}

//! Search in a block
int FlatStreamerEntity::search_block(const void *query, const BlockLocation &bl,
                                     const BlockHeader *hd, float norm_val,
                                     IndexDocumentHeap *heap) const {
  std::vector<float> distances(block_vector_count());
  IndexStorage::MemoryBlock vecs_block, keys_block;
  const int status = read_block_payload(bl, vecs_block, keys_block);
  if (status != 0) return status;
  const char *vecs = reinterpret_cast<const char *>(vecs_block.data());
  const uint64_t *keys = reinterpret_cast<const uint64_t *>(keys_block.data());
  row_major_distance(query, vecs, hd->vector_count, distances.data());
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keys[k] != kInvalidKey) {
      heap->emplace(keys[k], distances[k] * norm_val);
    }
  }
  return 0;
}

//! Search in a block with filter
int FlatStreamerEntity::search_block(const void *query, const BlockLocation &bl,
                                     const BlockHeader *hd, float norm_val,
                                     const IndexFilter &filter,
                                     const DeletionMap *deletion_map,
                                     IndexDocumentHeap *heap,
                                     IndexContext::Stats *context_stats) const {
  std::vector<float> distances(block_vector_count());

  IndexStorage::MemoryBlock vecs_block, keys_block;
  const int status = read_block_payload(bl, vecs_block, keys_block);
  if (status != 0) return status;
  const char *vecs = reinterpret_cast<const char *>(vecs_block.data());
  const uint64_t *keys = reinterpret_cast<const uint64_t *>(keys_block.data());

  DeletionMap keeps;
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (!deletion_map->test(k) && keys[k] != kInvalidKey &&
        (!filter.is_valid() || !filter(keys[k]))) {
      keeps.set(k);
    }
  }
  if (!keeps.is_dirty()) {
    (*context_stats->mutable_filtered_count()) += hd->vector_count;
    return 0;
  }
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keeps.test(k)) {
      auto cur_vec = vecs + index_meta_.element_size() * k;
      row_major_distance(query, cur_vec, 1, distances.data() + k);
      ++(*context_stats->mutable_dist_calced_count());
    }
  }
  for (size_t k = 0; k < hd->vector_count; ++k) {
    if (keeps.test(k)) {
      heap->emplace(keys[k], distances[k] * norm_val);
    } else {
      ++(*context_stats->mutable_filtered_count());
    }
  }
  return 0;
}

int FlatStreamerEntity::search_bf(const void *query, const IndexFilter &filter,
                                  IndexDocumentHeap *heap,
                                  IndexContext::Stats *context_stats) const {
  uint32_t scan_count = 0;
  return this->search(query, filter, &scan_count, heap, context_stats);
}

int FlatStreamerEntity::get_vector_by_position(
    uint32_t id, IndexStorage::MemoryBlock &block) const {
  block.reset();
  VectorLocation loc{};
  if (!locate_position(id, &loc)) return IndexError_NoExist;
  auto segment = this->get_segment(loc.segment_id);
  if (!segment ||
      segment->read(loc.offset, block, index_meta_.element_size()) !=
          index_meta_.element_size()) {
    LOG_ERROR("Failed to read vector by position, id=%u size=%u", id,
              index_meta_.element_size());
    block.reset();
    return segment ? segment->read_error() : IndexError_ReadData;
  }
  return 0;
}

int FlatStreamerEntity::get_key_by_position(uint32_t id, uint64_t *key) const {
  VectorLocation loc{};
  size_t offset;
  if (!locate_position(id, &loc, &offset)) return IndexError_NoExist;
  return FetchFlatHeader(get_segment(loc.segment_id), offset, *key);
}

int FlatStreamerEntity::get_live_keys_in_block(uint64_t first, size_t count,
                                               uint64_t *keys) const {
  const size_t block_rows = block_vector_count();
  DeletionMap deleted;
  if (!keys || block_rows == 0 || block_rows > deleted.bitset.size() ||
      first % block_rows != 0 || count > block_rows)
    return IndexError_InvalidArgument;
  if (count == 0) return 0;
  std::shared_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
  const auto overwrite = lock_overwrite_reads();
  VectorLocation location{};
  size_t key_offset;
  const size_t published = vector_count();
  if (first >= published || count > published - first ||
      !locate_row(first, &location, &key_offset)) {
    return IndexError_NoExist;
  }
  const auto segment = get_segment(location.segment_id);
  const size_t block = location.offset / linear_block_size();
  const int status =
      FetchFlatHeader(segment, get_block_deletion_map_offset(block), deleted);
  if (status != 0) return status;
  const size_t bytes = count * sizeof(*keys);
  if (segment->fetch(key_offset, keys, bytes) != bytes)
    return segment->read_error();

  for (size_t slot = 0; slot < count; ++slot) {
    uint64_t &key = keys[slot];
    if (deleted.test(slot) || key == kInvalidKey) {
      key = kInvalidKey;
      continue;
    }
    const auto binding = key_info_map_.find(key);
    const bool selected =
        binding != key_info_map_.end()
            ? binding->second.segment_id == location.segment_id &&
                  binding->second.offset ==
                      location.offset + slot * stored_vector_size()
            : !use_key_info_map_ && key == first + slot;
    if (!selected) key = kInvalidKey;
  }
  return 0;
}

int FlatStreamerEntity::get_deletion_map_by_position(
    uint32_t id, DeletionMap &deleted) const {
  VectorLocation loc{};
  if (!locate_position(id, &loc)) return IndexError_NoExist;
  return FetchFlatHeader(
      get_segment(loc.segment_id),
      get_block_deletion_map_offset(loc.offset / linear_block_size()), deleted);
}

int FlatContiguousStreamerEntity::search(
    const void *query, const IndexFilter &filter, uint32_t *scan_count,
    IndexDocumentHeap *heap, IndexContext::Stats *context_stats,
    FlatSearchScratch *scratch, size_t batch_size) const {
  auto storage = load_contiguous_storage();
  if (!storage) {
    return FlatStreamerEntity::search(query, filter, scan_count, heap,
                                      context_stats, scratch, batch_size);
  }

  FlatSearchScratch local_scratch;
  if (!scratch) {
    scratch = &local_scratch;
  }
  if (batch_size == 0) {
    batch_size = block_vector_count();
  }
  if (scan_count) {
    *scan_count += storage->vector_count - storage->deleted_count;
  }
  return evaluate_distances(*storage, query, nullptr, filter, batch_size,
                            scratch, context_stats, heap);
}

int FlatContiguousStreamerEntity::search_by_p_keys(
    const void *query, const std::vector<uint64_t> &p_keys,
    const IndexFilter &filter, IndexDocumentHeap *heap,
    FlatSearchScratch *scratch, size_t batch_size) const {
  auto storage = load_contiguous_storage();
  if (!storage) {
    return FlatStreamerEntity::search_by_p_keys(query, p_keys, filter, heap,
                                                scratch, batch_size);
  }

  FlatSearchScratch local_scratch;
  if (!scratch) {
    scratch = &local_scratch;
  }
  if (batch_size == 0) {
    batch_size = block_vector_count();
  }
  return evaluate_distances(*storage, query, &p_keys, filter, batch_size,
                            scratch, nullptr, heap);
}

int FlatStreamerEntity::search_by_p_keys_fast(
    const void * /*query*/, const std::vector<uint64_t> & /*keys*/,
    int64_t * /*output_ids*/, float * /*output_scores*/, size_t /*topk*/,
    FlatSearchScratch * /*scratch*/) const {
  return IndexError_NotImplemented;
}

int FlatContiguousStreamerEntity::search_by_p_keys_fast(
    const void *query, const std::vector<uint64_t> &keys, int64_t *output_ids,
    float *output_scores, size_t topk, FlatSearchScratch *scratch) const {
  if (!query || !output_ids || topk == 0 || !scratch) {
    return IndexError_InvalidArgument;
  }
  // Hold the same immutable generation for pointer lookup and evaluation.
  // A concurrent degrade/add cannot free its rows while this call is active.
  auto storage = load_contiguous_storage();
  if (!storage || !storage->vector_memory || keys.size() < topk ||
      (quantizer() &&
       keys.size() > static_cast<size_t>(std::numeric_limits<int>::max()))) {
    return IndexError_NotImplemented;
  }
  auto &ptrs = scratch->vector_ptrs;
  auto &extras = scratch->extra_values;
  auto &distances = scratch->distances;
  const size_t count = keys.size();
  const size_t extra_size = extra_values_size();
  const bool has_extras = extra_size != 0;
  const size_t vector_data_size = meta().element_size() - extra_size;
  ptrs.resize(count);
  extras.resize(has_extras ? count : 0);
  distances.resize(count);
  for (size_t i = 0; i < count; ++i) {
    ptrs[i] = get_vector_ptr_by_key(*storage, keys[i]);
    if (!ptrs[i]) return IndexError_NotImplemented;
    if (has_extras) {
      extras[i] = static_cast<const char *>(ptrs[i]) + vector_data_size;
    }
  }
  // Use the same prepared-query dispatch as the regular Flat search.
  if (quantizer()) {
    quantizer()->calc_distance_dp_query_batch(
        ptrs.data(), static_cast<int>(count), query, distances.data());
  } else {
    const void *batch_query = query;
    if (const auto &preprocess = batch_query_preprocess();
        preprocess != nullptr) {
      auto &buffer = scratch->query_buffer;
      buffer.resize(meta().element_size());
      std::memcpy(buffer.data(), query, buffer.size());
      preprocess(buffer.data(), meta().dimension());
      batch_query = buffer.data();
    }
    if (const auto &batch = batch_distance(); batch) {
      batch(ptrs.data(), batch_query, count, meta().dimension(),
            distances.data(), has_extras ? extras.data() : nullptr);
    } else {
      for (size_t i = 0; i < count; ++i) {
        distance()(query, ptrs[i], meta().dimension(), distances.data() + i);
      }
    }
  }
  // Use the same heap operations and score-only ordering as IndexDocumentHeap,
  // with lightweight key/score entries rather than full result documents.
  ailego::KeyValueHeap<uint64_t, float> documents(topk);
  for (size_t i = 0; i < count; ++i) {
    // Match the regular heap: NaN and positive overflow are not candidates.
    // Let that path decide the result count without modifying caller output.
    if (!(distances[i] <= std::numeric_limits<float>::max())) {
      return IndexError_NotImplemented;
    }
    documents.emplace(keys[i], distances[i]);
  }
  documents.sort();
  for (size_t i = 0; i < topk; ++i) {
    output_ids[i] = static_cast<int64_t>(documents[i].first);
    if (output_scores) output_scores[i] = documents[i].second;
  }
  return 0;
}

int FlatContiguousStreamerEntity::build_contiguous_memory() {
  degrade_to_mmap();

  const size_t count = vector_count();
  if (count == 0) {
    return 0;
  }

  const size_t vector_size = meta().element_size();
  const size_t stride =
      (vector_size + kVectorAlignment - 1) & ~(kVectorAlignment - 1);
  const size_t data_size = count * stride;
  const size_t allocation_size =
      ailego::MemoryHelper::AlignHugePageSize(data_size);
  char *raw = static_cast<char *>(
      ailego::MemoryHelper::AllocateHugePage(allocation_size));
  if (!raw) {
    LOG_ERROR("Failed to allocate Flat contiguous memory, size=%zu",
              allocation_size);
    return IndexError_Runtime;
  }

  auto storage = std::make_shared<ContiguousStorage>();
  storage->vector_memory =
      std::shared_ptr<char>(raw, ContiguousDeleter{allocation_size});
  storage->vector_stride = stride;
  storage->vector_count = count;

  const size_t block_rows = block_vector_count();
  DeletionMap deleted;
  for (uint32_t id = 0; id < count; ++id) {
    const size_t slot = id % block_rows;
    if (slot == 0) {
      const int ret = get_deletion_map_by_position(id, deleted);
      if (ret != 0) return ret;
    }
    if (deleted.test(slot)) {
      if (storage->deleted_rows.empty()) storage->deleted_rows.resize(count);
      storage->deleted_rows[id] = true;
      ++storage->deleted_count;
    }

    IndexStorage::MemoryBlock block;
    uint64_t vector_key = kInvalidKey;
    int ret = get_key(id, &vector_key);
    if (ret == 0) ret = get_vector_by_position(id, block);
    if (ret != 0 || block.data() == nullptr) {
      LOG_ERROR("Failed to load Flat vector into contiguous memory, id=%u", id);
      return IndexError_ReadData;
    }
    std::memcpy(raw + static_cast<size_t>(id) * stride, block.data(),
                vector_size);
    // An empty table encodes an identity mapping, verified while loading.
    // Materialize the prefix only if a stored key breaks that invariant.
    if (vector_key != id && storage->position_to_key.empty()) {
      storage->position_to_key.resize(count);
      std::iota(storage->position_to_key.begin(),
                storage->position_to_key.begin() + id, uint64_t{0});
    }
    if (!storage->position_to_key.empty()) {
      storage->position_to_key[id] = vector_key;
    }
  }
  if (!storage->position_to_key.empty()) {
    copy_key_positions(storage->key_to_position);
    // Full scans traverse physical rows. Keep only the rows selected by the
    // rebuilt key directory, plus implicit positional keys when ID mapping
    // is disabled.
    auto &keys = storage->position_to_key;
    if (use_key_info_map()) {
      std::fill(keys.begin(), keys.end(), kInvalidKey);
    } else {
      for (size_t id = 0; id < keys.size(); ++id) {
        if (keys[id] != id) keys[id] = kInvalidKey;
      }
    }
    for (const auto &[key, position] : storage->key_to_position) {
      if (position < keys.size()) keys[position] = key;
    }
  }

  std::atomic_store_explicit(
      &contiguous_storage_,
      std::shared_ptr<const ContiguousStorage>(std::move(storage)),
      std::memory_order_release);
  LOG_INFO(
      "Built Flat contiguous memory: vectors=%zu vector_size=%zu "
      "vector_stride=%zu memory=%zu",
      count, vector_size, stride, allocation_size);
  return 0;
}

void FlatContiguousStreamerEntity::degrade_to_mmap() {
  std::shared_ptr<const ContiguousStorage> empty;
  auto storage = std::atomic_exchange_explicit(
      &contiguous_storage_, std::move(empty), std::memory_order_acq_rel);
  if (storage) {
    LOG_INFO("Flat contiguous entity degraded to mmap mode for insertion");
  }
}

int FlatContiguousStreamerEntity::close() {
  degrade_to_mmap();
  return FlatStreamerEntity::close();
}

int FlatContiguousStreamerEntity::add(uint64_t key, const void *vec,
                                      size_t size) {
  degrade_to_mmap();
  return FlatStreamerEntity::add(key, vec, size);
}

int FlatContiguousStreamerEntity::add_vector_with_id(uint32_t id,
                                                     const void *query,
                                                     uint32_t element_size) {
  degrade_to_mmap();
  return FlatStreamerEntity::add_vector_with_id(id, query, element_size);
}

const void *FlatContiguousStreamerEntity::get_vector_ptr_by_key(
    const ContiguousStorage &storage, uint64_t key) const {
  const auto live_vector = [&](size_t position) -> const void * {
    return storage.is_deleted(position) ? nullptr
                                        : get_vector_ptr(storage, position);
  };
  if (storage.position_to_key.empty()) {
    return key < storage.vector_count ? live_vector(key) : nullptr;
  }
  if (!use_key_info_map() && key < storage.position_to_key.size() &&
      storage.position_to_key[key] == key) {
    if (const void *vector = live_vector(key)) return vector;
  }
  const auto it = storage.key_to_position.find(key);
  return it == storage.key_to_position.end() ? nullptr
                                             : live_vector(it->second);
}

const void *FlatContiguousStreamerEntity::get_vector_ptr(
    const ContiguousStorage &storage, size_t position) const {
  if (!storage.vector_memory || position >= storage.vector_count) {
    return nullptr;
  }
  return storage.vector_memory.get() + position * storage.vector_stride;
}

const void *FlatStreamerEntity::get_vector_by_key(uint64_t key) const {
  if (use_external_vector_) return nullptr;
  // Keep the legacy pointer valid until the next call on this thread.
  static thread_local LegacyReadBuffer buffer;
  IndexStorage::MemoryBlock block;
  return get_vector_by_key(key, block) == 0
             ? buffer.assign(block, index_meta_.element_size())
             : nullptr;
}

int FlatStreamerEntity::confirm_positional_key(uint64_t key,
                                               const VectorLocation &location,
                                               size_t key_offset) const {
  const auto segment = get_segment(location.segment_id);
  uint64_t stored_key;
  int status = FetchFlatHeader(segment, key_offset, stored_key);
  if (status != 0) return status;
  if (stored_key != key) return IndexError_NoExist;
  if (!has_deleted_rows_) return 0;
  const size_t block = location.offset / linear_block_size();
  const size_t slot =
      (key_offset - get_block_key_offset(block, 0)) / sizeof(stored_key);
  DeletionMap deleted;
  status =
      FetchFlatHeader(segment, get_block_deletion_map_offset(block), deleted);
  if (status != 0) return status;
  return deleted.test(slot) ? IndexError_NoExist : 0;
}

int FlatStreamerEntity::resolve_key_locked(uint64_t key,
                                           ResolvedRow *row) const {
  if (key == kInvalidKey) return IndexError_NoExist;
  const auto mapped = key_info_map_.find(key);
  if (mapped != key_info_map_.end()) {
    row->vector = mapped->second;
    row->alias = !use_key_info_map_;
    return 0;
  }
  if (use_key_info_map_) return IndexError_NoExist;
  row->alias = false;
  size_t offset;
  if (!locate_position(key, &row->vector, &offset)) return IndexError_NoExist;
  if (!has_nonpositional_rows_) return 0;
  return confirm_positional_key(key, row->vector, offset);
}

int FlatStreamerEntity::get_vector_by_key(
    uint64_t key, IndexStorage::MemoryBlock &block) const try {
  block.reset();
  if (!storage_) return IndexError_NoReady;
  if (use_external_vector_) return IndexError_Unsupported;
  ResolvedRow row;
  std::shared_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
  const auto overwrite = lock_overwrite_reads();
  const int status = resolve_key_locked(key, &row);
  if (status != 0) return status;
  if (!row.alias) lock.unlock();

  const auto segment = get_segment(row.vector.segment_id);
  if (!segment) return IndexError_ReadData;
  return ReadFlatVector(*segment, row.vector.offset, index_meta_.element_size(),
                        row.alias, block);
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int FlatStreamerEntity::get_vectors_by_key(
    const uint64_t *keys, uint32_t count,
    std::vector<IndexStorage::MemoryBlock> &blocks,
    ReusableReadScratch &scratch) const try {
  blocks.clear();
  if (!storage_) return IndexError_NoReady;
  if (use_external_vector_) return IndexError_Unsupported;
  if (!keys && count) return IndexError_InvalidArgument;
  if (!count) return 0;
  if (count > blocks.max_size()) return IndexError_NoMemory;

  constexpr size_t kInlineBatch = 128;
  std::array<ResolvedRow, kInlineBatch> inline_locations;
  ailego::BudgetedVector<ResolvedRow> overflow;
  auto *locations = inline_locations.data();
  if (count > inline_locations.size()) {
    overflow.resize(count);
    locations = overflow.data();
  }
  std::shared_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
  const auto overwrite = lock_overwrite_reads();
  const bool mapped_storage = storage_->name() == "MMapFileStorage" ||
                              storage_->name() == "MMapFileReadStorage";
  bool holds_nonpositional = false;
  for (uint32_t i = 0; i < count; ++i) {
    auto &location = locations[i];
    const int resolved = resolve_key_locked(keys[i], &location);
    if (resolved != 0) return resolved;
    holds_nonpositional |= location.alias;
  }
  if (!holds_nonpositional) lock.unlock();

  if (count > blocks.capacity()) {
    ailego::MemoryReservation reservation;
    reservation.add_for_allocation(sizeof(blocks.front()) * count,
                                   [&] { blocks.reserve(count); });
  }
  const size_t bytes = index_meta_.element_size();
  constexpr size_t alignment = AILEGO_CACHE_LINE_SIZE;
  const size_t stride = ailego_align(bytes, alignment);
  IndexStorage::MemoryBlock arena;
  // Per-row ownership remains available when the optional arena does not fit.
  if (mapped_storage && stride &&
      count <= ReusableReadScratch::kMaxBytes / stride) {
    const size_t arena_bytes = count * stride;
    const auto allocate = [&] {
      auto backing = std::allocate_shared<ailego::BudgetedAlignedBuffer>(
          ailego::OptionalBudgetedAllocator<ailego::BudgetedAlignedBuffer>{});
      backing->resize_optional(arena_bytes, alignment);
      return IndexStorage::MemoryBlock::MakeSharedView(backing->data(),
                                                       backing);
    };
    try {
      arena = scratch.acquire<false>(arena_bytes, alignment, true, allocate);
      arena.scratch_size_ = arena_bytes;
    } catch (const std::bad_alloc &) {
      // A compact owned row can still fit without the arena's padding.
    }
  }

  IndexStorage::Segment::Pointer segment;
  size_t segment_id = 0;
  const auto *snapshots = arena.data() ? &arena : nullptr;
  for (uint32_t i = 0; i < count; ++i) {
    const auto &location = locations[i];
    const auto &loc = location.vector;
    if (!segment || loc.segment_id != segment_id) {
      segment_id = loc.segment_id;
      segment = get_segment(segment_id);
    }
    if (!segment) {
      blocks.clear();
      return IndexError_ReadData;
    }
    IndexStorage::MemoryBlock block;
    const int status = ReadFlatVector(*segment, loc.offset, bytes,
                                      mapped_storage || location.alias, block,
                                      snapshots, i * stride);
    if (status != 0) {
      blocks.clear();
      return status;
    }
    OwnMappedVector(block, bytes);
    blocks.push_back(std::move(block));
  }
  return 0;
} catch (const std::bad_alloc &) {
  blocks.clear();
  return IndexError_NoMemory;
}

int FlatStreamerEntity::retain_stable_data(
    std::shared_ptr<const void> *lifetime) const {
  if (!lifetime) return IndexError_InvalidArgument;
  // MBT_MMAP also describes caller-managed scratch, so its tag alone cannot
  // establish that iterator data remains valid across reads.
  if (use_external_vector_ || !storage_ ||
      (storage_->name() != "MMapFileStorage" &&
       storage_->name() != "MMapFileReadStorage")) {
    return IndexError_NotImplemented;
  }
  *lifetime = storage_;
  return 0;
}

IndexProvider::Iterator::Pointer FlatStreamerEntity::creater_iterator() const {
  // An external scan requires a request-bound source.
  if (use_external_vector_ || !storage_) return nullptr;
  auto entity = std::make_shared<FlatStreamerEntity>(stats_);
  {
    std::lock_guard<std::mutex> write_lock(mutex_);
    std::lock_guard<std::mutex> segments_lock(segments_mutex_);
    entity->index_meta_ = index_meta_;
    entity->storage_ = storage_;
    entity->overwrite_state_ = overwrite_state_;
    entity->meta_ = meta_;
    entity->segments_ = segments_;
    entity->published_count_.store(vector_count(), std::memory_order_relaxed);
  }
  // Only the segment handles and layout are needed for sequential reads.
  for (auto &segment : entity->segments_) {
    segment = segment->clone();
    if (!segment) return nullptr;
  }

  return std::make_unique<Iterator>(entity);
}

FlatStreamerEntity::Iterator::Iterator(
    const FlatStreamerEntity::Pointer &entity)
    : entity_(entity),
      buffered_(entity->storage_->vec_buffer_pool() != nullptr),
      element_size_(entity->index_meta_.element_size()),
      overwrite_revision_(entity->overwrite_state_
                              ? &entity->overwrite_state_->revision
                              : nullptr),
      remaining_(entity->vector_count()) {
  read_next_block();
}

void FlatStreamerEntity::Iterator::read_next_block() {
  if (remaining_ == 0) return;
  window_end_ = 0;
  const size_t block_size = entity_->linear_block_size();
  while (segment_id_ < entity_->segments_.size()) {
    auto &segment = entity_->segments_[segment_id_];
    const size_t off = block_index_ * block_size;
    if (off + block_size > segment->data_size()) {
      ++segment_id_;
      block_index_ = 0;
      continue;
    }
    BlockHeader header{};
    if (buffered_) {
      status_ =
          FetchFlatHeader(segment, off + block_size - sizeof(header), header);
      if (status_ != 0) return;
    } else {
      block_.reset();
      if (segment->read(off, block_, block_size) != block_size) {
        status_ = segment->read_error();
        return;
      }
      data_ = block_.data();
      std::memcpy(
          &header,
          static_cast<const char *>(data_) + block_size - sizeof(header),
          sizeof(header));
    }
    if (header.vector_count == 0) {
      ++block_index_;
      continue;
    }
    if (header.vector_count > entity_->block_vector_count()) {
      status_ = IndexError_InvalidFormat;
      return;
    }
    block_vector_count_ = std::min<size_t>(header.vector_count, remaining_);
    block_vector_index_ = 0;
    if (buffered_) {
      read_key_batch();
      return;
    }
    keys_ = reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const char *>(data_) +
        element_size_ * entity_->block_vector_count());
    return;
  }

  status_ = IndexError_ReadData;
}

void FlatStreamerEntity::Iterator::read_key_batch() const try {
  const auto overwrite = entity_->lock_overwrite_reads();
  if (status_ == 0) fetch_key_batch();
} catch (const std::bad_alloc &) {
  status_ = IndexError_NoMemory;
}

void FlatStreamerEntity::Iterator::fetch_key_batch() const {
  const uint64_t revision = overwrite_revision();
  if (key_revision_ != revision) {
    window_end_ = 0;
    key_revision_ = revision;
  }
  const uint32_t first = block_vector_index_ - block_vector_index_ % kKeyBatch;
  const size_t count = std::min(kKeyBatch, size_t{block_vector_count_ - first});
  const size_t bytes = count * sizeof(key_batch_.front());
  const size_t offset = entity_->get_block_key_offset(block_index_, first);
  const auto &segment = entity_->segments_[segment_id_];
  if (segment->fetch(offset, key_batch_.data(), bytes) != bytes) {
    status_ = segment->read_error();
  }
}

const void *FlatStreamerEntity::Iterator::read_vector() const try {
  const auto overwrite = entity_->lock_overwrite_reads();
  if (status_ != 0) return nullptr;
  if (!keys_are_current()) {
    const uint64_t previous_key = buffered_key();
    fetch_key_batch();
    if (status_ != 0) return nullptr;
    // The caller may already have used the old key to filter this row.
    if (key_observed_ && buffered_key() != previous_key) {
      status_ = IndexError_NoReady;
      return nullptr;
    }
  }
  const size_t size = element_size_;
  if (size == 0) {
    status_ = IndexError_InvalidFormat;
    return nullptr;
  }
  const size_t offset =
      entity_->get_block_vector_offset(block_index_, block_vector_index_);
  const auto &segment = entity_->segments_[segment_id_];
  if (consecutive_payload_ && can_batch_payload_) {
    // Sequential payload consumers benefit from contiguous copies, while
    // key-only scans never admit a payload buffer. Read ahead within the page
    // already needed for this row to keep a cold later page from stalling it.
    constexpr size_t kMaxWindowBytes = 64 * 1024;
    const size_t in_page =
        (segment->data_offset() + offset) % ailego::kVectorPageSize;
    const size_t window =
        std::min(kMaxWindowBytes, ailego::kVectorPageSize - in_page);
    const size_t count = std::min(
        window / size, size_t{block_vector_count_ - block_vector_index_});
    if (count > 1) {
      if (try_read_payload_window(*segment, offset, count * size)) {
        window_start_ = block_vector_index_;
        window_end_ = block_vector_index_ + count;
        data_ = row_.data();
        return data_;
      }
      can_batch_payload_ = false;
      if (row_.size() > size) row_ = {};
    }
  }
  if (row_.size() < size) row_.resize(size, AILEGO_CACHE_LINE_SIZE);
  if (segment->fetch(offset, row_.data(), size) != size) {
    // A retained window can compete with a cold single-row read.
    if (row_.size() > size && segment->read_error() == IndexError_NoMemory) {
      can_batch_payload_ = false;
      row_ = {};
      row_.resize(size, AILEGO_CACHE_LINE_SIZE);
      if (segment->fetch(offset, row_.data(), size) == size) {
        data_ = row_.data();
        return data_;
      }
    }
    status_ = segment->read_error();
    return nullptr;
  }
  data_ = row_.data();
  return data_;
} catch (const std::bad_alloc &) {
  status_ = IndexError_NoMemory;
  return nullptr;
}

bool FlatStreamerEntity::Iterator::try_read_payload_window(
    const IndexStorage::Segment &segment, size_t offset, size_t bytes) const
    try {
  if (row_.size() < bytes) {
    row_.resize_optional(bytes, AILEGO_CACHE_LINE_SIZE);
  }
  return segment.fetch(offset, row_.data(), bytes) == bytes;
} catch (const std::bad_alloc &) {
  return false;
}

int FlatStreamerEntity::init_storage(IndexStorage::Pointer storage) {
  meta_dirty_ = true;
  // Init Linear Meta Segment
  meta_.create_time = ailego::Realtime::Seconds();
  stats_.set_create_time(meta_.create_time);
  meta_.update_time = ailego::Realtime::Seconds();
  stats_.set_update_time(meta_.update_time);
  meta_.segment_count = 0;
  meta_.revision_id = 0;

  std::string str;
  index_meta_.serialize(&str);
  const size_t page = ailego::MemoryHelper::PageSize();

  meta_.header.header_size = sizeof(LinearIndexHeader) + str.size();
  meta_.header.total_vector_count = 0;
  meta_.header.linear_body_size = 0;
  meta_.header.block_count = 0;
  meta_.header.index_meta_size = str.size();
  meta_.header.linear_list_count = 1;

  adjust_segment_size(&meta_);

  LOG_DEBUG(
      "Create Streamer Index, VecSize=%u, BlockSize=%u SegmentSize=%u "
      "LinearListCount=%u",
      index_meta_.element_size(), meta_.header.block_size, meta_.segment_size,
      meta_.header.linear_list_count);

  size_t size = ailego_align(sizeof(meta_) + str.size(), page);
  int ret = storage->append(FLAT_LINEAR_META_SEG_ID, size);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to append segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return ret;
  }
  auto segment = storage->get(FLAT_LINEAR_META_SEG_ID);
  if (ailego_unlikely(!segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_META_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (segment->write(0, &meta_, sizeof(meta_)) != sizeof(meta_)) {
    LOG_ERROR("Failed to write segment data");
    return IndexError_WriteData;
  }
  if (segment->write(sizeof(meta_), str.data(), str.size()) != str.size()) {
    LOG_ERROR("Failed to write segment data, size=%zu", str.size());
    return IndexError_WriteData;
  }

  ret = storage->append("IndexMeta", str.size());
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to append segment IndexMeta, code: %d", ret);
    return ret;
  }
  auto index_meta_segment = storage->get("IndexMeta");
  if (index_meta_segment->write(0, str.data(), str.size()) != str.size()) {
    LOG_ERROR("Failed to write segment data, size=%zu", str.size());
    return IndexError_WriteData;
  }
  *stats_.mutable_index_size() += size;

  // Init Linear List Head Segment
  size = ailego_align(sizeof(BlockLocation) * linear_list_count(), page);
  ret = storage->append(FLAT_LINEAR_LIST_HEAD_SEG_ID, size);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to append segment %s for %s, size=%zu",
              FLAT_LINEAR_LIST_HEAD_SEG_ID.c_str(), IndexError::What(ret),
              size);
    return ret;
  }
  segment = storage->get(FLAT_LINEAR_LIST_HEAD_SEG_ID);
  if (ailego_unlikely(!segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_LIST_HEAD_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (segment->resize(size) != size) {
    LOG_ERROR("Failed to resize segment, size=%zu", size);
    return IndexError_WriteData;
  }
  segments_.emplace_back(std::move(segment));
  segment_first_id_.push_back(0);

  *stats_.mutable_index_size() += size;

  return 0;
}

int FlatStreamerEntity::load_linear_meta(IndexStorage::Pointer storage) {
  adjust_segment_size(&meta_);

  // Load Meta Segment
  auto segment = storage->get(FLAT_LINEAR_META_SEG_ID);
  if (!segment || segment->data_size() < sizeof(meta_)) {
    LOG_ERROR("Missing segment %s, or invalid segment size",
              FLAT_LINEAR_META_SEG_ID.c_str());
    return IndexError_InvalidFormat;
  }
  IndexStorage::MemoryBlock data_block;
  if (segment->read(0, data_block, segment->data_size()) !=
      segment->data_size()) {
    LOG_ERROR("Failed to read storage, size=%zu", segment->data_size());
    return IndexError_InvalidFormat;
  }
  auto *mt = reinterpret_cast<const decltype(meta_) *>(data_block.data());
  if (mt->header.reserved_[0] != meta_.header.reserved_[0]) {
    LOG_ERROR("Unmatched Flat external-vector storage mode");
    return IndexError_Mismatch;
  }
  if (mt->header.block_vector_count != meta_.header.block_vector_count) {
    LOG_ERROR("Unmatched BlockVecCount Setting, Index %u vs Setting %u",
              mt->header.block_vector_count, meta_.header.block_vector_count);
    return IndexError_Mismatch;
  }
  if (mt->header.block_size != meta_.header.block_size) {
    LOG_ERROR("Unmatched BlockSize Setting, Index %u vs Setting %u",
              mt->header.block_size, meta_.header.block_size);
    return IndexError_Mismatch;
  }
  if (mt->header.index_meta_size + sizeof(meta_) > segment->data_size()) {
    LOG_ERROR("Invalid format, IndexMetaSize %u, SegmentSize %zu",
              mt->header.index_meta_size, segment->data_size());
    return IndexError_InvalidFormat;
  }
  if (mt->header.linear_list_count != meta_.header.linear_list_count) {
    LOG_ERROR("Unmatch LinearListCount, Index size %u vs Setting %u",
              mt->header.linear_list_count, meta_.header.linear_list_count);
    return IndexError_InvalidFormat;
  }
  IndexMeta index_meta;
  if (!index_meta.deserialize(mt->index_meta_data(),
                              mt->header.index_meta_size)) {
    LOG_ERROR("Failed to deserialize IndexMeta, size=%u",
              mt->header.index_meta_size);
    return IndexError_InvalidFormat;
  }
  if (!turbo::QuantizerStorageDataTypeMatches(index_meta, index_meta_)) {
    LOG_ERROR("Unmatched or invalid quantizer storage precision");
    return IndexError_Mismatch;
  }
  if (index_meta.data_type() != index_meta_.data_type() ||
      index_meta.dimension() != index_meta_.dimension() ||
      index_meta.element_size() != index_meta_.element_size() ||
      index_meta.metric_name() != index_meta_.metric_name() ||
      index_meta.quantizer_name() != index_meta_.quantizer_name()) {
    LOG_ERROR(
        "Unmatch IndexMeta, Index(type=%u dim=%u elemsize=%u metric=%s "
        "quantizer=%s) Setting(type=%u dim=%u elemsize=%u metric=%s "
        "quantizer=%s)",
        index_meta.data_type(), index_meta.dimension(),
        index_meta.element_size(), index_meta.metric_name().c_str(),
        index_meta.quantizer_name().c_str(), index_meta_.data_type(),
        index_meta_.dimension(), index_meta_.element_size(),
        index_meta_.metric_name().c_str(),
        index_meta_.quantizer_name().c_str());
    return IndexError_Mismatch;
  }
  // Segment Size can be reconfigurable
  auto segment_size = meta_.segment_size;
  std::memcpy(&meta_, mt, sizeof(meta_));
  std::memset(meta_.reserved_, 0, sizeof(meta_.reserved_));
  meta_.segment_size = segment_size;
  return 0;
}

int FlatStreamerEntity::load_segment_keys_to_map(BlockLocation block,
                                                 uint64_t &positional_end) {
  while (is_valid_block(block)) {
    if (block.segment_id >= segments_.size()) return IndexError_InvalidFormat;
    const auto &segment = segments_[block.segment_id];
    if (block.block_index >= segment->data_size() / linear_block_size())
      return IndexError_InvalidFormat;

    BlockHeader header{};
    int status = FetchFlatHeader(
        segment, get_block_header_offset(block.block_index), header);
    if (status != 0) return status;
    if (header.vector_count > block_vector_count())
      return IndexError_InvalidFormat;
    DeletionMap deleted{};
    status = FetchFlatHeader(
        segment, get_block_deletion_map_offset(block.block_index), deleted);
    if (status != 0) return status;
    has_deleted_rows_ = has_deleted_rows_ || deleted.is_dirty();

    constexpr size_t kKeyBatch = 128;
    std::array<uint64_t, kKeyBatch> keys;
    const uint64_t first_id =
        segment_first_id_[block.segment_id] +
        uint64_t{block.block_index} * block_vector_count();
    if (!use_key_info_map_ && header.vector_count != 0) {
      // The block list goes from the last row to the first. Verify coverage
      // before using direct positional lookups.
      if (first_id + header.vector_count != positional_end)
        has_nonpositional_rows_ = true;
      positional_end = first_id;
    }
    for (uint32_t slot = 0; slot < header.vector_count;) {
      const size_t count =
          std::min<size_t>(keys.size(), header.vector_count - slot);
      const size_t bytes = count * sizeof(keys.front());
      if (segment->fetch(get_block_key_offset(block.block_index, slot),
                         keys.data(), bytes) != bytes)
        return segment->read_error();
      for (size_t i = 0; i < count; ++i, ++slot) {
        const uint64_t key = keys[i];
        const bool is_deleted = deleted.test(slot);
        if (!use_key_info_map_) {
          if (!is_deleted && key == first_id + slot) continue;
          has_nonpositional_rows_ = true;
        }
        if (is_deleted || key == kInvalidKey) continue;
        VectorLocation location(
            block.segment_id, false,
            get_block_vector_offset(block.block_index, slot));
        auto [found, inserted] = key_info_map_.try_emplace(key, location);
        if (inserted) {
          if (use_external_vector_) id_key_vector_.push_back(key);
          continue;
        }
        // A positional write publishes this row over an existing alias.
        // Rebuild the same binding regardless of the block traversal order.
        const bool prefer_positional =
            use_key_info_map_ && !use_external_vector_;
        const bool positional = prefer_positional && key == first_id + slot;
        const bool later_alias =
            found->second.segment_id == location.segment_id &&
            found->second.offset < location.offset &&
            (!prefer_positional || key != position_for_location(found->second));
        if (positional || later_alias) {
          found->second = location;
        }
      }
    }
    block = header.next;
  }
  return 0;
}

uint64_t FlatStreamerEntity::position_for_location(
    const VectorLocation &location) const {
  ailego_assert(stored_vector_size() != 0);
  return segment_first_id_[location.segment_id] +
         (location.offset / linear_block_size()) * block_vector_count() +
         (location.offset % linear_block_size()) / stored_vector_size();
}

void FlatStreamerEntity::copy_key_positions(
    std::unordered_map<uint64_t, uint32_t> &positions) const {
  positions.reserve(key_info_map_.size());
  for (const auto &[key, location] : key_info_map_) {
    positions.emplace(key, position_for_location(location));
  }
}

bool FlatStreamerEntity::locate_position(uint64_t id, VectorLocation *location,
                                         size_t *key_offset) const {
  return id < vector_count() && locate_row(id, location, key_offset);
}

bool FlatStreamerEntity::locate_row(uint64_t id, VectorLocation *location,
                                    size_t *key_offset) const {
  std::lock_guard<std::mutex> lock(segments_mutex_);
  if (segment_first_id_.size() < 2) return false;
  const auto upper = std::upper_bound(segment_first_id_.begin() + 1,
                                      segment_first_id_.end(), id);
  const size_t segment = upper - segment_first_id_.begin() - 1;
  const uint64_t local = id - segment_first_id_[segment];
  const size_t block = local / block_vector_count();
  const uint32_t slot = local % block_vector_count();
  *location =
      VectorLocation(segment, false, get_block_vector_offset(block, slot));
  if (key_offset) *key_offset = get_block_key_offset(block, slot);
  return true;
}

int FlatStreamerEntity::load_storage(IndexStorage::Pointer storage) {
  meta_dirty_ = false;
  int ret = this->load_linear_meta(storage);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }
  if (!linear_block_size() || !block_vector_count())
    return IndexError_InvalidFormat;

  // Load Linear List
  auto hd_segment = storage->get(FLAT_LINEAR_LIST_HEAD_SEG_ID);
  if (ailego_unlikely(!hd_segment)) {
    LOG_ERROR("Failed to get segment %s", FLAT_LINEAR_LIST_HEAD_SEG_ID.c_str());
    return IndexError_Runtime;
  }
  if (hd_segment->data_size() < linear_list_count() * sizeof(BlockLocation)) {
    LOG_ERROR("Invalid segment size, LinearListCount=%zu, size=%zu",
              linear_list_count(), hd_segment->data_size());
    return IndexError_InvalidFormat;
  }
  segments_.emplace_back(hd_segment);
  segment_first_id_.push_back(0);

  size_t index_size = hd_segment->capacity();
  uint64_t next_position = 0;
  for (size_t i = 1; i <= meta_.segment_count; ++i) {
    auto segment = storage->get(
        ailego::StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, i));
    if (!segment || segment->data_size() % linear_block_size() != 0)
      return IndexError_InvalidFormat;
    index_size += segment->capacity();
    segment_first_id_.push_back(next_position);
    next_position +=
        segment->data_size() / linear_block_size() * block_vector_count();
    segments_.emplace_back(std::move(segment));
  }

  if (meta_.header.total_vector_count > next_position)
    return IndexError_InvalidFormat;

  // General callers can use arbitrary keys or leave holes even with the ID
  // map off. Only callers guaranteeing dense row IDs can skip this scan.
  if (!assume_dense_positional_keys_) {
    uint64_t positional_end = meta_.header.total_vector_count;
    for (size_t i = 0; i < linear_list_count(); ++i) {
      BlockLocation head{};
      ret = FetchFlatHeader(hd_segment, i * sizeof(head), head);
      if (ret != 0) return ret;
      ret = load_segment_keys_to_map(head, positional_end);
      if (ret != 0) return ret;
    }

    if (!use_key_info_map_) {
      if (positional_end != 0) has_nonpositional_rows_ = true;
      // Positional writes supersede earlier aliases with the same key. Only
      // aliases enter the directory, so reconcile those keys against disk.
      for (auto it = key_info_map_.begin(); it != key_info_map_.end();) {
        VectorLocation location;
        size_t offset;
        if (it->first < meta_.header.total_vector_count &&
            locate_row(it->first, &location, &offset)) {
          ret = confirm_positional_key(it->first, location, offset);
          if (ret == 0) {
            it = key_info_map_.erase(it);
            continue;
          }
          if (ret != IndexError_NoExist) return ret;
        }
        ++it;
      }
    }
  }

  char create_time[32];
  char update_time[32];
  ailego::Realtime::Gmtime(meta_.create_time, "%Y-%m-%d %H:%M:%S", create_time,
                           sizeof(create_time));
  ailego::Realtime::Gmtime(meta_.update_time, "%Y-%m-%d %H:%M:%S", update_time,
                           sizeof(update_time));
  LOG_DEBUG(
      "Load Index, IndexSize=%zu SegmentCount=%u SegmentSize=%u "
      "RevisionId=%zu BlockCount=%u BlockSize=%u "
      "BlockVectorCount=%u LinearListCount=%u TotalVecCount=%zu "
      "CreateTime=%s UpdateTime=%s",
      index_size, meta_.segment_count, meta_.segment_size,
      static_cast<size_t>(meta_.revision_id), meta_.header.block_count,
      meta_.header.block_size, meta_.header.block_vector_count,
      meta_.header.linear_list_count,
      static_cast<size_t>(meta_.header.total_vector_count), create_time,
      update_time);

  stats_.set_index_size(index_size);
  stats_.set_check_point(storage->check_point());
  stats_.set_create_time(meta_.create_time);
  stats_.set_revision_id(meta_.revision_id);
  stats_.set_update_time(meta_.update_time);
  stats_.set_loaded_count(meta_.header.total_vector_count);

  return 0;
}

int FlatStreamerEntity::alloc_segment() {
  // add()/add_vector_with_id() serialize allocation with mutex_. Keep the
  // cache lock out of storage allocation, which may wait for reader pins.
  size_t index;
  {
    std::lock_guard<std::mutex> lock(segments_mutex_);
    index = segments_.size();
    if (index == segments_.capacity())
      segments_.reserve(std::max(size_t{8}, index * 2));
    if (index == segment_first_id_.capacity())
      segment_first_id_.reserve(std::max(size_t{8}, index * 2));
  }
  if (index == kMaxSegmentId) {
    LOG_ERROR("Failed to alloc new segment, exceed max count %zu",
              kMaxSegmentId);
    return IndexError_IndexFull;
  }

  std::string segment_id =
      ailego::StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, index);
  size_t size =
      ailego_align(meta_.segment_size, ailego::MemoryHelper::PageSize());
  auto segment = storage_->get(segment_id);
  if (segment) {
    if (segment->padding_size() < linear_block_size()) {
      LOG_ERROR(
          "Unexpect segment, index=%zu, data_size=%zu "
          "padding_size=%zu block_size=%zu",
          index, segment->data_size(), segment->padding_size(),
          linear_block_size());
      return IndexError_Runtime;
    }
    LOG_WARN("Alloc an existing segment=%s capacity=%zu", segment_id.c_str(),
             segment->capacity());
  } else {
    int ret = storage_->append(segment_id, size);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to alloc segment from storage");
      return ret;
    }
    segment = storage_->get(segment_id);
    if (ailego_unlikely(!segment)) {
      LOG_ERROR("Failed to get segment %s", segment_id.c_str());
      return IndexError_Runtime;
    }
  }
  auto next_meta = meta_;
  ++next_meta.segment_count;
  next_meta.header.linear_body_size += size;
  auto meta_segment = storage_->get(FLAT_LINEAR_META_SEG_ID);
  if (!meta_segment) return IndexError_WriteData;
  const IndexStorage::SegmentData write{0, sizeof(next_meta), &next_meta};
  if (!meta_segment->write_batch(&write, 1)) return meta_segment->write_error();

  {
    std::lock_guard<std::mutex> lock(segments_mutex_);
    const uint64_t next_position =
        index == 1 ? 0
                   : segment_first_id_.back() + segments_.back()->data_size() /
                                                    linear_block_size() *
                                                    block_vector_count();
    segment_first_id_.push_back(next_position);
    segments_.emplace_back(std::move(segment));
  }
  meta_.segment_count = next_meta.segment_count;
  meta_.header.linear_body_size = next_meta.header.linear_body_size;
  *stats_.mutable_index_size() += size;

  return 0;
}

int FlatStreamerEntity::alloc_block(const BlockLocation &next,
                                    BlockLocation *block) {
  IndexStorage::Segment::Pointer segment;
  size_t segment_id;
  {
    std::lock_guard<std::mutex> lock(segments_mutex_);
    segment_id = segments_.size() - 1;
    segment = segments_.back();
  }
  if (segment_id == 0 || segment->padding_size() < linear_block_size()) {
    int ret = this->alloc_segment();
    if (ailego_unlikely(ret != 0)) {
      return ret;
    }
    std::lock_guard<std::mutex> lock(segments_mutex_);
    segment_id = segments_.size() - 1;
    segment = segments_.back();
  }

  size_t block_index = segment->data_size() / linear_block_size();
  if (block_index == kMaxBlockId) {
    LOG_ERROR("Failed to alloc block, exceed max count %zu per segment",
              kMaxBlockId);
    return IndexError_IndexFull;
  }

  BlockHeader header;
  header.next = next;
  header.vector_count = 0;
  header.column_major = false;

  const size_t old_size = segment->data_size();
  const size_t hd_off = old_size + linear_block_size() - sizeof(header);
  const size_t del_off = hd_off - sizeof(DeletionMap);
  DeletionMap reset_del_map{};
  const IndexStorage::SegmentData writes[] = {
      {del_off, sizeof(reset_del_map), &reset_del_map},
      {hd_off, sizeof(header), &header},
  };
  if (!segment->write_batch(writes, 2)) return segment->write_error();

  BlockLocation next_head;
  next_head.segment_id = segment_id;
  next_head.block_index = block_index;
  const int status = update_head_block(next_head);
  if (status != 0) {
    segment->resize(old_size);
    return status;
  }
  ++meta_.header.block_count;
  *block = next_head;

  return 0;
}

FlatStreamerEntity::KeyMap::node_type FlatStreamerEntity::prepare_key_locked(
    uint64_t key, uint64_t position) {
  if (key == kInvalidKey || (!use_key_info_map_ && key == position) ||
      key_info_map_.find(key) != key_info_map_.end())
    return {};
  if (use_external_vector_ &&
      id_key_vector_.size() == id_key_vector_.capacity())
    id_key_vector_.reserve(std::max(size_t{8}, id_key_vector_.size() * 2));
  if (key_info_map_.empty() ||
      key_info_map_.size() + 1 >
          key_info_map_.bucket_count() * key_info_map_.max_load_factor())
    key_info_map_.reserve(std::max(size_t{8}, key_info_map_.size() * 2));
  KeyMap pending(key_info_map_.get_allocator());
  pending.emplace(key, VectorLocation{});
  return pending.extract(key);
}

void FlatStreamerEntity::publish_key_locked(uint64_t key, uint64_t position,
                                            const VectorLocation &location,
                                            KeyMap::node_type pending) {
  if (!use_key_info_map_) {
    if (key == position) {
      if (has_nonpositional_rows_) key_info_map_.erase(key);
      return;
    }
    has_nonpositional_rows_ = true;
  }
  if (key == kInvalidKey) return;
  if (pending) {
    pending.mapped() = location;
    key_info_map_.insert(std::move(pending));
    if (use_external_vector_) id_key_vector_.push_back(key);
  } else {
    key_info_map_.find(key)->second = location;
  }
}

int FlatStreamerEntity::add_to_block(const BlockLocation &block, uint64_t key,
                                     const void *data, size_t size) {
  const auto segment = get_segment(block.segment_id);
  const size_t header_offset = get_block_header_offset(block.block_index);
  BlockHeader header;
  const int status = FetchFlatHeader(segment, header_offset, header);
  if (status != 0) return status;
  if (header.vector_count == block_vector_count()) return IndexError_IndexFull;
  if (header.vector_count > block_vector_count())
    return IndexError_InvalidFormat;

  const size_t position = vector_count();
  KeyMap::node_type pending;
  {
    std::unique_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
    pending = prepare_key_locked(key, position);
  }
  const size_t vector_offset =
      get_block_vector_offset(block.block_index, header.vector_count);
  const size_t key_offset =
      get_block_key_offset(block.block_index, header.vector_count);
  ++header.vector_count;
  const IndexStorage::SegmentData writes[] = {
      {vector_offset, use_external_vector_ ? 0 : size, data},
      {key_offset, sizeof(key), &key},
      {header_offset, sizeof(header), &header},
  };
  size_t first = use_external_vector_ ? 1 : 0;
  if (storage_->vec_buffer_pool()) {
    const size_t base = segment->data_offset();
    const size_t page = ailego::kVectorPageSize;
    const size_t publication_page = (base + header_offset) / page;
    const bool split_key = (base + key_offset) / page != publication_page;
    // An unpublished payload can span arbitrarily many pages. Stream it
    // before making the row visible through its block header.
    if (first == 0 && size &&
        (split_key || (base + vector_offset) / page != publication_page ||
         (base + vector_offset + size - 1) / page != publication_page)) {
      if (segment->write(vector_offset, data, size) != size)
        return segment->write_error();
      first = 1;
    }
    if (split_key) {
      if (segment->write(key_offset, &key, sizeof(key)) != sizeof(key))
        return segment->write_error();
      first = 2;
    }
  }
  if (!segment->write_batch(writes + first, 3 - first))
    return segment->write_error();

  {
    const VectorLocation loc(block.segment_id, false, vector_offset);
    std::unique_lock<ailego::SharedMutex> lock(*key_info_map_lock_);
    publish_key_locked(key, position, loc, std::move(pending));
    published_count_.store(++meta_.header.total_vector_count,
                           std::memory_order_release);
  }
  return 0;
}

int FlatStreamerEntity::add_vector_with_id(uint32_t id, const void *query,
                                           uint32_t size) try {
  if (use_external_vector_) {
    // External payload updates belong to the source.
    const int status = add(id, query, size);
    return status == IndexError_Duplicate ? 0 : status;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (size != index_meta_.element_size()) return IndexError_Mismatch;

  if (id >= vector_count()) {
    meta_dirty_ = true;
    BlockLocation block;
    int status = FetchFlatHeader(get_segment(0), 0, block);
    if (status != 0) return status;
    if (!is_valid_block(block)) {
      status = alloc_block(block, &block);
      if (status != 0) return status;
    }
    ailego::BudgetedVector<char> hole;
    if (id > vector_count()) hole.resize(size);
    for (size_t position = vector_count(); position <= id; ++position) {
      const uint64_t key = position == id ? id : kInvalidKey;
      const void *data = position == id ? query : hole.data();
      status = add_to_block(block, key, data, size);
      if (status == IndexError_IndexFull) {
        status = alloc_block(block, &block);
        if (status == 0) status = add_to_block(block, key, data, size);
      }
      if (status != 0) return status;
    }
  } else {
    VectorLocation location{};
    size_t key_offset;
    if (!locate_position(id, &location, &key_offset))
      return IndexError_ReadData;
    const auto segment = get_segment(location.segment_id);
    if (!segment) return IndexError_WriteData;
    std::unique_lock<ailego::SharedMutex> key_lock(*key_info_map_lock_);
    uint64_t old_key = id;
    const bool read_old_key = use_key_info_map_ || has_nonpositional_rows_;
    if (!overwrite_state_ && read_old_key) {
      const int status = FetchFlatHeader(segment, key_offset, old_key);
      if (status != 0) return status;
    }
    auto pending = prepare_key_locked(id, id);
    const uint64_t key = id;
    const IndexStorage::SegmentData writes[] = {
        {location.offset, size, query},
        {key_offset, sizeof(key), &key},
    };
    std::unique_lock<std::shared_mutex> overwrite;
    if (overwrite_state_) {
      overwrite = std::unique_lock<std::shared_mutex>(overwrite_state_->mutex);
      // A positional row already stores id. Resolve other old keys from the
      // same pages admitted for the vector and its replacement key.
      const int status = segment->try_overwrite_batch(
          writes, read_old_key ? 2 : 1, read_old_key ? &old_key : nullptr);
      if (status != 0) return status;
    } else if (!segment->write_batch(writes, 2)) {
      return segment->write_error();
    }
    meta_dirty_ = true;
    if (old_key != kInvalidKey && old_key != key) {
      const auto mapped = key_info_map_.find(old_key);
      if (mapped != key_info_map_.end() && mapped->second == location)
        key_info_map_.erase(mapped);
    }
    publish_key_locked(key, id, location, std::move(pending));
    if (overwrite_state_)
      overwrite_state_->revision.fetch_add(1, std::memory_order_release);
  }
  ++*stats_.mutable_added_count();
  stats_.set_revision_id(meta_.revision_id + 1);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

}  // namespace core
}  // namespace zvec
