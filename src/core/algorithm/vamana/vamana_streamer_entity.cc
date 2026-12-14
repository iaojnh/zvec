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
#include "vamana_streamer_entity.h"
#include <array>
#include <ailego/pattern/defer.h>
#include <ailego/utility/memory_helper.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/core/framework/index_stats.h>
#include "algorithm/hnsw/chunk_merge_snapshot.h"
#include "utility/legacy_read_buffer.h"
#include "utility/resident_read_scope.h"

namespace zvec {
namespace core {

VamanaStreamerEntity::VamanaStreamerEntity(IndexStreamer::Stats &stats)
    : stats_(stats) {
  keys_map_lock_ = std::make_shared<ailego::SharedMutex>();
  keys_map_ = std::make_shared<HashMap<key_t, node_id_t>>();
  keys_map_->set_empty_key(kInvalidKey);
  broker_ = std::make_shared<ChunkBroker>(stats);
}

VamanaStreamerEntity::~VamanaStreamerEntity() = default;

int VamanaStreamerEntity::create_merge_source_snapshot(
    const IndexMeta &meta, IndexProvider::Pointer *provider) const try {
  if (!provider) return IndexError_InvalidArgument;
  std::lock_guard<std::mutex> lock(mutation_mutex());
  if (failed_build()) return IndexError_NoReady;
  if (!merge_file_state_ || vector_size() == 0 ||
      vector_size() != meta.element_size()) {
    return IndexError_NotImplemented;
  }
  std::lock_guard<std::mutex> chunks_lock(node_chunks_mutex_);
  return ChunkMergeSnapshot::Create(
      meta, broker_->storage(), node_chunks_,
      {doc_cnt(), node_size(), node_cnt_per_chunk_}, use_key_info_map_,
      merge_file_state_, provider);
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int VamanaStreamerEntity::cleanup() {
  failed_build_.store(false);
  decltype(node_chunks_)().swap(node_chunks_);
  merge_file_state_.reset();
  if (keys_map_) {
    keys_map_.reset();
  }
  decltype(dist_chunks_)().swap(dist_chunks_);
  header_.clear();
  extra_values_size_ = 0;
  return 0;
}

int VamanaStreamerEntity::init(size_t /*max_doc_cnt*/) {
  if (!keys_map_) {
    keys_map_ = std::make_shared<HashMap<key_t, node_id_t>>();
    keys_map_->set_empty_key(kInvalidKey);
  }
  // node_size = vector_size + key_size + neighbors_size
  set_node_size(vector_size() + sizeof(key_t) + neighbors_size());
  neighbor_size_ = neighbors_size();
  return 0;
}

key_t VamanaStreamerEntity::get_key(node_id_t id) const {
  if (!use_key_info_map_) return id;
  auto loc = get_key_chunk_loc(id);
  if (ailego_unlikely(loc.first >= node_chunks_.size())) return kInvalidKey;
  IndexStorage::MemoryBlock ptr;
  size_t ret = node_chunks_[loc.first]->read(loc.second, ptr, sizeof(key_t));
  if (ailego_unlikely(ret != sizeof(key_t))) {
    LOG_ERROR("Read key failed, ret=%zu", ret);
    return kInvalidKey;
  }
  return *reinterpret_cast<const key_t *>(ptr.data());
}

const void *VamanaStreamerEntity::get_vector(node_id_t id) const {
  // Keep the legacy pointer valid until the next call on this thread.
  static thread_local LegacyReadBuffer buffer;
  IndexStorage::MemoryBlock block;
  return get_vector(id, block) == 0 ? buffer.assign(block, vector_size())
                                    : nullptr;
}

const void *VamanaStreamerEntity::get_extra_values(node_id_t id) const {
  if (extra_values_size() == 0) return nullptr;
  const void *vector = get_vector(id);
  return vector == nullptr
             ? nullptr
             : static_cast<const char *>(vector) + vector_data_size();
}

int VamanaStreamerEntity::get_vector(const node_id_t id,
                                     IndexStorage::MemoryBlock &block) const {
  auto loc = get_vector_chunk_loc(id);
  if (ailego_unlikely(loc.first >= node_chunks_.size()))
    return IndexError_NoExist;
  size_t ret = node_chunks_[loc.first]->read(loc.second, block, vector_size());
  if (ailego_unlikely(ret != vector_size())) {
    LOG_ERROR("Read vector failed, ret=%zu", ret);
    return node_chunks_[loc.first]->read_error();
  }
  return 0;
}

int VamanaStreamerEntity::get_vector(const node_id_t *ids, uint32_t count,
                                     const void **vecs) const {
  // Retain every result independently until the next batch on this thread.
  static thread_local std::vector<LegacyReadBuffer> buffers;
  std::vector<IndexStorage::MemoryBlock> blocks;
  int ret = get_vector(ids, count, blocks);
  if (ret != 0) {
    return ret;
  }
  buffers.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    vecs[i] = buffers[i].assign(blocks[i], vector_size());
  }
  return 0;
}

bool VamanaStreamerEntity::try_read_resident_vectors(
    const node_id_t *ids, uint32_t count, ResidentReadScope &scope) const {
  scope.reset();
  if (!ids || !count || count > ResidentReadScope::kMaxReads ||
      !vector_size() || vector_size() > ailego::kVectorPageSize)
    return false;
  std::array<IndexStorage::Segment::BorrowedRead, ResidentReadScope::kMaxReads>
      reads;
  IndexStorage::Segment::Pointer first;
  for (uint32_t i = 0; i < count; ++i) {
    const auto loc = get_vector_chunk_loc(ids[i]);
    if (loc.first >= node_chunks_.size()) return false;
    const auto &segment = node_chunks_[loc.first];
    if (!segment) return false;
    if (i == 0) first = segment;
    reads[i] = {segment.get(), loc.second, vector_size(), nullptr};
  }
  const auto *reader = scope.resident_reader(first);
  return reader && reader->try_read_resident_views(reads.data(), count, scope);
}

int VamanaStreamerEntity::get_vector(
    const node_id_t *ids, uint32_t count,
    std::vector<IndexStorage::MemoryBlock> &vec_blocks) const {
  vec_blocks.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    int ret = get_vector(ids[i], vec_blocks[i]);
    if (ailego_unlikely(ret != 0)) return ret;
  }
  return 0;
}

const Neighbors VamanaStreamerEntity::get_neighbors(node_id_t id) const {
  auto loc = get_neighbor_chunk_loc(id);
  IndexStorage::MemoryBlock mem_block;
  size_t ret = loc.first->read(loc.second, mem_block, neighbor_size_);
  if (ailego_unlikely(ret != neighbor_size_)) {
    LOG_ERROR("Read neighbor header failed, ret=%zu", ret);
    throw GraphStorageError{loc.first->read_error()};
  }
  return Neighbors(mem_block);
}

int VamanaStreamerEntity::add_vector(key_t key, const void *vec,
                                     node_id_t *id) {
  return append_vector(key, vec, id, {});
}

int VamanaStreamerEntity::append_vector(key_t key, const void *vec,
                                        node_id_t *id,
                                        const StagedGraphWrites::Build &build,
                                        node_id_t requested) {
  Chunk::Pointer node_chunk;
  size_t chunk_offset = static_cast<size_t>(-1);

  std::lock_guard<std::mutex> lock(mutation_mutex());

  const node_id_t old_count = doc_cnt();
  const node_id_t local_id =
      requested == kInvalidNodeId ? old_count : requested;
  if (merge_file_state_) {
    const int ret = merge_file_state_->preserve(local_id);
    if (ret != 0) return ret;
  }
  auto locate = [&](node_id_t node) -> int {
    const uint32_t index = node >> node_index_mask_bits_;
    if (index == node_chunks_.size()) {
      if (node_chunks_.capacity() == index) return IndexError_IndexFull;
      const int ret = ensure_dist_chunk_for(index);
      if (ret != 0) return ret;
      auto [status, chunk] = broker_->alloc_chunk(ChunkBroker::CHUNK_TYPE_NODE,
                                                  index, chunk_size_);
      if (status != 0) return status;
      std::lock_guard<std::mutex> chunks_lock(node_chunks_mutex_);
      node_chunks_.emplace_back(std::move(chunk));
    }
    node_chunk = node_chunks_[index];
    chunk_offset = (node & node_index_mask_) * node_size();
    return 0;
  };

  StagedGraphWrites restore;
  bool accepted = false;
  AILEGO_DEFER([&] {
    if (accepted) return;
    restore.commit();
    const uint32_t first = old_count >> node_index_mask_bits_;
    for (size_t i = first; i < node_chunks_.size(); ++i) {
      node_chunks_[i]->resize(
          i == first ? (old_count & node_index_mask_) * node_size() : 0);
    }
  });
  for (node_id_t gap = old_count; gap < local_id; ++gap) {
    const int ret = locate(gap);
    if (ret != 0) return ret;
    if (node_chunk->write(chunk_offset + vector_size(), &kInvalidKey,
                          sizeof(kInvalidKey)) != sizeof(kInvalidKey) ||
        node_chunk->resize(chunk_offset + node_size()) !=
            chunk_offset + node_size()) {
      return node_chunk->write_error();
    }
  }

  const int status = locate(local_id);
  if (status != 0) return status;
  if (build && local_id < old_count) {
    ailego::BudgetedVector<char> original(vector_size() + sizeof(key_t));
    if (node_chunk->fetch(chunk_offset, original.data(), original.size()) !=
        original.size())
      return node_chunk->read_error();
    const IndexStorage::SegmentData write{chunk_offset, original.size(),
                                          original.data()};
    const int ret = restore.add(*node_chunk, &write, 1);
    if (ret != 0) return ret;
  }

  // Write vector
  if (use_key_info_map_) {
    std::lock_guard<ailego::SharedMutex> key_lock(*keys_map_lock_);
    keys_map_->resize(keys_map_->size() + 1);
  }
  bool writing = false;
  bool complete = false;
  AILEGO_DEFER([&] {
    if (!build && writing && !complete) mark_failed_build_unlocked();
  });
  size_t size = node_chunk->write(chunk_offset, vec, vector_size());
  writing = writing || size != 0;
  if (ailego_unlikely(size != vector_size())) {
    LOG_ERROR("Chunk write vec failed, ret=%zu", size);
    return node_chunk->write_error();
  }
  StagedGraphWrites staged;
  const auto key_offset = chunk_offset + vector_size();
  if (build) {
    const IndexStorage::SegmentData write{key_offset, sizeof(key), &key};
    const int ret = staged.add(*node_chunk, &write, 1);
    if (ret != 0) return ret;
  } else {
    size = node_chunk->write(key_offset, &key, sizeof(key));
    writing = writing || size != 0;
    if (size != sizeof(key)) return node_chunk->write_error();
  }

  if (local_id >= old_count) {
    chunk_offset += node_size();
    if (node_chunk->resize(chunk_offset) != chunk_offset)
      return IndexError_Runtime;
  }

  if (build) {
    const int ret = build(local_id, staged);
    if (ret != 0) return ret;
  }

  std::unique_lock<ailego::SharedMutex> key_lock(*keys_map_lock_,
                                                 std::defer_lock);
  if (use_key_info_map_) {
    key_lock.lock();
    (*keys_map_)[key] = local_id;
  }

  staged.commit();
  *mutable_doc_cnt() = std::max(old_count, local_id + 1);
  staged.publish_entry();
  broker_->mark_dirty();
  accepted = true;
  *id = local_id;

  complete = true;
  return 0;
}

int VamanaStreamerEntity::add_vector_with_id(node_id_t id, const void *vec) {
  if (id == kInvalidNodeId) return IndexError_InvalidArgument;
  node_id_t stored_id;
  return append_vector(id, vec, &stored_id, {}, id);
}

int VamanaStreamerEntity::update_neighbors(
    node_id_t id, const std::vector<std::pair<node_id_t, dist_t>> &neighbors) {
  return stage_neighbors(id, neighbors, nullptr);
}

int VamanaStreamerEntity::stage_neighbors(
    node_id_t id, const std::vector<std::pair<node_id_t, dist_t>> &neighbors,
    StagedGraphWrites *staged) {
  auto loc = get_neighbor_chunk_loc(id);
  uint32_t count = std::min(static_cast<uint32_t>(neighbors.size()),
                            static_cast<uint32_t>(max_degree()));

  // Build neighbor data in a local buffer
  size_t nbr_size = neighbors_size();
  ailego::BudgetedVector<uint8_t> buffer(nbr_size, 0);
  auto *hd = reinterpret_cast<NeighborsHeader *>(buffer.data());
  hd->neighbor_cnt = count;
  for (uint32_t i = 0; i < count; ++i) {
    hd->neighbors[i] = neighbors[i].first;
  }

  if (staged) {
    const IndexStorage::SegmentData write{loc.second, nbr_size, buffer.data()};
    return staged->add(*loc.first, &write, 1);
  }
  size_t ret = loc.first->write(loc.second, buffer.data(), nbr_size);
  if (ailego_unlikely(ret != nbr_size)) {
    LOG_ERROR("Write neighbors failed, ret=%zu", ret);
    return IndexError_WriteData;
  }
  return 0;
}

int VamanaStreamerEntity::add_neighbor(node_id_t id, uint32_t size,
                                       node_id_t neighbor_id) {
  return stage_neighbor(id, size, neighbor_id, nullptr);
}

int VamanaStreamerEntity::stage_neighbor(node_id_t id, uint32_t size,
                                         node_id_t neighbor_id,
                                         StagedGraphWrites *staged) {
  auto loc = get_neighbor_chunk_loc(id);
  if (size >= max_degree()) return IndexError_InvalidArgument;

  // The caller serializes updates to this node. Preserve the other entries
  // and publish the count only after the new edge is written.
  const uint32_t count = size + 1;
  const IndexStorage::SegmentData writes[] = {
      {loc.second + sizeof(NeighborsHeader) + size * sizeof(node_id_t),
       sizeof(neighbor_id), &neighbor_id},
      {loc.second, sizeof(count), &count}};
  if (staged) return staged->add(*loc.first, writes, 2);
  if (ailego_likely(loc.first->write_batch(writes, 2))) return 0;

  // A cross-page append may only have memory to pin one page at a time.
  // The caller holds the node lock. Publish the count after the edge.
  if (loc.first->write(writes[0].offset, &neighbor_id, sizeof(neighbor_id)) !=
      sizeof(neighbor_id)) {
    return loc.first->write_error();
  }
  // Keep the count write intact even if the field itself straddles a page.
  return loc.first->write_batch(writes + 1, 1) ? 0 : loc.first->write_error();
}

void VamanaStreamerEntity::update_entry_point(node_id_t ep) {
  VamanaEntity::update_entry_point(ep);
  flush_header();
}

int VamanaStreamerEntity::open(IndexStorage::Pointer stg,
                               uint64_t max_index_size, bool check_crc) try {
  merge_file_state_ = MergeFileState::Acquire(*stg);
  std::lock_guard<std::mutex> lock(mutation_mutex());
  failed_build_.store(false);
  if (!keys_map_) {
    keys_map_ = std::make_shared<HashMap<key_t, node_id_t>>();
    keys_map_->set_empty_key(kInvalidKey);
  }

  int ret = broker_->open(std::move(stg), chunk_size_, check_crc);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Open index failed: %s", IndexError::What(ret));
    return ret;
  }

  ret = init_chunk_params(max_index_size);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("init_chunk_params failed: %s", IndexError::What(ret));
    return ret;
  }
  broker_->set_max_chunks_size(max_index_size_);

  // Init header
  auto header_chunk = broker_->get_chunk(ChunkBroker::CHUNK_TYPE_HEADER,
                                         ChunkBroker::kDefaultChunkSeqId);
  if (!header_chunk) {
    // Open empty index, create header
    auto p =
        broker_->alloc_chunk(ChunkBroker::CHUNK_TYPE_HEADER,
                             ChunkBroker::kDefaultChunkSeqId, header_size());
    if (ailego_unlikely(p.first != 0)) {
      LOG_ERROR("Alloc header chunk failed");
      return p.first;
    }
    size_t size = p.second->write(0UL, &header(), header_size());
    if (ailego_unlikely(size != header_size())) {
      LOG_ERROR("Write header chunk failed");
      return IndexError_WriteData;
    }
    return 0;
  }

  // Open existing index
  ret = init_chunks(header_chunk);
  if (ailego_unlikely(ret != 0)) return ret;

  // Verify total docs
  node_id_t total_vecs = 0;
  if (!node_chunks_.empty()) {
    size_t last_idx = node_chunks_.size() - 1;
    if (node_chunks_[last_idx]->data_size() % node_size()) {
      LOG_WARN("The index may be broken");
      return IndexError_InvalidFormat;
    }
    total_vecs = last_idx * node_cnt_per_chunk_ +
                 node_chunks_[last_idx]->data_size() / node_size();
  }

  LOG_INFO("Open Vamana index, maxDegree=%zu docCnt=%u totalVecs=%u",
           max_degree(), doc_cnt(), total_vecs);

  if (doc_cnt() != total_vecs) {
    LOG_WARN("Index closed abnormally, using totalVecs as curDocCnt");
    *mutable_doc_cnt() = total_vecs;
  }

  // Rebuild key map
  if (use_key_info_map_) {
    for (node_id_t i = 0; i < doc_cnt(); ++i) {
      key_t k = get_key(i);
      if (k != kInvalidKey) {
        (*keys_map_)[k] = i;
      }
    }
  }

  stats_.set_loaded_count(doc_cnt());
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int VamanaStreamerEntity::init_chunks(const Chunk::Pointer &header_chunk) {
  // Read header from chunk
  IndexStorage::MemoryBlock hd_ptr;
  size_t ret = header_chunk->read(0UL, hd_ptr, header_size());
  if (ailego_unlikely(ret != header_size())) {
    LOG_ERROR("Read header chunk failed");
    return IndexError_ReadData;
  }
  auto *hd = reinterpret_cast<const VamanaHeader *>(hd_ptr.data());
  if (hd->graph.options & kGraphBuildFailed) return IndexError_InvalidFormat;

  // Validate
  if (vector_size() != hd->vector_size()) {
    LOG_ERROR("vector size %zu mismatch index previous %zu", vector_size(),
              hd->vector_size());
    return IndexError_Mismatch;
  }
  if (max_degree() != hd->max_degree()) {
    LOG_ERROR("max_degree %zu mismatch index previous %zu", max_degree(),
              hd->max_degree());
    return IndexError_Mismatch;
  }

  *mutable_header() = *hd;

  // Load node chunks
  size_t chunk_cnt = broker_->get_chunk_cnt(ChunkBroker::CHUNK_TYPE_NODE);
  for (size_t i = 0; i < chunk_cnt; ++i) {
    auto chunk = broker_->get_chunk(ChunkBroker::CHUNK_TYPE_NODE, i);
    if (ailego_unlikely(!chunk)) {
      LOG_ERROR("Get node chunk %zu failed", i);
      return IndexError_ReadData;
    }
    node_chunks_.emplace_back(std::move(chunk));
  }
  return 0;
}

int VamanaStreamerEntity::close() {
  LOG_DEBUG("close Vamana index");
  std::lock_guard<std::mutex> lock(mutation_mutex());
  const int header_status = flush_header();
  if (header_status != 0) return header_status;
  // Keep storage alive until every chunk handle has been released.
  const auto storage = broker_->storage();
  const int close_status = broker_->close();
  if (close_status != 0) return close_status;
  mutable_header()->reset();
  keys_map_.reset();
  header_.clear();
  decltype(node_chunks_)().swap(node_chunks_);
  dist_chunks_.clear();
  dist_loaded_ = false;
  return 0;
}

int VamanaStreamerEntity::flush(uint64_t checkpoint) {
  LOG_INFO("Flush Vamana index, curDocs=%u", doc_cnt());
  std::lock_guard<std::mutex> lock(mutation_mutex());
  const int ret = flush_header();
  return ret != 0 ? ret : broker_->flush(checkpoint);
}

int VamanaStreamerEntity::dump(const IndexDumper::Pointer &dumper) {
  LOG_INFO("Dump Vamana index, curDocs=%u", doc_cnt());

  auto ret = dump_segments(dumper);
  if (ailego_unlikely(ret < 0)) {
    return static_cast<int>(ret);
  }
  *stats_.mutable_dumped_size() += ret;
  return 0;
}

const VamanaEntity::Pointer VamanaStreamerEntity::clone() const {
  ailego::BudgetedVector<Chunk::Pointer> cloned_chunks;
  cloned_chunks.reserve(node_chunks_.size());
  for (size_t i = 0; i < node_chunks_.size(); ++i) {
    cloned_chunks.emplace_back(node_chunks_[i]->clone());
    if (ailego_unlikely(!cloned_chunks[i])) {
      LOG_ERROR("VamanaStreamerEntity get chunk failed in clone");
      return VamanaEntity::Pointer();
    }
  }

  auto *entity = new (std::nothrow) VamanaStreamerEntity(
      stats_, header(), chunk_size_, node_index_mask_bits_, get_vector_enabled_,
      use_key_info_map_, keys_map_lock_, keys_map_, std::move(cloned_chunks),
      broker_);
  if (ailego_unlikely(!entity)) {
    LOG_ERROR("VamanaStreamerEntity new failed");
  } else {
    entity->set_extra_values_size(extra_values_size());
  }
  return VamanaEntity::Pointer(entity);
}

const VamanaEntity::Pointer VamanaMmapStreamerEntity::clone() const {
  ailego::BudgetedVector<Chunk::Pointer> cloned_chunks;
  cloned_chunks.reserve(node_chunks_.size());
  for (size_t i = 0; i < node_chunks_.size(); ++i) {
    cloned_chunks.emplace_back(node_chunks_[i]->clone());
    if (ailego_unlikely(!cloned_chunks[i])) {
      LOG_ERROR("VamanaMmapStreamerEntity get chunk failed in clone");
      return VamanaEntity::Pointer();
    }
  }

  auto *entity = new (std::nothrow) VamanaMmapStreamerEntity(
      stats_, header(), chunk_size_, node_index_mask_bits_, get_vector_enabled_,
      use_key_info_map_, keys_map_lock_, keys_map_, std::move(cloned_chunks),
      broker_);
  if (ailego_unlikely(!entity)) {
    LOG_ERROR("VamanaMmapStreamerEntity new failed");
  } else {
    entity->set_extra_values_size(extra_values_size());
  }
  return VamanaEntity::Pointer(entity);
}

const VamanaEntity::Pointer VamanaContiguousStreamerEntity::clone() const {
  ailego::BudgetedVector<Chunk::Pointer> cloned_chunks;
  cloned_chunks.reserve(node_chunks_.size());
  for (size_t i = 0; i < node_chunks_.size(); ++i) {
    cloned_chunks.emplace_back(node_chunks_[i]->clone());
    if (ailego_unlikely(!cloned_chunks[i])) {
      LOG_ERROR("VamanaContiguousStreamerEntity get chunk failed in clone");
      return VamanaEntity::Pointer();
    }
  }

  auto *entity = new (std::nothrow) VamanaContiguousStreamerEntity(
      stats_, header(), chunk_size_, node_index_mask_bits_, get_vector_enabled_,
      use_key_info_map_, keys_map_lock_, keys_map_, std::move(cloned_chunks),
      broker_);
  if (ailego_unlikely(!entity)) {
    LOG_ERROR("VamanaContiguousStreamerEntity new failed");
    return VamanaEntity::Pointer();
  }
  entity->set_extra_values_size(extra_values_size());

  // Share contiguous memory with the clone (zero-copy)
  entity->vector_memory_ = vector_memory_;
  entity->vector_base_ = vector_base_;
  entity->vector_stride_ = vector_stride_;
  entity->graph_memory_ = graph_memory_;
  entity->graph_base_ = graph_base_;
  entity->graph_stride_ = graph_stride_;
  entity->graph_capacity_ = graph_capacity_;
  entity->extra_values_memory_ = extra_values_memory_;
  entity->extra_values_base_ = extra_values_base_;
  entity->extra_values_stride_ = extra_values_stride_;

  return VamanaEntity::Pointer(entity);
}

// ============================================================================
// VamanaContiguousStreamerEntity implementation
// ============================================================================

std::shared_ptr<char>
VamanaContiguousStreamerEntity::allocate_budgeted_contiguous(size_t size) {
  using Buffer = ailego::BudgetedMappedBuffer;
  auto buffer =
      std::allocate_shared<Buffer>(ailego::BudgetedAllocator<Buffer>{}, size);
  buffer->advise_huge_pages();
  return std::shared_ptr<char>(buffer, buffer->data());
}

int VamanaContiguousStreamerEntity::build_contiguous_memory() {
  bool built = false;
  AILEGO_DEFER([&] {
    if (!built) degrade_to_mmap();
  });
  vector_memory_.reset();
  vector_base_ = nullptr;
  vector_stride_ = 0;
  graph_memory_.reset();
  graph_base_ = nullptr;
  graph_stride_ = 0;
  graph_capacity_ = 0;
  extra_values_memory_.reset();
  extra_values_base_ = nullptr;
  extra_values_stride_ = 0;

  const uint32_t total_docs = doc_cnt();
  if (total_docs == 0) {
    built = true;
    return 0;
  }

  const size_t per_node = node_size();
  const size_t vec_size = vector_size();
  const size_t vector_body_size = vector_data_size();
  const size_t extra_size = extra_values_size();

  // Pad per-vector stride up to the configured cache-line size so every vector
  // starts on a cache-line boundary.
  vector_stride_ =
      (vector_body_size + (kVectorAlignment - 1)) & ~(kVectorAlignment - 1);
  // Packed graph row: key + degree + adjacency.
  graph_stride_ = sizeof(key_t) + neighbors_size();

  // Allocate the flat vector array with the in-memory padding.
  const size_t total_vec_data =
      static_cast<size_t>(total_docs) * vector_stride_;
  size_t vector_memory_size = AlignHugePageSize(total_vec_data);
  auto raw_vec_owner = allocate_budgeted_contiguous(vector_memory_size);
  char *raw_vec = raw_vec_owner.get();
  if (!raw_vec) return IndexError_Runtime;
  vector_memory_ = std::move(raw_vec_owner);
  vector_base_ = raw_vec;

  size_t extra_values_memory_size = 0;
  if (extra_size > 0) {
    extra_values_stride_ = extra_size;
    extra_values_memory_size = AlignHugePageSize(
        static_cast<size_t>(total_docs) * extra_values_stride_);
    auto raw_extra_values_owner =
        allocate_budgeted_contiguous(extra_values_memory_size);
    char *raw_extra_values = raw_extra_values_owner.get();
    if (!raw_extra_values) {
      vector_memory_.reset();
      vector_base_ = nullptr;
      vector_stride_ = 0;
      extra_values_stride_ = 0;
      return IndexError_Runtime;
    }
    extra_values_memory_ = std::move(raw_extra_values_owner);
    extra_values_base_ = raw_extra_values;
  }

  // Allocate graph array (stride = sizeof(key_t) + neighbors_size)
  const size_t total_graph_data =
      static_cast<size_t>(total_docs) * graph_stride_;
  size_t graph_memory_size = AlignHugePageSize(total_graph_data);
  auto raw_graph_owner = allocate_budgeted_contiguous(graph_memory_size);
  char *raw_graph = raw_graph_owner.get();
  if (!raw_graph) {
    vector_memory_.reset();
    vector_base_ = nullptr;
    vector_stride_ = 0;
    extra_values_memory_.reset();
    extra_values_base_ = nullptr;
    extra_values_stride_ = 0;
    return IndexError_Runtime;
  }
  graph_memory_ = std::move(raw_graph_owner);
  graph_base_ = raw_graph;
  graph_capacity_ = total_docs;

  // Split inline records into vector-body, extra-values, and packed graph
  // regions. The persisted chunk layout remains unchanged.
  // Original node layout: [vector (vec_size) | key (8B) | neighbors]
  // Padding bytes in vector_base_ are left zero (anon mmap is zero-filled).
  const auto &chunks = node_chunks_;
  const uint32_t nodes_per_chunk = 1U << node_index_mask_bits_;
  for (size_t chunk_idx = 0; chunk_idx < chunks.size(); ++chunk_idx) {
    IndexStorage::MemoryBlock chunk_data;
    const size_t data_size = chunks[chunk_idx]->data_size();
    const size_t read_size = chunks[chunk_idx]->read(0, chunk_data, data_size);
    if (ailego_unlikely(read_size != data_size ||
                        chunk_data.data() == nullptr)) {
      degrade_to_mmap();
      return IndexError_ReadData;
    }

    const uint32_t base_id = static_cast<uint32_t>(chunk_idx) * nodes_per_chunk;
    if (base_id >= total_docs) break;
    const uint32_t count_in_chunk =
        std::min(nodes_per_chunk, total_docs - base_id);

    const char *src = static_cast<const char *>(chunk_data.data());
    for (uint32_t i = 0; i < count_in_chunk; ++i) {
      const char *node_src = src + static_cast<size_t>(i) * per_node;
      const size_t global_id = static_cast<size_t>(base_id + i);

      // Copy only the vector body to the cache-line-aligned vector region.
      std::memcpy(vector_base_ + global_id * vector_stride_, node_src,
                  vector_body_size);

      if (extra_values_base_ != nullptr) {
        std::memcpy(extra_values_base_ + global_id * extra_values_stride_,
                    node_src + vector_body_size, extra_size);
      }

      // The inline graph suffix already has the packed row layout:
      // [key | degree | adjacency].
      std::memcpy(graph_base_ + global_id * graph_stride_, node_src + vec_size,
                  graph_stride_);
    }
  }

  LOG_INFO(
      "Built Vamana contiguous memory: "
      "vector_mem=%zu extra_values_mem=%zu graph_mem=%zu total_docs=%u "
      "node_chunks=%zu vector_size=%zu vector_body_size=%zu "
      "vector_stride=%zu extra_values_size=%zu extra_values_stride=%zu "
      "graph_stride=%zu (vector body aligned to %zuB)",
      vector_memory_size, extra_values_memory_size, graph_memory_size,
      total_docs, chunks.size(), vec_size, vector_body_size, vector_stride_,
      extra_size, extra_values_stride_, graph_stride_, kVectorAlignment);

  built = true;
  return 0;
}

int VamanaContiguousStreamerEntity::update_neighbors(
    node_id_t id, const std::vector<std::pair<node_id_t, dist_t>> &neighbors) {
  int ret = VamanaMmapStreamerEntity::update_neighbors(id, neighbors);
  if (ailego_unlikely(ret != 0)) return ret;

  if (ailego_likely(graph_base_ != nullptr && id < graph_capacity_)) {
    const uint32_t count = std::min(static_cast<uint32_t>(neighbors.size()),
                                    static_cast<uint32_t>(max_degree()));
    node_id_t *adjacency = mutable_packed_adjacency(id);
    for (uint32_t i = 0; i < count; ++i) {
      adjacency[i] = neighbors[i].first;
    }
    // Publish the new visible prefix only after its entries have been copied.
    *mutable_packed_degree(id) = count;
  }
  return 0;
}

int VamanaContiguousStreamerEntity::add_neighbor(node_id_t id, uint32_t size,
                                                 node_id_t neighbor_id) {
  const int ret = VamanaMmapStreamerEntity::add_neighbor(id, size, neighbor_id);
  if (ret != 0) return ret;
  if (ailego_likely(graph_base_ != nullptr && id < graph_capacity_) &&
      size < max_degree()) {
    ailego_assert_with(*packed_degree(id) == size,
                       "Packed and persisted Vamana degrees diverged");
    mutable_packed_adjacency(id)[size] = neighbor_id;
    *mutable_packed_degree(id) = size + 1;
  }
  return 0;
}

// ============================================================================
// Neighbor distance storage implementation (CSR-like, lazy-loaded)
// ============================================================================

int VamanaStreamerEntity::ensure_dist_storage() {
  if (dist_loaded_) return 0;

  std::lock_guard<std::mutex> lock(mutation_mutex());
  if (dist_loaded_) return 0;  // double-check after lock

  dist_entry_size_ = static_cast<uint32_t>(max_degree() * sizeof(dist_t));

  // Pre-reserve dist_chunks_ to match node_chunks_ capacity so that
  // subsequent emplace_back in ensure_dist_chunk_for never triggers
  // reallocation while concurrent add_node threads read dist_chunks_.
  dist_chunks_.reserve(node_chunks_.capacity());

  // Calculate how many dist chunks we need for existing nodes
  uint32_t total_docs = doc_cnt();
  if (total_docs == 0) {
    dist_loaded_ = true;
    return 0;
  }

  bool loaded = false;
  AILEGO_DEFER([&] {
    if (!loaded) dist_chunks_.clear();
  });
  int ret = alloc_dist_chunks_for_existing_nodes();
  if (ret != 0) return ret;
  loaded = true;

  dist_loaded_ = true;
  return 0;
}

int VamanaStreamerEntity::ensure_dist_chunk_for(uint32_t chunk_index) {
  // No-op when dist storage is not active.
  if (!dist_loaded_ || dist_entry_size_ == 0) return 0;

  // Idempotent: nothing to do if this dist chunk slot already exists and is
  // populated. (Slots created by the placeholder loop below will hold
  // nullptr and must still be (re-)allocated.)
  if (chunk_index < dist_chunks_.size() && dist_chunks_[chunk_index]) {
    return 0;
  }

  uint32_t dist_chunk_data_size = node_cnt_per_chunk_ * dist_entry_size_;
  uint32_t dist_chunk_size = AlignPageSize(dist_chunk_data_size);
  auto dist_chunk =
      broker_->get_chunk(ChunkBroker::CHUNK_TYPE_NEIGHBOR_DIST, chunk_index);
  if (!dist_chunk) {
    auto dp = broker_->alloc_chunk(ChunkBroker::CHUNK_TYPE_NEIGHBOR_DIST,
                                   chunk_index, dist_chunk_size);
    if (ailego_unlikely(dp.first != 0)) {
      LOG_ERROR("Alloc dist chunk %u failed", chunk_index);
      return dp.first;
    }
    dist_chunk = std::move(dp.second);
  }
  if (dist_chunk->resize(dist_chunk_data_size) != dist_chunk_data_size)
    return IndexError_WriteData;
  {
    // Protect dist_chunks_ modification against concurrent readers in
    // get_neighbor_dists/update_neighbor_dists (called from add_node without
    // mutex_). Uses node_chunks_mutex_ which is the same lock used by
    // sync_chunks for CHUNK_TYPE_NEIGHBOR_DIST.
    std::lock_guard<std::mutex> chunks_lock(node_chunks_mutex_);
    while (dist_chunks_.size() <= chunk_index) {
      dist_chunks_.emplace_back(nullptr);
    }
    dist_chunks_[chunk_index] = std::move(dist_chunk);
  }
  return 0;
}

int VamanaStreamerEntity::alloc_dist_chunks_for_existing_nodes() {
  uint32_t total_docs = doc_cnt();
  if (total_docs == 0) return 0;

  // Calculate dist chunk size: same number of nodes per chunk as node chunks
  uint32_t dist_chunk_data_size = node_cnt_per_chunk_ * dist_entry_size_;
  uint32_t dist_chunk_size = AlignPageSize(dist_chunk_data_size);

  uint32_t num_chunks_needed =
      (total_docs + node_cnt_per_chunk_ - 1) >> node_index_mask_bits_;

  for (uint32_t i = 0; i < num_chunks_needed; ++i) {
    auto chunk = broker_->get_chunk(ChunkBroker::CHUNK_TYPE_NEIGHBOR_DIST, i);
    if (!chunk) {
      auto p = broker_->alloc_chunk(ChunkBroker::CHUNK_TYPE_NEIGHBOR_DIST, i,
                                    dist_chunk_size);
      if (ailego_unlikely(p.first != 0)) {
        LOG_ERROR("Alloc dist chunk %u failed", i);
        return p.first;
      }
      chunk = std::move(p.second);
    }
    // Resize to cover all nodes in this chunk
    uint32_t nodes_in_chunk =
        std::min(node_cnt_per_chunk_, total_docs - i * node_cnt_per_chunk_);
    size_t data_size = static_cast<size_t>(nodes_in_chunk) * dist_entry_size_;
    if (chunk->data_size() < data_size && chunk->resize(data_size) != data_size)
      return IndexError_WriteData;
    dist_chunks_.emplace_back(std::move(chunk));
  }
  broker_->mark_dirty();
  LOG_INFO("Allocated %u dist chunks for %u existing nodes", num_chunks_needed,
           total_docs);
  return 0;
}

const dist_t *VamanaStreamerEntity::get_neighbor_dists(node_id_t id) const {
  if (!dist_loaded_) return nullptr;

  auto loc = get_dist_chunk_loc(id);
  if (ailego_unlikely(loc.first >= dist_chunks_.size())) {
    sync_dist_chunks(loc.first);
  }
  if (ailego_unlikely(loc.first >= dist_chunks_.size())) return nullptr;

  // Keep the legacy pointer valid until the next call on this thread.
  static thread_local LegacyReadBuffer buffer;
  IndexStorage::MemoryBlock ptr;
  size_t ret = dist_chunks_[loc.first]->read(loc.second, ptr, dist_entry_size_);
  if (ailego_unlikely(ret != dist_entry_size_)) return nullptr;
  return static_cast<const dist_t *>(buffer.assign(ptr, dist_entry_size_));
}

void VamanaStreamerEntity::update_neighbor_dists(
    node_id_t id, const std::vector<std::pair<node_id_t, dist_t>> &neighbors) {
  CheckGraphStorage(stage_neighbor_dists(id, neighbors, nullptr));
}

int VamanaStreamerEntity::stage_neighbor_dists(
    node_id_t id, const std::vector<std::pair<node_id_t, dist_t>> &neighbors,
    StagedGraphWrites *staged) {
  if (!dist_loaded_) return 0;

  auto loc = get_dist_chunk_loc(id);
  // Dist chunk must have been pre-allocated by add_vector or
  // ensure_dist_storage
  if (ailego_unlikely(loc.first >= dist_chunks_.size() ||
                      dist_chunks_[loc.first] == nullptr)) {
    LOG_ERROR("Dist chunk %u not allocated for node %u", loc.first, id);
    return IndexError_WriteData;
  }

  // Write distances: fill max_degree slots, zero-pad unused slots
  uint32_t max_deg = static_cast<uint32_t>(max_degree());
  ailego::BudgetedVector<dist_t> dists(max_deg, 0.0f);
  for (size_t i = 0; i < neighbors.size() && i < max_deg; ++i) {
    dists[i] = neighbors[i].second;
  }
  auto &chunk = *dist_chunks_[loc.first];
  if (staged) {
    const IndexStorage::SegmentData write{loc.second, dist_entry_size_,
                                          dists.data()};
    return staged->add(chunk, &write, 1);
  }
  return chunk.write(loc.second, dists.data(), dist_entry_size_) ==
                 dist_entry_size_
             ? 0
             : chunk.write_error();
}

int VamanaStreamerEntity::set_neighbor_dist(node_id_t id, uint32_t idx,
                                            dist_t dist) {
  return stage_neighbor_dist(id, idx, dist, nullptr);
}

int VamanaStreamerEntity::stage_neighbor_dist(node_id_t id, uint32_t idx,
                                              dist_t dist,
                                              StagedGraphWrites *staged) {
  if (!dist_loaded_) return 0;

  auto loc = get_dist_chunk_loc(id);
  if (ailego_unlikely(loc.first >= dist_chunks_.size() ||
                      !dist_chunks_[loc.first]))
    return IndexError_WriteData;

  const uint32_t offset = loc.second + idx * sizeof(dist_t);
  auto &chunk = dist_chunks_[loc.first];
  if (staged) {
    const IndexStorage::SegmentData write{offset, sizeof(dist), &dist};
    return staged->add(*chunk, &write, 1);
  }
  if (chunk->write(offset, &dist, sizeof(dist_t)) != sizeof(dist_t))
    return chunk->write_error();
  return 0;
}

// calculate_medoid: Compute the medoid (entry point) following DiskANN's
// standard approach:
//   1. Compute the centroid (component-wise mean) of all vectors in float
//   space.
//   2. Find the data point closest to this centroid using squared L2 distance
//      in float space.
//   3. Return that point's node ID as the medoid.
//
// Called at dump time to set the optimal entry point for the persisted index.
// data_type uses IndexMeta::DataType values: DT_FP16=1, DT_FP32=2, DT_INT8=4.
// ============================================================================
node_id_t VamanaStreamerEntity::calculate_medoid(uint32_t dimension,
                                                 uint32_t data_type,
                                                 bool packed_uint4) {
  uint32_t n = doc_cnt();
  if (n == 0) return kInvalidNodeId;
  if (dimension == 0) return kInvalidNodeId;

  // data_type constants matching IndexMeta::DataType
  constexpr uint32_t DT_FP16 = 1;
  constexpr uint32_t DT_FP32 = 2;
  constexpr uint32_t DT_INT8 = 4;

  if (data_type != DT_FP32 && data_type != DT_INT8 && data_type != DT_FP16) {
    LOG_WARN("calculate_medoid: unsupported data_type=%u, skip", data_type);
    return entry_point();
  }

  if (packed_uint4 && (data_type != DT_INT8 ||
                       dimension / 2U + dimension % 2U > vector_size())) {
    LOG_ERROR("Invalid packed uint4 medoid layout: dim=%u type=%u bytes=%zu",
              dimension, data_type, vector_size());
    return kInvalidNodeId;
  }

  // Step 1: Compute centroid (mean) of all vectors in float space.
  ailego::BudgetedVector<float> centroid(dimension, 0.0f);
  uint32_t valid_count = 0;

  for (node_id_t i = 0; i < n; ++i) {
    if (get_key(i) == kInvalidKey) continue;
    IndexStorage::MemoryBlock vector_block;
    CheckGraphStorage(get_vector(i, vector_block));
    const void *vec = vector_block.data();
    if (vec == nullptr) throw GraphStorageError{IndexError_ReadData};

    switch (data_type) {
      case DT_FP32: {
        const float *fv = static_cast<const float *>(vec);
        for (uint32_t d = 0; d < dimension; ++d) centroid[d] += fv[d];
        break;
      }
      case DT_INT8: {
        if (packed_uint4) {
          const auto *packed = static_cast<const uint8_t *>(vec);
          for (uint32_t d = 0; d < dimension; ++d) {
            const uint8_t byte = packed[d >> 1U];
            const uint8_t code =
                (d & 1U) == 0 ? byte & 0x0fU : (byte >> 4U) & 0x0fU;
            centroid[d] += static_cast<float>(code);
          }
        } else {
          const int8_t *iv = static_cast<const int8_t *>(vec);
          for (uint32_t d = 0; d < dimension; ++d)
            centroid[d] += static_cast<float>(iv[d]);
        }
        break;
      }
      case DT_FP16: {
        const uint16_t *hv = static_cast<const uint16_t *>(vec);
        for (uint32_t d = 0; d < dimension; ++d)
          centroid[d] += ailego::FloatHelper::ToFP32(hv[d]);
        break;
      }
    }
    valid_count++;
  }

  if (valid_count == 0) return kInvalidNodeId;
  if (valid_count == 1) {
    for (node_id_t i = 0; i < n; ++i) {
      if (get_key(i) != kInvalidKey && get_vector(i) != nullptr) return i;
    }
    return kInvalidNodeId;
  }

  float inv = 1.0f / static_cast<float>(valid_count);
  for (uint32_t d = 0; d < dimension; ++d) centroid[d] *= inv;

  // Step 2: Find the data point closest to the centroid (squared L2).
  node_id_t medoid = kInvalidNodeId;
  float min_dist = std::numeric_limits<float>::max();

  for (node_id_t i = 0; i < n; ++i) {
    if (get_key(i) == kInvalidKey) continue;
    IndexStorage::MemoryBlock vector_block;
    CheckGraphStorage(get_vector(i, vector_block));
    const void *vec = vector_block.data();
    if (vec == nullptr) throw GraphStorageError{IndexError_ReadData};

    float dist = 0.0f;
    switch (data_type) {
      case DT_FP32: {
        const float *fv = static_cast<const float *>(vec);
        for (uint32_t d = 0; d < dimension; ++d) {
          float diff = fv[d] - centroid[d];
          dist += diff * diff;
        }
        break;
      }
      case DT_INT8: {
        if (packed_uint4) {
          const auto *packed = static_cast<const uint8_t *>(vec);
          for (uint32_t d = 0; d < dimension; ++d) {
            const uint8_t byte = packed[d >> 1U];
            const uint8_t code =
                (d & 1U) == 0 ? byte & 0x0fU : (byte >> 4U) & 0x0fU;
            const float diff = static_cast<float>(code) - centroid[d];
            dist += diff * diff;
          }
        } else {
          const int8_t *iv = static_cast<const int8_t *>(vec);
          for (uint32_t d = 0; d < dimension; ++d) {
            float diff = static_cast<float>(iv[d]) - centroid[d];
            dist += diff * diff;
          }
        }
        break;
      }
      case DT_FP16: {
        const uint16_t *hv = static_cast<const uint16_t *>(vec);
        for (uint32_t d = 0; d < dimension; ++d) {
          float diff = ailego::FloatHelper::ToFP32(hv[d]) - centroid[d];
          dist += diff * diff;
        }
        break;
      }
    }

    if (dist < min_dist) {
      min_dist = dist;
      medoid = i;
    }
  }

  LOG_INFO("Calculated medoid: node_id=%u, min_sq_dist=%.4f, valid_docs=%u",
           medoid, min_dist, valid_count);
  return medoid;
}

}  // namespace core
}  // namespace zvec
