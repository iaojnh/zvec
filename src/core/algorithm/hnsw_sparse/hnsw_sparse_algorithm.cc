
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
#include "hnsw_sparse_algorithm.h"
#include <chrono>
#include <iostream>
#include <optional>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include "utility/resident_read_scope.h"
#include "hnsw_sparse_streamer_entity.h"

namespace zvec {
namespace core {

namespace {
// Candidate payloads are append-only. Keep them only for this pruning pass;
// no page may remain pinned when the caller writes the resulting graph row.
class SparsePruneVectors {
 public:
  int load(const HnswSparseEntity &entity, const node_id_t *ids, size_t count) {
    if (!count || count > ResidentReadScope::kMaxReads ||
        !entity.supports_resident_sparse_reads())
      return IndexError_NotImplemented;
    scope_.emplace();
    const int ret = entity.read_resident_sparse_vectors(ids, count, *scope_);
    if (ret != 0) scope_.reset();
    return ret;
  }
  int load(const HnswSparseEntity &entity, const TopkHeap &heap) {
    if (heap.size() > ResidentReadScope::kMaxReads ||
        !entity.supports_resident_sparse_reads())
      return IndexError_NotImplemented;
    std::array<node_id_t, ResidentReadScope::kMaxReads> ids;
    for (size_t i = 0; i < heap.size(); ++i) ids[i] = heap[i].first;
    return load(entity, ids.data(), heap.size());
  }
  bool resident() const {
    return scope_.has_value();
  }
  const void *candidate(size_t i) const {
    return scope_->data(i);
  }
  const void *selected(size_t i) const {
    return selected_[i];
  }
  void select(size_t candidate_index, size_t selected_index) {
    if (resident()) selected_[selected_index] = candidate(candidate_index);
  }
  void reset() {
    scope_.reset();
  }

 private:
  std::optional<ResidentReadScope> scope_;
  std::array<const void *, ResidentReadScope::kMaxReads> selected_;
};
}  // namespace

HnswSparseAlgorithm::HnswSparseAlgorithm(HnswSparseEntity &entity)
    : entity_(entity),
      mt_(std::chrono::system_clock::now().time_since_epoch().count()),
      lock_pool_(kLockCnt) {}

int HnswSparseAlgorithm::cleanup() try {
  return 0;
} catch (const GraphStorageError &error) {
  return error.code;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int HnswSparseAlgorithm::add_node(node_id_t id, level_t level,
                                  HnswSparseContext *ctx,
                                  StagedGraphWrites *staged) try {
  auto update_entry = [&] {
    if (staged) {
      staged->set_entry_update([this, id, level] {
        std::lock_guard<decltype(spin_lock_)> lock(spin_lock_);
        entity_.HnswSparseEntity::update_ep_and_level(id, level);
      });
    } else {
      entity_.update_ep_and_level(id, level);
    }
  };
  spin_lock_.lock();

  // std::cout << "id: " << id << ", level: " << level << std::endl;

  auto cur_max_level = entity_.cur_max_level();
  auto entry_point = entity_.entry_point();
  if (ailego_unlikely(entry_point == kInvalidNodeId)) {
    if (staged) {
      spin_lock_.unlock();
      update_entry();
    } else {
      update_entry();
      spin_lock_.unlock();
    }
    return 0;
  }
  spin_lock_.unlock();

  std::unique_lock<std::mutex> level_lock(mutex_, std::defer_lock);
  if (ailego_unlikely(level > cur_max_level)) {
    level_lock.lock();
    // re-check max level
    cur_max_level = entity_.cur_max_level();
    entry_point = entity_.entry_point();
    if (level <= cur_max_level) {
      level_lock.unlock();
    }
  }

  level_t cur_level = cur_max_level;
  dist_t dist = ctx->dist_calculator()(entry_point);
  for (; cur_level > level; --cur_level) {
    select_entry_point(cur_level, &entry_point, &dist, ctx);
  }

  for (; cur_level >= 0; --cur_level) {
    search_neighbors(cur_level, &entry_point, &dist, ctx->level_topk(cur_level),
                     ctx);
  }

  if (ctx->error()) return IndexError_Runtime;

  // add neighbors from down level to top level, to avoid upper level visible
  // to knn_search but the under layer level not ready
  for (cur_level = 0; cur_level <= level; ++cur_level) {
    const int ret =
        add_neighbors(id, cur_level, ctx->level_topk(cur_level), ctx, staged);
    ctx->level_topk(cur_level).clear();
    if (ret != 0) return ret;
  }

  if (ailego_unlikely(level > cur_max_level)) {
    if (staged) {
      update_entry();
    } else {
      std::lock_guard<decltype(spin_lock_)> lock(spin_lock_);
      update_entry();
    }
  }

  return 0;
} catch (const GraphStorageError &error) {
  ctx->release_build_workspace();
  return error.code;
} catch (const std::bad_alloc &) {
  ctx->release_build_workspace();
  return IndexError_NoMemory;
}

int HnswSparseAlgorithm::search(HnswSparseContext *ctx) const try {
  bool complete = false;
  AILEGO_DEFER([&] {
    if (!complete) {
      ctx->topk_heap().clear();
      ctx->group_topk_heaps().clear();
    }
  });
  spin_lock_.lock();
  auto max_level = entity_.cur_max_level();
  auto entry_point = entity_.entry_point();
  spin_lock_.unlock();

  if (ailego_unlikely(entry_point == kInvalidNodeId)) {
    return 0;
  }

  dist_t dist = ctx->dist_calculator().dist(entry_point);
  for (level_t cur_level = max_level; cur_level >= 1; --cur_level) {
    select_entry_point(cur_level, &entry_point, &dist, ctx);
  }

  auto &topk_heap = ctx->topk_heap();
  topk_heap.clear();
  search_neighbors(0, &entry_point, &dist, topk_heap, ctx);

  if (ctx->group_by_search()) {
    expand_neighbors_by_group(topk_heap, ctx);
  }

  complete = true;
  return 0;
} catch (const GraphStorageError &error) {
  return error.code;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

//! select_entry_point on hnsw level, ef = 1
void HnswSparseAlgorithm::select_entry_point(level_t level,
                                             node_id_t *entry_point,
                                             dist_t *dist,
                                             HnswSparseContext *ctx) const {
  auto &entity = ctx->get_entity();
  HnswSparseDistCalculator &dc = ctx->dist_calculator();
  std::vector<IndexStorage::MemoryBlock> neighbor_block_vecs;
  const bool use_resident = entity.supports_resident_sparse_reads();
  std::optional<ResidentReadScope> read_scope;
  if (use_resident) read_scope.emplace();
  std::vector<dist_t> resident_distances;
  while (true) {
    neighbor_block_vecs.clear();
    const Neighbors neighbors = entity.get_neighbors(level, *entry_point);
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_neighbors())++;
    }
    uint32_t size = neighbors.size();
    if (size == 0) {
      break;
    }

    bool resident = false;
    int ret = 0;
    if (use_resident) {
      resident_distances.resize(size);
      const int status =
          entity.read_resident_sparse_vectors(&neighbors[0], size, *read_scope);
      if (status != 0 && status != IndexError_NotImplemented) {
        dc.set_error();
        return;
      }
      resident = status == 0;
      if (resident) {
        for (uint32_t i = 0; i < size; ++i)
          resident_distances[i] = dc.dist_payload(read_scope->data(i));
        read_scope->reset();
      }
    }
    if (!resident) {
      ret = entity.get_vector_metas(&neighbors[0], size, neighbor_block_vecs);
    }
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_vector())++;
    }
    if (ailego_unlikely(ret != 0)) {
      dc.set_error();
      return;
    }
    bool find_closer = false;
    for (uint32_t i = 0; i < size; ++i) {
      dist_t cur_dist = (resident ? resident_distances[i]
                                  : dc.dist(neighbor_block_vecs[i].data()));
      if (cur_dist < *dist) {
        *entry_point = neighbors[i];
        *dist = cur_dist;
        find_closer = true;
      }
    }

    if (!find_closer) {
      break;
    }
  }

  return;
}

int HnswSparseAlgorithm::add_neighbors(node_id_t id, level_t level,
                                       TopkHeap &topk_heap,
                                       HnswSparseContext *ctx,
                                       StagedGraphWrites *staged) {
  if (ailego_unlikely(topk_heap.size() == 0)) return 0;

  HnswSparseDistCalculator &dc = ctx->dist_calculator();
  const int status = update_neighbors(dc, id, level, topk_heap, staged);
  if (status != 0) return status;

  for (size_t i = 0; i < topk_heap.size(); ++i) {
    const int ret = reverse_update_neighbors(dc, topk_heap[i].first, level, id,
                                             topk_heap[i].second,
                                             ctx->update_heap(), staged);
    if (ret != 0) return ret;
  }
  return 0;
}

void HnswSparseAlgorithm::search_neighbors(level_t level,
                                           node_id_t *entry_point, dist_t *dist,
                                           TopkHeap &topk,
                                           HnswSparseContext *ctx) const {
  const auto &entity = ctx->get_entity();
  HnswSparseDistCalculator &dc = ctx->dist_calculator();
  VisitFilter &visit = ctx->visit_filter();
  CandidateHeap &candidates = ctx->candidates();
  std::function<bool(node_id_t)> filter = [](node_id_t) { return false; };
  if (ctx->filter().is_valid()) {
    filter = [&](node_id_t id) { return ctx->filter()(entity.get_key(id)); };
  }

  candidates.clear();
  visit.clear();
  visit.set_visited(*entry_point);
  if (!filter(*entry_point)) {
    topk.emplace(*entry_point, *dist);
  }

  candidates.emplace(*entry_point, *dist);
  std::vector<node_id_t> neighbor_ids;
  std::vector<IndexStorage::MemoryBlock> neighbor_block_vecs;
  const bool use_resident = entity.supports_resident_sparse_reads();
  std::optional<ResidentReadScope> read_scope;
  if (use_resident) read_scope.emplace();
  std::vector<dist_t> resident_distances;
  while (!candidates.empty() && !ctx->reach_scan_limit()) {
    neighbor_block_vecs.clear();
    auto top = candidates.begin();
    node_id_t main_node = top->first;
    dist_t main_dist = top->second;

    if (topk.full() && main_dist > topk[0].second) {
      break;
    }

    candidates.pop();
    const Neighbors neighbors = entity.get_neighbors(level, main_node);
    ailego_prefetch(neighbors.data);
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_neighbors())++;
    }

    neighbor_ids.resize(neighbors.size());
    uint32_t size = 0;
    for (uint32_t i = 0; i < neighbors.size(); ++i) {
      node_id_t node = neighbors[i];
      if (visit.visited(node)) {
        if (ailego_unlikely(ctx->debugging())) {
          (*ctx->mutable_stats_visit_dup_cnt())++;
        }
        continue;
      }
      visit.set_visited(node);
      neighbor_ids[size++] = node;
    }
    if (size == 0) {
      continue;
    }

    bool resident = false;
    int ret = 0;
    if (use_resident) {
      resident_distances.resize(size);
      const int status = entity.read_resident_sparse_vectors(
          neighbor_ids.data(), size, *read_scope);
      if (status != 0 && status != IndexError_NotImplemented) {
        dc.set_error();
        return;
      }
      resident = status == 0;
      if (resident) {
        for (uint32_t i = 0; i < size; ++i)
          resident_distances[i] = dc.dist_payload(read_scope->data(i));
        read_scope->reset();
      }
    }
    if (!resident) {
      ret = entity.get_vector_metas(neighbor_ids.data(), size,
                                    neighbor_block_vecs);
    }
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_vector())++;
    }
    if (ailego_unlikely(ret != 0)) {
      dc.set_error();
      return;
    }

    static constexpr node_id_t PREFETCH_STEP = 2;

    for (uint32_t i = 0; i < (resident ? 0U : std::min(PREFETCH_STEP, size));
         ++i) {
      ailego_prefetch(neighbor_block_vecs[i].data());
    }
    for (uint32_t i = 0; i < size; ++i) {
      node_id_t node = neighbor_ids[i];
      node_id_t prefetch_id = i + PREFETCH_STEP;
      if (!resident && prefetch_id < size) {
        ailego_prefetch(neighbor_block_vecs[prefetch_id].data());
      }

      dist_t cur_dist = (resident ? resident_distances[i]
                                  : dc.dist(neighbor_block_vecs[i].data()));
      if ((!topk.full()) || cur_dist < topk[0].second) {
        candidates.emplace(node, cur_dist);
        // update entry_point for next level scan
        if (cur_dist < *dist) {
          *entry_point = node;
          *dist = cur_dist;
        }
        if (!filter(node)) {
          topk.emplace(node, cur_dist);
        }
      }  // end if
    }  // end for
  }  // while

  return;
}

void HnswSparseAlgorithm::expand_neighbors_by_group(
    TopkHeap &topk, HnswSparseContext *ctx) const {
  if (!ctx->group_by().is_valid()) {
    return;
  }

  const auto &entity = ctx->get_entity();
  std::function<std::string(node_id_t)> group_by = [&](node_id_t id) {
    return ctx->group_by()(entity.get_key(id));
  };

  // devide into groups
  auto &group_topk_heaps = ctx->group_topk_heaps();
  for (uint32_t i = 0; i < topk.size(); ++i) {
    node_id_t id = topk[i].first;
    auto score = topk[i].second;

    std::string group_id = group_by(id);

    auto &topk_heap = group_topk_heaps[group_id];
    if (topk_heap.empty()) {
      topk_heap.limit(ctx->group_topk());
    }
    topk_heap.emplace(id, score);
  }

  // stage 2, expand to reach group num as possible
  if (group_topk_heaps.size() < ctx->group_num()) {
    VisitFilter &visit = ctx->visit_filter();
    CandidateHeap &candidates = ctx->candidates();
    HnswSparseDistCalculator &dc = ctx->dist_calculator();

    std::function<bool(node_id_t)> filter = [](node_id_t) { return false; };
    if (ctx->filter().is_valid()) {
      filter = [&](node_id_t id) { return ctx->filter()(entity.get_key(id)); };
    }

    // refill to get enough groups
    candidates.clear();
    visit.clear();
    for (uint32_t i = 0; i < topk.size(); ++i) {
      node_id_t id = topk[i].first;
      float score = topk[i].second;

      visit.set_visited(id);
      candidates.emplace(id, score);
    }

    std::vector<node_id_t> neighbor_ids;
    std::vector<IndexStorage::MemoryBlock> neighbor_block_vecs;
    // do expand
    while (!candidates.empty() && !ctx->reach_scan_limit()) {
      neighbor_block_vecs.clear();
      auto top = candidates.begin();
      node_id_t main_node = top->first;

      candidates.pop();
      const Neighbors neighbors = entity.get_neighbors(0, main_node);
      if (ailego_unlikely(ctx->debugging())) {
        (*ctx->mutable_stats_get_neighbors())++;
      }

      neighbor_ids.resize(neighbors.size());
      uint32_t size = 0;
      for (uint32_t i = 0; i < neighbors.size(); ++i) {
        node_id_t node = neighbors[i];
        if (visit.visited(node)) {
          if (ailego_unlikely(ctx->debugging())) {
            (*ctx->mutable_stats_visit_dup_cnt())++;
          }
          continue;
        }
        visit.set_visited(node);
        neighbor_ids[size++] = node;
      }
      if (size == 0) {
        continue;
      }

      int ret = entity.get_vector_metas(neighbor_ids.data(), size,
                                        neighbor_block_vecs);
      if (ailego_unlikely(ctx->debugging())) {
        (*ctx->mutable_stats_get_vector())++;
      }
      CheckGraphStorage(ret);

      static constexpr node_id_t PREFETCH_STEP = 2;
      for (uint32_t i = 0; i < size; ++i) {
        node_id_t node = neighbor_ids[i];
        node_id_t prefetch_id = i + PREFETCH_STEP;
        if (prefetch_id < size) {
          ailego_prefetch(neighbor_block_vecs[prefetch_id].data());
        }
        dist_t cur_dist = dc.dist(neighbor_block_vecs[i].data());

        if (!filter(node)) {
          std::string group_id = group_by(node);

          auto &topk_heap = group_topk_heaps[group_id];
          if (topk_heap.empty()) {
            topk_heap.limit(ctx->group_topk());
          }
          topk_heap.emplace(node, cur_dist);

          if (group_topk_heaps.size() >= ctx->group_num()) {
            break;
          }
        }

        candidates.emplace(node, cur_dist);
      }  // end for
    }  // end while
  }  // end if
}

int HnswSparseAlgorithm::update_neighbors(HnswSparseDistCalculator &dc,
                                          node_id_t id, level_t level,
                                          TopkHeap &topk_heap,
                                          StagedGraphWrites *staged) {
  topk_heap.sort();

  uint32_t max_neighbor_cnt = entity_.neighbor_cnt(level);
  if (topk_heap.size() <= static_cast<size_t>(entity_.prune_cnt())) {
    if (topk_heap.size() <= static_cast<size_t>(max_neighbor_cnt)) {
      return write_neighbors(level, id, topk_heap, staged);
    }
  }

  IndexStorage::MemoryBlock candidate_block;
  IndexStorage::MemoryBlock selected_block;
  SparsePruneVectors vectors;
  const int status = vectors.load(entity_, topk_heap);
  if (status != 0 && status != IndexError_NotImplemented) {
    return status;
  }
  const bool resident = vectors.resident();
  uint32_t cur_size = 0;
  for (size_t i = 0; i < topk_heap.size(); ++i) {
    node_id_t cur_node = topk_heap[i].first;
    dist_t cur_node_dist = topk_heap[i].second;
    bool good = true;
    candidate_block.reset();
    selected_block.reset();
    if (!resident && cur_size != 0 &&
        !dc.read_sparse_data(cur_node, candidate_block))
      return IndexError_ReadData;
    for (uint32_t j = 0; j < cur_size; ++j) {
      selected_block.reset();
      if (!resident && !dc.read_sparse_data(topk_heap[j].first, selected_block))
        return IndexError_ReadData;
      dist_t tmp_dist = dc.dist_loaded(
          resident ? vectors.candidate(i) : candidate_block.data(),
          resident ? vectors.selected(j) : selected_block.data());
      if (tmp_dist <= cur_node_dist) {
        good = false;
        break;
      }
    }

    if (good) {
      vectors.select(i, cur_size);
      topk_heap.mutable_at(cur_size).first = cur_node;
      topk_heap.mutable_at(cur_size).second = cur_node_dist;
      cur_size++;
      if (cur_size >= max_neighbor_cnt) {
        break;
      }
    }
  }

  // when after-prune neighbor count is too seldom,
  // we use this strategy to make-up enough edges
  // not only just make-up out-degrees
  // we also make-up enough in-degrees
  uint32_t min_neighbors = entity_.min_neighbor_cnt();
  for (size_t k = cur_size; cur_size < min_neighbors && k < topk_heap.size();
       ++k) {
    bool exist = false;
    for (size_t j = 0; j < cur_size; ++j) {
      if (topk_heap[j].first == topk_heap[k].first) {
        exist = true;
        break;
      }
    }
    if (!exist) {
      topk_heap.mutable_at(cur_size).first = topk_heap[k].first;
      topk_heap.mutable_at(cur_size).second = topk_heap[k].second;
      cur_size++;
    }
  }

  // Release snapshots before graph writes can need another allocation.
  candidate_block.reset();
  selected_block.reset();
  vectors.reset();
  topk_heap.truncate(cur_size);
  return write_neighbors(level, id, topk_heap, staged);
}

int HnswSparseAlgorithm::write_neighbors(level_t level, node_id_t id,
                                         const TopkHeap &heap,
                                         StagedGraphWrites *staged) {
  if (!staged) return entity_.update_neighbors(level, id, heap.container());
  return static_cast<HnswSparseStreamerEntity &>(entity_).stage_neighbors(
      level, id, heap.container(), staged);
}

int HnswSparseAlgorithm::reverse_update_neighbors(HnswSparseDistCalculator &dc,
                                                  node_id_t id, level_t level,
                                                  node_id_t link_id,
                                                  dist_t dist,
                                                  TopkHeap &update_heap,
                                                  StagedGraphWrites *staged) {
  const size_t max_neighbor_cnt = entity_.neighbor_cnt(level);

  uint32_t lock_idx = id & kLockMask;
  std::lock_guard<std::mutex> node_lock(lock_pool_[lock_idx]);
  const Neighbors neighbors = entity_.get_neighbors(level, id);
  if (!neighbors.data) return IndexError_ReadData;
  size_t size = neighbors.size();
  ailego_assert_with(size <= max_neighbor_cnt, "invalid neighbor size");
  for (size_t i = 0; i < size; ++i) {
    if (neighbors[i] == link_id) return 0;
  }
  if (size < max_neighbor_cnt) {
    if (!staged) return entity_.add_neighbor(level, id, size, link_id);
    return static_cast<HnswSparseStreamerEntity &>(entity_).stage_neighbor(
        level, id, size, link_id, staged);
  }

  update_heap.clear();
  update_heap.emplace(link_id, dist);

  SparsePruneVectors vectors;
  bool resident_distances = false;
  if (size < ResidentReadScope::kMaxReads &&
      entity_.supports_resident_sparse_reads()) {
    std::array<node_id_t, ResidentReadScope::kMaxReads> ids;
    std::array<dist_t, ResidentReadScope::kMaxReads> distances;
    ids[0] = id;
    for (size_t i = 0; i < size; ++i) ids[i + 1] = neighbors[i];
    const int ret = vectors.load(entity_, ids.data(), size + 1);
    if (ret != 0 && ret != IndexError_NotImplemented) {
      return ret;
    }
    resident_distances = vectors.resident();
    if (resident_distances) {
      for (size_t i = 0; i < size; ++i)
        distances[i] =
            dc.dist_loaded(vectors.candidate(0), vectors.candidate(i + 1));
      // The heap may allocate. Retain only IDs and scores before inserting.
      vectors.reset();
      for (size_t i = 0; i < size; ++i)
        update_heap.emplace(neighbors[i], distances[i]);
    }
  }
  if (!resident_distances) {
    IndexStorage::MemoryBlock center_block;
    IndexStorage::MemoryBlock neighbor_block;
    if (size != 0 && !dc.read_sparse_data(id, center_block))
      return IndexError_ReadData;
    for (size_t i = 0; i < size; ++i) {
      node_id_t node = neighbors[i];
      neighbor_block.reset();
      if (!dc.read_sparse_data(node, neighbor_block))
        return IndexError_ReadData;
      dist_t cur_dist =
          dc.dist_loaded(center_block.data(), neighbor_block.data());
      update_heap.emplace(node, cur_dist);
    }
  }

  //! TODO: optimize prune
  //! prune edges
  update_heap.sort();
  IndexStorage::MemoryBlock candidate_block;
  IndexStorage::MemoryBlock selected_block;
  const int status = vectors.load(entity_, update_heap);
  if (status != 0 && status != IndexError_NotImplemented) {
    return status;
  }
  const bool resident = vectors.resident();
  size_t cur_size = 0;
  for (size_t i = 0; i < update_heap.size(); ++i) {
    node_id_t cur_node = update_heap[i].first;
    dist_t cur_node_dist = update_heap[i].second;
    bool good = true;
    candidate_block.reset();
    selected_block.reset();
    if (!resident && cur_size != 0 &&
        !dc.read_sparse_data(cur_node, candidate_block))
      return IndexError_ReadData;
    for (size_t j = 0; j < cur_size; ++j) {
      selected_block.reset();
      if (!resident &&
          !dc.read_sparse_data(update_heap[j].first, selected_block))
        return IndexError_ReadData;
      dist_t tmp_dist = dc.dist_loaded(
          resident ? vectors.candidate(i) : candidate_block.data(),
          resident ? vectors.selected(j) : selected_block.data());
      if (tmp_dist <= cur_node_dist) {
        good = false;
        break;
      }
    }

    if (good) {
      vectors.select(i, cur_size);
      update_heap.mutable_at(cur_size).first = cur_node;
      update_heap.mutable_at(cur_size).second = cur_node_dist;
      cur_size++;
      if (cur_size >= max_neighbor_cnt) {
        break;
      }
    }
  }

  candidate_block.reset();
  selected_block.reset();
  vectors.reset();
  update_heap.truncate(cur_size);
  const int ret = write_neighbors(level, id, update_heap, staged);
  update_heap.clear();
  return ret;
}

}  // namespace core
}  // namespace zvec
