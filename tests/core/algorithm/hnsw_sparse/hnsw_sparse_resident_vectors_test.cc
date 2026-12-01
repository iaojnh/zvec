// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include "utility/resident_read_scope.h"
#include "utility/sparse_utility.h"
#include "hnsw_sparse_algorithm.h"
#include "hnsw_sparse_streamer_entity.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core {
namespace {
class ToggleSparseStreamerEntity : public HnswSparseStreamerEntity {
 public:
  using HnswSparseStreamerEntity::HnswSparseStreamerEntity;
  using HnswSparseStreamerEntity::get_sparse_data_from_vector;
  bool supports_resident_sparse_reads() const override {
    return resident_reads &&
           HnswSparseStreamerEntity::supports_resident_sparse_reads();
  }
  int read_resident_sparse_vectors(const node_id_t *ids, uint32_t count,
                                   ResidentReadScope &scope) const override {
    ++resident_batches;
    if (force_miss) return IndexError_NotImplemented;
    return HnswSparseStreamerEntity::read_resident_sparse_vectors(ids, count,
                                                                  scope);
  }
  int get_sparse_data_from_vector(const void *vec,
                                  IndexStorage::MemoryBlock &block,
                                  int &sparse_length) const override {
    ++owning_payload_reads;
    return HnswSparseStreamerEntity::get_sparse_data_from_vector(
        vec, block, sparse_length);
  }
  int add_neighbor(level_t level, node_id_t id, uint32_t size,
                   node_id_t neighbor) override {
    if (!limit_append) {
      return HnswSparseStreamerEntity::add_neighbor(level, id, size, neighbor);
    }
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const auto stats = pool.stats();
    const size_t reserve = pool.capacity() - stats.metadata_used -
                           stats.external_used - ailego::kVectorPageSize;
    if (!pool.try_charge_workspace(reserve)) return IndexError_NoMemory;
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(reserve); });
    ++limited_appends;
    return HnswSparseStreamerEntity::add_neighbor(level, id, size, neighbor);
  }
  bool limit_append{false};
  size_t limited_appends{0};
  bool resident_reads{true};
  bool force_miss{false};
  mutable size_t owning_payload_reads{0};
  mutable size_t resident_batches{0};
};

class SparseResidentVectorsTest : public testing::Test {
 protected:
  std::string record(size_t count, float seed) {
    std::vector<uint32_t> indices(count);
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
      indices[i] = i * 3;
      values[i] = seed + float(i) / 1000;
    }
    std::string result;
    SparseUtility::TransSparseFormat(count, indices.data(), values.data(),
                                     sizeof(float), result);
    return result;
  }
  void configure() {
    entity = std::make_unique<ToggleSparseStreamerEntity>(stats);
    entity->set_vector_size(0);
    entity->set_sparse_meta_size(HnswSparseEntity::kSparseMetaSize);
    entity->set_sparse_unit_size(sizeof(float));
    entity->set_l0_neighbor_cnt(12);
    entity->set_upper_neighbor_cnt(4);
    entity->set_ef_construction(16);
    entity->set_scaling_factor(50);
    ASSERT_EQ(0, entity->init(0, 1024));
  }
  void SetUp() override {
    ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(64UL << 20));
    ailego::File::Delete(path);
    storage = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->init(ailego::Params{}));
    ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{true, false}));
    configure();
    ASSERT_EQ(0, entity->open(storage, false));
    old_clone = entity->clone();
    for (node_id_t i = 0; i < 32; ++i) {
      const size_t count = (i % 5 + 1) * 100;
      records.push_back(record(count, float(i)));
      node_id_t id;
      ASSERT_EQ(0, entity->add_vector(0, i, records.back(), count, &id));
      ASSERT_EQ(i, id);
    }
    entity->update_ep_and_level(0, 0);
  }
  void TearDown() override {
    old_clone.reset();
    if (entity) entity->close();
    entity.reset();
    if (storage) storage->close();
    storage.reset();
    ailego::File::Delete(path);
  }
  const std::string path = "sparse_resident_vectors.index";
  IndexStreamer::Stats stats;
  IndexStorage::Pointer storage;
  std::unique_ptr<ToggleSparseStreamerEntity> entity;
  HnswSparseEntity::Pointer old_clone;
  std::vector<std::string> records;
};

TEST_F(SparseResidentVectorsTest, ReadsVariableRecordsThroughAnOldClone) {
  const node_id_t ids[] = {0, 4, 4, 31};
  ResidentReadScope scope;
  ASSERT_EQ(0, old_clone->read_resident_sparse_vectors(ids, 4, scope));
  for (size_t i = 0; i < 4; ++i)
    EXPECT_EQ(0, std::memcmp(records[ids[i]].data(), scope.data(i),
                             records[ids[i]].size()));
  scope.reset();
  EXPECT_EQ(IndexError_NotImplemented,
            entity->read_resident_sparse_vectors(
                ids, ResidentReadScope::kMaxReads + 1, scope));
  EXPECT_EQ(0U, scope.pinned_count);
  {
    auto &memory = ailego::MemoryLimitPool::get_instance();
    ailego::MemoryReservation pressure;
    pressure.add(memory.available());
    const auto used = memory.used();
    ASSERT_EQ(0, old_clone->read_resident_sparse_vectors(ids, 4, scope));
    EXPECT_EQ(used, memory.used());
    scope.reset();
  }
}

TEST_F(SparseResidentVectorsTest, AppendingEdgesPreservesRowsAndPayloads) {
  for (node_id_t id = 0; id < 32; ++id) {
    for (uint32_t size = 0; size < 4; ++size) {
      entity->add_neighbor(0, id, size, (id + size + 1) % 32);
      const auto row = entity->get_neighbors(0, id);
      ASSERT_EQ(size + 1, row.size());
      for (uint32_t i = 0; i <= size; ++i) EXPECT_EQ((id + i + 1) % 32, row[i]);
    }
    IndexStorage::MemoryBlock payload;
    ASSERT_EQ(0, entity->get_sparse_data(id, payload));
    EXPECT_EQ(
        0, std::memcmp(records[id].data(), payload.data(), records[id].size()));
  }
}

TEST_F(SparseResidentVectorsTest, ReverseAppendCrossesPageWithOnePageBudget) {
  auto chunk = storage->get("HnswT3S0");
  ASSERT_NE(nullptr, chunk);
  const size_t page = ailego::kVectorPageSize;
  uint32_t slot = 0;
  node_id_t center = kInvalidNodeId;
  for (node_id_t id = 32; id < 1024 && center == kInvalidNodeId; ++id) {
    const size_t count = chunk->data_offset() + id * entity->node_size() +
                         sizeof(key_t) + entity->sparse_meta_size();
    for (uint32_t i = 0; i < entity->neighbor_cnt(0); ++i) {
      if (count / page !=
          (count + sizeof(NeighborsHeader) + i * sizeof(node_id_t)) / page) {
        center = id;
        slot = i;
        break;
      }
    }
    const auto row = record(1, 1.0f);
    node_id_t added;
    ASSERT_EQ(0, entity->add_vector(0, id, row, 1, &added));
    ASSERT_EQ(id, added);
  }
  ASSERT_NE(kInvalidNodeId, center);
  const auto row = record(1, 2.0f);
  node_id_t id;
  ASSERT_EQ(0, entity->add_vector(0, center + 1, row, 1, &id));
  ASSERT_EQ(center + 1, id);
  ASSERT_EQ(
      0, entity->update_neighbors(
             0, center,
             std::vector<std::pair<node_id_t, dist_t>>(slot, {center, 0.0f})));
  entity->update_ep_and_level(center, 0);

  auto metric = IndexFactory::CreateMetric("InnerProductSparse");
  ASSERT_NE(nullptr, metric);
  ASSERT_EQ(0, metric->init(IndexMeta(IndexMeta::MetaType::MT_SPARSE,
                                      IndexMeta::DataType::DT_FP32),
                            ailego::Params{}));
  HnswSparseAlgorithm algorithm(*entity);
  ASSERT_EQ(0, algorithm.init());
  HnswSparseContext ctx(metric, entity->clone());
  ctx.set_max_scan_num(10000);
  ASSERT_EQ(0, ctx.init(HnswSparseContext::kSparseBuilderContext));
  ctx.reset_query(row.data());
  entity->limit_append = true;
  ASSERT_EQ(0, algorithm.add_node(id, 0, &ctx));
  ASSERT_EQ(1u, entity->limited_appends);
  auto neighbors = entity->get_neighbors(0, center);
  ASSERT_EQ(slot + 1, neighbors.size());
  EXPECT_EQ(id, neighbors[slot]);
}

TEST_F(SparseResidentVectorsTest, PruningMatchesTheOwningFallback) {
  std::mt19937 random(20261201);
  std::uniform_real_distribution<float> weight(0.1f, 1.0f);
  for (node_id_t id = 0; id < 32; ++id) {
    std::array<uint32_t, 128> features;
    for (uint32_t i = 0; i < features.size(); ++i) features[i] = i;
    std::shuffle(features.begin(), features.end(), random);
    const size_t count = 8 + (id % 5) * 4;
    std::sort(features.begin(), features.begin() + count);
    std::vector<float> values(count);
    float norm = 0;
    for (float &value : values) {
      value = weight(random);
      norm += value * value;
    }
    for (float &value : values) value /= std::sqrt(norm);
    std::string payload;
    SparseUtility::TransSparseFormat(count, features.data(), values.data(),
                                     sizeof(float), payload);
    ASSERT_EQ(0, entity->add_vector_with_id(0, id, payload, count));
  }
  auto metric = IndexFactory::CreateMetric("InnerProductSparse");
  ASSERT_TRUE(metric);
  ASSERT_EQ(0, metric->init(IndexMeta(IndexMeta::MetaType::MT_SPARSE,
                                      IndexMeta::DataType::DT_FP32),
                            ailego::Params{}));
  entity->set_prune_cnt(0);
  HnswSparseEntity::Pointer ref(entity.get(), [](HnswSparseEntity *) {});
  std::vector<std::vector<node_id_t>> expected_graph;
  std::vector<uint32_t> expected_counts;
  size_t expected_reads = 0;
  // Compare owning reads, resident reuse and a failed resident attempt.
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    entity->resident_reads = mode != 0;
    entity->force_miss = mode == 2;
    entity->owning_payload_reads = 0;
    for (node_id_t id = 0; id < 32; ++id)
      ASSERT_EQ(0, entity->update_neighbors(0, id, {}));
    entity->update_ep_and_level(kInvalidNodeId, 0);
    HnswSparseAlgorithm algorithm(*entity);
    ASSERT_EQ(0, algorithm.init());
    HnswSparseContext context(metric, ref);
    context.set_max_scan_num(10000);
    ASSERT_EQ(0, context.init(HnswSparseContext::kSparseBuilderContext));
    std::vector<uint32_t> counts;
    for (node_id_t id = 0; id < 32; ++id) {
      IndexStorage::MemoryBlock query;
      ASSERT_EQ(0, entity->get_sparse_data(id, query));
      context.reset_query(query.data());
      ASSERT_EQ(0, algorithm.add_node(id, 0, &context));
      ASSERT_FALSE(context.error());
      counts.push_back(context.dist_calculator().compare_cnt());
    }
    std::vector<std::vector<node_id_t>> graph;
    for (node_id_t id = 0; id < 32; ++id) {
      const auto row = entity->get_neighbors(0, id);
      graph.emplace_back();
      for (uint32_t i = 0; i < row.size(); ++i) graph.back().push_back(row[i]);
    }
    if (mode == 0) {
      expected_graph = std::move(graph);
      expected_counts = std::move(counts);
      expected_reads = entity->owning_payload_reads;
    } else {
      EXPECT_EQ(expected_graph, graph);
      EXPECT_EQ(expected_counts, counts);
      EXPECT_GT(entity->resident_batches, 0U);
      if (mode == 1)
        EXPECT_LT(entity->owning_payload_reads, expected_reads);
      else
        EXPECT_EQ(expected_reads, entity->owning_payload_reads);
    }
  }
}

TEST_F(SparseResidentVectorsTest, ReplacedLocatorKeepsTheOldPayloadStable) {
  const node_id_t id = 0;
  ResidentReadScope old_view;
  ASSERT_EQ(0, entity->read_resident_sparse_vectors(&id, 1, old_view));
  const auto replacement = record(500, 91.0f);
  ASSERT_EQ(0, entity->add_vector_with_id(0, id, replacement, 500));
  ResidentReadScope new_view;
  ASSERT_EQ(0, entity->read_resident_sparse_vectors(&id, 1, new_view));
  EXPECT_EQ(
      0, std::memcmp(records[0].data(), old_view.data(0), records[0].size()));
  EXPECT_EQ(
      0, std::memcmp(replacement.data(), new_view.data(0), replacement.size()));
}

TEST_F(SparseResidentVectorsTest, OversizePayloadRollsBackToAnOwnedRead) {
  const auto large = record(16384, 7.0f);
  node_id_t id;
  ASSERT_EQ(0, entity->add_vector(0, 32, large, 16384, &id));
  const node_id_t ids[] = {0, id};
  ResidentReadScope scope;
  EXPECT_EQ(IndexError_NotImplemented,
            entity->read_resident_sparse_vectors(ids, 2, scope));
  EXPECT_EQ(0U, scope.pinned_count);
  IndexStorage::MemoryBlock owned;
  ASSERT_EQ(0, entity->get_sparse_data(id, owned));
  EXPECT_EQ(0, std::memcmp(large.data(), owned.data(), large.size()));
}

TEST_F(SparseResidentVectorsTest, ColdPayloadFallsBackAndCanBeRewarmed) {
  ASSERT_EQ(0, entity->flush(0));
  old_clone.reset();
  ASSERT_EQ(0, entity->close());
  entity.reset();
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{false, true}));
  configure();
  ASSERT_EQ(0, entity->open(storage, false));
  const node_id_t ids[] = {0, 31};
  ResidentReadScope scope;
  EXPECT_EQ(IndexError_NotImplemented,
            entity->read_resident_sparse_vectors(ids, 2, scope));
  EXPECT_EQ(0U, scope.pinned_count);
  for (auto id : ids) {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, entity->get_sparse_data(id, block));
  }
  ASSERT_EQ(0, entity->read_resident_sparse_vectors(ids, 2, scope));
  EXPECT_EQ(0,
            std::memcmp(records[31].data(), scope.data(1), records[31].size()));
}
}  // namespace
}  // namespace zvec::core
