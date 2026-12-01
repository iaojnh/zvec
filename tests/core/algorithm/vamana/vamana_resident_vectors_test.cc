// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstring>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include "utility/resident_read_scope.h"
#include "vamana_algorithm.h"
#include "vamana_context.h"
#include "vamana_streamer_entity.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core {
namespace {
class BudgetedAppendEntity : public VamanaBufferPoolStreamerEntity {
 public:
  using VamanaBufferPoolStreamerEntity::VamanaBufferPoolStreamerEntity;
  int add_neighbor(node_id_t id, uint32_t size, node_id_t neighbor) override {
    if (!limit_append) {
      return VamanaBufferPoolStreamerEntity::add_neighbor(id, size, neighbor);
    }
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const auto stats = pool.stats();
    const size_t reserve = pool.capacity() - stats.metadata_used -
                           stats.external_used - ailego::kVectorPageSize;
    if (!pool.try_charge_workspace(reserve)) return IndexError_NoMemory;
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(reserve); });
    ++limited_appends;
    return VamanaBufferPoolStreamerEntity::add_neighbor(id, size, neighbor);
  }
  bool limit_append{false};
  size_t limited_appends{0};
};

class VamanaResidentVectorsTest : public testing::Test {
 protected:
  void configure() {
    entity = std::make_unique<BudgetedAppendEntity>(stats);
    entity->set_vector_size(bytes);
    entity->set_max_degree(5);
    entity->set_use_key_info_map(false);
    ASSERT_EQ(0, entity->init(1024));
  }
  void SetUp() override {
    ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(64UL << 20));
    ailego::File::Delete(path);
    storage = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_TRUE(storage);
    ASSERT_EQ(0, storage->init(ailego::Params{}));
    ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{true, false}));
    configure();
    ASSERT_EQ(0, entity->open(storage, 0, false));
    // Build contexts clone before subsequent node publication. Their copied
    // doc_count must not exclude newly synchronized chunk records.
    old_clone = entity->clone();
    for (node_id_t i = 0; i < 32; ++i) {
      std::string record(bytes, static_cast<char>(i + 3));
      node_id_t id;
      ASSERT_EQ(0, entity->add_vector(i, record.data(), &id));
      ASSERT_EQ(i, id);
    }
    entity->update_entry_point(0);
  }
  void TearDown() override {
    old_clone.reset();
    if (entity) entity->close();
    entity.reset();
    if (storage) storage->close();
    storage.reset();
    ailego::File::Delete(path);
  }
  static constexpr size_t bytes = 768 * sizeof(float) + sizeof(float);
  const std::string path = "vamana_resident_vectors.index";
  IndexStreamer::Stats stats;
  IndexStorage::Pointer storage;
  std::unique_ptr<BudgetedAppendEntity> entity;
  VamanaEntity::Pointer old_clone;
};

TEST_F(VamanaResidentVectorsTest, RetainsCompleteRecordsAcrossPagesAndGrowth) {
  const node_id_t ids[] = {0, 5, 5, 31};
  ResidentReadScope scope;
  const auto &reader = static_cast<const VamanaStreamerEntity &>(*old_clone);
  ASSERT_TRUE(reader.try_read_resident_vectors(ids, 4, scope));
  EXPECT_GT(scope.pinned_count, 0U);
  for (size_t i = 0; i < 4; ++i) {
    const std::string expected(bytes, static_cast<char>(ids[i] + 3));
    EXPECT_EQ(0, std::memcmp(expected.data(), scope.data(i), bytes));
  }
  // The last float is encoded record metadata and must not be truncated.
  scope.reset();
  EXPECT_EQ(0U, scope.pinned_count);
  EXPECT_FALSE(reader.try_read_resident_vectors(
      ids, ResidentReadScope::kMaxReads + 1, scope));
  EXPECT_EQ(0U, scope.pinned_count);
  {
    auto &memory = ailego::MemoryLimitPool::get_instance();
    ailego::MemoryReservation pressure;
    pressure.add(memory.available());
    const auto used = memory.used();
    ASSERT_TRUE(reader.try_read_resident_vectors(ids, 4, scope));
    EXPECT_EQ(used, memory.used());
    scope.reset();
  }
  entity->add_neighbor(0, 0, 1);
}

TEST_F(VamanaResidentVectorsTest, BuildWorkspaceIsOptionalAndBudgeted) {
  auto metric = IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_TRUE(metric);
  ASSERT_EQ(0, metric->init(IndexMeta(IndexMeta::DataType::DT_FP32, 768),
                            ailego::Params{}));
  VamanaContext context(768, metric, old_clone);
  ResidentReadScope scope;
  context.prepare_vector_read_workspace();
  context.bind_vector_read_workspace(scope);
  EXPECT_EQ(ResidentReadScope::kCrossPageBytes, scope.copy_capacity());
  context.set_immutable_vector_reads(true);
  {
    auto &memory = ailego::MemoryLimitPool::get_instance();
    ailego::MemoryReservation pressure;
    pressure.add(memory.available());
    EXPECT_NO_THROW(context.prepare_vector_read_workspace());
    context.bind_vector_read_workspace(scope);
    EXPECT_EQ(ResidentReadScope::kCrossPageBytes, scope.copy_capacity());
  }
  const auto before = ailego::MemoryLimitPool::get_instance().used();
  context.prepare_vector_read_workspace();
  context.bind_vector_read_workspace(scope);
  EXPECT_GT(scope.copy_capacity(), ResidentReadScope::kCrossPageBytes);
  EXPECT_GT(ailego::MemoryLimitPool::get_instance().used(), before);
  std::array<node_id_t, 32> ids;
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = i;
  const auto &reader = static_cast<const VamanaStreamerEntity &>(*old_clone);
  ASSERT_TRUE(reader.try_read_resident_vectors(ids.data(), ids.size(), scope));
  for (size_t i = 0; i < ids.size(); ++i) {
    const std::string expected(bytes, static_cast<char>(i + 3));
    EXPECT_EQ(0, std::memcmp(expected.data(), scope.data(i), bytes));
  }
}

TEST_F(VamanaResidentVectorsTest, AppendingEdgesPreservesRowsAndVectors) {
  for (node_id_t id = 0; id < 32; ++id) {
    for (uint32_t size = 0; size < entity->max_degree(); ++size) {
      entity->add_neighbor(id, size, (id + size + 1) % 32);
      const auto row = entity->get_neighbors(id);
      ASSERT_EQ(size + 1, row.size());
      for (uint32_t i = 0; i <= size; ++i) EXPECT_EQ((id + i + 1) % 32, row[i]);
    }
    EXPECT_EQ(IndexError_InvalidArgument,
              entity->add_neighbor(id, entity->max_degree(), 99));
    EXPECT_EQ(entity->max_degree(), entity->get_neighbors(id).size());
    IndexStorage::MemoryBlock vector;
    ASSERT_EQ(0, entity->get_vector(id, vector));
    const std::string expected(bytes, static_cast<char>(id + 3));
    EXPECT_EQ(0, std::memcmp(expected.data(), vector.data(), bytes));
  }
}

TEST_F(VamanaResidentVectorsTest, ReverseAppendCrossesPageWithOnePageBudget) {
  auto chunk = storage->get(
      ChunkBroker::make_segment_id(ChunkBroker::CHUNK_TYPE_NODE, 0));
  ASSERT_NE(nullptr, chunk);
  const size_t page = ailego::kVectorPageSize;
  uint32_t slot = 0;
  node_id_t center = kInvalidNodeId;
  std::array<float, bytes / sizeof(float)> row;
  row.fill(1.0f);
  for (node_id_t id = 32; id < 1024 && center == kInvalidNodeId; ++id) {
    const size_t count =
        chunk->data_offset() + id * entity->node_size() + bytes + sizeof(key_t);
    for (uint32_t i = 0; i < entity->max_degree(); ++i) {
      if (count / page !=
          (count + sizeof(NeighborsHeader) + i * sizeof(node_id_t)) / page) {
        center = id;
        slot = i;
        break;
      }
    }
    node_id_t added;
    ASSERT_EQ(0, entity->add_vector(id, row.data(), &added));
    ASSERT_EQ(id, added);
  }
  ASSERT_NE(kInvalidNodeId, center);
  row.fill(2.0f);
  node_id_t id;
  ASSERT_EQ(0, entity->add_vector(center + 1, row.data(), &id));
  ASSERT_EQ(center + 1, id);
  ASSERT_EQ(0, entity->update_neighbors(
                   center, std::vector<std::pair<node_id_t, dist_t>>(
                               slot, {center, 0.0f})));
  entity->update_entry_point(center);

  auto metric = IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, metric);
  ASSERT_EQ(0, metric->init(IndexMeta(IndexMeta::DataType::DT_FP32, 768),
                            ailego::Params{}));
  VamanaContext ctx(768, metric, entity->clone());
  ASSERT_EQ(0, ctx.init(VamanaContext::kStreamerContext));
  VamanaAlgorithm<VamanaBufferPoolStreamerEntity> algorithm(*entity);
  entity->limit_append = true;
  ASSERT_EQ(0, algorithm.add_node(id, &ctx));
  ASSERT_EQ(1u, entity->limited_appends);
  auto neighbors = entity->get_neighbors(center);
  ASSERT_EQ(slot + 1, neighbors.size());
  EXPECT_EQ(id, neighbors[slot]);
  const auto *distances = entity->get_neighbor_dists(center);
  ASSERT_NE(nullptr, distances);
  EXPECT_FLOAT_EQ(768.0f, distances[slot]);
}

TEST_F(VamanaResidentVectorsTest, ColdMissReleasesPinsAndOwningReadWarmsIt) {
  ASSERT_EQ(0, entity->flush(0));
  old_clone.reset();
  ASSERT_EQ(0, entity->close());
  entity.reset();
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, IndexStorage::OpenOptions{false, true}));
  configure();
  ASSERT_EQ(0, entity->open(storage, 0, false));
  const node_id_t ids[] = {0, 31};
  ResidentReadScope scope;
  EXPECT_FALSE(entity->try_read_resident_vectors(ids, 2, scope));
  EXPECT_EQ(0U, scope.pinned_count);
  std::vector<BufferPoolMemoryBlock> blocks;
  ASSERT_EQ(0, entity->get_vector_typed(ids, 2, blocks));
  blocks.clear();
  ASSERT_TRUE(entity->try_read_resident_vectors(ids, 2, scope));
  const std::string expected(bytes, static_cast<char>(34));
  EXPECT_EQ(0, std::memcmp(expected.data(), scope.data(1), bytes));
}
}  // namespace
}  // namespace zvec::core
