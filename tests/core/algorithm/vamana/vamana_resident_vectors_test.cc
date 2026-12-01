// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <gtest/gtest.h>
#include "utility/resident_read_scope.h"
#include "vamana_context.h"
#include "vamana_streamer_entity.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core {
namespace {
class VamanaResidentVectorsTest : public testing::Test {
 protected:
  void configure() {
    entity = std::make_unique<VamanaBufferPoolStreamerEntity>(stats);
    entity->set_vector_size(bytes);
    entity->set_max_degree(4);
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
  std::unique_ptr<VamanaBufferPoolStreamerEntity> entity;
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
    for (uint32_t size = 0; size < 4; ++size) {
      entity->add_neighbor(id, size, (id + size + 1) % 32);
      const auto row = entity->get_neighbors(id);
      ASSERT_EQ(size + 1, row.size());
      for (uint32_t i = 0; i <= size; ++i) EXPECT_EQ((id + i + 1) % 32, row[i]);
    }
    entity->add_neighbor(id, 4, 99);
    EXPECT_EQ(4U, entity->get_neighbors(id).size());
    IndexStorage::MemoryBlock vector;
    ASSERT_EQ(0, entity->get_vector(id, vector));
    const std::string expected(bytes, static_cast<char>(id + 3));
    EXPECT_EQ(0, std::memcmp(expected.data(), vector.data(), bytes));
  }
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
