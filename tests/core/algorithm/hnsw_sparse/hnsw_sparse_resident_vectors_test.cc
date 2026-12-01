// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <gtest/gtest.h>
#include "utility/resident_read_scope.h"
#include "utility/sparse_utility.h"
#include "hnsw_sparse_streamer_entity.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core {
namespace {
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
    entity = std::make_unique<HnswSparseStreamerEntity>(stats);
    entity->set_vector_size(0);
    entity->set_sparse_meta_size(HnswSparseEntity::kSparseMetaSize);
    entity->set_sparse_unit_size(sizeof(float));
    entity->set_l0_neighbor_cnt(4);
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
  std::unique_ptr<HnswSparseStreamerEntity> entity;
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
