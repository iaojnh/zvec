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

#include "hnsw_rabitq_streamer.h"
#include <array>
#include <memory>
#include <string>
#include <gtest/gtest.h>
#include <rabitqlib/utils/cpu_features.hpp>
#include "utility/resident_read_scope.h"
#include "zvec/ailego/container/params.h"
#include "zvec/ailego/utility/file_helper.h"
#include "zvec/core/framework/index_holder.h"
#include "zvec/core/framework/index_streamer.h"
#include "hnsw_rabitq_streamer.h"
#include "rabitq_converter.h"
#include "rabitq_reformer.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

using namespace std;
using namespace zvec::ailego;

namespace zvec {
namespace core {

constexpr size_t static dim = 128;

class HnswRabitqStreamerTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  static std::string dir_;
  static shared_ptr<IndexMeta> index_meta_ptr_;
};

std::string HnswRabitqStreamerTest::dir_("hnswRabitqStreamerTest");
shared_ptr<IndexMeta> HnswRabitqStreamerTest::index_meta_ptr_;

void HnswRabitqStreamerTest::SetUp() {
  if (!rabitqlib::cpu::has_avx512_core() && !rabitqlib::cpu::has_avx2() &&
      !rabitqlib::cpu::has_neon()) {
    GTEST_SKIP() << "CPU does not support AVX2/FMA, AVX512F/BW/DQ, or NEON";
  }

  index_meta_ptr_.reset(new (nothrow)
                            IndexMeta(IndexMeta::DataType::DT_FP32, dim));
  index_meta_ptr_->set_metric("SquaredEuclidean", 0, ailego::Params());
}

void HnswRabitqStreamerTest::TearDown() {
  ailego::FileHelper::RemovePath(dir_.c_str());
}

TEST_F(HnswRabitqStreamerTest, TestBudgetedProviderBatchFailure) {
  class FailingProvider final : public IndexProvider {
   public:
    using IndexProvider::get_vector;
    using IndexProvider::get_vectors;
    Iterator::Pointer create_iterator() override {
      return nullptr;
    }
    size_t count() const override {
      return 2;
    }
    size_t dimension() const override {
      return dim;
    }
    size_t element_size() const override {
      return dim * sizeof(float);
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DT_FP32;
    }
    const void *get_vector(uint64_t) const override {
      return nullptr;
    }
    const std::string &owner_class() const override {
      static const std::string name("FailingProvider");
      return name;
    }
    int get_vectors(const uint64_t *, uint32_t,
                    IndexProvider::VectorBlocks &) const override {
      used_budgeted_batch = true;
      if (throw_bad_alloc) throw std::bad_alloc();
      return status;
    }
    mutable bool used_budgeted_batch{false};
    int status{IndexError_NoMemory};
    bool throw_bad_alloc{false};
  };

  IndexStreamer::Stats stats;
  HnswRabitqStreamerEntity entity(stats);
  entity.set_use_key_info_map(false);
  auto metric = IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, metric);
  ASSERT_EQ(0, metric->init(*index_meta_ptr_, ailego::Params()));
  HnswRabitqAddDistCalculator calculator(&entity, metric, dim);
  auto provider = std::make_shared<FailingProvider>();
  calculator.set_provider(provider);
  node_id_t ids[] = {0, 1};
  IndexProvider::VectorBlocks blocks;
  EXPECT_EQ(IndexError_NoMemory, calculator.get_vectors(ids, 2, blocks));
  EXPECT_TRUE(provider->used_budgeted_batch);
  EXPECT_TRUE(calculator.error());
  EXPECT_EQ(IndexError_NoMemory, calculator.error_code());
  provider->status = IndexError_ReadData;
  EXPECT_EQ(IndexError_ReadData, calculator.get_vectors(ids, 2, blocks));
  EXPECT_EQ(IndexError_NoMemory, calculator.error_code());
  calculator.clear();
  EXPECT_FALSE(calculator.error());
  EXPECT_EQ(0, calculator.error_code());
  provider->throw_bad_alloc = true;
  EXPECT_EQ(IndexError_NoMemory, calculator.get_vectors(ids, 2, blocks));
  EXPECT_TRUE(calculator.error());
  EXPECT_EQ(IndexError_NoMemory, calculator.error_code());

  calculator.clear();
  provider->throw_bad_alloc = false;
  provider->used_budgeted_batch = false;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t old_capacity = pool.capacity();
  AILEGO_DEFER([&] { EXPECT_EQ(0, pool.init(old_capacity)); });
  ASSERT_EQ(0, pool.init(64UL << 20));
  ASSERT_EQ(0, pool.init(pool.queue_allocated() + 1));
  EXPECT_EQ(IndexError_NoMemory, calculator.get_vectors(ids, 2, blocks));
  EXPECT_FALSE(provider->used_budgeted_batch);
  EXPECT_TRUE(calculator.error());
  EXPECT_EQ(IndexError_NoMemory, calculator.error_code());
}

TEST_F(HnswRabitqStreamerTest, PruneBatchRefusalFallsBackAfterDiscovery) {
  class Graph final : public HnswRabitqStreamerEntity {
   public:
    using HnswRabitqStreamerEntity::HnswRabitqStreamerEntity;
    const Neighbors get_neighbors(level_t, node_id_t id) const override {
      const auto &row = edges[id];
      return Neighbors(row.size(), row.empty() ? &empty : row.data());
    }
    int add_vector_with_id(level_t, node_id_t, const void *) override {
      ++published;
      return 0;
    }
    int update_neighbors(
        level_t, node_id_t id,
        const std::vector<std::pair<node_id_t, ResultRecord>> &row) override {
      edges[id].clear();
      for (const auto &neighbor : row) edges[id].push_back(neighbor.first);
      return 0;
    }
    void add_neighbor(level_t, node_id_t id, uint32_t,
                      node_id_t neighbor) override {
      edges[id].push_back(neighbor);
    }
    void update_ep_and_level(node_id_t id, level_t level) override {
      HnswRabitqEntity::update_ep_and_level(id, level);
    }

    std::array<std::vector<node_id_t>, 3> edges{{{1}, {0}, {}}};
    size_t published{0};
    node_id_t empty{0};
  };

  class Provider final : public MultiPassIndexProvider<IndexMeta::DT_FP32> {
   public:
    explicit Provider(const Graph &graph)
        : MultiPassIndexProvider(dim), graph_(graph) {}
    using MultiPassIndexProvider::get_vector;
    int get_vector(uint64_t key,
                   IndexStorage::MemoryBlock &block) const override {
      if (graph_.published != 0) ++scalar_after_publish;
      return MultiPassIndexProvider::get_vector(key, block);
    }
    int get_vectors(const uint64_t *keys, uint32_t count,
                    IndexProvider::VectorBlocks &blocks) const override {
      if (refuse && graph_.published != 0) {
        ++refused_batches;
        return IndexError_NoMemory;
      }
      return IndexProvider::get_vectors(keys, count, blocks);
    }

    bool refuse{false};
    mutable size_t refused_batches{0};
    mutable size_t scalar_after_publish{0};

   private:
    const Graph &graph_;
  };

  auto metric = IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_NE(nullptr, metric);
  ASSERT_EQ(0, metric->init(*index_meta_ptr_, ailego::Params()));
  std::array<std::vector<node_id_t>, 3> expected;
  for (bool refuse : {false, true}) {
    IndexStreamer::Stats stats;
    auto graph = std::make_shared<Graph>(stats);
    graph->set_use_key_info_map(false);
    graph->set_l0_neighbor_cnt(2);
    graph->set_upper_neighbor_cnt(2);
    graph->set_ef_construction(8);
    graph->set_prune_cnt(1);
    graph->update_ep_and_level(0, 0);
    *graph->mutable_doc_cnt() = 3;
    auto provider = std::make_shared<Provider>(*graph);
    provider->refuse = refuse;
    NumericalVector<float> row(dim);
    for (node_id_t id = 0; id < 3; ++id) {
      std::fill(row.begin(), row.end(), 0.0f);
      row[id] = 1.0f;
      ASSERT_TRUE(provider->emplace(id, row));
    }
    HnswRabitqContext ctx(dim, metric, graph);
    ctx.set_min_scan_limit(64);
    ctx.set_max_scan_limit(64);
    ASSERT_EQ(0, ctx.init(HnswRabitqContext::kStreamerContext));
    ctx.set_provider(provider);
    ctx.reset_query(row.data());
    HnswRabitqAlgorithm algorithm(*graph);
    ASSERT_EQ(0, algorithm.add_node(2, true, 0, nullptr, &ctx));
    EXPECT_EQ(0, ctx.error_code());
    EXPECT_EQ(1u, graph->published);
    EXPECT_FALSE(graph->edges[2].empty());
    if (refuse) {
      EXPECT_GT(provider->refused_batches, 0u);
      EXPECT_GT(provider->scalar_after_publish, 0u);
      EXPECT_EQ(expected, graph->edges);
    } else {
      expected = graph->edges;
    }
  }
}

TEST_F(HnswRabitqStreamerTest, TestBuildRejectsFailedNeighborReads) {
  class NeighborReadEntity final : public HnswRabitqStreamerEntity {
   public:
    using HnswRabitqStreamerEntity::HnswRabitqStreamerEntity;
    const Neighbors get_neighbors(level_t, node_id_t) const override {
      return fail ? Neighbors() : Neighbors(0, &empty);
    }
    int add_vector_with_id(level_t, node_id_t, const void *) override {
      ++published;
      return 0;
    }
    int update_neighbors(
        level_t, node_id_t,
        const std::vector<std::pair<node_id_t, ResultRecord>> &) override {
      return 0;
    }
    void add_neighbor(level_t, node_id_t, uint32_t, node_id_t) override {}
    void update_ep_and_level(node_id_t ep, level_t level) override {
      HnswRabitqEntity::update_ep_and_level(ep, level);
    }
    bool fail{true};
    size_t published{0};
    node_id_t empty{0};
  };
  IndexStreamer::Stats stats;
  auto entity = std::make_shared<NeighborReadEntity>(stats);
  entity->set_use_key_info_map(false);
  entity->set_l0_neighbor_cnt(4);
  entity->set_upper_neighbor_cnt(2);
  entity->set_ef_construction(8);
  *entity->mutable_doc_cnt() = 2;
  auto metric = IndexFactory::CreateMetric("SquaredEuclidean");
  ASSERT_EQ(0, metric->init(*index_meta_ptr_, ailego::Params()));
  auto provider =
      std::make_shared<MultiPassIndexProvider<IndexMeta::DT_FP32>>(dim);
  NumericalVector<float> row(dim);
  std::fill(row.begin(), row.end(), 0.0f);
  ASSERT_TRUE(provider->emplace(0, row));
  ASSERT_TRUE(provider->emplace(1, row));
  HnswRabitqContext ctx(dim, metric, entity);
  ctx.set_min_scan_limit(64);
  ctx.set_max_scan_limit(64);
  ASSERT_EQ(0, ctx.init(HnswRabitqContext::kStreamerContext));
  ctx.set_provider(provider);
  HnswRabitqAlgorithm algorithm(*entity);
  // Exercise both the upper entry search and the base-layer search. A valid
  // empty list still has a header; a failed read has no data at all.
  for (level_t max_level : {0, 1}) {
    entity->update_ep_and_level(0, max_level);
    ctx.clear();
    ctx.reset_query(row.data());
    entity->fail = true;
    entity->published = 0;
    ASSERT_EQ(IndexError_ReadData,
              algorithm.add_node(1, true, 0, nullptr, &ctx));
    EXPECT_EQ(IndexError_ReadData, ctx.error_code());
    EXPECT_EQ(0u, entity->published);
    ctx.clear();
    ctx.reset_query(row.data());
    entity->fail = false;
    ASSERT_EQ(0, algorithm.add_node(1, true, 0, nullptr, &ctx));
    EXPECT_EQ(0, ctx.error_code());
    EXPECT_EQ(1u, entity->published);
  }
}

TEST_F(HnswRabitqStreamerTest, TestFirstUpperNeighbor) {
  IndexStreamer::Stats stats;
  HnswRabitqStreamerEntity entity(stats);
  entity.set_scaling_factor(5);
  entity.set_l0_neighbor_cnt(16);
  entity.set_upper_neighbor_cnt(8);
  entity.set_ex_bits(6);
  entity.update_rabitq_params_and_vector_size(dim);
  ASSERT_EQ(0, entity.init(100));

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params()));
  ASSERT_EQ(0, storage->open(dir_ + "/TestFirstUpperNeighbor", true));
  ASSERT_EQ(0, entity.open(storage, 0, false));

  std::string vector(entity.vector_size(), '\0');
  node_id_t id = kInvalidNodeId;
  ASSERT_EQ(0, entity.add_vector(1, 0, vector.data(), &id));
  ASSERT_EQ(0U, id);
  ASSERT_EQ(0, entity.close());
}

TEST_F(HnswRabitqStreamerTest, ResidentVectorViewsReleasePinsAndKeepOrder) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(64UL * 1024 * 1024));
  const auto initial_pages = pool.stats().page_used;
  for (const char *backend : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(backend);
    auto storage = IndexFactory::CreateStorage(backend);
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(ailego::Params()));
    ASSERT_EQ(0, storage->open(dir_ + "/Views" + backend, true));
    IndexStreamer::Stats stats;
    auto entity = std::make_shared<HnswRabitqStreamerEntity>(stats);
    entity->set_scaling_factor(5);
    entity->set_l0_neighbor_cnt(16);
    entity->set_upper_neighbor_cnt(8);
    entity->set_ex_bits(6);
    entity->set_chunk_size(16 * 1024);
    entity->update_rabitq_params_and_vector_size(768);
    ASSERT_EQ(0, entity->init(300));
    ASSERT_EQ(0, entity->open(storage, 8UL * 1024 * 1024, false));
    std::vector<char> bytes(entity->vector_size());
    for (node_id_t id = 0; id < 300; ++id) {
      std::fill(bytes.begin(), bytes.end(), static_cast<char>(id % 127));
      node_id_t inserted = kInvalidNodeId;
      ASSERT_EQ(0, entity->add_vector(0, id + 1000, bytes.data(), &inserted));
      ASSERT_EQ(id, inserted);
    }
    entity->update_ep_and_level(0, 0);
    auto clone = entity->clone();
    ASSERT_NE(nullptr, clone);
    EXPECT_FALSE(clone->supports_vector_views());
    ResidentReadScope scope;
    const node_id_t ids[] = {299, 0, 42, 299, 128, 3};
    EXPECT_FALSE(clone->try_get_vector_views(ids, 6, scope));
    EXPECT_EQ(0U, scope.pinned_count);
    EXPECT_FALSE(scope.owner);
    // Writable BufferStorage must return a stable scalar copy for an ID that
    // can be overwritten while a query is comparing its stored code.
    if (std::string(backend) == "BufferStorage") {
      IndexStorage::MemoryBlock snapshot;
      ASSERT_EQ(0, clone->get_vector(42, snapshot));
      std::fill(bytes.begin(), bytes.end(), 123);
      ASSERT_EQ(0, entity->add_vector_with_id(0, 42, bytes.data()));
      for (size_t i = 0; i < bytes.size(); ++i) {
        ASSERT_EQ(42, static_cast<const char *>(snapshot.data())[i]);
      }
      std::fill(bytes.begin(), bytes.end(), 42);
      ASSERT_EQ(0, entity->add_vector_with_id(0, 42, bytes.data()));
    }
    clone.reset();
    ASSERT_EQ(0, entity->close());
    entity.reset();
    ASSERT_EQ(0, storage->close());
    storage.reset();
    EXPECT_EQ(initial_pages, pool.stats().page_used);
    if (std::string(backend) == "BufferStorage") {
      ASSERT_EQ(0, scope.pinned_count);
      storage = IndexFactory::CreateStorage(backend);
      ASSERT_EQ(0, storage->init(ailego::Params()));
      ASSERT_EQ(0, storage->open(dir_ + "/Views" + backend, false));
      entity = std::make_shared<HnswRabitqStreamerEntity>(stats);
      entity->set_scaling_factor(5);
      entity->set_l0_neighbor_cnt(16);
      entity->set_upper_neighbor_cnt(8);
      entity->set_ex_bits(6);
      entity->set_chunk_size(16 * 1024);
      entity->update_rabitq_params_and_vector_size(768);
      ASSERT_EQ(0, entity->init(300));
      ASSERT_EQ(0, entity->open(storage, 8UL * 1024 * 1024, false));
      ASSERT_TRUE(entity->supports_vector_views());
      // Node pages are cold after reopening. Refusal leaves no pins, and
      // the original scalar reads can bring the requested pages into the pool.
      EXPECT_FALSE(entity->try_get_vector_views(ids, 6, scope));
      EXPECT_EQ(0U, scope.pinned_count);
      EXPECT_FALSE(scope.owner);
      for (auto id : ids) ASSERT_NE(nullptr, entity->get_vector(id));
      ASSERT_TRUE(entity->try_get_vector_views(ids, 6, scope));
      EXPECT_GT(scope.pinned_count, 0U);
      EXPECT_LE(scope.pinned_count, 12U);
      for (size_t i = 0; i < 6; ++i) {
        const auto *data = static_cast<const char *>(scope.data(i));
        ASSERT_NE(nullptr, data);
        for (size_t d = 0; d < bytes.size(); ++d) {
          ASSERT_EQ(static_cast<char>(ids[i] % 127), data[d]);
        }
      }
      // A refused batch must release every prior pin.
      EXPECT_FALSE(entity->try_get_vector_views(
          ids, ResidentReadScope::kMaxReads + 1, scope));
      EXPECT_EQ(0U, scope.pinned_count);
      EXPECT_FALSE(scope.owner);
      EXPECT_FALSE(entity->try_get_vector_views(ids, 0, scope));
      ASSERT_EQ(0, entity->close());
      entity.reset();
      ASSERT_EQ(0, storage->close());
      storage.reset();
      EXPECT_EQ(initial_pages, pool.stats().page_used);
    }
  }
}

TEST_F(HnswRabitqStreamerTest, TestBuildAndSearch) {
  class Provider final : public MultiPassIndexProvider<IndexMeta::DT_FP32> {
   public:
    Provider() : MultiPassIndexProvider(dim) {}
    int get_vectors(
        const uint64_t *keys, uint32_t count,
        std::vector<IndexStorage::MemoryBlock> &blocks) const override {
      ++batch_reads;
      if (fail_batch) return IndexError_ReadData;
      return IndexProvider::get_vectors(keys, count, blocks);
    }
    bool fail_batch{false};
    mutable size_t batch_reads{0};
  };
  auto holder = std::make_shared<Provider>();
  size_t doc_cnt = 1000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i * dim + j) / 1000.0f;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  RabitqConverter converter;
  converter.init(*index_meta_ptr_, ailego::Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);
  auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);
  IndexStreamer::Pointer streamer =
      std::make_shared<HnswRabitqStreamer>(holder, reformer);

  ailego::Params params;
  params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 16U);
  params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 8U);
  params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 5U);
  params.set("proxima.hnsw_rabitq.streamer.filter_same_key", true);
  params.set("proxima.hnsw_rabitq.general.dimension", dim);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ailego::Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/Test/AddVector", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto context = streamer->create_context();
  for (auto it = holder->create_iterator(); it->is_valid(); it->next()) {
    IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);
    if (it->key() == 18) {
      holder->fail_batch = true;
      const auto batch_reads = holder->batch_reads;
      EXPECT_EQ(IndexError_Duplicate,
                streamer->add_impl(5, it->data(), query_meta, context));
      EXPECT_EQ(IndexError_Duplicate,
                streamer->add_with_id_impl(5, it->data(), query_meta, context));
      EXPECT_EQ(batch_reads, holder->batch_reads);
      EXPECT_EQ(IndexError_ReadData,
                streamer->add_impl(it->key(), it->data(), query_meta, context));
      EXPECT_EQ(IndexError_ReadData,
                streamer->add_with_id_impl(it->key(), it->data(), query_meta,
                                           context));
      EXPECT_EQ(18u, streamer->create_provider()->count());
      holder->fail_batch = false;
    }
    ASSERT_EQ(0,
              streamer->add_impl(it->key(), it->data(), query_meta, context));
  }
  EXPECT_GT(holder->batch_reads, 0u);
  streamer->flush(0UL);

  // Perform search verification
  NumericalVector<float> query_vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    query_vec[j] = static_cast<float>(j) / 1000.0f;
  }

  IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);

  context->set_topk(10);
  ASSERT_EQ(0, streamer->search_impl(query_vec.data(), query_meta, 1, context));

  const auto &result = context->result(0);
  ASSERT_GT(result.size(), 0UL);
  ASSERT_LE(result.size(), 10UL);

  // reopen and load reformer from storage
  ASSERT_EQ(0, streamer->close());
  IndexStreamer::Pointer new_streamer =
      std::make_shared<HnswRabitqStreamer>(holder);
  ASSERT_EQ(0, new_streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, new_streamer->open(storage));
}

TEST_F(HnswRabitqStreamerTest, TestLinearSearch) {
  auto holder =
      make_shared<MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 1000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  RabitqConverter converter;
  converter.init(*index_meta_ptr_, ailego::Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);
  auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);
  IndexStreamer::Pointer streamer =
      std::make_shared<HnswRabitqStreamer>(holder, reformer);

  ailego::Params params;
  params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 16U);
  params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 8U);
  params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 5U);
  params.set("proxima.hnsw_rabitq.general.dimension", dim);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ailego::Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/TestLinearSearch", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto context = streamer->create_context();
  for (auto it = holder->create_iterator(); it->is_valid(); it->next()) {
    IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);
    ASSERT_EQ(0,
              streamer->add_impl(it->key(), it->data(), query_meta, context));
  }

  // Test linear search with exact match
  size_t topk = 3;
  IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);
  NumericalVector<float> query_vec(dim);

  for (size_t i = 0; i < doc_cnt; i += 100) {
    for (size_t j = 0; j < dim; ++j) {
      query_vec[j] = static_cast<float>(i);
    }
    context->set_topk(1U);
    ASSERT_EQ(0,
              streamer->search_bf_impl(query_vec.data(), query_meta, context));
    auto &result1 = context->result();
    ASSERT_EQ(1UL, result1.size());
    ASSERT_EQ(i, result1[0].key());

    // Test with slight offset
    for (size_t j = 0; j < dim; ++j) {
      query_vec[j] = static_cast<float>(i) + 0.1f;
    }
    context->set_topk(topk);
    ASSERT_EQ(0,
              streamer->search_bf_impl(query_vec.data(), query_meta, context));
    auto &result2 = context->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
  }
}

TEST_F(HnswRabitqStreamerTest, TestKnnSearch) {
  auto holder =
      make_shared<MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 2000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  RabitqConverter converter;
  converter.init(*index_meta_ptr_, ailego::Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);
  auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);
  IndexStreamer::Pointer streamer =
      std::make_shared<HnswRabitqStreamer>(holder, reformer);

  ailego::Params params;
  params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 16U);
  params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 8U);
  params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 10U);
  params.set("proxima.hnsw_rabitq.streamer.efconstruction", 100U);
  params.set("proxima.hnsw_rabitq.streamer.ef", 50U);
  params.set("proxima.hnsw_rabitq.general.dimension", dim);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ailego::Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/TestKnnSearch", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto context = streamer->create_context();
  for (auto it = holder->create_iterator(); it->is_valid(); it->next()) {
    IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);
    ASSERT_EQ(0,
              streamer->add_impl(it->key(), it->data(), query_meta, context));
  }

  // Compare KNN search with brute force search
  auto linear_ctx = streamer->create_context();
  auto knn_ctx = streamer->create_context();
  size_t topk = 50;
  linear_ctx->set_topk(topk);
  knn_ctx->set_topk(topk);

  int total_hits = 0;
  int total_cnts = 0;
  int topk1_hits = 0;
  IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);
  NumericalVector<float> query_vec(dim);

  for (size_t i = 0; i < doc_cnt; i += 100) {
    for (size_t j = 0; j < dim; ++j) {
      query_vec[j] = static_cast<float>(i) + 0.1f;
    }

    ASSERT_EQ(0,
              streamer->search_impl(query_vec.data(), query_meta, 1, knn_ctx));
    ASSERT_EQ(
        0, streamer->search_bf_impl(query_vec.data(), query_meta, linear_ctx));

    auto &knn_result = knn_ctx->result(0);
    ASSERT_EQ(topk, knn_result.size());
    topk1_hits += (i == knn_result[0].key());

    auto &linear_result = linear_ctx->result();
    ASSERT_EQ(topk, linear_result.size());
    ASSERT_EQ(i, linear_result[0].key());

    for (size_t k = 0; k < topk; ++k) {
      total_cnts++;
      for (size_t j = 0; j < topk; ++j) {
        if (linear_result[j].key() == knn_result[k].key()) {
          total_hits++;
          break;
        }
      }
    }
  }

  float recall = total_hits * 1.0f / total_cnts;
  float topk1_recall = topk1_hits * 100.0f / static_cast<float>(doc_cnt);
  EXPECT_GT(recall, 0.60f);
  // actual: no guarantee
  // TODO(jiliang.ljl): check if ok?
  EXPECT_GT(topk1_recall, 0.00f);
}

TEST_F(HnswRabitqStreamerTest, TestRandomData) {
  auto holder =
      make_shared<MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 1500UL;

  // Add random vectors
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  RabitqConverter converter;
  converter.init(*index_meta_ptr_, ailego::Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);
  auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);
  IndexStreamer::Pointer streamer =
      std::make_shared<HnswRabitqStreamer>(holder, reformer);

  ailego::Params params;
  params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 32U);
  params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 16U);
  params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 20U);
  params.set("proxima.hnsw_rabitq.streamer.efconstruction", 200U);
  params.set("proxima.hnsw_rabitq.streamer.ef", 100U);
  params.set("proxima.hnsw_rabitq.general.dimension", dim);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ailego::Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/TestRandomData", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto context = streamer->create_context();
  for (auto it = holder->create_iterator(); it->is_valid(); it->next()) {
    IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);
    ASSERT_EQ(0,
              streamer->add_impl(it->key(), it->data(), query_meta, context));
  }

  // Test with random queries
  auto linear_ctx = streamer->create_context();
  auto knn_ctx = streamer->create_context();
  size_t topk = 50;
  linear_ctx->set_topk(topk);
  knn_ctx->set_topk(topk);

  int total_hits = 0;
  int total_cnts = 0;
  int topk1_hits = 0;
  IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);
  NumericalVector<float> query_vec(dim);

  size_t query_cnt = 200;
  for (size_t i = 0; i < query_cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      query_vec[j] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    }

    ASSERT_EQ(
        0, streamer->search_bf_impl(query_vec.data(), query_meta, linear_ctx));
    ASSERT_EQ(0,
              streamer->search_impl(query_vec.data(), query_meta, 1, knn_ctx));

    auto &knn_result = knn_ctx->result(0);
    ASSERT_EQ(topk, knn_result.size());

    auto &linear_result = linear_ctx->result();
    ASSERT_EQ(topk, linear_result.size());

    topk1_hits += (linear_result[0].key() == knn_result[0].key());

    for (size_t k = 0; k < topk; ++k) {
      total_cnts++;
      for (size_t j = 0; j < topk; ++j) {
        if (linear_result[j].key() == knn_result[k].key()) {
          total_hits++;
          break;
        }
      }
    }
  }

  float recall = total_hits * 1.0f / total_cnts;
  float topk1_recall = topk1_hits * 1.0f / query_cnt;
  EXPECT_GT(recall, 0.50f);
  EXPECT_GT(topk1_recall, 0.70f);
}

TEST_F(HnswRabitqStreamerTest, TestOpenClose) {
  auto holder =
      make_shared<MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 500UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  RabitqConverter converter;
  converter.init(*index_meta_ptr_, ailego::Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);
  auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);

  ailego::Params params;
  params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 16U);
  params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 8U);
  params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 5U);
  params.set("proxima.hnsw_rabitq.general.dimension", dim);

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ailego::Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/TestOpenClose", true));

  IndexStreamer::Pointer streamer =
      std::make_shared<HnswRabitqStreamer>(holder, reformer);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));

  auto context = streamer->create_context();
  IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);

  // Add first half of vectors
  for (size_t i = 0; i < doc_cnt / 2; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_EQ(0, streamer->add_impl(i, vec.data(), query_meta, context));
  }

  ASSERT_EQ(0, streamer->flush(0UL));
  ASSERT_EQ(0, streamer->close());

  // Reopen and add second half
  IndexStreamer::Pointer streamer2 =
      std::make_shared<HnswRabitqStreamer>(holder);
  ASSERT_EQ(0, streamer2->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer2->open(storage));

  auto context2 = streamer2->create_context();
  for (size_t i = doc_cnt / 2; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_EQ(0, streamer2->add_impl(i, vec.data(), query_meta, context2));
  }

  ASSERT_EQ(0, streamer2->flush(0UL));

  // Verify search works after reopen
  NumericalVector<float> query_vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    query_vec[j] = 10.0f;
  }

  context2->set_topk(5);
  ASSERT_EQ(0,
            streamer2->search_impl(query_vec.data(), query_meta, 1, context2));
  const auto &result = context2->result(0);
  ASSERT_EQ(5UL, result.size());
  ASSERT_EQ(10UL, result[0].key());
}

TEST_F(HnswRabitqStreamerTest, TestCreateIterator) {
  auto holder =
      make_shared<MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 300UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  RabitqConverter converter;
  converter.init(*index_meta_ptr_, ailego::Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);
  auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);
  IndexStreamer::Pointer streamer =
      std::make_shared<HnswRabitqStreamer>(holder, reformer);

  ailego::Params params;
  params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 16U);
  params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 8U);
  params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 5U);
  params.set("proxima.hnsw_rabitq.general.dimension", dim);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ailego::Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/TestCreateIterator", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto context = streamer->create_context();
  IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, dim);

  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_EQ(0, streamer->add_impl(i, vec.data(), query_meta, context));
  }

  streamer->flush(0UL);

  // Test iterator
  auto provider = streamer->create_provider();
  auto iter = provider->create_iterator();
  ASSERT_TRUE(!!iter);

  size_t count = 0;
  while (iter->is_valid()) {
    ASSERT_EQ(count, iter->key());
    // const float *data = (const float *)iter->data();
    // for (size_t j = 0; j < dim; ++j) {
    //   ASSERT_EQ(static_cast<float>(count), data[j]);
    // }
    iter->next();
    count++;
  }
  ASSERT_EQ(doc_cnt, count);

  // Test get_vector
  // for (size_t i = 0; i < doc_cnt; i++) {
  //   const float *data = (const float *)provider->get_vector(i);
  //   ASSERT_NE(data, nullptr);
  //   for (size_t j = 0; j < dim; ++j) {
  //     ASSERT_EQ(static_cast<float>(i), data[j]);
  //   }
  // }
}

TEST_F(HnswRabitqStreamerTest, TestDimensions) {
  std::vector<size_t> dimensions = {1,    2,    4,    8,    16,   32,   33,
                                    63,   64,   128,  256,  512,  1024, 2047,
                                    2048, 2049, 4095, 4096, 4097, 8192, 16384};
  size_t doc_cnt = 100;

  for (size_t test_dim : dimensions) {
    std::cout << "Testing dimension: " << test_dim << std::endl;

    IndexMeta index_meta(IndexMeta::DataType::DT_FP32, test_dim);
    index_meta.set_metric("SquaredEuclidean", 0, ailego::Params());

    auto holder =
        make_shared<MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(
            test_dim);
    IndexStreamer::Pointer streamer =
        std::make_shared<HnswRabitqStreamer>(holder);

    ailego::Params params;
    params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 16U);
    params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 8U);
    params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 5U);
    params.set("proxima.hnsw_rabitq.general.dimension", test_dim);

    int ret = streamer->init(index_meta, params);

    // dimension <= 63 or >= 4096: init() should return -31
    if (test_dim <= 63 || test_dim >= 4096) {
      ASSERT_EQ(-31, ret) << "expected init to fail with -31, dim=" << test_dim;
      std::cout << "Dimension " << test_dim
                << " correctly rejected with ret=" << ret << std::endl;
      continue;
    }

    // Valid dimensions: verify full streaming build succeeds
    ASSERT_EQ(0, ret) << "init failed, dim=" << test_dim;

    for (size_t i = 0; i < doc_cnt; i++) {
      NumericalVector<float> vec(test_dim);
      for (size_t j = 0; j < test_dim; ++j) {
        vec[j] = static_cast<float>(i * test_dim + j) / 1000.0f;
      }
      ASSERT_TRUE(holder->emplace(i, std::move(vec))) << "dim=" << test_dim;
    }

    RabitqConverter converter;
    converter.init(index_meta, ailego::Params());
    ASSERT_EQ(0, converter.train(holder))
        << "converter train failed, dim=" << test_dim;
    std::shared_ptr<IndexReformer> index_reformer;
    ASSERT_EQ(0, converter.to_reformer(&index_reformer)) << "dim=" << test_dim;
    auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);

    // Recreate streamer with reformer
    streamer = std::make_shared<HnswRabitqStreamer>(holder, reformer);
    ASSERT_EQ(0, streamer->init(index_meta, params))
        << "init with reformer failed, dim=" << test_dim;

    auto storage = IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_NE(nullptr, storage);
    ailego::Params stg_params;
    ASSERT_EQ(0, storage->init(stg_params));
    std::string storage_path =
        dir_ + "/TestDimensions_" + std::to_string(test_dim);
    ASSERT_EQ(0, storage->open(storage_path, true))
        << "storage open failed, dim=" << test_dim;
    ASSERT_EQ(0, streamer->open(storage))
        << "streamer open failed, dim=" << test_dim;

    auto context = streamer->create_context();
    IndexQueryMeta query_meta(IndexMeta::DataType::DT_FP32, test_dim);
    for (auto it = holder->create_iterator(); it->is_valid(); it->next()) {
      ASSERT_EQ(0,
                streamer->add_impl(it->key(), it->data(), query_meta, context))
          << "add failed, dim=" << test_dim << ", key=" << it->key();
    }
    ASSERT_EQ(0, streamer->flush(0UL)) << "flush failed, dim=" << test_dim;

    std::cout << "Dimension " << test_dim << " passed" << std::endl;
  }
}

TEST_F(HnswRabitqStreamerTest, TestExBitsMismatch) {
  auto holder =
      make_shared<MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 500UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(i * dim + j) / 1000.0f;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  // Train converter with default total_bits (7, ex_bits=6)
  RabitqConverter converter;
  converter.init(*index_meta_ptr_, ailego::Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);
  auto reformer = std::dynamic_pointer_cast<RabitqReformer>(index_reformer);

  // Create streamer with total_bits=2 (ex_bits=1), mismatching the reformer
  IndexStreamer::Pointer streamer =
      std::make_shared<HnswRabitqStreamer>(holder, reformer);

  ailego::Params params;
  params.set("proxima.hnsw_rabitq.streamer.max_neighbor_count", 16U);
  params.set("proxima.hnsw_rabitq.streamer.upper_neighbor_count", 8U);
  params.set("proxima.hnsw_rabitq.streamer.scaling_factor", 5U);
  params.set("proxima.hnsw_rabitq.general.dimension", dim);
  params.set(PARAM_RABITQ_TOTAL_BITS, 2U);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ailego::Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/TestExBitsMismatch", true));

  // open() should detect ex_bits mismatch and return IndexError_Mismatch
  ASSERT_EQ(IndexError_Mismatch, streamer->open(storage));
}

}  // namespace core
}  // namespace zvec
