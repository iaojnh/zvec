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

#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_reducer.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "ailego/pattern/defer.h"
#include "algorithm/ivf/ivf_streamer.h"
#include "interface/indexes/buffered_input.h"
#include "mixed_reducer/mixed_reducer_params.h"
#include "turbo/quantizer/quantizer.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace zvec {
namespace {

namespace fs = std::filesystem;

class SharedBuildInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto &pool = ailego::PoolPayloadBudget::get_instance();
    previous_capacity_ = pool.capacity();
    ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    directory_ = fs::path("shared-build-input-" + std::to_string(stamp));
    ASSERT_TRUE(fs::create_directory(directory_));
  }

  void TearDown() override {
    if (!directory_.empty()) {
      std::error_code error;
      fs::remove_all(directory_, error);
      EXPECT_FALSE(error);
    }
    EXPECT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(previous_capacity_));
  }

  static std::vector<float> make_row(uint32_t dim, uint32_t id,
                                     float base = 0.0F) {
    std::vector<float> row(dim);
    for (uint32_t d = 0; d < dim; ++d) {
      row[d] = base + static_cast<float>((id % 128u) + 1u) * 0.5F +
               static_cast<float>(id / 128u) * 0.25F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  }

  static std::string as_bytes(const std::vector<float> &row) {
    return std::string(reinterpret_cast<const char *>(row.data()),
                       row.size() * sizeof(float));
  }

  static std::string read_file_bytes(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  }

  static core_interface::Index::Pointer build_flat_source(
      const fs::path &path, uint32_t dim, uint32_t count, float base,
      core_interface::StorageOptions::StorageType storage_type,
      bool sparse_keys = false, bool keep_open_writable = false) {
    using namespace core_interface;
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(dim)
                          .with_use_id_map(sparse_keys)
                          .build();
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    EXPECT_NE(nullptr, src);
    const std::string utf8 = ailego::FileHelper::PathToUtf8(path);
    EXPECT_EQ(0, src->open(utf8, {storage_type, true}));
    if (sparse_keys) {
      const core::IndexQueryMeta qmeta(core::IndexMeta::DataType::DT_FP32, dim);
      auto streamer = src->index_searcher();
      auto ctx = streamer->create_context();
      for (uint32_t i = 0; i < count; ++i) {
        const auto row = make_row(dim, i, base);
        EXPECT_EQ(0, streamer->add_impl(static_cast<uint64_t>(i) * 2u,
                                        row.data(), qmeta, ctx));
      }
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        const auto row = make_row(dim, i, base);
        EXPECT_EQ(0, src->add(VectorData{DenseVector{row.data()}}, i));
      }
    }
    EXPECT_EQ(0, src->flush());
    if (!keep_open_writable) {
      EXPECT_EQ(0, src->close());
      EXPECT_EQ(0, src->open(utf8, {storage_type, false, true}));
    }
    return src;
  }

  static void verify_reopened(
      const core_interface::BaseIndexParam &param, const fs::path &path,
      core_interface::StorageOptions::StorageType storage_type, uint32_t dim,
      uint32_t expected_count, float base) {
    using namespace core_interface;
    auto idx = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                           {storage_type, false, true}));
    ASSERT_EQ(expected_count, idx->get_doc_count());
    for (uint32_t id : {0u, expected_count / 2u, expected_count - 1u}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, idx->fetch(id, &fetched)) << "doc_id=" << id;
      EXPECT_EQ(as_bytes(make_row(dim, id, base)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, idx->close());
  }

  static void reserve_all_except(ailego::MemoryReservation *filler,
                                 size_t remaining_bytes) {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    ASSERT_GT(pool.capacity(), pool.used() + remaining_bytes);
    ASSERT_NO_THROW(
        filler->add(pool.capacity() - pool.used() - remaining_bytes));
  }

  static void drain_evictable_pages() {
    auto &budget = ailego::PoolPayloadBudget::get_instance();
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16; ++i) {
      queue.reclaim_for_allocation(budget.capacity());
    }
  }

  static void reserve_native_headroom(ailego::MemoryReservation *filler,
                                      size_t remaining_bytes) {
    drain_evictable_pages();
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t avail = pool.available();
    ASSERT_GT(avail, remaining_bytes);
    ASSERT_NO_THROW(filler->add(avail - remaining_bytes));
  }

  fs::path directory_;
  size_t previous_capacity_{0};
};

TEST_F(SharedBuildInputTest, BufferedInputOrdersSparseKeysAndKeepsLatestValue) {
  const std::string prefix =
      ailego::FileHelper::PathToUtf8(directory_ / "input");
  auto input = std::make_shared<core_interface::BufferedInput>(
      core::IndexQueryMeta(core::IndexMeta::DT_FP32, 2), prefix);
  const std::array<float, 2> first{1.0F, 2.0F};
  const std::array<float, 2> original{4.0F, 5.0F};
  const std::array<float, 2> updated{8.0F, 9.0F};
  ASSERT_EQ(0, input->add(500003, original.data()));
  ASSERT_EQ(0, input->add(2, first.data()));
  ASSERT_EQ(0, input->add(500003, updated.data()));
  EXPECT_EQ(2u, input->count());

  auto unprepared = input->create_iterator();
  EXPECT_FALSE(unprepared->is_valid());
  EXPECT_EQ(core::IndexError_NoReady, unprepared->status());
  unprepared.reset();

  ASSERT_EQ(0, input->prepare());
  std::string fetched;
  EXPECT_EQ(core::IndexError_NoExist, input->fetch(3, &fetched));
  ASSERT_EQ(0, input->fetch(500003, &fetched));
  EXPECT_EQ(0, std::memcmp(updated.data(), fetched.data(), sizeof(updated)));

  auto reader = input->create_iterator();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(2u, reader->key());
  EXPECT_EQ(0, std::memcmp(first.data(), reader->data(), sizeof(first)));
  reader->next();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(500003u, reader->key());
  EXPECT_EQ(0, std::memcmp(updated.data(), reader->data(), sizeof(updated)));
  reader->next();
  EXPECT_FALSE(reader->is_valid());
  EXPECT_EQ(0, reader->status());
  reader.reset();

  input->clear();
  EXPECT_EQ(0u, input->count());
  EXPECT_TRUE(fs::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, FailedReplacementKeepsPendingIvfOpqModel) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kDim = 512;
  constexpr uint32_t kCount = 32;
  auto original = build_flat_source(directory_ / "original.flat", kDim, kCount,
                                    1.0F, mmap);
  auto replacement = build_flat_source(directory_ / "replacement.flat", kDim,
                                       kCount, 100.0F, mmap);
  PqQuantizerParam pq(32, 4, /*rotate=*/true);
  pq.opq_iter = 1;
  pq.opq_pq_iter = 1;
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(kDim)
                   .with_n_list(2)
                   .with_n_iters(1)
                   .with_quantizer_param(pq)
                   .build();
  const auto path = directory_ / "pending.ivf";
  ASSERT_TRUE(fs::create_directory(path));
  auto target = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(path), {bp, true}));
  ASSERT_EQ(core::IndexError_CreateFile, target->merge({original}, {}));
  {
    // Allow the replacement to start training but deny its 8 MiB OPQ solver.
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 6UL << 20);
    ASSERT_EQ(core::IndexError_NoMemory, target->merge({replacement}, {}));
  }
  ASSERT_TRUE(fs::remove(path));
  ASSERT_EQ(0, target->train());
  ASSERT_EQ(kCount, target->get_doc_count());
  for (uint32_t id : {0u, kCount / 2, kCount - 1}) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(id, &fetched));
    const auto &bytes = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    const auto expected = make_row(kDim, id, 1.0F);
    ASSERT_EQ(kDim * sizeof(float), bytes.size());
    double squared_error = 0;
    for (size_t d = 0; d < kDim; ++d) {
      float value;
      std::memcpy(&value, bytes.data() + d * sizeof(float), sizeof(float));
      const double delta = value - expected[d];
      squared_error += delta * delta;
    }
    EXPECT_LT(squared_error / kDim, 4.0) << "id=" << id;
  }
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, replacement->close());
  ASSERT_EQ(0, original->close());
}

TEST_F(SharedBuildInputTest, OpqDecodePreservesNoMemoryAndCanRetry) {
  using namespace core_interface;
  struct TestHnsw : HNSWIndex {
    using Index::init;
    using Index::turbo_quantizer_;
  };
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  // IVF releases the 4 x 16 float query table before result collection.
  // Even after that release, 128 bytes plus the table cannot hold one row.
  constexpr uint32_t kDim = 128;
  auto source =
      build_flat_source(directory_ / "opq.flat", kDim, 32, 1.0F, mmap);
  PqQuantizerParam pq(4, 4, /*rotate=*/true);
  pq.opq_iter = 1;
  pq.opq_pq_iter = 1;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .with_quantizer_param(pq)
                       .build();
  auto hnsw_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .with_m(8)
                        .with_ef_construction(16)
                        .with_quantizer_param(pq)
                        .build();
  auto ivf = IndexFactory::CreateAndInitIndex(*ivf_param);
  auto hnsw = std::make_shared<TestHnsw>();
  ASSERT_EQ(0, hnsw->init(*hnsw_param));
  auto check = [&](Index &index, const BaseIndexQueryParam::Pointer &query) {
    SCOPED_TRACE(&index == ivf.get() ? "IVF" : "HNSW");
    // Keep storage on MMAP so only inverse rotation competes for the budget.
    VectorDataBuffer fetched;
    ASSERT_EQ(0, index.fetch(0, &fetched));
    const auto original =
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, 128);
      EXPECT_EQ(core::IndexError_NoMemory, index.fetch(0, &fetched));
      if (&index == ivf.get()) {
        EXPECT_EQ(core::IndexError_NoExist, index.fetch(99, &fetched));
        auto provider = index.create_index_provider();
        ASSERT_NE(nullptr, provider);
        core::IndexStorage::MemoryBlock block;
        EXPECT_EQ(core::IndexError_NoMemory, provider->get_vector(0, block));
        auto iter = provider->create_iterator();
        ASSERT_NE(nullptr, iter);
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(nullptr, iter->data());
        EXPECT_EQ(core::IndexError_NoMemory, iter->status());
        EXPECT_FALSE(iter->is_valid());
      }
    }
    ASSERT_EQ(0, index.fetch(0, &fetched));
    EXPECT_EQ(original,
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

    // Deny scratch only after query encoding, while collecting fetched rows.
    query->topk = 1;
    query->fetch_vector = true;
    const auto row = make_row(kDim, 0, 1.0F);
    VectorData input{DenseVector{row.data()}};
    SearchResult result;
    ASSERT_EQ(0, index.search(input, query, &result));
    ASSERT_EQ(1u, result.reverted_vector_list_.size());
    const auto expected = result.reverted_vector_list_;
    {
      ailego::MemoryReservation filler;
      query->filter = std::make_shared<IndexFilter>();
      query->filter->set([&](uint64_t) {
        if (!filler.bytes()) reserve_all_except(&filler, 128);
        return false;
      });
      EXPECT_EQ(core::IndexError_NoMemory, index.search(input, query, &result));
      EXPECT_GT(filler.bytes(), 0u);
      query->filter.reset();
    }
    ASSERT_EQ(0, index.search(input, query, &result));
    EXPECT_EQ(expected, result.reverted_vector_list_);
    ASSERT_EQ(0, index.close());
  };
  ASSERT_EQ(0, ivf->open((directory_ / "opq.ivf").string(), {mmap, true}));
  ASSERT_EQ(0, ivf->merge({source}, {}));
  auto streamer =
      std::static_pointer_cast<core::IVFStreamer>(ivf->index_searcher());
  ASSERT_EQ(0, streamer->quantizer()->set_budget_memory(true));
  check(*ivf, std::make_shared<IVFQueryParam>());
  ASSERT_EQ(0, hnsw->open((directory_ / "opq.hnsw").string(), {mmap, true}));
  ASSERT_EQ(0, hnsw->merge({source}, {}));
  ASSERT_EQ(0, hnsw->turbo_quantizer_->set_budget_memory(true));
  check(*hnsw, std::make_shared<HNSWQueryParam>());
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest, BufferPoolWorkersKeepOnlyLastIdleContext) {
  using namespace core_interface;
  struct Probe : IVFIndex {
    using Index::QueryContext;
  };
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kDim = 16;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .build();
  auto hnsw_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .with_m(8)
                        .with_ef_construction(16)
                        .build();
  auto ivf = IndexFactory::CreateAndInitIndex(*ivf_param);
  auto hnsw = IndexFactory::CreateAndInitIndex(*hnsw_param);
  for (auto &index : {ivf, hnsw}) {
    const auto path =
        directory_ / (index == ivf ? "reader.ivf" : "reader.hnsw");
    ASSERT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(path), {bp, true}));
    for (uint32_t id = 0; id < 16; ++id) {
      const auto row = make_row(kDim, id);
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
  }
  auto acquire = [](Index &index) {
    Probe::QueryContext ctx(index);
    EXPECT_EQ(0, ctx.status());
    // The filter holds the sole strong reference after this call returns.
    auto token = std::make_shared<bool>(false);
    if (ctx.get()) ctx.get()->set_filter([token](uint64_t) { return *token; });
    ctx.keep_on_success(ctx.status());
    return std::weak_ptr<bool>(token);
  };
  std::array<std::weak_ptr<bool>, 2> last;
  auto run = [&](size_t i) {
    auto first = acquire(*ivf);
    EXPECT_FALSE(first.expired());
    {
      Probe::QueryContext reused(*ivf);
      ASSERT_NE(nullptr, reused.get());
      EXPECT_TRUE(reused.get()->filter().is_valid());
      reused.keep_on_success(0);
    }
    auto second = acquire(*hnsw);
    EXPECT_TRUE(first.expired());
    EXPECT_FALSE(second.expired());
    // An outer call still owns its active context during a nested query,
    // but must not cache it again after the nested query changes readers.
    {
      Probe::QueryContext outer(*hnsw);
      ASSERT_NE(nullptr, outer.get());
      EXPECT_TRUE(outer.get()->filter().is_valid());
      last[i] = acquire(*ivf);
      EXPECT_FALSE(second.expired());
      outer.keep_on_success(0);
    }
    EXPECT_TRUE(second.expired());
    EXPECT_FALSE(last[i].expired());
  };
  std::thread first(run, 0);
  std::thread second(run, 1);
  first.join();
  second.join();
  for (const auto &ctx : last) EXPECT_TRUE(ctx.expired());
  ASSERT_EQ(0, hnsw->close());
  ASSERT_EQ(0, ivf->close());
}

TEST_F(SharedBuildInputTest, BufferPoolIvfRebindDropsOldQueryAndReader) {
  using namespace core_interface;
  struct Probe : IVFIndex {
    using Index::QueryContext;
  };
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  auto build = [&](uint32_t dim, uint32_t count) {
    auto param = IVFIndexParamBuilder()
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kL2sq)
                     .with_dimension(dim)
                     .with_n_list(4)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    const auto path = directory_ / (std::to_string(dim) + ".ivf");
    EXPECT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(path), {bp, true}));
    for (uint32_t i = 0; i < count; ++i) {
      auto row = make_row(dim, i);
      EXPECT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
    }
    EXPECT_EQ(0, index->train());
    return index;
  };
  auto a = build(16, 32);
  auto b = build(32, 64);
  std::weak_ptr<core::IVFEntity> old_entity;
  const void *heap = nullptr;
  {
    Probe::QueryContext owned(*a);
    ASSERT_EQ(0, owned.status());
    auto *ctx = dynamic_cast<core::IVFSearcherContext *>(owned.get().get());
    ASSERT_NE(nullptr, ctx);
    old_entity = ctx->entity();
    ctx->set_filter([](uint64_t) { return true; });
    ctx->set_fetch_vector(true);
    ctx->set_threshold(0.0f);
    ctx->set_topk(256);
    ailego::Params params;
    params.set(core::PARAM_IVF_SEARCHER_NPROBE, 4u);
    params.set(core::PARAM_IVF_SEARCHER_SCAN_RATIO, 0.75f);
    ASSERT_EQ(0, ctx->update(params));
    heap = ctx->result_heap()->container().data();
    owned.keep_on_success(0);
  }
  {
    Probe::QueryContext owned(*b);
    ASSERT_EQ(0, owned.status());
    auto *ctx = dynamic_cast<core::IVFSearcherContext *>(owned.get().get());
    ASSERT_NE(nullptr, ctx);
    EXPECT_TRUE(old_entity.expired());
    EXPECT_EQ(64u, ctx->entity()->vector_count());
    EXPECT_EQ(heap, ctx->result_heap()->container().data());
    EXPECT_FALSE(ctx->filter().is_valid());
    EXPECT_FALSE(ctx->threshold_set());
    EXPECT_FALSE(ctx->fetch_vector());
    EXPECT_EQ(0u, ctx->topk());
    EXPECT_FLOAT_EQ(0.1f, ctx->scan_ratio());
    EXPECT_EQ(1000u, ctx->bruteforce_threshold());
    owned.keep_on_success(0);
  }
  ASSERT_EQ(0, a->close());
  auto query = std::make_shared<IVFQueryParam>();
  query->topk = 1;
  const auto row = make_row(32, 53);
  int64_t id = -1;
  ASSERT_EQ(0, b->search_internal_ids(VectorData{DenseVector{row.data()}},
                                      query, &id, nullptr));
  EXPECT_EQ(53, id);
  ASSERT_EQ(0, b->close());
}

TEST_F(SharedBuildInputTest, FailedMergePreservesDirectInputAndRetriesCleanly) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 32;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .build();
  auto source =
      build_flat_source(directory_ / "retry_src.flat", kDim, kCount, 10.0F, bp);
  const fs::path dst = directory_ / "blocked_target.ivf";
  ASSERT_TRUE(fs::create_directory(dst));
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  const auto direct = make_row(kDim, 100u, 5.0F);
  ASSERT_EQ(0, target->add(VectorData{DenseVector{direct.data()}}, 100u));
  EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
  EXPECT_FALSE(target->is_trained());
  EXPECT_EQ(1u, target->get_doc_count());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, target->fetch(100u, &fetched));
  EXPECT_EQ(as_bytes(direct),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

  ASSERT_TRUE(fs::remove(dst));
  ASSERT_EQ(0, target->train());
  ASSERT_EQ(kCount, target->get_doc_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
  verify_reopened(*ivf_param, dst, bp, kDim, kCount, 10.0F);
}

TEST_F(SharedBuildInputTest,
       ExistingTargetOverwritePreservesInodeAndRespectsBufferPoolBudget) {
  using namespace core_interface;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr uint32_t kDim = 64;
  static constexpr uint32_t kOldCount = 16;
  static constexpr uint32_t kNewCount = 512;
  static constexpr size_t kTightBudget = 64UL << 10;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .build();
  const fs::path dst = directory_ / "existing_target.ivf";
  auto init_src = build_flat_source(directory_ / "init_src.flat", kDim,
                                    kOldCount, 1.0F, mmap);
  {
    auto seed = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, seed->open(ailego::FileHelper::PathToUtf8(dst), {mmap, true}));
    ASSERT_EQ(0, seed->merge({init_src}, {}));
    ASSERT_EQ(0, seed->close());
  }
  ASSERT_EQ(0, init_src->close());
  const std::string original_bytes = read_file_bytes(dst);
  ASSERT_FALSE(original_bytes.empty());
#if !defined(_WIN32)
  struct stat st_before {};
  ASSERT_EQ(0, ::stat(ailego::FileHelper::PathToUtf8(dst).c_str(), &st_before));
#endif

  // Over-budget BufferPool merge overwrite fails without corrupting target.
  auto merge_src = build_flat_source(directory_ / "merge_src.flat", kDim,
                                     kNewCount, 50.0F, mmap);
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kTightBudget);
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({merge_src}, {}));
    ASSERT_EQ(0, target->close());
  }
  EXPECT_EQ(original_bytes, read_file_bytes(dst));

  // Successful overwrite updates contents in-place (preserving inode on POSIX).
  {
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
    ASSERT_EQ(0, target->merge({merge_src}, {}));
    ASSERT_EQ(0, target->close());
  }
  ASSERT_EQ(0, merge_src->close());
#if !defined(_WIN32)
  struct stat st_after {};
  ASSERT_EQ(0, ::stat(ailego::FileHelper::PathToUtf8(dst).c_str(), &st_after));
  EXPECT_EQ(st_before.st_ino, st_after.st_ino);
#endif
  verify_reopened(*ivf_param, dst, bp, kDim, kNewCount, 50.0F);
}

#if DISKANN_SUPPORTED
TEST_F(SharedBuildInputTest,
       DiskAnnMergeDumpFallsBackToSequentialIteratorUnderLowBudget) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 2048;
  static constexpr size_t kRemaining = 8UL << 10;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  auto source = build_flat_source(directory_ / "da_seq_src.flat", kDim, kCount,
                                  1.0F, StorageOptions::StorageType::kMMAP,
                                  /*sparse_keys=*/true);
  auto da_param = DiskAnnIndexParamBuilder()
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kL2sq)
                      .with_dimension(kDim)
                      .with_max_degree(8)
                      .with_list_size(16)
                      .with_pq_chunk_num(4)
                      .build();

  const fs::path dst = directory_ / "da_seq_dst.diskann";
  ASSERT_TRUE(fs::create_directory(dst));
  auto target = IndexFactory::CreateAndInitIndex(*da_param);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
  ASSERT_TRUE(fs::remove(dst));

  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kRemaining);
    ASSERT_EQ(0, target->train());
  }
  ASSERT_EQ(kCount, target->get_doc_count());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
  verify_reopened(*da_param, dst, StorageOptions::StorageType::kMMAP, kDim,
                  kCount, 1.0F);
}
#endif

TEST_F(SharedBuildInputTest, DeferredMergeDumpRejectsClosedAndMutatedSource) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16;
  static constexpr uint32_t kCount = 48;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .build();

  for (bool mutate_count : {false, true}) {
    const fs::path src_path =
        directory_ / ("sess_src_" + std::to_string(mutate_count) + ".flat");
    const fs::path dst_path =
        directory_ / ("sess_dst_" + std::to_string(mutate_count) + ".ivf");
    auto source = build_flat_source(src_path, kDim, kCount, 1.0F, mmap,
                                    /*sparse_keys=*/false,
                                    /*keep_open_writable=*/true);
    ASSERT_TRUE(fs::create_directory(dst_path));
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(
        0, target->open(ailego::FileHelper::PathToUtf8(dst_path), {bp, true}));
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    ASSERT_TRUE(fs::remove(dst_path));

    if (!mutate_count) {
      ASSERT_EQ(0, source->close());
      EXPECT_EQ(core::IndexError_NoReady, target->train());
    } else {
      const auto extra = make_row(kDim, kCount, 1.0F);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{extra.data()}}, kCount));
      ASSERT_EQ(0, source->flush());
      EXPECT_EQ(core::IndexError_Mismatch, target->train());
      ASSERT_EQ(0, source->close());
    }
    EXPECT_FALSE(target->is_trained());
    ASSERT_EQ(0, target->close());
  }
}

TEST_F(SharedBuildInputTest,
       IvfMmapBuildAndNonConsecutiveMergeSucceedUnderLowPoolBudget) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 8;
  static constexpr size_t kLowPoolRemaining = 6UL << 10;
  static constexpr uint32_t kDirectCount = 512;
  static constexpr uint32_t kMergeCount = 4096;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .build();
  auto ivf_ip_param = IVFIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kInnerProduct)
                          .with_dimension(kDim)
                          .with_n_list(4)
                          .with_n_iters(2)
                          .build();

  // 1. Plain MMAP IVF direct build (512 vectors) succeeds with 6 KiB pool left.
  const fs::path direct_dst = directory_ / "low_pool_mmap_direct.ivf";
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(direct_dst),
                              {mmap, true}));
    for (uint32_t id = 0; id < kDirectCount; ++id) {
      const auto row = make_row(kDim, id, 10.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, target->train());
    ASSERT_EQ(0, target->close());
  }
  verify_reopened(*ivf_param, direct_dst, mmap, kDim, kDirectCount, 10.0F);

  // 2. Plain MMAP IVF merge (4096 non-consecutive keys) succeeds with 6 KiB.
  auto source = build_flat_source(directory_ / "low_pool_nonconsec.flat", kDim,
                                  kMergeCount, 200.0F, mmap,
                                  /*sparse_keys=*/true);
  const fs::path merge_dst = directory_ / "low_pool_mmap_merge.ivf";
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(merge_dst),
                              {mmap, true}));
    ASSERT_EQ(0, target->merge({source}, {}));
    ASSERT_EQ(0, target->close());
  }
  verify_reopened(*ivf_param, merge_dst, mmap, kDim, kMergeCount, 200.0F);

  // 3. Contrast: BufferPool IVF merge still rejects over-budget ordinal key
  //    table (16 KiB > 6 KiB) and borrowed pointer/key tables (64 KiB > 6 KiB).
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    for (const auto &p : {ivf_param, ivf_ip_param}) {
      const fs::path bp_dst =
          directory_ /
          ("low_pool_bp_" + std::to_string(static_cast<int>(p->metric_type)) +
           ".ivf");
      auto target = IndexFactory::CreateAndInitIndex(*p);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(bp_dst), {bp, true}));
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_FALSE(fs::exists(bp_dst));
      ASSERT_EQ(0, target->close());
    }
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest,
       LowPoolHeadroomAllowsWideMmapBuildAndPqReopenAndEnforcesBufferPool) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr size_t kLowPoolRemaining = 6UL << 10;

  // 1) Wide-vector (dim=256, n_list=16) MMAP IVF plain + FastScan PQ + OPQ
  //    build, reopen, and search all succeed with only 6 KiB pool headroom.
  static constexpr uint32_t kWideDim = 256;
  static constexpr uint32_t kWideCount = 128;
  auto ivf_plain_param = IVFIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kWideDim)
                             .with_n_list(16)
                             .with_n_iters(2)
                             .build();
  PqQuantizerParam fast_pq_opq(64, 4, /*rotate=*/true);
  fast_pq_opq.fast_scan = true;
  fast_pq_opq.opq_iter = 1;
  fast_pq_opq.opq_pq_iter = 1;
  auto ivf_fast_opq_param = IVFIndexParamBuilder()
                                .with_data_type(DataType::DT_FP32)
                                .with_metric_type(MetricType::kL2sq)
                                .with_dimension(kWideDim)
                                .with_n_list(16)
                                .with_n_iters(2)
                                .with_quantizer_param(fast_pq_opq)
                                .build();

  const fs::path wide_plain_path = directory_ / "wide_mmap_plain.ivf";
  const fs::path wide_fast_opq_path = directory_ / "wide_mmap_fast_opq.ivf";
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    for (const auto &[param, path] :
         std::vector<std::pair<BaseIndexParam::Pointer, fs::path>>{
             {ivf_plain_param, wide_plain_path},
             {ivf_fast_opq_param, wide_fast_opq_path}}) {
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_EQ(
          0, target->open(ailego::FileHelper::PathToUtf8(path), {mmap, true}));
      for (uint32_t id = 0; id < kWideCount; ++id) {
        const auto row = make_row(kWideDim, id, 1.0F);
        ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
      }
      ASSERT_EQ(0, target->train());
      ASSERT_EQ(0, target->close());
    }
    // Reopen FastScan PQ+OPQ read-only on MMAP and search under 6 KiB headroom.
    auto reader = IndexFactory::CreateAndInitIndex(*ivf_fast_opq_param);
    ASSERT_EQ(0, reader->open(ailego::FileHelper::PathToUtf8(wide_fast_opq_path),
                              {mmap, false, true}));
    auto qparam = std::make_shared<IVFQueryParam>();
    qparam->topk = 5;
    qparam->nprobe = 16;
    const auto query = make_row(kWideDim, 7, 1.0F);
    SearchResult res;
    ASSERT_EQ(0, reader->search(VectorData{DenseVector{query.data()}}, qparam,
                                &res));
    EXPECT_FALSE(res.doc_list_.empty());
    ASSERT_EQ(0, reader->close());
  }

  // Contrast: reopening the same FastScan PQ+OPQ IVF index on BufferPool with
  // enough headroom for BufferReadStorage::open() header/meta pages (128 KiB),
  // but below the 256 KiB OPQ matrix, fails in load_quantizer with NoMemory.
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 128UL << 10);
    auto bp_reader = IndexFactory::CreateAndInitIndex(*ivf_fast_opq_param);
    EXPECT_EQ(
        core::IndexError_NoMemory,
        bp_reader->open(ailego::FileHelper::PathToUtf8(wide_fast_opq_path),
                        {bp, false, true}));
  }

  // 2) HNSW PQ8+OPQ (RestoreQuantizer) reopen and query on MMAP under 6 KiB,
  //    and BufferPool contrast rejecting the resident quantizer with NoMemory
  //    after BufferStorage::open() succeeds.
  static constexpr uint32_t kHnswDim = 512;
  static constexpr uint32_t kHnswCount = 64;
  PqQuantizerParam hnsw_pq_opq(32, 8, /*rotate=*/true);
  hnsw_pq_opq.opq_iter = 1;
  hnsw_pq_opq.opq_pq_iter = 1;
  auto hnsw_pq_param = HNSWIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kHnswDim)
                           .with_m(8)
                           .with_ef_construction(16)
                           .with_quantizer_param(hnsw_pq_opq)
                           .build();
  const fs::path hnsw_src_path = directory_ / "hnsw_pq_src.flat";
  const fs::path hnsw_pq_path = directory_ / "hnsw_pq_mmap.idx";
  {
    auto flat_src =
        build_flat_source(hnsw_src_path, kHnswDim, kHnswCount, 2.0F, mmap);
    auto target = IndexFactory::CreateAndInitIndex(*hnsw_pq_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(hnsw_pq_path),
                              {mmap, true}));
    ASSERT_EQ(0, target->merge({flat_src}, {}));
    ASSERT_EQ(0, target->flush());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, flat_src->close());
  }
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    auto reader = IndexFactory::CreateAndInitIndex(*hnsw_pq_param);
    ASSERT_EQ(0, reader->open(ailego::FileHelper::PathToUtf8(hnsw_pq_path),
                              {mmap, false, true}));
    auto qparam = std::make_shared<HNSWQueryParam>();
    qparam->topk = 5;
    qparam->ef_search = 16;
    const auto query = make_row(kHnswDim, 3, 2.0F);
    SearchResult res;
    ASSERT_EQ(0, reader->search(VectorData{DenseVector{query.data()}}, qparam,
                                &res));
    EXPECT_FALSE(res.doc_list_.empty());
    ASSERT_EQ(0, reader->close());
  }
  {
    // Leave enough headroom for read-only BufferStorage::open() metadata +
    // pages, while staying below the 512 KiB PQ8 codebook + 1 MiB OPQ rotation
    // matrix (1.5 MiB total) so RestoreQuantizer rejects with
    // IndexError_NoMemory.
    const size_t file_bytes = fs::file_size(hnsw_pq_path);
    const size_t file_pages =
        (file_bytes + ailego::kVectorPageSize - 1) / ailego::kVectorPageSize;
    const size_t open_meta =
        ailego::PoolPayloadBudget::storage_metadata_bytes(file_pages, false);
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, open_meta + (1UL << 20));
    auto bp_reader = IndexFactory::CreateAndInitIndex(*hnsw_pq_param);
    const int open_ret = bp_reader->open(
        ailego::FileHelper::PathToUtf8(hnsw_pq_path), {bp, false, true});
    if (open_ret == 0) {
      bp_reader->close();
    }
    EXPECT_EQ(core::IndexError_NoMemory, open_ret);
  }

  // 3) DiskANN PQ8 build, reopen, and query on MMAP under 6 KiB.
  static constexpr uint32_t kDiskAnnDim = 128;
  static constexpr uint32_t kDiskAnnCount = 64;
  auto diskann_param = DiskAnnIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kDiskAnnDim)
                           .with_max_degree(8)
                           .with_list_size(16)
                           .build();
  const fs::path diskann_path = directory_ / "diskann_pq8_mmap.idx";
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, kLowPoolRemaining);
    auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(diskann_path),
                              {mmap, true}));
    for (uint32_t id = 0; id < kDiskAnnCount; ++id) {
      const auto row = make_row(kDiskAnnDim, id, 3.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, target->train());
    ASSERT_EQ(0, target->close());

    auto reader = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_EQ(0, reader->open(ailego::FileHelper::PathToUtf8(diskann_path),
                              {mmap, false, true}));
    auto qparam = std::make_shared<DiskAnnQueryParam>();
    qparam->topk = 5;
    qparam->list_size = 16;
    const auto query = make_row(kDiskAnnDim, 5, 3.0F);
    SearchResult res;
    ASSERT_EQ(0, reader->search(VectorData{DenseVector{query.data()}}, qparam,
                                &res));
    EXPECT_FALSE(res.doc_list_.empty());
    ASSERT_EQ(0, reader->close());
  }
}

TEST_F(SharedBuildInputTest,
       BufferPoolOverwriteEnforcesBudgetAndMixedMergeDecouplesPolicies) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  // 1) Overwriting an existing target on BufferPool leaves buffered_input_
  //    null, yet still enforces target codebook budgeting.
  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kCount = 64;
  PqQuantizerParam fast_pq_opq(64, 4, /*rotate=*/true);
  fast_pq_opq.fast_scan = true;
  fast_pq_opq.opq_iter = 1;
  fast_pq_opq.opq_pq_iter = 1;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(1)
                       .with_quantizer_param(fast_pq_opq)
                       .build();
  const fs::path overwrite_path = directory_ / "bp_overwrite_existing.ivf";
  {
    std::ofstream touch(overwrite_path, std::ios::binary);
    touch << "existing-target";
  }
  {
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(overwrite_path),
                              {bp, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = make_row(kDim, id, 4.0F);
      ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
    }
    // 256-dim OPQ rotation matrix alone requires 256 KiB; 128 KiB must reject.
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 128UL << 10);
    EXPECT_EQ(core::IndexError_NoMemory, target->train());
    ASSERT_EQ(0, target->close());
  }

  // 2) Mixed backend merge: BufferPool source -> MMAP target.
  //    Source reading still respects BufferPool budget, while saved MMAP
  //    target reopens and queries cleanly under 6 KiB headroom.
  static constexpr uint32_t kMergeDim = 64;
  static constexpr uint32_t kMergeCount = 128;
  PqQuantizerParam fast_pq(16, 4, /*rotate=*/false);
  fast_pq.fast_scan = true;
  auto merge_ivf_param = IVFIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kMergeDim)
                             .with_n_list(4)
                             .with_n_iters(2)
                             .with_quantizer_param(fast_pq)
                             .build();
  const fs::path bp_src_path = directory_ / "mixed_bp_source.flat";
  auto bp_source =
      build_flat_source(bp_src_path, kMergeDim, kMergeCount, 5.0F, bp);
  const fs::path mmap_dst_path = directory_ / "mixed_mmap_target.ivf";
  {
    auto target = IndexFactory::CreateAndInitIndex(*merge_ivf_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(mmap_dst_path),
                              {mmap, true}));
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, 0);
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({bp_source}, {}));
      EXPECT_FALSE(target->is_trained());
    }
    ASSERT_EQ(0, target->merge({bp_source}, {}));
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
  }
  ASSERT_EQ(0, bp_source->close());

  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, 6UL << 10);
    auto reader = IndexFactory::CreateAndInitIndex(*merge_ivf_param);
    ASSERT_EQ(0, reader->open(ailego::FileHelper::PathToUtf8(mmap_dst_path),
                              {mmap, false, true}));
    auto qparam = std::make_shared<IVFQueryParam>();
    qparam->topk = 5;
    qparam->nprobe = 4;
    const auto query = make_row(kMergeDim, 11, 5.0F);
    SearchResult res;
    ASSERT_EQ(0, reader->search(VectorData{DenseVector{query.data()}}, qparam,
                                &res));
    EXPECT_FALSE(res.doc_list_.empty());
    ASSERT_EQ(0, reader->close());
  }
}

TEST_F(SharedBuildInputTest, BufferPoolIvfOpqHonorsFourMatrixSolverBudget) {
  using namespace core_interface;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 512;
  static constexpr uint32_t kCount = 32;
  static constexpr size_t kFourMatrices =
      (4 * size_t{kDim} * kDim + kDim) * sizeof(double);  // ~8 MiB
  static constexpr size_t kFiveMatrices =
      5 * size_t{kDim} * kDim * sizeof(double);  // 10 MiB

  PqQuantizerParam fast_pq_opq(32, 4, /*rotate=*/true);
  fast_pq_opq.fast_scan = true;
  fast_pq_opq.opq_iter = 1;
  fast_pq_opq.opq_pq_iter = 1;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .with_n_iters(1)
                       .with_quantizer_param(fast_pq_opq)
                       .build();

  const fs::path dst = directory_ / "bp_ivf_opq_512d.ivf";
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(dst), {bp, true}));
  for (uint32_t id = 0; id < kCount; ++id) {
    const auto row = make_row(kDim, id, 1.0F);
    ASSERT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
  }

  // Account for the writable PQ training scratch BufferStorage metadata and
  // the resident 1 MiB float rotation matrix before sizing the solver budget.
  const size_t scratch_bytes = 4 * size_t{kCount} * kDim * sizeof(float);
  const size_t scratch_pages =
      (scratch_bytes + ailego::kVectorPageSize - 1) / ailego::kVectorPageSize +
      4;
  const size_t scratch_meta =
      ailego::PoolPayloadBudget::storage_metadata_bytes(scratch_pages, true);
  constexpr size_t kRotationBytes = size_t{kDim} * kDim * sizeof(float);

  // 1) Below 4d^2 solver reservation (even with scratch metadata + rotation
  //    matrix covered): rejects with NoMemory before Eigen SVD allocates.
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(
        &filler, scratch_meta + kRotationBytes + kFourMatrices - (512UL << 10));
    EXPECT_EQ(core::IndexError_NoMemory, target->train());
    EXPECT_FALSE(target->is_trained());
  }

  // 2) Between 4d^2 and 5d^2 after accounting for scratch storage metadata and
  //    the resident 1 MiB float rotation matrix (~9 MiB left for the solver +
  //    row tiles + pages, strictly below 5 * d^2 * sizeof(double) = 10 MiB):
  //    succeeds end-to-end.
  {
    constexpr size_t kSolverBudget = kFourMatrices + (1UL << 20);
    static_assert(kSolverBudget < kFiveMatrices);
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler,
                            scratch_meta + kRotationBytes + kSolverBudget);
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
  }

  auto qparam = std::make_shared<IVFQueryParam>();
  qparam->topk = 5;
  qparam->nprobe = 2;
  const auto query = make_row(kDim, 9, 1.0F);
  SearchResult res;
  ASSERT_EQ(0,
            target->search(VectorData{DenseVector{query.data()}}, qparam, &res));
  EXPECT_FALSE(res.doc_list_.empty());
  ASSERT_EQ(0, target->close());
}

TEST_F(SharedBuildInputTest, BufferPoolHnswPqTrainingBudget) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  auto check = [&](const PqQuantizerParam &pq, uint32_t dim, uint32_t count,
                   size_t headroom) {
    const auto name = "pq" + std::to_string(pq.num_bits) + "_" +
                      std::to_string(count) + "_" + std::to_string(headroom);
    SCOPED_TRACE(name);
    auto source = build_flat_source(directory_ / (name + ".flat"), dim, count,
                                    1.0F, bp);
    auto param = HNSWIndexParamBuilder()
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kL2sq)
                     .with_dimension(dim)
                     .with_m(8)
                     .with_ef_construction(16)
                     .with_quantizer_param(pq)
                     .build();
    const auto path =
        ailego::FileHelper::PathToUtf8(directory_ / (name + ".hnsw"));
    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(path, {bp, true}));
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, headroom);
      ASSERT_EQ(0, target->merge({source}, {}));
      ASSERT_EQ(count, target->get_doc_count());
      ASSERT_EQ(0, target->flush());
    }
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());
    ASSERT_EQ(0, target->open(path, {bp, false, true}));
    ASSERT_EQ(count, target->get_doc_count());
    const auto row = make_row(dim, 3, 1.0F);
    auto query = HNSWQueryParamBuilder().with_topk(5).with_ef_search(32).build();
    SearchResult result;
    ASSERT_EQ(0, target->search(VectorData{DenseVector{row.data()}}, query,
                                &result));
    EXPECT_EQ(5u, result.doc_list_.size());
    ASSERT_EQ(0, target->close());

    // Restore a fresh quantizer with less room than the 64-chunk PQ8 table.
    auto writer = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, writer);
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 10UL << 20);
    ASSERT_EQ(0, writer->open(path, {bp, false}));
    ASSERT_EQ(0, writer->add(VectorData{DenseVector{row.data()}}, count));
    EXPECT_EQ(count + 1, writer->get_doc_count());
    ASSERT_EQ(0, writer->close());
  };

  // The 16 MiB sample cannot fit in the remaining 12 MiB.
  for (int bits : {4, 8}) {
    check(PqQuantizerParam(16, bits), 1024, 4096, 12UL << 20);
  }

  // The 6 MiB sample fits, but OPQ needs three copies on the heap path.
  PqQuantizerParam opq(16, 4, /*rotate=*/true);
  opq.opq_iter = opq.opq_pq_iter = 1;
  check(opq, 256, 6144, 12UL << 20);

  // A 64-chunk PQ8 SDC table would cost 16 MiB even for a tiny sample.
  check(PqQuantizerParam(64, 8), 256, 6144, 12UL << 20);
  check(PqQuantizerParam(64, 8), 128, 512, 8UL << 20);
  // Leave only the scratch file metadata budget, with no room for its
  // first page. Heap training must still use direct codebook distances.
  const size_t metadata =
      ailego::VecBufferPool::metadata_bytes_for_page_count(1, true);
  check(PqQuantizerParam(64, 8), 128, 512, metadata);

  // A 128 KiB input fits in memory even if the scratch store either cannot
  // open or has almost no room for training after opening.
  const size_t scratch = ailego::PoolPayloadBudget::storage_metadata_bytes(1);
  check(PqQuantizerParam(16, 4), 256, 128, 2UL << 20);
  check(PqQuantizerParam(16, 4), 256, 128, scratch + ailego::kVectorPageSize);
}

TEST_F(SharedBuildInputTest, BufferPoolHnswPqEncodeBudgetDenialIsRetryable) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  // 16384-dim Cosine PQ8: normalized single-row encode scratch is 64 KiB,
  // whereas each stored PQ8+norm code is only 36 bytes.
  static constexpr uint32_t kDim = 16384;
  static constexpr uint32_t kChunks = 32;
  static constexpr uint32_t kInitCount = 32;
  static constexpr uint32_t kExtraCount = 4;

  auto hnsw_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kCosine)
                        .with_dimension(kDim)
                        .with_m(8)
                        .with_ef_construction(16)
                        .with_quantizer_param(PqQuantizerParam(kChunks, 8))
                        .build();
  auto init_src = build_flat_source(directory_ / "hnsw_cos_init.flat", kDim,
                                    kInitCount, 1.0F, mmap);
  auto extra_src = build_flat_source(directory_ / "hnsw_cos_extra.flat", kDim,
                                     kExtraCount, 2.0F, mmap);

  const fs::path hnsw_path = directory_ / "hnsw_cos_bp.idx";
  auto target = IndexFactory::CreateAndInitIndex(*hnsw_param);
  ASSERT_EQ(0,
            target->open(ailego::FileHelper::PathToUtf8(hnsw_path), {bp, true}));
  ASSERT_EQ(0, target->merge({init_src}, {}));
  ASSERT_EQ(0, target->flush());
  ASSERT_EQ(kInitCount, target->get_doc_count());

  const auto added_row = make_row(kDim, 100, 3.0F);
  auto qparam = std::make_shared<HNSWQueryParam>();
  qparam->topk = 5;
  qparam->ef_search = 16;

  // Query LUT preparation remains budgeted against the shared pool: 512 B
  // headroom rejects search() with IndexError_NoMemory, and releasing headroom
  // allows clean retry.
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 512);
    SearchResult res;
    EXPECT_EQ(core::IndexError_NoMemory,
              target->search(VectorData{DenseVector{added_row.data()}}, qparam,
                             &res));
  }
  {
    SearchResult res;
    ASSERT_EQ(0, target->search(VectorData{DenseVector{added_row.data()}},
                                qparam, &res));
    EXPECT_FALSE(res.doc_list_.empty());
  }

  // Online single-row add() and streaming merge() encode via plain-heap
  // workspaces: leaving 48 KiB headroom (12 BP pages for concurrent writes,
  // strictly below the 64 KiB single-row normalized encode buffer) must
  // succeed without shared-pool encode denials.
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 48UL << 10);
    ASSERT_EQ(0, target->add(VectorData{DenseVector{added_row.data()}},
                             kInitCount));
    EXPECT_EQ(kInitCount + 1, target->get_doc_count());

    MergeOptions opts;
    opts.write_concurrency = 2;
    ASSERT_EQ(0, target->merge({extra_src}, {}, opts));
    EXPECT_EQ(kInitCount + 1 + kExtraCount, target->get_doc_count());
  }

  SearchResult res;
  ASSERT_EQ(0, target->search(VectorData{DenseVector{added_row.data()}}, qparam,
                              &res));
  EXPECT_FALSE(res.doc_list_.empty());

  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, init_src->close());
  ASSERT_EQ(0, extra_src->close());
}

TEST_F(SharedBuildInputTest,
       PqModelAndContextBudgetReleasedOnPublishCloseAndLiveWorker) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  auto &pool = ailego::MemoryLimitPool::get_instance();

  // 1) IVF publish releases the training quantizer before reopening the
  //    published file so headroom for a single model copy suffices.
  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kCount = 64;
  PqQuantizerParam pq_opq(32, 8, /*rotate=*/true);
  pq_opq.opq_iter = 1;
  pq_opq.opq_pq_iter = 1;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(1)
                       .with_quantizer_param(pq_opq)
                       .build();

  // Block dump once with a directory so build_stage_ reaches kBuilt with a
  // live training model (~576 KiB: 256 KiB codebook + 256 KiB OPQ + caches).
  const fs::path ivf_path = directory_ / "ivf_single_model_publish.ivf";
  ASSERT_TRUE(fs::create_directory(ivf_path));
  auto ivf = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_EQ(0, ivf->open(ailego::FileHelper::PathToUtf8(ivf_path), {bp, true}));
  for (uint32_t id = 0; id < kCount; ++id) {
    const auto row = make_row(kDim, id, 1.0F);
    ASSERT_EQ(0, ivf->add(VectorData{DenseVector{row.data()}}, id));
  }
  EXPECT_NE(0, ivf->train());
  EXPECT_FALSE(ivf->is_trained());
  ASSERT_TRUE(fs::remove(ivf_path));

  // With the training model still live on builder_/ivf_quantizer_, leave only
  // ~384 KiB of additional headroom (far below a second ~576 KiB model).
  // Releasing builder_ + ivf_quantizer_ after PublishDumpedIndex returns the
  // training model's ~576 KiB before load_streamer() restores the single copy.
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 384UL << 10);
    ASSERT_EQ(0, ivf->train());
    EXPECT_TRUE(ivf->is_trained());
  }

  // 2) Surviving worker thread queries IVF, then main thread closes IVF while
  //    keeping both the closed handle and the worker thread alive.
  {
    std::promise<void> searched, release_worker;
    auto release_fut = release_worker.get_future();
    std::thread worker([&] {
      auto qparam = std::make_shared<IVFQueryParam>();
      qparam->topk = 5;
      qparam->nprobe = 4;
      const auto q = make_row(kDim, 3, 1.0F);
      SearchResult res;
      EXPECT_EQ(0, ivf->search(VectorData{DenseVector{q.data()}}, qparam, &res));
      EXPECT_FALSE(res.doc_list_.empty());
      searched.set_value();
      release_fut.wait();
    });
    bool worker_released = false;
    AILEGO_DEFER([&] {
      if (!worker_released) {
        release_worker.set_value();
        worker_released = true;
      }
      if (worker.joinable()) worker.join();
    });
    searched.get_future().wait();

    ASSERT_EQ(0, ivf->close());
    // Closed handle `ivf` AND `worker` thread are both still alive.
    EXPECT_EQ(0u, pool.external_used());
    EXPECT_EQ(0u, pool.stats().page_used);

    // Reopen the exact same file with a fresh reader while closed handle stays
    // alive, using headroom for only one cold open (~1.25 MiB: > ~1.06 MiB
    // single open peak [~512 KiB serialized + ~576 KiB resident], < ~1.63 MiB
    // if the closed handle had kept its ~576 KiB model resident).
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, 1280UL << 10);
      auto reader = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_EQ(0, reader->open(ailego::FileHelper::PathToUtf8(ivf_path),
                                {bp, false, true}));
      auto qparam = std::make_shared<IVFQueryParam>();
      qparam->topk = 5;
      qparam->nprobe = 4;
      const auto q = make_row(kDim, 3, 1.0F);
      SearchResult res;
      ASSERT_EQ(0,
                reader->search(VectorData{DenseVector{q.data()}}, qparam, &res));
      EXPECT_FALSE(res.doc_list_.empty());
      ASSERT_EQ(0, reader->close());
    }
    // Reopen the closed handle itself and verify it still works.
    ASSERT_EQ(0, ivf->open(ailego::FileHelper::PathToUtf8(ivf_path),
                           {bp, false, true}));
    ASSERT_EQ(0, ivf->close());

    release_worker.set_value();
    worker_released = true;
    worker.join();
  }
  EXPECT_EQ(0u, pool.external_used());

  // 3) Same lifecycle check for HNSW PQ8+OPQ: surviving worker thread + closed
  //    handle alive -> external_used == 0, plus failed reopen preserves live
  //    reader.
  auto hnsw_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .with_m(8)
                        .with_ef_construction(16)
                        .with_quantizer_param(pq_opq)
                        .build();
  const fs::path hnsw_path = directory_ / "hnsw_close_release.idx";
  {
    auto flat_src = build_flat_source(directory_ / "hnsw_close_src.flat", kDim,
                                      kCount, 2.0F, mmap);
    auto hnsw = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_EQ(
        0, hnsw->open(ailego::FileHelper::PathToUtf8(hnsw_path), {bp, true}));
    ASSERT_EQ(0, hnsw->merge({flat_src}, {}));
    ASSERT_EQ(0, hnsw->flush());
    ASSERT_EQ(0, flat_src->close());

    std::promise<void> searched, release_worker;
    auto release_fut = release_worker.get_future();
    std::thread worker([&] {
      auto qparam = std::make_shared<HNSWQueryParam>();
      qparam->topk = 5;
      qparam->ef_search = 16;
      const auto q = make_row(kDim, 5, 2.0F);
      SearchResult res;
      EXPECT_EQ(0,
                hnsw->search(VectorData{DenseVector{q.data()}}, qparam, &res));
      EXPECT_FALSE(res.doc_list_.empty());
      searched.set_value();
      release_fut.wait();
    });
    searched.get_future().wait();

    // Failed reopen on live HNSW must preserve the active reader and session.
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, 64UL << 10);
      EXPECT_EQ(core::IndexError_NoMemory,
                hnsw->open(ailego::FileHelper::PathToUtf8(hnsw_path),
                           {bp, false, true}));
    }
    {
      auto qparam = std::make_shared<HNSWQueryParam>();
      qparam->topk = 5;
      qparam->ef_search = 16;
      const auto q = make_row(kDim, 5, 2.0F);
      SearchResult res;
      ASSERT_EQ(0,
                hnsw->search(VectorData{DenseVector{q.data()}}, qparam, &res));
      EXPECT_FALSE(res.doc_list_.empty());
    }

    ASSERT_EQ(0, hnsw->close());
    // Both `hnsw` handle and `worker` thread remain alive; all reservations
    // must be released.
    EXPECT_EQ(0u, pool.external_used());

    // Reopen closed HNSW handle and query cleanly.
    ASSERT_EQ(0, hnsw->open(ailego::FileHelper::PathToUtf8(hnsw_path),
                            {bp, false, true}));
    ASSERT_EQ(0, hnsw->close());

    release_worker.set_value();
    worker.join();
  }
  EXPECT_EQ(0u, pool.external_used());
}

TEST_F(SharedBuildInputTest,
       ThreeLayerBudgetSourceDecodeMaterializedSamplingAndTargetSvd) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kCount = 32;
  // Decoded row = 1 KiB; all_data = 32 KiB; OPQ 4d^2 = 2 MiB.
  static constexpr size_t kOpqSolverBytes =
      (4 * size_t{kDim} * kDim + kDim) * sizeof(double);  // ~2 MiB

  // Build a Buffer Pool HNSW PQ8 source that genuinely requires dequantization
  // during merge (cannot take ordinal zero-copy path).
  auto src_hnsw_param = HNSWIndexParamBuilder()
                            .with_data_type(DataType::DT_FP32)
                            .with_metric_type(MetricType::kL2sq)
                            .with_dimension(kDim)
                            .with_m(8)
                            .with_ef_construction(16)
                            .with_quantizer_param(PqQuantizerParam(32, 8))
                            .build();
  const fs::path src_flat_path = directory_ / "three_layer_src.flat";
  const fs::path src_hnsw_path = directory_ / "three_layer_src.hnsw";
  {
    auto flat = build_flat_source(src_flat_path, kDim, kCount, 1.0F, mmap);
    auto hnsw = IndexFactory::CreateAndInitIndex(*src_hnsw_param);
    ASSERT_EQ(
        0, hnsw->open(ailego::FileHelper::PathToUtf8(src_hnsw_path), {bp, true}));
    ASSERT_EQ(0, hnsw->merge({flat}, {}));
    ASSERT_EQ(0, hnsw->flush());
    ASSERT_EQ(0, hnsw->close());
    ASSERT_EQ(0, flat->close());
  }

  auto bp_pq_src = IndexFactory::CreateAndInitIndex(*src_hnsw_param);
  ASSERT_EQ(0, bp_pq_src->open(ailego::FileHelper::PathToUtf8(src_hnsw_path),
                               {bp, false, true}));

  PqQuantizerParam fast_pq_opq(32, 4, /*rotate=*/true);
  fast_pq_opq.fast_scan = true;
  fast_pq_opq.opq_iter = 1;
  fast_pq_opq.opq_pq_iter = 1;
  auto ivf_opq_param = IVFIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kDim)
                           .with_n_list(2)
                           .with_n_iters(1)
                           .with_quantizer_param(fast_pq_opq)
                           .build();

  // 1) Below 1 decoded row (< 1 KiB): rejected during source decode even for
  //    an MMAP target.
  {
    auto mmap_target = IndexFactory::CreateAndInitIndex(*ivf_opq_param);
    ASSERT_EQ(0, mmap_target->open(
                     ailego::FileHelper::PathToUtf8(
                         directory_ / "three_layer_decode_fail.ivf"),
                     {mmap, true}));
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 512);
    EXPECT_EQ(core::IndexError_NoMemory, mmap_target->merge({bp_pq_src}, {}));
    ASSERT_EQ(0, mmap_target->close());
  }

  // 2) Enough for source decode (~4 KiB) + IVF materialization (MMAP target),
  //    but below 32 KiB PQ all_data sampling copy: source sampling policy must
  //    survive IVF RandomAccessIndexHolder materialization and reject with
  //    IndexError_NoMemory.
  {
    auto mmap_target = IndexFactory::CreateAndInitIndex(*ivf_opq_param);
    ASSERT_EQ(0, mmap_target->open(
                     ailego::FileHelper::PathToUtf8(
                         directory_ / "three_layer_sample_fail.ivf"),
                     {mmap, true}));
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 24UL << 10);  // > decode, < 32 KiB sample
    EXPECT_EQ(core::IndexError_NoMemory, mmap_target->merge({bp_pq_src}, {}));
    ASSERT_EQ(0, mmap_target->close());
  }

  // 3) Enough for source decode + sampling + OPQ matrix + QR (~1.25 MiB),
  //    strictly below the ~2 MiB OPQ SVD solver (4d^2 * 8):
  //    - MMAP target succeeds (source budget does NOT leak to target SVD).
  //    - Buffer Pool overwrite target (non-paged) rejects at OPQ SVD with
  //      IndexError_NoMemory.
  constexpr size_t kMidBudget = 1280UL << 10;  // 1.25 MiB < 2 MiB SVD
  static_assert(kMidBudget < kOpqSolverBytes);
  {
    const fs::path mmap_dst = directory_ / "three_layer_mmap_ok.ivf";
    auto mmap_target = IndexFactory::CreateAndInitIndex(*ivf_opq_param);
    ASSERT_EQ(
        0, mmap_target->open(ailego::FileHelper::PathToUtf8(mmap_dst),
                             {mmap, true}));
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, kMidBudget);
    ASSERT_EQ(0, mmap_target->merge({bp_pq_src}, {}));
    EXPECT_TRUE(mmap_target->is_trained());
    ASSERT_EQ(0, mmap_target->close());
  }
  {
    const fs::path bp_overwrite_dst =
        directory_ / "three_layer_bp_overwrite.ivf";
    {
      std::ofstream touch(bp_overwrite_dst, std::ios::binary);
      touch << "existing-target";
    }
    auto bp_target = IndexFactory::CreateAndInitIndex(*ivf_opq_param);
    ASSERT_EQ(
        0, bp_target->open(ailego::FileHelper::PathToUtf8(bp_overwrite_dst),
                           {bp, true}));
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, kMidBudget);
    EXPECT_EQ(core::IndexError_NoMemory, bp_target->merge({bp_pq_src}, {}));
    EXPECT_FALSE(bp_target->is_trained());
    ASSERT_EQ(0, bp_target->close());
  }

  ASSERT_EQ(0, bp_pq_src->close());
}

TEST_F(SharedBuildInputTest,
       PqQueryLutBudgetEnforcedMeasuredAndReleasedOnLiveWorker) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kChunks = 32;
  static constexpr uint32_t kCount = 64;
  // L2, non-rotated, non-centered PQ8 query LUT = 32 * 256 * 4 = 32 KiB.
  static constexpr size_t kLutBytes = size_t{kChunks} * 256 * sizeof(float);
  auto &pool = ailego::MemoryLimitPool::get_instance();

  PqQuantizerParam plain_pq8(kChunks, 8, /*rotate=*/false);
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDim)
                       .with_n_list(2)
                       .with_n_iters(1)
                       .with_quantizer_param(plain_pq8)
                       .build();
  auto hnsw_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .with_m(8)
                        .with_ef_construction(16)
                        .with_quantizer_param(plain_pq8)
                        .build();

  const fs::path ivf_path = directory_ / "lut_plain_pq8.ivf";
  const fs::path hnsw_path = directory_ / "lut_plain_pq8.hnsw";
  const fs::path src_path = directory_ / "lut_plain_src.flat";
  {
    auto flat = build_flat_source(src_path, kDim, kCount, 1.0F, mmap);
    auto ivf_build = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_EQ(0, ivf_build->open(ailego::FileHelper::PathToUtf8(ivf_path),
                                 {mmap, true}));
    ASSERT_EQ(0, ivf_build->merge({flat}, {}));
    ASSERT_EQ(0, ivf_build->close());

    auto hnsw_build = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_EQ(0, hnsw_build->open(ailego::FileHelper::PathToUtf8(hnsw_path),
                                  {mmap, true}));
    ASSERT_EQ(0, hnsw_build->merge({flat}, {}));
    ASSERT_EQ(0, hnsw_build->flush());
    ASSERT_EQ(0, hnsw_build->close());
    ASSERT_EQ(0, flat->close());
  }

  auto verify_query_lut = [&](const BaseIndexParam &param, const fs::path &path,
                              const BaseIndexQueryParam::Pointer &qparam) {
    auto bp_reader = IndexFactory::CreateAndInitIndex(param);
    ASSERT_EQ(0, bp_reader->open(ailego::FileHelper::PathToUtf8(path),
                                 {bp, false, true}));
    auto mmap_reader = IndexFactory::CreateAndInitIndex(param);
    ASSERT_EQ(0, mmap_reader->open(ailego::FileHelper::PathToUtf8(path),
                                   {mmap, false, true}));
    const auto q = make_row(kDim, 7, 1.0F);

    // 1) Below 1 LUT (16 KiB < 32 KiB): Buffer Pool rejects with NoMemory,
    //    while MMAP succeeds under the exact same shared-pool headroom.
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, kLutBytes / 2);
      SearchResult bp_res;
      EXPECT_EQ(core::IndexError_NoMemory,
                bp_reader->search(VectorData{DenseVector{q.data()}}, qparam,
                                  &bp_res));
      SearchResult mmap_res;
      ASSERT_EQ(0, mmap_reader->search(VectorData{DenseVector{q.data()}},
                                       qparam, &mmap_res));
      EXPECT_FALSE(mmap_res.doc_list_.empty());
    }

    // 2) Run a warm-up query + a measured query on a surviving worker thread
    //    and observe pool.external_used() mid-scoring via IndexFilter:
    //    - Warm-up on the same worker initializes its per-thread storage
    //      scratch and idle query context before capturing baseline_external.
    //    - Measured query must charge >= 1 LUT and < 2 LUTs (no duplicate LUT
    //      copy).
    //    - After search() returns (worker thread still alive), external_used
    //      returns to the exact pre-query baseline (zero TLS LUT retention).
    size_t baseline_external = 0;
    size_t observed_external = 0;
    size_t filter_calls = 0;
    auto measured_qparam = qparam;
    auto filter = std::make_shared<IndexFilter>();
    filter->set([&](uint64_t) {
      ++filter_calls;
      observed_external = std::max(observed_external, pool.external_used());
      return false;
    });

    std::promise<void> done, release_worker;
    auto release_fut = release_worker.get_future();
    std::thread worker([&] {
      SearchResult warm;
      EXPECT_EQ(0, bp_reader->search(VectorData{DenseVector{q.data()}}, qparam,
                                     &warm));
      EXPECT_FALSE(warm.doc_list_.empty());
      baseline_external = pool.external_used();
      measured_qparam->filter = filter;
      SearchResult res;
      EXPECT_EQ(0, bp_reader->search(VectorData{DenseVector{q.data()}},
                                     measured_qparam, &res));
      EXPECT_FALSE(res.doc_list_.empty());
      done.set_value();
      release_fut.wait();
    });
    done.get_future().wait();

    EXPECT_GT(filter_calls, 0u);
    EXPECT_GE(observed_external, baseline_external + kLutBytes);
    EXPECT_LT(observed_external - baseline_external, 2 * kLutBytes);
    // Worker thread is still alive: query LUT reservation must have dropped to
    // zero immediately on return.
    EXPECT_EQ(baseline_external, pool.external_used());

    measured_qparam->filter.reset();
    ASSERT_EQ(0, bp_reader->close());
    ASSERT_EQ(0, mmap_reader->close());
    release_worker.set_value();
    worker.join();
    EXPECT_EQ(0u, pool.external_used());
  };

  auto ivf_q = std::make_shared<IVFQueryParam>();
  ivf_q->topk = 5;
  ivf_q->nprobe = 2;
  verify_query_lut(*ivf_param, ivf_path, ivf_q);

  auto hnsw_q = std::make_shared<HNSWQueryParam>();
  hnsw_q->topk = 5;
  hnsw_q->ef_search = 16;
  verify_query_lut(*hnsw_param, hnsw_path, hnsw_q);
}

TEST_F(SharedBuildInputTest, IvfPqColdReadPreservesNoMemoryAndCanRetry) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kDim = 256;
  auto param = IVFIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(kDim)
                   .with_n_list(2)
                   .with_n_iters(1)
                   .with_quantizer_param(PqQuantizerParam(kDim, 4, false))
                   .build();
  const auto path = ailego::FileHelper::PathToUtf8(directory_ / "cold.ivf");
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {mmap, true}));
  for (uint32_t id = 0; id < 640; ++id) {
    const auto row = make_row(kDim, id);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, index->train());
  ASSERT_EQ(0, index->close());

  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, reader->open(path, {bp, false, true}));
  auto query = std::make_shared<IVFQueryParam>();
  query->is_linear = true;
  query->topk = 5;
  const auto row = make_row(kDim, 7);
  const VectorData vector{DenseVector{row.data()}};
  SearchResult result;
  {
    // The 16 KiB LUT fits even during reservation. At least one list has
    // 320 codes, so its cold 10-block read requires 320 * 128 = 40 KiB.
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 36UL << 10);
    EXPECT_EQ(core::IndexError_NoMemory, reader->search(vector, query, &result));
    EXPECT_TRUE(result.doc_list_.empty());
  }
  ASSERT_EQ(0, reader->search(vector, query, &result));
  EXPECT_EQ(5U, result.doc_list_.size());
  ASSERT_EQ(0, reader->close());
}

TEST_F(SharedBuildInputTest, HnswPqReleasesQueryLutBeforeFlatRefinement) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kDim = 16384;
  constexpr uint32_t kChunks = 32;
  constexpr size_t kTopk = 3;
  auto flat = build_flat_source(directory_ / "refine.flat", kDim, 32, 1.0F, bp);
  auto param = HNSWIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(kDim)
                   .with_m(8)
                   .with_ef_construction(16)
                   .with_quantizer_param(PqQuantizerParam(kChunks, 8))
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(directory_ / "refine.hnsw");
  ASSERT_EQ(0, index->open(path, {bp, true}));
  ASSERT_EQ(0, index->merge({flat}, {}));
  ASSERT_EQ(0, index->flush());
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path, {bp, false, true}));

  auto refiner = std::make_shared<RefinerParam>();
  refiner->reference_index = flat;
  refiner->scale_factor_ = 4.0F;
  auto params = HNSWQueryParamBuilder()
                    .with_topk(kTopk)
                    .with_ef_search(16)
                    .with_refiner_param(refiner)
                    .build();
  const auto row = make_row(kDim, 0, 1.0F);
  const VectorData query{DenseVector{row.data()}};
  SearchResult expected;
  ASSERT_EQ(0, index->search(query, params, &expected));
  ASSERT_EQ(kTopk, expected.doc_list_.size());

  // Allow the 32 KiB PQ8 LUT (including its temporary reserve charge) or a
  // 64 KiB Flat row spanning multiple pages, but not both at the same time.
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 80UL << 10);
    SearchResult result;
    ASSERT_EQ(0, index->search(query, params, &result));
    ASSERT_EQ(kTopk, result.doc_list_.size());
    for (size_t i = 0; i < kTopk; ++i) {
      EXPECT_EQ(expected.doc_list_[i].key(), result.doc_list_[i].key());
      EXPECT_FLOAT_EQ(expected.doc_list_[i].score(),
                      result.doc_list_[i].score());
    }
  }
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 80UL << 10);
    std::array<int64_t, kTopk> ids{};
    std::array<float, kTopk> scores{};
    ASSERT_EQ(0, index->search_internal_ids(query, params, ids.data(),
                                            scores.data()));
    for (size_t i = 0; i < kTopk; ++i) {
      EXPECT_EQ(static_cast<int64_t>(expected.doc_list_[i].key()), ids[i]);
      EXPECT_FLOAT_EQ(expected.doc_list_[i].score(), scores[i]);
    }
  }
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, flat->close());
}

TEST_F(SharedBuildInputTest,
       HnswMergeContextFailureDoesNotHangAndEmptyFilterSkipsEncodeAdmission) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  // 1) Empty-after-filter Cosine Buffer Pool HNSW PQ merge skips encode
  //    pre-admission and succeeds under 512 B headroom, while allowing a single
  //    record rejects cleanly at pre-admission with IndexError_NoMemory.
  {
    static constexpr uint32_t kDim = 256;
    static constexpr uint32_t kInitCount = 32;
    static constexpr uint32_t kExtraCount = 16;
    auto hnsw_param = HNSWIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kCosine)
                          .with_dimension(kDim)
                          .with_m(8)
                          .with_ef_construction(16)
                          .with_quantizer_param(PqQuantizerParam(32, 8))
                          .build();
    auto init_src = build_flat_source(directory_ / "empty_filter_init.flat",
                                      kDim, kInitCount, 1.0F, mmap);
    auto extra_src = build_flat_source(directory_ / "empty_filter_extra.flat",
                                       kDim, kExtraCount, 2.0F, mmap);
    auto target = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(
                                  directory_ / "empty_filter_bp.hnsw"),
                              {bp, true}));
    ASSERT_EQ(0, target->merge({init_src}, {}));
    ASSERT_EQ(0, target->flush());
    ASSERT_EQ(kInitCount, target->get_doc_count());

    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 512);

    // Filter out every record: no writer context is allocated or started.
    IndexFilter filter_all;
    filter_all.set([](uint64_t) { return true; });
    MergeOptions opts;
    opts.write_concurrency = 2;
    EXPECT_EQ(0, target->merge({extra_src}, filter_all, opts));
    EXPECT_EQ(kInitCount, target->get_doc_count());

    filler = {};
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, init_src->close());
    ASSERT_EQ(0, extra_src->close());
  }

  // 2) Single-worker merge with > queue capacity (1100 > 1000) records when
  //    target create_context_with_status() fails (both returning NoMemory and
  //    throwing std::bad_alloc): must return IndexError_NoMemory promptly
  //    without hanging the producer.
  {
    class FailingContextStreamer : public core::IndexStreamer {
     public:
      FailingContextStreamer(core::IndexStreamer::Pointer inner,
                             bool throw_bad_alloc)
          : inner_(std::move(inner)), throw_bad_alloc_(throw_bad_alloc) {}

      int init(const core::IndexMeta &m, const ailego::Params &p) override {
        return inner_->init(m, p);
      }
      int cleanup() override {
        return inner_->cleanup();
      }
      int open(core::IndexStorage::Pointer stg) override {
        return inner_->open(std::move(stg));
      }
      int flush(uint64_t cp) override {
        return inner_->flush(cp);
      }
      int close() override {
        return inner_->close();
      }
      int dump(const core::IndexDumper::Pointer &dumper) override {
        return inner_->dump(dumper);
      }
      Context::Pointer create_context() const override {
        if (throw_bad_alloc_) throw std::bad_alloc();
        return nullptr;
      }
      int create_context_with_status(Context::Pointer &ctx) const override {
        ctx.reset();
        if (throw_bad_alloc_) throw std::bad_alloc();
        return core::IndexError_NoMemory;
      }
      core::IndexProvider::Pointer create_provider() const override {
        return inner_->create_provider();
      }
      int add_impl(uint64_t pkey, const void *q,
                   const core::IndexQueryMeta &qmeta,
                   Context::Pointer &ctx) override {
        return inner_->add_impl(pkey, q, qmeta, ctx);
      }
      int add_with_id_impl(uint32_t id, const void *q,
                           const core::IndexQueryMeta &qmeta,
                           Context::Pointer &ctx) override {
        return inner_->add_with_id_impl(id, q, qmeta, ctx);
      }
      int search_impl(const void *q, const core::IndexQueryMeta &qmeta,
                      Context::Pointer &ctx) const override {
        return inner_->search_impl(q, qmeta, ctx);
      }
      int search_impl(const void *q, const core::IndexQueryMeta &qmeta,
                      uint32_t count, Context::Pointer &ctx) const override {
        return inner_->search_impl(q, qmeta, count, ctx);
      }
      int search_bf_impl(const void *q, const core::IndexQueryMeta &qmeta,
                         Context::Pointer &ctx) const override {
        return inner_->search_bf_impl(q, qmeta, ctx);
      }
      int search_bf_impl(const void *q, const core::IndexQueryMeta &qmeta,
                         uint32_t count, Context::Pointer &ctx) const override {
        return inner_->search_bf_impl(q, qmeta, count, ctx);
      }
      int search_bf_by_p_keys_impl(const void *q,
                                   const std::vector<std::vector<uint64_t>> &k,
                                   const core::IndexQueryMeta &qmeta,
                                   Context::Pointer &ctx) const override {
        return inner_->search_bf_by_p_keys_impl(q, k, qmeta, ctx);
      }
      int search_bf_by_p_keys_impl(const void *q,
                                   const std::vector<std::vector<uint64_t>> &k,
                                   const core::IndexQueryMeta &qmeta,
                                   uint32_t count,
                                   Context::Pointer &ctx) const override {
        return inner_->search_bf_by_p_keys_impl(q, k, qmeta, count, ctx);
      }
      const Stats &stats() const override {
        return inner_->stats();
      }
      const core::IndexMeta &meta() const override {
        return inner_->meta();
      }

     private:
      core::IndexStreamer::Pointer inner_;
      bool throw_bad_alloc_{false};
    };

    static constexpr uint32_t kDim = 8;
    static constexpr uint32_t kOverQueueCount = 1100;
    auto big_src = build_flat_source(directory_ / "ctx_fail_src.flat", kDim,
                                     kOverQueueCount, 1.0F, mmap);
    auto hnsw_param = HNSWIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDim)
                          .with_m(8)
                          .with_ef_construction(16)
                          .build();
    auto target = IndexFactory::CreateAndInitIndex(*hnsw_param);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(
                                  directory_ / "ctx_fail_dst.hnsw"),
                              {mmap, true}));

    for (bool throw_bad_alloc : {false, true}) {
      SCOPED_TRACE(throw_bad_alloc);
      auto reducer =
          core::IndexFactory::CreateStreamerReducer("MixedStreamerReducer");
      ASSERT_NE(nullptr, reducer);
      ailego::ThreadPool reduce_pool(1, false);
      reducer->set_thread_pool(&reduce_pool);
      ailego::Params rparams;
      rparams.set(core::PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1u);
      ASSERT_EQ(0, reducer->init(rparams));
      auto failing_target = std::make_shared<FailingContextStreamer>(
          target->index_searcher(), throw_bad_alloc);
      const core::IndexQueryMeta orig_meta(core::IndexMeta::DT_FP32, kDim);
      ASSERT_EQ(0, reducer->set_target_streamer_wiht_info(
                       nullptr, failing_target, nullptr, nullptr, orig_meta,
                       nullptr));
      ASSERT_EQ(0, reducer->feed_streamer_with_reformer(
                       big_src->index_searcher(), nullptr, nullptr));

      auto fut = std::async(std::launch::async, [&] {
        return reducer->reduce(core::IndexFilter{});
      });
      ASSERT_EQ(std::future_status::ready,
                fut.wait_for(std::chrono::seconds(5)))
          << "Producer hung waiting on mt_list_ after create_context failure";
      EXPECT_EQ(core::IndexError_NoMemory, fut.get());
      EXPECT_EQ(0u, target->get_doc_count());
    }

    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, big_src->close());
  }
}

TEST_F(SharedBuildInputTest,
       MmapHnswStreamingMergeUsesHeapDecodeWhileBuilderKeepsBudget) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kInitCount = 8;
  static constexpr uint32_t kFlatCount = 4;
  static constexpr uint32_t kSrcCount = 32;

  auto build_mmap_hnsw_target = [&](const fs::path &path, uint32_t dim) {
    auto mmap_hnsw_param = HNSWIndexParamBuilder()
                               .with_data_type(DataType::DT_FP32)
                               .with_metric_type(MetricType::kL2sq)
                               .with_dimension(dim)
                               .with_m(8)
                               .with_ef_construction(16)
                               .build();
    auto target = IndexFactory::CreateAndInitIndex(*mmap_hnsw_param);
    EXPECT_NE(nullptr, target);
    EXPECT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(path),
                              {mmap, true}));
    for (uint32_t id = 0; id < kInitCount; ++id) {
      const auto row = make_row(dim, id, 0.5F);
      EXPECT_EQ(0, target->add(VectorData{DenseVector{row.data()}}, id));
    }
    EXPECT_EQ(kInitCount, target->get_doc_count());
    return target;
  };

  // Part A: Original 44-doc repro without OPQ (2048-dim, 64 chunks).
  // Under 6 KiB cold headroom (below the 8 KiB decoded FP32 row), merging
  // MMAP Flat (4 docs) followed by Buffer Pool PQ8 (32 docs) into an 8-doc
  // MMAP HNSW target succeeds on the first call with 44 docs.
  {
    static constexpr uint32_t kDim = 2048;
    static constexpr uint32_t kChunks = 64;
    PqQuantizerParam plain_pq8(kChunks, 8, /*rotate=*/false);
    auto bp_pq_param = HNSWIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kDim)
                           .with_m(8)
                           .with_ef_construction(16)
                           .with_quantizer_param(plain_pq8)
                           .build();
    const fs::path bp_pq_path = directory_ / "decode_no_opq_src.hnsw";
    {
      auto seed = build_flat_source(directory_ / "decode_no_opq_seed.flat", kDim,
                                    kSrcCount, 1.0F, mmap);
      auto src_build = IndexFactory::CreateAndInitIndex(*bp_pq_param);
      ASSERT_EQ(0, src_build->open(ailego::FileHelper::PathToUtf8(bp_pq_path),
                                   {bp, true}));
      ASSERT_EQ(0, src_build->merge({seed}, {}));
      ASSERT_EQ(0, src_build->flush());
      ASSERT_EQ(0, src_build->close());
      ASSERT_EQ(0, seed->close());
    }

    auto flat_src = build_flat_source(directory_ / "decode_no_opq_first.flat",
                                      kDim, kFlatCount, 0.25F, mmap);
    auto bp_pq_src = IndexFactory::CreateAndInitIndex(*bp_pq_param);
    ASSERT_EQ(0, bp_pq_src->open(ailego::FileHelper::PathToUtf8(bp_pq_path),
                                 {bp, false, true}));
    auto mmap_target =
        build_mmap_hnsw_target(directory_ / "decode_no_opq_dst.hnsw", kDim);

    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, 6UL << 10);
      EXPECT_EQ(0, mmap_target->merge({flat_src, bp_pq_src}, {}));
      EXPECT_EQ(kInitCount + kFlatCount + kSrcCount,
                mmap_target->get_doc_count());
    }

    ASSERT_EQ(0, mmap_target->close());
    ASSERT_EQ(0, bp_pq_src->close());
    ASSERT_EQ(0, flat_src->close());
  }

  // Part B: Independent 768-dim OPQ fixture (SVD reservation ~18.9 MiB < 64 MiB
  // test pool; decoded output = 3 KiB, OPQ inverse-rotation scratch = 3 KiB).
  // Under independent 5 KiB cold-read headroom:
  //   1) Raw source PQ page is readable (4 KiB page fits inside 5 KiB);
  //   2) Builder path (MMAP IVF merge) rejects with IndexError_NoMemory when
  //      admitting the budgeted decode output buffer (6,146 B > remaining 1 KiB);
  //   3) Streaming merge (MMAP Flat + BP PQ8+OPQ -> MMAP HNSW) succeeds on the
  //      first call with 44 docs using plain-heap decode + OPQ workspace.
  {
    static constexpr uint32_t kOpqDim = 768;
    static constexpr uint32_t kOpqChunks = 16;
    static constexpr size_t kColdHeadroom = 5UL << 10;

    PqQuantizerParam opq_pq8(kOpqChunks, 8, /*rotate=*/true);
    opq_pq8.opq_iter = 1;
    auto bp_opq_param = HNSWIndexParamBuilder()
                            .with_data_type(DataType::DT_FP32)
                            .with_metric_type(MetricType::kL2sq)
                            .with_dimension(kOpqDim)
                            .with_m(8)
                            .with_ef_construction(16)
                            .with_quantizer_param(opq_pq8)
                            .build();
    const fs::path bp_opq_path = directory_ / "decode_opq_src.hnsw";
    {
      auto seed = build_flat_source(directory_ / "decode_opq_seed.flat",
                                    kOpqDim, kSrcCount, 1.0F, mmap);
      auto src_build = IndexFactory::CreateAndInitIndex(*bp_opq_param);
      ASSERT_EQ(0, src_build->open(ailego::FileHelper::PathToUtf8(bp_opq_path),
                                   {bp, true}));
      ASSERT_EQ(0, src_build->merge({seed}, {}));
      ASSERT_EQ(0, src_build->flush());
      ASSERT_EQ(0, src_build->close());
      ASSERT_EQ(0, seed->close());
    }

    auto bp_opq_src = IndexFactory::CreateAndInitIndex(*bp_opq_param);
    ASSERT_EQ(0, bp_opq_src->open(ailego::FileHelper::PathToUtf8(bp_opq_path),
                                  {bp, false, true}));
    std::string rotate_type;
    ASSERT_TRUE(bp_opq_src->index_searcher()
                    ->meta()
                    .quantizer_params()
                    .get("rotate_type", &rotate_type));
    EXPECT_EQ("opq", rotate_type);

    // 1) Independent 5 KiB cold-read pre-check: confirm the raw source PQ row
    //    is readable (HNSW iterator does not override status(), so check
    //    provider/iterator/is_valid/data() directly).
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, kColdHeadroom);
      auto provider = bp_opq_src->index_searcher()->create_provider();
      ASSERT_NE(nullptr, provider);
      auto iter = provider->create_iterator();
      ASSERT_NE(nullptr, iter);
      ASSERT_TRUE(iter->is_valid());
      ASSERT_NE(nullptr, iter->data());
    }

    // 2) Independent 5 KiB cold-read builder check: MMAP IVF merge reads the
    //    same BP PQ8+OPQ source through MergedProviderIndexHolder and rejects
    //    at budgeted decode output reservation with IndexError_NoMemory.
    {
      auto ivf_param = IVFIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kOpqDim)
                           .with_n_list(4)
                           .with_n_iters(2)
                           .build();
      auto ivf_target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_EQ(0, ivf_target->open(ailego::FileHelper::PathToUtf8(
                                        directory_ / "decode_opq_builder.ivf"),
                                    {mmap, true}));
      {
        ailego::MemoryReservation filler;
        reserve_native_headroom(&filler, kColdHeadroom);
        EXPECT_EQ(core::IndexError_NoMemory,
                  ivf_target->merge({bp_opq_src}, {}));
      }
      ASSERT_EQ(0, ivf_target->close());
    }

    // 3) Independent 5 KiB cold-read streaming merge: MMAP Flat (4 docs) +
    //    BP PQ8+OPQ (32 docs) into 8-doc MMAP HNSW succeeds directly with 44.
    {
      auto flat_opq_src = build_flat_source(
          directory_ / "decode_opq_first.flat", kOpqDim, kFlatCount, 0.25F,
          mmap);
      auto mmap_opq_target = build_mmap_hnsw_target(
          directory_ / "decode_opq_dst.hnsw", kOpqDim);
      {
        ailego::MemoryReservation filler;
        reserve_native_headroom(&filler, kColdHeadroom);
        EXPECT_EQ(0, mmap_opq_target->merge({flat_opq_src, bp_opq_src}, {}));
        EXPECT_EQ(kInitCount + kFlatCount + kSrcCount,
                  mmap_opq_target->get_doc_count());
      }
      ASSERT_EQ(0, mmap_opq_target->close());
      ASSERT_EQ(0, flat_opq_src->close());
    }

    ASSERT_EQ(0, bp_opq_src->close());
  }
}

TEST_F(SharedBuildInputTest,
       MixedMergeCosineIvfKmeansFallbackHandlesFailureAndRetries) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kCount = 48;

  // Buffer Pool HNSW PQ8 source merged into MMAP Cosine IVF PQ8 target.
  // Cosine Turbo IVF selects KmeansCluster -> StratifiedClusterTrainer
  // IndexFeatures + mount() fallback with source budget=true, target=false.
  PqQuantizerParam pq8(32, 8, /*rotate=*/false);
  auto src_param = HNSWIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kCosine)
                       .with_dimension(kDim)
                       .with_m(8)
                       .with_ef_construction(16)
                       .with_quantizer_param(pq8)
                       .build();
  const fs::path src_path = directory_ / "cosine_fallback_src.hnsw";
  {
    auto flat = build_flat_source(directory_ / "cosine_fallback_seed.flat",
                                  kDim, kCount, 1.0F, mmap);
    auto hnsw = IndexFactory::CreateAndInitIndex(*src_param);
    ASSERT_EQ(
        0, hnsw->open(ailego::FileHelper::PathToUtf8(src_path), {bp, true}));
    ASSERT_EQ(0, hnsw->merge({flat}, {}));
    ASSERT_EQ(0, hnsw->flush());
    ASSERT_EQ(0, hnsw->close());
    ASSERT_EQ(0, flat->close());
  }

  auto bp_src = IndexFactory::CreateAndInitIndex(*src_param);
  ASSERT_EQ(
      0, bp_src->open(ailego::FileHelper::PathToUtf8(src_path), {bp, false, true}));

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kCosine)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .with_n_iters(2)
                       .with_quantizer_param(pq8)
                       .build();
  const fs::path dst_path = directory_ / "cosine_fallback_dst.ivf";
  auto mmap_target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_EQ(
      0, mmap_target->open(ailego::FileHelper::PathToUtf8(dst_path),
                           {mmap, true}));

  // 1) Under tight headroom (24 KiB < 48 KiB BudgetedCompactIndexFeatures
  //    fallback materialization), merge fails cleanly with IndexError_NoMemory
  //    and does not terminate during fallback guard cleanup.
  {
    ailego::MemoryReservation filler;
    reserve_native_headroom(&filler, 24UL << 10);
    EXPECT_EQ(core::IndexError_NoMemory, mmap_target->merge({bp_src}, {}));
    EXPECT_FALSE(mmap_target->is_trained());
  }

  // 2) Retry on the same target with headroom restored: succeeds and queries.
  ASSERT_EQ(0, mmap_target->merge({bp_src}, {}));
  EXPECT_TRUE(mmap_target->is_trained());
  auto qparam = std::make_shared<IVFQueryParam>();
  qparam->topk = 5;
  qparam->nprobe = 2;
  const auto q = make_row(kDim, 3, 1.0F);
  SearchResult res;
  ASSERT_EQ(0, mmap_target->search(VectorData{DenseVector{q.data()}}, qparam,
                                   &res));
  EXPECT_FALSE(res.doc_list_.empty());

  ASSERT_EQ(0, mmap_target->close());
  ASSERT_EQ(0, bp_src->close());
}

TEST_F(SharedBuildInputTest,
       FilteredHeterogeneousSourceDoesNotBlockSameLayoutMerge) {
  using namespace core_interface;
  static constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  static constexpr uint32_t kDim = 16384;
  static constexpr size_t kHeadroom = 48UL << 10;

  auto int8_param = HNSWIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDim)
                        .with_m(8)
                        .with_ef_construction(16)
                        .with_quantizer_param(QuantizerParam(QuantizerType::kInt8))
                        .build();

  auto make_int8_index = [&](const fs::path &path,
                             StorageOptions::StorageType storage_type,
                             bool reopen_read_only, float base) {
    auto idx = IndexFactory::CreateAndInitIndex(*int8_param);
    EXPECT_NE(nullptr, idx);
    const std::string utf8 = ailego::FileHelper::PathToUtf8(path);
    EXPECT_EQ(0, idx->open(utf8, {storage_type, true}));
    const auto row = make_row(kDim, 0, base);
    EXPECT_EQ(0, idx->add(VectorData{DenseVector{row.data()}}, 0));
    EXPECT_EQ(0, idx->flush());
    if (reopen_read_only) {
      EXPECT_EQ(0, idx->close());
      EXPECT_EQ(0, idx->open(utf8, {storage_type, false, true}));
    }
    return idx;
  };

  auto same_src =
      make_int8_index(directory_ / "p2_1_same_src.hnsw", mmap, true, 2.0F);
  auto fp32_src =
      build_flat_source(directory_ / "p2_1_fp32_src.flat", kDim, 2, 3.0F, mmap);

  // Filter out all records belonging to the second (heterogeneous FP32) source
  // (global ids >= 1), keeping the single record from the same-layout source
  // (global id == 0).
  IndexFilter filter_second_source;
  filter_second_source.set([](uint64_t key) { return key >= 1u; });

  // 1) Public HNSWIndex::merge() with write_concurrency = 10 under 48 KiB.
  {
    auto target_copy =
        make_int8_index(directory_ / "p2_1_pub_copy.hnsw", bp, false, 1.0F);
    auto target_mixed =
        make_int8_index(directory_ / "p2_1_pub_mixed.hnsw", bp, false, 1.0F);
    ASSERT_EQ(1u, target_copy->get_doc_count());
    ASSERT_EQ(1u, target_mixed->get_doc_count());

    MergeOptions opts;
    opts.write_concurrency = 10;

    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, kHeadroom);
      EXPECT_EQ(0, target_copy->merge({same_src}, {}, opts));
      EXPECT_EQ(2u, target_copy->get_doc_count());
    }
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, kHeadroom);
      EXPECT_EQ(0, target_mixed->merge({same_src, fp32_src},
                                       filter_second_source, opts));
      EXPECT_EQ(2u, target_mixed->get_doc_count());
    }

    ASSERT_EQ(0, target_copy->close());
    ASSERT_EQ(0, target_mixed->close());
  }

  // 2) Hardware-concurrency-independent MixedStreamerReducer test:
  //    ThreadPool(1) with NUM_OF_ADD_THREADS = 4, explicit budgeted target
  //    Int8Quantizer and matching source Int8Quantizer for raw-code copy.
  {
    auto make_int8_quantizer = [&](const core::IndexMeta &meta, bool budget) {
      auto q = core::IndexFactory::CreateQuantizer("Int8Quantizer");
      EXPECT_NE(nullptr, q);
      core::IndexMeta input_meta(core::IndexMeta::DataType::DT_FP32, kDim);
      input_meta.set_metric(meta.metric_name(), 0, meta.metric_params());
      ailego::Params qparams;
      EXPECT_EQ(0, q->init(input_meta, qparams));
      EXPECT_EQ(0, q->set_budget_memory(budget));
      return q;
    };

    auto target_copy =
        make_int8_index(directory_ / "p2_1_red_copy.hnsw", bp, false, 1.0F);
    auto target_mixed =
        make_int8_index(directory_ / "p2_1_red_mixed.hnsw", bp, false, 1.0F);
    ASSERT_EQ(1u, target_copy->get_doc_count());
    ASSERT_EQ(1u, target_mixed->get_doc_count());

    auto target_q =
        make_int8_quantizer(target_copy->index_searcher()->meta(), true);
    auto src_q =
        make_int8_quantizer(same_src->index_searcher()->meta(), false);
    const core::IndexQueryMeta orig_meta(core::IndexMeta::DT_FP32, kDim);

    auto run_reducer = [&](const Index::Pointer &target, bool include_fp32) {
      auto reducer =
          core::IndexFactory::CreateStreamerReducer("MixedStreamerReducer");
      EXPECT_NE(nullptr, reducer);
      ailego::ThreadPool pool(1, false);
      reducer->set_thread_pool(&pool);
      ailego::Params rparams;
      rparams.set(core::PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 4u);
      EXPECT_EQ(0, reducer->init(rparams));
      EXPECT_EQ(0, reducer->set_target_streamer_wiht_info(
                       nullptr, target->index_searcher(), nullptr, nullptr,
                       orig_meta, target_q));
      EXPECT_EQ(0, reducer->feed_streamer_with_reformer(
                       same_src->index_searcher(), nullptr, src_q));
      if (include_fp32) {
        EXPECT_EQ(0, reducer->feed_streamer_with_reformer(
                         fp32_src->index_searcher(), nullptr, nullptr));
      }
      return reducer->reduce(include_fp32 ? filter_second_source
                                          : core::IndexFilter{});
    };

    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, kHeadroom);
      EXPECT_EQ(0, run_reducer(target_copy, false));
      EXPECT_EQ(2u, target_copy->get_doc_count());
    }
    {
      ailego::MemoryReservation filler;
      reserve_native_headroom(&filler, kHeadroom);
      EXPECT_EQ(0, run_reducer(target_mixed, true));
      EXPECT_EQ(2u, target_mixed->get_doc_count());
    }

    ASSERT_EQ(0, target_copy->close());
    ASSERT_EQ(0, target_mixed->close());
  }

  ASSERT_EQ(0, same_src->close());
  ASSERT_EQ(0, fp32_src->close());
}

}  // namespace
}  // namespace zvec
