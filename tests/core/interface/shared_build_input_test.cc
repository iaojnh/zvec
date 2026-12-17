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

  using StorageType = core_interface::StorageOptions::StorageType;
  static constexpr auto kMmap = StorageType::kMMAP;
  static constexpr auto kBufferPool = StorageType::kBufferPool;

  struct Probe : core_interface::IVFIndex {
    using core_interface::Index::QueryContext;
  };

  // Drop evictable pages before measuring the budget left for this operation.
  static ailego::MemoryReservation leave_headroom(size_t bytes) {
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const auto capacity = ailego::PoolPayloadBudget::get_instance().capacity();
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(capacity);
    const size_t available = pool.available();
    ailego::MemoryReservation filler;
    EXPECT_GT(available, bytes);
    if (available > bytes) {
      EXPECT_NO_THROW(filler.add(available - bytes));
    }
    return filler;
  }

  std::string index_path(const std::string &name) const {
    return ailego::FileHelper::PathToUtf8(directory_ / name);
  }

  static void add_rows(core_interface::Index &index, uint32_t dim,
                       uint32_t count, float base = 0.0F) {
    using namespace core_interface;
    for (uint32_t id = 0; id < count; ++id) {
      const auto row = make_row(dim, id, base);
      ASSERT_EQ(0, index.add(VectorData{DenseVector{row.data()}}, id));
    }
  }

  static auto ivf_builder(uint32_t dim, uint32_t lists = 2) {
    using namespace core_interface;
    return IVFIndexParamBuilder()
        .with_data_type(DataType::DT_FP32)
        .with_metric_type(MetricType::kL2sq)
        .with_dimension(dim)
        .with_n_list(lists);
  }

  static auto hnsw_builder(uint32_t dim) {
    using namespace core_interface;
    return HNSWIndexParamBuilder()
        .with_data_type(DataType::DT_FP32)
        .with_metric_type(MetricType::kL2sq)
        .with_dimension(dim)
        .with_m(8)
        .with_ef_construction(16);
  }

  core_interface::Index::Pointer build_pq_source(
      uint32_t dim, uint32_t count, uint32_t chunks,
      core_interface::MetricType metric) {
    using namespace core_interface;
    auto param = hnsw_builder(dim)
                     .with_metric_type(metric)
                     .with_quantizer_param(PqQuantizerParam(chunks, 8))
                     .build();
    const auto path = index_path("src.hnsw");
    auto flat =
        build_flat_source(directory_ / "seed.flat", dim, count, 1.0F, kMmap);
    auto writer = IndexFactory::CreateAndInitIndex(*param);
    EXPECT_EQ(0, writer->open(path, {kBufferPool, true}));
    EXPECT_EQ(0, writer->merge({flat}, {}));
    EXPECT_EQ(0, writer->flush());
    EXPECT_EQ(0, writer->close());
    EXPECT_EQ(0, flat->close());
    auto reader = IndexFactory::CreateAndInitIndex(*param);
    EXPECT_EQ(0, reader->open(path, {kBufferPool, false, true}));
    return reader;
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
  constexpr uint32_t kDim = 512;
  constexpr uint32_t kCount = 32;
  auto original = build_flat_source(directory_ / "original.flat", kDim, kCount,
                                    1.0F, kMmap);
  auto replacement = build_flat_source(directory_ / "replacement.flat", kDim,
                                       kCount, 100.0F, kMmap);
  PqQuantizerParam pq(32, 4, /*rotate=*/true);
  pq.opq_iter = 1;
  pq.opq_pq_iter = 1;
  auto param =
      ivf_builder(kDim).with_n_iters(1).with_quantizer_param(pq).build();
  const auto path = directory_ / "pending.ivf";
  ASSERT_TRUE(fs::create_directory(path));
  auto target = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(path),
                            {kBufferPool, true}));
  ASSERT_EQ(core::IndexError_CreateFile, target->merge({original}, {}));
  {
    // Allow the replacement to start training but deny its 8 MiB OPQ solver.
    auto filler = leave_headroom(6UL << 20);
    ASSERT_EQ(core::IndexError_NoMemory, target->merge({replacement}, {}));
  }
  ASSERT_TRUE(fs::remove(path));
  {
    // The serialized model and the restored reader each need over 1 MiB.
    // Publishing must release the training model to fit both.
    auto filler = leave_headroom(1536UL << 10);
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
  }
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
  // IVF releases the 4 x 16 float query table before result collection.
  // Even after that release, 128 bytes plus the table cannot hold one row.
  constexpr uint32_t kDim = 128;
  auto source =
      build_flat_source(directory_ / "opq.flat", kDim, 32, 1.0F, kMmap);
  PqQuantizerParam pq(4, 4, /*rotate=*/true);
  pq.opq_iter = 1;
  pq.opq_pq_iter = 1;
  auto ivf_param = ivf_builder(kDim).with_quantizer_param(pq).build();
  auto hnsw_param = hnsw_builder(kDim).with_quantizer_param(pq).build();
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
      auto filler = leave_headroom(128);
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
  ASSERT_EQ(0, ivf->open(index_path("opq.ivf"), {kMmap, true}));
  ASSERT_EQ(0, ivf->merge({source}, {}));
  auto streamer =
      std::static_pointer_cast<core::IVFStreamer>(ivf->index_searcher());
  ASSERT_EQ(0, streamer->quantizer()->set_budget_memory(true));
  check(*ivf, std::make_shared<IVFQueryParam>());
  ASSERT_EQ(0, hnsw->open(index_path("opq.hnsw"), {kMmap, true}));
  ASSERT_EQ(0, hnsw->merge({source}, {}));
  ASSERT_EQ(0, hnsw->turbo_quantizer_->set_budget_memory(true));
  check(*hnsw, std::make_shared<HNSWQueryParam>());
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest, BufferPoolWorkersKeepOnlyLastIdleContext) {
  using namespace core_interface;
  constexpr uint32_t kDim = 16;
  auto ivf = IndexFactory::CreateAndInitIndex(*ivf_builder(kDim).build());
  auto hnsw = IndexFactory::CreateAndInitIndex(*hnsw_builder(kDim).build());
  for (const auto &index : {ivf, hnsw}) {
    const auto path = index_path(index == ivf ? "reader.ivf" : "reader.hnsw");
    ASSERT_EQ(0, index->open(path, {kBufferPool, true}));
    ASSERT_NO_FATAL_FAILURE(add_rows(*index, kDim, 16));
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
  auto a = IndexFactory::CreateAndInitIndex(*ivf_builder(16, 4).build());
  auto b = IndexFactory::CreateAndInitIndex(*ivf_builder(32, 4).build());
  ASSERT_EQ(0, a->open(index_path("16.ivf"), {kBufferPool, true}));
  ASSERT_NO_FATAL_FAILURE(add_rows(*a, 16, 32));
  ASSERT_EQ(0, a->train());
  ASSERT_EQ(0, b->open(index_path("32.ivf"), {kBufferPool, true}));
  ASSERT_NO_FATAL_FAILURE(add_rows(*b, 32, 64));
  ASSERT_EQ(0, b->train());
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

#if DISKANN_SUPPORTED
TEST_F(SharedBuildInputTest, DiskAnnMmapBuildAndReopenUnderLowPoolBudget) {
  using namespace core_interface;
  constexpr uint32_t kDim = 128;
  constexpr uint32_t kCount = 64;
  auto param = DiskAnnIndexParamBuilder()
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(kDim)
                   .with_max_degree(8)
                   .with_list_size(16)
                   .build();
  const auto path = index_path("diskann.idx");
  ailego::MemoryReservation filler;
  reserve_all_except(&filler, 6UL << 10);
  auto target = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, target->open(path, {kMmap, true}));
  ASSERT_NO_FATAL_FAILURE(add_rows(*target, kDim, kCount, 3.0F));
  ASSERT_EQ(0, target->train());
  ASSERT_EQ(0, target->close());

  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, reader->open(path, {kMmap, false, true}));
  auto qparam = std::make_shared<DiskAnnQueryParam>();
  qparam->topk = 5;
  qparam->list_size = 16;
  const auto query = make_row(kDim, 5, 3.0F);
  SearchResult result;
  ASSERT_EQ(0, reader->search(VectorData{DenseVector{query.data()}}, qparam,
                              &result));
  EXPECT_FALSE(result.doc_list_.empty());
  ASSERT_EQ(0, reader->close());
}
#endif

TEST_F(SharedBuildInputTest, BufferPoolHnswPqTrainingBudget) {
  using namespace core_interface;
  auto check = [&](const PqQuantizerParam &pq, uint32_t dim, uint32_t count,
                   size_t headroom) {
    const auto name = "pq" + std::to_string(pq.num_bits) + "_" +
                      std::to_string(count) + "_" + std::to_string(headroom);
    SCOPED_TRACE(name);
    auto source = build_flat_source(directory_ / (name + ".flat"), dim, count,
                                    1.0F, kBufferPool);
    auto param = hnsw_builder(dim).with_quantizer_param(pq).build();
    const auto path = index_path(name + ".hnsw");
    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(path, {kBufferPool, true}));
    {
      auto filler = leave_headroom(headroom);
      ASSERT_EQ(0, target->merge({source}, {}));
      ASSERT_EQ(count, target->get_doc_count());
      ASSERT_EQ(0, target->flush());
    }
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());
    // A writable reopen and add must fit without a full SDC table.
    const auto row = make_row(dim, 3, 1.0F);
    auto writer = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, writer);
    auto filler = leave_headroom(10UL << 20);
    ASSERT_EQ(0, writer->open(path, {kBufferPool, false}));
    ASSERT_EQ(0, writer->add(VectorData{DenseVector{row.data()}}, count));
    EXPECT_EQ(count + 1, writer->get_doc_count());
    ASSERT_EQ(0, writer->close());
  };

  // Page the 16 MiB sample, then exercise PQ8 without its 16 MiB SDC table.
  check(PqQuantizerParam(16, 4), 1024, 4096, 12UL << 20);
  // With room for scratch metadata only, training must fall back to the heap.
  const size_t metadata =
      ailego::VecBufferPool::metadata_bytes_for_page_count(1, true);
  check(PqQuantizerParam(64, 8), 128, 512, metadata);
}

TEST_F(SharedBuildInputTest, HnswPqStreamsWritesUnderTightBudget) {
  using namespace core_interface;
  // 16384-dim Cosine PQ8: normalized single-row encode scratch is 64 KiB,
  // whereas each stored PQ8+norm code is only 36 bytes.
  static constexpr uint32_t kDim = 16384;
  static constexpr uint32_t kChunks = 32;
  static constexpr uint32_t kInitCount = 32;
  static constexpr uint32_t kExtraCount = 4;

  auto hnsw_param = hnsw_builder(kDim)
                        .with_metric_type(MetricType::kCosine)
                        .with_quantizer_param(PqQuantizerParam(kChunks, 8))
                        .build();
  auto init_src = build_flat_source(directory_ / "hnsw_cos_init.flat", kDim,
                                    kInitCount, 1.0F, kMmap);
  auto extra_src = build_flat_source(directory_ / "hnsw_cos_extra.flat", kDim,
                                     kExtraCount, 2.0F, kMmap);

  auto target = IndexFactory::CreateAndInitIndex(*hnsw_param);
  ASSERT_EQ(0, target->open(index_path("cos.hnsw"), {kBufferPool, true}));
  ASSERT_EQ(0, target->merge({init_src}, {}));
  ASSERT_EQ(0, target->flush());
  ASSERT_EQ(kInitCount, target->get_doc_count());

  const auto added_row = make_row(kDim, 100, 3.0F);
  MergeOptions opts;
  opts.write_concurrency = 2;
  {
    // Filtering every row must skip writer allocation.
    auto filler = leave_headroom(512);
    IndexFilter filter_all;
    filter_all.set([](uint64_t) { return true; });
    EXPECT_EQ(0, target->merge({extra_src}, filter_all, opts));
    EXPECT_EQ(kInitCount, target->get_doc_count());
  }
  {
    // A normalized row is larger than the remaining pool budget.
    auto filler = leave_headroom(48UL << 10);
    ASSERT_EQ(
        0, target->add(VectorData{DenseVector{added_row.data()}}, kInitCount));
    EXPECT_EQ(kInitCount + 1, target->get_doc_count());

    ASSERT_EQ(0, target->merge({extra_src}, {}, opts));
    EXPECT_EQ(kInitCount + 1 + kExtraCount, target->get_doc_count());
  }

  auto qparam = HNSWQueryParamBuilder().with_topk(5).with_ef_search(16).build();
  SearchResult res;
  ASSERT_EQ(0, target->search(VectorData{DenseVector{added_row.data()}}, qparam,
                              &res));
  EXPECT_FALSE(res.doc_list_.empty());

  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, init_src->close());
  ASSERT_EQ(0, extra_src->close());
}

TEST_F(SharedBuildInputTest,
       ThreeLayerBudgetSourceDecodeMaterializedSamplingAndTargetSvd) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kCount = 32;
  // Decoded row = 1 KiB; all_data = 32 KiB; OPQ 4d^2 = 2 MiB.
  static constexpr size_t kOpqSolverBytes =
      (4 * size_t{kDim} * kDim + kDim) * sizeof(double);  // ~2 MiB

  auto bp_pq_src = build_pq_source(kDim, kCount, 32, MetricType::kL2sq);
  PqQuantizerParam fast_pq_opq(32, 4, /*rotate=*/true);
  fast_pq_opq.fast_scan = true;
  fast_pq_opq.opq_iter = 1;
  fast_pq_opq.opq_pq_iter = 1;
  auto ivf_opq_param = ivf_builder(kDim)
                           .with_n_iters(1)
                           .with_quantizer_param(fast_pq_opq)
                           .build();

  // Retry the same MMAP target across the decode and sampling boundaries.
  constexpr size_t kMidBudget = 1280UL << 10;
  static_assert(kMidBudget < kOpqSolverBytes);
  const auto path = index_path("mixed.ivf");
  auto target = IndexFactory::CreateAndInitIndex(*ivf_opq_param);
  ASSERT_EQ(0, target->open(path, {kMmap, true}));
  for (size_t bytes : {512UL, 24UL << 10}) {
    SCOPED_TRACE(bytes);
    auto filler = leave_headroom(bytes);
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({bp_pq_src}, {}));
    EXPECT_FALSE(target->is_trained());
  }
  {
    auto filler = leave_headroom(kMidBudget);
    ASSERT_EQ(0, target->merge({bp_pq_src}, {}));
    EXPECT_TRUE(target->is_trained());
  }
  ASSERT_EQ(0, target->close());
  {
    ailego::MemoryReservation filler;
    reserve_all_except(&filler, 6UL << 10);
    auto reader = IndexFactory::CreateAndInitIndex(*ivf_opq_param);
    ASSERT_EQ(0, reader->open(path, {kMmap, false, true}));
    auto query = std::make_shared<IVFQueryParam>();
    query->topk = 5;
    query->nprobe = 2;
    const auto row = make_row(kDim, 7, 1.0F);
    SearchResult result;
    ASSERT_EQ(
        0, reader->search(VectorData{DenseVector{row.data()}}, query, &result));
    EXPECT_FALSE(result.doc_list_.empty());
    ASSERT_EQ(0, reader->close());
  }

  // The same budget must reject the solver on a Buffer Pool overwrite.
  {
    const fs::path bp_overwrite_dst =
        directory_ / "three_layer_bp_overwrite.ivf";
    {
      std::ofstream touch(bp_overwrite_dst, std::ios::binary);
      touch << "existing-target";
    }
    auto bp_target = IndexFactory::CreateAndInitIndex(*ivf_opq_param);
    ASSERT_EQ(0,
              bp_target->open(ailego::FileHelper::PathToUtf8(bp_overwrite_dst),
                              {kBufferPool, true}));
    auto filler = leave_headroom(kMidBudget);
    EXPECT_EQ(core::IndexError_NoMemory, bp_target->merge({bp_pq_src}, {}));
    EXPECT_FALSE(bp_target->is_trained());
    ASSERT_EQ(0, bp_target->close());
  }

  ASSERT_EQ(0, bp_pq_src->close());
}

TEST_F(SharedBuildInputTest, PqQueryLutBudgetAndReleaseOnLiveWorker) {
  using namespace core_interface;
  constexpr uint32_t kDim = 256;
  constexpr uint32_t kChunks = 32;
  constexpr size_t kLutBytes = kChunks * 256 * sizeof(float);
  auto &pool = ailego::MemoryLimitPool::get_instance();
  auto flat = build_flat_source(directory_ / "lut.flat", kDim, 64, 1.0F, kMmap);
  const auto row = make_row(kDim, 7, 1.0F);
  const VectorData query{DenseVector{row.data()}};

  PqQuantizerParam pq(kChunks, 8, /*rotate=*/false);
  auto ivf = ivf_builder(kDim).with_n_iters(1).with_quantizer_param(pq).build();
  auto hnsw = hnsw_builder(kDim).with_quantizer_param(pq).build();
  auto build = [&](const char *name, const BaseIndexParam &param) {
    auto index = IndexFactory::CreateAndInitIndex(param);
    const auto path = index_path(name);
    ASSERT_EQ(0, index->open(path, {kMmap, true}));
    ASSERT_EQ(0, index->merge({flat}, {}));
    ASSERT_EQ(0, index->flush());
    ASSERT_EQ(0, index->close());
  };
  build("lut.ivf", *ivf);
  build("lut.hnsw", *hnsw);
  ASSERT_EQ(0, flat->close());

  auto check = [&](const char *name, const BaseIndexParam &param,
                   const BaseIndexQueryParam::Pointer &options) {
    SCOPED_TRACE(name);
    const auto path = index_path(name);
    auto mapped = IndexFactory::CreateAndInitIndex(param);
    ASSERT_EQ(0, mapped->open(path, {kMmap, false, true}));
    auto reader = IndexFactory::CreateAndInitIndex(param);
    ASSERT_EQ(0, reader->open(path, {kBufferPool, false, true}));
    {
      auto filler = leave_headroom(kLutBytes / 2);
      SearchResult result;
      EXPECT_EQ(core::IndexError_NoMemory,
                reader->search(query, options, &result));
      ASSERT_EQ(0, mapped->search(query, options, &result));
      EXPECT_FALSE(result.doc_list_.empty());
    }
    ASSERT_EQ(0, mapped->close());

    // Warm the context, then measure one LUT while the filter scores rows.
    std::promise<void> done, release;
    auto released = release.get_future();
    std::thread worker([&] {
      SearchResult result;
      EXPECT_EQ(0, reader->search(query, options, &result));
      const size_t baseline = pool.external_used();
      size_t peak = 0;
      options->filter = std::make_shared<IndexFilter>();
      options->filter->set([&](uint64_t) {
        peak = std::max(peak, pool.external_used());
        return false;
      });
      EXPECT_EQ(0, reader->search(query, options, &result));
      EXPECT_FALSE(result.doc_list_.empty());
      options->filter.reset();
      EXPECT_GE(peak, baseline + kLutBytes);
      EXPECT_LT(peak, baseline + 2 * kLutBytes);
      EXPECT_EQ(baseline, pool.external_used());
      done.set_value();
      released.wait();
    });
    AILEGO_DEFER([&] {
      release.set_value();
      worker.join();
    });
    done.get_future().wait();
    ASSERT_EQ(0, reader->close());
    EXPECT_EQ(0u, pool.external_used());
    EXPECT_EQ(0u, pool.stats().page_used);
  };

  check("lut.ivf", *ivf,
        IVFQueryParamBuilder().with_topk(5).with_nprobe(2).build());
  check("lut.hnsw", *hnsw,
        HNSWQueryParamBuilder().with_topk(5).with_ef_search(16).build());
}

TEST_F(SharedBuildInputTest, IvfPqColdReadPreservesNoMemoryAndCanRetry) {
  using namespace core_interface;
  constexpr uint32_t kDim = 256;
  auto param = ivf_builder(kDim)
                   .with_n_iters(1)
                   .with_quantizer_param(PqQuantizerParam(kDim, 4, false))
                   .build();
  const auto path = index_path("cold.ivf");
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {kMmap, true}));
  ASSERT_NO_FATAL_FAILURE(add_rows(*index, kDim, 640));
  ASSERT_EQ(0, index->train());
  ASSERT_EQ(0, index->close());

  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, reader->open(path, {kBufferPool, false, true}));
  auto query = std::make_shared<IVFQueryParam>();
  query->is_linear = true;
  query->topk = 5;
  const auto row = make_row(kDim, 7);
  const VectorData vector{DenseVector{row.data()}};
  SearchResult result;
  {
    // The 16 KiB LUT fits even during reservation. At least one list has
    // 320 codes, so its cold 10-block read requires 320 * 128 = 40 KiB.
    auto filler = leave_headroom(36UL << 10);
    EXPECT_EQ(core::IndexError_NoMemory,
              reader->search(vector, query, &result));
    EXPECT_TRUE(result.doc_list_.empty());
  }
  ASSERT_EQ(0, reader->search(vector, query, &result));
  EXPECT_EQ(5U, result.doc_list_.size());
  ASSERT_EQ(0, reader->close());
}

TEST_F(SharedBuildInputTest, HnswPqReleasesQueryLutBeforeFlatRefinement) {
  using namespace core_interface;
  constexpr uint32_t kDim = 16384;
  constexpr uint32_t kChunks = 32;
  constexpr size_t kTopk = 3;
  auto flat = build_flat_source(directory_ / "refine.flat", kDim, 32, 1.0F,
                                kBufferPool);
  auto param = hnsw_builder(kDim)
                   .with_quantizer_param(PqQuantizerParam(kChunks, 8))
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = index_path("refine.hnsw");
  ASSERT_EQ(0, index->open(path, {kBufferPool, true}));
  ASSERT_EQ(0, index->merge({flat}, {}));
  ASSERT_EQ(0, index->flush());
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path, {kBufferPool, false, true}));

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
    auto filler = leave_headroom(80UL << 10);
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
    auto filler = leave_headroom(80UL << 10);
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

TEST_F(SharedBuildInputTest, MergeContextFailureStopsBeforeQueueingWrites) {
  using namespace core_interface;
  class FailingContextStreamer : public core::IVFStreamer {
   public:
    explicit FailingContextStreamer(bool throw_bad_alloc)
        : throw_bad_alloc_(throw_bad_alloc) {}
    mutable bool attempted = false;
    int create_context_with_status(Context::Pointer &ctx) const override {
      attempted = true;
      ctx.reset();
      if (throw_bad_alloc_) throw std::bad_alloc();
      return core::IndexError_NoMemory;
    }
    core::IndexProvider::Pointer create_provider() const override {
      return nullptr;
    }
    const core::IndexMeta &meta() const override {
      return meta_;
    }

   private:
    bool throw_bad_alloc_;
    core::IndexMeta meta_{core::IndexMeta::DT_FP32, 8};
  };

  // More records than the queue can hold with a single failed writer.
  auto source =
      build_flat_source(directory_ / "ctx_fail_src.flat", 8, 1100, 1.0F, kMmap);
  for (bool throw_bad_alloc : {false, true}) {
    SCOPED_TRACE(throw_bad_alloc);
    ailego::ThreadPool reduce_pool(1, false);
    auto reducer =
        core::IndexFactory::CreateStreamerReducer("MixedStreamerReducer");
    ASSERT_NE(nullptr, reducer);
    reducer->set_thread_pool(&reduce_pool);
    ailego::Params params;
    params.set(core::PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1u);
    ASSERT_EQ(0, reducer->init(params));
    auto target = std::make_shared<FailingContextStreamer>(throw_bad_alloc);
    const core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, 8);
    ASSERT_EQ(0, reducer->set_target_streamer_wiht_info(
                     nullptr, target, nullptr, nullptr, meta, nullptr));
    ASSERT_EQ(0, reducer->feed_streamer_with_reformer(source->index_searcher(),
                                                      nullptr, nullptr));
    EXPECT_EQ(core::IndexError_NoMemory, reducer->reduce(core::IndexFilter{}));
    EXPECT_TRUE(target->attempted);
  }
  ASSERT_EQ(0, source->close());
}

TEST_F(SharedBuildInputTest, MmapHnswStreamingMergeUsesHeapDecode) {
  using namespace core_interface;
  constexpr uint32_t kDim = 2048;
  constexpr uint32_t kInitCount = 8;
  constexpr uint32_t kFlatCount = 4;
  constexpr uint32_t kSrcCount = 32;
  auto src = build_pq_source(kDim, kSrcCount, 64, MetricType::kL2sq);
  auto flat = build_flat_source(directory_ / "first.flat", kDim, kFlatCount,
                                0.25F, kMmap);
  auto param = hnsw_builder(kDim).build();
  auto target = IndexFactory::CreateAndInitIndex(*param);
  const auto path = index_path("dst.hnsw");
  ASSERT_EQ(0, target->open(path, {kMmap, true}));
  ASSERT_NO_FATAL_FAILURE(add_rows(*target, kDim, kInitCount, 0.5F));

  // The pool can read a page but cannot hold an 8 KiB decoded row.
  {
    auto filler = leave_headroom(6UL << 10);
    ASSERT_EQ(0, target->merge({flat, src}, {}));
    EXPECT_EQ(kInitCount + kFlatCount + kSrcCount, target->get_doc_count());
  }
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, src->close());
  ASSERT_EQ(0, flat->close());
}

TEST_F(SharedBuildInputTest,
       MixedMergeCosineIvfKmeansFallbackHandlesFailureAndRetries) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kCount = 48;

  // Buffer Pool HNSW PQ8 source merged into MMAP Cosine IVF PQ8 target.
  // Cosine Turbo IVF selects KmeansCluster -> StratifiedClusterTrainer
  // IndexFeatures + mount() fallback with source budget=true, target=false.
  PqQuantizerParam pq8(32, 8, /*rotate=*/false);
  auto bp_src = build_pq_source(kDim, kCount, 32, MetricType::kCosine);
  auto ivf_param = ivf_builder(kDim, 4)
                       .with_metric_type(MetricType::kCosine)
                       .with_n_iters(2)
                       .with_quantizer_param(pq8)
                       .build();
  auto mmap_target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_EQ(0, mmap_target->open(index_path("cosine.ivf"), {kMmap, true}));

  // The 48 KiB fallback sample must fail cleanly with 24 KiB available.
  {
    auto filler = leave_headroom(24UL << 10);
    EXPECT_EQ(core::IndexError_NoMemory, mmap_target->merge({bp_src}, {}));
    EXPECT_FALSE(mmap_target->is_trained());
  }

  ASSERT_EQ(0, mmap_target->merge({bp_src}, {}));
  EXPECT_TRUE(mmap_target->is_trained());
  auto qparam = std::make_shared<IVFQueryParam>();
  qparam->topk = 5;
  qparam->nprobe = 2;
  const auto q = make_row(kDim, 3, 1.0F);
  SearchResult res;
  ASSERT_EQ(
      0, mmap_target->search(VectorData{DenseVector{q.data()}}, qparam, &res));
  EXPECT_FALSE(res.doc_list_.empty());

  ASSERT_EQ(0, mmap_target->close());
  ASSERT_EQ(0, bp_src->close());
}

TEST_F(SharedBuildInputTest,
       FilteredHeterogeneousSourceDoesNotBlockSameLayoutMerge) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 16384;
  static constexpr size_t kHeadroom = 48UL << 10;

  auto int8_param =
      hnsw_builder(kDim)
          .with_quantizer_param(QuantizerParam(QuantizerType::kInt8))
          .build();

  auto make_int8_index = [&](const char *name, StorageType storage_type,
                             bool reopen_read_only, float base) {
    auto idx = IndexFactory::CreateAndInitIndex(*int8_param);
    EXPECT_NE(nullptr, idx);
    const auto utf8 = index_path(name);
    EXPECT_EQ(0, idx->open(utf8, {storage_type, true}));
    add_rows(*idx, kDim, 1, base);
    EXPECT_EQ(0, idx->flush());
    if (reopen_read_only) {
      EXPECT_EQ(0, idx->close());
      EXPECT_EQ(0, idx->open(utf8, {storage_type, false, true}));
    }
    return idx;
  };

  auto same_src = make_int8_index("same_src.hnsw", kMmap, true, 2.0F);
  auto fp32_src =
      build_flat_source(directory_ / "fp32_src.flat", kDim, 2, 3.0F, kMmap);

  // Only the same-layout record survives. The FP32 source must not trigger
  // a 64 KiB encoding workspace when only 48 KiB is available.
  auto target = make_int8_index("mixed.hnsw", kBufferPool, false, 1.0F);
  IndexFilter filter;
  filter.set([](uint64_t key) { return key >= 1u; });
  MergeOptions opts;
  opts.write_concurrency = 10;
  {
    auto filler = leave_headroom(kHeadroom);
    ASSERT_EQ(0, target->merge({same_src, fp32_src}, filter, opts));
    EXPECT_EQ(2u, target->get_doc_count());
  }
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, same_src->close());
  ASSERT_EQ(0, fp32_src->close());
}

TEST_F(SharedBuildInputTest,
       MixedSourceMergeDerivesPerSourceBudgetFromProviders) {
  using namespace core_interface;
  static constexpr uint32_t kDim = 1024;
  static constexpr uint32_t kCount = 32;
  static constexpr size_t kHeadroom = 6UL << 10;

  // Build one MMAP PQ source and one Buffer Pool PQ source (both need decode).
  auto make_pq_src = [&](const char *name, StorageType storage_type,
                         float base) {
    auto flat = build_flat_source(directory_ / (std::string(name) + ".flat"),
                                  kDim, kCount, base, kMmap);
    auto param = hnsw_builder(kDim)
                     .with_quantizer_param(PqQuantizerParam(32, 8, false))
                     .build();
    auto idx = IndexFactory::CreateAndInitIndex(*param);
    EXPECT_NE(nullptr, idx);
    const auto path = index_path(name);
    EXPECT_EQ(0, idx->open(path, {kMmap, true}));
    EXPECT_EQ(0, idx->merge({flat}, {}));
    EXPECT_EQ(0, idx->flush());
    EXPECT_EQ(0, idx->close());
    EXPECT_EQ(0, flat->close());
    EXPECT_EQ(0, idx->open(path, {storage_type, false, true}));
    return idx;
  };

  auto mmap_pq_src = make_pq_src("mix_mmap.hnsw", kMmap, 1.0F);
  auto bp_pq_src = make_pq_src("mix_bp.hnsw", kBufferPool, 2.0F);

  auto ivf_param = ivf_builder(kDim).with_n_iters(1).build();

  // 1. MMAP source -> MMAP IVF succeeds even with only 6 KiB pool headroom
  //    (provider reports budget_workspace()==false).
  {
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    const auto path = index_path("mix_mmap_only.ivf");
    ASSERT_EQ(0, target->open(path, {kMmap, true}));
    {
      auto filler = leave_headroom(kHeadroom);
      ASSERT_EQ(0, target->merge({mmap_pq_src}, {}));
    }
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
  }

  // 2. Mixed [MMAP source, BP source] -> MMAP IVF rejects BP source decode
  //    (4 KiB decoded row -> > 6 KiB workspace) at 6 KiB headroom, then
  //    succeeds cleanly when headroom is restored.
  {
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    const auto path = index_path("mix_mmap_bp.ivf");
    ASSERT_EQ(0, target->open(path, {kMmap, true}));
    {
      auto filler = leave_headroom(kHeadroom);
      EXPECT_EQ(core::IndexError_NoMemory,
                target->merge({mmap_pq_src, bp_pq_src}, {}));
      EXPECT_FALSE(target->is_trained());
    }
    ASSERT_EQ(0, target->merge({mmap_pq_src, bp_pq_src}, {}));
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
  }

  // 3. MMAP source -> BP IVF still enforces target budget at 6 KiB headroom,
  //    then succeeds when headroom is restored.
  {
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    const auto path = index_path("mix_mmap_to_bp.ivf");
    ASSERT_EQ(0, target->open(path, {kBufferPool, true}));
    {
      auto filler = leave_headroom(kHeadroom);
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({mmap_pq_src}, {}));
      EXPECT_FALSE(target->is_trained());
    }
    ASSERT_EQ(0, target->merge({mmap_pq_src}, {}));
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
  }

  ASSERT_EQ(0, mmap_pq_src->close());
  ASSERT_EQ(0, bp_pq_src->close());
}

}  // namespace
}  // namespace zvec
