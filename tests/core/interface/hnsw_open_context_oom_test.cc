// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <thread>
#include <vector>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/hnsw/hnsw_context.h"
#include "algorithm/hnsw/hnsw_streamer_entity.h"
#include "query_context_oom_fixture.h"

namespace zvec {
namespace {
namespace ci = core_interface;

ci::BaseIndexParam::Pointer hnsw_parameters(uint32_t dim) {
  return ci::HNSWIndexParamBuilder()
      .with_data_type(ci::DataType::DT_FP32)
      .with_metric_type(ci::MetricType::kL2sq)
      .with_dimension(dim)
      .with_m(8)
      .with_ef_construction(16)
      .build();
}

void build_hnsw_file(const std::string &path, const ci::BaseIndexParam &param) {
  auto writer = ci::IndexFactory::CreateAndInitIndex(param);
  ASSERT_NE(nullptr, writer);
  ASSERT_EQ(0,
            writer->open(path, {ci::StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> row(param.dimension);
  for (uint32_t id = 0; id < 32; ++id) {
    for (uint32_t d = 0; d < param.dimension; ++d) {
      row[d] = static_cast<float>(id + 1) * 0.5f + static_cast<float>(d) * 0.1f;
    }
    ASSERT_EQ(0, writer->add(ci::VectorData{ci::DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, writer->flush());
  ASSERT_EQ(0, writer->close());
}

TEST_P(QueryContextOomTest, HnswOpenContextOomPreservesNoMemoryAndLiveReader) {
  constexpr uint32_t kDim = 16;
  const auto path = (directory_ / "hnsw_open_ctx_oom.idx").string();
  const auto param = hnsw_parameters(kDim);
  ASSERT_NO_FATAL_FAILURE(build_hnsw_file(path, *param));

  const auto storage_type = GetParam()
                                ? ci::StorageOptions::StorageType::kBufferPool
                                : ci::StorageOptions::StorageType::kMMAP;

  auto refuse_size = [&](size_t target_size, auto operation) {
    refused_allocation_size = target_size;
    const auto reset =
        ailego::ScopeGuard::Make([&] { refused_allocation_size = 0; });
    const int status = operation();
    const bool refused = refused_allocation_size == 0;
    refused_allocation_size = 0;
    EXPECT_TRUE(refused);
    EXPECT_EQ(core::IndexError_NoMemory, status);
  };

  // 1) First open() fails inside HnswStreamer::create_context_with_status()
  //    after storage and streamer have opened: must preserve NoMemory.
  {
    auto fresh = ci::IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, fresh);
    refuse_size(sizeof(core::HnswContext), [&] {
      return fresh->open(path, {storage_type, false, true});
    });
    ASSERT_EQ(0, fresh->open(path, {storage_type, false, true}));
    ci::VectorDataBuffer fetched;
    ASSERT_EQ(0, fresh->fetch(5, &fetched));
    const auto &row = std::get<ci::DenseVectorBuffer>(fetched.vector_buffer);
    EXPECT_EQ(kDim * sizeof(float), row.data.size());
    ASSERT_EQ(0, fresh->close());
  }

  // 2) Live reader: verify entity_->clone() OOM (HnswStreamerEntity or
  //    HnswMmapStreamerEntity) via create_context_with_status() preserves
  //    NoMemory, and reopening the live reader under HnswContext OOM returns
  //    NoMemory while keeping the existing reader queryable.
  auto live = ci::IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, live);
  ASSERT_EQ(0, live->open(path, {storage_type, false, true}));

  const size_t entity_size = GetParam()
                                 ? sizeof(core::HnswStreamerEntity)
                                 : sizeof(core::HnswMmapStreamerEntity);
  {
    auto streamer = live->index_searcher();
    ASSERT_NE(nullptr, streamer);
    core::IndexContext::Pointer ctx;
    refuse_size(entity_size,
                [&] { return streamer->create_context_with_status(ctx); });
    EXPECT_EQ(nullptr, ctx);
  }

  // Reopen the already-open reader on a fresh thread (so MMAP's thread_local
  // context_list slot is empty too) when context creation hits OOM.
  {
    std::thread reopen_thread([&] {
      refuse_size(sizeof(core::HnswContext), [&] {
        return live->open(path, {storage_type, false, true});
      });
    });
    reopen_thread.join();
  }

  // The existing live reader must still be open and answer queries accurately.
  auto qparam = std::make_shared<ci::HNSWQueryParam>();
  qparam->topk = 1;
  qparam->ef_search = 16;
  std::vector<float> q(kDim);
  for (uint32_t d = 0; d < kDim; ++d) {
    q[d] = 6.0f * 0.5f + static_cast<float>(d) * 0.1f;
  }
  ci::SearchResult res;
  ASSERT_EQ(0, live->search(ci::VectorData{ci::DenseVector{q.data()}}, qparam,
                            &res));
  ASSERT_EQ(1u, res.doc_list_.size());
  EXPECT_EQ(5u, res.doc_list_[0].key());
  ASSERT_EQ(0, live->close());
}

TEST_P(QueryContextOomTest, HnswReaderSwitchRetainsScratchAndRetriesClone) {
  const auto type = GetParam() ? ci::StorageOptions::StorageType::kBufferPool
                               : ci::StorageOptions::StorageType::kMMAP;
  const auto param = hnsw_parameters(16);
  const auto path = (directory_ / "switch.idx").string();
  ASSERT_NO_FATAL_FAILURE(build_hnsw_file(path, *param));
  auto a = ci::IndexFactory::CreateAndInitIndex(*param);
  auto b = ci::IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, a->open(path, {type, false, true}));
  ASSERT_EQ(0, b->open(path, {type, false, true}));
  auto query = std::make_shared<ci::HNSWQueryParam>();
  query->topk = 1;
  query->ef_search = 16;
  std::vector<float> row(16);
  for (size_t d = 0; d < row.size(); ++d) row[d] = 3.0f + d * 0.1f;
  auto search = [&](ci::Index &index, size_t refuse) {
    ci::SearchResult result;
    refused_allocation_size = refuse;
    const auto reset =
        ailego::ScopeGuard::Make([] { refused_allocation_size = 0; });
    int ret = index.search(ci::VectorData{ci::DenseVector{row.data()}},
                           query, &result);
    refused_allocation_size = 0;
    if (ret == 0) {
      EXPECT_EQ(1u, result.doc_list_.size());
      if (!result.doc_list_.empty()) EXPECT_EQ(5u, result.doc_list_[0].key());
    }
    return ret;
  };
  ASSERT_EQ(0, search(*a, 0));
  // Switching readers must not allocate another HnswContext.
  ASSERT_EQ(0, search(*b, sizeof(core::HnswContext)));
  ASSERT_EQ(0, search(*a, sizeof(core::HnswContext)));
  if (GetParam()) {
    EXPECT_EQ(core::IndexError_NoMemory,
              search(*b, sizeof(core::HnswBufferPoolStreamerEntity)));
    ASSERT_EQ(0, search(*b, 0));
  }
  ASSERT_EQ(0, a->close());
  ASSERT_EQ(0, search(*b, 0));
  ASSERT_EQ(0, b->close());
}

INSTANTIATE_TEST_SUITE_P(Backends, QueryContextOomTest,
                         ::testing::Values(false, true));

}  // namespace
}  // namespace zvec
