// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <thread>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/hnsw/hnsw_context.h"
#include "algorithm/hnsw/hnsw_streamer_entity.h"
#include "query_context_oom_fixture.h"

namespace zvec {
namespace {
namespace ci = core_interface;

using StorageType = ci::StorageOptions::StorageType;
constexpr uint32_t kDim = 16;

std::array<float, kDim> make_row(uint32_t id) {
  std::array<float, kDim> row;
  for (uint32_t d = 0; d < kDim; ++d) row[d] = (id + 1) * 0.5f + d * 0.1f;
  return row;
}

ci::BaseIndexParam::Pointer hnsw_parameters() {
  return ci::HNSWIndexParamBuilder()
      .with_data_type(ci::DataType::DT_FP32)
      .with_metric_type(ci::MetricType::kL2sq)
      .with_dimension(kDim)
      .with_m(8)
      .with_ef_construction(16)
      .build();
}

void build_hnsw_file(const std::string &path, const ci::BaseIndexParam &param) {
  auto writer = ci::IndexFactory::CreateAndInitIndex(param);
  ASSERT_NE(nullptr, writer);
  ASSERT_EQ(0, writer->open(path, {StorageType::kMMAP, true}));
  for (uint32_t id = 0; id < 32; ++id) {
    const auto row = make_row(id);
    ASSERT_EQ(0, writer->add(ci::VectorData{ci::DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, writer->flush());
  ASSERT_EQ(0, writer->close());
}

int search(ci::Index &index, size_t refuse = 0) {
  auto query = std::make_shared<ci::HNSWQueryParam>();
  query->topk = 1;
  query->ef_search = 16;
  const auto row = make_row(5);
  ci::SearchResult result;
  int status;
  {
    refused_allocation_size = refuse;
    const auto reset =
        ailego::ScopeGuard::Make([] { refused_allocation_size = 0; });
    status = index.search(ci::VectorData{ci::DenseVector{row.data()}}, query,
                          &result);
  }
  if (status == 0) {
    EXPECT_EQ(1u, result.doc_list_.size());
    if (!result.doc_list_.empty()) EXPECT_EQ(5u, result.doc_list_[0].key());
  }
  return status;
}

TEST_P(QueryContextOomTest, HnswOpenContextOomPreservesNoMemoryAndLiveReader) {
  const auto path = (directory_ / "hnsw_open_ctx_oom.idx").string();
  const auto param = hnsw_parameters();
  ASSERT_NO_FATAL_FAILURE(build_hnsw_file(path, *param));

  const auto type = GetParam() ? StorageType::kBufferPool : StorageType::kMMAP;

  auto refuse_size = [](size_t target_size, auto operation) {
    refused_allocation_size = target_size;
    const auto reset =
        ailego::ScopeGuard::Make([] { refused_allocation_size = 0; });
    const int status = operation();
    const bool refused = refused_allocation_size == 0;
    refused_allocation_size = 0;
    EXPECT_TRUE(refused);
    EXPECT_EQ(core::IndexError_NoMemory, status);
  };

  // Initial context allocation fails after opening storage. Retry in place.
  {
    auto fresh = ci::IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, fresh);
    refuse_size(sizeof(core::HnswContext), [&] {
      return fresh->open(path, {type, false, true});
    });
    ASSERT_EQ(0, fresh->open(path, {type, false, true}));
    ci::VectorDataBuffer fetched;
    ASSERT_EQ(0, fresh->fetch(5, &fetched));
    const auto &row = std::get<ci::DenseVectorBuffer>(fetched.vector_buffer);
    EXPECT_EQ(kDim * sizeof(float), row.data.size());
    ASSERT_EQ(0, fresh->close());
  }

  // A failed entity clone or reopen must preserve the live reader.
  auto live = ci::IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, live);
  ASSERT_EQ(0, live->open(path, {type, false, true}));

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

  // Use a fresh thread so MMAP has no cached context.
  std::thread reopen_thread([&] {
    refuse_size(sizeof(core::HnswContext),
                [&] { return live->open(path, {type, false, true}); });
  });
  reopen_thread.join();
  ASSERT_EQ(0, search(*live));
  ASSERT_EQ(0, live->close());
}

TEST_P(QueryContextOomTest, HnswReaderSwitchRetainsScratchAndRetriesClone) {
  const auto type = GetParam() ? StorageType::kBufferPool : StorageType::kMMAP;
  const auto param = hnsw_parameters();
  const auto path = (directory_ / "switch.idx").string();
  ASSERT_NO_FATAL_FAILURE(build_hnsw_file(path, *param));
  auto a = ci::IndexFactory::CreateAndInitIndex(*param);
  auto b = ci::IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, a->open(path, {type, false, true}));
  ASSERT_EQ(0, b->open(path, {type, false, true}));
  ASSERT_EQ(0, search(*a));
  // Switching readers must not allocate another HnswContext.
  ASSERT_EQ(0, search(*b, sizeof(core::HnswContext)));
  ASSERT_EQ(0, search(*a, sizeof(core::HnswContext)));
  if (GetParam()) {
    EXPECT_EQ(core::IndexError_NoMemory,
              search(*b, sizeof(core::HnswBufferPoolStreamerEntity)));
    ASSERT_EQ(0, search(*b));
  }
  ASSERT_EQ(0, a->close());
  ASSERT_EQ(0, search(*b));
  ASSERT_EQ(0, b->close());
}

INSTANTIATE_TEST_SUITE_P(Backends, QueryContextOomTest,
                         ::testing::Values(false, true));

}  // namespace
}  // namespace zvec
