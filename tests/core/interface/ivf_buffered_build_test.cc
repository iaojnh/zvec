// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "ailego/pattern/scope_guard.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core_interface {
namespace {

TEST(IVFBufferedBuildTest, ExternalLabelSortPreservesOriginalVectorOrder) {
  using Storage = StorageOptions::StorageType;
  constexpr uint32_t kDim = 8;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  const size_t metadata =
      ailego::PoolPayloadBudget::storage_metadata_bytes(4096);
  ASSERT_EQ(0, pool.init(4 * metadata + 128 * 1024));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // Cross both one and two merge passes, including an incomplete last run.
  for (bool packed : {false, true}) {
    SCOPED_TRACE(packed);
    const uint32_t rows = packed ? 8195 : 4099;
    auto builder =
        IVFIndexParamBuilder()
            .with_dimension(kDim)
            .with_metric_type(packed ? MetricType::kCosine : MetricType::kL2sq)
            .with_data_type(DataType::DT_FP32)
            .with_n_list(8)
            .with_n_iters(2);
    if (packed) {
      // Packed PQ4 retains the original FP32 vectors for refinement.
      PqQuantizerParam pq(2, 4);
      pq.fast_scan = true;
      builder.with_quantizer_param(pq);
    }
    auto param = builder.build();
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path =
        std::string("ivf-external-labels-") + std::to_string(stamp);
    const auto directory = std::filesystem::path(path);
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    auto cleanup = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      std::filesystem::remove_all(directory, ec);
      EXPECT_FALSE(ec);
    });
    const auto file = ailego::FileHelper::PathToUtf8(directory / "index");
    auto writer = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, writer);
    ASSERT_EQ(0, writer->open(file, {Storage::kBufferPool, true}));
    auto fill = [](uint32_t i, float *row) {
      row[0] = static_cast<float>(i + 1) / 16384.0f;
      for (uint32_t d = 1; d < kDim; ++d)
        row[d] = static_cast<float>((i * 17 + d * 31) % 1009) / 1024.0f;
    };
    float row[kDim];
    for (uint32_t i = 0; i < rows; ++i) {
      fill(i, row);
      ASSERT_EQ(0, writer->add(VectorData{DenseVector{row}}, 2 * (rows - i)));
    }
    ASSERT_EQ(0, writer->train());
    EXPECT_EQ(rows, writer->get_doc_count());
    ASSERT_EQ(0, writer->close());
    writer.reset();
    for (auto mode : {Storage::kMMAP, Storage::kBufferPool}) {
      auto reader = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, reader);
      ASSERT_EQ(0, reader->open(file, {mode, false, true}));
      for (uint32_t i = 0; i < rows; ++i) {
        VectorDataBuffer result;
        ASSERT_EQ(0, reader->fetch(2 * (rows - i), &result));
        const auto &bytes =
            std::get<DenseVectorBuffer>(result.vector_buffer).data;
        fill(i, row);
        ASSERT_EQ(sizeof(row), bytes.size());
        ASSERT_EQ(0, std::memcmp(row, bytes.data(), sizeof(row))) << i;
      }
      ASSERT_EQ(0, reader->close());
    }
    ASSERT_TRUE(std::filesystem::remove(directory / "index"));
    EXPECT_TRUE(std::filesystem::is_empty(directory));
    EXPECT_EQ(0u, pool.used());
  }
}

}  // namespace
}  // namespace zvec::core_interface
