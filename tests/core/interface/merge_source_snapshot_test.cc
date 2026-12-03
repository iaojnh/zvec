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
#include "utility/merge_source_snapshot.h"
#include <array>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "tests/ailego/buffer/pool_payload_budget.h"
#include "tests/test_util.h"

namespace {

using namespace zvec::core_interface;

TEST(MergeSourceSnapshotTest, KeepsOriginalRowsOnOverwriteAndAppend) {
  constexpr uint32_t kDimension = 32;
  constexpr uint32_t kCount = 8;
  const std::string root = "merge_source_snapshot";
  zvec::test_util::RemoveTestFiles(root);
  auto cleanup = zvec::ailego::ScopeGuard::Make(
      [&] { zvec::test_util::RemoveTestFiles(root); });
  ASSERT_TRUE(std::filesystem::create_directory(root));

  auto &budget = zvec::ailego::PoolPayloadBudget::get_instance();
  const auto previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(96UL << 20));
  auto restore_budget = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const std::vector<BaseIndexParam::Pointer> parameters{
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_use_id_map(false)
          .build(),
      HNSWIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_m(4)
          .with_ef_construction(12)
          .build(),
      VamanaIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_max_degree(8)
          .with_search_list_size(12)
          .build(),
  };
  const auto row_at = [](uint32_t key) {
    std::array<float, kDimension> row;
    row.fill(static_cast<float>(key + 1));
    return row;
  };

  for (const auto &param : parameters) {
    for (const auto backend : {StorageOptions::StorageType::kMMAP,
                               StorageOptions::StorageType::kBufferPool}) {
      SCOPED_TRACE(static_cast<int>(param->index_type));
      SCOPED_TRACE(static_cast<int>(backend));
      const auto path = root + "/" +
                        std::to_string(static_cast<int>(param->index_type)) +
                        "_" + std::to_string(static_cast<int>(backend));
      auto source = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, source);
      ASSERT_EQ(0, source->open(path, {backend, true}));
      for (uint32_t key = 0; key < kCount; ++key) {
        const auto row = row_at(key);
        ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, key));
      }
      ASSERT_EQ(0, source->flush());

      auto versioned =
          std::dynamic_pointer_cast<zvec::core::MergeSourceSnapshot>(
              source->index_searcher());
      ASSERT_NE(nullptr, versioned);
      zvec::core::IndexProvider::Pointer snapshot;
      ASSERT_EQ(0, versioned->create_merge_source_snapshot(&snapshot));
      ASSERT_NE(nullptr, snapshot);
      ASSERT_EQ(kCount, snapshot->count());

      auto writer = source;
      if (param->index_type == IndexType::kFlat &&
          backend == StorageOptions::StorageType::kMMAP) {
        // Independent writable handles to the same file share its preimages.
        writer = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, writer);
        ASSERT_EQ(0, writer->open(path, {backend, false}));
      }

      auto updated = row_at(kCount + 1);
      ASSERT_EQ(0, writer->add(VectorData{DenseVector{updated.data()}}, 0));
      updated.fill(100.0F);
      ASSERT_EQ(0, writer->add(VectorData{DenseVector{updated.data()}}, 0));
      ASSERT_EQ(0,
                writer->add(VectorData{DenseVector{updated.data()}}, kCount));
      VectorDataBuffer live;
      ASSERT_EQ(0, writer->fetch(0, &live));
      const auto &bytes = std::get<DenseVectorBuffer>(live.vector_buffer).data;
      ASSERT_EQ(sizeof(updated), bytes.size());
      EXPECT_EQ(0, std::memcmp(updated.data(), bytes.data(), sizeof(updated)));

      ASSERT_EQ(kCount, snapshot->count());
      for (uint32_t key = 0; key < kCount; ++key) {
        zvec::core::IndexStorage::MemoryBlock block;
        ASSERT_EQ(0, snapshot->get_vector(key, block)) << key;
        ASSERT_NE(nullptr, block.data()) << key;
        const auto expected = row_at(key);
        ASSERT_EQ(sizeof(expected), snapshot->element_size());
        EXPECT_EQ(0,
                  std::memcmp(expected.data(), block.data(), sizeof(expected)))
            << key;
      }
      zvec::core::IndexStorage::MemoryBlock missing;
      EXPECT_EQ(zvec::core::IndexError_NoExist,
                snapshot->get_vector(kCount, missing));
      snapshot.reset();
      versioned.reset();
      if (writer != source) ASSERT_EQ(0, writer->close());
      ASSERT_EQ(0, source->close());
    }
  }
}

}  // namespace
