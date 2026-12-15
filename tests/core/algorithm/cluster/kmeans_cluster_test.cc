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

#include <cmath>
#include <cstring>
#include <random>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/container/params.h>
#include "cluster/cluster_params.h"
#include "cluster/holder_cluster.h"
#include "cluster/paged_kmeans_workspace.h"
#include "zvec/core/framework/index_framework.h"
#include "zvec/core/framework/index_meta.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

using namespace zvec::core;
using namespace zvec::ailego;

TEST(KmeansCluster, General) {
  // Prepare index data
  const uint32_t count = 5000u;
  const uint32_t dimension = 33u;

  IndexMeta index_meta;
  index_meta.set_meta(IndexMeta::DataType::DT_FP32, dimension);
  index_meta.set_metric("SquaredEuclidean", 0, zvec::ailego::Params());

  std::shared_ptr<CompactIndexFeatures> features(
      new CompactIndexFeatures(index_meta));

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0, 5.0);

  for (uint32_t i = 0; i < count; ++i) {
    std::vector<float> vec(dimension);
    for (size_t j = 0; j < dimension; ++j) {
      vec[j] = dist(gen);
    }
    features->emplace(vec.data());
  }

  // Create a Kmeans cluster
  // IndexCluster::Pointer cluster = std::make_shared<KmeansCluster>();
  IndexCluster::Pointer cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_TRUE(!!cluster);

  zvec::ailego::Params params;
  params.set("zvec.general.cluster.count", 1);
  params.set("zvec.kmeans.cluster.count", 56);

  ASSERT_EQ(0, cluster->init(index_meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  cluster->suggest(64u);

  auto threads = std::make_shared<SingleQueueIndexThreads>();

  std::cout << "---------- FIRST ----------\n";
  std::vector<IndexCluster::Centroid> centroids;
  std::vector<uint32_t> labels;
  ASSERT_NE(0, cluster->classify(threads, centroids));
  ASSERT_NE(0, cluster->label(threads, centroids, &labels));
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- SECOND ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- THIRD ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  ASSERT_EQ(0, cluster->classify(threads, centroids));
  ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
}

namespace {

template <typename T>
void CheckCosineRouting(IndexMeta::DataType type, bool paged) {
  constexpr size_t kNormBytes = sizeof(float);
  constexpr size_t kElemBytes = sizeof(T);
  constexpr size_t kDim = 2 + kNormBytes / kElemBytes;
  IndexMeta meta(type, kDim);
  meta.set_metric("Cosine", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  auto point = [](float degrees) {
    const float angle = degrees * 0.01745329252f;
    std::vector<T> row(kDim);
    row[0] = std::cos(angle);
    row[1] = std::sin(angle);
    const float original_norm = 4.25f;
    std::memcpy(row.data() + 2, &original_norm, sizeof(float));
    return row;
  };
  // After the first update the direction of center A is unchanged, but
  // its length is cos(54 degrees). Without re-normalization, +54 switches
  // to B at 110 degrees in the second iteration.
  for (float angle : {-54.f, 54.f, 110.f})
    features->emplace(point(angle).data());
  IndexCluster::CentroidList cents;
  for (float angle : {0.f, 110.f}) {
    cents.emplace_back(point(angle).data(), meta.element_size());
  }
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  params.set(CLUSTER_BUDGET_WORKSPACE, paged);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(2u, cents.size());
  EXPECT_EQ(2u, cents[0].follows());
  EXPECT_EQ(1u, cents[1].follows());
  for (const auto &cent : cents) {
    const T *v = static_cast<const T *>(cent.feature());
    EXPECT_NEAR(1.f, std::hypot(float(v[0]), float(v[1])), 1e-3);
    float norm;
    std::memcpy(&norm, v + 2, sizeof(norm));
    EXPECT_EQ(1.f, norm);
  }
}

TEST(KmeansCluster, NormalizesCosineCoordinatesAtEveryIteration) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  for (bool paged : {false, true}) {
    // An unrelated global quota must not turn mmap training into paged I/O.
    ASSERT_EQ(0, pool.init(paged ? (16u << 20) : 1u));
    CheckCosineRouting<float>(IndexMeta::DT_FP32, paged);
    CheckCosineRouting<Float16>(IndexMeta::DT_FP16, paged);
  }
}

TEST(KmeansCluster, PreservesCosineDirectionForEmptyAndCancellingClusters) {
  IndexMeta meta(IndexMeta::DT_FP32, 3);
  meta.set_metric("Cosine", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  const float a[] = {1, 0, 7}, b[] = {-1, 0, 9}, seed[] = {0, 1, 1};
  features->emplace(a);
  features->emplace(b);
  IndexCluster::CentroidList cents(2,
                                   IndexCluster::Centroid(seed, sizeof(seed)));
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  ASSERT_EQ(0, cluster->mount(features));
  ASSERT_EQ(0, cluster->cluster(
                   std::make_shared<SingleQueueIndexThreads>(1, false), cents));
  ASSERT_EQ(2u, cents.size());
  EXPECT_EQ(2u, cents[0].follows());
  EXPECT_EQ(0u, cents[1].follows());
  for (const auto &cent : cents)
    EXPECT_EQ(0, std::memcmp(cent.feature(), seed, sizeof(seed)));
}

TEST(KmeansCluster, EvictedMeansRetainExactSumsAndResetOnlyWorkerRows) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  ASSERT_EQ(0, pool.init(4u << 20));

  // Each record crosses a page. Clearing 16 MiB of worker sums must
  // preserve the batch prior, including precision beyond a float.
  constexpr size_t kDim = 2049;
  NumericalVectorMean<float> mean(kDim);
  PagedKmeansWorkspace pages;
  ASSERT_EQ(0, pages.init("./kmeans-test", 0, kDim * sizeof(float), 1, 1024,
                          mean.state().bytes));
  std::vector<float> value(kDim, 0.f);
  value.back() = 1e8f;
  ASSERT_TRUE(mean.plus(value.data(), kDim * sizeof(float)));
  value.back() = 1.f;
  ASSERT_TRUE(mean.plus(value.data(), kDim * sizeof(float)));
  PagedKmeansWorkspace::Scratch scratch;
  ASSERT_EQ(0, pages.write(0, mean, scratch));
  ASSERT_EQ(0, pages.clear_shards());
  ASSERT_EQ(0, pages.write(pages.shard(0), mean, scratch));
  ASSERT_EQ(0, pages.clear_shards());
  ASSERT_EQ(0, pages.read(pages.shard(0), mean, scratch));
  EXPECT_EQ(0u, mean.count());
  ASSERT_EQ(0, pages.read(0, mean, scratch));
  EXPECT_EQ(2u, mean.count());
  value.back() = -1e8f;
  ASSERT_TRUE(mean.plus(value.data(), kDim * sizeof(float)));
  ASSERT_TRUE(mean.mean(value.data(), kDim * sizeof(float)));
  EXPECT_FLOAT_EQ(1.f / 3, value.back());
}

TEST(KmeansCluster, PagesTrainingCorpusLargerThanPoolAndPreservesMount) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr size_t kDim = 256, kCount = 8192;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  for (size_t i = 0; i < kCount; ++i) {
    NumericalVector<float> row(kDim);
    row[0] = (i % 4) * 2.f;
    input->emplace(i, std::move(row));
  }
  auto mounted = std::make_shared<CompactIndexFeatures>(meta);
  std::vector<float> a(kDim), b(kDim);
  b[0] = 6;
  mounted->emplace(b.data());
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  ASSERT_EQ(0, pool.init(4u << 20));
  for (const char *name : {"KmeansCluster", "BatchKmeansCluster"}) {
    SCOPED_TRACE(name);
    auto cluster = IndexFactory::CreateCluster(name);
    ASSERT_NE(nullptr, cluster);
    auto *streaming = dynamic_cast<HolderCluster *>(cluster.get());
    ASSERT_NE(nullptr, streaming);
    Params params;
    params.set(CLUSTER_TRAINING_STORAGE_PATH, "./kmeans-test");
    params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
    ASSERT_EQ(0, cluster->init(meta, params));
    ASSERT_EQ(0, cluster->mount(mounted));
    IndexCluster::CentroidList cents;
    cents.emplace_back(a.data(), meta.element_size());
    cents.emplace_back(b.data(), meta.element_size());
    ASSERT_EQ(0, streaming->cluster_holder(threads, input, cents));
    ASSERT_EQ(2u, cents.size());
    EXPECT_EQ(kCount / 2, cents[0].follows());
    EXPECT_EQ(kCount / 2, cents[1].follows());
    EXPECT_FLOAT_EQ(1.f, cents[0].vector<float>()[0]);
    EXPECT_FLOAT_EQ(5.f, cents[1].vector<float>()[0]);
    std::vector<uint32_t> labels;
    ASSERT_EQ(0, cluster->label(threads, cents, &labels));
    EXPECT_EQ(std::vector<uint32_t>{1}, labels);
  }
}

}  // namespace
