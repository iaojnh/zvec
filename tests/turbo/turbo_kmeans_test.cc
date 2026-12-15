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
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/ailego/parallel/thread_pool.h>

#define protected public
#define private public
#include <turbo/algorithm/kmeans.h>

using namespace zvec;

using SmallInnerProductKmeansContext =
    turbo::NumericalInnerProductKmeansContext<float, 2>;
using SmallInnerProductKmeans =
    ailego::LloydCluster<float, ailego::ThreadPool,
                         SmallInnerProductKmeansContext,
                         ailego::NumericalVectorArray<float>>;
using SmallInnerProductKmc2Generator =
    turbo::Kmc2CentroidsGenerator<SmallInnerProductKmeans, ailego::ThreadPool>;

TEST(KmeansContext, ResetsWithinSingleRoundBudget) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });
  ailego::MemoryReservation filler;
  ASSERT_GT(pool.available(), 192UL << 10);
  filler.add(pool.available() - (192UL << 10));
  const size_t baseline = pool.external_used();

  auto check = [&](auto context) {
    // One set of double accumulators needs 128 KiB. Two cannot coexist.
    constexpr size_t kDim = 2048;
    constexpr size_t kClusters = 8;
    using Store = typename decltype(context)::StoreType;
    std::array<Store, kDim> row{};
    row.fill(1);
    ASSERT_NO_THROW(context.reset(kClusters, kDim, true));
    const size_t used = pool.external_used();
    ASSERT_GE(used - baseline, kClusters * kDim * sizeof(double));
    for (size_t round = 0; round < 3; ++round) {
      context[0].append(row.data(), kDim, 3.0f);
      ASSERT_NO_THROW(context.reset(kClusters, kDim, true));
      EXPECT_EQ(used, pool.external_used());
      EXPECT_EQ(0u, context[0].count());
      EXPECT_DOUBLE_EQ(0.0, context[0].cost());
      std::array<Store, kDim> zero{};
      context[0].append(zero.data(), kDim, 0.0f);
      context[0].centroid(zero.data(), kDim);
      EXPECT_EQ(Store{}, zero[0]);
    }
    context.reset(kClusters, kDim, false);
    EXPECT_EQ(baseline, pool.external_used());
  };
  check(turbo::NumericalKmeansContext<float>{});
  check(turbo::NumericalInnerProductKmeansContext<float>{});
  check(turbo::NibbleKmeansContext<int32_t>{});
  check(turbo::NibbleInnerProductKmeansContext<int32_t>{});
}

namespace {

class TestLloydMatrix : public ailego::LloydClusterMatrixStorage {
 public:
  int write(size_t offset, const void *data, size_t bytes) override {
    write_usage = ailego::MemoryLimitPool::get_instance().external_used();
    contents.resize(offset + bytes);
    std::memcpy(contents.data() + offset, data, bytes);
    return 0;
  }
  int read(size_t offset, void *out, size_t bytes) const override {
    read_usage = ailego::MemoryLimitPool::get_instance().external_used();
    if (offset > contents.size() || bytes > contents.size() - offset) return -1;
    std::memcpy(out, contents.data() + offset, bytes);
    return 0;
  }
  size_t write_usage{0};
  mutable std::atomic<size_t> read_usage{0};
  std::vector<char> contents;
};

TEST(LloydMatrix, ChargesOnlyLiveBatchesAndPreservesLayout) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous)); });
  ailego::ThreadPool threads(1, false);
  constexpr size_t dim = 256;
  const size_t baseline = pool.external_used();
  auto check = [&](auto &algorithm, size_t row_bytes, bool budgeted) {
    using Algorithm = std::decay_t<decltype(algorithm)>;
    using Store = typename Algorithm::StoreType;
    const size_t batch = Algorithm::BatchCount * row_bytes;
    auto matrix = std::make_shared<TestLloydMatrix>();
    algorithm.set_budgeted(budgeted);
    algorithm.set_feature_matrix_storage(matrix);
    std::vector<Store> row(row_bytes / sizeof(Store));
    for (size_t i = 0; i < row.size(); ++i) row[i] = static_cast<Store>(i % 7);
    for (size_t i = 0; i < 2 * Algorithm::BatchCount; ++i) {
      algorithm.append(row.data(), dim);
    }
    ASSERT_EQ(0, algorithm.matrix_status());
    ASSERT_EQ(2 * batch, matrix->contents.size());
    const size_t write = matrix->write_usage - baseline;
    if (budgeted) {
      // Both feature_cache_ and matrix_write_buffer_ are live during flush.
      EXPECT_GE(write, 2 * batch);
      EXPECT_LT(write, 3 * batch);
    } else {
      EXPECT_EQ(0u, write);
    }

    algorithm.init_centroids(threads);
    ASSERT_EQ(0, algorithm.matrix_status());
    // release_matrix_writer() frees matrix_write_buffer_ and empty
    // feature_cache_ capacity; only the resident centroid remains charged.
    const size_t resident_after_init = pool.external_used() - baseline;
    if (budgeted) {
      EXPECT_GE(resident_after_init, row_bytes);
      EXPECT_LT(resident_after_init, batch);
      const size_t first_read = matrix->read_usage.load() - baseline;
      EXPECT_GE(first_read, batch);
      EXPECT_LT(first_read, 2 * batch);
    } else {
      EXPECT_EQ(0u, resident_after_init);
      EXPECT_EQ(0u, matrix->read_usage.load() - baseline);
    }
    // On a second read in one K-MC2 task, both read batches are live together
    // with the resident centroid and temporary benches.
    using Generator =
        turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool>;
    {
      auto benches = algorithm.make_vector_array(dim);
      ASSERT_TRUE(Generator::RandomSelectBenches(&algorithm, 2, &benches));
      const size_t second_read = matrix->read_usage.load() - baseline;
      if (budgeted) {
        EXPECT_GE(second_read, resident_after_init + 2 * batch);
        EXPECT_LT(second_read, resident_after_init + 3 * batch);
      } else {
        EXPECT_EQ(0u, second_read);
      }
    }
    // Temporary benches and read scratch are released; resident centroid stays.
    EXPECT_EQ(baseline + resident_after_init, pool.external_used());
    ASSERT_EQ(1u, algorithm.centroids().count());
    EXPECT_EQ(0, std::memcmp(algorithm.centroids()[0], row.data(), row_bytes));
    double cost = -1;
    ASSERT_TRUE(algorithm.cluster_once(threads, &cost));
    EXPECT_DOUBLE_EQ(0.0, cost);
    EXPECT_EQ(2 * Algorithm::BatchCount, algorithm.context()[0].count());
    if (budgeted) {
      EXPECT_GE(pool.external_used() - baseline,
                2 * row_bytes + dim * sizeof(double));
    } else {
      EXPECT_EQ(baseline, pool.external_used());
    }
  };
  for (bool budgeted : {false, true}) {
    SCOPED_TRACE(budgeted);
    {
      turbo::NumericalKmeans<float, ailego::ThreadPool> dense(1, dim);
      check(dense, dim * sizeof(float), budgeted);
    }
    {
      turbo::NibbleKmeans<int32_t, ailego::ThreadPool> packed(1, dim);
      check(packed, dim / 2, budgeted);
    }
    EXPECT_EQ(baseline, pool.external_used());
  }
}

TEST(LloydMatrix, RejectsOverBudgetBatchesAndReleasesScratch) {
  using Algorithm = turbo::NumericalKmeans<float, ailego::ThreadPool>;
  constexpr size_t dim = 256;
  constexpr size_t batch = Algorithm::BatchCount * dim * sizeof(float);
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous)); });
  ailego::ThreadPool threads(1, false);
  const size_t baseline = pool.external_used();
  std::array<float, dim> row{};
  auto matrix = std::make_shared<TestLloydMatrix>();
  {
    Algorithm algorithm(1, dim);
    algorithm.set_budgeted(true);
    algorithm.set_feature_matrix_storage(matrix);
    for (size_t i = 1; i < Algorithm::BatchCount; ++i)
      algorithm.append(row.data(), dim);
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), batch / 2);
    filler.add(pool.available() - batch / 2);
    // Synchronous import propagates allocation failure to the training caller.
    EXPECT_THROW(algorithm.append(row.data(), dim), std::bad_alloc);
    EXPECT_TRUE(matrix->contents.empty());
    EXPECT_EQ(0u, algorithm.feature_matrix_count());
  }
  EXPECT_EQ(baseline, pool.external_used());
  {
    Algorithm algorithm(1, dim);
    algorithm.set_budgeted(true);
    algorithm.set_feature_matrix_storage(matrix);
    // Keep one tail row in feature_cache_ so release_matrix_writer() releases
    // only matrix_write_buffer_ (one batch), letting one read batch fit while
    // two read batches exceed the remaining budget.
    for (size_t i = 0; i <= Algorithm::BatchCount; ++i)
      algorithm.append(row.data(), dim);
    algorithm.mutable_centroids()->append(row.data(), dim);
    // With a supplied centroid, cluster_once must release the writer before
    // reading. One batch fits after that release, but two do not.
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), batch / 2);
    filler.add(pool.available() - batch / 2);
    double cost = 0;
    EXPECT_FALSE(algorithm.cluster_once(threads, &cost));
    EXPECT_GT(matrix->read_usage.load(), 0u);
    EXPECT_EQ(Algorithm::kWorkspaceNoMemory, algorithm.matrix_status());
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydBudget, RejectsSetBudgetedAfterStateAllocated) {
  using Algorithm = turbo::NumericalKmeans<float, ailego::ThreadPool>;
  constexpr size_t dim = 32;
  std::array<float, dim> row{};
  ailego::ThreadPool threads(1, false);

  // Idempotent and empty transitions succeed.
  {
    Algorithm algorithm(2, dim);
    EXPECT_TRUE(algorithm.set_budgeted(false));
    EXPECT_TRUE(algorithm.set_budgeted(true));
    EXPECT_TRUE(algorithm.budgeted());
    EXPECT_TRUE(algorithm.set_budgeted(true));
    EXPECT_TRUE(algorithm.set_budgeted(false));
    EXPECT_FALSE(algorithm.budgeted());
  }

  // Reject after append() into feature_cache_.
  {
    Algorithm algorithm(2, dim, Algorithm::WorkspacePolicy::kBudgeted);
    algorithm.append(row.data(), dim);
    EXPECT_FALSE(algorithm.set_budgeted(false));
    EXPECT_TRUE(algorithm.budgeted());
  }

  // Reject after reserve() allocates heap capacity even when empty.
  {
    Algorithm algorithm(2, dim, Algorithm::WorkspacePolicy::kBudgeted);
    algorithm.feature_matrix_reserve(Algorithm::BatchCount);
    EXPECT_FALSE(algorithm.set_budgeted(false));
    EXPECT_TRUE(algorithm.budgeted());
  }

  // Reject after paged batch flush leaves feature_cache_ empty but
  // stored_matrix_count_ > 0 and matrix_write_buffer_ allocated.
  {
    Algorithm algorithm(2, dim, Algorithm::WorkspacePolicy::kBudgeted);
    auto matrix = std::make_shared<TestLloydMatrix>();
    algorithm.set_feature_matrix_storage(matrix);
    EXPECT_FALSE(algorithm.set_budgeted(false));
    for (size_t i = 0; i < Algorithm::BatchCount; ++i) {
      algorithm.append(row.data(), dim);
    }
    EXPECT_TRUE(algorithm.feature_cache().empty());
    EXPECT_TRUE(algorithm.feature_matrix().empty());
    EXPECT_FALSE(algorithm.set_budgeted(false));
    EXPECT_TRUE(algorithm.budgeted());
  }

  // Reject after centroids_ or cluster_once() allocates state.
  {
    Algorithm algorithm(2, dim, Algorithm::WorkspacePolicy::kBudgeted);
    algorithm.mutable_centroids()->append(row.data(), dim);
    EXPECT_FALSE(algorithm.set_budgeted(false));
    algorithm.mutable_centroids()->append(row.data(), dim);
    algorithm.append(row.data(), dim);
    double cost = 0.0;
    ASSERT_TRUE(algorithm.cluster_once(threads, &cost));
    EXPECT_FALSE(algorithm.set_budgeted(false));
    EXPECT_TRUE(algorithm.budgeted());
  }
}

TEST(LloydBudget, ChargesCentroidsTransposeAndKmc2Benches) {
  using Algorithm = turbo::NumericalKmeans<float, ailego::ThreadPool>;
  using Generator = turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool>;
  constexpr size_t kCentroids = 64;
  constexpr size_t kDim = 256;
  constexpr size_t kChainLen = 32;
  constexpr size_t kCentroidsBytes = kCentroids * kDim * sizeof(float);
  constexpr size_t kBenchesBytes = kChainLen * kDim * sizeof(float);

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous)); });
  ailego::ThreadPool threads(2, false);
  const size_t baseline = pool.external_used();

  std::vector<float> row(kDim, 1.0f);
  {
    Algorithm algorithm(kCentroids, kDim, Algorithm::WorkspacePolicy::kBudgeted);
    auto matrix = std::make_shared<TestLloydMatrix>();
    algorithm.set_feature_matrix_storage(matrix);
    for (size_t i = 0; i < 2 * Algorithm::BatchCount; ++i) {
      row[0] = static_cast<float>(i);
      algorithm.append(row.data(), kDim);
    }
    ASSERT_EQ(0, algorithm.matrix_status());

    // 1. KMC2 benches + centroids exceed a tiny headroom -> bad_alloc and no
    // leaked temporary benches/scores.
    for (bool assumption_free : {false, true}) {
      SCOPED_TRACE(assumption_free);
      Algorithm small(kCentroids, kDim, Algorithm::WorkspacePolicy::kBudgeted);
      auto small_matrix = std::make_shared<TestLloydMatrix>();
      small.set_feature_matrix_storage(small_matrix);
      for (size_t i = 0; i < Algorithm::BatchCount; ++i) {
        row[0] = static_cast<float>(i);
        small.append(row.data(), kDim);
      }
      const size_t before_init = pool.external_used();
      {
        ailego::MemoryReservation filler;
        ASSERT_GT(pool.available(), kBenchesBytes / 2);
        filler.add(pool.available() - kBenchesBytes / 2);
        Generator gen;
        gen.set_chain_length(kChainLen);
        gen.set_assumption_free(assumption_free);
        EXPECT_THROW(small.init_centroids(threads, gen), std::bad_alloc);
      }
      // Temporary benches/scores/probs are released; small still owns only its
      // partial centroids (if any) until destroyed.
      EXPECT_LE(pool.external_used(), before_init + kCentroidsBytes);
    }
    EXPECT_GE(pool.external_used(), baseline);

    // 2. Successful KMC2 init charges centroids_ while releasing benches.
    Generator gen;
    gen.set_chain_length(kChainLen);
    gen.set_assumption_free(false);
    algorithm.init_centroids(threads, gen);
    ASSERT_EQ(kCentroids, algorithm.centroids().count());
    const size_t after_init_used = pool.external_used() - baseline;
    EXPECT_GE(after_init_used, kCentroidsBytes);

    // 3. Insufficient headroom for centroids_matrix_ + context_ rejects
    // cluster_once() with bad_alloc and leaves no leaked temporary memory.
    const size_t before_oom_cluster = pool.external_used();
    {
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.available(), kCentroidsBytes / 2);
      filler.add(pool.available() - kCentroidsBytes / 2);
      double cost = 0.0;
      EXPECT_THROW(algorithm.cluster_once(threads, &cost), std::bad_alloc);
    }
    EXPECT_LE(pool.external_used(), before_oom_cluster + kCentroidsBytes);

    // 4. Sufficient headroom completes cluster_once() and keeps centroids_,
    // centroids_matrix_, and double accumulators charged while alive.
    double cost = 0.0;
    ASSERT_TRUE(algorithm.cluster_once(threads, &cost));
    const size_t expected_resident =
        2 * kCentroidsBytes + kCentroids * kDim * sizeof(double);
    EXPECT_GE(pool.external_used() - baseline, expected_resident);
  }
  // Destruction releases all budgeted containers back to baseline.
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydBudget, PagedPqTrainingEnforcesLloydCentroidBudgetAndRetry) {
  // Reproduces PQ8 4096-dim, 1-chunk, 256-centroid budget accounting:
  // PQ centroids_ (4 MiB) + Lloyd accumulators (8 MiB) + Lloyd centroids_
  // (4 MiB) + Lloyd centroids_matrix_ (4 MiB) = >= 20 MiB live simultaneously.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(28UL << 20));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous)); });

  // Single-chunk large-dim test via NumericalKmeans with 256 centroids x 4096.
  using Algorithm = turbo::NumericalKmeans<float, ailego::ThreadPool>;
  constexpr size_t kCentroids = 256;
  constexpr size_t kDim = 4096;
  constexpr size_t kRows = 256;
  ailego::ThreadPool threads(2, false);
  const size_t baseline = pool.external_used();

  auto run_chunk = [&](size_t headroom_bytes) -> bool {
    ailego::MemoryReservation filler;
    if (pool.available() > headroom_bytes) {
      filler.add(pool.available() - headroom_bytes);
    }
    try {
      Algorithm algorithm(kCentroids, kDim,
                          Algorithm::WorkspacePolicy::kBudgeted);
      auto matrix = std::make_shared<TestLloydMatrix>();
      algorithm.set_feature_matrix_storage(matrix);
      std::vector<float> row(kDim, 0.0f);
      for (size_t i = 0; i < kRows; ++i) {
        row[i % kDim] = static_cast<float>(i + 1);
        algorithm.append(row.data(), kDim);
        if (algorithm.matrix_status() != 0) return false;
      }
      turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool> gen;
      gen.set_chain_length(0);
      algorithm.init_centroids(threads, gen);
      if (algorithm.matrix_status() != 0) return false;
      double cost = 0.0;
      if (!algorithm.cluster_once(threads, &cost)) return false;
      return algorithm.matrix_status() == 0;
    } catch (const std::bad_alloc &) {
      return false;
    }
  };

  // 14 MiB headroom covers 8 MiB accumulators + batch I/O, but NOT the extra
  // 8 MiB for Lloyd centroids_ (4 MiB) + centroids_matrix_ (4 MiB).
  EXPECT_FALSE(run_chunk(14UL << 20));
  EXPECT_EQ(baseline, pool.external_used());

  // 24 MiB headroom covers all 16 MiB of Lloyd resident state + batch scratch.
  EXPECT_TRUE(run_chunk(24UL << 20));
  EXPECT_EQ(baseline, pool.external_used());

  // Multi-threaded multi-chunk overlapping workspaces fail cleanly under tight
  // headroom, release all budget, and succeed once headroom is sufficient.
  auto run_parallel = [&](size_t headroom_bytes) -> int {
    ailego::MemoryReservation filler;
    if (pool.available() > headroom_bytes) {
      filler.add(pool.available() - headroom_bytes);
    }
    constexpr int kWorkers = 4;
    ailego::ThreadPool workers(kWorkers, false);
    auto group = workers.make_group();
    std::atomic<int> arrived{0};
    std::atomic<int> failures{0};
    for (int c = 0; c < kWorkers; ++c) {
      group->submit(ailego::Closure::New([&, c]() {
        bool counted = false;
        auto mark_done = ailego::ScopeGuard::Make([&] {
          if (!counted) arrived.fetch_add(1, std::memory_order_release);
        });
        try {
          ailego::ThreadPool local(1, false);
          // 128 x 512 FP32 per chunk: centroids (256 KiB) + transpose (256 KiB)
          // + double context (512 KiB) = >= 1 MiB per concurrent chunk.
          Algorithm algo(128, 512, Algorithm::WorkspacePolicy::kBudgeted);
          auto matrix = std::make_shared<TestLloydMatrix>();
          algo.set_feature_matrix_storage(matrix);
          std::vector<float> row(512, static_cast<float>(c + 1));
          for (size_t i = 0; i < 128; ++i) {
            row[i % 512] = static_cast<float>(i + c);
            algo.append(row.data(), 512);
          }
          turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool> gen;
          gen.set_chain_length(4);
          algo.init_centroids(local, gen);
          arrived.fetch_add(1, std::memory_order_release);
          counted = true;
          while (arrived.load(std::memory_order_acquire) < kWorkers) {
            std::this_thread::yield();
          }
          double cost = 0.0;
          if (!algo.cluster_once(local, &cost) || algo.matrix_status() != 0) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        } catch (const std::bad_alloc &) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }));
    }
    group->wait_finish();
    return failures.load(std::memory_order_relaxed);
  };

  // 4 concurrent chunks need >= 4 MiB total; 2 MiB headroom must reject.
  EXPECT_GT(run_parallel(2UL << 20), 0);
  EXPECT_EQ(baseline, pool.external_used());
  EXPECT_EQ(0, run_parallel(16UL << 20));
  EXPECT_EQ(baseline, pool.external_used());
}

}  // namespace

TEST(NumericalKmeans, MatrixAssignmentsMatchScalarWithNanAndTies) {
  using Context = turbo::NumericalKmeansContext<float, 4>;
  using Algorithm = ailego::LloydCluster<float, ailego::ThreadPool, Context,
                                         ailego::NumericalVectorArray<float>>;
  ailego::ThreadPool pool(1, false);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  // Duplicate centers occur within and across centroid blocks. The final
  // center also exercises the non-transposed trailing-center path.
  const float centers[] = {nan, 0.0f, 0.0f, 2.0f, nan, 2.0f, 4.0f, nan, 8.0f};
  const float features[] = {
      0.0f, 1.0f, nan,  3.0f, -0.0f, 2.0f,
      5.0f, 8.0f, 9.0f, inf,  -inf,  std::numeric_limits<float>::max(),
      0.0f};
  std::array<size_t, 9> expected{};
  double expected_cost = 0.0;
  for (float feature : features) {
    Algorithm scalar(9, 1);
    for (float center : centers) scalar.mutable_centroids()->append(&center, 1);
    scalar.append(&feature, 1);
    double cost = 0.0;
    ASSERT_TRUE(scalar.cluster_once(pool, &cost));
    expected_cost += cost;
    for (size_t i = 0; i < expected.size(); ++i)
      expected[i] += scalar.context()[i].count();
  }
  EXPECT_EQ((std::array<size_t, 9>{4, 4, 0, 2, 0, 0, 1, 0, 2}), expected);
  Algorithm matrix(9, 1);
  for (float center : centers) matrix.mutable_centroids()->append(&center, 1);
  for (float feature : features) matrix.append(&feature, 1);
  double cost = 0.0;
  ASSERT_TRUE(matrix.cluster_once(pool, &cost));
  EXPECT_DOUBLE_EQ(expected_cost, cost);
  for (size_t i = 0; i < expected.size(); ++i)
    EXPECT_EQ(expected[i], matrix.context()[i].count()) << "centroid=" << i;
}

TEST(NumericalInnerProductKmeans, Kmc2UsesCosineWeightForNormalizedVectors) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {1.0f, 0.0f};
  const float feature[] = {0.6f, 0.8f};
  kmeans.mutable_centroids()->append(centroid, 2);

  ailego::ConditionalBudgetedVector<float> centroid_norms(
      ailego::ConditionalBudgetedAllocator<float>(false));
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, 0.4f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Kmc2UsesNonNegativeWeightForRawVectors) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {3.0f, 4.0f};
  const float feature[] = {6.0f, 8.0f};
  kmeans.mutable_centroids()->append(centroid, 2);

  ailego::ConditionalBudgetedVector<float> centroid_norms(
      ailego::ConditionalBudgetedAllocator<float>(false));
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, 0.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Kmc2NormalizesEachCandidateCentroid) {
  SmallInnerProductKmeans kmeans(2, 2, true);
  const float centroids[][2] = {{100.0f, 0.0f}, {0.0f, 1.0f}};
  const float feature[] = {0.1f, 1.0f};
  for (const auto &centroid : centroids) {
    kmeans.mutable_centroids()->append(centroid, 2);
  }

  ailego::ConditionalBudgetedVector<float> centroid_norms(
      ailego::ConditionalBudgetedAllocator<float>(false));
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, std::sqrt(1.01f) - 1.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Afkmc2UsesSphericalWeights) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {1.0f, 0.0f};
  const float features[][2] = {{0.6f, 0.8f}, {-1.0f, 0.0f}};
  kmeans.mutable_centroids()->append(centroid, 2);
  for (const auto &feature : features) {
    kmeans.append(feature, 2);
  }

  float weights[2] = {};
  SmallInnerProductKmc2Generator::UpdateMatrixScores(&kmeans, 0, 1, weights);

  EXPECT_NEAR(weights[0], 0.4f, 1e-6f);
  EXPECT_NEAR(weights[1], 2.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Afkmc2UsesNonNegativeWeightForRawVectors) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {3.0f, 4.0f};
  const float feature[] = {6.0f, 8.0f};
  kmeans.mutable_centroids()->append(centroid, 2);
  kmeans.append(feature, 2);

  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateCacheScores(&kmeans, &weight);

  EXPECT_NEAR(weight, 0.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans,
     Afkmc2UsesUniformProbabilitiesForZeroWeights) {
  ailego::ConditionalBudgetedVector<float> probabilities(
      {0.0f, 0.0f}, ailego::ConditionalBudgetedAllocator<float>(false));

  SmallInnerProductKmc2Generator::NormalizeProbabilities(&probabilities);

  ASSERT_EQ(2u, probabilities.size());
  EXPECT_FLOAT_EQ(0.5f, probabilities[0]);
  EXPECT_FLOAT_EQ(0.5f, probabilities[1]);
}

TEST(NumericalInnerProductKmeans, NonSphericalKmc2KeepsInnerProductScore) {
  SmallInnerProductKmeans kmeans(1, 2, false);
  const float centroid[] = {1.0f, 0.0f};
  const float feature[] = {0.6f, 0.8f};
  kmeans.mutable_centroids()->append(centroid, 2);

  ailego::ConditionalBudgetedVector<float> centroid_norms(
      ailego::ConditionalBudgetedAllocator<float>(false));
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, -0.6f, 1e-6f);
}

TEST(NumericalKmeans, FP32_General) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalKmeans<float, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<float, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    EXPECT_TRUE(kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, FP16_General) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalKmeans<ailego::Float16, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<ailego::Float16, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    EXPECT_TRUE(kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, INT8_General) {
  const size_t DIMENSION = 20 * 4;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalKmeans<int8_t, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-127, 127);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<int8_t, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = (int8_t)dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    EXPECT_TRUE(kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NibbleKmeans, INT4_General) {
  const size_t DIMENSION = 32;
  const size_t K_VALUE = 63;
  const size_t COUNT = 40000u;

  turbo::NumericalKmeans<int8_t, ailego::ThreadPool> kmeans1;
  turbo::NibbleKmeans<int32_t, ailego::ThreadPool> kmeans2;
  kmeans1.reset(K_VALUE, DIMENSION);
  kmeans2.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-8, 7);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::NumericalVector<int8_t> vec1(DIMENSION);
    ailego::NibbleVector<int32_t> vec2(DIMENSION);

    for (size_t j = 0; j < DIMENSION; ++j) {
      int8_t val = (int8_t)dist(gen);
      vec1[j] = val;
      vec2.set(j, val);
    }
    kmeans1.append(vec1.data(), vec1.size());
    kmeans2.append(vec2.data(), vec2.size());
  }

  ailego::ThreadPool pool;
  {
    const turbo::NumericalKmeans<int8_t, ailego::ThreadPool> &kmeans1_ref =
        kmeans1;
    turbo::Kmc2CentroidsGenerator<decltype(kmeans1_ref), ailego::ThreadPool> g;

    kmeans1.init_centroids(pool);

    g.set_chain_length(20);
    kmeans1.init_centroids(pool, g);

    g.set_assumption_free(true);
    kmeans1.init_centroids(pool, g);

    // Shared centroids
    auto centroids = kmeans1.centroids();
    for (size_t i = 0; i < centroids.count(); ++i) {
      ailego::NibbleVector<int8_t> nvec;
      nvec.assign(centroids[i], centroids.dimension());
      kmeans2.mutable_centroids()->append(
          reinterpret_cast<const uint32_t *>(nvec.data()), nvec.dimension());
    }
  }

  double prev_sse1 = 0.0;
  double prev_sse2 = 0.0;
  for (size_t i = 0; i < 18; ++i) {
    double sse1 = 0.0;
    double sse2 = 0.0;
    EXPECT_TRUE(kmeans1.cluster_once(pool, &sse1));
    EXPECT_TRUE(kmeans2.cluster_once(pool, &sse2));
    printf("1: (%zu) SSE: %f -> %f = %f\n", i, prev_sse1, sse1,
           sse1 - prev_sse1);
    printf("2: (%zu) SSE: %f -> %f = %f\n", i, prev_sse2, sse2,
           sse2 - prev_sse2);
    prev_sse1 = sse1;
    prev_sse2 = sse2;
  }

  auto &cluster1 = kmeans1.context().clusters();
  auto &cluster2 = kmeans2.context().clusters();
  ASSERT_EQ(cluster1.size(), cluster2.size());
  for (size_t i = 0; i < cluster1.size(); ++i) {
    // printf("(%zu) INT8 %f: %zu\n", i, cluster1[i].cost(),
    //        cluster1[i].count());
    // printf("(%zu) INT4 %f: %zu\n", i, cluster2[i].cost(),
    //        cluster2[i].count());

    for (size_t j = 0; j < cluster1[i].accum_.size(); ++j) {
      EXPECT_DOUBLE_EQ(cluster1[i].accum_[j], cluster2[i].accum_[j]);
    }
  }
}

TEST(NumericalKmeans, FP32_General_InnerProduct) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<float, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<float, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    EXPECT_TRUE(kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalInnerProductKmeansContext, NormalizeFloatingPointCentroid) {
  float centroid[] = {3.0f, 4.0f};
  float norm = 0.0f;

  turbo::NumericalInnerProductKmeansContext<float>::Norm2(centroid, 2, &norm);

  EXPECT_FLOAT_EQ(norm, 5.0f);
  EXPECT_FLOAT_EQ(centroid[0], 0.6f);
  EXPECT_FLOAT_EQ(centroid[1], 0.8f);
}

TEST(NumericalKmeansContext, NormalizeFloatingPointCentroid) {
  float centroid[] = {3.0f, 4.0f};
  float norm = 0.0f;

  turbo::NumericalKmeansContext<float>::Norm2(centroid, 2, &norm);

  EXPECT_FLOAT_EQ(norm, 5.0f);
  EXPECT_FLOAT_EQ(centroid[0], 0.6f);
  EXPECT_FLOAT_EQ(centroid[1], 0.8f);
}

TEST(NumericalKmeansContext, KeepIntegerCentroidUnchanged) {
  int8_t centroid[] = {3, 4};
  float norm = 1.0f;

  turbo::NumericalKmeansContext<int8_t>::Norm2(centroid, 2, &norm);

  EXPECT_FLOAT_EQ(norm, 0.0f);
  EXPECT_EQ(centroid[0], 3);
  EXPECT_EQ(centroid[1], 4);
}

TEST(NumericalKmeans, FP16_General_InnerProduct) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<ailego::Float16, ailego::ThreadPool>
      kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<ailego::Float16, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    EXPECT_TRUE(kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, INT8_General_InnerProduct) {
  const size_t DIMENSION = 20 * 4;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<int8_t, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-127, 127);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<int8_t, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = (int8_t)dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    EXPECT_TRUE(kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, FP32_General_InnerProduct_Spherical) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<float, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION, true);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<float, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    EXPECT_TRUE(kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}
