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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <random>
#include <vector>
#include <gtest/gtest.h>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_error.h>
#include "preprocessor/opq_rotator/opq_rotator.h"
#include "zvec/turbo/turbo.h"

namespace zvec::turbo {
class OpqRotatorTestAccess {
 public:
  static int FitRowsWithWritebackHook(
      OpqRotator &rotator, size_t num, const OpqRotator::ReadPairs &read,
      const std::function<void(size_t)> &on_block) {
    return rotator.fit_rows_impl(num, read, on_block);
  }
};
}  // namespace zvec::turbo

namespace {

using zvec::turbo::CpuArchType;
using zvec::turbo::RotateType;

TEST(OpqRotator, FromSerializedRestoresStoredMatrix) {
  zvec::turbo::RotatorSerHeader header{};
  header.magic = zvec::turbo::kRotatorMagic;
  header.version = zvec::turbo::kRotatorSerVersion;
  header.rotator_type = static_cast<uint16_t>(RotateType::kOpq);
  header.in_dim = 2;
  header.out_dim = 2;
  const float matrix[] = {0, -1, 1, 0};
  header.payload_size = sizeof(matrix);
  std::string blob(reinterpret_cast<const char *>(&header), sizeof(header));
  blob.append(reinterpret_cast<const char *>(matrix), sizeof(matrix));

  auto rotator =
      zvec::turbo::OpqRotator::from_serialized(blob.data(), blob.size());
  ASSERT_TRUE(rotator);
  EXPECT_EQ(2, rotator->in_dim());
  const float input[] = {2, 3};
  float rotated[2];
  rotator->apply(input, rotated);
  EXPECT_FLOAT_EQ(-3, rotated[0]);
  EXPECT_FLOAT_EQ(2, rotated[1]);
  float restored[2];
  rotator->apply_inverse(rotated, restored);
  EXPECT_FLOAT_EQ(input[0], restored[0]);
  EXPECT_FLOAT_EQ(input[1], restored[1]);
  std::string saved;
  ASSERT_EQ(0, rotator->serialize(&saved));
  EXPECT_EQ(blob, saved);

  EXPECT_EQ(nullptr, zvec::turbo::OpqRotator::from_serialized(blob.data(),
                                                              blob.size() - 1));
  header.out_dim = 3;
  std::memcpy(&blob[0], &header, sizeof(header));
  EXPECT_EQ(nullptr,
            zvec::turbo::OpqRotator::from_serialized(blob.data(), blob.size()));
}

TEST(OpqRotator, FromSerializedRejectsEmptyInput) {
  EXPECT_EQ(nullptr, zvec::turbo::OpqRotator::from_serialized(nullptr, 0));
}

TEST(OpqRotator, FitsMultipleRowTiles) {
  constexpr size_t kDimension = 64;
  constexpr size_t kRows = 32 * kDimension;
  auto rotator = zvec::turbo::OpqRotator::create(kDimension);
  ASSERT_TRUE(rotator);
  size_t calls = 0;
  ASSERT_EQ(0, rotator->fit_rows(
                   kRows, [&](size_t first, size_t count, float *x, float *y) {
                     ++calls;
                     std::fill_n(x, count * kDimension, 0.0f);
                     std::fill_n(y, count * kDimension, 0.0f);
                     for (size_t row = 0; row < count; ++row) {
                       const size_t column = (first + row) % kDimension;
                       x[row * kDimension + column] = 1.0f;
                       y[row * kDimension + (column ^ 1)] = 1.0f;
                     }
                     return 0;
                   }));
  EXPECT_GT(calls, 1u);
  std::vector<float> input(kDimension), rotated(kDimension);
  input.front() = 1.0f;
  rotator->apply(input.data(), rotated.data());
  for (size_t i = 0; i < kDimension; ++i)
    EXPECT_NEAR(rotated[i], i == 1 ? 1.0f : 0.0f, 1e-5f);
}

TEST(OpqRotator, FitRowsReservationBoundaryOrthogonalityAndWritebackAtomicity) {
  auto &pool = zvec::ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(32 * 1024 * 1024));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  auto reserve_all_except = [&](zvec::ailego::MemoryReservation *filler,
                                size_t headroom) {
    const size_t used = pool.used();
    ASSERT_GT(pool.capacity(), used + headroom);
    filler->add(pool.capacity() - used - headroom);
  };

  // Verify scalar (d=1..4) and tiled (d=5, 128) paths match fit() on
  // orthogonality and reconstruction error.
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t dim : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5},
                     size_t{128}}) {
    SCOPED_TRACE(testing::Message() << "dim=" << dim);
    const size_t rows = dim <= 5 ? 64 : 256;
    std::vector<float> x(rows * dim), x_hat(rows * dim);
    for (float &v : x) v = dist(rng);
    for (float &v : x_hat) v = dist(rng);

    auto ref = zvec::turbo::OpqRotator::create(static_cast<int>(dim), 7);
    auto paged = zvec::turbo::OpqRotator::create(static_cast<int>(dim), 7);
    ASSERT_TRUE(ref && paged);
    ASSERT_EQ(0, ref->fit(x.data(), x_hat.data(), rows));
    ASSERT_EQ(0, paged->fit_rows(
                     rows, [&](size_t first, size_t count, float *ox,
                               float *oy) {
                       std::memcpy(ox, x.data() + first * dim,
                                   count * dim * sizeof(float));
                       std::memcpy(oy, x_hat.data() + first * dim,
                                   count * dim * sizeof(float));
                       return 0;
                     }));

    // Orthogonality check: ||R^T R - I||_inf < 1e-4 via basis vectors.
    std::vector<float> basis(dim, 0.0f), col_i(dim), col_j(dim);
    std::vector<float> cols(dim * dim);
    for (size_t c = 0; c < dim; ++c) {
      std::fill(basis.begin(), basis.end(), 0.0f);
      basis[c] = 1.0f;
      paged->apply(basis.data(), cols.data() + c * dim);
    }
    for (size_t i = 0; i < dim; ++i) {
      for (size_t j = 0; j < dim; ++j) {
        double dot = 0.0;
        for (size_t k = 0; k < dim; ++k) {
          dot += static_cast<double>(cols[i * dim + k]) *
                 static_cast<double>(cols[j * dim + k]);
        }
        EXPECT_NEAR(dot, i == j ? 1.0 : 0.0, 1e-4);
      }
    }

    // Reconstruction error ||R x - x_hat||_F matches fit().
    auto recon_error = [&](const zvec::turbo::OpqRotator &rot) {
      std::vector<float> rx(dim);
      double total = 0.0;
      for (size_t r = 0; r < rows; ++r) {
        rot.apply(x.data() + r * dim, rx.data());
        for (size_t d = 0; d < dim; ++d) {
          const double diff =
              static_cast<double>(rx[d]) - static_cast<double>(x_hat[r * dim + d]);
          total += diff * diff;
        }
      }
      return std::sqrt(total);
    };
    EXPECT_NEAR(recon_error(*ref), recon_error(*paged), 1e-3);
  }

  // Exact reservation boundary for d=128:
  // solver_bytes = (4 * d^2 + d) * sizeof(double) = 525,312 bytes.
  // 5 * d^2 * sizeof(double) = 655,360 bytes.
  constexpr size_t kDim = 128;
  constexpr size_t kRows = 64;
  constexpr size_t kSolverBytes = (4 * kDim * kDim + kDim) * sizeof(double);
  constexpr size_t kFiveMatricesBytes = 5 * kDim * kDim * sizeof(double);
  std::vector<float> x(kRows * kDim), x_hat(kRows * kDim);
  for (float &v : x) v = dist(rng);
  for (float &v : x_hat) v = dist(rng);

  zvec::turbo::OpqRotator::Pointer rotator;
  ASSERT_EQ(0, zvec::turbo::OpqRotator::create_for_training(
                   static_cast<int>(kDim), &rotator, 19, /*budgeted=*/true));
  std::string initial_blob;
  ASSERT_EQ(0, rotator->serialize(&initial_blob));

  // 1) Strictly below solver_bytes: rejected before read callback runs.
  {
    zvec::ailego::MemoryReservation filler;
    reserve_all_except(&filler, kSolverBytes - 64);
    size_t read_calls = 0;
    EXPECT_EQ(
        zvec::core::IndexError_NoMemory,
        rotator->fit_rows(
            kRows, [&](size_t, size_t, float *, float *) {
              ++read_calls;
              return 0;
            }));
    EXPECT_EQ(0u, read_calls);
  }
  std::string after_reject;
  ASSERT_EQ(0, rotator->serialize(&after_reject));
  EXPECT_EQ(initial_blob, after_reject);

  // 2) Writeback-stage fault injection (after block 0): old rotation matrix
  // remains byte-for-byte intact.
  {
    size_t seen_blocks = 0;
    EXPECT_EQ(
        zvec::core::IndexError_NoMemory,
        zvec::turbo::OpqRotatorTestAccess::FitRowsWithWritebackHook(
            *rotator, kRows,
            [&](size_t first, size_t count, float *ox, float *oy) {
              std::memcpy(ox, x.data() + first * kDim,
                          count * kDim * sizeof(float));
              std::memcpy(oy, x_hat.data() + first * kDim,
                          count * kDim * sizeof(float));
              return 0;
            },
            [&](size_t block_idx) {
              ++seen_blocks;
              if (block_idx == 1) throw std::bad_alloc();
            }));
    EXPECT_GE(seen_blocks, 2u);
  }
  std::string after_writeback_fail;
  ASSERT_EQ(0, rotator->serialize(&after_writeback_fail));
  EXPECT_EQ(initial_blob, after_writeback_fail);

  // 3) Budget between 4d^2 and 5d^2 (solver_bytes + room for x/x_hat tiles,
  // still strictly below 5 * d^2 * sizeof(double)): succeeds cleanly.
  constexpr size_t kBetweenFourAndFive = kSolverBytes + 64 * 1024;
  static_assert(kBetweenFourAndFive < kFiveMatricesBytes);
  {
    zvec::ailego::MemoryReservation filler;
    reserve_all_except(&filler, kBetweenFourAndFive);
    ASSERT_EQ(0, rotator->fit_rows(
                     kRows, [&](size_t first, size_t count, float *ox,
                                float *oy) {
                       std::memcpy(ox, x.data() + first * kDim,
                                   count * kDim * sizeof(float));
                       std::memcpy(oy, x_hat.data() + first * kDim,
                                   count * kDim * sizeof(float));
                       return 0;
                     }));
  }
  std::string after_fit;
  ASSERT_EQ(0, rotator->serialize(&after_fit));
  EXPECT_NE(initial_blob, after_fit);
}

TEST(OpqRotatorTest, BudgetedContinuousFitAndInitialQrHonorTargetBudget) {
  using zvec::turbo::OpqRotator;
  auto &pool = zvec::ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(16 * 1024 * 1024));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  auto reserve_all_except = [&](zvec::ailego::MemoryReservation *filler,
                                size_t remaining) {
    const size_t reserved = std::max(pool.used(), pool.committed());
    ASSERT_GT(pool.capacity(), reserved + remaining);
    filler->add(pool.capacity() - reserved - remaining);
  };

  constexpr size_t kDim = 128;
  constexpr size_t kRows = 256;
  constexpr size_t kMatrixBytes = kDim * kDim * sizeof(float);  // 64 KiB
  // Peak during create_for_training(): resident matrix_ (d^2) + qr_buf (d^2) +
  // h_coeffs (d) + temp (d), each carrying a small ConditionalBudgetedAllocator
  // header (<= 64 B).
  constexpr size_t kQrTempBytes =
      (kDim * kDim + 2 * kDim) * sizeof(float);  // 65 KiB
  constexpr size_t kSolverBytes =
      (4 * kDim * kDim + kDim) * sizeof(double);  // ~513 KiB
  constexpr size_t kFiveMatricesBytes =
      5 * kDim * kDim * sizeof(double);  // 640 KiB

  // 1) Initial QR allocates all 4 buffers via ConditionalBudgetedVector with
  //    zero Eigen heap allocations, rejecting below 2*d^2 + 2*d floats and
  //    succeeding right above it (accounting for 4 allocator headers).
  OpqRotator::Pointer rotator;
  {
    zvec::ailego::MemoryReservation filler;
    reserve_all_except(&filler, kMatrixBytes + kQrTempBytes - 512);
    EXPECT_EQ(
        zvec::core::IndexError_NoMemory,
        OpqRotator::create_for_training(kDim, &rotator, 42, /*budgeted=*/true));
    EXPECT_EQ(nullptr, rotator);
  }
  const size_t before_create = pool.external_used();
  {
    zvec::ailego::MemoryReservation filler;
    reserve_all_except(&filler, kMatrixBytes + kQrTempBytes + 512);
    ASSERT_EQ(0, OpqRotator::create_for_training(kDim, &rotator, 42,
                                                 /*budgeted=*/true));
    ASSERT_NE(nullptr, rotator);
  }
  // Only the resident float rotation matrix (+ allocator header) remains
  // charged after init; the QR temporary reservation has been released.
  const size_t after_create = pool.external_used();
  EXPECT_GE(after_create, before_create + kMatrixBytes);
  EXPECT_LT(after_create, before_create + kMatrixBytes + 1024);

  // 2) Non-paged budgeted fit() enforces (4d^2 + d) * sizeof(double) without
  //    allocating a fifth double square matrix, and matches unbudgeted fit().
  std::mt19937 rng(73);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> x(kRows * kDim), x_hat(kRows * kDim);
  for (auto &v : x) v = dist(rng);
  for (auto &v : x_hat) v = dist(rng);

  auto heap_ref = OpqRotator::create(kDim, 42);
  ASSERT_NE(nullptr, heap_ref);
  ASSERT_EQ(0, heap_ref->fit(x.data(), x_hat.data(), kRows, false));

  std::string initial_blob;
  ASSERT_EQ(0, rotator->serialize(&initial_blob));
  {
    zvec::ailego::MemoryReservation filler;
    reserve_all_except(&filler, kSolverBytes - 4096);
    EXPECT_EQ(zvec::core::IndexError_NoMemory,
              rotator->fit(x.data(), x_hat.data(), kRows, /*budgeted=*/true));
  }
  std::string after_reject;
  ASSERT_EQ(0, rotator->serialize(&after_reject));
  EXPECT_EQ(initial_blob, after_reject);

  constexpr size_t kBetweenFourAndFive = kSolverBytes + 16 * 1024;
  static_assert(kBetweenFourAndFive < kFiveMatricesBytes);
  {
    zvec::ailego::MemoryReservation filler;
    reserve_all_except(&filler, kBetweenFourAndFive);
    ASSERT_EQ(0,
              rotator->fit(x.data(), x_hat.data(), kRows, /*budgeted=*/true));
  }
  EXPECT_EQ(after_create, pool.external_used());

  // Verify orthogonality and numerical equivalence against heap fit().
  std::vector<float> sample(kDim), got(kDim), expected(kDim), back(kDim);
  for (size_t d = 0; d < kDim; ++d) sample[d] = x[d];
  rotator->apply(sample.data(), got.data());
  heap_ref->apply(sample.data(), expected.data());
  rotator->apply_inverse(got.data(), back.data());
  for (size_t d = 0; d < kDim; ++d) {
    EXPECT_NEAR(expected[d], got[d], 1e-4f);
    EXPECT_NEAR(sample[d], back[d], 1e-4f);
  }
}

TEST(OpqRotator, CreateProducesOrthogonalMatrixAcrossDims) {
  using zvec::turbo::OpqRotator;
  for (int dim : {256, 512, 1024}) {
    SCOPED_TRACE(dim);
    const size_t width = static_cast<size_t>(dim);
    auto rotator = OpqRotator::create(dim, 42);
    ASSERT_NE(nullptr, rotator);
    std::string blob;
    ASSERT_EQ(0, rotator->serialize(&blob));
    ASSERT_EQ(
        sizeof(zvec::turbo::RotatorSerHeader) + width * width * sizeof(float),
        blob.size());
    const auto *q = reinterpret_cast<const float *>(
        blob.data() + sizeof(zvec::turbo::RotatorSerHeader));

    const size_t check_rows = dim <= 256 ? width : 32;
    float max_err = 0.0f;
    for (size_t i = 0; i < check_rows; ++i) {
      for (size_t j = 0; j < width; ++j) {
        double dot = 0.0;
        for (size_t k = 0; k < width; ++k) {
          dot += static_cast<double>(q[k * width + i]) *
                 static_cast<double>(q[k * width + j]);
        }
        const float err =
            std::fabs(static_cast<float>(dot) - (i == j ? 1.0f : 0.0f));
        max_err = std::max(max_err, err);
      }
    }
    EXPECT_LT(max_err, 1e-4f);
  }
}

// Dense GEMV equivalence: the ISA kernels must match the scalar kernel
// element-wise for any square matrix (orthogonality is irrelevant to the
// kernel math).  Dimensions span SIMD lane boundaries and odd tails.
static void check_opq_kernels_match_scalar(CpuArchType arch) {
  const auto simd = zvec::turbo::get_rotator_kernels(RotateType::kOpq, arch);
  const auto scalar =
      zvec::turbo::get_rotator_kernels(RotateType::kOpq, CpuArchType::kScalar);
  ASSERT_TRUE(simd.rotate && simd.unrotate);
  ASSERT_TRUE(scalar.rotate && scalar.unrotate);
  if (simd.rotate == scalar.rotate) {
    GTEST_SKIP() << "No ISA-specific OPQ kernel selected for this CPU";
  }

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const size_t dims[] = {1, 7, 8, 31, 32, 33, 63, 64, 65, 128, 960, 963};
  for (const size_t dim : dims) {
    SCOPED_TRACE(testing::Message() << "dim=" << dim);
    std::vector<float> matrix(dim * dim);
    std::vector<float> x(dim);
    for (auto &v : matrix) v = dist(rng);
    for (auto &v : x) v = dist(rng);

    std::vector<float> expected(dim), got(dim);

    scalar.rotate(x.data(), expected.data(), dim, dim, matrix.data());
    simd.rotate(x.data(), got.data(), dim, dim, matrix.data());
    for (size_t r = 0; r < dim; ++r) {
      EXPECT_NEAR(expected[r], got[r], 1e-2f) << "rotate row " << r;
    }

    scalar.unrotate(x.data(), expected.data(), dim, dim, matrix.data());
    simd.unrotate(x.data(), got.data(), dim, dim, matrix.data());
    for (size_t r = 0; r < dim; ++r) {
      EXPECT_NEAR(expected[r], got[r], 1e-2f) << "unrotate row " << r;
    }
  }
}

TEST(OpqRotateKernels, Avx2MatchesScalar) {
  check_opq_kernels_match_scalar(CpuArchType::kAVX2);
}

TEST(OpqRotateKernels, Avx512MatchesScalar) {
  check_opq_kernels_match_scalar(CpuArchType::kAVX512);
}

// Round trip through the dispatched kernels: unrotate(rotate(x)) == x, which
// also catches a transposed-matrix mix-up between the two directions.
TEST(OpqRotateKernels, RoundTripIsIdentityOnAutoDispatch) {
  const auto kernels =
      zvec::turbo::get_rotator_kernels(RotateType::kOpq, CpuArchType::kAuto);
  ASSERT_TRUE(kernels.rotate && kernels.unrotate);

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const size_t dim = 960;
  // Random orthogonal matrix via Gram-Schmidt on random rows.
  std::vector<float> matrix(dim * dim);
  for (auto &v : matrix) v = dist(rng);
  for (size_t r = 0; r < dim; ++r) {
    float *row = matrix.data() + r * dim;
    for (size_t p = 0; p < r; ++p) {
      const float *prev = matrix.data() + p * dim;
      float dot = 0.0f;
      for (size_t c = 0; c < dim; ++c) dot += row[c] * prev[c];
      for (size_t c = 0; c < dim; ++c) row[c] -= dot * prev[c];
    }
    float norm = 0.0f;
    for (size_t c = 0; c < dim; ++c) norm += row[c] * row[c];
    norm = std::sqrt(norm);
    for (size_t c = 0; c < dim; ++c) row[c] /= norm;
  }

  std::vector<float> x(dim), rotated(dim), back(dim);
  for (auto &v : x) v = dist(rng);

  kernels.rotate(x.data(), rotated.data(), dim, dim, matrix.data());
  kernels.unrotate(rotated.data(), back.data(), dim, dim, matrix.data());
  for (size_t r = 0; r < dim; ++r) {
    EXPECT_NEAR(x[r], back[r], 1e-3f) << "row " << r;
  }
}

}  // namespace
