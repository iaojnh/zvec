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

// Isolated test target that does NOT link zvec_turbo or rabitqlib so defining
// EIGEN_NO_MALLOC and an active eigen_assert cannot cause ODR conflicts with
// production Eigen translation units (even under -O0).
#include <numeric>
#include <stdexcept>
#include <vector>
#include <gtest/gtest.h>

#define EIGEN_NO_MALLOC
#define eigen_assert(x)                                        \
  do {                                                         \
    if (!(x)) throw std::runtime_error("eigen_assert: " #x);   \
  } while (0)
#include "preprocessor/opq_rotator/opq_rotator_qr.h"

namespace {

TEST(OpqRotatorQrNoMalloc, ProducesOrthogonalMatrixWithoutEigenAllocations) {
  constexpr int kDim = 256;
  std::vector<float> q(kDim * kDim), qr_buf(kDim * kDim);
  std::vector<float> h_coeffs(kDim), temp(kDim);
  ASSERT_NO_THROW(zvec::turbo::GenerateRandomOrthogonalMatrixInPlace(
      q.data(), qr_buf.data(), h_coeffs.data(), temp.data(), kDim, 42));

  for (int i = 0; i < kDim; ++i) {
    const float *row = q.data() + i * kDim;
    for (int j = 0; j <= i; ++j) {
      const double dot =
          std::inner_product(row, row + kDim, q.data() + j * kDim, 0.0);
      ASSERT_NEAR(dot, i == j ? 1.0 : 0.0, 1e-4);
    }
  }
}

}  // namespace
