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
#include <algorithm>
#include <cmath>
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

TEST(OpqRotatorQrNoMalloc, ZeroEigenAllocationsAndOrthogonalityAcrossDims) {
  using zvec::turbo::GenerateRandomOrthogonalMatrixInPlace;
  for (int dim : {256, 512, 1024}) {
    SCOPED_TRACE(dim);
    const size_t width = static_cast<size_t>(dim);
    std::vector<float> q(width * width);
    std::vector<float> qr_buf(width * width);
    std::vector<float> h_coeffs(width);
    std::vector<float> temp(width);

    ASSERT_NO_THROW(GenerateRandomOrthogonalMatrixInPlace(
        q.data(), qr_buf.data(), h_coeffs.data(), temp.data(), dim, 42));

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

}  // namespace
