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
#pragma once

#include <cstddef>
#include <zvec/ailego/pattern/closure.h>

namespace zvec::turbo {

// PQ already parallelizes independent chunks on its outer pool. Run each
// chunk's serial KMeans tasks on that worker instead of creating another
// single-worker pool and handing every small centroid task to it. Submission
// order, including the order of Lloyd's reductions, remains unchanged.
class SerialTrainingPool {
 public:
  size_t count() const {
    return 1;
  }

  SerialTrainingPool *make_group() {
    return this;
  }

  void submit(ailego::ClosureHandler &&task) {
    task->run();
  }

  void wait_finish() const {}
};

}  // namespace zvec::turbo
