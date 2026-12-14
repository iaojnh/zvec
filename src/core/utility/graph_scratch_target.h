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

#include <string>

namespace zvec::core {

// Optional, per-merge capability. The destination is only used to locate
// scratch space and must never be serialized with the builder parameters.
class GraphScratchTarget {
 public:
  virtual ~GraphScratchTarget() = default;
  virtual void set_graph_scratch_target(const std::string &target) = 0;
};

}  // namespace zvec::core
