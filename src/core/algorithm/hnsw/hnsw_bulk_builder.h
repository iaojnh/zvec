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

#include <memory>
#include <string>
#include <vector>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_filter.h>
#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_streamer.h>

namespace zvec::core {

class VectorSource;

// Internal fresh-build path. Source records must already match the target's
// stored encoding and remain immutable until the builder is destroyed.
class HnswBulkBuilder final {
 public:
  HnswBulkBuilder(const IndexMeta &meta, const ailego::Params &params,
                  std::shared_ptr<turbo::Quantizer> quantizer,
                  const IndexQueryMeta &vector_meta);
  HnswBulkBuilder(const HnswBulkBuilder &) = delete;
  HnswBulkBuilder &operator=(const HnswBulkBuilder &) = delete;

  // NotImplemented permits fallback before any filters have been evaluated.
  int add_source(IndexProvider::Pointer provider);
  int reserve_source_vectors(size_t &count);
  int prepare(const IndexFilter &filter);
  bool empty() const {
    return vectors_.empty();
  }

  // Build the packed output in a private sibling directory.
  int build(const std::string &target_path, const VectorSource &source,
            uint32_t write_concurrency, ailego::ThreadPool *pool);
  const std::string &packed_path() const {
    return staging_.path();
  }
  bool publish() {
    return staging_.replace();
  }

  // The caller's VectorSource adapter exposes these retained records to the
  // graph without making the algorithm library instantiate interface objects.
  const void *get_vector(uint32_t id) const {
    return id < vectors_.size() ? vectors_[id] : nullptr;
  }

 private:
  IndexMeta meta_;
  ailego::Params params_;
  std::shared_ptr<turbo::Quantizer> quantizer_;
  IndexQueryMeta vector_meta_;
  std::vector<std::shared_ptr<const void>> lifetimes_;
  std::vector<IndexProvider::Pointer> providers_;
  ailego::BudgetedVector<const void *> vectors_;
  ailego::StagedPath staging_;
};

}  // namespace zvec::core
