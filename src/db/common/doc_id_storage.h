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

#include <cstdint>
#include <memory>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_storage.h>

namespace zvec {

namespace core {
class TemporaryBufferStorage;
}

// Scratch for monotonically growing ID ranges and delete matches. Segments
// share one writable page table; only the segment directory remains on the
// heap.
class DocIdStorage {
 public:
  DocIdStorage() = default;
  DocIdStorage(DocIdStorage &&) = default;
  DocIdStorage &operator=(DocIdStorage &&) = default;
  DocIdStorage(const DocIdStorage &) = delete;
  DocIdStorage &operator=(const DocIdStorage &) = delete;

  int resize(size_t bytes);
  int read(size_t offset, void *out, size_t bytes) const;
  int write(size_t offset, const void *data, size_t bytes);

  bool paged() const {
    return paged_;
  }

 private:
  static constexpr size_t kChunk = 1024 * 1024;
  size_t size_{0};
  bool paged_{false};
  std::shared_ptr<core::TemporaryBufferStorage> file_;
  ailego::BudgetedVector<core::IndexStorage::Segment::Pointer> segments_;
  std::vector<uint8_t> memory_;
};

}  // namespace zvec
