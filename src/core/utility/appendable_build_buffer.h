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

#include <algorithm>
#include <filesystem>
#include <string>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "temporary_buffer_storage.h"

namespace zvec::core {

// Growable build scratch for one-pass inputs of unknown length. Segments share
// one writable page table; only the segment directory remains on the heap.
class AppendableBuildBuffer {
 public:
  int resize(size_t bytes, const std::string &scratch_directory = {}) {
    if (!file_ && bytes != 0) {
      const int ret = open_scratch(scratch_directory);
      if (ret != 0) return ret;
    }
    const size_t count = bytes / kChunk + (bytes % kChunk != 0);
    if (count > segments_.capacity())
      segments_.reserve(
          std::max(count, std::max(size_t{8}, segments_.capacity() * 2)));
    while (segments_.size() < count) {
      const std::string name = "chunk" + std::to_string(segments_.size());
      const auto &storage = file_->storage();
      const int ret = storage->has(name) ? 0 : storage->append(name, kChunk);
      if (ret != 0) return ret;
      auto segment = storage->get(name);
      if (!segment) return IndexError_ReadData;
      segments_.push_back(std::move(segment));
    }
    size_ = bytes;
    return 0;
  }

  int read(size_t offset, void *out, size_t bytes) const {
    if (offset > size_ || bytes > size_ - offset || (!out && bytes))
      return IndexError_InvalidArgument;
    if (!bytes) return 0;
    auto *dest = static_cast<char *>(out);
    while (bytes) {
      size_t n = std::min(bytes, kChunk - offset % kChunk);
      const auto &segment = segments_[offset / kChunk];
      if (segment->fetch(offset % kChunk, dest, n) != n)
        return segment->read_error();
      bytes -= n;
      offset += n;
      dest += n;
    }
    return 0;
  }

  int write(size_t offset, const void *data, size_t bytes) {
    if (offset > size_ || bytes > size_ - offset || (!data && bytes))
      return IndexError_InvalidArgument;
    if (!bytes) return 0;
    const auto *src = static_cast<const char *>(data);
    while (bytes) {
      size_t n = std::min(bytes, kChunk - offset % kChunk);
      const auto &segment = segments_[offset / kChunk];
      if (segment->write(offset % kChunk, src, n) != n)
        return segment->write_error();
      bytes -= n;
      offset += n;
      src += n;
    }
    return 0;
  }

  size_t size() const {
    return size_;
  }

 private:
  int open_scratch(const std::string &scratch_directory) {
    int ret = IndexError_OpenFile;
    if (!scratch_directory.empty()) {
      const auto directory =
          ailego::FileHelper::PathFromUtf8(scratch_directory);
      ret = TemporaryBufferStorage::CreateEmpty(
          ailego::FileHelper::PathToUtf8(directory / "zvec-flat"), &file_);
      if (ret != IndexError_OpenFile && ret != IndexError_CreateFile)
        return ret;
    }
    std::error_code error;
    const auto directory = std::filesystem::temp_directory_path(error);
    if (error) return ret;
    return TemporaryBufferStorage::CreateEmpty(
        ailego::FileHelper::PathToUtf8(directory / "zvec-flat"), &file_);
  }

  static constexpr size_t kChunk = 1024 * 1024;
  size_t size_{0};
  TemporaryBufferStorage::Pointer file_;
  ailego::BudgetedVector<IndexStorage::Segment::Pointer> segments_;
};

}  // namespace zvec::core
