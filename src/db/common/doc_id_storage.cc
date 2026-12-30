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
#include "doc_id_storage.h"
#include <algorithm>
#include <cstring>
#include "core/utility/temporary_buffer_storage.h"

namespace zvec {

int DocIdStorage::resize(size_t bytes) try {
  if (!size_ && !file_ && memory_.empty()) {
    paged_ = ailego::MemoryLimitPool::get_instance().capacity() != 0;
  }
  if (!paged_) {
    memory_.resize(bytes);
  } else if (bytes) {
    if (!file_) {
      const int ret = core::TemporaryBufferStorage::CreateEmptyWithDefault(
          "", "zvec-doc-ids", &file_, /*allow_current_dir=*/true);
      if (ret != 0) return ret;
    }
    const size_t count = bytes / kChunk + (bytes % kChunk != 0);
    if (count > segments_.capacity())
      segments_.reserve(
          std::max(count, std::max(size_t{8}, segments_.capacity() * 2)));
    while (segments_.size() < count) {
      const std::string name = "chunk" + std::to_string(segments_.size());
      auto segment = file_->storage()->get(name);
      if (!segment) {
        int ret = file_->storage()->append(name, kChunk);
        if (ret != 0) return ret;
        segment = file_->storage()->get(name);
      }
      if (!segment) return core::IndexError_ReadData;
      segments_.push_back(std::move(segment));
    }
  }
  size_ = bytes;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_Runtime;
}

int DocIdStorage::read(size_t offset, void *out, size_t bytes) const try {
  if (offset > size_ || bytes > size_ - offset || (!out && bytes))
    return core::IndexError_InvalidArgument;
  if (!bytes) return 0;
  if (!paged_) {
    std::memcpy(out, memory_.data() + offset, bytes);
    return 0;
  }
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
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_ReadData;
}

int DocIdStorage::write(size_t offset, const void *data, size_t bytes) try {
  if (offset > size_ || bytes > size_ - offset || (!data && bytes))
    return core::IndexError_InvalidArgument;
  if (!bytes) return 0;
  if (!paged_) {
    std::memcpy(memory_.data() + offset, data, bytes);
    return 0;
  }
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
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
} catch (const std::exception &) {
  return core::IndexError_WriteData;
}

}  // namespace zvec
