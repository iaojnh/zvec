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

#include <array>
#include <filesystem>
#include <limits>
#include <zvec/ailego/io/file.h>
#include "utility/paged_record_sort.h"

namespace zvec::core {

// Sequential append followed by positioned I/O for sorting. The file has no
// page table or writeback reservation, and only append needs the inline tile.
class FlatKeySpill {
 public:
  int open(const std::string &directory) {
    std::error_code error;
    if (!directory.empty()) {
      std::filesystem::create_directories(
          ailego::FileHelper::PathFromUtf8(directory), error);
      if (!error && file_.create_temporary(directory)) return 0;
    }
    const auto temporary = std::filesystem::temp_directory_path(error);
    if (error ||
        !file_.create_temporary(ailego::FileHelper::PathToUtf8(temporary)))
      return IndexError_OpenFile;
    return 0;
  }

  int append(const KeyOrderRecord &record) {
    if (pending_count_ == pending_.size()) {
      const int ret = finish_append();
      if (ret != 0) return ret;
    }
    pending_[pending_count_++] = record;
    return 0;
  }

  int append(const KeyOrderRecord *records, size_t count) {
    const int ret = finish_append();
    return ret == 0 ? append_records(records, count) : ret;
  }

  int finish_append() {
    if (pending_count_ == 0) return 0;
    const int ret = append_records(pending_.data(), pending_count_);
    if (ret == 0) pending_count_ = 0;
    return ret;
  }

  int resize(size_t bytes) {
    if (bytes > kMaxBytes) return IndexError_IndexFull;
    if (!file_.truncate(bytes)) return IndexError_WriteData;
    size_ = bytes;
    return 0;
  }

  size_t size() const {
    return size_;
  }

  int read(size_t offset, void *data, size_t bytes) {
    if (offset > size_ || bytes > size_ - offset)
      return IndexError_InvalidArgument;
    return file_.read(static_cast<ssize_t>(offset), data, bytes) == bytes
               ? 0
               : IndexError_ReadData;
  }

  int write(size_t offset, const void *data, size_t bytes) {
    if (offset > size_ || bytes > size_ - offset)
      return IndexError_InvalidArgument;
    return write_at(offset, data, bytes);
  }

 private:
  static constexpr size_t kMaxBytes = std::numeric_limits<ssize_t>::max();

  int append_records(const KeyOrderRecord *records, size_t count) {
    if (count > (kMaxBytes - size_) / sizeof(KeyOrderRecord))
      return IndexError_IndexFull;
    const size_t bytes = count * sizeof(KeyOrderRecord);
    const int ret = write_at(size_, records, bytes);
    if (ret == 0) size_ += bytes;
    return ret;
  }

  int write_at(size_t offset, const void *data, size_t bytes) {
    return file_.write(static_cast<ssize_t>(offset), data, bytes) == bytes
               ? 0
               : IndexError_WriteData;
  }

  ailego::File file_;
  std::array<KeyOrderRecord, 256> pending_;
  size_t pending_count_{0};
  size_t size_{0};
};

}  // namespace zvec::core
