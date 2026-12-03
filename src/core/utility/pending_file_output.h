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
#include <array>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>

namespace zvec::core {

// A complete output waiting for its requested name. Short-write recovery
// retains a small output in memory or spills it to a private directory in
// parts that fit the write limit. A failed publish leaves the parts intact.
class PendingFileOutput {
 public:
  PendingFileOutput() = default;
  PendingFileOutput(std::string destination, size_t accepted_prefix_bytes)
      : spill_destination_(std::move(destination)),
        part_limit_(accepted_prefix_bytes == 0
                        ? std::numeric_limits<size_t>::max()
                        : accepted_prefix_bytes) {}

  bool prepare(const std::string &destination) {
    return staged_.prepare(destination, /*defer_parent_creation=*/true);
  }

  const std::string &path() const {
    return staged_.path();
  }

  void append(const void *data, size_t length) {
    if (length > std::numeric_limits<size_t>::max() - size_) {
      throw std::bad_alloc();
    }
    if (length == 0) return;
    const auto *bytes = static_cast<const char *>(data);
    if (!spill_ && !spill_unavailable_ && size_ + length <= kBlockBytes) {
      try {
        append_memory(bytes, length);
        size_ += length;
        return;
      } catch (const std::bad_alloc &) {
        // A tight memory budget can require spilling even a small result.
      }
    }
    if (!spill_ && !spill_unavailable_) start_spill();

    size_t written = 0;
    if (!spill_unavailable_) {
      written = append_parts(bytes, length);
      spill_unavailable_ = written != length;
    }
    // A filesystem that cannot accept the spill can still recover when the
    // remaining output fits the ordinary charged memory budget.
    append_memory(bytes + written, length - written);
    size_ += length;
  }

  size_t size() const {
    return size_;
  }

  void retain_partial_file(ailego::File file) noexcept {
    partial_file_ = std::move(file);
  }

  int publish(const std::string &destination) {
    if (!staged_.path().empty()) {
      return staged_.publish() ? 0 : IndexError_CreateFile;
    }

    part_.close();
    if (partial_file_.is_valid() && destination == spill_destination_) {
      const auto identity = partial_file_.identity();
      if (identity == ailego::File::IdentifyPath(destination)) {
        // The file can be writable even when the directory forbids removal.
        // Write through the retained handle so a replacement is never changed.
        if (!partial_file_.seek(0, ailego::File::Origin::Begin) ||
            !partial_file_.truncate(0)) {
          return IndexError_WriteData;
        }
        const int ret = replay(partial_file_);
        if (ret != 0) return ret;
        return identity == ailego::File::IdentifyPath(destination)
                   ? 0
                   : IndexError_CreateFile;
      }
    }

    // The attempt owns its staging path. Another write failure discards
    // only that attempt and leaves the complete output retryable.
    ailego::StagedPath attempt;
    if (!attempt.prepare(destination, /*defer_parent_creation=*/true)) {
      return IndexError_CreateFile;
    }
    ailego::File file;
    if (!file.create_exclusive(attempt.path().c_str())) {
      return IndexError_CreateFile;
    }
    if (const int ret = replay(file); ret != 0) return ret;
    file.close();
    return attempt.publish() ? 0 : IndexError_CreateFile;
  }

 private:
  static constexpr size_t kBlockBytes = 64 * 1024;

  int replay(ailego::File &file) const {
    if (const int ret = replay_parts(file); ret != 0) return ret;
    for (const auto &block : blocks_) {
      if (file.write(block.data(), block.size()) != block.size()) {
        return IndexError_WriteData;
      }
    }
    return 0;
  }

  void append_memory(const char *bytes, size_t length) {
    while (length != 0) {
      if (blocks_.empty() || blocks_.back().size() == kBlockBytes) {
        ailego::BudgetedVector<char> block;
        block.reserve(kBlockBytes);
        blocks_.push_back(std::move(block));
      }
      auto &block = blocks_.back();
      const size_t count = std::min(length, kBlockBytes - block.size());
      block.insert(block.end(), bytes, bytes + count);
      bytes += count;
      length -= count;
    }
  }

  void start_spill() {
    auto spill = std::make_unique<ailego::StagedPath>();
    if (!spill->prepare(spill_destination_, /*defer_parent_creation=*/true)) {
      spill_unavailable_ = true;
      return;
    }
    spill_ = std::move(spill);
    if (blocks_.empty()) return;
    // Before switching to spill, at most one block has been retained.
    auto &block = blocks_.front();
    const size_t written = append_parts(block.data(), block.size());
    if (written == block.size()) {
      blocks_.clear();
    } else {
      block.erase(block.begin(), block.begin() + written);
      spill_unavailable_ = true;
    }
  }

  std::string part_path(size_t index) const {
    return spill_->path() + "." + std::to_string(index);
  }

  size_t append_parts(const char *bytes, size_t length) {
    size_t total = 0;
    while (total < length) {
      if (!part_.is_valid()) {
        if (!part_.create_exclusive(part_path(part_count_).c_str())) break;
        part_size_ = 0;
      }
      const size_t count = std::min(length - total, part_limit_ - part_size_);
      const size_t written = part_.write(bytes + total, count);
      if (part_size_ == 0) {
        // No progress even in a new file, for example after running out of
        // disk space. Keep any completed parts and stop creating new files.
        if (written == 0) break;
        ++part_count_;
      }
      part_size_ += written;
      total += written;
      if (written != count) part_limit_ = part_size_;
      if (part_size_ == part_limit_) part_.close();
    }
    spill_size_ += total;
    return total;
  }

  int replay_parts(ailego::File &output) const {
    if (part_count_ == 0) return 0;
    std::array<char, kBlockBytes> buffer;
    size_t copied = 0;
    for (size_t index = 0; index < part_count_; ++index) {
      ailego::File part;
      if (!part.open(part_path(index), /*rdonly=*/true)) {
        return IndexError_ReadData;
      }
      const size_t bytes = part.size();
      if (bytes == 0 || bytes > spill_size_ - copied)
        return IndexError_ReadData;
      for (size_t left = bytes; left != 0;) {
        const size_t count = std::min(left, buffer.size());
        if (part.read(buffer.data(), count) != count)
          return IndexError_ReadData;
        if (output.write(buffer.data(), count) != count) {
          return IndexError_WriteData;
        }
        left -= count;
      }
      copied += bytes;
    }
    return copied == spill_size_ ? 0 : IndexError_ReadData;
  }

  ailego::StagedPath staged_;
  std::string spill_destination_;
  std::unique_ptr<ailego::StagedPath> spill_;
  ailego::File part_;
  ailego::File partial_file_;
  ailego::BudgetedVector<ailego::BudgetedVector<char>> blocks_;
  size_t part_limit_{std::numeric_limits<size_t>::max()};
  size_t part_count_{0};
  size_t part_size_{0};
  size_t spill_size_{0};
  size_t size_{0};
  bool spill_unavailable_{false};
};

class FileDumpRecovery {
 public:
  virtual ~FileDumpRecovery() = default;
  virtual void enable_write_recovery(const std::string &destination) = 0;
  virtual int write_error() const = 0;
  virtual void discard() noexcept = 0;
  virtual std::shared_ptr<PendingFileOutput> take_pending_output() = 0;
};

}  // namespace zvec::core
