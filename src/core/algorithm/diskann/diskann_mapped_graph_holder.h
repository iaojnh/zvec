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
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include "utility/ordinal_access_holder.h"
#include "utility/stable_vector_holder.h"

namespace zvec::core {

// Graph-only snapshot for iterators that reuse a row buffer. The mapping
// outlives the key table, which is needed only until add_vector() finishes.
class DiskAnnMappedGraphHolder final : public IndexHolder,
                                       public StableVectorHolder {
 public:
  // Keep the scratch file next to the output, on the same volume. Never
  // publish the staged path. On POSIX drop its name before writing any rows.
  class Mapping {
   public:
    ~Mapping() {
      if (base) ailego::File::TryMemoryUnmapFile(base, bytes, 0);
      // File and StagedPath clean up in that order on all error paths.
    }

    size_t size() const {
      return bytes;
    }

    // Never invalidate a view still pinned by a holder, iterator or worker.
    static int Release(std::shared_ptr<Mapping> *owner) {
      if (owner->use_count() != 1) return IndexError_Runtime;
      int ret = (*owner)->close();
      if (ret == 0) owner->reset();
      return ret;
    }

   private:
    friend class DiskAnnMappedGraphHolder;
    ailego::StagedPath path;
    ailego::File file;
    void *base{nullptr};
    size_t bytes{0};

    int open(const std::string &target) {
      if (!path.prepare(target) ||
          !file.create_exclusive(path.path().c_str())) {
        return IndexError_CreateFile;
      }
#if !defined(_WIN32)
      if (!ailego::FileHelper::DeleteFile(path.path().c_str())) {
        return IndexError_CloseFile;
      }
#endif
      return 0;
    }

    int close() {
      if (base) {
        if (!ailego::File::TryMemoryUnmapFile(base, bytes, 0)) {
          return IndexError_MMapFile;
        }
        base = nullptr;
      }
      if (file.is_valid()) {
#if defined(_WIN32)
        const auto identity = file.identity();
#endif
        file.close();
#if defined(_WIN32)
        if (!ailego::File::DeleteIfSame(path.path(), identity)) {
          return IndexError_CloseFile;
        }
#endif
      }
      return 0;
    }
  };

  static int CopyFrom(const IndexHolder::Pointer &source,
                      const std::string &target, IndexHolder::Pointer *out,
                      std::shared_ptr<Mapping> *mapping) {
    if (!source || !out || !mapping || target.empty() || !source->count() ||
        !source->element_size()) {
      return IndexError_InvalidArgument;
    }
    const size_t count = source->count();
    const size_t stride = source->element_size();
    if (count > (std::numeric_limits<ssize_t>::max)() / stride ||
        count > (std::numeric_limits<size_t>::max)() / sizeof(uint64_t)) {
      return IndexError_Overflow;
    }
    auto snapshot = std::shared_ptr<DiskAnnMappedGraphHolder>(
        new DiskAnnMappedGraphHolder(*source));
    auto &rows = *snapshot->rows_;
    auto &view = *rows.mapping;
    view.bytes = count * stride;
    const int open_ret = view.open(target);
    if (open_ret != 0) {
      LOG_ERROR("Cannot create DiskANN graph scratch for %s, bytes=%zu: %s",
                target.c_str(), view.bytes,
                ailego::FileHelper::GetLastErrorString().c_str());
      return open_ret;
    }

    rows.keys.reserve(count);
    IndexHolder::Iterator::Pointer iter;
    if (int ret = CreateHolderIterator(source.get(), &iter); ret != 0) {
      return ret;
    }
    constexpr size_t kBatchBytes = 4U * 1024U * 1024U;
    const size_t batch =
        std::min(count, std::max<size_t>(1, kBatchBytes / stride));
    std::string buffer;
    buffer.reserve(batch * stride);
    size_t written = 0;
    for (; iter->is_valid(); iter->next()) {
      if (iter->status() != 0) return iter->status();
      if (rows.keys.size() >= count) return IndexError_Mismatch;
      const uint64_t key = iter->key();
      if (iter->status() != 0) return iter->status();
      const void *data = iter->data();
      if (iter->status() != 0) return iter->status();
      if (!data) return IndexError_ReadData;
      rows.keys.push_back(key);
      buffer.append(static_cast<const char *>(data), stride);
      if (buffer.size() == batch * stride || rows.keys.size() == count) {
        const size_t n = view.file.write(buffer.data(), buffer.size());
        written += n;
        if (n != buffer.size()) {
          LOG_ERROR("DiskANN graph scratch short write: %zu/%zu bytes: %s",
                    written, view.bytes,
                    ailego::FileHelper::GetLastErrorString().c_str());
          return IndexError_WriteData;
        }
        buffer.clear();
      }
    }
    if (iter->status() != 0) return iter->status();
    if (rows.keys.size() != count) return IndexError_Mismatch;
    if (view.file.size() != view.bytes) return IndexError_WriteData;

    // FILE_MAP_COPY on Windows would charge commit for the entire view.
    constexpr auto flags =
        ailego::File::MMAP_READONLY | ailego::File::MMAP_SHARED;
    view.base = view.file.map(0, view.bytes, flags);
    if (!view.base) {
      LOG_ERROR("Cannot map DiskANN graph scratch, bytes=%zu: %s", view.bytes,
                ailego::FileHelper::GetLastErrorString().c_str());
      return IndexError_MMapFile;
    }
    *mapping = rows.mapping;
    *out = std::move(snapshot);
    return 0;
  }

  size_t count() const override {
    return rows_->keys.size();
  }
  size_t dimension() const override {
    return dimension_;
  }
  IndexMeta::DataType data_type() const override {
    return type_;
  }
  size_t element_size() const override {
    return rows_->stride;
  }
  bool multipass() const override {
    return true;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<Iterator>(rows_);
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!lifetime) return IndexError_InvalidArgument;
    *lifetime = rows_->mapping;
    return 0;
  }

 private:
  struct Rows {
    std::shared_ptr<Mapping> mapping{std::make_shared<Mapping>()};
    std::vector<uint64_t> keys;
    size_t stride;
  };

  class Iterator final : public IndexHolder::Iterator {
   public:
    explicit Iterator(std::shared_ptr<const Rows> rows)
        : rows_(std::move(rows)) {}
    const void *data() const override {
      return static_cast<const char *>(rows_->mapping->base) +
             position_ * rows_->stride;
    }
    bool is_valid() const override {
      return position_ < rows_->keys.size();
    }
    uint64_t key() const override {
      return rows_->keys[position_];
    }
    void next() override {
      ++position_;
    }

   private:
    std::shared_ptr<const Rows> rows_;
    size_t position_{0};
  };

  explicit DiskAnnMappedGraphHolder(const IndexHolder &source)
      : dimension_(source.dimension()), type_(source.data_type()) {
    rows_->stride = source.element_size();
  }

  const size_t dimension_;
  const IndexMeta::DataType type_;
  std::shared_ptr<Rows> rows_{std::make_shared<Rows>()};
};

}  // namespace zvec::core
