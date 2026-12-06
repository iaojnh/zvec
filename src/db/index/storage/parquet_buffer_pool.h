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
#include <string>
#include <vector>
#include <arrow/result.h>
#include <zvec/ailego/buffer/external_cache.h>
#include <zvec/ailego/buffer/memory_reservation.h>

namespace arrow {
class Buffer;
class ChunkedArray;
namespace io {
class RandomAccessFile;
}  // namespace io
}  // namespace arrow

namespace parquet {
class FileMetaData;
}  // namespace parquet

namespace zvec {

struct ParquetBufferID {
  std::string filename;
  int column{0};
  int row_group{0};
  uint64_t file_id{0};
  int64_t mtime{0};
  uint64_t device_id{0};
  uint64_t generation{0};
  bool opened_file{false};
  // Cache residency must not extend the file or metadata reservation lifetime.
  std::weak_ptr<arrow::io::RandomAccessFile> input;
  std::weak_ptr<parquet::FileMetaData> metadata;

  ParquetBufferID() = default;
  ParquetBufferID(const std::string &filename, int column, int row_group);

  ParquetBufferID(const std::string &filename,
                  const std::shared_ptr<arrow::io::RandomAccessFile> &file,
                  int column, int row_group);
  ParquetBufferID for_column(int column, int row_group) const;

  const std::string to_string() const;
};

struct ParquetBufferIDHash {
  size_t operator()(const ParquetBufferID &buffer_id) const {
    size_t hash = std::hash<std::string>{}(buffer_id.filename);
    hash = hash * 31 + std::hash<uint64_t>{}(buffer_id.file_id);
    hash = hash * 31 + std::hash<uint64_t>{}(buffer_id.device_id);
    hash = hash * 31 + std::hash<uint64_t>{}(buffer_id.generation);
    hash = hash * 31 + std::hash<int64_t>{}(buffer_id.mtime);
    hash = hash * 31 + std::hash<int>{}(buffer_id.column);
    hash = hash * 31 + std::hash<int>{}(buffer_id.row_group);
    return hash;
  }
};

struct ParquetBufferIDEqual {
  bool operator()(const ParquetBufferID &a, const ParquetBufferID &b) const {
    if (a.filename != b.filename) {
      return false;
    }
    if (a.file_id != b.file_id || a.device_id != b.device_id ||
        a.generation != b.generation) {
      return false;
    }
    if (a.mtime != b.mtime) {
      return false;
    }
    return a.column == b.column && a.row_group == b.row_group;
  }
};

namespace detail {

class ParquetMemoryPool;

struct ParquetBufferPayload {
  ailego::MemoryReservation metadata;
  // Arrow's buffers hold a raw allocator pointer. Destroy them before the
  // shared pool owner, including when an entry outlives the loading reader.
  std::shared_ptr<ParquetMemoryPool> memory_pool;
  std::shared_ptr<arrow::ChunkedArray> arrow{nullptr};
};

class ParquetBufferLoader {
 public:
  using Value = std::shared_ptr<arrow::ChunkedArray>;

  bool load(const ParquetBufferID &buffer_id, ParquetBufferPayload &payload,
            size_t &size);

  Value value(const ParquetBufferPayload &payload) const {
    return payload.arrow;
  }

  void clear(ParquetBufferPayload &payload) const;
};

}  // namespace detail

class ParquetBufferContextHandle {
 public:
  ParquetBufferContextHandle() = default;
  ParquetBufferContextHandle(const ParquetBufferID &buffer_id,
                             std::shared_ptr<arrow::ChunkedArray> arrow)
      : buffer_id_(buffer_id), arrow_(std::move(arrow)) {}
  ParquetBufferContextHandle(const ParquetBufferContextHandle &handle);
  ParquetBufferContextHandle(ParquetBufferContextHandle &&handle)
      : buffer_id_(std::move(handle.buffer_id_)),
        arrow_(std::move(handle.arrow_)) {}

  ~ParquetBufferContextHandle();

  std::shared_ptr<arrow::ChunkedArray> data() {
    return arrow_;
  }

 private:
  ParquetBufferID buffer_id_;
  std::shared_ptr<arrow::ChunkedArray> arrow_{nullptr};
};

class ParquetBufferPool {
 public:
  typedef std::shared_ptr<ParquetBufferPool> Pointer;

  ParquetBufferContextHandle acquire_buffer(ParquetBufferID buffer_id);
  ParquetBufferContextHandle try_acquire_buffer(
      const ParquetBufferID &buffer_id);
  arrow::Result<ParquetBufferContextHandle> acquire_buffer_checked(
      const ParquetBufferID &buffer_id);

  // An empty handle selects streaming. Errors other than a refused cache
  // allocation still propagate to the caller.
  arrow::Result<ParquetBufferContextHandle> acquire_for_read(
      const ParquetBufferID &buffer_id, const parquet::FileMetaData &metadata);

  static ParquetBufferPool &get_instance() {
    static ParquetBufferPool instance;
    return instance;
  }

  ParquetBufferPool(const ParquetBufferPool &) = delete;
  ParquetBufferPool &operator=(const ParquetBufferPool &) = delete;
  ParquetBufferPool(ParquetBufferPool &&) = delete;
  ParquetBufferPool &operator=(ParquetBufferPool &&) = delete;

 private:
  friend class ParquetBufferContextHandle;

  using Cache =
      ailego::ExternalCache<ParquetBufferID, detail::ParquetBufferPayload,
                            detail::ParquetBufferLoader, ParquetBufferIDHash,
                            ParquetBufferIDEqual, /*PayloadOwnsBudget=*/true>;

  ParquetBufferPool() = default;

  arrow::Result<ParquetBufferContextHandle> acquire_cached(
      const ParquetBufferID &buffer_id, bool wait_for_load);

  std::shared_ptr<arrow::ChunkedArray> retain(const ParquetBufferID &buffer_id);

  void release(const ParquetBufferID &buffer_id);

 private:
  Cache cache_;
};

}  // namespace zvec
