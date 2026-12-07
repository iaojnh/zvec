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

#include "parquet_buffer_pool.h"
#include <sys/stat.h>
#include <atomic>
#include <optional>
#if defined(_WIN32) || defined(_WIN64)
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <arrow/array/array_binary.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <arrow/pretty_print.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/table.h>
#include <arrow/util/byte_size.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include "parquet_memory_pool.h"

namespace zvec {

namespace {

#if defined(_WIN32) || defined(_WIN64)
bool ReadFileIdentity(HANDLE handle, ParquetBufferID &id) {
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(handle, &info)) return false;
  id.file_id =
      (static_cast<uint64_t>(info.nFileIndexHigh) << 32) | info.nFileIndexLow;
  id.device_id = info.dwVolumeSerialNumber;
  id.mtime = static_cast<int64_t>(
      (static_cast<uint64_t>(info.ftLastWriteTime.dwHighDateTime) << 32) |
      info.ftLastWriteTime.dwLowDateTime);
  return true;
}
#else
void ReadFileIdentity(const struct stat &info, ParquetBufferID &id) {
  id.file_id = info.st_ino;
  id.device_id = info.st_dev;
#if defined(__APPLE__)
  id.mtime = static_cast<int64_t>(info.st_mtimespec.tv_sec) * 1000000000 +
             info.st_mtimespec.tv_nsec;
#else
  id.mtime = static_cast<int64_t>(info.st_mtim.tv_sec) * 1000000000 +
             info.st_mtim.tv_nsec;
#endif
}
#endif

bool ReadOpenedFileIdentity(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    ParquetBufferID &id) {
  int fd = -1;
  if (auto *readable = dynamic_cast<arrow::io::ReadableFile *>(file.get())) {
    fd = readable->file_descriptor();
  } else if (auto *mapped =
                 dynamic_cast<arrow::io::MemoryMappedFile *>(file.get())) {
    fd = mapped->file_descriptor();
  }
#if defined(_WIN32) || defined(_WIN64)
  return fd >= 0 &&
         ReadFileIdentity(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), id);
#else
  struct stat info;
  if (fd < 0 || fstat(fd, &info) != 0) return false;
  ReadFileIdentity(info, id);
  return true;
#endif
}

// Opaque streams and unavailable path identities cannot share entries across
// opens.
uint64_t NextGeneration() {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

ParquetBufferID::ParquetBufferID(const std::string &filename, int column,
                                 int row_group)
    : filename(filename), column(column), row_group(row_group) {
  const auto path = ailego::FileHelper::PathFromUtf8(filename);
#if defined(_WIN32) || defined(_WIN64)
  const HANDLE handle =
      CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle != INVALID_HANDLE_VALUE) {
    const bool identified = ReadFileIdentity(handle, *this);
    CloseHandle(handle);
    if (identified) return;
  }
#else
  struct stat info;
  if (stat(path.c_str(), &info) == 0) {
    ReadFileIdentity(info, *this);
    return;
  }
#endif
  generation = NextGeneration();
}

ParquetBufferID::ParquetBufferID(
    const std::string &filename,
    const std::shared_ptr<arrow::io::RandomAccessFile> &file, int column,
    int row_group)
    : filename(filename),
      column(column),
      row_group(row_group),
      opened_file(true),
      input(file) {
  if (!ReadOpenedFileIdentity(file, *this)) generation = NextGeneration();
}

ParquetBufferID ParquetBufferID::for_column(int new_column,
                                            int new_row_group) const {
  auto id = *this;
  id.column = new_column;
  id.row_group = new_row_group;
  if (opened_file && !generation) {
    auto file = input.lock();
    if (file && ReadOpenedFileIdentity(file, id) &&
        (id.file_id != file_id || id.device_id != device_id ||
         id.mtime != mtime)) {
      id.metadata.reset();
    }
  }
  return id;
}

const std::string ParquetBufferID::to_string() const {
  std::string msg{"Buffer["};
  msg += "parquet: " + filename + "[" + std::to_string(file_id) + "]" +
         ", column: " + std::to_string(column) +
         ", row_group: " + std::to_string(row_group);
  msg += ", mtime: " + std::to_string(mtime);
  msg += "]";
  return msg;
}

ParquetBufferContextHandle::ParquetBufferContextHandle(
    const ParquetBufferContextHandle &handle)
    : buffer_id_(handle.buffer_id_) {
  if (handle.arrow_) {
    arrow_ = ParquetBufferPool::get_instance().retain(buffer_id_);
  }
}

ParquetBufferContextHandle::~ParquetBufferContextHandle() {
  if (arrow_) {
    ParquetBufferPool::get_instance().release(buffer_id_);
  }
}

namespace {
struct ParquetLoadError {
  arrow::Status status;
};

bool CacheHasHeadroom(const ParquetBufferID &id,
                      const parquet::FileMetaData &metadata) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (!budget.capacity()) return true;
  constexpr size_t kDecodeHeadroom = 2 * 1024 * 1024;
  const size_t available = budget.prefetch_available();
  if (available <= kDecodeHeadroom) return false;
  // Leave space for the decoder and for growing a buffer before its previous
  // backing can be released. Parquet sizes are only estimates.
  size_t remaining = (available - kDecodeHeadroom) / 2;
  if (id.row_group < 0 || id.row_group >= metadata.num_row_groups()) {
    return false;
  }
  const auto group = metadata.RowGroup(id.row_group);
  const auto rows = group->num_rows();
  if (rows < 0 || static_cast<uint64_t>(rows) > remaining / sizeof(int64_t))
    return false;
  remaining -= static_cast<size_t>(rows) * sizeof(int64_t);
  const auto leaves = detail::ParquetLeafColumns(metadata, {id.column});
  for (const int leaf : leaves) {
    const auto bytes = group->ColumnChunk(leaf)->total_uncompressed_size();
    if (bytes < 0 || static_cast<uint64_t>(bytes) > remaining) return false;
    remaining -= static_cast<size_t>(bytes);
  }
  return !leaves.empty();
}

arrow::Status LoadColumn(const ParquetBufferID &id,
                         detail::ParquetBufferPayload &payload) {
  payload.memory_pool = detail::GetParquetMemoryPool();
  auto *pool = payload.memory_pool.get();
  auto input = id.input.lock();
  if (!input) {
    if (id.opened_file) {
      return arrow::Status::Invalid(
          "Opened Parquet file is no longer available");
    }
    ARROW_ASSIGN_OR_RAISE(input,
                          arrow::io::ReadableFile::Open(id.filename, pool));
  }
  // A legacy path key may race with a rename between stat and open. Never
  // publish the replacement's data under the original descriptor's key.
  if (!id.generation) {
    ParquetBufferID observed;
    if (!ReadOpenedFileIdentity(input, observed) ||
        observed.file_id != id.file_id || observed.device_id != id.device_id ||
        observed.mtime != id.mtime) {
      return arrow::Status::IOError("Parquet file changed before cache load");
    }
  }
  ARROW_ASSIGN_OR_RAISE(auto reader, detail::OpenManagedParquetReader(
                                         input, pool, id.metadata.lock()));
  const auto metadata = reader->parquet_reader()->metadata();
  if (id.row_group < 0 || id.row_group >= metadata->num_row_groups()) {
    return arrow::Status::Invalid("Invalid Parquet row group");
  }
  const auto leaves = detail::ParquetLeafColumns(*metadata, {id.column});
  if (leaves.empty()) return arrow::Status::Invalid("Invalid Parquet column");
  const auto batch_rows =
      detail::ParquetDecodeBatchRows(*metadata, id.row_group, leaves);
  reader->set_batch_size(batch_rows);
  ARROW_ASSIGN_OR_RAISE(auto batches,
                        reader->GetRecordBatchReader({id.row_group}, leaves));
  if (batches->schema()->num_fields() != 1) {
    return arrow::Status::Invalid("Expected one Parquet column");
  }
  const auto rows = metadata->RowGroup(id.row_group)->num_rows();
  if (rows < 0) return arrow::Status::Invalid("Invalid Parquet row count");
  const auto chunks =
      static_cast<size_t>(rows / batch_rows + (rows % batch_rows != 0));
  payload.metadata.add_array(chunks,
                             sizeof(arrow::ArrayData) + sizeof(arrow::Array));
  ARROW_ASSIGN_OR_RAISE(auto table, batches->ToTable());
  payload.arrow = table->column(0);
  return arrow::Status::OK();
}
}  // namespace

bool detail::ParquetBufferLoader::load(const ParquetBufferID &buffer_id,
                                       ParquetBufferPayload &payload,
                                       size_t &size) {
  auto status = LoadColumn(buffer_id, payload);
  if (!status.ok()) throw ParquetLoadError{std::move(status)};
  if (!payload.arrow) {
    throw ParquetLoadError{arrow::Status::Invalid("Missing Parquet column")};
  }
  size = arrow::util::TotalBufferSize(*payload.arrow);
  return true;
}

void detail::ParquetBufferLoader::clear(ParquetBufferPayload &payload) const {
  payload.arrow.reset();
  payload.memory_pool.reset();
  payload.metadata.retain_at_most(0);
}

ParquetBufferContextHandle ParquetBufferPool::acquire_buffer(
    ParquetBufferID buffer_id) {
  auto result = acquire_buffer_checked(buffer_id);
  if (!result.ok()) {
    LOG_ERROR("Failed to acquire parquet buffer: %s: %s",
              buffer_id.to_string().c_str(),
              result.status().ToString().c_str());
    return {};
  }
  return std::move(*result);
}

arrow::Result<ParquetBufferContextHandle>
ParquetBufferPool::acquire_buffer_checked(const ParquetBufferID &buffer_id) {
  const auto context = ailego::MemoryLimitPool::CurrentReadAdmission();
  // A logical read can stream on a cache miss. Do not join an optional
  // column load owned by another read when cancellation must remain local.
  return acquire_cached(buffer_id, /*wait_for_load=*/!context);
}

ParquetBufferContextHandle ParquetBufferPool::try_acquire_buffer(
    const ParquetBufferID &buffer_id) {
  auto column = cache_.retain(buffer_id);
  if (!column) return {};
  try {
    return ParquetBufferContextHandle(buffer_id, std::move(column));
  } catch (...) {
    cache_.release(buffer_id);
    throw;
  }
}

arrow::Result<ParquetBufferContextHandle> ParquetBufferPool::acquire_cached(
    const ParquetBufferID &buffer_id, bool wait_for_load) try {
  const auto context = ailego::MemoryLimitPool::CurrentReadAdmission();
  if (context && context->cancelled())
    return arrow::Status::Cancelled("Parquet cache load cancelled");
  std::optional<ailego::MemoryLimitPool::ScopedNoAdmissionWait> optional;
  if (!wait_for_load) optional.emplace();
  auto arrow =
      wait_for_load ? cache_.acquire(buffer_id) : cache_.try_acquire(buffer_id);
  if (!arrow)
    return arrow::Status::OutOfMemory("Parquet cache admission refused");
  try {
    return ParquetBufferContextHandle(buffer_id, std::move(arrow));
  } catch (...) {
    cache_.release(buffer_id);
    throw;
  }
} catch (const ParquetLoadError &error) {
  return error.status;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet cache allocation refused");
}

arrow::Result<ParquetBufferContextHandle> ParquetBufferPool::acquire_for_read(
    const ParquetBufferID &id, const parquet::FileMetaData &metadata) try {
  auto column = cache_.retain(id);
  if (column) {
    try {
      return ParquetBufferContextHandle(id, std::move(column));
    } catch (...) {
      cache_.release(id);
      throw;
    }
  }
  if (!CacheHasHeadroom(id, metadata)) return ParquetBufferContextHandle{};
  // A complete cached column is optional. Leave capacity waits to the
  // reader that actually needs the data if this load has to stream instead.
  ailego::MemoryLimitPool::ScopedNoAdmissionWait cache_attempt;
  auto loaded = acquire_buffer_checked(id);
  if (loaded.status().IsOutOfMemory()) return ParquetBufferContextHandle{};
  return loaded;
} catch (const std::bad_alloc &) {
  return ParquetBufferContextHandle{};
}

void ParquetBufferPool::release(const ParquetBufferID &buffer_id) {
  cache_.release(buffer_id);
}

std::shared_ptr<arrow::ChunkedArray> ParquetBufferPool::retain(
    const ParquetBufferID &buffer_id) {
  return cache_.retain(buffer_id);
}

}  // namespace zvec
