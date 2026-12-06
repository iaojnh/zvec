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
#include <atomic>
#include <limits>
#include <optional>
#if defined(_WIN32) || defined(_WIN64)
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <unordered_set>
#include <arrow/array/array_binary.h>
#include <arrow/array/concatenate.h>
#include <arrow/array/data.h>
#include <arrow/array/util.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <arrow/pretty_print.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/table.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include "db/common/parquet_read_mode.h"
#include "bounded_parquet_file.h"
#include "parquet_memory_pool.h"
#include "parquet_metadata_budget.h"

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

using BufferSet =
    std::unordered_set<const arrow::Buffer *, std::hash<const arrow::Buffer *>,
                       std::equal_to<const arrow::Buffer *>,
                       ailego::BudgetedAllocator<const arrow::Buffer *>>;

// Arrow allocates these object shells with new, independently of MemoryPool.
// This is a conservative planning allowance for the supported Arrow tree,
// not a claim of exact heap/RSS accounting. Raw buffer capacity is excluded.
size_t ArrayMetadataBytes(const arrow::DataType &type) {
  constexpr size_t kArrayShellBytes = 512;
  constexpr size_t kBufferShellBytes = 128;
  const auto buffers = type.layout().buffers.size();
  if (buffers > (SIZE_MAX - kArrayShellBytes) / kBufferShellBytes)
    throw std::bad_alloc();
  size_t bytes = kArrayShellBytes + buffers * kBufferShellBytes;
  const auto add = [&bytes](const arrow::DataType &child) {
    const size_t extra = ArrayMetadataBytes(child);
    if (extra > SIZE_MAX - bytes) throw std::bad_alloc();
    bytes += extra;
  };
  for (const auto &field : type.fields()) add(*field->type());
  if (type.id() == arrow::Type::DICTIONARY)
    add(*static_cast<const arrow::DictionaryType &>(type).value_type());
  return bytes;
}

struct PinnedView {
  ailego::MemoryReservation metadata;
  ParquetBufferContextHandle pin;

  explicit PinnedView(const ParquetBufferContextHandle &handle) : pin(handle) {}
};

// Even a null/empty array without buffers must keep the metadata allowance.
template <typename T>
std::shared_ptr<T> OwnView(std::shared_ptr<T> value,
                           const std::shared_ptr<PinnedView> &pin) {
  struct Owner {
    std::shared_ptr<PinnedView> pin;
    std::shared_ptr<T> value;
  };
  auto *raw = value.get();
  auto owner = std::make_shared<Owner>(Owner{pin, std::move(value)});
  return std::shared_ptr<T>(std::move(owner), raw);
}

class ParquetLoadError : public std::exception {
 public:
  explicit ParquetLoadError(arrow::Status status)
      : status_(std::move(status)) {}
  const char *what() const noexcept override {
    return "Parquet cache load failed";
  }
  const arrow::Status &status() const {
    return status_;
  }

 private:
  arrow::Status status_;
};

void RetainAndDetachArrowBuffers(const std::shared_ptr<arrow::ArrayData> &data,
                                 detail::ParquetBufferPayload *payload,
                                 BufferSet *seen, size_t *size) {
  if (!data) {
    return;
  }
  for (auto &buffer : data->buffers) {
    if (!buffer) {
      continue;
    }
    std::shared_ptr<arrow::Buffer> retained = buffer;
    if (seen->insert(retained.get()).second) {
      payload->arrow_refs.emplace_back(retained);
      const int64_t arrow_capacity = retained->capacity();
      if (arrow_capacity < 0 || static_cast<uint64_t>(arrow_capacity) >
                                    std::numeric_limits<size_t>::max()) {
        *size = std::numeric_limits<size_t>::max();
      } else {
        const size_t capacity = static_cast<size_t>(arrow_capacity);
        *size = capacity > std::numeric_limits<size_t>::max() - *size
                    ? std::numeric_limits<size_t>::max()
                    : *size + capacity;
      }
    }
    buffer = std::shared_ptr<arrow::Buffer>(
        retained.get(), [](arrow::Buffer *) {},
        ailego::BudgetedAllocator<arrow::Buffer>{});
  }
  for (const auto &child : data->child_data) {
    RetainAndDetachArrowBuffers(child, payload, seen, size);
  }
  RetainAndDetachArrowBuffers(data->dictionary, payload, seen, size);
}

std::shared_ptr<arrow::ArrayData> CloneWithPinnedBuffers(
    const std::shared_ptr<arrow::ArrayData> &data,
    const std::shared_ptr<PinnedView> &pin) {
  if (!data) {
    return nullptr;
  }
  auto clone = data->Copy();
  for (auto &buffer : clone->buffers) {
    if (buffer) {
      buffer = std::shared_ptr<arrow::Buffer>(pin, buffer.get());
    }
  }
  for (auto &child : clone->child_data) {
    child = CloneWithPinnedBuffers(child, pin);
  }
  clone->dictionary = CloneWithPinnedBuffers(clone->dictionary, pin);
  return OwnView(std::move(clone), pin);
}

}  // namespace

ParquetBufferID::ParquetBufferID(const std::string &filename, int column,
                                 int row_group)
    : ParquetBufferID(filename, column, row_group, nullptr) {}

ParquetBufferID::ParquetBufferID(
    const std::string &filename, int column, int row_group,
    std::shared_ptr<const Filename> shared_filename)
    : column(column),
      row_group(row_group),
      filename_(shared_filename
                    ? std::move(shared_filename)
                    : std::allocate_shared<Filename>(
                          ailego::CacheMetadataAllocator<Filename, true>{},
                          filename.data(), filename.size())) {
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
  bool has_stat_mtime = false;
  int64_t stat_mtime = 0;
#if defined(_WIN32) || defined(_WIN64)
  struct _stat64 file_stat;
  if (!path.empty() && _wstat64(path.c_str(), &file_stat) == 0) {
#else
  struct stat file_stat;
  if (stat(path.c_str(), &file_stat) == 0) {
#endif
    file_id = file_stat.st_ino;
    has_stat_mtime = true;
    stat_mtime = static_cast<int64_t>(file_stat.st_mtime);
  }

  std::error_code ec;
  const auto ftime = std::filesystem::last_write_time(path, ec);
  if (!ec) {
    mtime = static_cast<int64_t>(ftime.time_since_epoch().count());
  } else if (has_stat_mtime) {
    mtime = stat_mtime;
  }
}

ParquetBufferID::ParquetBufferID(const std::string &filename, int column,
                                 int row_group,
                                 const ParquetBufferID &metadata_source)
    : ParquetBufferID(filename, column, row_group,
                      filename == metadata_source.filename()
                          ? metadata_source.filename_
                          : nullptr) {
  if (this->filename() == metadata_source.filename() &&
      file_id == metadata_source.file_id && mtime == metadata_source.mtime &&
      device_id == metadata_source.device_id &&
      generation == metadata_source.generation) {
    metadata = metadata_source.metadata;
    bounded_metadata = metadata_source.bounded_metadata;
  }
}

ParquetBufferID::ParquetBufferID(
    const std::string &filename,
    const std::shared_ptr<arrow::io::RandomAccessFile> &file, int column,
    int row_group)
    : ParquetBufferID(filename, column, row_group) {
  input = file;
  opened_file = true;
  // Identify the opened file, so a pathname replacement cannot mix the
  // cache identity with bytes from a different file.
  if (ReadOpenedFileIdentity(file, *this)) return;
  // Backends without a local descriptor cannot safely share a pathname
  // identity across opens. Isolate their caches for this open lifetime.
  static std::atomic<uint64_t> next_generation{1};
  generation = next_generation.fetch_add(1, std::memory_order_relaxed);
}

ParquetBufferID ParquetBufferID::for_column(int new_column,
                                            int new_row_group) const {
  auto result = *this;
  result.column = new_column;
  result.row_group = new_row_group;
  if (opened_file) {
    auto file = input.lock();
    if (file && ReadOpenedFileIdentity(file, result) &&
        (result.file_id != file_id || result.device_id != device_id ||
         result.mtime != mtime)) {
      result.metadata.reset();
      result.bounded_metadata.reset();
    }
  }
  return result;
}

const std::string ParquetBufferID::to_string() const {
  std::string msg{"Buffer["};
  msg += "parquet: " + std::string(filename()) + "[" + std::to_string(file_id) +
         "]" + ", column: " + std::to_string(column) +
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
    // Drop this shell owner before the final pin can retire the payload and
    // refund its metadata allowance. The cache still owns it until release.
    arrow_.reset();
    ParquetBufferPool::get_instance().release(buffer_id_);
  }
}

std::shared_ptr<arrow::ChunkedArray> ParquetBufferContextHandle::data() const {
  if (!arrow_) {
    return nullptr;
  }
  auto pin = std::make_shared<PinnedView>(*this);
  pin->metadata.add(512);
  pin->metadata.add_array(static_cast<size_t>(arrow_->num_chunks()),
                          ArrayMetadataBytes(*arrow_->type()) + 128);
  // Alias every Arrow buffer to the cache pin while sharing payload bytes.
  arrow::ArrayVector chunks;
  chunks.reserve(arrow_->num_chunks());
  for (const auto &chunk : arrow_->chunks()) {
    chunks.emplace_back(
        arrow::MakeArray(CloneWithPinnedBuffers(chunk->data(), pin)));
  }
  return OwnView(
      std::make_shared<arrow::ChunkedArray>(std::move(chunks), arrow_->type()),
      pin);
}

namespace {
bool CacheHasHeadroom(const ParquetBufferID &id,
                      const detail::BoundedParquetFile &file) {
  if (id.row_group < 0 || id.row_group >= file.num_row_groups()) return false;
  const auto bytes = file.EstimateColumnBytes(id.row_group, id.column);
  if (bytes < 0) return false;
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (!budget.capacity()) return true;
  constexpr size_t kDecodeHeadroom = 2 * 1024 * 1024;
  const auto available = budget.prefetch_available();
  if (available <= kDecodeHeadroom) return false;
  const auto room = (available - kDecodeHeadroom) / 2;
  const auto rows = file.row_group_rows(id.row_group);
  return static_cast<uint64_t>(rows) <= room / sizeof(int64_t) &&
         static_cast<uint64_t>(bytes) <=
             room - static_cast<size_t>(rows) * sizeof(int64_t);
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>> LoadBoundedColumn(
    const ParquetBufferID &id,
    const std::shared_ptr<arrow::io::RandomAccessFile> &input,
    arrow::MemoryPool *pool, ailego::MemoryReservation &metadata) {
  if (!id.generation) {
    ParquetBufferID observed;
    if (!ReadOpenedFileIdentity(input, observed) ||
        observed.file_id != id.file_id || observed.device_id != id.device_id ||
        observed.mtime != id.mtime) {
      return arrow::Status::IOError("Parquet file changed before cache load");
    }
  }
  auto file = id.bounded_metadata.lock();
  if (!file) {
    ARROW_ASSIGN_OR_RAISE(
        file, detail::BoundedParquetFile::Open(input, pool, /*optional=*/true));
  }
  ARROW_ASSIGN_OR_RAISE(
      auto reader, file->OpenRowGroup(id.row_group, {id.column}, pool,
                                     /*optional=*/true));
  if (reader->schema()->num_fields() != 1)
    return arrow::Status::Invalid("Expected one Parquet column");
  const auto type = reader->schema()->field(0)->type();
  const auto rows = file->row_group_rows(id.row_group);
  const auto batch_metadata = ArrayMetadataBytes(*type);
  if (batch_metadata > SIZE_MAX - 128) throw std::bad_alloc();
  // Reserve Arrow object and vector storage before each batch is decoded.
  metadata.add(512);
  arrow::ArrayVector chunks;
  int64_t remaining = rows;
  for (;;) {
    const auto charged = metadata.bytes();
    metadata.add(batch_metadata + 128);
    ARROW_ASSIGN_OR_RAISE(auto batch, reader->Next());
    if (!batch) {
      metadata.retain_at_most(charged);
      break;
    }
    if (batch->num_columns() != 1 || batch->num_rows() > remaining)
      return arrow::Status::Invalid("Unexpected Parquet column batch");
    remaining -= batch->num_rows();
    chunks.push_back(batch->column(0));
  }
  if (remaining != 0)
    return arrow::Status::Invalid("Incomplete Parquet column");
  return arrow::ChunkedArray::Make(std::move(chunks), type);
}

// Keep hot cache values contiguous across scan batches, with a bounded copy
// workspace. Tight budgets retain the original small decoded chunks.
constexpr int64_t kCachedStringChunkBytes = 32 * 1024 * 1024;
constexpr size_t kCoalesceHeadroom = 2 * kCachedStringChunkBytes;

int64_t CachedStringChunkBytes(const arrow::Array &array) {
  int64_t bytes = 0;
  for (const auto &buffer : array.data()->buffers) {
    if (buffer) {
      bytes += std::min(buffer->size(), kCachedStringChunkBytes + 1 - bytes);
      if (bytes > kCachedStringChunkBytes) break;
    }
  }
  return bytes;
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>> CoalesceCachedStringChunks(
    std::shared_ptr<arrow::ChunkedArray> column,
    arrow::MemoryPool *memory_pool) {
  const auto id = column->type()->id();
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if ((id != arrow::Type::STRING && id != arrow::Type::LARGE_STRING) ||
      column->num_chunks() < 2 || budget.available() < kCoalesceHeadroom)
    return column;

  bool mergeable = false;
  auto previous = CachedStringChunkBytes(*column->chunk(0));
  for (int i = 1; i < column->num_chunks(); ++i) {
    const auto bytes = CachedStringChunkBytes(*column->chunk(i));
    if (previous + bytes <= kCachedStringChunkBytes) {
      mergeable = true;
      break;
    }
    previous = bytes;
  }
  if (!mergeable) return column;

  const auto type = column->type();
  const size_t count = static_cast<size_t>(column->num_chunks());
  // Standard Arrow containers keep their normal allocator. Admit temporary
  // pointer vectors and one extra Array wrapper before allocating them.
  ailego::MemoryReservation metadata;
  arrow::ArrayVector chunks, output, group;
  try {
    metadata.add_array(count, 3 * sizeof(std::shared_ptr<arrow::Array>));
    metadata.add(ArrayMetadataBytes(*type) + 128);
    chunks = column->chunks();
    output.reserve(count);
    group.reserve(count);
  } catch (const std::bad_alloc &) {
    return column;
  }
  column.reset();

  for (size_t begin = 0; begin < count;) {
    if (budget.available() < kCoalesceHeadroom) {
      for (size_t i = begin; i < count; ++i)
        output.push_back(std::move(chunks[i]));
      break;
    }
    size_t end = begin;
    int64_t bytes = 0;
    while (end < count) {
      const auto next = CachedStringChunkBytes(*chunks[end]);
      if (end != begin && bytes + next > kCachedStringChunkBytes) break;
      bytes += next;
      ++end;
      if (bytes >= kCachedStringChunkBytes) break;
    }
    if (end == begin + 1) {
      output.push_back(std::move(chunks[begin]));
      begin = end;
      continue;
    }
    group.clear();
    for (size_t i = begin; i < end; ++i) group.push_back(std::move(chunks[i]));
    auto joined = [&]() -> arrow::Result<std::shared_ptr<arrow::Array>> {
      try {
        return arrow::Concatenate(group, memory_pool);
      } catch (const std::bad_alloc &) {
        return arrow::Status::OutOfMemory("Optional cached string coalescing");
      }
    }();
    if (!joined.ok()) {
      if (!joined.status().IsOutOfMemory()) return joined.status();
      // Coalescing is optional. Under concurrent pressure publish the valid
      // decoded chunks, including any prefix that was already coalesced.
      for (auto &chunk : group) output.push_back(std::move(chunk));
      for (size_t i = end; i < count; ++i)
        output.push_back(std::move(chunks[i]));
      break;
    }
    output.push_back(std::move(joined).ValueOrDie());
    // Release this source group before allocating the next destination. Data
    // copy workspace stays bounded by one group and uses the managed pool.
    group.clear();
    begin = end;
  }
  return arrow::ChunkedArray::Make(std::move(output), type);
}
}  // namespace

bool detail::ParquetBufferLoader::load(const ParquetBufferID &buffer_id,
                                       ParquetBufferPayload &payload,
                                       size_t &size) {
  // ExternalCache transports exceptions to every waiter of the same flight.
  // Keep Arrow's typed cause intact until the checked storage boundary.
  auto status = load_checked(buffer_id, payload, size);
  if (!status.ok()) throw ParquetLoadError(std::move(status));
  return true;
}

arrow::Status detail::ParquetBufferLoader::load_checked(
    const ParquetBufferID &buffer_id, ParquetBufferPayload &payload,
    size_t &size) try {
  ARROW_ASSIGN_OR_RAISE(const auto mode, GetParquetReadMode());
  payload.memory_pool = GetParquetMemoryPool();
  arrow::MemoryPool *mem_pool = payload.memory_pool.get();

  auto input = buffer_id.input.lock();
  const auto file_name = buffer_id.filename();
  if (!input) {
    if (buffer_id.opened_file) {
      return arrow::Status::Invalid(
          "Opened parquet file is no longer available");
    }
    ARROW_ASSIGN_OR_RAISE(
        input, arrow::io::ReadableFile::Open(
                   std::string(file_name.data(), file_name.size()), mem_pool));
  }

  if (mode == ParquetReadMode::kBounded) {
    ARROW_ASSIGN_OR_RAISE(auto column,
                          LoadBoundedColumn(buffer_id, input, mem_pool,
                                            payload.metadata_memory));
    ARROW_ASSIGN_OR_RAISE(payload.arrow,
                          CoalesceCachedStringChunks(std::move(column),
                                                     mem_pool));
    retain_buffers(payload, size);
    return arrow::Status::OK();
  }

  std::unique_ptr<parquet::arrow::FileReader> reader;
  // Configure both the low-level Parquet reader and Arrow output builders;
  // OpenFile(input, pool) alone leaves ReaderProperties on the default pool.
  parquet::ReaderProperties read_properties(ParquetPagePool(mem_pool));
  read_properties.enable_buffered_stream();
  read_properties.set_buffer_size(64 * 1024);
  auto arrow_properties = BudgetedParquetArrowProperties();
  // Bound output-builder growth even while retaining the resulting chunks
  // for cache publication. Individual dictionary/data pages still need a
  // contiguous decode workspace and are subject to allocation admission.
  // Each load owns a separate reader/decoder; only the immutable file footer
  // is shared. An expired hint must also reserve metadata before parsing.
  auto file_reader = OpenBudgetedParquetReader(input, read_properties,
                                               buffer_id.metadata.lock());
  if (!file_reader.ok()) {
    LOG_ERROR("Failed to open parquet reader[%s]: %s", file_name.data(),
              file_reader.status().ToString().c_str());
    return file_reader.status();
  }
  auto reader_status = parquet::arrow::FileReader::Make(
      mem_pool, std::move(file_reader).ValueOrDie(), arrow_properties, &reader);
  if (!reader_status.ok()) {
    LOG_ERROR("Failed to create parquet reader[%s]: %s", file_name.data(),
              reader_status.ToString().c_str());
    return reader_status;
  }

  int row_group = buffer_id.row_group;
  int column = buffer_id.column;
  const auto metadata = reader->parquet_reader()->metadata();
  if (row_group < 0 || row_group >= metadata->num_row_groups()) {
    return arrow::Status::Invalid("Invalid parquet row group: ", row_group);
  }
  const auto leaves = ParquetLeafColumns(*metadata, {column});
  if (leaves.empty())
    return arrow::Status::Invalid("Invalid parquet column: ", column);
  const auto bounded_rows =
      ParquetDecodeBatchRows(*metadata, row_group, leaves);
  // A resident column retains every decoded chunk anyway. With spare budget,
  // reduce chunk and executor overhead; pressure reads keep the bounded
  // decoder granularity and the existing OOM/streaming fallback.
  const bool headroom =
      ailego::MemoryLimitPool::get_instance().prefetch_available() >=
      128UL * 1024 * 1024;
  const auto batch_rows =
      headroom ? std::min<int64_t>(8192, bounded_rows * 8) : bounded_rows;
  reader->set_batch_size(batch_rows);
  auto batches = reader->GetRecordBatchReader({row_group}, leaves);
  if (!batches.ok()) {
    LOG_ERROR("Failed to create parquet column reader[%s]: %s",
              file_name.data(), batches.status().ToString().c_str());
    return batches.status();
  }
  const auto schema = (*batches)->schema();
  if (schema->num_fields() != 1)
    return arrow::Status::Invalid("Expected one parquet output column");
  const auto rows = metadata->RowGroup(row_group)->num_rows();
  if (rows < 0 || batch_rows <= 0)
    return arrow::Status::Invalid("Invalid parquet batch size");
  const size_t chunks =
      static_cast<size_t>(rows / batch_rows) + (rows % batch_rows != 0);
  payload.metadata_memory.add(512);
  payload.metadata_memory.add_array(
      chunks, ArrayMetadataBytes(*schema->field(0)->type()) + 128);
  auto result = (*batches)->ToTable();
  auto s = result.status();
  if (!s.ok()) {
    LOG_ERROR("Failed to read parquet file[%s]: %s", file_name.data(),
              s.ToString().c_str());
    payload.arrow = nullptr;
    return s;
  }
  auto table = std::move(result).ValueOrDie();
  if (table->num_columns() != 1) {
    return arrow::Status::Invalid("Expected one parquet output column");
  }
  auto column_data = table->column(0);
  table.reset();
  batches.ValueOrDie().reset();
  reader.reset();
  // Small decode batches bound cold-read working memory. They need not become
  // tiny cached scan batches: coalesce strings once, only with spare budget.
  ARROW_ASSIGN_OR_RAISE(payload.arrow, CoalesceCachedStringChunks(
                                           std::move(column_data), mem_pool));

  retain_buffers(payload, size);
  return arrow::Status::OK();
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet cache metadata budget exhausted");
}

void detail::ParquetBufferLoader::retain_buffers(ParquetBufferPayload &payload,
                                                 size_t &size) const {
  // ExternalCache runs the loader outside its mutex. These nodes and control
  // blocks may reclaim cached pages before admission; the no-reclaim allocator
  // is only needed for cache bookkeeping performed while holding that mutex.
  size = 0;
  payload.arrow_refs.clear();
  BufferSet seen;
  for (auto &array : payload.arrow->chunks()) {
    RetainAndDetachArrowBuffers(array->data(), &payload, &seen, &size);
  }
}

void detail::ParquetBufferLoader::clear(ParquetBufferPayload &payload) const {
  payload.arrow = nullptr;
  decltype(payload.arrow_refs){}.swap(payload.arrow_refs);
  payload.memory_pool.reset();
  payload.metadata_memory.retain_at_most(0);
}

ParquetBufferContextHandle ParquetBufferPool::acquire_buffer(
    const ParquetBufferID &buffer_id) {
  auto result = acquire_buffer_checked(buffer_id);
  if (!result.ok()) {
    LOG_ERROR("Failed to acquire parquet buffer: %s: %s",
              buffer_id.to_string().c_str(),
              result.status().ToString().c_str());
    return ParquetBufferContextHandle();
  }
  return std::move(result).ValueOrDie();
}

ParquetBufferContextHandle ParquetBufferPool::try_acquire_buffer(
    const ParquetBufferID &buffer_id) {
  auto &cache = cache_for(buffer_id);
  auto arrow = cache.retain(buffer_id);
  if (!arrow) return {};
  try {
    return ParquetBufferContextHandle(buffer_id, std::move(arrow));
  } catch (...) {
    cache.release(buffer_id);
    throw;
  }
}

arrow::Result<ParquetBufferContextHandle>
ParquetBufferPool::acquire_buffer_checked(const ParquetBufferID &buffer_id) {
  ARROW_ASSIGN_OR_RAISE(const auto mode, detail::GetParquetReadMode());
  std::optional<ailego::MemoryLimitPool::ScopedNoAdmissionWait> no_budget_wait;
  if (mode == detail::ParquetReadMode::kBounded) no_budget_wait.emplace();
  const auto context = ailego::MemoryLimitPool::CurrentReadAdmission();
  // A logical read can stream on a cache miss. Do not join an optional
  // column load owned by another read when cancellation must remain local.
  return acquire_cached(buffer_id, /*wait_for_load=*/!context);
}

arrow::Result<ParquetBufferContextHandle> ParquetBufferPool::acquire_cached(
    const ParquetBufferID &buffer_id, bool wait_for_load) try {
  const auto context = ailego::MemoryLimitPool::CurrentReadAdmission();
  if (context && context->cancelled())
    return arrow::Status::Cancelled("Parquet cache load cancelled");
  auto &cache = cache_for(buffer_id);
  auto arrow = cache.retain(buffer_id);
  if (!arrow) {
    // Hold the shared load slot through decoding, charging and publication.
    // acquire() rechecks the entry and coalesces concurrent loads of one key.
    LoadSlot slot(*this, wait_for_load);
    if (slot.acquired()) {
      std::optional<ailego::MemoryLimitPool::ScopedNoAdmissionWait> optional;
      if (!wait_for_load) optional.emplace();
      arrow = wait_for_load ? cache.acquire(buffer_id)
                            : cache.try_acquire(buffer_id);
    }
  }
  if (!arrow) {
    // The loader throws on read/format errors. A bounded fill can also
    // decline a busy slot without joining a queue.
    return arrow::Status::OutOfMemory(
        wait_for_load ? "Parquet cache admission exceeds shared budget: "
                      : "Optional Parquet cache fill unavailable: ",
        buffer_id.to_string());
  }
  try {
    return ParquetBufferContextHandle(buffer_id, arrow);
  } catch (...) {
    cache.release(buffer_id);
    throw;
  }
} catch (const ParquetLoadError &error) {
  return error.status();
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet cache allocation failed");
}

arrow::Result<ParquetBufferContextHandle> ParquetBufferPool::acquire_for_read(
    const ParquetBufferID &id, const detail::BoundedParquetFile &file,
    bool load_cold, bool *attempted_cold) try {
  if (attempted_cold) *attempted_cold = false;
  ARROW_ASSIGN_OR_RAISE(const auto mode, detail::GetParquetReadMode());
  if (mode != detail::ParquetReadMode::kBounded)
    return arrow::Status::Invalid("Bounded Parquet reader mode is not enabled");
  auto resident = try_acquire_buffer(id);
  if (resident.borrowed_data()) return resident;
  if (!load_cold || !CacheHasHeadroom(id, file))
    return ParquetBufferContextHandle{};
  if (attempted_cold) *attempted_cold = true;
  auto loaded = acquire_cached(id, /*wait_for_load=*/false);
  if (loaded.status().IsOutOfMemory()) return ParquetBufferContextHandle{};
  return loaded;
} catch (const std::bad_alloc &) {
  return ParquetBufferContextHandle{};
}

void ParquetBufferPool::release(const ParquetBufferID &buffer_id) {
  cache_for(buffer_id).release(buffer_id);
}

std::shared_ptr<arrow::ChunkedArray> ParquetBufferPool::retain(
    const ParquetBufferID &buffer_id) {
  return cache_for(buffer_id).retain(buffer_id);
}

ParquetBufferPool::Cache &ParquetBufferPool::cache_for(
    const ParquetBufferID &buffer_id) {
  // Stable identity components select the lock shard; the cache still checks
  // the full key, including the pathname, for equality.
  const uint64_t hash = buffer_id.file_id ^ buffer_id.generation ^
                        (static_cast<uint64_t>(buffer_id.column) * 31) ^
                        static_cast<uint64_t>(buffer_id.row_group);
  return caches_[hash % kCacheShards].cache;
}

ParquetBufferPool::LoadSlot::LoadSlot(ParquetBufferPool &pool, bool wait_for_load)
    : pool_(pool) {
  std::unique_lock<std::mutex> lock(pool_.load_mutex_);
  if (wait_for_load) {
    pool_.load_cv_.wait(
        lock, [&] { return pool_.active_loads_ < kMaxConcurrentLoads; });
  } else if (pool_.active_loads_ >= kMaxConcurrentLoads) {
    return;
  }
  ++pool_.active_loads_;
  acquired_ = true;
}

ParquetBufferPool::LoadSlot::~LoadSlot() {
  if (!acquired_) return;
  {
    std::lock_guard<std::mutex> lock(pool_.load_mutex_);
    --pool_.active_loads_;
  }
  pool_.load_cv_.notify_one();
}

}  // namespace zvec
