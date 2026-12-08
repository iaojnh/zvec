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
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <arrow/io/interfaces.h>
#include <arrow/memory_pool.h>
#include <parquet/arrow/reader.h>
#include <parquet/file_reader.h>

namespace parquet {
class FileMetaData;
}

namespace zvec {
namespace detail {

// Use the same backing allocator but identify refusals from the physical
// Parquet stream, whose reads have a fixed size specified in the page header.
class ParquetPageMemoryPool final : public arrow::ProxyMemoryPool {
 public:
  using ProxyMemoryPool::ProxyMemoryPool;
  arrow::Status Allocate(int64_t size, int64_t alignment,
                         uint8_t **out) override;
  arrow::Status Reallocate(int64_t old_size, int64_t new_size,
                           int64_t alignment, uint8_t **ptr) override;
};

// Isolate Parquet buffers from the general-purpose heap when budgeted. Small
// buffers share reusable backing blocks; large buffers use mappings. Backing
// capacity is admitted before decoding, including temporary buffers.
class ParquetMemoryPool final : public arrow::MemoryPool {
 public:
  // An internal initial cutoff, not a claim of an optimal tuning value.
  static constexpr int64_t kMappedAllocationThreshold = 256 * 1024;

  explicit ParquetMemoryPool(
      arrow::MemoryPool *small_pool = arrow::default_memory_pool(),
      bool enforce_budget = false, bool reuse_medium_buffers = false)
      : small_pool_(small_pool),
        enforce_budget_(enforce_budget),
        reuse_medium_buffers_(reuse_medium_buffers) {}

  using arrow::MemoryPool::Allocate;
  using arrow::MemoryPool::Free;
  using arrow::MemoryPool::Reallocate;

  arrow::Status Allocate(int64_t size, int64_t alignment,
                         uint8_t **out) override;
  arrow::Status Reallocate(int64_t old_size, int64_t new_size,
                           int64_t alignment, uint8_t **ptr) override;
  void Free(uint8_t *buffer, int64_t size, int64_t alignment) override;

  // A disengaged result requires the general reallocation path. This call
  // never allocates a replacement, even if budget configuration changes.
  std::optional<arrow::Status> try_reallocate_in_place(int64_t old_size,
                                                       int64_t new_size,
                                                       int64_t alignment,
                                                       uint8_t **ptr);

  int64_t bytes_allocated() const override {
    return stats_.bytes_allocated();
  }
  int64_t max_memory() const override {
    return stats_.max_memory();
  }
  int64_t total_bytes_allocated() const override {
    return stats_.total_bytes_allocated();
  }
  int64_t num_allocations() const override {
    return stats_.num_allocations();
  }
  std::string backend_name() const override {
    return "parquet_mapped";
  }

  arrow::MemoryPool *page_pool() {
    return &page_pool_;
  }

  // Includes OS page rounding, alignment padding, and the mapping header.
  // This is mapped capacity, not RSS and not an additional budget charge.
  int64_t mapped_bytes() const {
    return mapped_bytes_.load(std::memory_order_relaxed);
  }
  int64_t num_mapped_allocations() const {
    return num_mapped_allocations_.load(std::memory_order_relaxed);
  }
  int64_t total_mapped_bytes_allocated() const {
    return total_mapped_bytes_allocated_.load(std::memory_order_relaxed);
  }
  size_t charged_bytes() const {
    return charged_bytes_.load(std::memory_order_relaxed);
  }

 private:
  struct SmallChunk;
  static constexpr size_t kSmallClasses = 7;  // 128 through 8192 bytes
  arrow::Status allocate_small(int64_t size, int64_t alignment, uint8_t **out);
  void free_small(uint8_t *buffer);
  void release_small_chunk(SmallChunk *chunk, void *slot);

  arrow::MemoryPool *small_pool_;
  const bool enforce_budget_;
  const bool reuse_medium_buffers_;
  arrow::internal::MemoryPoolStats stats_;
  std::atomic<int64_t> mapped_bytes_{0};
  std::atomic<int64_t> num_mapped_allocations_{0};
  std::atomic<int64_t> total_mapped_bytes_allocated_{0};
  std::atomic<size_t> charged_bytes_{0};
  std::array<std::mutex, kSmallClasses> small_mutexes_;
  std::array<SmallChunk *, kSmallClasses> small_chunks_{};
  ParquetPageMemoryPool page_pool_{this};
};

inline arrow::MemoryPool *ParquetPagePool(arrow::MemoryPool *pool) {
  auto *managed = dynamic_cast<ParquetMemoryPool *>(pool);
  return managed ? managed->page_pool() : pool;
}

// Cached Arrow buffers retain this owner because Arrow stores a raw pool
// pointer. Do not replace the shared owner with a loader-local pool.
std::shared_ptr<ParquetMemoryPool> GetParquetMemoryPool();

// Query temporaries may reuse medium backing with ample budget headroom.
// Both pools share an owner so existing cache/reader owners retain them.
std::shared_ptr<ParquetMemoryPool> GetParquetQueryMemoryPool();

// ColumnChunkReader accepts top-level fields, but the streaming reader takes
// physical leaf indices. Expand nested fields without dropping their children.
std::vector<int> ParquetLeafColumns(const parquet::FileMetaData &metadata,
                                    const std::vector<int> &fields);

// A batch-sizing hint only: compressed/repeated values may decode to more
// bytes. The allocator, not this estimate, enforces admission.
int64_t ParquetDecodeBatchRows(const parquet::FileMetaData &metadata,
                               int row_group, const std::vector<int> &columns);

inline parquet::ArrowReaderProperties BudgetedParquetArrowProperties() {
  parquet::ArrowReaderProperties properties(/*use_threads=*/false);
  properties.set_pre_buffer(false);
  return properties;
}

inline arrow::Result<std::unique_ptr<parquet::ParquetFileReader>>
OpenBudgetedParquetReader(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    const parquet::ReaderProperties &properties,
    std::shared_ptr<parquet::FileMetaData> metadata = nullptr) {
  try {
    if (metadata) {
      return parquet::ParquetFileReader::Open(file, properties,
                                              std::move(metadata));
    }
    return parquet::ParquetFileReader::Open(file, properties);
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Parquet reader allocation failed");
  } catch (const parquet::ParquetStatusException &error) {
    return error.status();
  } catch (const parquet::ParquetException &error) {
    return arrow::Status::Invalid(error.what());
  }
}

}  // namespace detail
}  // namespace zvec
