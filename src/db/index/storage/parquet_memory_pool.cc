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

#include "parquet_memory_pool.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include "db/common/managed_arrow.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if !defined(MAP_ANONYMOUS) && defined(MAP_ANON)
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

namespace zvec {
namespace detail {
namespace {

constexpr int64_t kMinimumAlignment = 64;
constexpr size_t kSmallChunkBytes = 64 * 1024;
constexpr int64_t kReusableMediumBytes = 2 * 1024 * 1024;
constexpr size_t kMediumReuseMinimumBudget = 128 * 1024 * 1024;

arrow::Status RefusedBacking(const char *operation, size_t requested) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  const size_t backing = budget.retained_block_size(requested);
  const size_t limit = budget.native_allocation_limit();
  if (budget.capacity() && backing > limit)
    return ParquetAllocationExceedsLimit(backing, limit);
  // Preserve the refusal and report the allocator's final snapshot. Logical
  // reservations, retained backing and sampled RSS can deny independently.
  return arrow::Status::OutOfMemory(
      operation, ": requested_bytes=", requested, " backing_bytes=", backing,
      " used=", budget.used(), " committed=", budget.committed(),
      " capacity=", budget.capacity(), " metadata=", budget.metadata_used(),
      " external=", budget.external_used(),
      " evictable=", budget.evictable_cache_used(),
      " rss=", budget.process_rss(), " rss_limit=", budget.process_rss_limit());
}

enum class BackingKind { Heap, Mapping, Retained, SmallChunk };

using WorkspaceBuffer = ailego::MemoryLimitPool::WorkspaceBuffer;

struct MappingHeader {
  void *base;
  size_t size;
  size_t charged;
  BackingKind kind{BackingKind::Mapping};
};

arrow::Status ValidateRequest(int64_t size, int64_t alignment) {
  if (size < 0) {
    return arrow::Status::Invalid("Negative Parquet allocation size");
  }
  if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
    return arrow::Status::Invalid("Parquet alignment must be a power of two");
  }
  if (static_cast<uint64_t>(size) > std::numeric_limits<size_t>::max() ||
      static_cast<uint64_t>(alignment) > std::numeric_limits<size_t>::max()) {
    return arrow::Status::OutOfMemory(
        "Parquet allocation exceeds address space");
  }
  return arrow::Status::OK();
}

size_t SystemPageSize() {
#if defined(_WIN32)
  SYSTEM_INFO info;
  ::GetSystemInfo(&info);
  return info.dwPageSize;
#else
  const long page_size = ::sysconf(_SC_PAGESIZE);
  return page_size > 0 ? static_cast<size_t>(page_size) : 0;
#endif
}

arrow::Status MappingSize(int64_t size, int64_t alignment, size_t *out) {
  const size_t page_size = SystemPageSize();
  if (page_size == 0) {
    return arrow::Status::IOError("Cannot determine OS page size");
  }
  const uint64_t limit = std::min<uint64_t>(
      std::numeric_limits<size_t>::max(), std::numeric_limits<int64_t>::max());
  const uint64_t padding = static_cast<uint64_t>(alignment - 1) +
                           sizeof(MappingHeader) + sizeof(WorkspaceBuffer *);
  if (padding > limit || static_cast<uint64_t>(size) > limit - padding ||
      static_cast<uint64_t>(size) + padding > limit - (page_size - 1)) {
    return arrow::Status::OutOfMemory("Parquet mapping size overflow");
  }
  const size_t needed = static_cast<size_t>(size) + padding;
  *out = ((needed + page_size - 1) / page_size) * page_size;
  return arrow::Status::OK();
}

void *MapMemory(size_t size) {
#if defined(_WIN32)
  return ::VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT,
                        PAGE_READWRITE);
#else
  void *base = ::mmap(nullptr, size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return base == MAP_FAILED ? nullptr : base;
#endif
}

bool UnmapMemory(void *base, size_t size) {
#if defined(_WIN32)
  (void)size;
  return ::VirtualFree(base, 0, MEM_RELEASE) != 0;
#else
  return ::munmap(base, size) == 0;
#endif
}

bool ReleaseMappingTail(void *tail, size_t size) {
#if defined(_WIN32)
  // The reservation stays intact until Free. Decommitting returns the
  // physical backing without relocating the live prefix.
  return ::VirtualFree(tail, size, MEM_DECOMMIT) != 0;
#else
  return UnmapMemory(tail, size);
#endif
}

}  // namespace

arrow::Status ParquetPageMemoryPool::Allocate(int64_t size, int64_t alignment,
                                              uint8_t **out) {
  return ParquetPageAllocationStatus(
      ProxyMemoryPool::Allocate(size, alignment, out));
}

arrow::Status ParquetPageMemoryPool::Reallocate(int64_t old_size,
                                                int64_t new_size,
                                                int64_t alignment,
                                                uint8_t **ptr) {
  return ParquetPageAllocationStatus(
      ProxyMemoryPool::Reallocate(old_size, new_size, alignment, ptr));
}

struct alignas(64) ParquetMemoryPool::SmallChunk {
  SmallChunk *next{nullptr};
  void *free_head{nullptr};
  size_t stride{0};
  size_t next_slot{0};
  size_t live_slots{0};  // Includes allocations awaiting RSS admission.
};

arrow::Status ParquetMemoryPool::allocate_small(int64_t size, int64_t alignment,
                                                uint8_t **out) {
  auto &budget = ailego::MemoryLimitPool::get_instance();
  const size_t needed = static_cast<size_t>(size) + alignment;
  // Unusual alignment and medium buffers get their own reusable mapping.
  // Record the original pointer: a budget may be enabled after allocation.
  if (budget.capacity() == 0) {
    uint8_t *base = nullptr;
    ARROW_RETURN_NOT_OK(small_pool_->Allocate(needed, alignment, &base));
    *out = base + alignment;
    new (*out - sizeof(MappingHeader))
        MappingHeader{base, needed, 0, BackingKind::Heap};
    return arrow::Status::OK();
  }
  constexpr size_t max_stride = 128UL << (kSmallClasses - 1);
  if (alignment > kMinimumAlignment || needed > max_stride) {
    void *base = budget.acquire_retained_block(needed);
    if (!base) {
      return RefusedBacking("Cannot reserve Parquet backing", needed);
    }
    const auto start =
        reinterpret_cast<uintptr_t>(base) + sizeof(MappingHeader);
    const auto aligned = (start + alignment - 1) & ~(alignment - 1);
    *out = reinterpret_cast<uint8_t *>(aligned);
    const auto charge = budget.retained_block_size(needed);
    new (*out - sizeof(MappingHeader))
        MappingHeader{base, needed, charge, BackingKind::Retained};
    charged_bytes_.fetch_add(charge, std::memory_order_relaxed);
    return arrow::Status::OK();
  }
  size_t index = 0, stride = 128;
  while (stride < needed) {
    stride *= 2;
    ++index;
  }
  constexpr size_t payload =
      kSmallChunkBytes - ailego::MemoryLimitPool::kRetainedBlockHeaderBytes;
  const size_t slots = (payload - sizeof(SmallChunk)) / stride;
  std::unique_lock<std::mutex> lock(small_mutexes_[index]);
  auto *chunk = small_chunks_[index];
  while (chunk && chunk->live_slots == slots) {
    chunk = chunk->next;
  }
  const bool reused_chunk = chunk != nullptr;
  if (!chunk) {
    // Admission may evict a cached Arrow array and reenter free_small().
    lock.unlock();
    void *base = budget.acquire_retained_block(payload);
    if (!base) {
      return RefusedBacking("Cannot reserve Parquet small chunk", payload);
    }
    chunk = new (base) SmallChunk{};
    chunk->stride = stride;
    charged_bytes_.fetch_add(kSmallChunkBytes, std::memory_order_relaxed);
    lock.lock();
    chunk->next = small_chunks_[index];
    small_chunks_[index] = chunk;
  }
  // Reserve a slot and keep the backing alive before dropping the directory
  // lock. RSS admission can contend with other allocators, so it must not
  // serialize allocations or frees in this size class. Do not touch the slot
  // or its free-list link until admission succeeds.
  ++chunk->live_slots;
  lock.unlock();
  bool admitted = !reused_chunk;
  try {
    if (reused_chunk)
      admitted =
          budget.try_materialize_retained_block(chunk, /*required=*/true);
  } catch (...) {
    release_small_chunk(chunk, nullptr);
    throw;
  }
  if (!admitted) {
    release_small_chunk(chunk, nullptr);
    return arrow::Status::OutOfMemory(
        "Parquet small slot exceeds RSS headroom");
  }
  lock.lock();
  void *slot = chunk->free_head;
  if (slot) {
    chunk->free_head = *static_cast<void **>(slot);
  } else {
    slot = reinterpret_cast<char *>(chunk + 1) + chunk->next_slot++ * stride;
  }
  lock.unlock();
  *out = static_cast<uint8_t *>(slot) + kMinimumAlignment;
  new (*out - sizeof(MappingHeader))
      MappingHeader{chunk, 0, 0, BackingKind::SmallChunk};
  return arrow::Status::OK();
}

void ParquetMemoryPool::free_small(uint8_t *buffer) {
  const auto header =
      *reinterpret_cast<const MappingHeader *>(buffer - sizeof(MappingHeader));
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (header.kind == BackingKind::Retained) {
    budget.release_retained_block(header.base);
    charged_bytes_.fetch_sub(header.charged, std::memory_order_relaxed);
    return;
  }
  assert(header.kind == BackingKind::SmallChunk);
  auto *chunk = static_cast<SmallChunk *>(header.base);
  release_small_chunk(chunk, buffer - kMinimumAlignment);
}

void ParquetMemoryPool::release_small_chunk(SmallChunk *chunk, void *slot) {
  size_t index = 0;
  for (size_t stride = 128; stride < chunk->stride; stride *= 2) ++index;
  std::unique_lock<std::mutex> lock(small_mutexes_[index]);
  if (slot) {
    new (slot) void *(chunk->free_head);
    chunk->free_head = slot;
  }
  assert(chunk->live_slots != 0);
  if (--chunk->live_slots != 0) return;
  auto **link = &small_chunks_[index];
  while (*link != chunk) link = &(*link)->next;
  *link = chunk->next;
  lock.unlock();
  ailego::MemoryLimitPool::get_instance().release_retained_block(chunk);
  charged_bytes_.fetch_sub(kSmallChunkBytes, std::memory_order_relaxed);
  // The global pool keeps idle backing committed until reuse or unmapping.
}

arrow::Status ParquetMemoryPool::Allocate(int64_t size, int64_t alignment,
                                          uint8_t **out) {
  if (out == nullptr) {
    return arrow::Status::Invalid("Null Parquet allocation output");
  }
  ARROW_RETURN_NOT_OK(ValidateRequest(size, alignment));
  alignment = std::max(alignment, kMinimumAlignment);
  auto &budget = ailego::MemoryLimitPool::get_instance();
  // Keep cold decoding and tight budgets on the original mapping path.
  // Reused query buffers remain charged through the shared retained-block
  // pool, including page rounding, refault admission and idle reclamation.
  const bool reuse_medium = reuse_medium_buffers_ && enforce_budget_ &&
                            size >= kMappedAllocationThreshold &&
                            size <= kReusableMediumBytes &&
                            budget.capacity() >= kMediumReuseMinimumBudget &&
                            budget.available() >= 4 * static_cast<size_t>(size);
  if (size < kMappedAllocationThreshold || reuse_medium) {
    // Arrow requires a non-null data address even for empty binary/string
    // buffers. Let its allocator provide and own the zero-size sentinel.
    if (!enforce_budget_ || size == 0) {
      ARROW_RETURN_NOT_OK(small_pool_->Allocate(size, alignment, out));
    } else {
      // The prefix records the actual charge, even for allocations made
      // before a process budget is configured. Never infer it at Free time.
      if (size > std::numeric_limits<int64_t>::max() - alignment) {
        return arrow::Status::OutOfMemory("Parquet allocation size overflow");
      }
      const auto backing_size = size + alignment;
      if (static_cast<uint64_t>(backing_size) >
          std::numeric_limits<size_t>::max()) {
        return arrow::Status::OutOfMemory(
            "Parquet allocation exceeds address space");
      }
      ARROW_RETURN_NOT_OK(allocate_small(size, alignment, out));
    }
  } else {
    size_t mapped_size = 0;
    ARROW_RETURN_NOT_OK(MappingSize(size, alignment, &mapped_size));
    WorkspaceBuffer *workspace = nullptr;
    void *base = nullptr;
    if (enforce_budget_ && budget.capacity()) {
      workspace = budget.try_acquire_workspace_buffer(mapped_size);
      if (!workspace) {
        const auto limit =
            budget.native_allocation_limit(sizeof(WorkspaceBuffer));
        if (mapped_size > limit)
          return ParquetAllocationExceedsLimit(mapped_size, limit);
        return arrow::Status::OutOfMemory(
            "Cannot acquire Parquet decode backing: requested=", mapped_size,
            " used=", budget.used(), " capacity=", budget.capacity());
      }
      base = workspace->data;
      mapped_size = workspace->bytes;
    } else {
      base = MapMemory(mapped_size);
      if (base == nullptr) {
        return arrow::Status::OutOfMemory("Cannot map Parquet buffer of ", size,
                                          " bytes");
      }
    }
    // Keep the registered workspace owner at the mapping base without
    // expanding the small-buffer header or changing its size classes.
    new (base) WorkspaceBuffer *(workspace);
    const uintptr_t start = reinterpret_cast<uintptr_t>(base) +
                            sizeof(WorkspaceBuffer *) + sizeof(MappingHeader);
    const uintptr_t aligned = (start + static_cast<uintptr_t>(alignment - 1)) &
                              ~static_cast<uintptr_t>(alignment - 1);
    auto *buffer = reinterpret_cast<uint8_t *>(aligned);
    const size_t charge = workspace ? mapped_size : 0;
    new (buffer - sizeof(MappingHeader))
        MappingHeader{base, mapped_size, charge};
    *out = buffer;
    charged_bytes_.fetch_add(charge, std::memory_order_relaxed);
    mapped_bytes_.fetch_add(static_cast<int64_t>(mapped_size),
                            std::memory_order_relaxed);
    num_mapped_allocations_.fetch_add(1, std::memory_order_relaxed);
    total_mapped_bytes_allocated_.fetch_add(size, std::memory_order_relaxed);
  }
  stats_.DidAllocateBytes(size);
  return arrow::Status::OK();
}

std::optional<arrow::Status> ParquetMemoryPool::try_reallocate_in_place(
    int64_t old_size, int64_t new_size, int64_t alignment, uint8_t **ptr) {
  if (ptr == nullptr || (old_size != 0 && *ptr == nullptr)) {
    return arrow::Status::Invalid("Null Parquet reallocation input");
  }
  ARROW_RETURN_NOT_OK(ValidateRequest(old_size, alignment));
  ARROW_RETURN_NOT_OK(ValidateRequest(new_size, alignment));
  alignment = std::max(alignment, kMinimumAlignment);
  if (old_size == new_size) {
    return arrow::Status::OK();
  }
  // Keep the address and alignment while returning complete trailing pages.
  // A shrink must be able to make progress under the same pressure that
  // prevents admitting another mapping.
  auto &budget = ailego::MemoryLimitPool::get_instance();
  if (new_size > 0 && new_size < old_size &&
      (enforce_budget_ || new_size >= kMappedAllocationThreshold) &&
      reinterpret_cast<uintptr_t>(*ptr) % alignment == 0) {
    auto *header =
        reinterpret_cast<MappingHeader *>(*ptr - sizeof(MappingHeader));
    if (header->kind == BackingKind::Retained ||
        header->kind == BackingKind::SmallChunk) {
      // Keep the backing charged until Free. Shrinking the logical size of a
      // pooled allocation needs no replacement or additional budget.
      stats_.DidReallocateBytes(old_size, new_size);
      return arrow::Status::OK();
    }
    // An allocation made before budgeting was enabled needs fresh admission.
    if (header->kind == BackingKind::Mapping &&
        !(enforce_budget_ && budget.capacity() && !header->charged)) {
      const size_t page_size = SystemPageSize();
      if (page_size == 0) {
        return arrow::Status::IOError("Cannot determine OS page size");
      }
      const size_t needed =
          static_cast<size_t>(*ptr - static_cast<uint8_t *>(header->base)) +
          new_size;
      const size_t mapped_size =
          ((needed + page_size - 1) / page_size) * page_size;
      const size_t released = header->size - mapped_size;
      if (released) {
        auto *workspace = *static_cast<WorkspaceBuffer **>(header->base);
        const bool shrunk =
            workspace ? budget.shrink_workspace_buffer(workspace, mapped_size)
                      : ReleaseMappingTail(
                            static_cast<uint8_t *>(header->base) + mapped_size,
                            released);
        if (!shrunk) {
          return arrow::Status::IOError("Cannot shrink Parquet mapping");
        }
        // Refund backing only after it has actually been unmapped.
        const size_t refund = header->charged ? released : 0;
        header->size = mapped_size;
        header->charged -= refund;
        mapped_bytes_.fetch_sub(released, std::memory_order_relaxed);
        charged_bytes_.fetch_sub(refund, std::memory_order_relaxed);
      }
      stats_.DidReallocateBytes(old_size, new_size);
      return arrow::Status::OK();
    }
  }
  return std::nullopt;
}

arrow::Status ParquetMemoryPool::Reallocate(int64_t old_size, int64_t new_size,
                                            int64_t alignment, uint8_t **ptr) {
  if (auto status =
          try_reallocate_in_place(old_size, new_size, alignment, ptr)) {
    return *status;
  }
  alignment = std::max(alignment, kMinimumAlignment);
  if (!enforce_budget_ && old_size != 0 &&
      old_size < kMappedAllocationThreshold &&
      new_size < kMappedAllocationThreshold) {
    ARROW_RETURN_NOT_OK(
        small_pool_->Reallocate(old_size, new_size, alignment, ptr));
    stats_.DidReallocateBytes(old_size, new_size);
    return arrow::Status::OK();
  }

  // Keep the old buffer intact if allocation fails. Account for both buffers
  // while copying rather than hiding the transient peak behind a size delta.
  uint8_t *replacement = nullptr;
  ARROW_RETURN_NOT_OK(Allocate(new_size, alignment, &replacement));
  if (old_size != 0) {
    std::memcpy(replacement, *ptr,
                static_cast<size_t>(std::min(old_size, new_size)));
  }
  Free(*ptr, old_size, alignment);
  *ptr = replacement;
  return arrow::Status::OK();
}

void ParquetMemoryPool::Free(uint8_t *buffer, int64_t size, int64_t alignment) {
  if (buffer == nullptr) {
    assert(size == 0);
    return;
  }
  assert(size >= 0 && alignment > 0 && (alignment & (alignment - 1)) == 0);
  alignment = std::max(alignment, kMinimumAlignment);
  if (size == 0 || (!enforce_budget_ && size < kMappedAllocationThreshold)) {
    small_pool_->Free(buffer, size, alignment);
  } else {
    // A managed mapping can shrink below the initial mapping threshold.
    // Free it according to its recorded backing, regardless of logical size.
    const auto header = *reinterpret_cast<const MappingHeader *>(
        buffer - sizeof(MappingHeader));
    if (header.kind == BackingKind::Mapping) {
      auto *workspace = *static_cast<WorkspaceBuffer **>(header.base);
      const bool released = workspace ? ailego::MemoryLimitPool::get_instance()
                                            .release_workspace_buffer(workspace)
                                      : UnmapMemory(header.base, header.size);
      assert(released);
      if (!released) return;
      mapped_bytes_.fetch_sub(static_cast<int64_t>(header.size),
                              std::memory_order_relaxed);
      charged_bytes_.fetch_sub(header.charged, std::memory_order_relaxed);
    } else if (header.kind == BackingKind::Heap) {
      small_pool_->Free(static_cast<uint8_t *>(header.base), header.size,
                        alignment);
    } else {
      free_small(buffer);
    }
  }
  stats_.DidFreeBytes(size);
}

namespace {
struct ParquetPools {
  ParquetMemoryPool cache{arrow::default_memory_pool(), true};
  ParquetMemoryPool query{arrow::default_memory_pool(), true, true};
};

const std::shared_ptr<ParquetPools> &SharedParquetPools() {
  static const auto *owner =
      new std::shared_ptr<ParquetPools>(std::make_shared<ParquetPools>());
  return *owner;
}
}  // namespace

std::shared_ptr<ParquetMemoryPool> GetParquetMemoryPool() {
  const auto &owner = SharedParquetPools();
  return std::shared_ptr<ParquetMemoryPool>(owner, &owner->cache);
}

std::shared_ptr<ParquetMemoryPool> GetParquetQueryMemoryPool() {
  const auto &owner = SharedParquetPools();
  return std::shared_ptr<ParquetMemoryPool>(owner, &owner->query);
}

arrow::Result<std::unique_ptr<parquet::arrow::FileReader>>
OpenManagedParquetReader(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    arrow::MemoryPool *pool,
    std::shared_ptr<parquet::FileMetaData> metadata) try {
  parquet::ReaderProperties properties(ParquetPagePool(pool));
  properties.enable_buffered_stream();
  properties.set_buffer_size(64 * 1024);
  if (!metadata) {
    ARROW_ASSIGN_OR_RAISE(const int64_t file_size, file->GetSize());
    if (file_size < 12) return arrow::Status::Invalid("Invalid Parquet size");
    std::array<uint8_t, 8> footer{};
    ARROW_ASSIGN_OR_RAISE(const auto read,
                          file->ReadAt(file_size - 8, 8, footer.data()));
    if (read != 8 || std::memcmp(footer.data() + 4, "PAR1", 4) != 0) {
      return arrow::Status::Invalid("Invalid Parquet footer");
    }
    const size_t footer_bytes =
        uint32_t{footer[0]} | (uint32_t{footer[1]} << 8) |
        (uint32_t{footer[2]} << 16) | (uint32_t{footer[3]} << 24);
    if (footer_bytes > static_cast<uint64_t>(file_size - 12)) {
      return arrow::Status::Invalid("Parquet footer exceeds file size");
    }
    struct OwnedMetadata {
      ailego::MemoryReservation allowance;
      std::shared_ptr<parquet::FileMetaData> metadata;
    };
    auto owner = std::make_shared<OwnedMetadata>();
    // Thrift allocates outside Arrow's pool. Estimate the parsed metadata
    // and reader shell from the encoded footer before opening the file;
    // stream read buffers are charged separately via ParquetPagePool.
    constexpr size_t kReaderOverhead = 8 * 1024;
    constexpr size_t kFooterMultiplier = 4;
    if (footer_bytes > (std::numeric_limits<size_t>::max() - kReaderOverhead) /
                           kFooterMultiplier) {
      return arrow::Status::CapacityError("Parquet footer exceeds size limit");
    }
    const size_t allowance = footer_bytes * kFooterMultiplier + kReaderOverhead;
    owner->allowance.add_for_allocation(allowance, [&] {
      auto reader = parquet::ParquetFileReader::Open(file, properties);
      owner->metadata = reader->metadata();
    });
    auto *raw = owner->metadata.get();
    metadata = std::shared_ptr<parquet::FileMetaData>(std::move(owner), raw);
  }
  // Decode on the caller. Acero uses a separately accounted I/O executor
  // when it runs a reader source asynchronously.
  parquet::ArrowReaderProperties output_properties(/*use_threads=*/false);
  output_properties.set_pre_buffer(false);
  std::unique_ptr<parquet::arrow::FileReader> result;
  ARROW_RETURN_NOT_OK(parquet::arrow::FileReader::Make(
      pool,
      parquet::ParquetFileReader::Open(file, properties, std::move(metadata)),
      output_properties, &result));
  return result;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet metadata budget exhausted");
} catch (const parquet::ParquetStatusException &error) {
  return error.status();
} catch (const parquet::ParquetException &error) {
  return arrow::Status::Invalid(error.what());
}

int64_t ParquetDecodeBatchRows(const parquet::FileMetaData &metadata,
                               int row_group, const std::vector<int> &columns) {
  constexpr int64_t kTargetBytes = 512 * 1024;
  auto group = metadata.RowGroup(row_group);
  if (group->num_rows() <= 0) return 8192;
  int64_t row_bytes = 0;
  for (int column : columns) {
    if (column < 0 || column >= group->num_columns()) continue;
    const auto bytes = group->ColumnChunk(column)->total_uncompressed_size();
    if (bytes <= 0) continue;
    const int64_t width = std::min(bytes / group->num_rows(), kTargetBytes) + 1;
    row_bytes += std::min(width, kTargetBytes);
    if (row_bytes >= kTargetBytes) return 1;
  }
  return std::min<int64_t>(8192,
                           kTargetBytes / std::max<int64_t>(1, row_bytes));
}

std::vector<int> ParquetLeafColumns(const parquet::FileMetaData &metadata,
                                    const std::vector<int> &fields) {
  const auto *schema = metadata.schema();
  std::vector<int> leaves;
  for (int field : fields) {
    if (field < 0 || field >= schema->group_node()->field_count()) continue;
    const auto *root = schema->group_node()->field(field).get();
    for (int leaf = 0; leaf < schema->num_columns(); ++leaf) {
      if (schema->GetColumnRoot(leaf) == root &&
          std::find(leaves.begin(), leaves.end(), leaf) == leaves.end()) {
        leaves.push_back(leaf);
      }
    }
  }
  return leaves;
}

}  // namespace detail
}  // namespace zvec
