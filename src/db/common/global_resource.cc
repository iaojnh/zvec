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
#include "db/common/global_resource.h"
#include <limits>
#include <mutex>
#include <rocksdb/advanced_cache.h>
#include <rocksdb/cache.h>
#include <rocksdb/write_buffer_manager.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/config.h>

namespace zvec {

namespace {

// Keep enough room per shard for memtable reservations and SST metadata.
int CacheShardBits(size_t capacity) {
  constexpr size_t kMinimumShardBytes = 16ULL << 20;
  int bits = 0;
  while (bits < 6 && (capacity >> (bits + 1)) >= kMinimumShardBytes) {
    ++bits;
  }
  return bits;
}

}  // namespace

Status GlobalResource::initialize_memory(uint64_t limit, bool explicit_limit) {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  if (explicit_limit && open_collections_ && mmap_mode_) {
    return Status::FailedPrecondition(
        "Cannot set a memory limit while mmap collections are open");
  }
  auto status = initialize_memory_locked(limit);
  if (status.ok() && explicit_limit) explicit_limit_ = true;
  return status;
}

Status GlobalResource::initialize_memory_locked(uint64_t limit) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  if (rocksdb_cache_) {
    if (limit && limit != pool.capacity()) {
      return Status::InvalidArgument(
          "A different memory limit is already in use");
    }
    return Status::OK();
  }

  if (!limit) {
    limit = pool.initialized() ? pool.capacity()
                               : GlobalConfig::Instance().memory_limit_bytes();
  }
  if (!limit || limit > (std::numeric_limits<size_t>::max)()) {
    return Status::InvalidArgument("Invalid process memory limit");
  }
  if (pool.initialized() && pool.capacity() != limit) {
    return Status::InvalidArgument("Cannot resize an active memory pool");
  }

  // Reserve 15% once across all stores. The memtable flush threshold is
  // inside the cache allowance. RocksDB charges the cache for live memtables.
  const size_t capacity = static_cast<size_t>(limit);
  const size_t cache_bytes = capacity / 100 * 15 + capacity % 100 * 15 / 100;
  // A read may pin a block larger than a shard. Strict insertion would turn
  // an otherwise valid lookup into a RocksDB memory-limit error.
  auto cache = rocksdb::NewLRUCache(cache_bytes, CacheShardBits(cache_bytes),
                                    /*strict_capacity_limit=*/false);
  if (!cache) {
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Cannot allocate RocksDB cache");
  }
  // A writer in a different DB may be the only one able to flush. Never
  // block a segment writer indefinitely waiting for that DB to make progress.
  auto manager = std::make_shared<rocksdb::WriteBufferManager>(
      cache_bytes / 2, cache, /*allow_stall=*/false);
  if (pool.init(capacity) != 0) {
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Cannot initialize memory pool");
  }
  if (pool.process_rss_limit()) {
    return Status::InvalidArgument("Process RSS budget is already configured");
  }
  if (!pool.try_charge_external(cache_bytes)) {
    return Status(StatusCode::RESOURCE_EXHAUSTED,
                  "Cannot reserve RocksDB memory");
  }
  pending_rss_exclusion_ = cache_bytes;
  rocksdb_cache_ = std::move(cache);
  write_buffer_manager_ = std::move(manager);
  return Status::OK();
}

Status GlobalResource::CollectionLease::acquire(bool enable_mmap) {
  auto &resources = GlobalResource::Instance();
  std::lock_guard<std::mutex> lock(resources.memory_mutex_);
  if (active_) return Status::FailedPrecondition("Collection already open");
  if (enable_mmap && resources.explicit_limit_) {
    return Status::InvalidArgument(
        "An explicit memory limit requires BufferPool (enable_mmap=false)");
  }
  if (resources.open_collections_ && resources.mmap_mode_ != enable_mmap) {
    return Status::FailedPrecondition(
        "Cannot open mmap and BufferPool collections in the same process "
        "at the same time");
  }
  if (!resources.open_collections_ && !enable_mmap) {
    auto s = resources.initialize_memory_locked(0);
    if (!s.ok()) return s;
    auto &pool = ailego::MemoryLimitPool::get_instance();
    std::weak_ptr<rocksdb::Cache> cache = resources.rocksdb_cache_;
    pool.set_process_rss_reclaimer([cache] {
      if (auto owner = cache.lock()) owner->EraseUnRefEntries();
    });
    // The RocksDB allowance is excluded once. The ledger retains that
    // exclusion across disable/re-enable cycles, including failed opens.
    if (!pool.configure_process_rss_limit(pool.capacity(),
                                          resources.pending_rss_exclusion_)) {
      pool.set_process_rss_reclaimer({});
      return Status::InternalError("Cannot initialize the process RSS budget");
    }
    resources.pending_rss_exclusion_ = 0;
  }
  resources.mmap_mode_ = enable_mmap;
  ++resources.open_collections_;
  active_ = true;
  return Status::OK();
}

void GlobalResource::CollectionLease::reset() {
  if (!active_) return;
  auto &resources = GlobalResource::Instance();
  std::lock_guard<std::mutex> lock(resources.memory_mutex_);
  active_ = false;
  if (--resources.open_collections_ == 0 && !resources.mmap_mode_) {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    pool.configure_process_rss_limit(0);
    pool.set_process_rss_reclaimer({});
  }
}

void GlobalResource::initialize() {
  static std::once_flag flag;
  std::call_once(flag, [this]() {
    this->query_thread_pool_.reset(new ailego::ThreadPool(
        GlobalConfig::Instance().query_thread_count(),
        GlobalConfig::Instance().query_thread_binding()));
    this->optimize_thread_pool_.reset(new ailego::ThreadPool(
        GlobalConfig::Instance().optimize_thread_count(),
        GlobalConfig::Instance().optimize_thread_binding()));
  });
}

}  // namespace zvec
