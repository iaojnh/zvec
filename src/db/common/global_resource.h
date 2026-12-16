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
#include <mutex>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/pattern/singleton.h>
#include <zvec/db/status.h>

namespace rocksdb {
class Cache;
class WriteBufferManager;
}  // namespace rocksdb

namespace zvec {

class GlobalResource : public ailego::Singleton<GlobalResource> {
 public:
  void initialize();

  // Standalone DB users may open a store before GlobalConfig is initialized.
  Status initialize_memory(uint64_t limit = 0, bool explicit_limit = false);

  // Hold the process storage mode from the start of open through teardown.
  class CollectionLease {
   public:
    CollectionLease() = default;
    CollectionLease(const CollectionLease &) = delete;
    CollectionLease &operator=(const CollectionLease &) = delete;
    ~CollectionLease() {
      reset();
    }

    Status acquire(bool enable_mmap);
    void reset();

   private:
    bool active_{false};
  };

  // Immutable after successful memory initialization.
  const std::shared_ptr<rocksdb::Cache> &rocksdb_cache() const {
    return rocksdb_cache_;
  }
  const std::shared_ptr<rocksdb::WriteBufferManager> &write_buffer_manager()
      const {
    return write_buffer_manager_;
  }

  ailego::ThreadPool *query_thread_pool() {
    initialize();
    return query_thread_pool_.get();
  }

  ailego::ThreadPool *optimize_thread_pool() {
    initialize();
    return optimize_thread_pool_.get();
  }

 private:
  Status initialize_memory_locked(uint64_t limit);

  std::mutex memory_mutex_;
  size_t open_collections_{0};
  bool mmap_mode_{false};
  bool explicit_limit_{false};
  size_t pending_rss_exclusion_{0};
  std::shared_ptr<rocksdb::Cache> rocksdb_cache_;
  std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager_;
  std::unique_ptr<ailego::ThreadPool> query_thread_pool_;
  std::unique_ptr<ailego::ThreadPool> optimize_thread_pool_;
};

}  // namespace zvec
