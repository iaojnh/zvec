// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/common/managed_arrow.h"
#include <algorithm>
#include <mutex>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <arrow/acero/options.h>
#include <arrow/io/api.h>
#include <arrow/util/thread_pool.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/parallel/worker_memory.h>

namespace zvec::detail {
namespace {

class ManagedExecutor {
 public:
  arrow::Status ensure_capacity(int requested) {
    const int current = capacity();
    for (int extra = requested - current; extra > 0; extra /= 2) {
      if (!reserve(extra)) continue;
      bool committed = false;
      auto release = ailego::ScopeGuard::Make([&] {
        if (!committed) stacks_.pop_back();
      });
      if (pool_) {
        ARROW_RETURN_NOT_OK(pool_->SetCapacity(current + extra));
      } else {
        ARROW_ASSIGN_OR_RAISE(pool_,
                              arrow::internal::ThreadPool::MakeEternal(extra));
      }
      committed = true;
      break;
    }
    return pool_ ? arrow::Status::OK()
                 : arrow::Status::OutOfMemory("Managed Arrow worker refused");
  }

  int capacity() const {
    return pool_ ? pool_->GetCapacity() : 0;
  }
  arrow::internal::ThreadPool *get() const {
    return pool_.get();
  }

 private:
  bool reserve(int count) try {
    stacks_.push_back(std::make_unique<ailego::WorkerMemoryLease>(count));
    return true;
  } catch (const std::bad_alloc &) {
    return false;
  }

  std::vector<std::unique_ptr<ailego::WorkerMemoryLease>> stacks_;
  std::shared_ptr<arrow::internal::ThreadPool> pool_;
};

struct ManagedExecutors {
  std::mutex mutex;
  ManagedExecutor io;
  ManagedExecutor cpu;

  arrow::Status grow() {
    int io_extra =
        std::max(0, arrow::io::GetIOThreadPoolCapacity() - io.capacity());
    int cpu_extra =
        std::max(0, arrow::GetCpuThreadPoolCapacity() - cpu.capacity());
    const size_t stack = ailego::DefaultNativeWorkerStackBytes();
    auto &budget = ailego::MemoryLimitPool::get_instance();
    if (stack && budget.capacity() != 0) {
      const auto free_slots = budget.prefetch_available() / stack;
      const size_t existing =
          static_cast<size_t>(io.capacity()) + cpu.capacity();
      // Optional workers share headroom with the Arrow buffers they process.
      // Include the existing leases so repeated queries cannot grow the
      // executors until they eventually consume that buffer headroom.
      const auto extra =
          free_slots > existing ? (free_slots - existing) / 2 : 0;
      const auto io_request = static_cast<size_t>(io_extra);
      const auto cpu_request = static_cast<size_t>(cpu_extra);
      const auto io_share = std::min(io_request, (extra + 1) / 2);
      cpu_extra = static_cast<int>(std::min(cpu_request, extra - io_share));
      io_extra = static_cast<int>(std::min(io_request, extra - cpu_extra));
    }
    ARROW_RETURN_NOT_OK(io.ensure_capacity(io.capacity() + io_extra));
    return cpu.ensure_capacity(cpu.capacity() + cpu_extra);
  }
};

}  // namespace

arrow::Result<arrow::acero::QueryOptions> ManagedArrowOptions(
    arrow::MemoryPool *pool, bool use_threads) try {
  // Keep the executors and their stack reservations alive through shutdown.
  static auto *executors = new ManagedExecutors;
  std::lock_guard lock(executors->mutex);
  arrow::acero::QueryOptions options;
  options.use_threads = use_threads;
  ARROW_RETURN_NOT_OK(executors->io.ensure_capacity(1));
  options.custom_io_executor = executors->io.get();
  if (use_threads) {
    ARROW_RETURN_NOT_OK(executors->cpu.ensure_capacity(1));
    ARROW_RETURN_NOT_OK(executors->grow());
    options.custom_cpu_executor = executors->cpu.get();
  }
  options.memory_pool = pool;
  return options;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Managed Arrow executors exceed budget");
}

Status ArrowQueryError(const arrow::Status &status) {
  return Status(ReadStatusCode(status), status.ToString());
}

}  // namespace zvec::detail
