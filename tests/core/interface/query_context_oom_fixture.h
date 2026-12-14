// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/core/framework/index_framework.h>

namespace {
struct AllocationProbe {
  size_t context_size;
  size_t fail_after_aligned;
  void *context{nullptr};
  std::array<void *, 2> aligned_blocks{};
  size_t allocated_aligned{0};
  bool refused{false};
  bool destroyed_context{false};
};

thread_local AllocationProbe *probe = nullptr;
thread_local size_t refused_allocation_size = 0;
struct AlignedAllocationFailure {
  size_t bytes{};
  size_t occurrence{};
};
thread_local AlignedAllocationFailure refused_aligned_allocation;
}  // namespace

void *operator new(std::size_t size) {
  if (refused_allocation_size && size == refused_allocation_size) {
    refused_allocation_size = 0;
    throw std::bad_alloc();
  }
  void *ptr = std::malloc(size ? size : 1);
  if (!ptr) throw std::bad_alloc();
  if (probe && !probe->context && size == probe->context_size) {
    probe->context = ptr;
  }
  return ptr;
}

void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}

void *operator new(std::size_t size, std::align_val_t alignment) {
  if (refused_aligned_allocation.occurrence &&
      size == refused_aligned_allocation.bytes &&
      --refused_aligned_allocation.occurrence == 0)
    throw std::bad_alloc();
  const bool track = probe && probe->context && !probe->refused;
  if (track && probe->allocated_aligned == probe->fail_after_aligned) {
    probe->refused = true;
    throw std::bad_alloc();
  }
  void *ptr =
      ailego_aligned_malloc(size ? size : 1, static_cast<size_t>(alignment));
  if (!ptr) throw std::bad_alloc();
  if (track) probe->aligned_blocks[probe->allocated_aligned++] = ptr;
  return ptr;
}

void operator delete(void *ptr) noexcept {
  if (probe && ptr && ptr == probe->context) {
    probe->destroyed_context = true;
  }
  std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept {
  ::operator delete(ptr);
}

#if defined(__GNUC__) && !defined(__clang__)
[[gnu::noinline]]
#endif
void operator delete(void *ptr, std::align_val_t) noexcept {
  if (probe && ptr) {
    for (auto &block : probe->aligned_blocks) {
      if (block == ptr) block = nullptr;
    }
  }
  ailego_aligned_free(ptr);
}

void operator delete(void *ptr, std::size_t,
                     std::align_val_t alignment) noexcept {
  ::operator delete(ptr, alignment);
}

namespace zvec {
namespace {
namespace fs = std::filesystem;

template <typename Index>
void check_context_failure(Index &index, size_t context_size) {
  // After allocating DiskAnnContext, init allocates the aligned query
  // workspace, the visit bits and the generation bytes in that order.
  for (size_t fail_after : {0u, 1u, 2u}) {
    SCOPED_TRACE(fail_after);
    AllocationProbe attempt{context_size, fail_after};
    core::IndexContext::Pointer result;
    bool threw = false;
    {
      probe = &attempt;
      auto clear_probe = ailego::ScopeGuard::Make([] { probe = nullptr; });
      try {
        result = index.create_context();
      } catch (const std::bad_alloc &) {
        threw = true;
      }
    }

    ASSERT_TRUE(attempt.refused);
    EXPECT_FALSE(threw);
    EXPECT_EQ(nullptr, result);
    EXPECT_TRUE(attempt.destroyed_context);
    for (const auto *block : attempt.aligned_blocks) {
      EXPECT_EQ(nullptr, block);
    }
    auto retry = index.create_context();
    ASSERT_NE(nullptr, retry);
  }
}

class QueryContextOomTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    const auto *test = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string name = test->name();
    std::replace(name.begin(), name.end(), '/', '_');
    directory_ = "query_context_oom_" + name;
    fs::remove_all(directory_);
    ASSERT_TRUE(fs::create_directory(directory_));
    auto &pool = ailego::MemoryLimitPool::get_instance();
    previous_capacity_ = pool.capacity();
    ASSERT_EQ(0, pool.init(size_t{256} << 20));
  }

  void TearDown() override {
    fs::remove_all(directory_);
    auto &pool = ailego::MemoryLimitPool::get_instance();
    EXPECT_EQ(0, pool.init(previous_capacity_));
  }

  void open_read_storage(const std::string &path,
                         core::IndexStorage::Pointer *storage) {
    *storage = core::IndexFactory::CreateStorage(
        GetParam() ? "BufferReadStorage" : "FileReadStorage");
    ASSERT_NE(nullptr, *storage);
    ASSERT_EQ(0, (*storage)->init(ailego::Params{}));
    ASSERT_EQ(0, (*storage)->open(path, false));
  }

  fs::path directory_;
  size_t previous_capacity_{0};
};

}  // namespace
}  // namespace zvec
