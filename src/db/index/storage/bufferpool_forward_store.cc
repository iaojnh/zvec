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

#include "bufferpool_forward_store.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <new>
#include <unordered_map>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <arrow/acero/exec_plan.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/api.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/util/io_util.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/managed_arrow.h"
#include "db/index/storage/parquet_managed_reader.h"
#include "db/index/storage/store_helper.h"
#include "lazy_record_batch_reader.h"
#include "parquet_buffer_pool.h"
#include "parquet_memory_pool.h"

namespace zvec {

namespace {

using SelectedRows = std::vector<std::pair<int, uint64_t>>;
using SelectedScalars =
    std::vector<std::pair<int, std::shared_ptr<arrow::Scalar>>>;

arrow::Result<std::shared_ptr<arrow::Scalar>> DetachScalar(
    std::shared_ptr<arrow::Scalar> scalar, arrow::MemoryPool *pool) {
  if (!scalar) {
    return scalar;
  }
  const auto id = scalar->type->id();
  if (id == arrow::Type::DICTIONARY) {
    if (!scalar->is_valid) {
      return arrow::MakeNullScalar(scalar->type);
    }
    ARROW_ASSIGN_OR_RAISE(auto builder, arrow::MakeBuilder(scalar->type, pool));
    ARROW_RETURN_NOT_OK(builder->AppendScalar(*scalar));
    ARROW_ASSIGN_OR_RAISE(auto array, builder->Finish());
    return array->GetScalar(0);
  }
  if (!scalar->is_valid) {
    return scalar;
  }
  if (arrow::is_base_binary_like(id) || arrow::is_binary_view_like(id) ||
      id == arrow::Type::FIXED_SIZE_BINARY) {
    const auto &bin = static_cast<const arrow::BaseBinaryScalar &>(*scalar);
    const int64_t len = bin.value ? bin.value->size() : 0;
    ARROW_ASSIGN_OR_RAISE(auto buf, arrow::AllocateBuffer(len, pool));
    if (len > 0) {
      std::memcpy(buf->mutable_data(), bin.value->data(),
                  static_cast<size_t>(len));
    }
    return arrow::MakeScalar(scalar->type,
                             std::shared_ptr<arrow::Buffer>(std::move(buf)));
  }
  if (!arrow::is_nested(id)) {
    return scalar;
  }
  ARROW_ASSIGN_OR_RAISE(auto builder, arrow::MakeBuilder(scalar->type, pool));
  ARROW_RETURN_NOT_OK(builder->AppendScalar(*scalar));
  ARROW_ASSIGN_OR_RAISE(auto array, builder->Finish());
  return array->GetScalar(0);
}

arrow::Status ReadStreamedScalars(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    const std::shared_ptr<parquet::FileMetaData> &metadata, int group,
    int column, const SelectedRows &rows, SelectedScalars &out) {
  // Decode in file order while retaining each requested row's output slot.
  auto selected = rows;
  std::sort(
      selected.begin(), selected.end(),
      [](const auto &lhs, const auto &rhs) { return lhs.second < rhs.second; });
  auto *pool = detail::GetParquetMemoryPool().get();
  auto *query_pool = detail::GetParquetQueryMemoryPool().get();
  ARROW_ASSIGN_OR_RAISE(auto reader,
                        detail::OpenManagedParquetReader(file, pool, metadata));
  const auto leaves = detail::ParquetLeafColumns(*metadata, {column});
  if (leaves.empty()) return arrow::Status::Invalid("Invalid Parquet column");
  ARROW_ASSIGN_OR_RAISE(auto batches, detail::BudgetedParquetBatchReader::Make(
                                          *reader, group, leaves,
                                          detail::ParquetDecodeBatchRows(
                                              *metadata, group, leaves)));
  auto next = selected.begin();
  uint64_t offset = 0;
  while (next != selected.end()) {
    ARROW_ASSIGN_OR_RAISE(auto batch, batches->Next());
    if (!batch || batch->num_columns() != 1)
      return arrow::Status::Invalid("Missing Parquet rows for selected column");
    const uint64_t end = offset + batch->num_rows();
    for (; next != selected.end() && next->second < end; ++next) {
      ARROW_ASSIGN_OR_RAISE(auto scalar,
                            batch->column(0)->GetScalar(next->second - offset));
      // Detach variable-length and nested scalars from the decoded batch buffer
      // so scattered fetches do not pin one full decode batch per row.
      ARROW_ASSIGN_OR_RAISE(scalar,
                            DetachScalar(std::move(scalar), query_pool));
      out.emplace_back(next->first, std::move(scalar));
    }
    offset = end;
  }
  return arrow::Status::OK();
}

std::atomic<size_t> g_live_reader_count{0};
std::atomic<uint64_t> g_total_reader_opens{0};
std::atomic<size_t> g_live_directory_anchor_count{0};
std::atomic<arrow::Result<std::shared_ptr<arrow::io::ReadableFile>> (*)(
    int, arrow::MemoryPool *)>
    g_fd_adopt_fn{nullptr};

#if !defined(_WIN32)
class ScopedFd {
 public:
  explicit ScopedFd(int fd = -1) noexcept : fd_(fd) {}
  ~ScopedFd() {
    reset();
  }

  ScopedFd(const ScopedFd &) = delete;
  ScopedFd &operator=(const ScopedFd &) = delete;

  ScopedFd(ScopedFd &&other) noexcept : fd_(other.release()) {}
  ScopedFd &operator=(ScopedFd &&other) noexcept {
    if (this != &other) {
      reset(other.release());
    }
    return *this;
  }

  int get() const noexcept {
    return fd_;
  }

  int release() noexcept {
    int fd = fd_;
    fd_ = -1;
    return fd;
  }

  void reset(int fd = -1) noexcept {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = fd;
  }

 private:
  int fd_{-1};
};
#endif

bool IsRelativeLocalPath(const std::string &uri) {
  if (uri.empty() || uri.find("://") != std::string::npos) {
    return false;
  }
  return std::filesystem::u8path(uri).is_relative();
}

#if defined(_WIN32)
std::string NormalizeLocalUri(const std::string &uri) {
  if (!IsRelativeLocalPath(uri)) {
    return uri;
  }
  std::error_code ec;
  const auto cwd = std::filesystem::current_path(ec);
  if (ec) {
    return uri;
  }
  return (cwd / std::filesystem::u8path(uri)).u8string();
}
#endif

}  // namespace

// Shared POSIX directory file descriptor anchor for relative-path stores.
// Deduplicates anchors by (st_dev, st_ino) across all blocks opened from the
// same working directory so open descriptor usage does not grow with block
// count.
class DirectoryAnchor {
 public:
#if !defined(_WIN32)
  explicit DirectoryAnchor(ScopedFd fd) noexcept : fd_(std::move(fd)) {
    g_live_directory_anchor_count.fetch_add(1, std::memory_order_relaxed);
  }

  ~DirectoryAnchor() {
    g_live_directory_anchor_count.fetch_sub(1, std::memory_order_relaxed);
  }

  DirectoryAnchor(const DirectoryAnchor &) = delete;
  DirectoryAnchor &operator=(const DirectoryAnchor &) = delete;

  int fd() const noexcept {
    return fd_.get();
  }

  static std::shared_ptr<DirectoryAnchor> acquire_cwd() {
    struct Slot {
      dev_t dev{0};
      ino_t ino{0};
      std::weak_ptr<DirectoryAnchor> anchor;
    };
    struct State {
      std::mutex mutex;
      std::vector<Slot> slots;
    };
    // Intentionally immortal so static Collection::Ptr teardowns cannot hit a
    // destroyed mutex/vector; slots hold weak_ptrs only so zero FDs leak.
    static auto *state = new State{};

    std::lock_guard<std::mutex> lock(state->mutex);
    struct stat cwd_st {};
    const bool has_cwd_stat = (::stat(".", &cwd_st) == 0);
    size_t write_idx = 0;
    std::shared_ptr<DirectoryAnchor> matched;
    for (size_t i = 0; i < state->slots.size(); ++i) {
      auto existing = state->slots[i].anchor.lock();
      if (!existing) {
        continue;
      }
      if (!matched && has_cwd_stat && state->slots[i].dev == cwd_st.st_dev &&
          state->slots[i].ino == cwd_st.st_ino) {
        struct stat fd_st {};
        if (::fstat(existing->fd(), &fd_st) == 0 &&
            fd_st.st_dev == cwd_st.st_dev && fd_st.st_ino == cwd_st.st_ino) {
          matched = std::move(existing);
        }
      }
      if (write_idx != i) {
        state->slots[write_idx] = std::move(state->slots[i]);
      }
      ++write_idx;
    }
    state->slots.resize(write_idx);
    if (matched) {
      return matched;
    }

    ScopedFd fd(::open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (fd.get() < 0) {
      return nullptr;
    }
    struct stat fd_st {};
    const bool has_fd_stat = (::fstat(fd.get(), &fd_st) == 0);
    auto anchor = std::make_shared<DirectoryAnchor>(std::move(fd));
    if (has_fd_stat) {
      try {
        state->slots.push_back(Slot{fd_st.st_dev, fd_st.st_ino, anchor});
      } catch (const std::bad_alloc &) {
        // Caching is best-effort; still return the opened anchor.
      }
    }
    return anchor;
  }

 private:
  ScopedFd fd_;
#endif
};

// Shared fixed-capacity LRU cache of idle Parquet ReaderState leases. Uses a
// pre-allocated slot array so cache operations never allocate or throw, and
// owns a reference to the Parquet memory pool so cached readers always
// destruct before the pool.
class ReaderLeaseCache : public ailego::EvictableBlockOwner {
 public:
  static constexpr size_t kMaxIdleReaders = 8;

  ReaderLeaseCache() : pool_(detail::GetParquetMemoryPool()) {
    ailego::BlockEvictionQueue::get_instance().set_valid(this);
  }

  ~ReaderLeaseCache() override {
    ailego::BlockEvictionQueue::get_instance().set_invalid(this);
    evict_all();
  }

  static std::shared_ptr<ReaderLeaseCache> shared_instance() {
    struct State {
      std::mutex init_mutex;
      std::weak_ptr<ReaderLeaseCache> weak_cache;
    };
    static auto *state = new State{};
    std::lock_guard<std::mutex> lock(state->init_mutex);
    auto cache = state->weak_cache.lock();
    if (!cache) {
      cache = std::make_shared<ReaderLeaseCache>();
      state->weak_cache = cache;
    }
    return cache;
  }

  std::shared_ptr<BufferPoolForwardStore::ReaderState> get(
      const BufferPoolForwardStore *key) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &slot : slots_) {
      if (slot.key == key && slot.state) {
        slot.last_used = ++tick_;
        return slot.state;
      }
    }
    return nullptr;
  }

  void put(
      const BufferPoolForwardStore *key,
      std::shared_ptr<BufferPoolForwardStore::ReaderState> state) noexcept {
    std::shared_ptr<BufferPoolForwardStore::ReaderState> evicted;
    size_t target_idx = 0;
    ailego::version_t new_version = 0;
    bool need_enqueue = false;
    bool had_previous = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      Slot *target = nullptr;
      for (size_t i = 0; i < slots_.size(); ++i) {
        auto &slot = slots_[i];
        if (slot.key == key) {
          target = &slot;
          target_idx = i;
          break;
        }
        if (!slot.state && (!target || target->state)) {
          target = &slot;
          target_idx = i;
        } else if (slot.state &&
                   (!target ||
                    (target->state && slot.last_used < target->last_used))) {
          target = &slot;
          target_idx = i;
        }
      }
      const bool same_state = (target->key == key && target->state == state);
      had_previous = (target->state != nullptr && !same_state);
      evicted = std::move(target->state);
      target->key = key;
      target->state = std::move(state);
      target->last_used = ++tick_;
      if (!same_state || target->version == 0) {
        new_version = ailego::BlockEvictionQueue::get_instance().next_version();
        target->version = new_version;
        need_enqueue = (target->state != nullptr);
      }
    }
    evicted.reset();
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    if (had_previous) {
      queue.request_dead_entry_cleanup();
    }
    if (need_enqueue) {
      try {
        queue.add_single_block(
            {target_idx, new_version, this,
             ailego::BlockEvictionQueue::kProbationPriority},
            ailego::BlockEvictionQueue::kProbationPriority);
      } catch (...) {
        // Queue registration is best-effort; recover_eviction_queue() retries.
      }
    }
  }

  void erase(const BufferPoolForwardStore *key) noexcept {
    std::shared_ptr<BufferPoolForwardStore::ReaderState> removed;
    bool had_version = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto &slot : slots_) {
        if (slot.key == key) {
          removed = std::move(slot.state);
          had_version = (slot.version != 0);
          slot.key = nullptr;
          slot.last_used = 0;
          slot.version = 0;
          break;
        }
      }
    }
    removed.reset();
    if (had_version) {
      ailego::BlockEvictionQueue::get_instance().request_dead_entry_cleanup();
    }
  }

  void evict_all() noexcept {
    std::array<std::shared_ptr<BufferPoolForwardStore::ReaderState>,
               kMaxIdleReaders>
        evicted;
    bool had_version = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t i = 0; i < kMaxIdleReaders; ++i) {
        evicted[i] = std::move(slots_[i].state);
        had_version = had_version || (slots_[i].version != 0);
        slots_[i].key = nullptr;
        slots_[i].last_used = 0;
        slots_[i].version = 0;
      }
    }
    for (auto &state : evicted) {
      state.reset();
    }
    if (had_version) {
      ailego::BlockEvictionQueue::get_instance().request_dead_entry_cleanup();
    }
  }

  bool is_dead_block(ailego::eviction_key_t owner_key,
                     ailego::version_t version) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (owner_key >= slots_.size()) {
      return true;
    }
    return !slots_[owner_key].state || slots_[owner_key].version != version;
  }

  bool evict_block(ailego::eviction_key_t owner_key) override {
    std::shared_ptr<BufferPoolForwardStore::ReaderState> evicted;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (owner_key >= slots_.size() || !slots_[owner_key].state) {
        return false;
      }
      evicted = std::move(slots_[owner_key].state);
      slots_[owner_key].key = nullptr;
      slots_[owner_key].last_used = 0;
      slots_[owner_key].version = 0;
    }
    // Release outside mutex_ so footer reservations drop immediately before
    // BlockEvictionQueue samples pool.used().
    std::weak_ptr<BufferPoolForwardStore::ReaderState> probe = evicted;
    evicted.reset();
    return probe.expired();
  }

  size_t recover_eviction_queue() override {
    std::array<std::pair<size_t, ailego::version_t>, kMaxIdleReaders> live{};
    size_t count = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].state && slots_[i].version != 0) {
          live[count++] = {i, slots_[i].version};
        }
      }
    }
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    size_t recovered = 0;
    for (size_t i = 0; i < count; ++i) {
      if (queue.add_single_block(
              {live[i].first, live[i].second, this,
               ailego::BlockEvictionQueue::kProbationPriority},
              ailego::BlockEvictionQueue::kProbationPriority)) {
        ++recovered;
      }
    }
    return recovered;
  }

 private:
  struct Slot {
    const BufferPoolForwardStore *key{nullptr};
    std::shared_ptr<BufferPoolForwardStore::ReaderState> state;
    uint64_t last_used{0};
    ailego::version_t version{0};
  };

  // Declared before slots_ so cached ReaderStates always release before pool_.
  std::shared_ptr<detail::ParquetMemoryPool> pool_;
  std::mutex mutex_;
  std::array<Slot, kMaxIdleReaders> slots_{};
  uint64_t tick_{0};
};

namespace {

class DeferredParquetScanReader final : public arrow::RecordBatchReader {
 public:
  DeferredParquetScanReader(std::shared_ptr<BufferPoolForwardStore> store,
                            std::vector<std::string> columns,
                            std::shared_ptr<arrow::Schema> physic_schema)
      : store_(std::move(store)),
        columns_(std::move(columns)),
        physic_schema_(std::move(physic_schema)) {
    arrow::FieldVector fields;
    fields.reserve(columns_.size());
    for (const auto &col : columns_) {
      fields.push_back(
          physic_schema_->field(physic_schema_->GetFieldIndex(col)));
    }
    projected_schema_ = std::make_shared<arrow::Schema>(std::move(fields));
  }

  ~DeferredParquetScanReader() override {
    inner_.reset();
    lease_.reset();
  }

  std::shared_ptr<arrow::Schema> schema() const override {
    return projected_schema_;
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *batch) override {
    batch->reset();
    if (!failure_.ok()) {
      return failure_;
    }
    if (done_) {
      return arrow::Status::OK();
    }
    if (!inner_) {
      auto leased = store_->acquire_reader();
      if (!leased) {
        done_ = true;
        const auto &err = leased.error();
        if (err.code() == StatusCode::RESOURCE_EXHAUSTED) {
          failure_ = arrow::Status::OutOfMemory(err.message());
        } else if (err.code() == StatusCode::INVALID_ARGUMENT) {
          failure_ = detail::PropagateReadInvalidArgument(err.message());
        } else {
          failure_ = arrow::Status::IOError(err.message());
        }
        return failure_;
      }
      lease_ = std::move(*leased);
      auto reader = detail::OpenManagedParquetReader(
          lease_->file, detail::GetParquetMemoryPool().get(),
          lease_->parquet_reader->parquet_reader()->metadata());
      if (!reader.ok()) {
        lease_.reset();
        done_ = true;
        failure_ = reader.status();
        return failure_;
      }
      auto parquet_reader = std::move(*reader);
      inner_ = std::make_shared<ParquetRecordBatchReader>(
          parquet_reader, columns_, physic_schema_, lease_->metadata_id);
    }
    auto status = inner_->ReadNext(batch);
    if (!status.ok() || !*batch) {
      inner_.reset();
      lease_.reset();
      done_ = true;
      if (!status.ok()) {
        failure_ = status;
      }
    }
    return status;
  }

 private:
  std::shared_ptr<BufferPoolForwardStore> store_;
  std::vector<std::string> columns_;
  std::shared_ptr<arrow::Schema> physic_schema_;
  std::shared_ptr<arrow::Schema> projected_schema_;
  std::shared_ptr<BufferPoolForwardStore::ReaderState> lease_;
  RecordBatchReaderPtr inner_;
  arrow::Status failure_;
  bool done_{false};
};

}  // namespace

BufferPoolForwardStore::ReaderState::ReaderState() {
  g_live_reader_count.fetch_add(1, std::memory_order_relaxed);
}

BufferPoolForwardStore::ReaderState::~ReaderState() {
  g_live_reader_count.fetch_sub(1, std::memory_order_relaxed);
}

int BufferPoolForwardStore::ReaderState::find_row_group_for_row(
    int64_t row) const {
  auto it =
      std::upper_bound(row_group_offsets.begin(), row_group_offsets.end(), row);
  if (it == row_group_offsets.begin()) {
    return 0;
  }
  return static_cast<int>(std::distance(row_group_offsets.begin(), it) - 1);
}

int64_t BufferPoolForwardStore::ReaderState::get_row_group_offset(
    int rg_id) const {
  if (rg_id < 0 || rg_id >= static_cast<int>(row_group_offsets.size())) {
    LOG_ERROR("Invalid row group id: %d, max: %zu", rg_id,
              row_group_offsets.size());
    return -1;
  }
  return row_group_offsets[rg_id];
}

size_t BufferPoolForwardStore::live_reader_count() {
  return g_live_reader_count.load(std::memory_order_relaxed);
}

uint64_t BufferPoolForwardStore::total_reader_opens() {
  return g_total_reader_opens.load(std::memory_order_relaxed);
}

size_t BufferPoolForwardStore::live_directory_anchor_count() {
  return g_live_directory_anchor_count.load(std::memory_order_relaxed);
}

void BufferPoolForwardStore::set_fd_adopt_hook(FdAdoptFn fn) noexcept {
  g_fd_adopt_fn.store(fn, std::memory_order_release);
}

BufferPoolForwardStore::BufferPoolForwardStore(const std::string &uri)
#if defined(_WIN32)
    : uri_(NormalizeLocalUri(uri)),
      lease_cache_(ReaderLeaseCache::shared_instance()) {
}
#else
    : uri_(uri), lease_cache_(ReaderLeaseCache::shared_instance()) {
  if (IsRelativeLocalPath(uri_)) {
    dir_anchor_ = DirectoryAnchor::acquire_cwd();
  }
}
#endif

BufferPoolForwardStore::~BufferPoolForwardStore() {
  if (lease_cache_) {
    lease_cache_->erase(this);
  }
}

Status BufferPoolForwardStore::open() {
  std::lock_guard<std::mutex> lock(open_mutex_);
  if (initialized_) {
    return Status::OK();
  }
  auto reader = open_reader_locked(/*initialize=*/true);
  if (!reader && reader.error().code() == StatusCode::RESOURCE_EXHAUSTED) {
    lease_cache_->evict_all();
    reader = open_reader_locked(/*initialize=*/true);
  }
  if (!reader) {
    return reader.error();
  }
  initialized_ = true;
  active_reader_ = *reader;
  lease_cache_->put(this, std::move(*reader));
  return Status::OK();
}

Status BufferPoolForwardStore::open_deferred() {
  std::lock_guard<std::mutex> lock(open_mutex_);
  if (initialized_) {
    lease_cache_->erase(this);
    return Status::OK();
  }
  auto reader = open_reader_locked(/*initialize=*/true);
  if (!reader && reader.error().code() == StatusCode::RESOURCE_EXHAUSTED) {
    lease_cache_->evict_all();
    reader = open_reader_locked(/*initialize=*/true);
  }
  if (!reader) {
    return reader.error();
  }
  initialized_ = true;
  active_reader_.reset();
  // Drop the validated reader immediately so its footer metadata reservation is
  // returned to MemoryLimitPool before publication.
  return Status::OK();
}

Status BufferPoolForwardStore::open_deferred(
    std::shared_ptr<arrow::Schema> physic_schema, int64_t num_rows) {
  if (!physic_schema) {
    return Status::InvalidArgument("Parquet forward store schema is null");
  }
  if (num_rows < 0) {
    return Status::InvalidArgument(
        "Parquet forward store row count is negative");
  }
  std::lock_guard<std::mutex> lock(open_mutex_);
  if (initialized_) {
    lease_cache_->erase(this);
    return Status::OK();
  }
  physic_schema_ = std::move(physic_schema);
  num_rows_ = num_rows;
  initialized_ = true;
  active_reader_.reset();
  return Status::OK();
}

void BufferPoolForwardStore::release_reader() {
  std::lock_guard<std::mutex> lock(open_mutex_);
  lease_cache_->erase(this);
}

Result<std::shared_ptr<BufferPoolForwardStore::ReaderState>>
BufferPoolForwardStore::acquire_reader() {
  if (auto cached = lease_cache_->get(this)) {
    return cached;
  }
  std::lock_guard<std::mutex> lock(open_mutex_);
  if (!initialized_) {
    return tl::make_unexpected(Status::FailedPrecondition(
        "Parquet forward store is not open: ", uri_));
  }
  if (auto cached = lease_cache_->get(this)) {
    return cached;
  }
  if (auto live = active_reader_.lock()) {
    lease_cache_->put(this, live);
    return live;
  }
  auto reader = open_reader_locked(/*initialize=*/false);
  if (!reader && reader.error().code() == StatusCode::RESOURCE_EXHAUSTED) {
    lease_cache_->evict_all();
    reader = open_reader_locked(/*initialize=*/false);
  }
  if (!reader) {
    return tl::make_unexpected(reader.error());
  }
  active_reader_ = *reader;
  lease_cache_->put(this, *reader);
  return *reader;
}

std::shared_ptr<BufferPoolForwardStore::ReaderState>
BufferPoolForwardStore::acquire_reader_or_throw() {
  auto leased = acquire_reader();
  if (leased) {
    return std::move(*leased);
  }
  const auto &err = leased.error();
  if (err.code() == StatusCode::RESOURCE_EXHAUSTED) {
    detail::ThrowParquetReadError(arrow::Status::OutOfMemory(err.message()));
  }
  LOG_ERROR("Failed to acquire parquet reader for %s: %s", uri_.c_str(),
            err.message().c_str());
  if (err.code() != StatusCode::FAILED_PRECONDITION) {
    throw detail::ParquetOpenError(err);
  }
  return nullptr;
}

Result<std::shared_ptr<BufferPoolForwardStore::ReaderState>>
BufferPoolForwardStore::open_reader_locked(bool initialize) {
  g_total_reader_opens.fetch_add(1, std::memory_order_relaxed);
  auto state = std::make_shared<ReaderState>();
#if !defined(_WIN32)
  if (dir_anchor_ && dir_anchor_->fd() >= 0) {
    ScopedFd fd(
        ::openat(dir_anchor_->fd(), uri_.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.get() < 0) {
      const int err = errno;
      if (err == EMFILE || err == ENFILE) {
        return tl::make_unexpected(Status(
            StatusCode::RESOURCE_EXHAUSTED,
            ailego::StringHelper::Concat("Failed to open local file '", uri_,
                                         "': ", std::strerror(err))));
      }
      return tl::make_unexpected(Status::InternalError(
          "Failed to open local file '", uri_, "': ", std::strerror(err)));
    }
    auto *pool = detail::GetParquetMemoryPool().get();
    arrow::Result<std::shared_ptr<arrow::io::ReadableFile>> opened_file;
    try {
      auto adopt = g_fd_adopt_fn.load(std::memory_order_acquire);
      opened_file = adopt ? adopt(fd.get(), pool)
                          : arrow::io::ReadableFile::Open(fd.get(), pool);
    } catch (const std::bad_alloc &) {
      return tl::make_unexpected(
          Status(StatusCode::RESOURCE_EXHAUSTED,
                 "Out of memory while wrapping local file descriptor"));
    }
    if (!opened_file.ok()) {
      if (opened_file.status().IsOutOfMemory()) {
        return tl::make_unexpected(
            detail::ArrowQueryError(opened_file.status()));
      }
      return tl::make_unexpected(Status::InternalError(
          "Failed to wrap local file '", uri_,
          "': ", opened_file.status().ToString()));
    }
    // Arrow owns the descriptor once ReadableFile::Open succeeds.
    fd.release();
    state->file = std::move(*opened_file);
    state->file_path = uri_;
  }
#endif
  if (!state->file) {
    arrow::io::IOContext io(detail::GetParquetMemoryPool().get());
    auto status = CreateRandomAccessFileByUri(uri_, &state->file,
                                              &state->file_path, io,
                                              /*use_mmap=*/false);
    if (!status.ok()) {
      if (status.IsOutOfMemory()) {
        return tl::make_unexpected(detail::ArrowQueryError(status));
      }
      const int err_no = arrow::internal::ErrnoFromStatus(status);
      bool fd_exhausted = (err_no == EMFILE || err_no == ENFILE);
#if defined(_WIN32)
      constexpr int kWinErrorTooManyOpenFiles = 4;
      fd_exhausted =
          fd_exhausted || (arrow::internal::WinErrorFromStatus(status) ==
                           kWinErrorTooManyOpenFiles);
#endif
      if (fd_exhausted) {
        return tl::make_unexpected(Status(
            StatusCode::RESOURCE_EXHAUSTED,
            ailego::StringHelper::Concat("Failed to create random access uri: ",
                                         uri_, " : ", status.ToString())));
      }
      return tl::make_unexpected(Status::InternalError(
          "Failed to create random access uri: ", uri_, " : ",
          status.ToString()));
    }
  }
  auto format = InferFileFormat(state->file_path);
  if (format != FileFormat::PARQUET) {
    return tl::make_unexpected(
        Status::InternalError("Unsupported format, file: ", state->file_path));
  }
  state->metadata_id = ParquetBufferID(state->file_path, state->file, 0, 0);
  auto opened = detail::OpenManagedParquetReader(
      state->file, detail::GetParquetMemoryPool().get());
  if (!opened.ok()) {
    if (detail::IsReadInvalidArgument(opened.status())) {
      return tl::make_unexpected(
          Status::InvalidArgument(opened.status().ToString()));
    }
    if (opened.status().IsOutOfMemory()) {
      return tl::make_unexpected(detail::ArrowQueryError(opened.status()));
    }
    return tl::make_unexpected(Status::InternalError(
        "Failed to open parquet file: ", state->file_path, " : ",
        opened.status().ToString()));
  }
  state->parquet_reader = std::move(*opened);

  auto parquet_metadata = state->parquet_reader->parquet_reader()->metadata();
  state->metadata_id.metadata = parquet_metadata;
  state->num_rows = parquet_metadata->num_rows();
  state->num_row_groups = parquet_metadata->num_row_groups();

  int64_t offset = 0;
  state->row_group_row_nums.reserve(state->num_row_groups);
  state->row_group_offsets.reserve(state->num_row_groups);
  for (int64_t rg = 0; rg < state->num_row_groups; ++rg) {
    auto row_group_metadata = parquet_metadata->RowGroup(rg);
    int64_t num_rows_in_group = row_group_metadata->num_rows();
    state->row_group_row_nums.push_back(num_rows_in_group);
    state->row_group_offsets.push_back(offset);
    offset += num_rows_in_group;
  }

  if (initialize) {
    std::shared_ptr<arrow::Schema> schema;
    auto status = state->parquet_reader->GetSchema(&schema);
    if (!status.ok()) {
      if (status.IsOutOfMemory()) {
        return tl::make_unexpected(detail::ArrowQueryError(status));
      }
      return tl::make_unexpected(Status::InternalError(
          "Failed to read parquet schema: ", state->file_path, " : ",
          status.ToString()));
    }
    physic_schema_ = std::move(schema);
    num_rows_ = state->num_rows;
  }

  LOG_INFO("Opened Parquet with %lld rows, %d cols, %d row groups",
           static_cast<long long>(state->num_rows),
           physic_schema_->num_fields(), parquet_metadata->num_row_groups());

  return state;
}

bool BufferPoolForwardStore::validate(
    const std::vector<std::string> &columns) const {
  if (!physic_schema_ || columns.empty()) {
    LOG_ERROR("Empty columns or unopened store");
    return false;
  }
  for (const auto &column : columns) {
    if (column == LOCAL_ROW_ID) {
      continue;
    }
    if (physic_schema_->GetFieldIndex(column) == -1) {
      LOG_ERROR("Validate failed. unknown column: %s", column.c_str());
      return false;
    }
  }
  return true;
}

TablePtr BufferPoolForwardStore::fetch(const std::vector<std::string> &columns,
                                       const std::vector<int> &indices) {
  if (!validate(columns)) return nullptr;
  auto *pool = detail::GetParquetQueryMemoryPool().get();
  std::vector<std::shared_ptr<arrow::Field>> all_fields;
  all_fields.reserve(columns.size());
  bool need_local_doc_id = false;
  std::vector<int> col_indices;
  std::vector<int> data_column_positions;
  for (size_t i = 0; i < columns.size(); ++i) {
    if (columns[i] == LOCAL_ROW_ID) {
      need_local_doc_id = true;
      all_fields.push_back(arrow::field(LOCAL_ROW_ID, arrow::uint64()));
    } else {
      int index = physic_schema_->GetFieldIndex(columns[i]);
      col_indices.push_back(index);
      data_column_positions.push_back(static_cast<int>(i));
      all_fields.push_back(physic_schema_->field(index));
    }
  }
  if (indices.empty()) {
    arrow::ArrayVector empty;
    for (const auto &field : all_fields) {
      auto array = arrow::MakeEmptyArray(field->type(), pool);
      if (!array.ok()) {
        detail::ThrowParquetReadError(array.status());
        return nullptr;
      }
      empty.push_back(std::move(*array));
    }
    return arrow::Table::Make(arrow::schema(all_fields), empty, 0);
  }

  auto reader_state = acquire_reader_or_throw();
  if (!reader_state) return nullptr;

  std::unordered_map<int, std::vector<std::pair<int, uint64_t>>> rg_to_local;
  std::vector<std::pair<int, int64_t>>
      local_doc_id_pairs;  // (output_row, global_row)

  int output_row = 0;
  for (int global_row : indices) {
    if (global_row < 0 || global_row >= reader_state->num_rows) {
      LOG_ERROR("Invalid row index: %d, max: %lld", global_row,
                static_cast<long long>(reader_state->num_rows));
      return nullptr;
    }
    int rg_id = reader_state->find_row_group_for_row(global_row);
    int64_t offset = reader_state->get_row_group_offset(rg_id);
    if (offset == -1) {
      LOG_ERROR("Failed to get row group offset for row: %d", global_row);
      return nullptr;
    }
    uint64_t local_in_rg = global_row - offset;
    rg_to_local[rg_id].emplace_back(output_row, local_in_rg);

    if (need_local_doc_id) {
      local_doc_id_pairs.emplace_back(output_row,
                                      static_cast<int64_t>(global_row));
    }
    ++output_row;
  }

  std::vector<std::vector<std::pair<int, std::shared_ptr<arrow::Scalar>>>>
      sorted_scalars(col_indices.size());

  const auto metadata =
      reader_state->parquet_reader->parquet_reader()->metadata();
  for (const auto &[rg_id, pairs] : rg_to_local) {
    for (size_t i = 0; i < col_indices.size(); ++i) {
      int col_idx = col_indices[i];
      auto buffer_id = reader_state->metadata_id.for_column(col_idx, rg_id);
      auto acquired = ParquetBufferPool::get_instance().acquire_for_read(
          buffer_id, *metadata);
      if (!acquired.ok()) {
        detail::ThrowParquetReadError(acquired.status());
        LOG_ERROR("Parquet read failed: %s",
                  acquired.status().ToString().c_str());
        return nullptr;
      }
      auto &buffer_handle = *acquired;
      std::shared_ptr<arrow::ChunkedArray> col_chunked_array =
          buffer_handle.data();
      auto &dst = sorted_scalars[i];
      if (!col_chunked_array) {
        auto status = ReadStreamedScalars(reader_state->file, metadata, rg_id,
                                          col_idx, pairs, dst);
        if (!status.ok()) {
          detail::ThrowParquetReadError(status);
          LOG_ERROR("Parquet read failed: %s", status.ToString().c_str());
          return nullptr;
        }
        continue;
      }
      for (const auto &[tmp_output_row, local_idx] : pairs) {
        if ((size_t)local_idx >= (size_t)col_chunked_array->length()) {
          LOG_ERROR("Local index %ld out of bounds for array length %zu",
                    static_cast<long>(local_idx),
                    (size_t)col_chunked_array->length());
          return nullptr;
        }
        auto scalar_result = col_chunked_array->GetScalar(local_idx);
        if (!scalar_result.ok()) {
          detail::ThrowParquetReadError(scalar_result.status());
          LOG_ERROR("Failed to get scalar for row %zu status: %s",
                    (size_t)local_idx,
                    scalar_result.status().ToString().c_str());
          return nullptr;
        }
        dst.emplace_back(tmp_output_row, std::move(scalar_result.ValueOrDie()));
      }
    }
  }

  std::vector<std::shared_ptr<arrow::Array>> result_arrays(columns.size());
  for (size_t i = 0; i < sorted_scalars.size(); ++i) {
    auto &vec = sorted_scalars[i];
    std::sort(vec.begin(), vec.end());
    std::vector<std::shared_ptr<arrow::Scalar>> ordered_scalars;
    ordered_scalars.reserve(vec.size());
    for (auto &p : vec) {
      ordered_scalars.push_back(std::move(p.second));
    }

    std::shared_ptr<arrow::Array> arr;
    auto status = ConvertScalarVectorToArrayByType(ordered_scalars, &arr, pool);
    if (!status.ok()) {
      detail::ThrowParquetReadError(status);
      LOG_ERROR("ConvertScalarVectorToArrayByType failed: %s",
                status.message().c_str());
      return nullptr;
    }

    int position = data_column_positions[i];
    result_arrays[position] = std::move(arr);
  }

  if (need_local_doc_id) {
    std::sort(local_doc_id_pairs.begin(), local_doc_id_pairs.end());
    std::vector<uint64_t> values;
    values.reserve(local_doc_id_pairs.size());
    for (const auto &p : local_doc_id_pairs) {
      values.push_back(p.second);
    }

    // Create UInt64Array
    auto buffer_result =
        arrow::AllocateBuffer(values.size() * sizeof(uint64_t), pool);
    if (!buffer_result.ok()) {
      detail::ThrowParquetReadError(buffer_result.status());
      return nullptr;
    }
    auto buffer = std::move(buffer_result.ValueOrDie());
    std::memcpy(buffer->mutable_data(), values.data(),
                values.size() * sizeof(uint64_t));

    std::vector<std::shared_ptr<arrow::Buffer>> buffers;
    buffers.push_back(nullptr);  // no null bitmap
    buffers.push_back(std::shared_ptr<arrow::Buffer>(buffer.release()));

    auto data = arrow::ArrayData::Make(arrow::uint64(),
                                       static_cast<uint64_t>(values.size()),
                                       std::move(buffers), /*null_count=*/0);

    for (size_t i = 0; i < columns.size(); ++i) {
      if (columns[i] == LOCAL_ROW_ID) {
        result_arrays[i] = std::make_shared<arrow::UInt64Array>(data);
      }
    }
  }

  std::vector<std::shared_ptr<arrow::ChunkedArray>> result_columns;
  result_columns.reserve(result_arrays.size());
  for (auto &arr : result_arrays) {
    result_columns.emplace_back(std::make_shared<arrow::ChunkedArray>(arr));
  }

  auto out_schema = std::make_shared<arrow::Schema>(all_fields);
  return arrow::Table::Make(out_schema, result_columns,
                            static_cast<int64_t>(indices.size()));
}

ExecBatchPtr BufferPoolForwardStore::fetch(
    const std::vector<std::string> &columns, int index) {
  if (index < 0 || index >= num_rows_ || !validate(columns)) return nullptr;

  auto reader_state = acquire_reader_or_throw();
  if (!reader_state || index >= reader_state->num_rows) return nullptr;

  int rg_id = reader_state->find_row_group_for_row(index);
  int64_t offset = reader_state->get_row_group_offset(rg_id);
  if (offset < 0) return nullptr;

  const auto metadata =
      reader_state->parquet_reader->parquet_reader()->metadata();
  std::vector<arrow::Datum> scalars;
  for (const auto &col : columns) {
    // The scalar entry point only exposes physically stored fields.
    if (col == LOCAL_ROW_ID) return nullptr;
    int col_idx = physic_schema_->GetFieldIndex(col);
    auto buffer_id = reader_state->metadata_id.for_column(col_idx, rg_id);
    auto acquired = ParquetBufferPool::get_instance().acquire_for_read(
        buffer_id, *metadata);
    if (!acquired.ok()) {
      detail::ThrowParquetReadError(acquired.status());
      LOG_ERROR("Parquet read failed: %s",
                acquired.status().ToString().c_str());
      return nullptr;
    }
    auto &buffer_handle = *acquired;
    std::shared_ptr<arrow::ChunkedArray> col_chunked_array =
        buffer_handle.data();

    if (!col_chunked_array) {
      SelectedScalars selected;
      auto status = ReadStreamedScalars(
          reader_state->file, metadata, rg_id, col_idx,
          {{0, static_cast<uint64_t>(index - offset)}}, selected);
      if (!status.ok()) {
        detail::ThrowParquetReadError(status);
        LOG_ERROR("Parquet read failed: %s", status.ToString().c_str());
        return nullptr;
      }
      scalars.emplace_back(std::move(selected.front().second));
      continue;
    }
    auto scalar_result = col_chunked_array->GetScalar(index - offset);
    if (!scalar_result.ok()) {
      detail::ThrowParquetReadError(scalar_result.status());
      LOG_ERROR("Failed to get scalar for row %zu status: %s", (size_t)offset,
                scalar_result.status().ToString().c_str());
      return nullptr;
    }

    scalars.emplace_back(std::move(scalar_result.ValueOrDie()));
  }

  return std::make_shared<arrow::compute::ExecBatch>(std::move(scalars), 1);
}

RecordBatchReaderPtr BufferPoolForwardStore::scan(
    const std::vector<std::string> &columns) {
  if (!validate(columns)) {
    return nullptr;
  }
  for (const auto &col : columns) {
    // Physical store scans only expose columns persisted in the Parquet file.
    if (col == LOCAL_ROW_ID) {
      return nullptr;
    }
  }

  {
    std::lock_guard<std::mutex> lock(open_mutex_);
    if (!initialized_) {
      return nullptr;
    }
  }
  auto self = weak_from_this().lock();
  if (!self) {
    self = std::shared_ptr<BufferPoolForwardStore>(
        this, [](BufferPoolForwardStore *) {});
  }
  return std::make_shared<DeferredParquetScanReader>(std::move(self), columns,
                                                     physic_schema_);
}

}  // namespace zvec
