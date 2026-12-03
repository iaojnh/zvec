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

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

// Identity of the open backing file. Renames and aliases preserve the
// identity, and a new file at the same path has a different identity.
class FileBackedStorage {
 public:
  virtual ~FileBackedStorage() = default;
  virtual ailego::File::Identity shared_file_identity() const = 0;
};

template <typename Snapshot>
class MergeSourceFileState {
 public:
  static std::shared_ptr<MergeSourceFileState> Acquire(
      const IndexStorage &storage) {
    const auto *file = dynamic_cast<const FileBackedStorage *>(&storage);
    if (!file) return nullptr;
    const auto identity = file->shared_file_identity();
    if (!identity.valid) return nullptr;

    static const auto registry = std::make_shared<Registry>();
    const FileKey key{identity.volume, identity.file};
    std::lock_guard<std::mutex> lock(registry->mutex);
    auto it = registry->files.find(key);
    if (it != registry->files.end()) {
      if (auto state = it->second.lock()) return state;
    }
    auto state = std::make_shared<MergeSourceFileState>();
    registry->files[key] = state;
    state->registry_ = registry;
    state->key_ = key;
    return state;
  }

  ~MergeSourceFileState() {
    if (!registry_) return;
    std::lock_guard<std::mutex> lock(registry_->mutex);
    auto it = registry_->files.find(key_);
    if (it != registry_->files.end() && it->second.expired()) {
      registry_->files.erase(it);
    }
  }

  // Serialize snapshot capture and reads with writes to a shared backing file.
  std::mutex mutex;

  // Both operations are called with the file mutex held.
  void register_snapshot(const std::shared_ptr<Snapshot> &snapshot) {
    prune_snapshots();
    snapshots_.emplace_back(snapshot);
  }

  template <typename Position>
  int preserve(Position position) try {
    prune_snapshots();
    IndexStorage::Pointer storage;
    std::shared_ptr<IndexStorage::MemoryBlock> original;
    for (const auto &weak : snapshots_) {
      if (auto snapshot = weak.lock()) {
        // Independent mappings and pools of the same file can see different
        // bytes before a flush. Share a copy only within one storage session.
        if (storage != snapshot->storage()) {
          storage = snapshot->storage();
          original.reset();
        }
        const int ret = snapshot->preserve(position, &original);
        if (ret != 0) return ret;
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

 private:
  void prune_snapshots() {
    snapshots_.erase(
        std::remove_if(snapshots_.begin(), snapshots_.end(),
                       [](const auto &entry) { return entry.expired(); }),
        snapshots_.end());
  }

  using FileKey = std::pair<uint64_t, uint64_t>;
  struct Registry {
    std::mutex mutex;
    std::map<FileKey, std::weak_ptr<MergeSourceFileState>> files;
  };
  std::shared_ptr<Registry> registry_;
  FileKey key_{};
  ailego::BudgetedVector<std::weak_ptr<Snapshot>> snapshots_;
};

}  // namespace zvec::core
