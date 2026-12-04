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

#include "rollback_file.h"
#include <atomic>
#include <chrono>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <zvec/core/framework/index_error.h>
#if defined(_WIN32)
#include <Windows.h>
#else
#include <sys/stat.h>
#include <fcntl.h>
#include <limits.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace zvec::core {
namespace {

std::string ScratchName() {
  static std::atomic<uint64_t> sequence{0};
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto ordinal = sequence.fetch_add(1, std::memory_order_relaxed);
  return ".zvec-flat-undo-" + std::to_string(stamp) + "-" +
         std::to_string(ordinal);
}

#if !defined(_WIN32)
struct RollbackDirectoryRegistry {
  std::mutex mutex;
  RollbackDirectory *head{nullptr};
};

RollbackDirectoryRegistry &DirectoryRegistry() {
  // Static storage owners can release their cached directories at shutdown.
  static auto *registry = new RollbackDirectoryRegistry;
  return *registry;
}

bool IsDescriptorPressure(int error) {
  return error == EMFILE || error == ENFILE;
}

int OpenDirectory(int parent, const std::filesystem::path &path) {
#if defined(O_SEARCH)
  constexpr int access = O_SEARCH;
#elif defined(O_PATH)
  constexpr int access = O_PATH;
#else
  constexpr int access = O_RDONLY;
#endif
  return ::openat(parent, path.empty() ? "." : path.c_str(),
                  access | O_DIRECTORY | O_CLOEXEC);
}

ailego::File::Identity IdentifyEntry(int directory, const char *name) {
  if (directory == -1) return {};
  struct stat info {};
  if (::fstatat(directory, name, &info, AT_SYMLINK_NOFOLLOW) != 0) return {};
  return {static_cast<uint64_t>(info.st_dev),
          static_cast<uint64_t>(info.st_ino), true};
}
#endif

}  // namespace

#if !defined(_WIN32)
RollbackDirectory::RollbackDirectory() {
  auto &registry = DirectoryRegistry();
  std::lock_guard lock(registry.mutex);
  next_ = registry.head;
  if (next_) next_->previous_ = this;
  registry.head = this;
}

RollbackDirectory::~RollbackDirectory() {
  auto &registry = DirectoryRegistry();
  {
    std::lock_guard lock(registry.mutex);
    if (previous_) {
      previous_->next_ = next_;
    } else {
      registry.head = next_;
    }
    if (next_) next_->previous_ = previous_;
  }
  reset();
}

bool RollbackDirectory::release_cached_descriptor(int error) {
  if (!IsDescriptorPressure(error)) return false;
  auto &registry = DirectoryRegistry();
  std::lock_guard registry_lock(registry.mutex);
  for (auto *entry = registry.head; entry; entry = entry->next_) {
    // An in-progress scratch creation is borrowing this directory.
    std::unique_lock lock(entry->mutex_, std::try_to_lock);
    if (!lock.owns_lock() || entry->fd_ == -1) continue;
    ::close(std::exchange(entry->fd_, -1));
    return true;
  }
  return false;
}

bool RollbackDirectory::open_for_file(const std::string &path,
                                      const ailego::File::Identity &index,
                                      const std::string &final_path) {
  const std::filesystem::path file(path);
  std::string entry = file.filename().native();
  int candidate_fd = OpenDirectory(AT_FDCWD, file.parent_path());
  const auto close_candidate = ailego::ScopeGuard::Make([&] {
    if (candidate_fd != -1) ::close(candidate_fd);
  });
  constexpr unsigned kMaxLinks = 40;
  for (unsigned links = 0; candidate_fd != -1; ++links) {
    if (IdentifyEntry(candidate_fd, entry.c_str()) == index) {
      if (!final_path.empty()) {
        entry = std::filesystem::path(final_path).filename().native();
        const int grandparent = OpenDirectory(candidate_fd, "..");
        ::close(std::exchange(candidate_fd, grandparent));
        if (candidate_fd == -1) return false;
      }
      std::lock_guard lock(mutex_);
      std::swap(fd_, candidate_fd);
      entry_.swap(entry);
      return true;
    }
    if (links == kMaxLinks) return false;
    // Resolve a symlink in the final component relative to its own directory.
    // Leave intermediate components to the kernel so paths containing ".."
    // below a symlink retain their meaning.
    char target[PATH_MAX];
    const ssize_t length =
        ::readlinkat(candidate_fd, entry.c_str(), target, sizeof(target));
    if (length <= 0 || length == PATH_MAX) return false;
    const std::filesystem::path link(std::string(target, length));
    entry = link.filename().native();
    const int next = OpenDirectory(candidate_fd, link.parent_path());
    ::close(std::exchange(candidate_fd, next));
  }
  return false;
}

bool RollbackDirectory::matches(const ailego::File::Identity &index) const {
  std::lock_guard lock(mutex_);
  return IdentifyEntry(fd_, entry_.c_str()) == index;
}

void RollbackDirectory::swap(RollbackDirectory &other) noexcept {
  std::scoped_lock lock(mutex_, other.mutex_);
  std::swap(fd_, other.fd_);
  entry_.swap(other.entry_);
}

void RollbackDirectory::reset() noexcept {
  std::lock_guard lock(mutex_);
  if (fd_ != -1) ::close(std::exchange(fd_, -1));
  entry_.clear();
}

bool RollbackFile::create(const RollbackDirectory &directory) {
  std::lock_guard lock(directory.mutex_);
  return directory.fd_ != -1 && create_at(directory.fd_, {});
}

bool RollbackFile::create_at(int descriptor,
                             const std::filesystem::path &directory) {
  if (file_.is_valid()) return false;
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    const auto name = directory / ScratchName();
    if (file_.create_unlinked_at(descriptor, name.c_str(),
                                 directory.empty() ? "." : directory.c_str())) {
      return true;
    }
    if (errno != EEXIST) return false;
  }
  return false;
}
#endif

bool RollbackFile::create(const std::filesystem::path &directory) {
  if (directory.empty()) return false;
#if defined(_WIN32)
  if (file_.is_valid()) return false;
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    const auto path = ailego::FileHelper::PathToUtf8(directory / ScratchName());
    if (file_.create_delete_on_close(path.c_str())) return true;
    const auto error = ::GetLastError();
    if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS)
      return false;
  }
  return false;
#else
  const int descriptor = OpenDirectory(AT_FDCWD, directory);
  if (descriptor != -1) {
    const auto close_directory =
        ailego::ScopeGuard::Make([&] { ::close(descriptor); });
    if (create_at(descriptor, {})) return true;
    if (!IsDescriptorPressure(errno)) return false;
  } else if (!IsDescriptorPressure(errno)) {
    return false;
  }
  // Use the pathname only for creation and immediate unlink, so the fallback
  // needs just one descriptor for its data file.
  std::error_code error;
  const auto absolute = std::filesystem::absolute(directory, error);
  return !error && create_at(AT_FDCWD, absolute);
#endif
}

int RollbackFile::create_in_temporary_directory(int primary_error) {
  std::string directory;
  if (!ailego::FileHelper::GetTemporaryDirectory(&directory))
    return primary_error;
  return create(ailego::FileHelper::PathFromUtf8(directory))
             ? 0
             : IndexError_OpenFile;
}

void RollbackFile::reset() noexcept {
  file_.close();
}

}  // namespace zvec::core
