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
constexpr char kDataFile[] = "data";

int OpenDirectory(int parent, const std::filesystem::path &path,
                  int flags = 0) {
#if defined(O_SEARCH)
  constexpr int access = O_SEARCH;
#elif defined(O_PATH)
  constexpr int access = O_PATH;
#else
  constexpr int access = O_RDONLY;
#endif
  return ::openat(parent, path.empty() ? "." : path.c_str(),
                  access | O_DIRECTORY | O_CLOEXEC | flags);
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
RollbackDirectory::~RollbackDirectory() {
  reset();
}

bool RollbackDirectory::open_for_file(const std::string &path,
                                      const ailego::File::Identity &index,
                                      const std::string &final_path) {
  const std::filesystem::path file(path);
  RollbackDirectory candidate;
  candidate.entry_ = file.filename().native();
  candidate.fd_ = OpenDirectory(AT_FDCWD, file.parent_path());
  constexpr unsigned kMaxLinks = 40;
  for (unsigned links = 0; candidate.is_open(); ++links) {
    if (candidate.matches(index)) {
      if (!final_path.empty()) {
        candidate.entry_ =
            std::filesystem::path(final_path).filename().native();
        const int grandparent = OpenDirectory(candidate.fd_, "..");
        ::close(std::exchange(candidate.fd_, grandparent));
        if (!candidate.is_open()) return false;
      }
      swap(candidate);
      return true;
    }
    if (links == kMaxLinks) return false;
    // Resolve a symlink in the final component relative to its own directory.
    // Leave intermediate components to the kernel so paths containing ".."
    // below a symlink retain their meaning.
    char target[PATH_MAX];
    const ssize_t length = ::readlinkat(candidate.fd_, candidate.entry_.c_str(),
                                        target, sizeof(target));
    if (length <= 0 || length == PATH_MAX) return false;
    const std::filesystem::path link(std::string(target, length));
    candidate.entry_ = link.filename().native();
    const int next = OpenDirectory(candidate.fd_, link.parent_path());
    ::close(std::exchange(candidate.fd_, next));
  }
  return false;
}

bool RollbackDirectory::matches(const ailego::File::Identity &index) const {
  return IdentifyEntry(fd_, entry_.c_str()) == index;
}

void RollbackDirectory::swap(RollbackDirectory &other) noexcept {
  std::swap(fd_, other.fd_);
  entry_.swap(other.entry_);
}

void RollbackDirectory::reset() noexcept {
  if (is_open()) ::close(std::exchange(fd_, -1));
  entry_.clear();
}

bool RollbackFile::create(const RollbackDirectory &directory) {
  if (!directory.is_open() || parent_fd_ != -1) return false;
  parent_fd_ = ::fcntl(directory.fd_, F_DUPFD_CLOEXEC, 0);
  if (parent_fd_ == -1) return false;
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    auto name = ScratchName();
    if (::mkdirat(parent_fd_, name.c_str(), S_IRWXU) != 0) {
      if (errno == EEXIST) continue;
      break;
    }
    directory_name_.swap(name);
    directory_identity_ = IdentifyEntry(parent_fd_, directory_name_.c_str());
    directory_fd_ = OpenDirectory(parent_fd_, directory_name_, O_NOFOLLOW);
    if (ailego::File::Identify(directory_fd_) == directory_identity_ &&
        file_.create_exclusive_at(directory_fd_, kDataFile)) {
      return true;
    }
    break;
  }
  reset();
  return false;
}
#endif

RollbackFile::~RollbackFile() {
  reset();
}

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
  RollbackDirectory parent;
  parent.fd_ = OpenDirectory(AT_FDCWD, directory);
  return create(parent);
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
#if !defined(_WIN32)
  if (directory_fd_ != -1) {
    if (file_.is_valid() &&
        IdentifyEntry(directory_fd_, kDataFile) == file_.identity()) {
      ::unlinkat(directory_fd_, kDataFile, 0);
    }
    ::close(std::exchange(directory_fd_, -1));
  }
  if (parent_fd_ != -1) {
    if (IdentifyEntry(parent_fd_, directory_name_.c_str()) ==
        directory_identity_) {
      ::unlinkat(parent_fd_, directory_name_.c_str(), AT_REMOVEDIR);
    }
    ::close(std::exchange(parent_fd_, -1));
  }
  directory_name_.clear();
  directory_identity_ = {};
#endif
  file_.close();
}

}  // namespace zvec::core
