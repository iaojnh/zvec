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

#include "staged_index_publish.h"
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#if !defined(_WIN32) && !defined(_WIN64)
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/unistd.h>
#endif
#endif

namespace zvec::core_interface {

namespace testing {
int &staged_replace_failures() {
  thread_local int remaining = 0;
  return remaining;
}
}  // namespace testing

namespace {

namespace fs = std::filesystem;

bool ResolveSymlinkTarget(const fs::path &input, fs::path *resolved) {
  fs::path current = input;
  for (int depth = 0; depth < 40; ++depth) {
    std::error_code ec;
    const auto status = fs::symlink_status(current, ec);
    if (ec || !fs::is_symlink(status)) {
      *resolved = current;
      return true;
    }
    const fs::path link_target = fs::read_symlink(current, ec);
    if (ec) return false;
    current = link_target.is_absolute()
                  ? link_target
                  : (current.parent_path() / link_target);
  }
  return false;
}

bool OpenWritableRegularFile(const fs::path &path,
                             const std::string &path_utf8,
                             ailego::File *out_file,
                             ailego::File::Identity *out_identity) {
  std::error_code ec;
  const fs::file_status st = fs::status(path, ec);
  if (ec || !fs::is_regular_file(st)) return false;
  if (!out_file->open(path_utf8.c_str(), /*rdonly=*/false, /*direct=*/false)) {
    return false;
  }
  const auto identity = out_file->identity();
  if (!identity.valid) {
    out_file->close();
    return false;
  }
  if (out_identity) *out_identity = identity;
  return true;
}

bool OpenSameWritableRegularFile(const fs::path &path,
                                 const std::string &path_utf8,
                                 const ailego::File::Identity &expected,
                                 ailego::File *out_file) {
  if (!expected.valid) return false;
  ailego::File::Identity current{};
  if (!OpenWritableRegularFile(path, path_utf8, out_file, &current)) {
    return false;
  }
  if (!(current == expected)) {
    out_file->close();
    return false;
  }
  return true;
}

#if defined(__APPLE__)
bool CheckDarwinAccessX(const std::string &path_utf8, int flags) {
  if (path_utf8.empty()) return false;
  const size_t name_bytes = path_utf8.size() + 1;
  const size_t total_bytes = sizeof(struct accessx_descriptor) + name_bytes;
  if (total_bytes > ACCESSX_MAX_TABLESIZE) return false;
  std::vector<char> buf(total_bytes, '\0');
  struct accessx_descriptor desc {};
  desc.ad_name_offset = static_cast<unsigned int>(sizeof(desc));
  desc.ad_flags = flags;
  std::memcpy(buf.data(), &desc, sizeof(desc));
  std::memcpy(buf.data() + sizeof(desc), path_utf8.c_str(), name_bytes);
  int result = 0;
  if (::accessx_np(
          reinterpret_cast<const struct accessx_descriptor *>(buf.data()),
          total_bytes, &result, ::geteuid()) != 0) {
    return errno != EACCES && errno != EPERM;
  }
  return result == 0;
}
#endif

// Returns false when we can detect upfront that staging or cleanup/replacement
// inside parent_utf8 is forbidden (e.g., sticky directory for another owner's
// file or macOS delete_child/delete ACL denial), avoiding leaked empty staging
// directories in parent_utf8.
bool CanStageAndReplaceInParent(const std::string &parent_utf8,
                                const std::string &dest_utf8) {
#if !defined(_WIN32) && !defined(_WIN64)
  struct stat parent_st {};
  struct stat dest_st {};
  if (::stat(parent_utf8.c_str(), &parent_st) == 0 &&
      ::stat(dest_utf8.c_str(), &dest_st) == 0) {
    const uid_t euid = ::geteuid();
    if ((parent_st.st_mode & S_ISVTX) != 0 && dest_st.st_uid != euid &&
        parent_st.st_uid != euid) {
      return false;
    }
  }
#if defined(__APPLE__)
  // Require both creating and removing children in parent_utf8 so StagedPath's
  // private directory can always be cleaned up, plus delete permission on dest.
  if (!CheckDarwinAccessX(parent_utf8, _RMFILE_OK | _APPEND_OK | _WRITE_OK)) {
    return false;
  }
  if (!CheckDarwinAccessX(dest_utf8, _DELETE_OK)) {
    return false;
  }
#endif
#else
  (void)parent_utf8;
  (void)dest_utf8;
#endif
  return true;
}

int PrecreateRestrictedStagingFile(const std::string &staging_utf8) {
  ailego::File file;
  if (!file.create_exclusive(staging_utf8.c_str())) {
    LOG_ERROR("Failed to create staged output file %s: %s",
              staging_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_CreateFile;
  }
  file.close();

  std::error_code perm_ec;
  fs::permissions(ailego::FileHelper::PathFromUtf8(staging_utf8),
                  fs::perms::owner_read | fs::perms::owner_write,
                  fs::perm_options::replace, perm_ec);
  if (perm_ec) {
    LOG_ERROR("Failed to set 0600 permissions on staged file %s: %s",
              staging_utf8.c_str(), perm_ec.message().c_str());
    return core::IndexError_CreateFile;
  }
  return 0;
}

bool PrepareRestrictedStagingTarget(
    const std::string &directory_utf8,
    std::unique_ptr<ailego::StagedPath> *out_staged) {
  auto candidate = std::make_unique<ailego::StagedPath>();
  if (!candidate->prepare_in_directory(directory_utf8)) {
    return false;
  }
  if (PrecreateRestrictedStagingFile(candidate->path()) != 0) {
    // Release now so the empty private directory is cleaned up immediately.
    candidate.reset();
    return false;
  }
  *out_staged = std::move(candidate);
  return true;
}

int DumpToPath(const std::string &output_utf8,
               const std::function<int(const core::IndexDumper::Pointer &)>
                   &write_contents) {
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  if (!dumper) return core::IndexError_NoExist;
  int ret = dumper->create(output_utf8);
  if (ret != 0) return ret;
  AILEGO_DEFER([&] {
    if (dumper) dumper->close();
  });

  ret = write_contents(dumper);
  if (ret != 0) return ret;

  ret = dumper->close();
  if (ret != 0) return ret;
  dumper.reset();
  return 0;
}

}  // namespace

int PublishDumpedIndex(
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents) {
  if (target_path.empty() || !write_contents) {
    return core::IndexError_InvalidArgument;
  }
  const fs::path requested = ailego::FileHelper::PathFromUtf8(target_path);
  fs::path dest;
  if (!ResolveSymlinkTarget(requested, &dest)) {
    LOG_ERROR("Failed to resolve symlink target for %s", target_path.c_str());
    return core::IndexError_CreateFile;
  }

  std::error_code dir_ec;
  if (fs::is_directory(dest, dir_ec) && !dir_ec) {
    LOG_ERROR("Failed to create file %s, Is a directory", target_path.c_str());
    return core::IndexError_CreateFile;
  }

  std::error_code status_ec;
  const fs::file_status existing_status = fs::status(dest, status_ec);
  const bool dest_exists = !status_ec && fs::exists(existing_status);
  const std::string dest_utf8 = ailego::FileHelper::PathToUtf8(dest);
  if (!dest_exists) {
    const int ret = DumpToPath(target_path, write_contents);
    if (ret != 0) {
      ailego::FileHelper::DeleteFile(dest_utf8.c_str());
    }
    return ret;
  }
  if (!dump_reads_external_source) {
    return DumpToPath(target_path, write_contents);
  }

  ailego::File::Identity existing_identity{};
  {
    ailego::File probe;
    if (!OpenWritableRegularFile(dest, dest_utf8, &probe, &existing_identity)) {
      LOG_ERROR("Existing target %s is not a writable regular file",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
    probe.close();
  }
  const fs::perms existing_perms =
      existing_status.permissions() & fs::perms::all;
  std::error_code link_ec;
  const std::uintmax_t link_count = fs::hard_link_count(dest, link_ec);
  if (link_ec) {
    LOG_ERROR("Failed to inspect hard-link count for %s: %s",
              target_path.c_str(), link_ec.message().c_str());
    return core::IndexError_CreateFile;
  }
  if (link_count > 1) {
    LOG_ERROR("Refusing to replace hard-linked index target %s "
              "(link_count=%ju); leaving existing target and aliases intact",
              target_path.c_str(), static_cast<uintmax_t>(link_count));
    return core::IndexError_Unsupported;
  }

  const fs::path parent =
      dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  const std::string parent_utf8 = ailego::FileHelper::PathToUtf8(parent);

  std::unique_ptr<ailego::StagedPath> staged;
  if (!CanStageAndReplaceInParent(parent_utf8, dest_utf8) ||
      !PrepareRestrictedStagingTarget(parent_utf8, &staged)) {
    LOG_ERROR("Failed to prepare same-directory staged output for %s; "
              "leaving existing target intact",
              target_path.c_str());
    return core::IndexError_CreateFile;
  }

  const int ret = DumpToPath(staged->path(), write_contents);
  if (ret != 0) return ret;

  // Re-verify via a writable handle that the target is still the exact same
  // single-link regular file before committing.
  {
    ailego::File target_handle;
    if (!OpenSameWritableRegularFile(dest, dest_utf8, existing_identity,
                                     &target_handle)) {
      LOG_ERROR("Target %s changed or is no longer a writable regular file",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
    target_handle.close();
  }
  std::error_code recheck_link_ec;
  const std::uintmax_t recheck_link_count =
      fs::hard_link_count(dest, recheck_link_ec);
  if (recheck_link_ec) {
    LOG_ERROR("Failed to re-check hard-link count for %s: %s",
              target_path.c_str(), recheck_link_ec.message().c_str());
    return core::IndexError_CreateFile;
  }
  if (recheck_link_count > 1) {
    LOG_ERROR("Target %s became hard-linked (link_count=%ju) before publish; "
              "leaving existing target and aliases intact",
              target_path.c_str(), static_cast<uintmax_t>(recheck_link_count));
    return core::IndexError_Unsupported;
  }

  std::error_code restore_ec;
  fs::permissions(ailego::FileHelper::PathFromUtf8(staged->path()),
                  existing_perms, fs::perm_options::replace, restore_ec);
  if (restore_ec) {
    LOG_ERROR("Failed to restore permissions on staged file %s: %s",
              staged->path().c_str(), restore_ec.message().c_str());
    return core::IndexError_CreateFile;
  }

  bool replaced = false;
  if (int &fail_replace = testing::staged_replace_failures();
      fail_replace > 0) {
    --fail_replace;
  } else {
    replaced = staged->replace(dest_utf8);
  }
  if (replaced) {
    return 0;
  }

  LOG_ERROR("Failed to atomically publish index %s from %s: %s",
            target_path.c_str(), staged->path().c_str(),
            ailego::FileHelper::GetLastErrorString().c_str());
  return core::IndexError_CreateFile;
}

}  // namespace zvec::core_interface
