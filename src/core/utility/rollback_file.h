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

#include <zvec/ailego/io/file.h>

namespace zvec::core {

#if !defined(_WIN32)
class RollbackDirectory {
 public:
  RollbackDirectory() = default;
  ~RollbackDirectory();
  RollbackDirectory(const RollbackDirectory &) = delete;
  RollbackDirectory &operator=(const RollbackDirectory &) = delete;

  // Bind the directory of the actual file, even if the open path was relative
  // or a link. For staged creation, use the parent of the private directory.
  bool open_for_file(const std::string &path,
                     const ailego::File::Identity &index,
                     const std::string &final_path);
  bool matches(const ailego::File::Identity &index) const;
  bool is_open() const {
    return fd_ != -1;
  }
  void swap(RollbackDirectory &other) noexcept;
  void reset() noexcept;

 private:
  friend class RollbackFile;
  int fd_{-1};
  std::string entry_;
};
#endif

// Owns rollback scratch through its data handle until overwrite or recovery
// completes.
class RollbackFile {
 public:
  RollbackFile() = default;
  RollbackFile(const RollbackFile &) = delete;
  RollbackFile &operator=(const RollbackFile &) = delete;

  bool create(const std::filesystem::path &directory);
#if !defined(_WIN32)
  bool create(const RollbackDirectory &directory);
#endif
  int create_in_temporary_directory(int primary_error);
  void reset() noexcept;
  ailego::File &file() {
    return file_;
  }

 private:
  ailego::File file_;
};

}  // namespace zvec::core
