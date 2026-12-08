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
#include <array>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_format.h>
#include <zvec/core/framework/index_packer.h>
#include "file_dumper_control.h"
#include "pending_file_output.h"

namespace zvec {
namespace core {

/*! File Dumper
 */
struct FileDumper : public IndexDumper,
                    public FileDumpRecovery,
                    public AbortableFileDumper {
 public:
  //! Constructor
  FileDumper() = default;

  //! Destructor
  ~FileDumper() override {
    if (recover_writes_) {
      discard();
    } else {
      this->cleanup();
    }
  }

  void enable_write_recovery(const std::string &destination) override {
    recovery_destination_ = destination;
    recover_writes_ = true;
  }

  int write_error() const override {
    return write_error_;
  }

  void discard() noexcept override {
    remove_incomplete_file();
    pending_output_.reset();
    stab_.clear();
    packer_.reset();
    packer_open_ = false;
  }

  std::shared_ptr<PendingFileOutput> take_pending_output() override {
    return std::move(pending_output_);
  }

  //! Initialize dumper
  int init(const ailego::Params &) override {
    return 0;
  }

  //! Cleanup dumper
  int cleanup() override {
    if (!this->close_index()) {
      return IndexError_PackIndex;
    }
    return 0;
  }

  //! Create a file for dumping
  int create(const std::string &path) override {
    if (packer_open_) return IndexError_CreateFile;
#if defined(_WIN32) || defined(_WIN64)
    const size_t last_slash = path.find_last_of("/\\");
#else
    const size_t last_slash = path.rfind('/');
#endif
    if (last_slash != std::string::npos) {
      ailego::File::MakePath(path.substr(0, last_slash));
    }

    if (recover_writes_) {
      output_path_ = path;
      write_error_ = 0;
      pending_output_.reset();
    }
    // In recovery mode the header is written through the same recoverable
    // sink as the body, even when the file limit is smaller than the header.
    const size_t initial_size =
        recover_writes_ ? 0 : sizeof(IndexFormat::MetaHeader);
    if (!file_.create(path.c_str(), initial_size)) {
      LOG_ERROR("Failed to create file %s, %s", path.c_str(),
                ailego::FileHelper::GetLastErrorString().c_str());
      return IndexError_CreateFile;
    }

    packer_open_ = true;
    auto write_data = [this](const void *buf, size_t size) {
      return write_bytes(buf, size, IndexError_WriteData);
    };
    if (!packer_.setup(write_data)) {
      LOG_ERROR("Failed to setup index package, %s",
                ailego::FileHelper::GetLastErrorString().c_str());
      return IndexError_WriteData;
    }
    return 0;
  }

  void abort() noexcept override {
    stab_.clear();
    file_.close();
    packer_.reset();
    packer_open_ = false;
  }

  //! Close file
  int close() override {
    if (!this->close_index()) {
      return IndexError_PackIndex;
    }
    return 0;
  }

  //! Append a segment meta into table
  int append(const std::string &id, size_t data_size, size_t padding_size,
             uint32_t crc) override {
    stab_.emplace_back(id, data_size, padding_size, crc);
    return 0;
  }

  //! Write data to the storage
  size_t write(const void *data, size_t len) override {
    return packer_.pack(
        [this](const void *buf, size_t size) {
          return write_bytes(buf, size, IndexError_WriteData);
        },
        data, len);
  }

  //! Retrieve magic number of index
  uint32_t magic() const override {
    return packer_.magic();
  }

  //! Retrieve size of index
  size_t size() const override {
    return pending_output_ ? pending_output_->size() : file_.size();
  }

  std::string scratch_directory() const override {
    std::string path;
    if (!file_.is_valid() ||
        !ailego::FileHelper::GetFilePath(file_.native_handle(), &path)) {
      return {};
    }
    return ailego::FileHelper::PathToUtf8(
        ailego::FileHelper::PathFromUtf8(path).parent_path());
  }

 protected:
  //! Close index file
  bool close_index() {
    if (packer_open_) {
      auto write_data = [this](const void *buf, size_t size) {
        return write_bytes(buf, size, IndexError_PackIndex);
      };

      if (!packer_.finish(write_data, stab_)) {
        LOG_ERROR("Failed to finish packing index package");
        return false;
      }
      stab_.clear();
      file_.close();
      packer_.reset();
      packer_open_ = false;
    }
    return true;
  }

 private:
  size_t write_bytes(const void *data, size_t size, int error) try {
    if (write_error_ != 0) {
      if (!pending_output_) return 0;
      pending_output_->append(data, size);
      return size;
    }

    const size_t written = file_.write(data, size);
    if (written == size || !recover_writes_) return written;

    // Retain the exact byte stream already supplied to the packer, including
    // the part accepted by this short write. The builder can finish serializing
    // before control returns to the caller and sources become mutable again.
    write_error_ = error;
    const auto end = file_.offset();
    if (end < 0) return written;
    auto pending = std::make_shared<PendingFileOutput>(
        recovery_destination_, static_cast<size_t>(end));
    std::array<char, 4096> buffer;
    for (ssize_t offset = 0; offset < end;) {
      const size_t count =
          std::min(buffer.size(), static_cast<size_t>(end - offset));
      if (file_.read(offset, buffer.data(), count) != count) return written;
      pending->append(buffer.data(), count);
      offset += count;
    }
    pending->append(static_cast<const char *>(data) + written, size - written);
    pending_output_ = std::move(pending);
    // The prefix has been transferred and the remaining bytes no longer need
    // the original file. Release its disk space before finishing the spill.
    remove_incomplete_file();
    return size;
  } catch (const std::bad_alloc &) {
    pending_output_.reset();
    return 0;
  }

  void remove_incomplete_file() noexcept {
    if (!file_.is_valid()) return;
    try {
      if (ailego::File::DeleteIfSame(output_path_, file_.identity())) {
        file_.close();
        return;
      }
    } catch (...) {
      // Keep the original handle when cleanup cannot complete.
    }
    if (pending_output_ && output_path_ == recovery_destination_) {
      pending_output_->retain_partial_file(std::move(file_));
    }
    file_.close();
  }

  bool packer_open_{false};
  bool recover_writes_{false};
  int write_error_{0};
  std::string output_path_;
  std::string recovery_destination_;
  std::shared_ptr<PendingFileOutput> pending_output_;
  std::vector<IndexPacker::SegmentMeta> stab_{};
  ailego::File file_{};
  IndexPacker packer_{};
};

INDEX_FACTORY_REGISTER_DUMPER(FileDumper);

}  // namespace core
}  // namespace zvec
