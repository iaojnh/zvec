// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/core/framework/index_storage.h>

namespace zvec::core::test {

class GraphWriteFault final : public IndexStorage {
 public:
  GraphWriteFault(Pointer storage, std::string prefix, size_t write_count,
                  size_t write_size)
      : storage_(std::move(storage)),
        prefix_(std::move(prefix)),
        write_count_(write_count),
        write_size_(write_size) {}

  int init(const ailego::Params &params) override {
    return storage_->init(params);
  }
  int cleanup() override {
    return storage_->cleanup();
  }
  int open(const std::string &path, bool create) override {
    return storage_->open(path, create);
  }
  int flush() override {
    return storage_->flush();
  }
  int close() override {
    return storage_->close();
  }
  int append(const std::string &id, size_t bytes) override {
    return storage_->append(id, bytes);
  }
  void refresh(uint64_t checkpoint) override {
    storage_->refresh(checkpoint);
  }
  uint64_t check_point() const override {
    return storage_->check_point();
  }
  bool has(const std::string &id) const override {
    return storage_->has(id);
  }
  uint32_t magic() const override {
    return storage_->magic();
  }
  MemoryBlock::MemoryBlockType memory_block_type() const override {
    return storage_->memory_block_type();
  }
  std::shared_ptr<ailego::VecBufferPool> vec_buffer_pool() const override {
    return storage_->vec_buffer_pool();
  }
  Segment::Pointer get(const std::string &id, int level = -1) override {
    auto segment = storage_->get(id, level);
    if (segment && id.compare(0, prefix_.size(), prefix_) == 0)
      return std::make_shared<FaultSegment>(std::move(segment), *this);
    return segment;
  }

  bool supports_prepared_writes() const override {
    return prepared_writes;
  }

  bool prepared_writes{true};
  bool armed{false};
  int failure{IndexError_WriteData};
  size_t hits{0};

 private:
  class FaultSegment final : public Segment {
   public:
    FaultSegment(Pointer segment, GraphWriteFault &owner)
        : segment_(std::move(segment)), owner_(owner) {}
    size_t data_size() const override {
      return segment_->data_size();
    }
    uint32_t data_crc() const override {
      return segment_->data_crc();
    }
    size_t padding_size() const override {
      return segment_->padding_size();
    }
    size_t capacity() const override {
      return segment_->capacity();
    }
    size_t fetch(size_t offset, void *data, size_t bytes) const override {
      return segment_->fetch(offset, data, bytes);
    }
    size_t read(size_t offset, MemoryBlock &block, size_t bytes) override {
      return segment_->read(offset, block, bytes);
    }
    size_t write(size_t offset, const void *data, size_t bytes) override {
      return segment_->write(offset, data, bytes);
    }
    size_t resize(size_t size) override {
      return segment_->resize(size);
    }
    void update_data_crc(uint32_t crc) override {
      segment_->update_data_crc(crc);
    }
    Pointer clone() override {
      return std::make_shared<FaultSegment>(segment_->clone(), owner_);
    }
    int prepare_write_batch(const SegmentData *writes, size_t count,
                            std::unique_ptr<PreparedWrite> *out) override {
      if (!owner_.prepared_writes) {
        return Segment::prepare_write_batch(writes, count, out);
      }
      if (owner_.armed && count != 0 && count == owner_.write_count_ &&
          writes[0].length == owner_.write_size_) {
        ++owner_.hits;
        return owner_.failure;
      }
      return segment_->prepare_write_batch(writes, count, out);
    }

   private:
    Pointer segment_;
    GraphWriteFault &owner_;
  };

  Pointer storage_;
  std::string prefix_;
  size_t write_count_, write_size_;
};

}  // namespace zvec::core::test
