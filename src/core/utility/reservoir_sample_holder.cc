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
#include "reservoir_sample_holder.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <random>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "budgeted_input_policy.h"
#include "ordinal_access_holder.h"
#include "temporary_buffer_storage.h"

namespace zvec::core {
namespace {
class ReservoirHolder final
    : public IndexHolder,
      public OrdinalAccessHolder,
      public virtual BudgetedInputPolicy,
      public std::enable_shared_from_this<ReservoirHolder> {
 public:
  bool budget_workspace() const override {
    return budget_workspace_;
  }
  size_t count() const override {
    return count_;
  }
  size_t dimension() const override {
    return dim_;
  }
  size_t element_size() const override {
    return bytes_;
  }
  IndexMeta::DataType data_type() const override {
    return type_;
  }
  bool multipass() const override {
    return true;
  }

  class Cursor : public Iterator {
   public:
    explicit Cursor(
        std::shared_ptr<ReservoirHolder> holder,
        OrdinalAccessHolder::Reader::Pointer source_reader = nullptr)
        : holder_(std::move(holder)),
          source_reader_(std::move(source_reader)),
          row_((holder_->bytes_ + 7) / 8, uint64_t{0},
               ailego::ConditionalBudgetedAllocator<uint64_t>(
                   holder_->budget_workspace_)) {
      load();
    }
    const void *data() const override {
      return status_ == 0 ? row_.data() : nullptr;
    }
    uint64_t key() const override {
      return position_;
    }
    bool is_valid() const override {
      return position_ < holder_->count_ && status_ == 0;
    }
    int status() const override {
      return status_;
    }
    void next() override {
      ++position_;
      load();
    }

   private:
    void load() {
      if (position_ >= holder_->count_ || status_ != 0) return;
      if (source_reader_) {
        uint64_t ignored_key = 0;
        const void *src = nullptr;
        status_ = source_reader_->read(holder_->selected_ordinals_[position_],
                                       &ignored_key, &src);
        if (status_ == 0) {
          if (!src) {
            status_ = IndexError_ReadData;
          } else {
            std::memcpy(row_.data(), src, holder_->bytes_);
          }
        }
        return;
      }
      status_ = holder_->read_row(position_, row_.data());
    }
    std::shared_ptr<ReservoirHolder> holder_;
    OrdinalAccessHolder::Reader::Pointer source_reader_;
    ailego::ConditionalBudgetedVector<uint64_t> row_;
    size_t position_{0};
    int status_{0};
  };
  int create_sequential_iterator(IndexHolder::Iterator::Pointer *out) override
      try {
    if (!out) return IndexError_InvalidArgument;
    OrdinalAccessHolder::Reader::Pointer source_reader;
    if (ordinal_source_) {
      const int ret = ordinal_source_->create_ordinal_reader(&source_reader);
      if (ret != 0) return ret;
      if (!source_reader) return IndexError_Runtime;
    }
    *out =
        std::make_unique<Cursor>(shared_from_this(), std::move(source_reader));
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    return IndexError_Runtime;
  }

  Iterator::Pointer create_iterator() override try {
    Iterator::Pointer iter;
    return create_sequential_iterator(&iter) == 0 ? std::move(iter) : nullptr;
  } catch (const std::bad_alloc &) {
    return nullptr;
  }

  // The sample is already pageable and immutable. Expose ordinal reads so
  // multi-pass consumers can borrow it instead of spooling a second copy.
  int create_ordinal_reader(Reader::Pointer *out) override try {
    if (!out) return IndexError_InvalidArgument;
    OrdinalAccessHolder::Reader::Pointer source_reader;
    if (ordinal_source_) {
      const int ret = ordinal_source_->create_ordinal_reader(&source_reader);
      if (ret != 0) return ret;
      if (!source_reader) return IndexError_Runtime;
    }
    class SampleReader : public Reader {
     public:
      explicit SampleReader(std::shared_ptr<ReservoirHolder> holder,
                            OrdinalAccessHolder::Reader::Pointer source_reader)
          : holder_(std::move(holder)),
            source_reader_(std::move(source_reader)),
            row_(ailego::ConditionalBudgetedAllocator<uint64_t>(
                holder_->budget_workspace_)) {}
      int read(size_t ordinal, uint64_t *key, const void **data) override try {
        if (!key || !data) return IndexError_InvalidArgument;
        *data = nullptr;
        if (ordinal >= holder_->count_) return IndexError_OutOfRange;
        if (source_reader_) {
          uint64_t ignored_key = 0;
          const int ret = source_reader_->read(
              holder_->selected_ordinals_[ordinal], &ignored_key, data);
          if (ret != 0) return ret;
          if (!*data) return IndexError_ReadData;
          *key = ordinal;
          return 0;
        }
        row_.resize((holder_->bytes_ + 7) / 8);
        int ret = holder_->read_row(ordinal, row_.data());
        if (ret != 0) return ret;
        *key = ordinal;
        *data = row_.data();
        return 0;
      } catch (const std::bad_alloc &) {
        return IndexError_NoMemory;
      } catch (const std::exception &) {
        return IndexError_ReadData;
      }
      void reset() override {
        if (source_reader_) source_reader_->reset();
        ailego::ConditionalBudgetedVector<uint64_t>(row_.get_allocator())
            .swap(row_);
      }

     private:
      std::shared_ptr<ReservoirHolder> holder_;
      OrdinalAccessHolder::Reader::Pointer source_reader_;
      ailego::ConditionalBudgetedVector<uint64_t> row_;
    };
    *out = std::make_unique<SampleReader>(shared_from_this(),
                                          std::move(source_reader));
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    return IndexError_Runtime;
  }

  int init(const IndexHolder::Pointer &input, size_t limit,
           const std::string &scratch_prefix) {
    dim_ = input->dimension();
    type_ = input->data_type();
    bytes_ = input->element_size();
    const size_t expected = input->count();
    const size_t capacity = std::min(expected, limit);
    if (!capacity || !bytes_ ||
        capacity > std::numeric_limits<size_t>::max() / bytes_)
      return IndexError_InvalidArgument;
    budget_workspace_ = ailego::MemoryLimitPool::get_instance().capacity() != 0;

    // Probe ordinal capability before consuming the source so a fallback to
    // materialization never rereads a single-pass input.
    auto *ordinal_source = dynamic_cast<OrdinalAccessHolder *>(input.get());
    bool use_ordinal_view = false;
    if (ordinal_source != nullptr) {
      OrdinalAccessHolder::Reader::Pointer probe;
      const int probe_ret = ordinal_source->create_ordinal_reader(&probe);
      if (probe_ret == 0) {
        if (!probe) return IndexError_Runtime;
        use_ordinal_view = true;
      } else if (probe_ret != IndexError_NotImplemented) {
        return probe_ret;
      }
    }

    ailego::ConditionalBudgetedVector<size_t> ordinals{
        ailego::ConditionalBudgetedAllocator<size_t>(budget_workspace_)};
    if (use_ordinal_view) {
      if (capacity > std::numeric_limits<size_t>::max() / sizeof(size_t))
        return IndexError_InvalidArgument;
      ordinals.assign(capacity, 0);
    } else {
      const size_t total_bytes = capacity * bytes_;
      if (budget_workspace_) {
        int ret = TemporaryBufferStorage::CreateWithDefault(
            scratch_prefix, "zvec-build", total_bytes, &file_);
        if (ret != 0) return ret;
      } else {
        memory_.resize(total_bytes);
      }
    }

    IndexHolder::Iterator::Pointer iter;
    if (const int iter_ret = CreateHolderIterator(input.get(), &iter);
        iter_ret != 0) {
      return iter_ret;
    }
    std::mt19937 rng;
    size_t total = 0;
    for (; iter->is_valid(); iter->next(), ++total) {
      if (iter->status() != 0) return iter->status();
      if (total >= expected) return IndexError_InvalidLength;
      // Consume every row, even if not selected, so source errors cannot be
      // hidden by sampling and reusable iterator storage never escapes.
      const void *data = iter->data();
      if (iter->status() != 0) return iter->status();
      if (!data) return IndexError_ReadData;
      const size_t slot =
          total < capacity
              ? total
              : std::uniform_int_distribution<size_t>(0, total)(rng);
      if (slot < capacity) {
        if (use_ordinal_view) {
          ordinals[slot] = total;
        } else {
          const int ret = write_row(slot, data);
          if (ret != 0) return ret;
        }
      }
    }
    if (iter->status() != 0) return iter->status();
    if (expected != std::numeric_limits<size_t>::max() && total != expected)
      return IndexError_InvalidLength;
    count_ = std::min(total, capacity);
    if (!count_) return IndexError_InvalidLength;
    if (use_ordinal_view) {
      ordinals.resize(count_);
      selected_ordinals_.swap(ordinals);
      source_holder_ = input;
      ordinal_source_ = ordinal_source;
    }
    return 0;
  }

 private:
  int read_row(size_t ordinal, void *out) const {
    if (file_) return file_->read(ordinal * bytes_, out, bytes_);
    std::memcpy(out, memory_.data() + ordinal * bytes_, bytes_);
    return 0;
  }

  int write_row(size_t ordinal, const void *data) {
    if (file_) return file_->write(ordinal * bytes_, data, bytes_);
    std::memcpy(memory_.data() + ordinal * bytes_, data, bytes_);
    return 0;
  }

  bool budget_workspace_{false};
  IndexHolder::Pointer source_holder_;
  OrdinalAccessHolder *ordinal_source_{nullptr};
  ailego::ConditionalBudgetedVector<size_t> selected_ordinals_{
      ailego::ConditionalBudgetedAllocator<size_t>(false)};
  TemporaryBufferStorage::Pointer file_;
  ailego::ConditionalBudgetedVector<uint8_t> memory_{
      ailego::ConditionalBudgetedAllocator<uint8_t>(false)};
  size_t count_{0};
  size_t dim_{0};
  size_t bytes_{0};
  IndexMeta::DataType type_{};
};
}  // namespace

int CreateReservoirSampleHolder(const IndexHolder::Pointer &input, size_t limit,
                                const std::string &scratch_prefix,
                                IndexHolder::Pointer *out) try {
  if (!input || !out || !limit) return IndexError_InvalidArgument;
  auto candidate = std::make_shared<ReservoirHolder>();
  int ret = candidate->init(input, limit, scratch_prefix);
  if (ret == 0) *out = std::move(candidate);
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}
}  // namespace zvec::core
