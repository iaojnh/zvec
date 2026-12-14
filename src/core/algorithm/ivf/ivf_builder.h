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
#include <limits>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_builder.h>
#include <zvec/core/framework/index_meta.h>
#include "utility/ordinal_access_holder.h"
#include "utility/paged_record_sort.h"
#include "utility/stable_vector_holder.h"
#include "utility/temporary_buffer_storage.h"
#include "ivf_centroid_index.h"

namespace zvec {
namespace core {

/*! IVF Builder
 */
class IVFBuilder : public IndexBuilder, public DeferredDumpBuilder {
 public:
  //! Constructor
  IVFBuilder();

  //! Destructor
  ~IVFBuilder() override;

  //! Disable them
  IVFBuilder(const IVFBuilder &) = delete;
  IVFBuilder &operator=(const IVFBuilder &) = delete;

 public:
  //! Initialize the builder
  int init(const IndexMeta &meta, const ailego::Params &params) override;

  //! Initialize with an initialized Turbo quantizer for row-major postings.
  //! Meta describes raw input vectors, retained for centroid training and
  //! assignment. Meta (or quantizer->meta()) must carry the matching factory
  //! name and initialization params in its quantizer descriptor for reload.
  int init(const IndexMeta &meta, const ailego::Params &params,
           const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) override;

  //! Cleanup the builder
  int cleanup() override;

  //! Train the data
  int train(IndexThreads::Pointer threads,
            IndexHolder::Pointer holder) override;

  //! Train the data
  int train(const IndexTrainer::Pointer &trainer) override;

  //! Build the index
  int build(IndexThreads::Pointer threads,
            IndexHolder::Pointer holder) override;

  //! Dump index into file system
  int dump(const IndexDumper::Pointer &dumper) override;

  void release_deferred_dump_cache() override {
    source_reader_.reset();
  }

  //! Retrieve statistics
  const Stats &stats() const override {
    return stats_;
  }

  IVFCentroidIndex::Pointer centroid_index() const {
    return centroid_index_;
  }

 public:
  /*! Random Access Index Holder
   */
  class RandomAccessIndexHolder : public IndexHolder {
   public:
    //! Index Holder Iterator Pointer
    typedef std::shared_ptr<RandomAccessIndexHolder> Pointer;

    /*! Random Access Index Holder Iterator
     */
    class Iterator : public IndexHolder::Iterator {
     public:
      //! Index Holder Iterator Pointer
      typedef std::unique_ptr<Iterator> Pointer;

      //! Constructor
      Iterator(RandomAccessIndexHolder *owner) : holder_(owner) {}

      //! Destructor
      ~Iterator() override = default;

      //! Retrieve pointer of data
      const void *data() const override {
        const void *data = nullptr;
        if (status_ == 0) {
          status_ = holder_->read_element(id_, &buffer_, &data);
        }
        return data;
      }

      //! Test if the iterator is valid
      bool is_valid() const override {
        return status_ == 0 && id_ < holder_->count();
      }

      int status() const override {
        return status_;
      }

      //! Retrieve primary key
      uint64_t key() const override {
        uint64_t key = std::numeric_limits<uint64_t>::max();
        if (status_ == 0) status_ = holder_->read_key(id_, &key);
        return key;
      }

      //! Next iterator
      void next() override {
        ++id_;
      }

     private:
      //! Members
      RandomAccessIndexHolder *holder_{nullptr};
      uint32_t id_{0};
      mutable ailego::BudgetedString buffer_{};
      mutable int status_{0};
    };

    //! Constructor
    RandomAccessIndexHolder(const IndexMeta &meta,
                            std::shared_ptr<const void> lifetime = {},
                            bool budget_borrowed = false)
        : features_(std::make_shared<CompactIndexFeatures>(meta)),
          keys_(ailego::ConditionalBudgetedAllocator<uint64_t>(
              !lifetime || budget_borrowed)),
          vectors_(ailego::ConditionalBudgetedAllocator<const void *>(
              budget_borrowed)),
          lifetime_(std::move(lifetime)) {}

    //! Retrieve count of elements in holder (-1 indicates unknown)
    size_t count() const override {
      return count_;
    }

    //! Retrieve dimension
    size_t dimension() const override {
      return features_->dimension();
    }

    //! Retrieve type information
    IndexMeta::DataType data_type() const override {
      return features_->data_type();
    }

    //! Retrieve element size in bytes
    size_t element_size() const override {
      return features_->element_size();
    }

    //! Retrieve if it can multi-pass
    bool multipass() const override {
      return true;
    }

    //! Create a new iterator
    IndexHolder::Iterator::Pointer create_iterator() override {
      return IndexHolder::Iterator::Pointer(
          new RandomAccessIndexHolder::Iterator(this));
    }

    int reserve(size_t elems) {
      if (!storage_) {
        if (lifetime_)
          vectors_.reserve(elems);
        else
          features_->reserve(elems);
        keys_.reserve(elems);
      }
      return 0;
    }

    int enable_buffered_storage(const std::string &prefix, size_t elems) {
      if (count_ != 0 || element_size() == 0 ||
          element_size() >
              std::numeric_limits<size_t>::max() - sizeof(uint64_t) ||
          elems > std::numeric_limits<size_t>::max() /
                      (element_size() + sizeof(uint64_t))) {
        return IndexError_InvalidArgument;
      }
      const int ret = TemporaryBufferStorage::Create(
          prefix, elems * (element_size() + sizeof(uint64_t)), &storage_);
      if (ret == 0) {
        capacity_ = elems;
        key_offset_ = elems * element_size();
      }
      return ret;
    }

    //! Append an element into holder
    int emplace(uint64_t pkey, const void *vec) {
      if (!vec) return IndexError_InvalidArgument;
      if (storage_) {
        if (count_ >= capacity_) return IndexError_OutOfRange;
        int ret = storage_->write(count_ * element_size(), vec, element_size());
        if (ret == 0)
          ret = storage_->write(key_offset_ + count_ * sizeof(pkey), &pkey,
                                sizeof(pkey));
        if (ret != 0) return ret;
      } else {
        try {
          keys_.emplace_back(pkey);
          try {
            if (lifetime_)
              vectors_.emplace_back(vec);
            else
              features_->emplace(vec);
          } catch (...) {
            keys_.pop_back();
            throw;
          }
        } catch (const std::bad_alloc &) {
          return IndexError_NoMemory;
        }
      }
      ++count_;
      return 0;
    }

    int read_element(size_t id, ailego::BudgetedString *buffer,
                     const void **data) const {
      *data = nullptr;
      if (id >= count()) return IndexError_OutOfRange;
      if (storage_) {
        buffer->resize(element_size());
        int ret =
            storage_->read(id * element_size(), buffer->data(), element_size());
        if (ret != 0) return ret;
        *data = buffer->data();
      } else {
        *data = lifetime_ ? vectors_[id] : features_->element(id);
      }
      return 0;
    }

    const void *element(size_t id) const {
      return lifetime_ ? vectors_.at(id) : features_->element(id);
    }
    bool borrowed() const {
      return lifetime_ != nullptr;
    }

    int flush() {
      return storage_ ? storage_->flush() : 0;
    }

    //! Retrieve key via local id
    int read_key(size_t id, uint64_t *key) const {
      if (!key || id >= count_) return IndexError_OutOfRange;
      if (storage_)
        return storage_->read(key_offset_ + id * sizeof(*key), key,
                              sizeof(*key));
      *key = keys_[id];
      return 0;
    }

    uint64_t key(size_t id) const {
      uint64_t result = std::numeric_limits<uint64_t>::max();
      (void)read_key(id, &result);
      return result;
    }

    size_t resident_key_capacity() const {
      return keys_.capacity();
    }

   public:
    //! Disable them
    RandomAccessIndexHolder() = delete;

   private:
    //! Members
    CompactIndexFeatures::Pointer features_{};
    ailego::ConditionalBudgetedVector<uint64_t> keys_{};
    std::shared_ptr<TemporaryBufferStorage> storage_{};
    size_t count_{0}, capacity_{0}, key_offset_{0};
    ailego::ConditionalBudgetedVector<const void *> vectors_;
    std::shared_ptr<const void> lifetime_;
  };

 private:
  //! Check MajorOrder in meta, and update the major order if needed
  int check_and_update_major_order(IndexMeta &meta);

  //! Parse params
  int parse_centroids_num(const ailego::Params &params);
  int parse_clustering_params(const ailego::Params &params);
  int parse_general_params(const ailego::Params &params);

  //! Prepare params for trainer
  int prepare_trainer_params(ailego::Params &params);

  //! Build the index
  int build_label_index(IndexThreads *threads,
                        const IndexHolder::Pointer &holder);

  //! Dump the index to dumper
  int dump_index(const IndexDumper::Pointer &dumper);

  //! Read one original vector; the returned data is consumed before next read.
  int read_vector(size_t id, uint64_t *key, const void **data);
  int validate_borrowed_source(bool check_layout = true) const;
  size_t label_count(size_t centroid) const;
  int read_label(size_t centroid, size_t index, uint32_t *id) const;
  IndexHolder::Pointer label_holder(size_t centroid) const;

  //! Prepare the quantizer for inverted index
  int prepare_quantizer(IndexThreads *threads);

  //! Quantize the centrods list
  int quantize_centroids();

  //! Create converter and init with params
  static IndexConverter::Pointer CreateAndInitConverter(
      const IndexMeta &meta, const std::string &name,
      const ailego::Params &params) {
    auto converter = IndexFactory::CreateConverter(name);
    if (!converter) {
      LOG_ERROR("Failed to create converter %s", name.c_str());
      return IndexConverter::Pointer();
    }
    int ret = converter->init(meta, params);
    if (ret != 0) {
      LOG_ERROR("Failed to initialize converter %s for %s", name.c_str(),
                IndexError::What(ret));
      return IndexConverter::Pointer();
    }
    return converter;
  }

  void record_error(int status) {
    int expected = 0;
    err_code_.compare_exchange_strong(expected, status);
  }
  void label(const char *vectors, size_t element_size, uint32_t first_id,
             size_t count) try {
    IndexSearcher::Context::Pointer context;
    for (size_t i = 0; i < count; ++i) {
      if (err_code_.load() != 0) return;
      const uint32_t id = first_id + static_cast<uint32_t>(i);
      uint32_t centroid_idx = IVFCentroidIndex::kInvalidID;
      const int label_ret = centroid_index_->search_nearest_centroid(
          vectors + i * element_size, element_size, context, &centroid_idx);
      if (label_ret != 0) {
        LOG_ERROR("Failed to search nearest centroid in CentroidIndex");
        record_error(label_ret);
        return;
      }
      ailego_assert_with(centroid_idx < labels_.size(), "Index Overflow");
      if (paged_labels_) {
        KeyOrderRecord record{centroid_idx, id, 0};
        int ret = label_records_.write(size_t{id} * sizeof(record), &record,
                                       sizeof(record));
        if (ret != 0) {
          record_error(ret);
          return;
        }
        continue;
      }
      std::lock_guard<std::mutex> lock(mutex_);
      labels_[centroid_idx].emplace_back(id);
    }
  } catch (const std::bad_alloc &) {
    record_error(IndexError_NoMemory);
  }


 private:
  //! Constants
  static constexpr size_t kLabelMemoryBudget = 4u * 1024u * 1024u;
  static constexpr size_t kBatchSize = 10u;
  static constexpr size_t kDefaultBlockCount = 32u;

  enum BuilderState { INIT = 0, INITED = 1, TRAINED = 2, BUILT = 3 };

  //! Members
  BuilderState state_{INIT};
  Stats stats_{};
  ailego::Params params_{};
  IndexMeta meta_{};

  std::vector<uint32_t> centroid_num_vec_{};
  std::string cluster_class_{};
  std::string converter_class_{};
  std::vector<ailego::Params> cluster_params_{};

  ailego::BudgetedVector<ailego::BudgetedVector<uint32_t>> labels_{};
  bool paged_labels_{false};
  PagedBuildBuffer label_records_;
  ailego::BudgetedVector<size_t> label_offsets_;
  std::mutex mutex_{};
  IVFCentroidIndex::Pointer centroid_index_{};
  IVFCentroidIndex::Pointer searcher_centroid_index_{};
  RandomAccessIndexHolder::Pointer holder_{};
  // Keep the immutable source alive through dump, including repeated dumps.
  // The reader owns only a key map and at most one provider, never all vectors.
  IndexHolder::Pointer source_holder_{};
  // Keep borrowed stable-mmap sources alive and validate their open sessions
  // before deferred dump reads dereference borrowed pointers.
  IndexHolder::Pointer stable_source_holder_{};
  OrdinalAccessHolder::Reader::Pointer source_reader_{};
  ailego::BudgetedString read_buffer_{};
  IndexMeta converted_meta_{};
  IndexConverter::Pointer converter_{};
  IndexMeta quantized_meta_{};
  ailego::BudgetedVector<IndexConverter::Pointer> quantizers_{};
  std::shared_ptr<zvec::turbo::Quantizer> turbo_quantizer_{};

  std::atomic<int> err_code_{0};

  uint32_t thread_count_{0};
  uint32_t sample_count_{0};
  float sample_ratio_{0.0};
  uint32_t block_vector_count_{kDefaultBlockCount};
  bool cluster_auto_tuning_{false};
  bool store_original_features_{false};
  bool quantize_by_centroid_{false};
};

}  // namespace core
}  // namespace zvec
