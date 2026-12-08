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
#include <map>
#include <mutex>
#include <thread>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/container/params.h>
#include <zvec/core/framework/index_framework.h>
#include "utility/temporary_buffer_storage.h"
#include "ivf_params.h"
#include "ivf_utility.h"

namespace zvec {
namespace core {

/*! IVF Centroid Index
 */
class IVFCentroidIndex {
 public:
  typedef std::shared_ptr<IVFCentroidIndex> Pointer;

  //! Constructor
  IVFCentroidIndex() = default;

  //! Destructor
  ~IVFCentroidIndex() {
    IndexMemory *instance = IndexMemory::Instance();
    if (instance) {
      if (instance->has(path_)) {
        instance->remove(path_);
      }
    }
  }

  //! Initialize
  int init(const IndexMeta &meta, const ailego::Params &params);

  //! Set Quantizer for the index
  void set_quantizer(const std::string &quantizer_name,
                     ailego::Params &quantizer_params) {
    quantizer_class_ = quantizer_name;
    quantizer_params_ = quantizer_params;
  }

  //! Retrieve data address of the index
  const void *data() const {
    return data_;
  }

  //! Retrieve size of the index
  size_t size() const {
    return size_;
  }

  //! Create searcher context for centroid index
  IndexSearcher::Context::Pointer create_context() const {
    return searcher_ ? searcher_->create_context() : nullptr;
  }

  //! Similarity search
  int search(const void *query, const IndexQueryMeta &qmeta, size_t count,
             IndexSearcher::Context::Pointer &ctx);

  //! Search the nearest point, must be called in local thread pool
  int search_nearest_centroid(const void *query, size_t len,
                              IndexSearcher::Context::Pointer &context,
                              uint32_t *centroid);

  //! Transform Data and Search the nearest point, called while adding record
  int transform_and_search_nearest_centroid(
      const void *record, const IndexQueryMeta &rmeta,
      IndexSearcher::Context::Pointer &ctx, uint32_t *id) const;

  //! Build Centroid Index From Centroid List
  int build(const IndexCluster::CentroidList &centroid_list);

  int read_dump(size_t offset, void *out, size_t bytes) const;

  //! Load Centroid Index From container
  int load(const IndexStorage::Pointer &container, const ailego::Params params);

  //! Retrieve centroid count of the index
  size_t centroids_count() const {
    return centroids_count_;
  }

  //! Retrieve meta
  const IndexMeta &meta() const {
    return meta_;
  }

  //! Retrieve reformer of the index
  const IndexReformer::Pointer reformer() const {
    return reformer_;
  }

  static constexpr uint32_t kInvalidID = std::numeric_limits<uint32_t>::max();

 private:
  /*! Centroids IndexHolder
   */
  class CentroidsIndexHolder : public IndexHolder {
   public:
    class Iterator : public IndexHolder::Iterator {
     public:
      //! Index Holder Iterator Pointer
      typedef std::unique_ptr<Iterator> Pointer;

      //! Constructor
      Iterator(ailego::BudgetedVector<const IndexCluster::Centroid *> *features)
          : features_(features) {}

      //! Destructor
      ~Iterator() override = default;

      //! Retrieve pointer of data
      const void *data() const override {
        const auto &row = *(*features_)[id_];
        if (!row.feature_stored()) return row.feature();
        if (loaded_ != id_) {
          scratch_.resize(row.size());
          status_ = row.read_feature(scratch_.data(), scratch_.size());
          loaded_ = id_;
        }
        return status_ == 0 ? scratch_.data() : nullptr;
      }

      int status() const override {
        return status_;
      }

      //! Test if the iterator is valid
      bool is_valid() const override {
        return id_ < features_->size();
      }

      //! Retrieve primary key
      uint64_t key() const override {
        return id_;
      }

      //! Next iterator
      void next() override {
        ++id_;
      }

     private:
      //! Members
      ailego::BudgetedVector<const IndexCluster::Centroid *> *features_{
          nullptr};
      uint32_t id_{0};
      mutable size_t loaded_{static_cast<size_t>(-1)};
      mutable int status_{0};
      mutable ailego::BudgetedVector<uint8_t> scratch_;
    };

    //! Constructor
    CentroidsIndexHolder(const IndexMeta &meta,
                         const IndexCluster::CentroidList &centroid_list)
        : dimension_(meta.dimension()),
          element_size_(meta.element_size()),
          data_type_(meta.data_type()) {
      using CentroidList = IndexCluster::CentroidList;

      std::function<void(const CentroidList &)> get_leaf_features =
          [&](const CentroidList &cents) {
            if (cents.empty()) {
              return;
            }
            for (const auto &it : cents) {
              if (it.subitems().empty()) {
                features_.emplace_back(&it);
              } else {
                get_leaf_features(it.subitems());
              }
            }
          };

      get_leaf_features(centroid_list);
    }

    //! Retrieve count of elements in holder (-1 indicates unknown)
    size_t count() const override {
      return features_.size();
    }

    //! Retrieve dimension
    size_t dimension() const override {
      return dimension_;
    }

    //! Retrieve type information
    IndexMeta::DataType data_type() const override {
      return data_type_;
    }

    //! Retrieve element size in bytes
    size_t element_size() const override {
      return element_size_;
    }

    //! Retrieve if it can multi-pass
    bool multipass() const override {
      return true;
    }

    //! Create a new iterator
    IndexHolder::Iterator::Pointer create_iterator() override {
      return IndexHolder::Iterator::Pointer(
          new CentroidsIndexHolder::Iterator(&features_));
    }

   private:
    //! Members
    ailego::BudgetedVector<const IndexCluster::Centroid *> features_{};
    size_t dimension_{0};
    size_t element_size_{0};
    IndexMeta::DataType data_type_{IndexMeta::DataType::DT_UNDEFINED};
  };

  int build_index(IndexHolder::Pointer holder,
                  const IndexDumper::Pointer &dumper, bool paged);

  bool reserve_inline_dump(const IndexHolder &holder);

  //! Prepare trainer for clustering index
  IndexTrainer::Pointer prepare_trainer(
      const IndexCluster::CentroidList &centroid_list);

  //! Quantize the centroid vectors in holder
  IndexHolder::Pointer quantize_holder(const IndexHolder::Pointer &holder);


 private:
  //! Constants
  constexpr static const char *kDefaultBuilder = "FlatBuilder";
  constexpr static const char *kTempralPathPrefix = "IVF";

  //! Members
  IndexMeta meta_{};

  ailego::MemoryReservation dump_memory_;
  TemporaryBufferStorage::Pointer dump_file_;
  IndexSearcher::Pointer searcher_{};
  // Contexts belong to this index, not a process-long thread_local holding an
  // earlier index's page table after training/cleanup.
  std::mutex contexts_mutex_;
  std::map<std::thread::id, IndexSearcher::Context::Pointer,
           std::less<std::thread::id>,
           ailego::BudgetedAllocator<std::pair<
               const std::thread::id, IndexSearcher::Context::Pointer>>>
      contexts_;
  IndexReformer::Pointer reformer_{};
  std::string builder_class_{kDefaultBuilder};
  std::string searcher_class_{};
  std::string quantizer_class_{};

  std::string path_{};

  ailego::Params builder_params_{};
  ailego::Params searcher_params_{};
  ailego::Params quantizer_params_{};

  const void *data_{};
  size_t size_{};
  size_t centroids_count_{0};
  bool index_building_{false};
};

}  // namespace core
}  // namespace zvec
