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

#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_context.h>

namespace zvec {
namespace core {

class FlatQueryContext : public IndexContext {
 public:
  //! Retrieve search result
  const IndexDocumentList &result() const override {
    return result(0);
  }

  //! Retrieve search result with index
  const IndexDocumentList &result(size_t index) const override {
    static const IndexDocumentList empty;
    return !results_pending_ && index < results_.size() ? results_[index]
                                                        : empty;
  }

  //! Retrieve result object for output
  IndexDocumentList *mutable_result(size_t idx) override {
    return !results_pending_ && idx < results_.size() ? &results_[idx]
                                                      : nullptr;
  }
  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result() const override {
    return group_result(0);
  }

  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result(size_t idx) const override {
    static const IndexGroupDocumentList empty;
    return !results_pending_ && idx < group_results_.size()
               ? group_results_[idx]
               : empty;
  }

  IndexGroupDocumentList *mutable_group_result() override {
    return mutable_group_result(0);
  }

  IndexGroupDocumentList *mutable_group_result(size_t idx) override {
    return !results_pending_ && idx < group_results_.size()
               ? &group_results_[idx]
               : nullptr;
  }

  // A filter or vector source can inspect the context during scoring.
  // Keep both result sets hidden until the entire batch is materialized.
  class ResultBatch {
   public:
    ResultBatch(FlatQueryContext &context, bool grouped)
        : context_(context), grouped_(grouped) {
      context_.results_pending_ = true;
    }
    ResultBatch(const ResultBatch &) = delete;
    ResultBatch &operator=(const ResultBatch &) = delete;
    ~ResultBatch() {
      if (!published_) {
        if (grouped_) {
          context_.clear_group_documents();
        } else {
          context_.clear_results();
        }
      }
      context_.finish_result_batch(grouped_, published_);
      context_.results_pending_ = false;
    }
    int publish() {
      published_ = true;
      return 0;
    }

   private:
    FlatQueryContext &context_;
    bool grouped_;
    bool published_{false};
  };

 protected:
  void reset_group_rows(size_t count) {
    group_results_.clear();
    group_results_.resize(count);
  }

  void clear_group_documents() {
    for (auto &result : group_results_) {
      IndexGroupDocumentList().swap(result);
    }
  }

  void clear_results() {
    for (auto &result : results_) {
      result.clear();
      if (result.capacity() > 4096) IndexDocumentList().swap(result);
    }
  }

  virtual void finish_result_batch(bool grouped, bool published) = 0;

  ailego::BudgetedVector<IndexDocumentList> results_{};
  ailego::BudgetedVector<IndexGroupDocumentList> group_results_{};

 private:
  bool results_pending_{false};
};

}  // namespace core
}  // namespace zvec
