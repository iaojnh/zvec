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

#include <algorithm>
#include <limits>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/interface/index.h>
#include "algorithm/flat/flat_streamer.h"
#include "query_memory.h"

namespace zvec::core_interface {

using ailego::AllocationBudget;

namespace {

bool RequiresSearchFallback(const BaseIndexQueryParam::Pointer &search_param) {
  return search_param->refiner_param || search_param->bf_pks ||
         search_param->is_linear;
}

void CopySearchResult(const SearchResult &result, size_t topk,
                      int64_t *output_ids, float *output_scores) {
  const size_t count = std::min(topk, result.doc_list_.size());
  for (size_t i = 0; i < count; ++i) {
    output_ids[i] = static_cast<int64_t>(result.doc_list_[i].key());
    if (output_scores) output_scores[i] = result.doc_list_[i].score();
  }
  std::fill(output_ids + count, output_ids + topk, int64_t{-1});
  if (output_scores) {
    std::fill(output_scores + count, output_scores + topk,
              std::numeric_limits<float>::quiet_NaN());
  }
}

}  // namespace

int Index::search_internal_ids(const VectorData &vector_data,
                               const BaseIndexQueryParam::Pointer &search_param,
                               int64_t *output_ids, float *output_scores) try {
  if (!output_ids || !search_param || search_param->topk == 0) {
    return core::IndexError_InvalidArgument;
  }
  if (!is_open_) {
    LOG_ERROR("Index is not open");
    return core::IndexError_Runtime;
  }
  if (is_sparse_ || (search_param->group_by_param &&
                     search_param->group_by_param->group_by)) {
    return core::IndexError_Unsupported;
  }

  const size_t topk = search_param->topk;
  if (search_param->refiner_param && !search_param->bf_pks &&
      !search_param->is_linear) {
    const int ret = _search_refine_internal_ids(vector_data, search_param,
                                                output_ids, output_scores);
    if (ret != core::IndexError_NotImplemented) return ret;
  }
  const auto budget = query_budget(search_param);
  const bool buffered = budget.buffers != AllocationBudget::kHeap;
  if (RequiresSearchFallback(search_param)) {
    thread_local SearchResult shared_result;
    // Fetched rows can own charged storage even after the index closes.
    SearchResult local_result;
    const bool keep_local =
        buffered || is_diskann() || search_param->fetch_vector;
    auto &result = keep_local ? local_result : shared_result;
    const int ret = search(vector_data, search_param, &result);
    if (ret != 0) return ret;
    CopySearchResult(result, topk, output_ids, output_scores);
    return 0;
  }

  if (!is_trained_) {
    const int status = train();
    if (status != 0) {
      LOG_ERROR("Failed to train index");
      return normalize_read_status(status);
    }
  }
  QueryContext acquired(*this);
  auto &context = acquired.get();
  if (acquired.status() != 0 || !context) return acquired.status();

  int ret = _prepare_for_search(vector_data, search_param, context);
  if (ret != 0) return ret;
  QueryReservation query_memory;
  std::string transformed;
  query_memory.reserve(transformed, transformed_query_size(), budget.buffers);
  const void *query = nullptr;
  core::IndexQueryMeta query_meta;
  ret = _prepare_dense_query(vector_data, &transformed, &query, &query_meta);
  if (ret != 0) return ret;

  thread_local std::vector<uint64_t> shared_keys;
  thread_local std::vector<float> shared_scores;
  QueryReservation keys_memory, scores_memory;
  std::vector<uint64_t> local_keys;
  std::vector<float> local_scores;
  const bool local = buffered || is_diskann();
  auto &keys = local ? local_keys : shared_keys;
  auto &score_buffer = local ? local_scores : shared_scores;
  auto *scores = output_scores ? &score_buffer : nullptr;
  keys_memory.reserve(keys, topk, budget.buffers);
  if (scores) scores_memory.reserve(*scores, topk, budget.buffers);
  ret = streamer_->search_candidates_impl(query, query_meta, keys, context,
                                          scores);
  if (ret == 0) {
    const size_t count = std::min(topk, keys.size());
    if (output_scores && scores->size() != keys.size()) {
      ret = core::IndexError_Runtime;
    } else if (output_scores) {
      ret = normalize_buffer_scores(vector_data, keys.data(), scores->data(),
                                    count, budget.scores);
    }
    if (ret == 0) {
      for (size_t i = 0; i < count; ++i) {
        output_ids[i] = static_cast<int64_t>(keys[i]);
        if (output_scores) output_scores[i] = (*scores)[i];
      }
      std::fill(output_ids + count, output_ids + topk, int64_t{-1});
      if (output_scores) {
        std::fill(output_scores + count, output_scores + topk,
                  std::numeric_limits<float>::quiet_NaN());
      }
    }
  }
  acquired.keep_on_success(ret);
  return ret;
} catch (const std::bad_alloc &) {
  if (!query_contexts_ &&
      query_budget(search_param).buffers == AllocationBudget::kHeap)
    throw;
  return core::IndexError_NoMemory;
}

int Index::_search_refine_internal_ids(
    const VectorData &vector_data,
    const BaseIndexQueryParam::Pointer &search_param, int64_t *output_ids,
    float *output_scores) {
  const auto &reference = search_param->refiner_param->reference_index;
  // Reject unsupported shapes before preparing a context or consuming a
  // filter: the ordinary search must still receive the original request.
  if (!reference || reference.get() == this || !reference->is_open_ ||
      reference->is_sparse_ ||
      reference->param_.index_type != IndexType::kFlat ||
      search_param->fetch_vector ||
      (search_param->filter && search_param->filter->is_valid())) {
    return core::IndexError_NotImplemented;
  }
  const auto &quantizer = reference->param_.quantizer_param;
  if ((reference->param_.metric_type != MetricType::kL2sq &&
       reference->param_.metric_type != MetricType::kInnerProduct) ||
      (quantizer && quantizer->type != QuantizerType::kNone &&
       quantizer->type != QuantizerType::kFP16)) {
    return core::IndexError_NotImplemented;
  }
  const auto *flat =
      dynamic_cast<const core::FlatStreamer<32> *>(reference->streamer_.get());
  if (!flat) return core::IndexError_NotImplemented;
  if (!is_trained_) {
    const int status = train();
    if (status != 0) {
      return normalize_read_status(status);
    }
  }
  if (!reference->is_trained_) {
    const int status = reference->train();
    if (status != 0) {
      return normalize_read_status(status);
    }
  }
  QueryContext acquired(*this);
  auto &context = acquired.get();
  if (acquired.status() != 0 || !context) return acquired.status();
  int ret = _prepare_for_search(vector_data, search_param, context);
  if (ret != 0) return ret;
  const int coarse_topk = _get_coarse_search_topk(search_param);
  if (coarse_topk < 0) return coarse_topk;
  // Call-local ownership prevents an idle query worker retaining charged
  // candidates or encodings after the index is closed. Keep mmap reuse.
  const auto budget = query_budget(search_param);
  const bool buffered = budget.buffers != AllocationBudget::kHeap;
  thread_local std::string shared_coarse;
  thread_local std::vector<uint64_t> shared_keys;
  QueryReservation coarse_memory, candidate_memory;
  std::string coarse;
  std::vector<uint64_t> local_keys;
  auto &keys = buffered ? local_keys : shared_keys;
  auto &coarse_query_storage = buffered ? coarse : shared_coarse;
  candidate_memory.reserve(keys, coarse_topk, budget.buffers);
  coarse_memory.reserve(coarse_query_storage, transformed_query_size(),
                        budget.buffers);
  context->set_topk(coarse_topk);
  context->set_fetch_vector(false);
  const void *query = nullptr;
  core::IndexQueryMeta query_meta;
  ret = _prepare_dense_query(vector_data, &coarse_query_storage, &query,
                             &query_meta);
  if (ret == 0) {
    ret =
        _execute_dense_search(query, query_meta, search_param, context, &keys);
  }
  if (ret != 0) return ret;
  const size_t topk = search_param->topk;
  int fast_status = core::IndexError_NotImplemented;
  {
    // Release the fast path's context and query storage before the fallback
    // acquires the same Flat slot and prepares its own query.
    QueryContext acquired_reference(*reference);
    auto &reference_context = acquired_reference.get();
    if (acquired_reference.status() != 0 || !reference_context)
      return acquired_reference.status();
    // Pooled Flat contexts may have served a different query/index. The
    // radius is applied to coarse candidates, not the reference metric.
    reference_context->set_fetch_vector(false);
    reference_context->reset_filter();
    reference_context->reset_threshold();
    _set_group_by_on_context(search_param, reference_context);
    thread_local std::string shared_reference;
    QueryReservation reference_memory;
    std::string refined;
    auto &reference_query_storage = buffered ? refined : shared_reference;
    reference_memory.reserve(reference_query_storage,
                             reference->transformed_query_size(),
                             budget.buffers);
    ret = reference->_prepare_dense_query(vector_data, &reference_query_storage,
                                          &query, &query_meta);
    if (ret != 0) return ret;
    auto run_fast = [&](int64_t *ids, float *scores) {
      fast_status = flat->search_by_p_keys_fast(query, keys, ids, scores, topk,
                                                query_meta, reference_context);
      if (fast_status != 0 || !scores) return fast_status;
      return reference->normalize_buffer_scores(vector_data, ids, scores, topk,
                                                budget.scores);
    };
    if (budget.scores != AllocationBudget::kHeap && output_scores &&
        reference->reformer_ && keys.size() >= topk) {
      // Normalize before publishing. A rejected normalization buffer must
      // not expose a mix of new IDs and stale scores to the caller.
      ailego::ConditionalBudgetedVector<int64_t> ids{
          ailego::ConditionalBudgetedAllocator<int64_t>(budget.scores)};
      ailego::ConditionalBudgetedVector<float> scores{
          ailego::ConditionalBudgetedAllocator<float>(budget.scores)};
      try {
        ids.resize(topk);
        scores.resize(topk);
      } catch (const std::bad_alloc &) {
        if (budget.scores != AllocationBudget::kProcess) throw;
        // The existing refiner fallback can publish its result directly.
      }
      if (ids.size() == topk && scores.size() == topk) {
        ret = run_fast(ids.data(), scores.data());
        if (ret == 0) {
          std::copy(ids.begin(), ids.end(), output_ids);
          std::copy(scores.begin(), scores.end(), output_scores);
        }
      }
    } else {
      ret = run_fast(output_ids, output_scores);
    }
    acquired_reference.keep_on_success(fast_status == 0 ? ret : fast_status);
  }
  if (fast_status == core::IndexError_NotImplemented) {
    // The coarse search has already completed. Reuse its candidates
    // with the ordinary refiner instead of repeating the entire search.
    std::vector<std::vector<uint64_t>> candidates(1);
    ResultReservation fallback_memory(budget.buffers);
    fallback_memory.reserve(topk);
    candidates[0].swap(keys);
    thread_local SearchResult shared_result;
    SearchResult local_result;
    auto &result = buffered ? local_result : shared_result;
    ret = reference->refine_dense_candidates(vector_data, search_param,
                                             candidates, &result,
                                             budget.buffers);
    candidates[0].swap(keys);
    if (ret == 0) {
      CopySearchResult(result, search_param->topk, output_ids, output_scores);
    }
  }
  acquired.keep_on_success(ret);
  return ret;
}

template <typename Id>
int Index::_normalize_buffer_scores(const VectorData &vector_data,
                                    const Id *output_ids, float *output_scores,
                                    size_t count, bool process_rss) {
  return normalize_buffer_scores(
      vector_data, output_ids, output_scores, count,
      process_rss ? AllocationBudget::kProcess : query_budget(nullptr).buffers);
}

// Preserve the two existing protected C++ entry points for derived indexes.
template int Index::_normalize_buffer_scores(const VectorData &,
                                             const int64_t *, float *, size_t,
                                             bool);
template int Index::_normalize_buffer_scores(const VectorData &,
                                             const uint64_t *, float *, size_t,
                                             bool);

template <typename Id>
int Index::normalize_buffer_scores(const VectorData &vector_data,
                                   const Id *output_ids, float *output_scores,
                                   size_t count, AllocationBudget budget) {
  if (!output_scores || count == 0) return 0;
  if (metric_ && metric_->support_normalize()) {
    for (size_t i = 0; i < count; ++i) {
      metric_->normalize(output_scores + i);
    }
  } else if (turbo_quantizer_ &&
             turbo_quantizer_->support_score_normalization()) {
    for (size_t i = 0; i < count; ++i) {
      turbo_quantizer_->normalize_score(output_scores + i);
    }
  }
  if (!reformer_) return 0;
  if (!std::holds_alternative<DenseVector>(vector_data.vector)) {
    return core::IndexError_Runtime;
  }
  QueryReservation normalization_memory;
  core::IndexDocumentList documents;
  normalization_memory.reserve(documents, count, budget);
  if (budget == AllocationBudget::kHeap) documents.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    documents.emplace_back(static_cast<uint64_t>(output_ids[i]),
                           output_scores[i]);
  }
  const auto &dense_vector = std::get<DenseVector>(vector_data.vector);
  const int ret =
      reformer_->normalize(dense_vector.data, input_vector_meta_, documents);
  if (ret != 0) return ret;
  for (size_t i = 0; i < count; ++i) {
    output_scores[i] = documents[i].score();
  }
  return 0;
}

}  // namespace zvec::core_interface
