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
#include "combined_vector_column_indexer.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/container/lazy_map.h>

namespace zvec {

namespace {

bool IsBetterScore(MetricType metric_type, float lhs, float rhs) {
  switch (metric_type) {
    case MetricType::IP:
      return lhs > rhs;
    case MetricType::L2:
    case MetricType::COSINE:
    default:
      return lhs < rhs;
  }
}

bool HasRevertedValues(const std::vector<std::string> &values) {
  return std::any_of(values.begin(), values.end(),
                     [](const auto &value) { return !value.empty(); });
}

bool HasRevertedValues(const std::vector<std::vector<std::string>> &values) {
  return std::any_of(values.begin(), values.end(), [](const auto &group) {
    return HasRevertedValues(group);
  });
}


struct ResultDoc {
  core::IndexDocument doc;
  // Keep fetched/reverted payloads attached to the doc while sorting and
  // truncating, so parallel result vectors cannot drift out of sync.
  std::string reverted_vector;
  std::string reverted_sparse_values;
};

using ResultDocs = std::vector<ResultDoc, ailego::BudgetedAllocator<ResultDoc>>;

size_t PayloadBytes(const ResultDoc &doc) {
  return (doc.reverted_vector.empty() ? 0
                                      : doc.reverted_vector.capacity() + 1) +
         (doc.reverted_sparse_values.empty()
              ? 0
              : doc.reverted_sparse_values.capacity() + 1);
}

bool BetterDocument(MetricType metric, const core::IndexDocument &a,
                    const core::IndexDocument &b) {
  if (a.score() == b.score()) return a.key() < b.key();
  return IsBetterScore(metric, a.score(), b.score());
}

void TrimDocs(ResultDocs &docs, MetricType metric, size_t topk,
              size_t *payload_bytes) {
  const auto better = [metric](const ResultDoc &a, const ResultDoc &b) {
    return BetterDocument(metric, a.doc, b.doc);
  };
  const size_t keep = std::min(topk, docs.size());
  std::partial_sort(docs.begin(), docs.begin() + keep, docs.end(), better);
  for (size_t i = keep; i < docs.size(); ++i)
    *payload_bytes -= PayloadBytes(docs[i]);
  docs.resize(keep);
}

class VectorResultAccumulator {
 public:
  // Collect plain topk results from each block after translating block-local
  // doc IDs back to segment-level IDs.
  void add_block(uint32_t block_offset, VectorIndexResults *results,
                 MetricType metric, uint32_t topk) {
    reverted_memory_.absorb(results->take_reverted_memory());
    auto &docs = results->docs();
    auto &reverted_vectors = results->reverted_vector_list();
    auto &reverted_sparse_values = results->reverted_sparse_values_list();
    docs_.reserve(docs_.size() + docs.size());

    for (size_t i = 0; i < docs.size(); ++i) {
      auto doc = std::move(docs[i]);
      doc.set_key(block_offset + doc.key());

      ResultDoc result_doc{std::move(doc), {}, {}};
      if (i < reverted_vectors.size()) {
        result_doc.reverted_vector = std::move(reverted_vectors[i]);
      }
      if (i < reverted_sparse_values.size()) {
        result_doc.reverted_sparse_values =
            std::move(reverted_sparse_values[i]);
      }
      payload_bytes_ += PayloadBytes(result_doc);
      docs_.emplace_back(std::move(result_doc));
    }
    TrimDocs(docs_, metric, topk, &payload_bytes_);
    std::vector<std::string>().swap(reverted_vectors);
    std::vector<std::string>().swap(reverted_sparse_values);
    reverted_memory_.retain_at_most(payload_bytes_);
  }

  IndexResults::Ptr finish(bool is_sparse, MetricType metric_type,
                           uint32_t topk) {
    // Finish turns accumulated block docs into the public result format:
    // rank all docs globally, keep topk, then split ResultDoc back into the
    // doc list and optional reverted payload lists expected by
    // VectorIndexResults.
    TrimDocs(docs_, metric_type, topk, &payload_bytes_);

    reverted_memory_.add_array(docs_.size(), 2 * sizeof(std::string));
    core::IndexDocumentList doc_list;
    std::vector<std::string> reverted_vector_list;
    std::vector<std::string> reverted_sparse_values_list;
    doc_list.reserve(docs_.size());
    reverted_vector_list.reserve(docs_.size());
    reverted_sparse_values_list.reserve(docs_.size());

    for (auto &doc : docs_) {
      doc_list.emplace_back(std::move(doc.doc));
      reverted_vector_list.emplace_back(std::move(doc.reverted_vector));
      reverted_sparse_values_list.emplace_back(
          std::move(doc.reverted_sparse_values));
    }
    if (!HasRevertedValues(reverted_vector_list)) {
      reverted_vector_list.clear();
    }
    if (!HasRevertedValues(reverted_sparse_values_list)) {
      reverted_sparse_values_list.clear();
    }

    ResultDocs().swap(docs_);
    return std::make_unique<VectorIndexResults>(
        is_sparse, std::move(doc_list), std::move(reverted_vector_list),
        std::move(reverted_sparse_values_list), std::move(reverted_memory_));
  }

 private:
  ailego::MemoryReservation reverted_memory_;
  ResultDocs docs_;
  size_t payload_bytes_{0};
};

class GroupResultAccumulator {
 private:
  struct GroupResult {
    const std::string *group_id;
    ResultDocs docs;
  };

 public:
  // Merge same-named groups across blocks. The per-doc payload stays inside
  // ResultDoc until the final GroupVectorIndexResults is materialized.
  void add_block(uint32_t block_offset, GroupVectorIndexResults *results,
                 MetricType metric, uint32_t group_topk) {
    reverted_memory_.absorb(results->take_reverted_memory());
    auto &groups = results->groups();
    auto &reverted_vectors = results->reverted_vector_list();
    auto &reverted_sparse_values = results->reverted_sparse_values_list();

    for (size_t group_idx = 0; group_idx < groups.size(); ++group_idx) {
      auto &group = groups[group_idx];
      auto *docs = group.mutable_docs();
      auto found = docs_by_group_.find(group.group_id());
      if (found == docs_by_group_.end()) {
        group_keys_memory_.add_array(group.group_id().size() + 1, 2);
        found = docs_by_group_.try_emplace(group.group_id()).first;
      }
      auto &merged_docs = found->second;
      merged_docs.reserve(merged_docs.size() + docs->size());

      for (size_t doc_idx = 0; doc_idx < docs->size(); ++doc_idx) {
        auto doc = std::move((*docs)[doc_idx]);
        doc.set_key(block_offset + doc.key());

        ResultDoc result_doc{std::move(doc), {}, {}};
        if (group_idx < reverted_vectors.size() &&
            doc_idx < reverted_vectors[group_idx].size()) {
          result_doc.reverted_vector =
              std::move(reverted_vectors[group_idx][doc_idx]);
        }
        if (group_idx < reverted_sparse_values.size() &&
            doc_idx < reverted_sparse_values[group_idx].size()) {
          result_doc.reverted_sparse_values =
              std::move(reverted_sparse_values[group_idx][doc_idx]);
        }
        payload_bytes_ += PayloadBytes(result_doc);
        merged_docs.emplace_back(std::move(result_doc));
      }
      // Keep each group's earlier candidates: a group can re-enter the final
      // group_count after a better result arrives in a later block.
      if (group_topk)
        TrimDocs(merged_docs, metric, group_topk, &payload_bytes_);
    }
    std::vector<std::vector<std::string>>().swap(reverted_vectors);
    std::vector<std::vector<std::string>>().swap(reverted_sparse_values);
    reverted_memory_.retain_at_most(payload_bytes_);
  }

  bool empty() const {
    return docs_by_group_.empty();
  }

  IndexResults::Ptr finish(MetricType metric_type, uint32_t group_topk,
                           uint32_t group_count) {
    // Finish first ranks docs inside each merged group and trims group_topk.
    // It then ranks groups by their best remaining doc, trims group_count, and
    // finally expands ResultDoc back into GroupVectorIndexResults payloads.
    std::vector<GroupResult, ailego::BudgetedAllocator<GroupResult>> groups;
    groups.reserve(docs_by_group_.size());

    for (auto &[group_id, docs] : docs_by_group_) {
      if (docs.empty()) {
        continue;
      }
      TrimDocs(docs, metric_type, group_topk ? group_topk : docs.size(),
               &payload_bytes_);
      groups.emplace_back(GroupResult{&group_id, std::move(docs)});
    }

    std::sort(groups.begin(), groups.end(),
              [metric_type](const GroupResult &lhs, const GroupResult &rhs) {
                if (lhs.docs.empty() || rhs.docs.empty()) {
                  return !lhs.docs.empty() && rhs.docs.empty();
                }
                const float lhs_score = lhs.docs[0].doc.score();
                const float rhs_score = rhs.docs[0].doc.score();
                if (lhs_score == rhs_score) {
                  return *lhs.group_id < *rhs.group_id;
                }
                return IsBetterScore(metric_type, lhs_score, rhs_score);
              });
    if (group_count > 0 && groups.size() > group_count) {
      groups.resize(group_count);
    }

    size_t retained_payload = 0;
    for (const auto &group : groups)
      for (const auto &doc : group.docs) retained_payload += PayloadBytes(doc);
    reverted_memory_.retain_at_most(retained_payload);

    reverted_memory_.add_array(groups.size(),
                               2 * sizeof(std::vector<std::string>));
    for (const auto &group : groups) {
      reverted_memory_.add_array(group.docs.size(), 2 * sizeof(std::string));
      reverted_memory_.add_array(group.group_id->size() + 1, 2);
    }
    core::IndexGroupDocumentList group_list;
    std::vector<std::vector<std::string>> reverted_vector_list;
    std::vector<std::vector<std::string>> reverted_sparse_values_list;
    group_list.reserve(groups.size());
    reverted_vector_list.reserve(groups.size());
    reverted_sparse_values_list.reserve(groups.size());

    for (auto &group : groups) {
      core::GroupIndexDocument group_doc;
      group_doc.set_group_id(*group.group_id);
      auto *docs = group_doc.mutable_docs();
      docs->reserve(group.docs.size());

      std::vector<std::string> group_reverted_vectors;
      std::vector<std::string> group_reverted_sparse_values;
      group_reverted_vectors.reserve(group.docs.size());
      group_reverted_sparse_values.reserve(group.docs.size());
      for (auto &doc : group.docs) {
        docs->emplace_back(std::move(doc.doc));
        group_reverted_vectors.emplace_back(std::move(doc.reverted_vector));
        group_reverted_sparse_values.emplace_back(
            std::move(doc.reverted_sparse_values));
      }

      group_list.emplace_back(std::move(group_doc));
      reverted_vector_list.emplace_back(std::move(group_reverted_vectors));
      reverted_sparse_values_list.emplace_back(
          std::move(group_reverted_sparse_values));
    }

    if (!HasRevertedValues(reverted_vector_list)) {
      reverted_vector_list.clear();
    }
    if (!HasRevertedValues(reverted_sparse_values_list)) {
      reverted_sparse_values_list.clear();
    }

    decltype(groups)().swap(groups);
    docs_by_group_.clear();
    return std::make_unique<GroupVectorIndexResults>(
        std::move(group_list), std::move(reverted_vector_list),
        std::move(reverted_sparse_values_list), std::move(reverted_memory_));
  }

 private:
  ailego::MemoryReservation reverted_memory_;
  ailego::MemoryReservation group_keys_memory_;
  ailego::LazyMap<std::unordered_map<
      std::string, ResultDocs, std::hash<std::string>,
      std::equal_to<std::string>,
      ailego::BudgetedAllocator<std::pair<const std::string, ResultDocs>>>>
      docs_by_group_;
  size_t payload_bytes_{0};
};

}  // namespace

CombinedVectorColumnIndexer::CombinedVectorColumnIndexer(
    const std::vector<VectorColumnIndexer::Ptr> &indexers,
    const std::vector<VectorColumnIndexer::Ptr> &normal_indexers,
    const FieldSchema &field_schema, const SegmentMeta &segment_meta,
    std::vector<BlockMeta> blocks, MetricType metric_type, bool is_quantized)
    : field_schema_(field_schema),
      indexers_(std::move(indexers)),
      normal_indexers_(std::move(normal_indexers)),
      blocks_(std::move(blocks)),
      metric_type_(metric_type),
      is_quantized_(is_quantized) {
  if (segment_meta.has_writing_forward_block()) {
    if (is_quantized_) {
      BlockMeta quant_block = segment_meta.writing_forward_block().value();
      quant_block.set_type(BlockType::VECTOR_INDEX_QUANTIZE);
      blocks_.push_back(std::move(quant_block));
    } else {
      BlockMeta block = segment_meta.writing_forward_block().value();
      block.set_type(BlockType::VECTOR_INDEX);
      blocks_.push_back(std::move(block));
    }
  }

  int block_offset = 0;
  for (size_t i = 0; i < indexers_.size(); ++i) {
    auto &block_meta = blocks_[i];
    block_offsets_.push_back(block_offset);
    block_offset += block_meta.doc_count_;
  }

  min_doc_id_ = segment_meta.min_doc_id();
}

Result<IndexResults::Ptr> CombinedVectorColumnIndexer::search(
    const vector_column_params::VectorData &vector_data,
    const vector_column_params::QueryParams &query_params) try {
  // Search runs each block with block-local query params, then folds those
  // partial results into one segment-level result. The accumulators keep doc
  // IDs and fetched/reverted payloads aligned, pruning after each block.
  VectorResultAccumulator vector_results;
  GroupResultAccumulator group_results;

  if (query_params.bf_pks.size() > 1)
    return tl::make_unexpected(Status::InvalidArgument("Multiple key lists"));
  const auto *keys = query_params.bf_pks_view;
  if (!keys && !query_params.bf_pks.empty()) keys = &query_params.bf_pks[0];

  auto q_params = query_params.query_params;
  for (size_t i = 0; i < indexers_.size(); ++i) {
    // Translate just this block. No all-block copy and no copies at either
    // subsequent synchronous handoff. Preserve the caller's key order.
    ailego::MemoryReservation keys_memory;
    std::vector<uint64_t> block_keys;
    const std::vector<uint64_t> *block_keys_view = nullptr;
    if (keys) {
      const uint64_t begin = block_offsets_[i];
      const uint64_t end = begin + blocks_[i].doc_count_;
      const auto belongs = [begin, end](uint64_t key) {
        return key >= begin && key < end;
      };
      const size_t n = std::count_if(keys->begin(), keys->end(), belongs);
      if (!n) continue;
      if (begin == 0 && n == keys->size()) {
        // No filtering or ID translation is needed. The caller keeps this
        // already-budgeted list alive through the synchronous block search.
        block_keys_view = keys;
      } else {
        keys_memory.add_array(n, sizeof(uint64_t));
        block_keys.reserve(n);
        for (uint64_t key : *keys)
          if (belongs(key)) block_keys.push_back(key - begin);
        block_keys_view = &block_keys;
      }
    }
    zvec::Result<zvec::IndexResults::Ptr> result{nullptr};
    float scale_factor{};
    bool need_refine{false};
    if (q_params && q_params->is_using_refiner()) {
      if (normal_indexers_.size() != indexers_.size()) {
        return tl::make_unexpected(Status::InvalidArgument(
            "normal indexers size[", normal_indexers_.size(),
            "] not match indexers size[", indexers_.size(), "]"));
      }
      scale_factor = q_params->scale_factor();
      need_refine = true;
    }

    // Rewrite segment-level query state to the current block: filters and
    // group_by callbacks see segment IDs, while the underlying block indexer
    // searches with block-local doc IDs.
    const IndexFilter *filter{nullptr};
    auto per_block_filter =
        BlockOffsetFilter{query_params.filter, block_offsets_[i]};
    if (query_params.filter) {
      if (block_offsets_[i] > 0) {
        filter = &per_block_filter;
      } else {
        filter = query_params.filter;
      }
    }

    std::unique_ptr<vector_column_params::GroupByParams> group_by;
    if (query_params.group_by) {
      auto group_by_func = query_params.group_by->group_by;
      auto block_offset = block_offsets_[i];
      group_by = std::make_unique<vector_column_params::GroupByParams>(
          query_params.group_by->group_topk, query_params.group_by->group_count,
          [group_by_func = std::move(group_by_func),
           block_offset](uint64_t block_doc_id) {
            return group_by_func(block_doc_id + block_offset);
          });
    }

    vector_column_params::QueryParams modified_query_params{
        query_params.data_type,
        query_params.dimension,
        query_params.topk,
        filter,
        query_params.fetch_vector,
        query_params.query_params,
        std::move(group_by),
        {},
        need_refine ? std::shared_ptr<vector_column_params::RefinerParam>(
                          new vector_column_params::RefinerParam{
                              scale_factor, normal_indexers_[i]})
                    : nullptr,
        query_params.extra_params};

    if (keys) modified_query_params.bf_pks_view = block_keys_view;

    result = indexers_[i]->search(vector_data, modified_query_params);
    if (!result) {
      return tl::make_unexpected(result.error());
    }

    auto index_results = result.value();

    GroupVectorIndexResults *group_index_results =
        dynamic_cast<GroupVectorIndexResults *>(index_results.get());
    if (group_index_results != nullptr) {
      group_results.add_block(
          block_offsets_[i], group_index_results, metric_type_,
          query_params.group_by ? query_params.group_by->group_topk : 0);
      continue;
    }

    VectorIndexResults *vector_index_results =
        dynamic_cast<VectorIndexResults *>(index_results.get());
    if (vector_index_results != nullptr) {
      if (indexers_.size() == 1 &&
          vector_index_results->reverted_vector_list().empty() &&
          vector_index_results->reverted_sparse_values_list().empty()) {
        // The sole block starts at segment row zero. Its owned documents can
        // be ranked in place when there are no parallel payloads to reorder.
        auto &docs = vector_index_results->docs();
        const auto keep = std::min<size_t>(query_params.topk, docs.size());
        std::partial_sort(docs.begin(), docs.begin() + keep, docs.end(),
                          [this](const auto &a, const auto &b) {
                            return BetterDocument(metric_type_, a, b);
                          });
        docs.resize(keep);
        return index_results;
      }
      vector_results.add_block(block_offsets_[i], vector_index_results,
                               metric_type_, query_params.topk);
    }
  }

  if (!group_results.empty()) {
    const uint32_t group_topk =
        query_params.group_by ? query_params.group_by->group_topk : 0;
    const uint32_t group_count =
        query_params.group_by ? query_params.group_by->group_count : 0;
    return group_results.finish(metric_type_, group_topk, group_count);
  }
  return vector_results.finish(field_schema_.is_sparse_vector(), metric_type_,
                               query_params.topk);
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Vector result workspace exceeds budget"));
}

void CombinedVectorColumnIndexer::sort_query_results(MetricType metric_type,
                                                     int64_t *ids,
                                                     float *scores,
                                                     size_t size) {
  size_t count = 0;
  bool needs_sort = false;
  for (; count < size && ids[count] != -1; ++count) {
    if (count > 0 &&
        !IsBetterScore(metric_type, scores[count - 1], scores[count])) {
      needs_sort = true;
    }
  }
  if (!needs_sort) return;

  // Use the same element type and sort as the general route. Sorting compact
  // ID/score pairs can permute ties differently with some standard libraries.
  std::vector<ResultDoc> docs;
  docs.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    docs.push_back(
        {core::IndexDocument(static_cast<uint64_t>(ids[i]), scores[i]),
         {},
         {}});
  }
  std::sort(docs.begin(), docs.end(),
            [metric_type](const ResultDoc &a, const ResultDoc &b) {
              return BetterDocument(metric_type, a.doc, b.doc);
            });
  for (size_t i = 0; i < count; ++i) {
    ids[i] = static_cast<int64_t>(docs[i].doc.key());
    scores[i] = docs[i].doc.score();
  }
}

Status CombinedVectorColumnIndexer::search_internal_ids(
    const vector_column_params::VectorData &vector_data,
    const vector_column_params::QueryParams &query_params, int64_t *output_ids,
    float *output_scores) {
  if (indexers_.size() == 1 && block_offsets_[0] == 0 &&
      query_params.filter == nullptr) {
    const VectorColumnIndexer *reference_indexer = nullptr;
    if (query_params.query_params &&
        query_params.query_params->is_using_refiner()) {
      if (normal_indexers_.size() != indexers_.size()) {
        return Status::InvalidArgument(
            "normal indexers size[", normal_indexers_.size(),
            "] not match indexers size[", indexers_.size(), "]");
      }
      reference_indexer = normal_indexers_[0].get();
    }
    return indexers_[0]->search_internal_ids(vector_data, query_params,
                                             output_ids, output_scores,
                                             reference_indexer);
  }

  // Reuse Search's offset/filter/refiner handling for composite segments.
  auto result = search(vector_data, query_params);
  if (!result) return result.error();
  size_t count = 0;
  for (auto it = result.value()->create_iterator();
       it->valid() && count < query_params.topk; it->next(), ++count) {
    output_ids[count] = static_cast<int64_t>(it->doc_id());
    if (output_scores) output_scores[count] = it->score();
  }
  std::fill(output_ids + count, output_ids + query_params.topk, int64_t{-1});
  if (output_scores) {
    std::fill(output_scores + count, output_scores + query_params.topk,
              std::numeric_limits<float>::quiet_NaN());
  }
  return Status::OK();
}

Result<vector_column_params::VectorDataBuffer>
CombinedVectorColumnIndexer::fetch(uint32_t segment_doc_id) const {
  int32_t target_block_doc_id = -1;
  size_t target_block_idx = 0;

  uint32_t block_offset = 0;
  for (size_t i = 0; i < blocks_.size(); ++i) {
    auto &block_meta = blocks_[i];
    if (block_offset <= segment_doc_id &&
        segment_doc_id < block_offset + block_meta.doc_count_) {
      target_block_doc_id = segment_doc_id - block_offset;
      target_block_idx = i;
      break;
    }
    block_offset += block_meta.doc_count_;
  }

  if (target_block_doc_id == -1) {
    LOG_ERROR("Can't find block for doc_id[%u]", segment_doc_id);
    return tl::make_unexpected(
        Status::NotFound("Can't find block for doc_id:", segment_doc_id));
  }

  auto indexer = indexers_[target_block_idx];
  return indexer->fetch(target_block_doc_id);
}

}  // namespace zvec
