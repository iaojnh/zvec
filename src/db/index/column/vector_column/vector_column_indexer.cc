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
#include "vector_column_indexer.h"
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/db/status.h>
#include "core/algorithm/flat/flat_utility.h"
#include "engine_helper.hpp"


namespace zvec {

namespace {
class ReusableIvfResults final : public VectorIndexResults {
 public:
  ReusableIvfResults(core_interface::SearchResult &result,
                     core_interface::Index::DocumentBufferReturn target)
      : VectorIndexResults(false, std::move(result.doc_list_),
                           std::move(result.reverted_vector_list_),
                           std::move(result.reverted_sparse_values_list_),
                           result.take_reverted_memory()),
        target_(std::move(target)) {}
  ~ReusableIvfResults() override {
    target_.recycle(docs());
  }

 private:
  core_interface::Index::DocumentBufferReturn target_;
};
}  // namespace

VectorColumnIndexer::Ptr VectorColumnIndexer::CreateForCollection(
    const std::string &index_file_path, const FieldSchema &field_schema) {
  auto indexer =
      std::make_shared<VectorColumnIndexer>(index_file_path, field_schema);
  // Collection writes each present vector at its document ordinal.
  indexer->collection_positional_keys_ =
      field_schema.is_dense_vector() &&
      field_schema.index_type() == IndexType::FLAT;
  return indexer;
}

VectorColumnIndexer::~VectorColumnIndexer() noexcept {
  if (!close_on_release_) return;
  try {
    if (index->close() != 0)
      LOG_ERROR("Failed to close vector index [%s]", index_file_path_.c_str());
  } catch (...) {
    // Engine cleanup or a logging callback can throw. The index smart pointer
    // still releases the engine and storage as its members unwind.
  }
}

Status VectorColumnIndexer::open(
    const vector_column_params::ReadOptions &read_options) {
  if (index != nullptr) {
    return Status::InvalidArgument("Index already opened");
  }

  // TODO: pass read_options to proxima index
  if (engine_name_ == "proxima") {
    return create_proxima_index(read_options);
  } else {
    return Status::InvalidArgument("Engine name not supported");
  }
}

Status VectorColumnIndexer::create_proxima_index(
    const vector_column_params::ReadOptions &read_options) try {
  auto index_param_result =
      ProximaEngineHelper::convert_to_engine_index_param(field_schema_);
  if (!index_param_result.has_value()) {
    return Status::InvalidArgument(index_param_result.error().message());
  }
  auto &index_param = index_param_result.value();
  if (collection_positional_keys_) {
    const auto layout = field_schema_.nullable()
                            ? core::FlatKeyLayout::kPositionalWithHoles
                            : core::FlatKeyLayout::kDensePositional;
    index_param->params.set(core::PARAM_FLAT_KEY_LAYOUT,
                            static_cast<uint32_t>(layout));
  }

  auto candidate =
      core_interface::IndexFactory::CreateAndInitIndex(*index_param);
  if (!candidate) {
    return Status::InternalError("Failed to create index");
  }

  auto storage_type =
      read_options.use_mmap
          ? core_interface::StorageOptions::StorageType::kMMAP
          : core_interface::StorageOptions::StorageType::kBufferPool;

  const int ret = candidate->open(
      index_file_path_,
      {storage_type, read_options.create_new, read_options.read_only});
  if (ret != 0)
    return ProximaEngineHelper::index_status(ret, "Failed to open index");
  index = std::move(candidate);
  close_on_release_ = true;
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ProximaEngineHelper::index_status(core::IndexError_NoMemory,
                                           "Failed to open index");
}

Status VectorColumnIndexer::flush() {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  return ProximaEngineHelper::index_status(index->flush(),
                                           "Failed to flush index");
}


Status VectorColumnIndexer::close() {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }
  close_on_release_ = false;

  const int ret = index->close();
  if (ret != 0)
    return ProximaEngineHelper::index_status(ret, "Failed to close index");
  index.reset();
  return Status::OK();
}

Status VectorColumnIndexer::destroy() {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  auto status = close();
  if (!status.ok()) return status;
  if (!ailego::File::RemovePath(index_file_path_)) {
    return Status::InternalError("Failed to remove index file");
  }
  return Status::OK();
}

Status VectorColumnIndexer::merge(
    const std::vector<VectorColumnIndexer::Ptr> &indexers,
    const IndexFilter::Ptr &filter,
    const vector_column_params::MergeOptions &merge_options) {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  if (indexers.empty()) {
    return Status::OK();
  }

  auto engine_indexers = std::vector<core_interface::Index::Pointer>();

  for (auto &indexer : indexers) {
    if (indexer->index_file_path() == this->index_file_path()) {
      continue;
    }
    engine_indexers.push_back(indexer->index);
  }
  auto engine_filter =
      ProximaEngineHelper::convert_to_engine_filter(filter.get());
  if (engine_filter == nullptr) {
    return Status::InvalidArgument("Failed to convert filter");
  }
  const int ret =
      index->merge(engine_indexers, *engine_filter,
                   {merge_options.write_concurrency, merge_options.pool});
  return ProximaEngineHelper::index_status(ret, "Failed to merge index");
}

Status VectorColumnIndexer::insert(
    const vector_column_params::VectorData &vector_data, uint32_t doc_id) {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }

  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  if (!engine_vector_data) return engine_vector_data.error();
  return ProximaEngineHelper::index_status(
      index->add(*engine_vector_data, doc_id), "Failed to add vector to index");
}

Status VectorColumnIndexer::prepare_insert(
    const vector_column_params::VectorData &vector_data, uint32_t doc_id,
    std::unique_ptr<PreparedAdd> *out) {
  if (!index) return Status::InvalidArgument("Index not opened");
  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  if (!engine_vector_data) return engine_vector_data.error();
  return ProximaEngineHelper::index_status(
      index->prepare_add(*engine_vector_data, doc_id, out),
      "Failed to prepare vector insert");
}

Result<vector_column_params::VectorDataBuffer> VectorColumnIndexer::fetch(
    uint32_t doc_id) const {
  if (index == nullptr) {
    return tl::make_unexpected(Status::InvalidArgument("Index not opened"));
  }

  auto vector_data_buffer = core_interface::VectorDataBuffer();

  const int fetch_error = index->fetch(doc_id, &vector_data_buffer);
  if (fetch_error != 0) {
    return tl::make_unexpected(ProximaEngineHelper::index_status(
        fetch_error, "Failed to fetch vector from index"));
  }
  return ProximaEngineHelper::move_from_engine_vector_buffer(
             std::move(vector_data_buffer), is_sparse_)
      .value();
}

Result<IndexResults::Ptr> VectorColumnIndexer::search(
    const vector_column_params::VectorData &vector_data,
    const vector_column_params::QueryParams &query_params) {
  if (index == nullptr) {
    return tl::make_unexpected(Status::InvalidArgument("Index not opened"));
  }

  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  core_interface::SearchResult search_result;
  auto engine_query_param_result =
      ProximaEngineHelper::convert_to_engine_query_param(field_schema_,
                                                         query_params);
  if (!engine_query_param_result.has_value()) {
    return tl::make_unexpected(engine_query_param_result.error());
  }
  auto &engine_query_param = engine_query_param_result.value();
  ProximaEngineHelper::SearchFilter filter(query_params.filter);
  engine_query_param->filter = filter.engine_filter();
  if (query_params.bf_pks.size() > 1) {
    LOG_ERROR("bf_pks size > 1 is not supported");
    return tl::make_unexpected(
        Status::InvalidArgument("bf_pks size > 1 is not supported"));
  } else if (query_params.bf_pks_view) {
    engine_query_param->borrowed_bf_pks = query_params.bf_pks_view;
  } else if (query_params.bf_pks.size() == 1) {
    engine_query_param->borrowed_bf_pks = &query_params.bf_pks[0];
  } else {
    engine_query_param->bf_pks = nullptr;
  }
  const int search_error =
      index->search(engine_vector_data.value(), std::move(engine_query_param),
                    &search_result);
  if (!filter.status().ok()) return tl::make_unexpected(filter.status());
  if (search_error != 0) {
    return tl::make_unexpected(ProximaEngineHelper::index_status(
        search_error, "Failed to search vector"));
  }

  // Return grouped results when group_by is active
  if (!search_result.group_doc_list_.empty()) {
    auto result = std::make_shared<GroupVectorIndexResults>(
        std::move(search_result.group_doc_list_),
        std::move(search_result.group_reverted_vector_list_),
        std::move(search_result.group_reverted_sparse_values_list_),
        search_result.take_reverted_memory());
    return result;
  }

  if (!is_sparse_ && field_schema_.index_type() == IndexType::IVF) {
    auto target = index->document_buffer_return(search_result.doc_list_);
    if (target)
      return std::make_shared<ReusableIvfResults>(search_result,
                                                  std::move(target));
  }
  auto result = std::make_shared<VectorIndexResults>(
      is_sparse_, std::move(search_result.doc_list_),
      std::move(search_result.reverted_vector_list_),
      std::move(search_result.reverted_sparse_values_list_),
      search_result.take_reverted_memory());
  return result;
}

Status VectorColumnIndexer::search_internal_ids(
    const vector_column_params::VectorData &vector_data,
    const vector_column_params::QueryParams &query_params, int64_t *output_ids,
    float *output_scores, const VectorColumnIndexer *reference_indexer) {
  if (index == nullptr) {
    return Status::InvalidArgument("Index not opened");
  }
  auto engine_vector_data =
      ProximaEngineHelper::convert_to_engine_vector(vector_data, is_sparse_);
  if (!engine_vector_data) return engine_vector_data.error();
  return ProximaEngineHelper::search_internal_ids(
      *this, engine_vector_data.value(), query_params.query_params,
      query_params.topk, query_params.filter, reference_indexer, output_ids,
      output_scores);
}

}  // namespace zvec
