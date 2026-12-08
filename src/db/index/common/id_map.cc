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

#include "id_map.h"
#include <cstring>
#include <zvec/ailego/logger/logger.h>
#include "db/common/constants.h"


namespace zvec {

namespace {

Status decode_doc_id(const rocksdb::Status &status, const rocksdb::Slice &value,
                     const std::string &key, uint64_t *doc_id) {
  if (status.IsNotFound()) {
    *doc_id = INVALID_DOC_ID;
    return Status::OK();
  }
  if (!status.ok()) {
    return Status::InternalError("Failed to read IDMap key [", key,
                                 "]: ", status.ToString());
  }
  if (value.size() != sizeof(*doc_id)) {
    return Status::InternalError("Invalid document ID size for IDMap key [",
                                 key, "]");
  }
  std::memcpy(doc_id, value.data(), sizeof(*doc_id));
  return Status::OK();
}

}  // namespace

Status IDMap::open(const std::string &working_dir, bool create_if_missing,
                   bool read_only) {
  if (opened_) {
    LOG_ERROR("IDMap is already opened");
    return Status::InternalError();
  }

  Status s;
  if (FILE::IsExist(working_dir)) {
    if (!FILE::IsDirectory(working_dir)) {
      LOG_ERROR("IDMap path[%s] is not a directory", working_dir.c_str());
      return Status::InvalidArgument();
    }
    s = rocksdb_context_.open(working_dir, read_only);
  } else {
    if (!create_if_missing) {
      LOG_ERROR("IDMap path[%s] does not exist", working_dir.c_str());
      return Status::NotFound();
    }
    s = rocksdb_context_.create(working_dir);
  }
  if (s.ok()) {
    LOG_INFO("Opened IDMap[%s]", working_dir.c_str());
    working_dir_ = working_dir;
    opened_ = true;
  } else {
    LOG_ERROR("Failed to open IDMap[%s]", working_dir.c_str());
  }
  return s;
}


IDMap::Ptr IDMap::CreateAndOpen(const std::string &collection_name,
                                const std::string &working_dir,
                                bool create_if_missing, bool read_only) {
  IDMap::Ptr id_map = std::make_shared<IDMap>(collection_name);
  if (id_map->open(working_dir, create_if_missing, read_only).ok()) {
    return id_map;
  } else {
    return nullptr;
  }
}


Status IDMap::close() {
  discard_recovery();
  if (!opened_) {
    return Status::OK();
  }

  Status status = rocksdb_context_.close();
  if (status.ok()) {
    LOG_INFO("Closed IDMap[%s]", working_dir_.c_str());
  } else {
    LOG_ERROR("Failed to close IDMap[%s]", working_dir_.c_str());
  }
  return status;
}


Status IDMap::flush() {
  if (recovery_changes_) {
    return Status::FailedPrecondition("IDMap recovery is not committed");
  }
  if (!opened_) {
    return Status::InternalError();
  }

  auto s = rocksdb_context_.flush();
  if (s.ok()) {
    LOG_INFO("Flushed IDMap[%s]", working_dir_.c_str());
  } else {
    LOG_ERROR("Failed to flush IDMap[%s]", working_dir_.c_str());
  }
  return s;
}


Status IDMap::upsert(const std::string &key, uint64_t doc_id) {
  if (!opened_) {
    return Status::InternalError();
  }

  if (recovery_changes_) {
    (*recovery_changes_)[key] = doc_id;
    return Status::OK();
  }

  rocksdb::Slice value((const char *)&doc_id, sizeof(uint64_t));
  auto s = rocksdb_context_.put(key, value);
  if (s.ok()) {
    return Status::OK();
  } else {
    LOG_ERROR("Failed to put [%s, %zu] into IDMap[%s], code[%d], reason[%s]",
              key.c_str(), (size_t)doc_id, working_dir_.c_str(), s.code(),
              s.ToString().c_str());
    return Status::InternalError();
  }
}


void IDMap::remove(const std::string &key) {
  if (recovery_changes_) {
    (*recovery_changes_)[key] = std::nullopt;
    return;
  }
  rocksdb_context_.remove(key);
}


Result<bool> IDMap::lookup(const std::string &key, uint64_t *doc_id) const {
  if (doc_id) *doc_id = INVALID_DOC_ID;
  if (recovery_changes_) {
    const auto it = recovery_changes_->find(key);
    if (it != recovery_changes_->end()) {
      if (doc_id) *doc_id = it->second.value_or(INVALID_DOC_ID);
      return it->second.has_value();
    }
  }
  std::string value;
  const auto status =
      rocksdb_context_.db_->Get(rocksdb_context_.read_opts_, key, &value);
  if (status.IsNotFound()) return false;
  if (!status.ok()) {
    const auto code = status.IsMemoryLimit() ? StatusCode::RESOURCE_EXHAUSTED
                                             : StatusCode::INTERNAL_ERROR;
    return tl::make_unexpected(
        Status(code, "ID map lookup failed: " + status.ToString()));
  }
  if (value.size() != sizeof(uint64_t)) {
    return tl::make_unexpected(
        Status::InternalError("Invalid document ID in primary-key map"));
  }
  if (doc_id) std::memcpy(doc_id, value.data(), sizeof(*doc_id));
  return true;
}


Status IDMap::get(const std::string &key, uint64_t *doc_id) const {
  auto *db = rocksdb_context_.db_.get();
  rocksdb::PinnableSlice value;
  auto status = db->Get(rocksdb_context_.read_opts_, db->DefaultColumnFamily(),
                        key, &value);
  return decode_doc_id(status, value, key, doc_id);
}


Status IDMap::multi_get(const std::vector<std::string> &keys,
                        std::vector<uint64_t> *doc_ids) const {
  if (keys.empty()) {
    doc_ids->clear();
    return Status::OK();
  }
  if (keys.size() == 1) {
    doc_ids->resize(1);
    auto status = get(keys.front(), &doc_ids->front());
    if (!status.ok()) doc_ids->clear();
    return status;
  }

  std::vector<rocksdb::Slice> slice_keys(keys.begin(), keys.end());
  std::vector<rocksdb::PinnableSlice> pinnable_values;
  pinnable_values.resize(keys.size());
  std::vector<rocksdb::Status> statuses;
  statuses.resize(keys.size());

  auto db = rocksdb_context_.db_.get();

  db->MultiGet(rocksdb_context_.read_opts_, db->DefaultColumnFamily(),
               slice_keys.size(), slice_keys.data(), pinnable_values.data(),
               statuses.data(), false);

  doc_ids->resize(keys.size());
  for (size_t i = 0; i < keys.size(); i++) {
    if (recovery_changes_) {
      const auto it = recovery_changes_->find(keys[i]);
      if (it != recovery_changes_->end()) {
        (*doc_ids)[i] = it->second.value_or(INVALID_DOC_ID);
        continue;
      }
    }
    auto status =
        decode_doc_id(statuses[i], pinnable_values[i], keys[i], &(*doc_ids)[i]);
    if (!status.ok()) {
      doc_ids->clear();
      return status;
    }
  }

  return Status::OK();
}

Status IDMap::begin_recovery() {
  if (!opened_ || rocksdb_context_.read_only() || recovery_changes_) {
    return Status::FailedPrecondition("IDMap cannot start recovery");
  }
  recovery_changes_.emplace();
  return Status::OK();
}

Status IDMap::commit_recovery() {
  if (!recovery_changes_) {
    return Status::FailedPrecondition("IDMap has no pending recovery");
  }
  rocksdb::WriteBatch batch;
  for (const auto &[key, doc_id] : *recovery_changes_) {
    const auto status =
        doc_id ? batch.Put(key, rocksdb::Slice(
                                    reinterpret_cast<const char *>(&*doc_id),
                                    sizeof(uint64_t)))
               : batch.Delete(key);
    if (!status.ok()) return Status::InternalError(status.ToString());
  }
  const auto status =
      rocksdb_context_.db_->Write(rocksdb_context_.write_opts_, &batch);
  if (!status.ok()) return Status::InternalError(status.ToString());
  discard_recovery();
  return Status::OK();
}

void IDMap::discard_recovery() {
  recovery_changes_.reset();
}


size_t IDMap::storage_size_in_bytes() {
  return rocksdb_context_.sst_file_size();
}


size_t IDMap::count() {
  return rocksdb_context_.count();
}


}  // namespace zvec
