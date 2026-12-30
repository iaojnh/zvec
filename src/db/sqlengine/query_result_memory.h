// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <arrow/api.h>
#include <arrow/util/byte_size.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/db/doc.h>
#include "db/index/column/vector_column/vector_column_params.h"
#include "db/sqlengine/analyzer/query_info.h"

namespace zvec::sqlengine {

// Keep the public Doc layout unchanged. The shared_ptr control block destroys
// the Doc first and releases its share of the batch reservation last.
class QueryResultDoc final : private ailego::MemoryReservation, public Doc {
 public:
  void adopt(ailego::MemoryReservation &batch, size_t fields) {
    const size_t bytes =
        memory_usage() + sizeof(ailego::MemoryReservation) + sizeof(Doc::Ptr) +
        fields * sizeof(std::pair<const std::string, Doc::Value>);
    if (bytes > batch.bytes()) batch.add(bytes - batch.bytes());
    auto owned = batch.take(bytes);
    swap(owned);
  }
};

// Keep budget refusals distinct from allocation errors raised by segment reads.
struct QueryResultBudgetError final : std::bad_alloc {};

// Admit result storage before conversion, then transfer each row's charge to
// its last shared owner. GroupBy returns Docs by value, so its reservation
// covers construction only.
class QueryResultBudget {
 public:
  QueryResultBudget(bool buffered, const QueryInfo &info, size_t rows) try
      : enabled_(buffered &&
                 ailego::MemoryLimitPool::get_instance().capacity()),
        fields_(info.select_item_schema_ptrs().size()) {
    if (!enabled_) return;
    // The select list already contains all projected vector fields.
    memory_.add_array(rows, sizeof(QueryResultDoc) + sizeof(Doc::Ptr));
    using Field = std::pair<const std::string, Doc::Value>;
    memory_.add_array(rows, fields_ * sizeof(Field));
  } catch (const std::bad_alloc &) {
    throw QueryResultBudgetError();
  }

  bool enabled() const {
    return enabled_;
  }

  Doc::Ptr make_doc() const {
    return enabled_ ? std::make_shared<QueryResultDoc>()
                    : std::make_shared<Doc>();
  }

  // One atomic charge lets a failed batch retry with fewer rows.
  template <typename ArrowData>
  bool try_reserve_payload(const ArrowData &data, bool can_split = false) try {
    if (!enabled_) return true;
    const auto bytes = arrow::util::ReferencedBufferSize(data);
    if (!bytes.ok() || *bytes < 0 || static_cast<uint64_t>(*bytes) > SIZE_MAX)
      return false;
    size_t total = static_cast<size_t>(*bytes);
    for (const auto &column : data.columns()) {
      if (column->type()->id() == arrow::Type::LIST &&
          !add_string_slots(*column, total))
        return false;
    }
    // A smaller fetch can free its own source buffers instead of waiting
    // for other queries to release capacity.
    if (can_split)
      memory_.add<false>(total);
    else
      memory_.add(total);
    return true;
  } catch (const std::bad_alloc &) {
    return false;
  }

  // The fetched buffer is temporary. Only the copy belongs to the result.
  ailego::MemoryReservation reserve_vector(
      const vector_column_params::VectorDataBuffer &buffer) try {
    ailego::MemoryReservation source;
    if (!enabled_) return source;
    using namespace vector_column_params;
    if (auto *dense = std::get_if<DenseVectorBuffer>(&buffer.vector_buffer)) {
      source.add(dense->data.capacity());
      memory_.add(dense->data.size());
    } else {
      const auto &sparse = std::get<SparseVectorBuffer>(buffer.vector_buffer);
      source.add(sparse.indices.capacity());
      source.add(sparse.values.capacity());
      memory_.add(sparse.indices.size());
      memory_.add(sparse.values.size());
    }
    return source;
  } catch (const std::bad_alloc &) {
    throw QueryResultBudgetError();
  }

  void publish(DocPtrList &docs, size_t first = 0) try {
    if (!enabled_) return;
    for (size_t i = first; i < docs.size(); ++i)
      static_cast<QueryResultDoc &>(*docs[i]).adopt(memory_, fields_);
  } catch (const std::bad_alloc &) {
    throw QueryResultBudgetError();
  }

 private:
  // Arrow accounts for offsets and payload, but converting a string or binary
  // list also allocates one std::string per element, even for empty strings.
  static bool add_string_slots(const arrow::Array &array, size_t &bytes) {
    const auto &list = static_cast<const arrow::ListArray &>(array);
    const auto type = list.value_type()->id();
    if (type != arrow::Type::STRING && type != arrow::Type::BINARY) return true;
    if (list.length() == 0) return true;
    size_t count = 0;
    if (list.null_count() == 0) {
      count = list.value_offset(list.length()) - list.value_offset(0);
    } else {
      for (int64_t i = 0; i < list.length(); ++i) {
        if (list.IsValid(i)) count += list.value_length(i);
      }
    }
    if (count > (SIZE_MAX - bytes) / sizeof(std::string)) return false;
    bytes += count * sizeof(std::string);
    return true;
  }

  static bool add_string_slots(const arrow::ChunkedArray &column,
                               size_t &bytes) {
    for (const auto &chunk : column.chunks()) {
      if (!add_string_slots(*chunk, bytes)) return false;
    }
    return true;
  }

  bool enabled_;
  size_t fields_;
  ailego::MemoryReservation memory_;
};

}  // namespace zvec::sqlengine
