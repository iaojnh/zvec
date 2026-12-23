// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <arrow/api.h>
#include <arrow/util/byte_size.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/db/doc.h>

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

// Admit the Arrow slice before converting variable-width fields. Split the
// charge by actual output capacity after conversion, so retaining one row
// never keeps the whole batch charged.
inline void reserve_query_result(ailego::MemoryReservation &memory,
                                 const arrow::RecordBatch &batch,
                                 size_t fields) {
  const auto bytes = arrow::util::ReferencedBufferSize(batch);
  if (!bytes.ok() || *bytes < 0 || static_cast<uint64_t>(*bytes) > SIZE_MAX)
    throw std::bad_alloc();
  memory.add(static_cast<size_t>(*bytes));
  memory.add_array(batch.num_rows(), sizeof(QueryResultDoc) + sizeof(Doc::Ptr));
  memory.add_array(batch.num_rows(),
                   fields * sizeof(std::pair<const std::string, Doc::Value>));
}

}  // namespace zvec::sqlengine
