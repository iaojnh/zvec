// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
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

}  // namespace zvec::sqlengine
