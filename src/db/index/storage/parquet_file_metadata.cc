// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/storage/parquet_file_metadata.h"
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <arrow/util/key_value_metadata.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include "db/common/parquet_read_status.h"

namespace zvec::detail {
namespace {

using Directory = ParquetFooterDirectory;
using ArrowMetadata = arrow::KeyValueMetadata;

struct OwnedMetadata {
  ailego::MemoryReservation reservation;
  ArrowMetadata metadata;
};

arrow::Status MetadataTooLarge() {
  return arrow::Status::CapacityError(
             "Parquet key-value metadata exceeds capacity")
      .WithDetail(ParquetLimitDetail());
}

struct FooterMetadata {
  const Directory &directory;
  Directory::Input input;
  uint64_t omitted_key;
  ParquetMetadataSize size;
  ParquetMetadataSize written;
  arrow::Status error;
  ArrowMetadata *output{nullptr};

  static bool Visit(void *context, Directory::Range key,
                    Directory::Range value) {
    auto &state = *static_cast<FooterMetadata *>(context);
    if (key.offset == state.omitted_key) return true;
    if (!state.output) {
      state.error = state.size.add(key.length, value.length);
      return state.error.ok();
    }
    state.error = state.written.add(key.length, value.length);
    if (!state.error.ok()) return false;
    if (state.written.count() > state.size.count() ||
        state.written.bytes() > state.size.bytes()) {
      state.error =
          arrow::Status::Invalid("Parquet file metadata changed while reading");
      return false;
    }
    std::string name(static_cast<size_t>(key.length), '\0');
    std::string contents(static_cast<size_t>(value.length), '\0');
    if ((!name.empty() && !state.input.read_at(state.input.context, key.offset,
                                               name.data(), name.size())) ||
        (!contents.empty() &&
         !state.input.read_at(state.input.context, value.offset,
                              contents.data(), contents.size()))) {
      state.error =
          arrow::Status::IOError("Could not read Parquet key-value metadata");
      return false;
    }
    state.output->Append(std::move(name), std::move(contents));
    return true;
  }

  static arrow::Status Fill(void *context, ArrowMetadata &metadata) {
    auto &state = *static_cast<FooterMetadata *>(context);
    state.output = &metadata;
    if (!state.size.count()) return arrow::Status::OK();
    ARROW_RETURN_NOT_OK(state.run());
    if (state.written.count() != state.size.count() ||
        state.written.bytes() != state.size.bytes())
      return arrow::Status::Invalid(
          "Parquet file metadata changed while reading");
    return arrow::Status::OK();
  }

  arrow::Status run() {
    const auto status = directory.visit_key_values(input, this, Visit);
    if (!error.ok()) return error;
    switch (status.code) {
      case Directory::Code::ok:
        return arrow::Status::OK();
      case Directory::Code::busy:
      case Directory::Code::out_of_memory:
        return arrow::Status::OutOfMemory(status.message);
      case Directory::Code::too_large:
        return MetadataTooLarge();
      case Directory::Code::invalid:
        return arrow::Status::Invalid(status.message);
      case Directory::Code::unsupported:
        return arrow::Status::NotImplemented(status.message);
      case Directory::Code::io:
        return arrow::Status::IOError(status.message);
    }
    return arrow::Status::UnknownError("Unknown Parquet metadata error");
  }
};

}  // namespace

arrow::Status ParquetMetadataSize::add(uint64_t key_bytes,
                                       uint64_t value_bytes) {
  // Include string object overhead, terminators and allocator size rounding.
  constexpr size_t kEntryOverhead = 128;
  constexpr size_t kPayloadMultiplier = 2;
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  if (count_ == std::numeric_limits<int64_t>::max() ||
      bytes_ > kMax - kEntryOverhead)
    return MetadataTooLarge();
  const size_t available =
      (kMax - bytes_ - kEntryOverhead) / kPayloadMultiplier;
  if (key_bytes > available || value_bytes > available - key_bytes)
    return MetadataTooLarge();
  bytes_ += kEntryOverhead +
            static_cast<size_t>(key_bytes + value_bytes) * kPayloadMultiplier;
  ++count_;
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>>
ParquetMetadataSize::build(void *context, Fill fill) const try {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  if (pool.capacity() && bytes_ > pool.native_allocation_limit())
    return MetadataTooLarge();
  ailego::MemoryReservation reservation;
  std::shared_ptr<OwnedMetadata> owner;
  arrow::Status status;
  reservation.add_for_allocation(bytes_, [&] {
    owner = std::make_shared<OwnedMetadata>();
    owner->metadata.reserve(static_cast<int64_t>(count_));
    status = fill(context, owner->metadata);
  });
  ARROW_RETURN_NOT_OK(status);
  owner->reservation = std::move(reservation);
  auto *metadata = &owner->metadata;
  return std::shared_ptr<const ArrowMetadata>(std::move(owner), metadata);
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Allocating Parquet key-value metadata");
}

arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>>
ReadParquetFileMetadata(const Directory &directory, Directory::Input input,
                        bool omit_arrow_schema) try {
  if (!directory.has_key_value_metadata()) return nullptr;
  const auto omitted_key =
      omit_arrow_schema ? directory.arrow_schema_key().offset : 0;
  if (omitted_key && directory.num_key_values() == 1) return nullptr;
  FooterMetadata read{directory, input, omitted_key,
                      {},        {},    arrow::Status::OK()};
  if (directory.num_key_values()) {
    ARROW_RETURN_NOT_OK(read.run());
    if (read.size.count() != directory.num_key_values() - (omitted_key ? 1 : 0))
      return arrow::Status::Invalid(
          "Parquet file metadata changed while reading");
  }
  return read.size.build(&read, FooterMetadata::Fill);
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Reading Parquet key-value metadata");
}

}  // namespace zvec::detail
