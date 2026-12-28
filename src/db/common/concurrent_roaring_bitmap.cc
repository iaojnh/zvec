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

#include "concurrent_roaring_bitmap.h"
#include <algorithm>
#include <cstring>
#include <zvec/ailego/hash/crc32c.h>


namespace zvec {


Status ConcurrentRoaringBitmap32::serialize(std::string *out) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  size_t bitmap_size = roaring_bitmap_portable_size_in_bytes(bitmap_);
  out->resize(bitmap_size);
  size_t written_size = roaring_bitmap_portable_serialize(bitmap_, out->data());
  if (written_size == bitmap_size) {
    return Status::OK();
  } else {
    LOG_ERROR("Failed to serialize bitmap");
    return Status::InternalError();
  }
}


Status ConcurrentRoaringBitmap32::deserialize(const std::string &in) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  roaring_bitmap_free(bitmap_);
  bitmap_ = nullptr;
  bitmap_ = roaring_bitmap_portable_deserialize_safe(in.data(), in.size());
  if (bitmap_) {
    return Status::OK();
  } else {
    LOG_ERROR("Failed to deserialize bitmap");
    return Status::InternalError();
  }
}


ConcurrentRoaringBitmap64::PendingAdd ConcurrentRoaringBitmap64::prepare_locked(
    size_t pos) const {
  PendingAdd pending;
  pending.owner_ = this;
  pending.generation_ = generation_;
  pending.pos_ = pos;
  const auto &pool = ailego::MemoryLimitPool::get_instance();
  if (!buffered_ || !pool.capacity() || contains_locked(pos)) return pending;

  const bool upgrade = is_32bit_ && pos > std::numeric_limits<uint32_t>::max();
  if (!upgrade && prepaid_adds_) {
    pending.remaining_ = prepaid_adds_ - 1;
    return pending;
  }

  // Bound growth of the portable encoding, not an allocator request. A new
  // 64-bit bucket takes 4 bytes for its key and 18 for a singleton bitmap.
  // Within a bucket even the 3->4 run-container offset table adds at most
  // 16 bytes plus a new key, cardinality and value. The steady multiplier
  // covers directory reallocations (old and new arrays coexist). Promotion
  // also wraps the original bitmap with an 8-byte count and a 4-byte key.
  constexpr size_t kGrowth = 32;
  const size_t encoded = encoded_size();
  const size_t base = memory_allowance(encoded);
  if (upgrade && !bitmap32_->isEmpty()) pending.transient_upgrade_.add(base);
  const size_t minimum =
      memory_allowance(encoded + (upgrade ? 12 : 0) + kGrowth);
  const size_t held = memory_.bytes();
  // Space full scans proportionally to the bitmap size. Under pressure
  // admit just this mutation if the optional headroom does not fit.
  const size_t extra =
      std::min(base / 16, std::numeric_limits<size_t>::max() - minimum);
  const size_t target = minimum + extra;
  if (held < target && target - held <= pool.available()) {
    try {
      memory_.require_replacement_capacity(target - held);
      pending.steady_delta_.add(target - held);
    } catch (const std::bad_alloc &) {
      // Available space is an estimate. Retry only the required charge.
    }
  }
  if (held < minimum && !pending.steady_delta_.bytes()) {
    memory_.require_replacement_capacity(minimum - held);
    pending.steady_delta_.add(minimum - held);
  }
  const size_t admitted = held + pending.steady_delta_.bytes();
  if (admitted > minimum)
    pending.remaining_ = (admitted - minimum) / (kGrowth * kMultiplier);
  return pending;
}

Result<ConcurrentRoaringBitmap64::PendingAdd>
ConcurrentRoaringBitmap64::prepare_add(size_t pos) const try {
  std::shared_lock lock(mutex_);
  return prepare_locked(pos);
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Insufficient deletion bitmap budget"));
}

Status ConcurrentRoaringBitmap64::add(size_t pos, PendingAdd pending) try {
  std::unique_lock lock(mutex_);
  if (buffered_) {
    if (contains_locked(pos)) return Status::OK();
    // Segment writers serialize prepare/commit. Direct callers may have no
    // token or have raced another mutation since preparation.
    if (pending.owner_ != this || pending.generation_ != generation_ ||
        pending.pos_ != pos) {
      pending = PendingAdd{};
      pending = prepare_locked(pos);
    }
  }
  if (is_32bit_ && pos > std::numeric_limits<uint32_t>::max()) {
    // Do not replace the original until the new ID is in the copy.
    auto upgraded = std::make_unique<roaring::Roaring64Map>(*bitmap32_);
    upgraded->add(static_cast<uint64_t>(pos));
    auto identifier = "Roaring bitmap[" + name_ + ", 64-bit]";
    bitmap64_ = std::move(upgraded);
    bitmap32_.reset();
    is_32bit_ = false;
    identifier_ = std::move(identifier);
  } else if (is_32bit_) {
    bitmap32_->add(static_cast<uint32_t>(pos));
  } else {
    bitmap64_->add(static_cast<uint64_t>(pos));
  }
  if (buffered_) {
    memory_.absorb(std::move(pending.steady_delta_));
    prepaid_adds_ = pending.remaining_;
    ++generation_;
  }
  return Status::OK();
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient deletion bitmap budget");
}

Status ConcurrentRoaringBitmap64::serialize_impl(
    const std::string &file_path, bool overwrite,
    const DurableFile::Hook &hook) try {
  std::lock_guard snapshot_lock(snapshot_mutex_);
  std::shared_lock lock(mutex_);
  if (FILE::IsExist(file_path)) {
    if (!FILE::IsRegular(file_path)) {
      return Status::InvalidArgument(
          debug_str(file_path, " is not a regular file"));
    }
    if (!overwrite) {
      return Status::AlreadyExists(debug_str(file_path, " already exists"));
    }
  }

  // Serialize bitmap to buffer, reserving space for the existing header.
  BitmapMetaHeader header{};
  const size_t bitmap_size =
      is_32bit_ ? bitmap32_->getSizeInBytes() : bitmap64_->getSizeInBytes();
  ailego::MemoryReservation scratch;
  if (buffered_) scratch.add(sizeof(header) + bitmap_size);
  std::string snapshot(sizeof(header) + bitmap_size, '\0');
  char *data = snapshot.data() + sizeof(header);
  const size_t written =
      is_32bit_ ? bitmap32_->write(data) : bitmap64_->write(data);
  if (written != bitmap_size) {
    return Status::InternalError(
        debug_str("failed to serialize bitmap to buffer"));
  }
  header.magic = roaring_magic_number;
  header.is_32bit = is_32bit_;
  const auto identifier = identifier_;
  header.timestamp = time(nullptr);
  lock.unlock();

  // The buffer owns the captured state. Keep concurrent publications ordered
  // without blocking readers during checksum calculation or disk sync.
  header.checksum = ailego::Crc32c::Hash(data, bitmap_size);

  // Write the meta header and serialized bitmap as a single snapshot.
  std::memcpy(snapshot.data(), &header, sizeof(header));
  auto outcome = overwrite ? DurableFile::Replace(file_path, snapshot, hook)
                           : DurableFile::CreateNew(file_path, snapshot, hook);
  if (!outcome.status.ok()) {
    // A directory sync failure can leave a complete candidate on disk. Never
    // remove it here or let the caller commit a manifest referencing it.
    LOG_ERROR("%s: failed to publish bitmap [%s]: %s", identifier.c_str(),
              file_path.c_str(), outcome.status.message().c_str());
    return outcome.status;
  }

  LOG_DEBUG("%s: serialized bitmap to file[%s], checksum[%u], timestamp[%zu]",
            identifier.c_str(), file_path.c_str(), header.checksum,
            (size_t)header.timestamp);
  return Status::OK();
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient bitmap snapshot budget");
}


Status ConcurrentRoaringBitmap64::deserialize(
    const std::string &file_path) try {
  std::lock_guard snapshot_lock(snapshot_mutex_);
  std::unique_lock<std::shared_mutex> lock(mutex_);
  FILE file;
  const std::string file_str = "[" + file_path + "]";

  if (!FILE::IsExist(file_path)) {
    auto msg = debug_str(file_str, " does not exist");
    LOG_ERROR("%s", msg.c_str());
    return Status::NotFound(msg);
  }
  if (!FILE::IsRegular(file_path)) {
    auto msg = debug_str(file_str, " is not a regular file");
    LOG_ERROR("%s", msg.c_str());
    return Status::InvalidArgument(msg);
  }
  if (!file.open(file_path.c_str(), true, false)) {
    auto msg = debug_str("failed to open ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  // Deserialize and verify the meta header
  BitmapMetaHeader header;
  if (file.size() < sizeof(BitmapMetaHeader)) {
    auto msg =
        debug_str(file_str, " is too small to to contain a valid bitmap");
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (file.read(&header, sizeof(header)) != sizeof(header)) {
    auto msg = debug_str("failed to read meta header from ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (header.magic != roaring_magic_number) {
    auto msg = debug_str("magic number mismatch, ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (header.is_32bit != 0 && header.is_32bit != 1) {
    auto msg = debug_str("bitmap type mismatch, ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  // Read from file to buffer
  size_t bitmap_size = file.size() - sizeof(BitmapMetaHeader);
  ailego::MemoryReservation scratch;
  if (buffered_) scratch.add(bitmap_size);
  std::vector<char> bitmap_buffer(bitmap_size);
  if (file.read(bitmap_buffer.data(), bitmap_size) != bitmap_size) {
    auto msg = debug_str("failed to read bitmap data from ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (header.checksum !=
      ailego::Crc32c::Hash(bitmap_buffer.data(), bitmap_size)) {
    auto msg = debug_str("checksum mismatch, ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  // Keep the old bitmap and its reservation until the replacement is valid.
  ailego::MemoryReservation memory;
  if (buffered_) memory.add(memory_allowance(bitmap_size));
  try {
    if (header.is_32bit) {
      bitmap32_ = std::make_unique<roaring::Roaring>(
          roaring::Roaring::readSafe(bitmap_buffer.data(), bitmap_size));
      bitmap64_.reset();
    } else {
      bitmap64_ = std::make_unique<roaring::Roaring64Map>(
          roaring::Roaring64Map::readSafe(bitmap_buffer.data(), bitmap_size));
      bitmap32_.reset();
    }
  } catch (const std::bad_alloc &) {
    throw;
  } catch (...) {
    auto msg = debug_str("failed to deserialize bitmap from ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  is_32bit_ = header.is_32bit != 0;
  if (is_32bit_ ? bitmap32_->isEmpty() : bitmap64_->isEmpty())
    memory.retain_at_most(0);
  memory_ = std::move(memory);
  reset_growth();

  LOG_DEBUG(
      "%s: deserialized bitmap from file[%s], checksum[%u], timestamp[%zu]",
      identifier_.c_str(), file_path.c_str(), header.checksum,
      (size_t)header.timestamp);
  return Status::OK();
} catch (const std::bad_alloc &) {
  return Status(StatusCode::RESOURCE_EXHAUSTED,
                "Insufficient bitmap load budget");
}


}  // namespace zvec
