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

#include <cstddef>
#include <cstdint>
#include <memory>

namespace zvec::core {

// Optional capability, separate from IndexHolder's virtual interface. The
// source must remain immutable and outlive its readers. Ordinals refer to the
// holder's iteration order, not its keys. Each reader is single-threaded.
class OrdinalAccessHolder {
 public:
  class Reader {
   public:
    using Pointer = std::unique_ptr<Reader>;
    virtual ~Reader() = default;

    // Data is valid until the next read/reset or reader destruction. Consumers
    // must finish using it before then; it may be a provider's scratch buffer.
    virtual int read(size_t ordinal, uint64_t *key, const void **data) = 0;
    virtual void reset() = 0;
  };

  // Optional extension for sources that can group reads by physical block.
  // A reader combining several sources may have to use scalar reads instead.
  class BatchReader : public Reader {
   public:
    virtual bool supports_batch() const {
      return true;
    }

    // Copy rows in request order and copy their keys when keys is non-null.
    // row_bytes must equal the holder's element size. Reads may be regrouped.
    // Discard outputs on error. NotImplemented permits scalar reads.
    virtual int read_batch(size_t count, const uint32_t *ordinals,
                           uint64_t *keys, void *rows, size_t row_bytes) = 0;
  };

  // Optional shared metadata for readers created from the same immutable
  // source during one operation. Each reader still owns its read buffers.
  class ReaderState {
   public:
    using Pointer = std::shared_ptr<ReaderState>;
    virtual ~ReaderState() = default;
    // Return true when this releases resident metadata with no active readers.
    virtual bool release() = 0;
  };

  virtual ~OrdinalAccessHolder() = default;

  // Errors leave reader unchanged. NotImplemented must consume no source data;
  // other errors are not a request to fall back to materialization.
  virtual int create_ordinal_reader(Reader::Pointer *reader) = 0;

  // Populate state on first use. Readers may subsequently be created by
  // another provider on the same source. Preserve both outputs on error.
  virtual int create_ordinal_reader_with_state(Reader::Pointer *reader,
                                               ReaderState::Pointer *) {
    return create_ordinal_reader(reader);
  }
};

}  // namespace zvec::core
