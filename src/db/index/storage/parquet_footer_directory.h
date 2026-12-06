// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::detail {

// Compact footer directory for a single immutable, random-access file.
// Range offsets refer to that same file. Heap-free parser errors retain a
// static message; map status codes at the public storage/API boundary.
class ParquetFooterDirectory {
 public:
  struct Input {
    void *context;
    uint64_t size;
    bool (*read_at)(void *, uint64_t, void *, size_t);
  };
  struct Range {
    uint64_t offset = 0, length = 0;
  };
  struct Node {
    int32_t first_leaf = 0, leaf_count = 0, top_level = -1;
    int32_t parent = -1, physical_type = -1, type_length = -1, repetition = -1,
            num_children = -1, converted_type = -1, scale = -1, precision = -1,
            field_id = -1;
    bool has_scale = false, has_precision = false, has_field_id = false;
    int16_t max_definition_level = 0, max_repetition_level = 0;
    // Wire IDs are preserved. Unsupported annotations may be skipped on other
    // columns.
    int32_t logical_tag = 0, logical_scale = -1, logical_precision = -1;
    int32_t time_unit = 0, int_width = 0;
    int8_t adjusted_to_utc = -1, int_signed = -1;
    // Zero means the parser did not encounter these name bytes in memory.
    uint32_t name_fingerprint = 0;
    Range name, logical_type;
  };
  struct Chunk {
    int64_t data_page_offset = -1, dictionary_page_offset = -1,
            total_compressed_size = -1, total_uncompressed_size = -1,
            num_values = -1;
    int32_t physical_type = -1, codec = -1;
    int64_t column_index_offset = -1, offset_index_offset = -1;
    int32_t column_index_length = -1, offset_index_length = -1;
    Range statistics, encoding_stats;
  };
  struct Group {
    int64_t first_row = 0;
    int64_t num_rows = -1;
  };
  enum class Code {
    ok,
    invalid,
    unsupported,
    too_large,
    io,
    out_of_memory,
    busy
  };
  struct Status {
    Code code = Code::ok;
    const char *message = "ok";
    bool ok() const noexcept {
      return code == Code::ok;
    }
  };

  ParquetFooterDirectory() = default;
  ParquetFooterDirectory(const ParquetFooterDirectory &) = delete;
  ParquetFooterDirectory &operator=(const ParquetFooterDirectory &) = delete;
  ~ParquetFooterDirectory();
  Status open(Input file, size_t capacity = SIZE_MAX,
              std::optional<size_t> estimate = std::nullopt);
  uint32_t num_key_values() const {
    return key_value_count_;
  }
  using KeyValueVisitor = bool (*)(void *, Range, Range);
  bool has_key_value_metadata() const {
    return key_values_.offset != 0;
  }
  // The visitor receives payload ranges in file order, including duplicate
  // keys. Missing optional values have offset zero. The input is the same
  // immutable file.
  Status visit_key_values(Input file, void *context,
                          KeyValueVisitor visit) const;
  Range created_by() const {
    return created_by_;
  }
  uint64_t footer_start() const {
    return footer_start_;
  }
  Range arrow_schema_key() const {
    return arrow_schema_key_;
  }
  Range arrow_schema_value() const {
    return arrow_schema_value_;
  }
  void reset() noexcept;
  static uint32_t NameFingerprint(std::string_view name) noexcept;
  int32_t top_level_node(int32_t ordinal) const;
  int32_t num_nodes() const {
    return node_count_;
  }
  int32_t num_groups() const {
    return group_count_;
  }
  int32_t num_columns() const {
    return leaf_count_;
  }
  int64_t num_rows() const {
    return rows_;
  }
  size_t live_bytes() const {
    return live_;
  }
  size_t peak_bytes() const {
    return peak_;
  }
  const Node &node(int32_t i) const {
    return static_cast<const Node *>(nodes_.p)[i];
  }
  const Node &leaf(int32_t i) const {
    return node(static_cast<const int32_t *>(leaves_.p)[i]);
  }
  const Group &group(int32_t g) const {
    return static_cast<const Group *>(groups_.p)[g];
  }
  // Enumerators use validated indices. Use find_chunk for request-supplied
  // indices.
  const Chunk *find_chunk(int32_t g, int32_t c) const {
    if (g < 0 || g >= group_count_ || c < 0 || c >= leaf_count_) return nullptr;
    return &chunk(g, c);
  }
  const Chunk &chunk(int32_t g, int32_t c) const {
    return static_cast<const Chunk *>(chunks_.p)[size_t(g) * leaf_count_ + c];
  }

 private:
  struct Pages {
    void *p = nullptr;
    size_t size = 0;
    ailego::MemoryLimitPool::WorkspaceBuffer *workspace = nullptr;
  };
  [[nodiscard]] Status acquire(Pages &, size_t count, size_t width);
  [[nodiscard]] Status open_impl(Input, std::optional<size_t>);
  void release(Pages &) noexcept;
  void release_plan(size_t bytes) noexcept;
  size_t planned_ = 0;
  Range arrow_schema_key_, arrow_schema_value_, key_values_, created_by_;
  uint64_t footer_start_ = 0;
  uint32_t key_value_count_ = 0;
  mutable std::atomic<size_t> visitor_bytes_{0};
  Pages nodes_, leaves_, groups_, chunks_, buffer_;
  size_t limit_ = 0, live_ = 0, peak_ = 0, page_ = 0;
  int32_t node_count_ = 0, leaf_count_ = 0, group_count_ = 0;
  int64_t rows_ = 0;
};
}  // namespace zvec::detail
