// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "db/index/storage/parquet_footer_directory.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <zvec/ailego/io/file.h>

namespace zvec::detail {
namespace {
using Directory = ParquetFooterDirectory;
using Input = Directory::Input;
using Node = Directory::Node;
using Chunk = Directory::Chunk;
using Range = Directory::Range;
using Code = Directory::Code;
using Status = Directory::Status;
constexpr size_t kWindow = 4096;
constexpr int kMaxDepth = 64;
enum Wire : uint8_t {
  Stop = 0,
  True = 1,
  False = 2,
  Byte = 3,
  I16 = 4,
  I32 = 5,
  I64 = 6,
  Double = 7,
  Binary = 8,
  List = 9,
  Set = 10,
  Map = 11,
  Struct = 12,
  Uuid = 13
};
constexpr bool IsWire(uint8_t t) {
  return t >= True && t <= Uuid;
}
struct Seq {
  uint8_t type;
  uint32_t count;
};
struct Field {
  int16_t id;
  uint8_t type;
};

// FNV-1a is a prefilter. A candidate always undergoes exact byte comparison.
constexpr uint32_t kNameSeed = 2166136261u;
uint32_t HashNameBytes(uint32_t hash, const uint8_t *bytes,
                       size_t size) noexcept {
  for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 16777619u;
  return hash;
}
uint32_t FinishNameHash(uint32_t hash) noexcept {
  return hash ? hash : 1;
}

class Cursor {
 public:
  Cursor(Input f, uint64_t begin, uint64_t end, uint8_t *buffer)
      : file_(f), begin_(begin), end_(end), pos_(begin), buf_(buffer) {}
  uint64_t pos() const {
    return pos_;
  }
  uint64_t remaining() const {
    return end_ - pos_;
  }
  Status error() const {
    return error_;
  }

  [[nodiscard]] bool expect(bool ok, const char *message,
                            Code code = Code::invalid) {
    if (!ok) error_ = {code, message};
    return ok;
  }
  [[nodiscard]] bool seek(uint64_t pos) {
    if (!expect(pos >= begin_ && pos <= end_, "seek outside footer"))
      return false;
    pos_ = pos;
    return true;
  }
  [[nodiscard]] bool skip_bytes(uint64_t n) {
    if (!expect(n <= remaining(), "truncated wire value")) return false;
    pos_ += n;
    return true;
  }
  [[nodiscard]] bool u8(uint8_t &out) {
    if (!expect(remaining() != 0, "truncated footer")) return false;
    if (!cached_ || pos_ < base_ || pos_ - base_ >= cached_) {
      base_ = pos_;
      cached_ = std::min<uint64_t>(kWindow, remaining());
      if (!expect(file_.read_at(file_.context, base_, buf_, cached_),
                  "footer read failed", Code::io))
        return false;
    }
    out = buf_[pos_++ - base_];
    return true;
  }
  [[nodiscard]] bool var(int bits, uint64_t &out) {
    out = 0;
    for (int shift = 0; shift < bits; shift += 7) {
      uint8_t b;
      if (!u8(b)) return false;
      uint64_t payload = b & 127;
      if (bits - shift < 7 && !expect(payload < (uint64_t{1} << (bits - shift)),
                                      "varint exceeds wire type"))
        return false;
      out |= payload << shift;
      if (!(b & 128)) return true;
    }
    return expect(false, "unterminated varint");
  }
  [[nodiscard]] bool read_signed(int bits, int64_t &out) {
    uint64_t v;
    if (!var(bits, v)) return false;
    out = (v & 1) ? -1 - static_cast<int64_t>(v >> 1)
                  : static_cast<int64_t>(v >> 1);
    return true;
  }
  [[nodiscard]] bool count(uint32_t &out) {
    uint64_t n;
    if (!var(32, n) || !expect(n <= INT32_MAX, "negative/oversize length"))
      return false;
    out = static_cast<uint32_t>(n);
    return true;
  }
  [[nodiscard]] bool bytes(Range &range) {
    uint32_t n;
    if (!count(n)) return false;
    range = {pos_, n};
    return skip_bytes(n);
  }
  [[nodiscard]] bool sequence(Seq &seq) {
    uint8_t h;
    if (!u8(h)) return false;
    seq = {static_cast<uint8_t>(h & 15), static_cast<uint32_t>(h >> 4)};
    if (!expect(IsWire(seq.type), "invalid element type")) return false;
    if (seq.count == 15 && !count(seq.count)) return false;
    return expect(seq.count <= remaining(),
                  "list count exceeds remaining bytes");
  }
  [[nodiscard]] bool next(int16_t &previous, Field &out) {
    uint8_t header;
    if (!u8(header)) return false;
    if (!header) {
      out = {0, Stop};
      return true;
    }
    auto type = static_cast<uint8_t>(header & 15);
    if (!expect(IsWire(type), "invalid field type")) return false;
    auto delta = header >> 4;
    int64_t id = static_cast<int32_t>(previous) + delta;
    if (!delta && !read_signed(16, id)) return false;
    if (!expect(id >= INT16_MIN && id <= INT16_MAX, "field id overflow"))
      return false;
    previous = static_cast<int16_t>(id);
    out = {previous, type};
    return true;
  }
  // A bool in a struct is encoded in the field header. A collection
  // instead encodes each individual boolean as its own byte.
  [[nodiscard]] bool skip(uint8_t t, bool field, int depth = 0) {
    if (!expect(depth <= kMaxDepth, "Compact nesting exceeds configured limit",
                Code::unsupported))
      return false;
    uint64_t value;
    switch (t) {
      case True:
      case False: {
        if (field) return true;
        uint8_t b;
        return u8(b) && expect(b == True || b == False, "bad collection bool");
      }
      case Byte:
        return skip_bytes(1);
      case I16:
        return var(16, value);
      case I32:
        return var(32, value);
      case I64:
        return var(64, value);
      case Double:
        return skip_bytes(8);
      case Uuid:
        return skip_bytes(16);
      case Binary: {
        Range unused;
        return bytes(unused);
      }
      case List:
      case Set: {
        Seq seq;
        if (!sequence(seq)) return false;
        for (uint32_t i = 0; i < seq.count; ++i)
          if (!skip(seq.type, false, depth + 1)) return false;
        return true;
      }
      case Map: {
        uint32_t n;
        if (!count(n)) return false;
        if (!n) return true;
        uint8_t kv;
        if (!u8(kv)) return false;
        uint8_t k = kv >> 4, v = kv & 15;
        if (!expect(IsWire(k) && IsWire(v), "invalid map types") ||
            !expect(n <= remaining() / 2, "map length exceeds footer"))
          return false;
        for (uint32_t i = 0; i < n; ++i) {
          if (!skip(k, false, depth + 1) || !skip(v, false, depth + 1))
            return false;
        }
        return true;
      }
      case Struct: {
        int16_t last = 0;
        for (;;) {
          Field f;
          if (!next(last, f)) return false;
          if (f.type == Stop) return true;
          if (!skip(f.type, true, depth + 1)) return false;
        }
      }
    }
    return expect(false, "unrecognized Compact type");
  }
  [[nodiscard]] bool skip_range(uint8_t t, Range &out) {
    auto start = pos_;
    if (!skip(t, true)) return false;
    out = {start, pos_ - start};
    return true;
  }
  [[nodiscard]] bool is_arrow_schema_key(Range key, bool &match) {
    constexpr char expected[] = "ARROW:schema";
    char buffer[sizeof(expected) - 1];
    match = false;
    if (key.length != sizeof(buffer)) return true;
    if (!expect(
            file_.read_at(file_.context, key.offset, buffer, sizeof(buffer)),
            "metadata key read failed", Code::io))
      return false;
    match = std::memcmp(buffer, expected, sizeof(buffer)) == 0;
    return true;
  }
  [[nodiscard]] bool schema_name(Node &node) {
    if (!bytes(node.name)) return false;
    if (node.parent != 0) return true;
    // This also handles files without row groups. Never refill just for a hash.
    const auto offset = node.name.offset - base_;
    if (node.name.offset >= base_ && offset <= cached_ &&
        node.name.length <= cached_ - offset)
      node.name_fingerprint = FinishNameHash(HashNameBytes(
          kNameSeed, buf_ + offset, static_cast<size_t>(node.name.length)));
    return true;
  }

  [[nodiscard]] bool match_path_name(Range a, Node &node) {
    const auto b = node.name;
    // Names that straddled the schema pass's read window can be filled from
    // the first physical path, which must be verified against the schema.
    const bool fingerprint = node.parent == 0 && !node.name_fingerprint;
    uint32_t hash = kNameSeed;
    if (!expect(a.length == b.length, "column path mismatch")) return false;
    uint8_t x[128], y[128];
    for (uint64_t i = 0; i < a.length;) {
      auto n = static_cast<size_t>(std::min<uint64_t>(sizeof x, a.length - i));
      if (!expect(file_.read_at(file_.context, a.offset + i, x, n) &&
                      file_.read_at(file_.context, b.offset + i, y, n),
                  "schema path read failed", Code::io))
        return false;
      if (!expect(std::memcmp(x, y, n) == 0, "column path mismatch"))
        return false;
      if (fingerprint) hash = HashNameBytes(hash, x, n);
      i += n;
    }
    if (fingerprint) node.name_fingerprint = FinishNameHash(hash);
    return true;
  }

 private:
  Input file_;
  Status error_;
  uint64_t begin_, end_, pos_, base_ = 0;
  size_t cached_ = 0;
  uint8_t *buf_;
};

template <class Callback>
[[nodiscard]] bool Fields(Cursor &c, Callback consume) {
  int16_t previous = 0;
  for (;;) {
    Field f;
    if (!c.next(previous, f)) return false;
    if (f.type == Stop) return true;
    if (!consume(f)) return false;
  }
}
[[nodiscard]] bool Type(Cursor &c, Field f, uint8_t type) {
  return c.expect(f.type == type, "wrong type for known field");
}
[[nodiscard]] bool Mark(Cursor &c, uint32_t &seen, int id) {
  const auto bit = uint32_t{1} << id;
  if (!c.expect(!(seen & bit), "duplicate recognized field")) return false;
  seen |= bit;
  return true;
}
[[nodiscard]] bool Int32(Cursor &c, Field f, int32_t &out) {
  int64_t wide;
  if (!Type(c, f, I32) || !c.read_signed(32, wide)) return false;
  out = static_cast<int32_t>(wide);
  return true;
}
[[nodiscard]] bool Int64(Cursor &c, Field f, int64_t &out) {
  return Type(c, f, I64) && c.read_signed(64, out);
}
[[nodiscard]] bool TypedList(Cursor &c, Field f, uint8_t type, Seq &seq) {
  return Type(c, f, List) && c.sequence(seq) &&
         c.expect(seq.type == type, "wrong type in Parquet list");
}
// Included in the Compact reader so annotation fields use its bounded cursor.
bool ReadLogical(Cursor &c, Node &node) {
  bool present = false;
  return Fields(
             c,
             [&](Field member) -> bool {
               if (!c.expect(!present && member.id > 0,
                             "invalid LogicalType union"))
                 return false;
               present = true;
               node.logical_tag = member.id;
               if (member.id > 15 || member.id == 9)
                 return c.skip(member.type, true);
               if (!Type(c, member, Struct)) return false;

               const int tag = member.id;
               const bool has_parameters =
                   tag == 5 || tag == 7 || tag == 8 || tag == 10;
               uint32_t seen = 0;
               if (!Fields(c, [&](Field parameter) -> bool {
                     if (parameter.id < 1 || parameter.id > 2 ||
                         !has_parameters)
                       return c.skip(parameter.type, true);
                     const auto bit = uint32_t{1} << parameter.id;
                     if (!c.expect(!(seen & bit), "duplicate recognized field"))
                       return false;
                     seen |= bit;

                     if (tag == 5) {
                       int32_t value;
                       if (!Int32(c, parameter, value)) return false;
                       if (parameter.id == 1) {
                         node.logical_scale = value;
                       } else {
                         node.logical_precision = value;
                       }
                     } else if (tag == 10 && parameter.id == 1) {
                       uint8_t width;
                       if (!Type(c, parameter, Byte) || !c.u8(width))
                         return false;
                       node.int_width = width;
                     } else if ((tag == 7 || tag == 8) && parameter.id == 2) {
                       if (!Type(c, parameter, Struct)) return false;
                       bool has_unit = false;
                       if (!Fields(c,
                                   [&](Field unit) -> bool {
                                     if (!c.expect(!has_unit && unit.id > 0,
                                                   "invalid TimeUnit union"))
                                       return false;
                                     has_unit = true;
                                     node.time_unit = unit.id;
                                     if (unit.id <= 3 && !Type(c, unit, Struct))
                                       return false;
                                     // Consume this marker, including any
                                     // future fields.
                                     return c.skip(unit.type, true);
                                   }) ||
                           !c.expect(has_unit, "missing TimeUnit"))
                         return false;
                     } else {
                       if (!c.expect(parameter.type == True ||
                                         parameter.type == False,
                                     "invalid boolean annotation"))
                         return false;
                       if (tag == 10) {
                         node.int_signed = parameter.type == True;
                       } else {
                         node.adjusted_to_utc = parameter.type == True;
                       }
                     }
                     return true;
                   }))
                 return false;
               return !has_parameters ||
                      c.expect(seen == 6, "incomplete logical annotation");
             }) &&
         c.expect(present, "empty LogicalType union");
}
[[nodiscard]] bool ReadNode(Cursor &c, Node &n) {
  uint32_t seen = 0;
  if (!Fields(c, [&](Field f) {
        if (f.id >= 1 && f.id <= 10 && !Mark(c, seen, f.id)) return false;
        switch (f.id) {
          case 1:
            return Int32(c, f, n.physical_type) &&
                   c.expect(n.physical_type >= 0 && n.physical_type <= 7,
                            "invalid physical type");
          case 2:
            return Int32(c, f, n.type_length);
          case 3:
            return Int32(c, f, n.repetition) &&
                   c.expect(n.repetition >= 0 && n.repetition <= 2,
                            "invalid repetition");
          case 4:
            return Type(c, f, Binary) && c.schema_name(n);
          case 5:
            return Int32(c, f, n.num_children) &&
                   c.expect(n.num_children >= 0, "negative child count");
          case 6:
            return Int32(c, f, n.converted_type);
          case 7:
            n.has_scale = true;
            return Int32(c, f, n.scale);
          case 8:
            n.has_precision = true;
            return Int32(c, f, n.precision);
          case 9:
            n.has_field_id = true;
            return Int32(c, f, n.field_id);
          case 10: {
            uint64_t start = c.pos();
            if (!Type(c, f, Struct) || !ReadLogical(c, n)) return false;
            n.logical_type = {start, c.pos() - start};
            return true;
          }
          default:
            return c.skip(f.type, true);
        }
      }))
    return false;
  if (!c.expect(seen & (1u << 4), "missing schema node name")) return false;
  if (n.physical_type < 0)
    return c.expect(n.num_children >= 0, "group missing children count");
  return c.expect(n.num_children <= 0, "primitive has children") &&
         c.expect(n.physical_type != 7 || n.type_length > 0,
                  "invalid fixed width");
}
[[nodiscard]] bool CheckPath(Cursor &c, Field f, Node *nodes, Node &leaf) {
  Seq seq;
  if (!TypedList(c, f, Binary, seq)) return false;
  Node *path[kMaxDepth];
  uint32_t depth = 0;
  for (auto *n = &leaf; n->parent >= 0; n = nodes + n->parent) {
    if (!c.expect(depth < kMaxDepth, "schema path exceeds depth")) return false;
    path[depth++] = n;
  }
  if (!c.expect(seq.count == depth, "column path length mismatch"))
    return false;
  while (depth) {
    Range name;
    if (!c.bytes(name) || !c.match_path_name(name, *path[--depth]))
      return false;
  }
  return true;
}
[[nodiscard]] bool ReadColumnMeta(Cursor &c, Node *nodes, Node &leaf,
                                  Chunk &out) {
  uint32_t seen = 0;
  if (!Fields(c, [&](Field f) {
        if (f.id >= 1 && f.id <= 17 && !Mark(c, seen, f.id)) return false;
        switch (f.id) {
          case 1:
            return Int32(c, f, out.physical_type);
          case 2: {
            Seq seq;
            if (!TypedList(c, f, I32, seq)) return false;
            for (uint32_t i = 0; i < seq.count; ++i) {
              int64_t value;
              if (!c.read_signed(32, value)) return false;
            }
            return true;
          }
          case 3:
            return CheckPath(c, f, nodes, leaf);
          case 4:
            return Int32(c, f, out.codec) &&
                   c.expect(out.codec >= 0 && out.codec <= 7,
                            "unknown compression codec");
          case 5:
            return Int64(c, f, out.num_values);
          case 6:
            return Int64(c, f, out.total_uncompressed_size);
          case 7:
            return Int64(c, f, out.total_compressed_size);
          case 9:
            return Int64(c, f, out.data_page_offset);
          case 11:
            if (!Int64(c, f, out.dictionary_page_offset)) return false;
            // Some older writers encode an absent dictionary with a zero
            // offset.
            if (!out.dictionary_page_offset) {
              out.dictionary_page_offset = -1;
              return true;
            }
            return c.expect(out.dictionary_page_offset >= 4,
                            "invalid dictionary offset");
          case 12:
            return Type(c, f, Struct) && c.skip_range(f.type, out.statistics);
          case 13:
            return Type(c, f, List) && c.skip_range(f.type, out.encoding_stats);
          default:
            return c.skip(f.type, true);
        }
      }))
    return false;
  constexpr uint32_t required = 0xfeu | (1u << 9);
  return c.expect((seen & required) == required,
                  "missing required column metadata") &&
         c.expect(out.num_values >= 0 && out.total_compressed_size >= 0 &&
                      out.total_uncompressed_size >= 0,
                  "negative column sizes") &&
         c.expect(out.physical_type == leaf.physical_type,
                  "physical type differs from schema");
}
[[nodiscard]] bool Extent(Cursor &c, int64_t start, int64_t length,
                          uint64_t footer) {
  return c.expect(start >= 4 && length >= 0 && uint64_t(start) <= footer &&
                      uint64_t(length) <= footer - uint64_t(start),
                  "column/index range outside data");
}
[[nodiscard]] bool IndexExtent(Cursor &c, int64_t start, int32_t length,
                               uint32_t seen, int a, int b, uint64_t footer) {
  bool has_offset = (seen & (1u << a)) != 0,
       has_length = (seen & (1u << b)) != 0;
  return c.expect(has_offset == has_length, "incomplete index location") &&
         (!has_offset || Extent(c, start, length, footer));
}
[[nodiscard]] bool ReadChunk(Cursor &c, Node *nodes, Node &leaf, Chunk &out,
                             uint64_t footer) {
  uint32_t seen = 0;
  if (!Fields(c, [&](Field f) {
        if (f.id >= 1 && f.id <= 9 && !Mark(c, seen, f.id)) return false;
        switch (f.id) {
          case 1: {
            Range name;
            return Type(c, f, Binary) && c.bytes(name) &&
                   c.expect(name.length == 0, "external column file",
                            Code::unsupported);
          }
          case 2: {
            int64_t value;
            return Int64(c, f, value) &&
                   c.expect(value >= 0, "negative column file offset");
          }
          case 3:
            return Type(c, f, Struct) && ReadColumnMeta(c, nodes, leaf, out);
          case 4:
            return Int64(c, f, out.offset_index_offset);
          case 5:
            return Int32(c, f, out.offset_index_length);
          case 6:
            return Int64(c, f, out.column_index_offset);
          case 7:
            return Int32(c, f, out.column_index_length);
          case 8:
          case 9:
            return c.expect(false, "encrypted chunk", Code::unsupported);
          default:
            return c.skip(f.type, true);
        }
      }))
    return false;
  const int64_t first = out.dictionary_page_offset < 0
                            ? out.data_page_offset
                            : out.dictionary_page_offset;
  if (!c.expect((seen & 12) == 12, "missing column chunk offset/metadata") ||
      !Extent(c, first, out.total_compressed_size, footer) ||
      !c.expect(out.data_page_offset >= first, "dictionary follows data page"))
    return false;
  const auto displacement = uint64_t(out.data_page_offset - first);
  return c.expect(displacement <= uint64_t(out.total_compressed_size),
                  "data page outside column chunk") &&
         c.expect(out.num_values == 0 ||
                      displacement < uint64_t(out.total_compressed_size),
                  "positive values but no data page") &&
         IndexExtent(c, out.offset_index_offset, out.offset_index_length, seen,
                     4, 5, footer) &&
         IndexExtent(c, out.column_index_offset, out.column_index_length, seen,
                     6, 7, footer);
}
template <typename Visit>
[[nodiscard]] bool ReadKeyValues(Cursor &c, Field f, Visit visit) {
  Seq entries{};
  if (!TypedList(c, f, Struct, entries)) return false;
  for (uint32_t i = 0; i < entries.count; ++i) {
    Range key, value;
    uint32_t seen = 0;
    if (!Fields(c,
                [&](Field field) {
                  if (field.id != 1 && field.id != 2)
                    return c.skip(field.type, true);
                  return Mark(c, seen, field.id) && Type(c, field, Binary) &&
                         c.bytes(field.id == 1 ? key : value);
                }) ||
        !c.expect((seen & 2) != 0, "metadata entry without key"))
      return false;
    if (!visit(key, value)) return false;
  }
  return true;
}
}  // namespace
uint32_t ParquetFooterDirectory::NameFingerprint(
    std::string_view name) noexcept {
  return FinishNameHash(HashNameBytes(
      kNameSeed, reinterpret_cast<const uint8_t *>(name.data()), name.size()));
}

int32_t ParquetFooterDirectory::top_level_node(int32_t ordinal) const {
  if (ordinal < 0 || !node_count_ || ordinal >= node(0).num_children) return -1;
  const auto *nodes = static_cast<const Node *>(nodes_.p);
  auto *found = std::lower_bound(
      nodes + 1, nodes + node_count_, ordinal,
      [](const Node &n, int32_t k) { return n.top_level < k; });
  return static_cast<int32_t>(found - nodes);
}

Status ParquetFooterDirectory::visit_key_values(Input file, void *context,
                                                KeyValueVisitor visit) const
    try {
  if (!has_key_value_metadata()) return {};
  if (!file.read_at || !visit || key_values_.offset > file.size ||
      key_values_.length > file.size - key_values_.offset)
    return {Code::invalid, "invalid metadata visitor or input range"};
  // One ephemeral, globally admitted window per visitor. Reserve local room
  // for the window before mapping, also when several projections run at once.
  ParquetFooterDirectory scratch;
  scratch.page_ = page_;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t window = (kWindow + page_ - 1) / page_ * page_;
  const size_t bytes =
      window +
      (pool.capacity() ? sizeof(ailego::MemoryLimitPool::WorkspaceBuffer) : 0);
  if (bytes > limit_ - live_ ||
      (pool.capacity() && bytes > pool.native_allocation_limit(live_)))
    return {Code::too_large,
            "footer metadata window exceeds native allocation limit"};
  size_t others = visitor_bytes_.load(std::memory_order_relaxed);
  do {
    if (others > limit_ - live_ - bytes)
      return {Code::busy, "footer metadata windows in use"};
  } while (!visitor_bytes_.compare_exchange_weak(others, others + bytes,
                                                 std::memory_order_relaxed));
  struct WindowOwner {
    ParquetFooterDirectory &window;
    std::atomic<size_t> &visitors;
    size_t reservation;
    ~WindowOwner() {
      window.reset();
      if (!window.live_bytes())
        visitors.fetch_sub(reservation, std::memory_order_relaxed);
    }
  } owner{scratch, visitor_bytes_, bytes};
  scratch.limit_ = bytes;
  auto allocation = scratch.acquire(scratch.buffer_, kWindow, 1);
  if (!allocation.ok()) return allocation;
  const auto end = key_values_.offset + key_values_.length;
  Cursor c(file, key_values_.offset, end,
           static_cast<uint8_t *>(scratch.buffer_.p));
  if (!ReadKeyValues(c, {5, List},
                     [&](Range key, Range value) {
                       return c.expect(visit(context, key, value),
                                       "metadata visitor stopped", Code::io);
                     }) ||
      !c.expect(c.pos() == end, "trailing key/value metadata"))
    return c.error();
  return {};
} catch (const std::bad_alloc &) {
  return {Code::out_of_memory,
          "allocation failed reading Parquet key/value metadata"};
} catch (...) {
  return {Code::io, "error reading Parquet key/value metadata"};
}

void ParquetFooterDirectory::release_plan(size_t bytes) noexcept {
  if (!bytes) return;
  ailego::MemoryLimitPool::get_instance().release_workspace_plan(bytes);
  planned_ -= bytes;
}

Status ParquetFooterDirectory::acquire(Pages &pages, size_t count,
                                       size_t width) {
  if (!count) return {};
  if (width > SIZE_MAX / count)
    return {Code::too_large, "directory size overflow"};
  size_t bytes = count * width;
  if (bytes > SIZE_MAX - (page_ - 1))
    return {Code::too_large, "page rounding overflow"};
  bytes = (bytes + page_ - 1) / page_ * page_;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const bool managed = pool.capacity() != 0;
  const size_t descriptor =
      managed ? sizeof(ailego::MemoryLimitPool::WorkspaceBuffer) : 0;
  if (bytes > SIZE_MAX - descriptor || bytes + descriptor > limit_ - live_)
    return {Code::too_large, "footer backing exceeds limit"};
  const size_t charge = bytes + descriptor;
  if (managed) {
    if (charge > pool.native_allocation_limit(live_))
      return {Code::too_large, "footer exceeds native allocation limit"};
    // Convert logical credit into actual registered backing. Both steps
    // use the process ledger. Only the allocator may authorize a mapping.
    release_plan(std::min(planned_, charge));
    ailego::MemoryLimitPool::WorkspaceBuffer *workspace = nullptr;
    if (planned_) {
      // Other opens may hold their own estimates. Do not wait while holding
      // surplus credit that another operation could use.
      ailego::MemoryLimitPool::ScopedNoAdmissionWait no_wait;
      workspace = pool.try_acquire_workspace_buffer(bytes);
    }
    if (!workspace) {
      // Let required work use all headroom reserved by the estimate.
      release_plan(planned_);
      workspace = pool.try_acquire_workspace_buffer(bytes);
    }
    if (!workspace) return {Code::busy, "cannot acquire footer workspace"};
    pages = {workspace->data, workspace->bytes, workspace};
  } else {
    void *data = ailego::File::MemoryMap(bytes, 0);
    if (!data) return {Code::out_of_memory, "cannot map footer workspace"};
    pages = {data, bytes, nullptr};
  }
  live_ += charge;
  peak_ = std::max(peak_, live_);
  return {};
}

void ParquetFooterDirectory::release(Pages &pages) noexcept {
  if (!pages.p) return;
  const size_t descriptor = pages.workspace ? sizeof(*pages.workspace) : 0;
  // The process pool retains the registration and charge on OS unmap failure.
  // Never publish a reclaimed local allocation that is still accessible.
  bool unmapped =
      pages.workspace
          ? ailego::MemoryLimitPool::get_instance().release_workspace_buffer(
                pages.workspace)
          : ailego::File::TryMemoryUnmap(pages.p, pages.size);
  if (!unmapped) return;
  live_ -= pages.size + descriptor;
  pages = {};
}
void ParquetFooterDirectory::reset() noexcept {
  release(buffer_);
  release(chunks_);
  release(groups_);
  release(leaves_);
  release(nodes_);
  release_plan(planned_);
  node_count_ = leaf_count_ = group_count_ = 0;
  rows_ = 0;
  arrow_schema_key_ = arrow_schema_value_ = key_values_ = created_by_ = {};
  footer_start_ = 0;
  key_value_count_ = 0;
}
ParquetFooterDirectory::~ParquetFooterDirectory() {
  reset();
}
Status ParquetFooterDirectory::open(Input file, size_t capacity,
                                    std::optional<size_t> estimate) {
  reset();
  if (live_) return {Code::io, "could not unmap prior footer workspace"};
  peak_ = 0;
  limit_ = capacity;
  page_ = ailego::MemoryLimitPool::page_buffer_size();
  const auto open = [&]() -> Status {
    // read_at is an external callback and can throw. Compact parser errors
    // propagate as Status and never enter this exception boundary.
    try {
      return open_impl(file, estimate);
    } catch (const std::bad_alloc &) {
      return {Code::out_of_memory, "allocation failed opening Parquet footer"};
    } catch (...) {
      return {Code::io, "error opening Parquet footer"};
    }
  }();
  if (!open.ok()) {
    reset();
    return open;
  }
  release(buffer_);
  release_plan(planned_);
  if (buffer_.p) {
    reset();
    return {Code::io, "could not unmap footer input window"};
  }
  return {};
}

Status ParquetFooterDirectory::open_impl(Input file,
                                         std::optional<size_t> estimate) {
  if (!file.read_at || file.size < 12)
    return {Code::invalid, "invalid Parquet input"};
  uint8_t magic[4], trailer[8];
  if (!file.read_at(file.context, 0, magic, sizeof(magic)) ||
      !file.read_at(file.context, file.size - sizeof(trailer), trailer,
                    sizeof(trailer))) {
    return {Code::io, "missing trailer"};
  }
  if (std::memcmp(trailer + 4, "PARE", 4) == 0)
    return {Code::unsupported, "encrypted footer"};
  if (std::memcmp(magic, "PAR1", 4) || std::memcmp(trailer + 4, "PAR1", 4))
    return {Code::invalid, "invalid Parquet magic"};
  const uint32_t footer_length =
      uint32_t(trailer[0]) | (uint32_t(trailer[1]) << 8) |
      (uint32_t(trailer[2]) << 16) | (uint32_t(trailer[3]) << 24);
  if (!footer_length || footer_length > file.size - 12)
    return {Code::invalid, "invalid footer length"};

  const size_t encoded_length = footer_length;
  constexpr size_t kEstimateBase = 64 * 1024;
  constexpr size_t kEstimateMultiplier = 4;
  const size_t default_estimate =
      encoded_length > (SIZE_MAX - kEstimateBase) / kEstimateMultiplier
          ? SIZE_MAX
          : size_t(footer_length) * kEstimateMultiplier + kEstimateBase;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  planned_ = pool.try_reserve_available_workspace_plan(
      std::min(limit_, estimate.value_or(default_estimate)));

  const uint64_t end = file.size - 8;
  const uint64_t start = end - footer_length;
  footer_start_ = start;
  auto allocation = acquire(buffer_, kWindow, 1);
  if (!allocation.ok()) return allocation;
  Cursor c(file, start, end, static_cast<uint8_t *>(buffer_.p));
  uint64_t schema_at = 0;
  uint64_t groups_at = 0;
  uint32_t seen = 0;
  if (!Fields(c,
              [&](Field f) -> bool {
                if (f.id >= 1 && f.id <= 9 && !Mark(c, seen, f.id))
                  return false;
                switch (f.id) {
                  case 1: {
                    int32_t version = 0;
                    return Int32(c, f, version) &&
                           c.expect(version == 1 || version == 2,
                                    "unsupported metadata version",
                                    Code::unsupported);
                  }
                  case 2:
                    if (!Type(c, f, List)) return false;
                    schema_at = c.pos();
                    return c.skip(f.type, true);
                  case 3:
                    return Int64(c, f, rows_) &&
                           c.expect(rows_ >= 0, "negative file row count");
                  case 4:
                    if (!Type(c, f, List)) return false;
                    groups_at = c.pos();
                    return c.skip(f.type, true);
                  case 5: {
                    const auto first = c.pos();
                    if (!ReadKeyValues(c, f, [&](Range key, Range value) {
                          ++key_value_count_;
                          if (arrow_schema_key_.offset) return true;
                          bool match = false;
                          if (!c.is_arrow_schema_key(key, match)) return false;
                          if (match) {
                            arrow_schema_key_ = key;
                            arrow_schema_value_ = value;
                          }
                          return true;
                        }))
                      return false;
                    key_values_ = {first, c.pos() - first};
                    return true;
                  }
                  case 6:
                    return Type(c, f, Binary) && c.bytes(created_by_);
                  case 8:
                  case 9:
                    return c.expect(false, "encrypted metadata",
                                    Code::unsupported);
                  default:
                    return c.skip(f.type, true);
                }
              }) ||
      !c.expect((seen & 30) == 30 && c.pos() == end,
                "missing required file metadata or trailing bytes")) {
    return c.error();
  }

  Seq schema{};
  if (!c.seek(schema_at) || !TypedList(c, {2, List}, Struct, schema) ||
      !c.expect(schema.count > 0, "missing schema root")) {
    return c.error();
  }
  node_count_ = static_cast<int32_t>(schema.count);
  allocation = acquire(nodes_, schema.count, sizeof(Node));
  if (!allocation.ok()) return allocation;
  allocation = acquire(leaves_, schema.count, sizeof(int32_t));
  if (!allocation.ok()) return allocation;

  auto *nodes = static_cast<Node *>(nodes_.p);
  auto *leaves = static_cast<int32_t *>(leaves_.p);
  struct Level {
    int32_t node, remaining;
  };
  Level tree[kMaxDepth];
  int depth = 0;
  int32_t top_level = -1;
  auto close_groups = [&] {
    while (depth && tree[depth - 1].remaining == 0) {
      auto &group_node = nodes[tree[--depth].node];
      group_node.leaf_count = leaf_count_ - group_node.first_leaf;
    }
  };
  for (int32_t i = 0; i < node_count_; ++i) {
    close_groups();
    if (!c.expect(i == 0 || depth > 0, "multiple roots")) return c.error();
    auto &node = *new (nodes + i) Node();
    node.first_leaf = leaf_count_;
    if (depth) node.parent = tree[depth - 1].node;
    if (!ReadNode(c, node)) return c.error();
    if (i == 0) {
      if (!c.expect(node.physical_type < 0 && node.repetition != 2,
                    "invalid root")) {
        return c.error();
      }
    } else {
      if (!c.expect(node.repetition >= 0, "missing field repetition"))
        return c.error();
      auto &parent = tree[depth - 1];
      --parent.remaining;
      if (!node.parent) ++top_level;
      node.top_level = top_level;
      node.max_definition_level =
          nodes[node.parent].max_definition_level + (node.repetition != 0);
      node.max_repetition_level =
          nodes[node.parent].max_repetition_level + (node.repetition == 2);
    }
    if (node.physical_type >= 0) {
      node.leaf_count = 1;
      new (leaves + leaf_count_++) int32_t(i);
    } else if (node.num_children) {
      if (!c.expect(node.num_children <= node_count_ - 1 - i,
                    "schema child count exceeds remaining nodes") ||
          !c.expect(depth < kMaxDepth, "schema exceeds depth limit",
                    Code::unsupported)) {
        return c.error();
      }
      tree[depth++] = {i, node.num_children};
    }
  }
  close_groups();
  if (!c.expect(depth == 0, "missing schema children")) return c.error();

  Seq groups{};
  if (!c.seek(groups_at) || !TypedList(c, {4, List}, Struct, groups))
    return c.error();
  group_count_ = static_cast<int32_t>(groups.count);
  if (leaf_count_ && uint64_t(groups.count) > SIZE_MAX / size_t(leaf_count_))
    return {Code::too_large, "directory entry count overflow"};
  allocation = acquire(groups_, groups.count, sizeof(Group));
  if (!allocation.ok()) return allocation;
  allocation =
      acquire(chunks_, size_t(groups.count) * leaf_count_, sizeof(Chunk));
  if (!allocation.ok()) return allocation;

  auto *chunks = static_cast<Chunk *>(chunks_.p);
  int64_t total_rows = 0;
  for (int32_t g = 0; g < group_count_; ++g) {
    auto &group = *new (static_cast<Group *>(groups_.p) + g) Group();
    group.first_row = total_rows;
    uint32_t mask = 0;
    if (!Fields(c,
                [&](Field f) -> bool {
                  if (f.id >= 1 && f.id <= 7 && !Mark(c, mask, f.id))
                    return false;
                  switch (f.id) {
                    case 1: {
                      Seq cols{};
                      if (!TypedList(c, f, Struct, cols) ||
                          !c.expect(
                              cols.count == static_cast<uint32_t>(leaf_count_),
                              "row-group leaf count mismatch")) {
                        return false;
                      }
                      for (int32_t k = 0; k < leaf_count_; ++k) {
                        auto &entry =
                            *new (chunks + size_t(g) * leaf_count_ + k) Chunk();
                        if (!ReadChunk(c, nodes, nodes[leaves[k]], entry,
                                       start))
                          return false;
                      }
                      return true;
                    }
                    case 2: {
                      int64_t bytes = 0;
                      return Int64(c, f, bytes) &&
                             c.expect(bytes >= 0, "negative row group size");
                    }
                    case 3:
                      return Int64(c, f, group.num_rows) &&
                             c.expect(group.num_rows >= 0,
                                      "negative row group count");
                    default:
                      return c.skip(f.type, true);
                  }
                }) ||
        !c.expect((mask & 14) == 14, "missing required row group fields") ||
        !c.expect(group.num_rows <= INT64_MAX - total_rows,
                  "row count overflow")) {
      return c.error();
    }
    total_rows += group.num_rows;
    for (int32_t k = 0; k < leaf_count_; ++k) {
      if (leaf(k).max_repetition_level == 0 &&
          !c.expect(chunk(g, k).num_values == group.num_rows,
                    "flat chunk value count mismatch")) {
        return c.error();
      }
    }
  }
  if (!c.expect(total_rows == rows_, "sum of row groups differs from footer"))
    return c.error();
  return {};
}

}  // namespace zvec::detail
