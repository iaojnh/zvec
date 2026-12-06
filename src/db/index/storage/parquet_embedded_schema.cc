// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "parquet_embedded_schema.h"
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <arrow/buffer.h>
#include <arrow/extension/json.h>
#include <arrow/extension/uuid.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>
#include <arrow/memory_pool.h>
#include <arrow/type.h>
#include <arrow/type_traits.h>
#include <arrow/util/base64.h>
#include <arrow/util/key_value_metadata.h>
#include "db/common/parquet_read_status.h"
#include "db/index/storage/parquet_file_metadata.h"

namespace zvec::detail {
namespace {

// Match Arrow IPC's verifier depth and wire-relative table work bound.
constexpr int kIpcMaxDepth = 128;
constexpr size_t kWireExpansion = 8;
constexpr std::string_view kExtensionName = "ARROW:extension:name";
constexpr std::string_view kExtensionMetadata = "ARROW:extension:metadata";

// Stable Schema.fbs union tags. Keep the verifier independent of private
// Arrow headers and of extension registry deserialization callbacks.
enum class WireType : uint8_t {
  kNull = 1,
  kInt,
  kFloat,
  kBinary,
  kUtf8,
  kBool,
  kDecimal,
  kDate,
  kTime,
  kTimestamp,
  kInterval,
  kList,
  kStruct,
  kUnion,
  kFixedBinary,
  kFixedList,
  kMap,
  kDuration,
  kLargeBinary,
  kLargeUtf8,
  kLargeList,
  kRunEndEncoded,
  kBinaryView,
  kUtf8View,
  kListView,
  kLargeListView,
};

int Base64Digit(uint8_t ch) {
  if (ch >= 'A' && ch <= 'Z') return ch - 'A';
  if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
  if (ch >= '0' && ch <= '9') return ch - '0' + 52;
  if (ch == '+') return 62;
  if (ch == '/') return 63;
  return -1;
}

arrow::Result<std::shared_ptr<arrow::Buffer>> DecodeBase64(
    const arrow::Buffer &encoded, arrow::MemoryPool *pool) {
  int64_t length = 0;
  // Arrow accepts the complete message before padding or a non-base64 byte.
  while (length < encoded.size() && Base64Digit(encoded.data()[length]) >= 0)
    ++length;
  const auto decoded_size = length / 4 * 3 + length % 4 * 6 / 8;
  ARROW_ASSIGN_OR_RAISE(auto result, arrow::AllocateBuffer(decoded_size, pool));
  auto *out = result->mutable_data();
  uint32_t bits = 0;
  int count = 0;
  for (int64_t i = 0; i < length; ++i) {
    bits = (bits << 6) | static_cast<uint32_t>(Base64Digit(encoded.data()[i]));
    count += 6;
    if (count >= 8) {
      count -= 8;
      *out++ = static_cast<uint8_t>(bits >> count);
    }
  }
  return std::shared_ptr<arrow::Buffer>(std::move(result));
}

struct Table {
  size_t start{0};
  size_t vtable{0};
  size_t vtable_size{0};
  size_t size{0};
};
struct Vector {
  size_t start{0};
  size_t size{0};
};

// Bounded, allocation-free reads of FlatBuffer fields in .fbs order.
class FlatBuffer {
 public:
  FlatBuffer(const uint8_t *data, size_t size) : data_(data), size_(size) {}
  bool ok() const {
    return ok_;
  }
  uint64_t read(size_t offset, size_t bytes) {
    if (offset % bytes || !fits(offset, bytes)) {
      ok_ = false;
      return 0;
    }
    uint64_t value = 0;
    for (size_t i = 0; i < bytes; ++i)
      value |= uint64_t{data_[offset + i]} << (i * 8);
    return value;
  }
  Table get_table(size_t offset) {
    if (!offset) return {};
    const auto delta = static_cast<int32_t>(read(offset, 4));
    const auto vtable = static_cast<int64_t>(offset) - delta;
    if (!delta || vtable < 0 || static_cast<uint64_t>(vtable) > size_) {
      ok_ = false;
      return {};
    }
    const size_t at = static_cast<size_t>(vtable);
    const size_t vtable_bytes = read(at, 2);
    const size_t object_bytes = read(at + 2, 2);
    if (vtable_bytes < 4 || vtable_bytes % 2 || object_bytes < 4 ||
        !fits(at, vtable_bytes) || !fits(offset, object_bytes)) {
      ok_ = false;
      return {};
    }
    return {offset, at, vtable_bytes, object_bytes};
  }
  uint64_t scalar(Table table, size_t field, size_t bytes,
                  uint64_t fallback = 0) {
    const auto offset = member(table, field, bytes);
    return offset ? read(offset, bytes) : fallback;
  }
  size_t read_offset(Table table, size_t field) {
    return pointer(member(table, field, 4));
  }
  Table child(Table table, size_t field) {
    return get_table(read_offset(table, field));
  }
  Vector get_vector(size_t offset, size_t element_bytes) {
    if (!offset) return {};
    const size_t length = read(offset, 4);
    if (offset + 4 > size_ || length > (size_ - offset - 4) / element_bytes) {
      ok_ = false;
      return {};
    }
    return {offset + 4, length};
  }
  Vector children(Table table, size_t field) {
    return get_vector(read_offset(table, field), 4);
  }
  Table element(Vector vector, size_t index) {
    if (index >= vector.size) {
      ok_ = false;
      return {};
    }
    return get_table(pointer(vector.start + index * 4));
  }
  std::string_view string(Table table, size_t field) {
    const auto offset = read_offset(table, field);
    if (!offset) return {};
    const size_t length = read(offset, 4);
    if (offset + 4 >= size_ || length >= size_ - offset - 4 ||
        data_[offset + 4 + length] != 0) {
      ok_ = false;
      return {};
    }
    return {reinterpret_cast<const char *>(data_ + offset + 4), length};
  }

 private:
  bool fits(size_t offset, size_t length) const {
    return offset <= size_ && length <= size_ - offset;
  }
  size_t pointer(size_t offset) {
    if (!offset) return 0;
    const size_t distance = read(offset, 4);
    if (!distance || !fits(offset, distance) || offset + distance == size_) {
      ok_ = false;
      return 0;
    }
    return offset + distance;
  }
  size_t member(Table table, size_t field, size_t bytes) {
    const size_t entry = 4 + field * 2;
    if (entry + 2 > table.vtable_size) return 0;
    const size_t offset = read(table.vtable + entry, 2);
    if (!offset) return 0;
    if (offset < 4 || offset > table.size || bytes > table.size - offset) {
      ok_ = false;
      return 0;
    }
    return table.start + offset;
  }
  const uint8_t *data_;
  size_t size_;
  bool ok_{true};
};

struct FieldView {
  WireType type;
  Table type_data;
  Table dictionary;
  Vector children;
  Vector metadata;
};

FieldView ReadField(FlatBuffer &wire, Table field) {
  return {static_cast<WireType>(wire.scalar(field, 2, 1)), wire.child(field, 3),
          wire.child(field, 4), wire.children(field, 5),
          wire.children(field, 6)};
}

struct ExtensionView {
  std::string_view name;
  std::string_view payload;
};

arrow::Status InvalidSchema() {
  return arrow::Status::Invalid("Malformed embedded Arrow IPC schema");
}

arrow::Result<ExtensionView> ReadMetadata(FlatBuffer &wire, Vector metadata,
                                          size_t &work) {
  if (metadata.size > work)
    return arrow::Status::NotImplemented(
        "Embedded Arrow schema exceeds metadata limit");
  work -= metadata.size;
  ExtensionView ext;
  bool named = false;
  bool has_payload = false;
  for (size_t i = 0; i < metadata.size; ++i) {
    const auto entry = wire.element(metadata, i);
    if (!entry.start || !wire.read_offset(entry, 0) ||
        !wire.read_offset(entry, 1))
      return InvalidSchema();
    const auto key = wire.string(entry, 0);
    const auto value = wire.string(entry, 1);
    if (key == kExtensionName && !named) {
      ext.name = value;
      named = true;
    }
    if (key == kExtensionMetadata && !has_payload) {
      ext.payload = value;
      has_payload = true;
    }
  }
  if (!wire.ok()) return InvalidSchema();
  return ext;
}

bool IntegerWidth(uint64_t width) {
  return width == 8 || width == 16 || width == 32 || width == 64;
}

bool TextType(WireType type) {
  return type == WireType::kUtf8 || type == WireType::kLargeUtf8 ||
         type == WireType::kUtf8View;
}

bool BinaryType(WireType type) {
  return type == WireType::kBinary || type == WireType::kLargeBinary ||
         type == WireType::kBinaryView;
}

bool ListType(WireType type) {
  return type == WireType::kList || type == WireType::kLargeList ||
         type == WireType::kFixedList;
}

bool CheckShape(const FieldView &f) {
  if (f.type == WireType::kStruct || f.type == WireType::kUnion) return true;
  if (f.type == WireType::kRunEndEncoded) return f.children.size == 2;
  if (ListType(f.type) || f.type == WireType::kListView ||
      f.type == WireType::kLargeListView || f.type == WireType::kMap)
    return f.children.size == 1;
  return f.children.size == 0;
}

arrow::Status CheckType(FlatBuffer &wire, const FieldView &f) {
  const auto data = f.type_data;
  switch (f.type) {
    case WireType::kInt:
      if (!IntegerWidth(wire.scalar(data, 0, 4))) return InvalidSchema();
      wire.scalar(data, 1, 1);
      break;
    case WireType::kFloat:
    case WireType::kInterval:
      if (wire.scalar(data, 0, 2) > 2) return InvalidSchema();
      break;
    case WireType::kDate:
      if (wire.scalar(data, 0, 2, 1) > 1) return InvalidSchema();
      break;
    case WireType::kTime: {
      const auto unit = wire.scalar(data, 0, 2, 1);
      const auto width = wire.scalar(data, 1, 4, 32);
      if (unit > 3 || (unit <= 1 ? width != 32 : width != 64))
        return InvalidSchema();
      break;
    }
    case WireType::kTimestamp:
      wire.string(data, 1);
      [[fallthrough]];
    case WireType::kDuration:
      if (wire.scalar(data, 0, 2, 1) > 3) return InvalidSchema();
      break;
    case WireType::kDecimal: {
      const auto precision = wire.scalar(data, 0, 4);
      wire.scalar(data, 1, 4);
      const auto width = wire.scalar(data, 2, 4, 128);
      const uint64_t max_precision = width == 32    ? 9
                                     : width == 64  ? 18
                                     : width == 128 ? 38
                                     : width == 256 ? 76
                                                    : 0;
      if (!precision || precision > max_precision) return InvalidSchema();
      break;
    }
    case WireType::kFixedBinary:
    case WireType::kFixedList:
      if (wire.scalar(data, 0, 4) >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        return InvalidSchema();
      break;
    case WireType::kMap: {
      wire.scalar(data, 0, 1);
      const auto map = ReadField(wire, wire.element(f.children, 0));
      if (map.type != WireType::kStruct || map.children.size != 2 ||
          wire.scalar(wire.element(map.children, 0), 1, 1))
        return InvalidSchema();
      break;
    }
    case WireType::kUnion: {
      const auto ids_at = wire.read_offset(data, 1);
      const auto ids = wire.get_vector(ids_at, 4);
      if (wire.scalar(data, 0, 2) > 1 || f.children.size > 128 ||
          (ids_at && ids.size != f.children.size))
        return InvalidSchema();
      for (size_t i = 0; i < ids.size; ++i)
        if (wire.read(ids.start + i * 4, 4) > 127) return InvalidSchema();
      break;
    }
    case WireType::kRunEndEncoded: {
      const auto ends = ReadField(wire, wire.element(f.children, 0));
      const auto width = wire.scalar(ends.type_data, 0, 4);
      if (ends.type != WireType::kInt || ends.dictionary.start ||
          !wire.scalar(ends.type_data, 1, 1) ||
          (width != 16 && width != 32 && width != 64))
        return InvalidSchema();
      break;
    }
    case WireType::kNull:
    case WireType::kBinary:
    case WireType::kUtf8:
    case WireType::kBool:
    case WireType::kList:
    case WireType::kStruct:
    case WireType::kLargeBinary:
    case WireType::kLargeUtf8:
    case WireType::kLargeList:
    case WireType::kBinaryView:
    case WireType::kUtf8View:
    case WireType::kListView:
    case WireType::kLargeListView:
      break;
    default:
      return InvalidSchema();
  }
  return wire.ok() ? arrow::Status::OK() : InvalidSchema();
}

arrow::Status CheckField(FlatBuffer &wire, Table table, int depth,
                         size_t &work) {
  if (!work || depth > kIpcMaxDepth)
    return arrow::Status::NotImplemented(
        "Embedded Arrow schema exceeds field or depth limit");
  --work;
  const auto f = ReadField(wire, table);
  wire.string(table, 0);
  wire.scalar(table, 1, 1);
  if (!table.start || !f.type_data.start || !CheckShape(f))
    return InvalidSchema();
  if (f.children.size > work)
    return arrow::Status::NotImplemented(
        "Embedded Arrow schema exceeds field limit");
  ARROW_RETURN_NOT_OK(CheckType(wire, f));
  if (f.dictionary.start) {
    const auto index = wire.child(f.dictionary, 1);
    if (!index.start || !IntegerWidth(wire.scalar(index, 0, 4)))
      return InvalidSchema();
    wire.scalar(index, 1, 1);
    wire.scalar(f.dictionary, 0, 8);
    wire.scalar(f.dictionary, 2, 1);
    wire.scalar(f.dictionary, 3, 2);
  }
  ARROW_ASSIGN_OR_RAISE(auto ext, ReadMetadata(wire, f.metadata, work));
  if (ext.name == "arrow.uuid") {
    if (f.type != WireType::kFixedBinary ||
        wire.scalar(f.type_data, 0, 4) != 16 || !ext.payload.empty() ||
        f.dictionary.start)
      return InvalidSchema();
  } else if (ext.name == "arrow.json") {
    if (!TextType(f.type) || f.dictionary.start) return InvalidSchema();
  }
  for (size_t i = 0; i < f.children.size; ++i)
    ARROW_RETURN_NOT_OK(
        CheckField(wire, wire.element(f.children, i), depth + 1, work));
  return wire.ok() ? arrow::Status::OK() : InvalidSchema();
}

// The open-time verifier only checks the wire representation. Decoding
// capabilities and extension registry checks are local to the selected field.
arrow::Status CheckProjectionSupport(FlatBuffer &wire, Table table,
                                     size_t &work) {
  if (!work)
    return arrow::Status::NotImplemented(
        "Embedded Arrow projection exceeds field limit");
  --work;
  const auto f = ReadField(wire, table);
  if (f.dictionary.start)
    return arrow::Status::NotImplemented(
        "Embedded Arrow dictionaries are outside bounded projection");
  if (f.type == WireType::kUnion || f.type == WireType::kRunEndEncoded)
    return arrow::Status::NotImplemented("Unsupported embedded Arrow IPC type ",
                                         static_cast<int>(f.type));
  ARROW_ASSIGN_OR_RAISE(auto ext, ReadMetadata(wire, f.metadata, work));
  if (!ext.name.empty() && ext.name != "arrow.uuid" &&
      ext.name != "arrow.json") {
    if (ext.name.size() > work)
      return arrow::Status::NotImplemented(
          "Embedded Arrow projection exceeds wire expansion limit");
    work -= ext.name.size();
    ailego::MemoryReservation lookup;
    bool registered = false;
    lookup.add_for_allocation<false>(ext.name.size() + 1, [&] {
      registered =
          static_cast<bool>(arrow::GetExtensionType(std::string(ext.name)));
    });
    if (registered)
      return arrow::Status::NotImplemented(
          "Unsupported embedded Arrow extension");
    // Arrow preserves unknown extension metadata on the storage field.
  }
  for (size_t i = 0; i < f.children.size; ++i)
    ARROW_RETURN_NOT_OK(
        CheckProjectionSupport(wire, wire.element(f.children, i), work));
  return wire.ok() ? arrow::Status::OK() : InvalidSchema();
}

struct SchemaView {
  size_t message_offset;
  size_t message_size;
  size_t fields_offset;
  size_t num_fields;
  size_t schema_metadata_offset;
};

arrow::Result<SchemaView> Verify(const arrow::Buffer &decoded) {
  const auto bytes = static_cast<size_t>(decoded.size());
  FlatBuffer frame(decoded.data(), bytes);
  const bool continuation =
      frame.read(0, 4) == std::numeric_limits<uint32_t>::max();
  const size_t prefix = continuation ? 8 : 4;
  const size_t metadata_size = frame.read(prefix - 4, 4);
  if (!frame.ok() || prefix > bytes || !metadata_size ||
      metadata_size > bytes - prefix ||
      metadata_size > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    return InvalidSchema();
  if (metadata_size > std::numeric_limits<size_t>::max() / kWireExpansion)
    return arrow::Status::NotImplemented(
        "Embedded Arrow metadata exceeds verifier address space");
  FlatBuffer wire(decoded.data() + prefix, metadata_size);
  const size_t root_offset = wire.read(0, 4);
  const auto root = wire.get_table(root_offset);
  const auto body_size = wire.scalar(root, 3, 8);
  const auto version = wire.scalar(root, 0, 2);
  if (!root.start || root_offset < 4 || wire.scalar(root, 1, 1) != 1 ||
      version < 3 || version > 4 || body_size > bytes - prefix - metadata_size)
    return InvalidSchema();
  const auto schema = wire.child(root, 2);
  const auto offset = wire.read_offset(schema, 1);
  const auto fields = wire.get_vector(offset, 4);
  if (!offset || !wire.ok()) return InvalidSchema();
  size_t work = metadata_size * kWireExpansion;
  for (const auto &metadata :
       {wire.children(root, 4), wire.children(schema, 2)}) {
    ARROW_ASSIGN_OR_RAISE(auto unused, ReadMetadata(wire, metadata, work));
    (void)unused;
  }
  wire.scalar(schema, 0, 2);
  wire.get_vector(wire.read_offset(schema, 3), 8);
  if (fields.size > work)
    return arrow::Status::NotImplemented(
        "Embedded Arrow schema exceeds field limit");
  for (size_t i = 0; i < fields.size; ++i)
    ARROW_RETURN_NOT_OK(CheckField(wire, wire.element(fields, i), 0, work));
  if (!wire.ok()) return InvalidSchema();
  return SchemaView{prefix, metadata_size, offset, fields.size,
                    wire.read_offset(schema, 2)};
}

std::shared_ptr<arrow::DataType> ByteType(WireType type) {
  switch (type) {
    case WireType::kBinary:
      return arrow::binary();
    case WireType::kLargeBinary:
      return arrow::large_binary();
    case WireType::kBinaryView:
      return arrow::binary_view();
    case WireType::kUtf8:
      return arrow::utf8();
    case WireType::kLargeUtf8:
      return arrow::large_utf8();
    case WireType::kUtf8View:
      return arrow::utf8_view();
    default:
      return nullptr;
  }
}

struct OwnedField {
  ailego::MemoryReservation memory;
  std::shared_ptr<arrow::Field> field;
};

bool AddEstimate(size_t bytes, size_t &estimate) {
  if (bytes > (std::numeric_limits<size_t>::max() - estimate) / 4) return false;
  estimate += bytes * 4;
  return true;
}

arrow::Result<size_t> OverlayEstimate(FlatBuffer &wire, const FieldView &field,
                                      const arrow::Field &inferred,
                                      size_t timezone_bytes,
                                      bool restore_children,
                                      size_t &remaining_wire_bytes) {
  // Arrow Field, Type and metadata cannot be allocated from a MemoryPool.
  // Reserve for the wrapper, vectors, copies of names/metadata and child refs.
  size_t estimate = 1024;
  if (!AddEstimate(inferred.name().size(), estimate) ||
      !AddEstimate(timezone_bytes, estimate) ||
      (restore_children &&
       !AddEstimate(field.children.size * sizeof(std::shared_ptr<arrow::Field>),
                    estimate)))
    return arrow::Status::OutOfMemory("Embedded Arrow field estimate overflow");
  if (timezone_bytes > remaining_wire_bytes)
    return arrow::Status::NotImplemented(
        "Embedded Arrow projection exceeds wire expansion limit");
  remaining_wire_bytes -= timezone_bytes;
  for (size_t i = 0; i < field.metadata.size; ++i) {
    const auto entry = wire.element(field.metadata, i);
    const auto key_bytes = wire.string(entry, 0).size();
    const auto value_bytes = wire.string(entry, 1).size();
    const auto copy_bytes = key_bytes + value_bytes;
    // Shared FlatBuffer offsets must not expand into arbitrarily many copies.
    if (copy_bytes > remaining_wire_bytes)
      return arrow::Status::NotImplemented(
          "Embedded Arrow projection exceeds wire expansion limit");
    remaining_wire_bytes -= copy_bytes;
    if (!AddEstimate(64, estimate) || !AddEstimate(key_bytes, estimate) ||
        !AddEstimate(value_bytes, estimate))
      return arrow::Status::OutOfMemory(
          "Embedded Arrow metadata estimate overflow");
  }
  if (field.metadata.size && inferred.metadata()) {
    const auto &existing = *inferred.metadata();
    for (int64_t i = 0; i < existing.size(); ++i) {
      if (!AddEstimate(64, estimate) ||
          !AddEstimate(existing.key(i).size(), estimate) ||
          !AddEstimate(existing.value(i).size(), estimate))
        return arrow::Status::OutOfMemory(
            "Embedded Arrow metadata estimate overflow");
    }
  }
  return estimate;
}

std::shared_ptr<const arrow::KeyValueMetadata> CombineMetadata(
    FlatBuffer &wire, Vector entries, const ExtensionView &extension,
    const std::shared_ptr<const arrow::KeyValueMetadata> &existing) {
  if (!entries.size) return existing;
  auto origin = std::make_shared<arrow::KeyValueMetadata>();
  origin->reserve(entries.size);
  bool skipped_name = false;
  bool skipped_payload = false;
  const bool known =
      extension.name == "arrow.uuid" || extension.name == "arrow.json";
  for (size_t i = 0; i < entries.size; ++i) {
    const auto entry = wire.element(entries, i);
    const auto key = wire.string(entry, 0);
    if (known && key == kExtensionName && !skipped_name) {
      skipped_name = true;
      continue;
    }
    if (known && key == kExtensionMetadata && !skipped_payload) {
      skipped_payload = true;
      continue;
    }
    origin->Append(std::string(key), std::string(wire.string(entry, 1)));
  }
  if (!origin->size()) return existing;
  return existing ? origin->Merge(*existing) : std::move(origin);
}

arrow::Result<std::shared_ptr<arrow::Field>> ApplyField(
    FlatBuffer &wire, Table table,
    const std::shared_ptr<arrow::Field> &inferred, size_t &remaining) {
  using Type = arrow::Type;
  const auto f = ReadField(wire, table);
  const auto type_id = inferred->type()->id();
  const bool nested =
      (type_id == Type::STRUCT && f.type == WireType::kStruct) ||
      ((type_id == Type::LIST || type_id == Type::LARGE_LIST) &&
       ListType(f.type));
  const bool restore_children =
      nested && inferred->type()->num_fields() > 0 &&
      f.children.size == static_cast<size_t>(inferred->type()->num_fields());
  const auto timezone = f.type == WireType::kTimestamp
                            ? wire.string(f.type_data, 1)
                            : std::string_view{};
  size_t work = f.metadata.size;
  ARROW_ASSIGN_OR_RAISE(auto ext, ReadMetadata(wire, f.metadata, work));
  const bool bytes_type =
      (TextType(f.type) && arrow::is_string_or_string_view(type_id)) ||
      (BinaryType(f.type) && arrow::is_binary_or_binary_view(type_id));
  const bool duration = f.type == WireType::kDuration && type_id == Type::INT64;
  const bool timestamp =
      f.type == WireType::kTimestamp && type_id == Type::TIMESTAMP &&
      !timezone.empty() &&
      static_cast<const arrow::TimestampType &>(*inferred->type()).timezone() ==
          "UTC";
  const bool decimal = f.type == WireType::kDecimal &&
                       type_id == Type::DECIMAL128 &&
                       wire.scalar(f.type_data, 2, 4, 128) == 256;
  if (!restore_children && !bytes_type && !duration && !timestamp && !decimal &&
      f.metadata.size == 0)
    return inferred;

  ARROW_ASSIGN_OR_RAISE(const auto estimate,
                        OverlayEstimate(wire, f, *inferred, timezone.size(),
                                        restore_children, remaining));

  ailego::MemoryReservation reservation;
  std::shared_ptr<OwnedField> owner;
  arrow::Status status;
  reservation.add_for_allocation<false>(estimate, [&] {
    auto type = inferred->type();
    if (restore_children) {
      arrow::FieldVector children;
      children.reserve(f.children.size);
      for (size_t i = 0; i < f.children.size; ++i) {
        auto child = ApplyField(wire, wire.element(f.children, i),
                                type->field(static_cast<int>(i)), remaining);
        if (!child.ok()) {
          status = child.status();
          return;
        }
        children.push_back(std::move(*child));
      }
      if (f.type == WireType::kStruct) {
        type = arrow::struct_(std::move(children));
      } else if (f.type == WireType::kLargeList) {
        type = arrow::large_list(children[0]);
      } else if (f.type == WireType::kFixedList) {
        type = arrow::fixed_size_list(
            children[0], static_cast<int32_t>(wire.scalar(f.type_data, 0, 4)));
      } else {
        type = arrow::list(children[0]);
      }
    }
    if (bytes_type) type = ByteType(f.type);
    if (duration)
      type = arrow::duration(static_cast<arrow::TimeUnit::type>(
          wire.scalar(f.type_data, 0, 2, 1)));
    if (timestamp)
      type = arrow::timestamp(
          static_cast<const arrow::TimestampType &>(*type).unit(),
          std::string(timezone));
    if (decimal)
      type = arrow::decimal256(
          static_cast<int32_t>(wire.scalar(f.type_data, 0, 4)),
          static_cast<int32_t>(wire.scalar(f.type_data, 1, 4)));
    if (ext.name == "arrow.json" &&
        (type->id() == Type::EXTENSION ||
         arrow::extension::JsonExtensionType::IsSupportedStorageType(
             type->id())))
      type = arrow::extension::json(ByteType(f.type));
    if (ext.name == "arrow.uuid" &&
        (type->id() == Type::EXTENSION ||
         arrow::extension::UuidType::IsSupportedStorageType(type)))
      type = arrow::extension::uuid();
    auto metadata =
        CombineMetadata(wire, f.metadata, ext, inferred->metadata());
    owner = std::make_shared<OwnedField>();
    owner->field = arrow::field(inferred->name(), std::move(type),
                                inferred->nullable(), std::move(metadata));
  });
  ARROW_RETURN_NOT_OK(status);
  owner->memory = std::move(reservation);
  auto *field = owner->field.get();
  return std::shared_ptr<arrow::Field>(std::move(owner), field);
}

arrow::Status ProjectedSchemaTooLarge() {
  return arrow::Status::CapacityError(
             "Projected Arrow IPC schema exceeds capacity")
      .WithDetail(ParquetLimitDetail());
}

bool AddProjectedWireBytes(size_t bytes, size_t &total) {
  constexpr size_t kMaxFlatBuffer = std::numeric_limits<int32_t>::max();
  if (bytes > kMaxFlatBuffer - total) return false;
  total += bytes;
  return true;
}

arrow::Status EstimateProjectedField(const arrow::Field &field, int depth,
                                     size_t &wire) {
  if (depth > kIpcMaxDepth || !AddProjectedWireBytes(128, wire) ||
      !AddProjectedWireBytes(field.name().size(), wire))
    return ProjectedSchemaTooLarge();

  const auto &type = *field.type();
  if (type.id() == arrow::Type::TIMESTAMP) {
    if (!AddProjectedWireBytes(
            static_cast<const arrow::TimestampType &>(type).timezone().size(),
            wire))
      return ProjectedSchemaTooLarge();
  } else if (type.id() == arrow::Type::EXTENSION) {
    // Do not invoke a user extension's serialization callback on this path.
    if (typeid(type) != typeid(arrow::extension::JsonExtensionType) &&
        typeid(type) != typeid(arrow::extension::UuidType))
      return arrow::Status::NotImplemented(
          "Unsupported extension in projected Arrow IPC schema");
    if (!AddProjectedWireBytes(192, wire)) return ProjectedSchemaTooLarge();
  } else if (type.id() == arrow::Type::DICTIONARY) {
    return arrow::Status::NotImplemented(
        "Unsupported dictionary in projected Arrow IPC schema");
  }

  if (const auto &metadata = field.metadata()) {
    for (int64_t i = 0; i < metadata->size(); ++i) {
      if (!AddProjectedWireBytes(64, wire) ||
          !AddProjectedWireBytes(metadata->key(i).size(), wire) ||
          !AddProjectedWireBytes(metadata->value(i).size(), wire))
        return ProjectedSchemaTooLarge();
    }
  }
  for (const auto &child : type.fields())
    ARROW_RETURN_NOT_OK(EstimateProjectedField(*child, depth + 1, wire));
  return arrow::Status::OK();
}

}  // namespace

arrow::Result<ProjectedArrowSchemaEstimate> EstimateProjectedArrowSchema(
    const arrow::Field &field) {
  size_t wire = 256;
  ARROW_RETURN_NOT_OK(EstimateProjectedField(field, 0, wire));
  // The native footer retains independent base64 bytes for Thrift and
  // KeyValueMetadata, and Arrow retains the deserialized origin and manifest.
  // FlatBuffers growth and decoding scratch are live only while opening.
  constexpr size_t kRetainedCopies = 6;
  constexpr size_t kPeakCopies = 10;
  if (wire > std::numeric_limits<size_t>::max() / kPeakCopies)
    return ProjectedSchemaTooLarge();
  return ProjectedArrowSchemaEstimate{wire * kRetainedCopies,
                                      wire * kPeakCopies};
}

arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>>
SerializeProjectedArrowSchema(const std::shared_ptr<arrow::Field> &field,
                              arrow::MemoryPool *pool) try {
  if (!field || !pool)
    return arrow::Status::Invalid("Missing projected Arrow IPC field or pool");

  // SerializeSchema does not pass its pool through to IPC write options in
  // Arrow 21. A schema-only stream sets the pool for both Arrow buffers.
  auto options = arrow::ipc::IpcWriteOptions::Defaults();
  options.memory_pool = pool;
  ARROW_ASSIGN_OR_RAISE(auto sink,
                        arrow::io::BufferOutputStream::Create(1024, pool));
  ARROW_ASSIGN_OR_RAISE(
      auto writer,
      arrow::ipc::MakeStreamWriter(sink, arrow::schema({field}), options));
  ARROW_RETURN_NOT_OK(writer->Close());
  ARROW_ASSIGN_OR_RAISE(auto ipc, sink->Finish());

  const std::string_view wire(reinterpret_cast<const char *>(ipc->data()),
                              static_cast<size_t>(ipc->size()));
  auto metadata = std::make_shared<arrow::KeyValueMetadata>();
  metadata->Append("ARROW:schema", arrow::util::base64_encode(wire));
  return metadata;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Serializing projected Arrow IPC schema");
}

arrow::Result<std::shared_ptr<ParquetEmbeddedSchema>>
ParquetEmbeddedSchema::Open(const std::shared_ptr<arrow::Buffer> &encoded,
                            int expected_fields, arrow::MemoryPool *pool) try {
  if (expected_fields < 0 || !pool)
    return arrow::Status::Invalid("Invalid embedded Arrow schema arguments");
  std::shared_ptr<arrow::Buffer> decoded;
  SchemaView view{};
  if (encoded) {
    ARROW_ASSIGN_OR_RAISE(decoded, DecodeBase64(*encoded, pool));
    ARROW_ASSIGN_OR_RAISE(view, Verify(*decoded));
    if (view.num_fields != static_cast<size_t>(expected_fields))
      decoded.reset();
  }
  ailego::MemoryReservation reservation;
  std::shared_ptr<ParquetEmbeddedSchema> result;
  reservation.add_for_allocation<false>(
      sizeof(ParquetEmbeddedSchema) + 128,
      [&] { result.reset(new ParquetEmbeddedSchema(expected_fields)); });
  result->reservation_ = std::move(reservation);
  result->message_ = std::move(decoded);
  result->message_offset_ = view.message_offset;
  result->message_size_ = view.message_size;
  result->fields_offset_ = view.fields_offset;
  result->metadata_offset_ = view.schema_metadata_offset;
  return result;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Embedded Arrow schema memory exhausted");
}

arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>>
ParquetEmbeddedSchema::schema_metadata() const {
  if (!message_ || !metadata_offset_) return nullptr;
  FlatBuffer wire(message_->data() + message_offset_, message_size_);
  const auto entries = wire.get_vector(metadata_offset_, 4);
  size_t remaining = message_size_ * kWireExpansion;
  ParquetMetadataSize size;
  for (size_t i = 0; i < entries.size; ++i) {
    const auto entry = wire.element(entries, i);
    const auto key = wire.string(entry, 0);
    const auto value = wire.string(entry, 1);
    if (key.size() > remaining || value.size() > remaining - key.size())
      return arrow::Status::NotImplemented(
          "Embedded Arrow schema metadata exceeds wire expansion limit");
    remaining -= key.size() + value.size();
    ARROW_RETURN_NOT_OK(size.add(key.size(), value.size()));
  }
  if (!wire.ok()) return InvalidSchema();

  struct Copy {
    FlatBuffer &wire;
    Vector entries;
  } copy{wire, entries};
  return size.build(
      &copy, [](void *context, arrow::KeyValueMetadata &metadata) {
        auto &copy = *static_cast<Copy *>(context);
        for (size_t i = 0; i < copy.entries.size; ++i) {
          const auto entry = copy.wire.element(copy.entries, i);
          metadata.Append(std::string(copy.wire.string(entry, 0)),
                          std::string(copy.wire.string(entry, 1)));
        }
        return copy.wire.ok() ? arrow::Status::OK() : InvalidSchema();
      });
}

arrow::Result<std::shared_ptr<arrow::Field>> ParquetEmbeddedSchema::apply(
    int field_index, const std::shared_ptr<arrow::Field> &inferred) const try {
  if (!inferred || field_index < 0 || field_index >= expected_fields_)
    return arrow::Status::Invalid("Invalid embedded Arrow projection");
  if (!message_) return inferred;
  FlatBuffer wire(message_->data() + message_offset_, message_size_);
  const auto table = wire.element(wire.get_vector(fields_offset_, 4),
                                  static_cast<size_t>(field_index));
  size_t remaining = message_size_ * kWireExpansion;
  size_t support_work = remaining;
  ARROW_RETURN_NOT_OK(CheckProjectionSupport(wire, table, support_work));
  ARROW_ASSIGN_OR_RAISE(auto selected,
                        ApplyField(wire, table, inferred, remaining));
  if (!wire.ok()) return InvalidSchema();
  return selected;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Embedded Arrow field memory exhausted");
}

}  // namespace zvec::detail
