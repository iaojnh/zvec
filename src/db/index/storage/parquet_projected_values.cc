// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "parquet_projected_values.h"
#include <limits>
#include <arrow/array.h>
#include <arrow/buffer.h>
#include <arrow/util/bitmap_ops.h>
#include "parquet_leaf_values.h"

namespace zvec::detail {
namespace {

using Array = std::shared_ptr<arrow::Array>;
using Field = std::shared_ptr<arrow::Field>;

arrow::Result<std::shared_ptr<arrow::Buffer>> Validity(
    const arrow::Array &array, arrow::MemoryPool *pool) {
  if (array.null_count() == 0) return nullptr;
  if (array.offset() == 0) return array.null_bitmap();
  return arrow::internal::CopyBitmap(pool, array.null_bitmap_data(),
                                     array.offset(), array.length());
}

template <class List>
arrow::Result<Array> VisibleValues(const List &array, arrow::MemoryPool *pool) {
  // An empty Arrow list can omit the offsets buffer.
  if (!array.length()) return array.values()->Slice(0, 0);
  return array.Flatten(pool);
}

arrow::Result<Array> FixedList(const arrow::ListArray &array,
                               const arrow::FixedSizeListType &type,
                               const Field &field, arrow::MemoryPool *pool) {
  const auto width = type.list_size();
  for (int64_t i = 0; i < array.length(); ++i) {
    if (array.IsValid(i) && array.value_length(i) != width)
      return arrow::Status::Invalid(
          "Parquet list length differs from its fixed-size projection");
  }
  // Flatten skips masked child slots (for example under an absent struct) and
  // slices the existing child when present rows already form one contiguous
  // run.
  ARROW_ASSIGN_OR_RAISE(auto items, VisibleValues(array, pool));
  ARROW_ASSIGN_OR_RAISE(items, RestoreProjectedParquetArray(
                                   std::move(items), type.value_field(), pool));
  ARROW_ASSIGN_OR_RAISE(auto valid, Validity(array, pool));
  ARROW_ASSIGN_OR_RAISE(
      auto data, PadFixedParquetValues(items->data(), width, array.length(),
                                       array.null_count(), valid, pool));
  return std::make_shared<arrow::FixedSizeListArray>(
      field->type(), array.length(), arrow::MakeArray(std::move(data)), valid,
      array.null_count());
}

// Rebuild a variable-width ancestor of a fixed list. Unsliced parents retain
// their offsets. On a slice, normalize the offsets and only inspect visible
// rows.
template <class List>
arrow::Result<Array> ListAncestor(const List &array, const Field &field,
                                  arrow::MemoryPool *pool) {
  using Offset = typename List::offset_type;
  const int64_t first = array.length() ? array.value_offset(0) : 0;
  const int64_t end =
      array.length() ? array.value_offset(array.length()) : first;
  if (first < 0 || end < first || end > array.values()->length())
    return arrow::Status::Invalid("Invalid projected Parquet list offsets");
  ARROW_ASSIGN_OR_RAISE(auto child, VisibleValues(array, pool));
  const bool has_masked_children = child->length() != end - first;
  ARROW_ASSIGN_OR_RAISE(
      child, RestoreProjectedParquetArray(std::move(child),
                                          field->type()->field(0), pool));
  auto offsets = array.value_offsets();
  if (has_masked_children || first || array.offset() || !offsets) {
    if (array.length() >=
        std::numeric_limits<int64_t>::max() / int64_t{sizeof(Offset)})
      return arrow::Status::CapacityError(
          "Projected list offsets exceed Arrow capacity");
    ARROW_ASSIGN_OR_RAISE(
        auto out,
        arrow::AllocateBuffer((array.length() + 1) * sizeof(Offset), pool));
    auto *values = out->template mutable_data_as<Offset>();
    values[0] = 0;
    for (int64_t i = 0; i < array.length(); ++i)
      values[i + 1] =
          values[i] + (array.IsValid(i) ? array.value_length(i) : 0);
    offsets = std::move(out);
  }
  ARROW_ASSIGN_OR_RAISE(auto valid, Validity(array, pool));
  return arrow::MakeArray(
      arrow::ArrayData::Make(field->type(), array.length(), {valid, offsets},
                             {child->data()}, array.null_count()));
}

arrow::Result<Array> StructAncestor(const arrow::StructArray &array,
                                    const Field &field,
                                    arrow::MemoryPool *pool) {
  const auto &target = field->type();
  if (array.num_fields() != target->num_fields())
    return arrow::Status::Invalid("Incorrect projected struct field count");
  arrow::ArrayVector fields;
  fields.reserve(array.num_fields());
  for (int i = 0; i < array.num_fields(); ++i) {
    const auto &expected = target->field(i);
    if (expected->name() != array.type()->field(i)->name())
      return arrow::Status::Invalid("Incorrect projected struct field name");
    auto child = array.field(i);
    if (!child->type()->Equals(*expected->type(), true)) {
      // Rows hidden by a null struct have no fixed-list width to validate.
      if (array.null_count()) {
        ARROW_ASSIGN_OR_RAISE(child, array.GetFlattenedField(i, pool));
      }
      ARROW_ASSIGN_OR_RAISE(child, RestoreProjectedParquetArray(
                                       std::move(child), expected, pool));
    }
    fields.push_back(std::move(child));
  }
  ARROW_ASSIGN_OR_RAISE(auto valid, Validity(array, pool));
  return std::make_shared<arrow::StructArray>(target, array.length(), fields,
                                              valid, array.null_count());
}

}  // namespace

arrow::Result<Field> ProjectedParquetReaderField(const Field &expected) try {
  if (!expected)
    return arrow::Status::Invalid("Missing projected Parquet field");
  const auto &type = *expected->type();
  arrow::FieldVector changed;
  for (int i = 0; i < type.num_fields(); ++i) {
    ARROW_ASSIGN_OR_RAISE(auto child,
                          ProjectedParquetReaderField(type.field(i)));
    if (child != type.field(i)) {
      if (changed.empty()) changed = type.fields();
      changed[i] = std::move(child);
    }
  }
  if (type.id() == arrow::Type::FIXED_SIZE_LIST) {
    if (static_cast<const arrow::FixedSizeListType &>(type).list_size() < 0)
      return arrow::Status::Invalid("Negative Parquet fixed-list width");
    return expected->WithType(
        arrow::list(changed.empty() ? type.field(0) : changed[0]));
  }
  if (changed.empty()) return expected;
  switch (type.id()) {
    case arrow::Type::STRUCT:
      return expected->WithType(arrow::struct_(std::move(changed)));
    case arrow::Type::LIST:
      return expected->WithType(arrow::list(changed[0]));
    case arrow::Type::LARGE_LIST:
      return expected->WithType(arrow::large_list(changed[0]));
    case arrow::Type::MAP: {
      ARROW_ASSIGN_OR_RAISE(
          auto map,
          arrow::MapType::Make(
              changed[0],
              static_cast<const arrow::MapType &>(type).keys_sorted()));
      return expected->WithType(std::move(map));
    }
    default:
      return arrow::Status::NotImplemented(
          "Unsupported Parquet fixed-list ancestor");
  }
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Preparing projected fixed-list field");
}

arrow::Result<Array> RestoreProjectedParquetArray(Array array,
                                                  const Field &expected,
                                                  arrow::MemoryPool *pool) try {
  if (!array || !expected || !pool)
    return arrow::Status::Invalid(
        "Missing projected Parquet array, field or pool");
  const auto &target = *expected->type();
  if (array->type()->Equals(target, true)) return array;
  if (target.id() == arrow::Type::FIXED_SIZE_LIST &&
      array->type_id() == arrow::Type::LIST)
    return FixedList(static_cast<const arrow::ListArray &>(*array),
                     static_cast<const arrow::FixedSizeListType &>(target),
                     expected, pool);
  if (target.id() == array->type_id()) {
    switch (target.id()) {
      case arrow::Type::STRUCT:
        return StructAncestor(static_cast<const arrow::StructArray &>(*array),
                              expected, pool);
      case arrow::Type::MAP: {
        const auto &map = static_cast<const arrow::MapArray &>(*array);
        if (map.map_type()->keys_sorted() ==
            static_cast<const arrow::MapType &>(target).keys_sorted())
          return ListAncestor(map, expected, pool);
        break;
      }
      case arrow::Type::LIST:
        return ListAncestor(static_cast<const arrow::ListArray &>(*array),
                            expected, pool);
      case arrow::Type::LARGE_LIST:
        return ListAncestor(static_cast<const arrow::LargeListArray &>(*array),
                            expected, pool);
      default:
        break;
    }
  }
  return arrow::Status::Invalid(
      "Projected Arrow array differs from expected field ", expected->name());
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Restoring projected fixed-list array");
}
}  // namespace zvec::detail
