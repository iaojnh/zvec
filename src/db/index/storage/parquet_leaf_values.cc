// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "parquet_leaf_values.h"
#include <cstring>
#include <limits>
#include <arrow/array.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/buffer.h>
#include <arrow/compute/api_vector.h>
#include <arrow/compute/cast.h>
#include <arrow/compute/exec.h>
#include <arrow/extension/json.h>
#include <arrow/extension/uuid.h>
#include <arrow/type_traits.h>
#include <arrow/util/bit_util.h>
#include <arrow/util/decimal.h>
#include <parquet/schema.h>
#include "db/common/parquet_read_status.h"

namespace zvec::detail {
namespace {
arrow::Result<parquet::Type::type> PhysicalType(const arrow::DataType &type) {
  switch (type.id()) {
    case arrow::Type::BOOL:
      return parquet::Type::BOOLEAN;
    case arrow::Type::INT8:
    case arrow::Type::UINT8:
    case arrow::Type::INT16:
    case arrow::Type::UINT16:
    case arrow::Type::DATE32:
    case arrow::Type::DATE64:
    case arrow::Type::INT32:
    case arrow::Type::UINT32:
      return parquet::Type::INT32;
    case arrow::Type::TIMESTAMP:
    case arrow::Type::INT64:
    case arrow::Type::UINT64:
      return parquet::Type::INT64;
    case arrow::Type::FLOAT:
      return parquet::Type::FLOAT;
    case arrow::Type::DOUBLE:
      return parquet::Type::DOUBLE;
    case arrow::Type::FIXED_SIZE_BINARY:
      return parquet::Type::FIXED_LEN_BYTE_ARRAY;
    case arrow::Type::STRING_VIEW:
    case arrow::Type::BINARY_VIEW:
    case arrow::Type::BINARY:
    case arrow::Type::LARGE_BINARY:
    case arrow::Type::LARGE_STRING:
    case arrow::Type::STRING:
      return parquet::Type::BYTE_ARRAY;
    default:
      return arrow::Status::NotImplemented(
          "Unsupported Parquet projected type ", type.ToString());
  }
}


template <class Decimal>
arrow::Result<Decimal> UnscaledValue(const arrow::Array &src, int64_t row) {
  std::string_view bytes;
  switch (src.type_id()) {
    case arrow::Type::INT32:
      return Decimal(static_cast<const arrow::Int32Array &>(src).Value(row));
    case arrow::Type::INT64:
      return Decimal(static_cast<const arrow::Int64Array &>(src).Value(row));
    case arrow::Type::BINARY:
      bytes = static_cast<const arrow::BinaryArray &>(src).GetView(row);
      break;
    case arrow::Type::FIXED_SIZE_BINARY:
      bytes =
          static_cast<const arrow::FixedSizeBinaryArray &>(src).GetView(row);
      break;
    default:
      return arrow::Status::Invalid("Invalid physical decimal storage");
  }
  if (bytes.empty() || bytes.size() > Decimal::kByteWidth)
    return arrow::Status::Invalid("Invalid encoded Parquet decimal width");
  // BYTE_ARRAY and FLBA are signed big-endian two's complement, including
  // short encodings such as 0x80 (-128) and 0x0080 (+128).
  return Decimal::FromBigEndian(reinterpret_cast<const uint8_t *>(bytes.data()),
                                static_cast<int32_t>(bytes.size()));
}

template <class Decimal>
arrow::Result<std::shared_ptr<arrow::Array>> DecimalValues(
    const arrow::Array &src, const std::shared_ptr<arrow::DataType> &type,
    arrow::MemoryPool *pool) {
  const auto precision =
      static_cast<const arrow::DecimalType &>(*type).precision();
  constexpr int64_t width = Decimal::kByteWidth;
  if (src.length() > std::numeric_limits<int64_t>::max() / width)
    return arrow::Status::CapacityError(
        "Parquet decimal buffer exceeds Arrow capacity");
  ARROW_ASSIGN_OR_RAISE(auto buffer,
                        arrow::AllocateBuffer(src.length() * width, pool));
  for (int64_t i = 0; i < src.length(); ++i) {
    auto *out = buffer->mutable_data() + i * width;
    if (src.IsNull(i)) {
      std::memset(out, 0, width);
      continue;
    }
    ARROW_ASSIGN_OR_RAISE(auto value, UnscaledValue<Decimal>(src, i));
    if (!value.FitsInPrecision(precision))
      return arrow::Status::Invalid(
          "Parquet decimal exceeds declared precision");
    value.ToBytes(out);
  }
  return arrow::MakeArray(arrow::ArrayData::Make(
      type, src.length(), {src.null_bitmap(), std::move(buffer)},
      src.null_count()));
}
}  // namespace

arrow::Result<std::shared_ptr<arrow::DataType>> ParquetLeafStorage(
    const std::shared_ptr<arrow::DataType> &leaf_type,
    const parquet::ColumnDescriptor &descriptor) {
  if (leaf_type->id() == arrow::Type::EXTENSION) {
    const auto &ext = static_cast<const arrow::ExtensionType &>(*leaf_type);
    if (ext.extension_name() == "arrow.uuid" &&
        dynamic_cast<const arrow::extension::UuidType *>(&ext)) {
      if (!arrow::extension::UuidType::IsSupportedStorageType(
              ext.storage_type()) ||
          (!descriptor.logical_type()->is_UUID() &&
           !descriptor.logical_type()->is_none()) ||
          descriptor.type_length() != 16)
        return arrow::Status::Invalid(
            "Parquet UUID requires 16-byte UUID storage");
    } else if (ext.extension_name() == "arrow.json" &&
               dynamic_cast<const arrow::extension::JsonExtensionType *>(
                   &ext)) {
      if (!descriptor.logical_type()->is_JSON() &&
          !descriptor.logical_type()->is_string() &&
          !descriptor.logical_type()->is_none())
        return arrow::Status::Invalid(
            "Parquet JSON has incompatible storage annotation");
    } else
      return arrow::Status::NotImplemented("Unsupported Parquet extension ",
                                           ext.extension_name());
    return ParquetLeafStorage(ext.storage_type(), descriptor);
  }
  const auto &logical = *descriptor.logical_type();
  if ((logical.is_BSON() &&
       !arrow::is_binary_or_binary_view(leaf_type->id())) ||
      (logical.is_JSON() &&
       !arrow::is_string_or_string_view(leaf_type->id())) ||
      (logical.is_decimal() && !arrow::is_decimal(*leaf_type)))
    return arrow::Status::Invalid(
        "Parquet logical annotation disagrees with projection");
  if (leaf_type->id() == arrow::Type::DECIMAL128 ||
      leaf_type->id() == arrow::Type::DECIMAL256) {
    const auto &decimal = static_cast<const arrow::DecimalType &>(*leaf_type);
    if (!descriptor.logical_type()->is_decimal() ||
        decimal.precision() != descriptor.type_precision() ||
        decimal.scale() != descriptor.type_scale())
      return arrow::Status::Invalid(
          "Parquet decimal precision or scale disagrees with projection");
    switch (descriptor.physical_type()) {
      case parquet::Type::INT32:
        return arrow::int32();
      case parquet::Type::INT64:
        return arrow::int64();
      case parquet::Type::BYTE_ARRAY:
        return arrow::binary();
      case parquet::Type::FIXED_LEN_BYTE_ARRAY:
        if (descriptor.type_length() <= 0 ||
            descriptor.type_length() > decimal.byte_width())
          return arrow::Status::NotImplemented(
              "Unsupported Parquet decimal storage width");
        return arrow::fixed_size_binary(descriptor.type_length());
      default:
        return arrow::Status::Invalid("Invalid Parquet decimal physical type");
    }
  }
  if (leaf_type->id() == arrow::Type::FIXED_SIZE_BINARY &&
      leaf_type->byte_width() != descriptor.type_length())
    return arrow::Status::Invalid(
        "Parquet fixed-width byte length disagrees with projection");
  ARROW_ASSIGN_OR_RAISE(auto physical, PhysicalType(*leaf_type));
  if (physical != descriptor.physical_type()) {
    if (physical == parquet::Type::INT64 &&
        descriptor.physical_type() == parquet::Type::INT96 &&
        leaf_type->id() == arrow::Type::TIMESTAMP)
      return arrow::Status::NotImplemented("Parquet INT96 timestamps");
    return arrow::Status::Invalid(
        "Parquet physical type disagrees with the projected type");
  }
  auto physical_arrow_type = leaf_type;
  if (leaf_type->id() == arrow::Type::INT8 ||
      leaf_type->id() == arrow::Type::UINT8 ||
      leaf_type->id() == arrow::Type::INT16 ||
      leaf_type->id() == arrow::Type::UINT16) {
    const auto *annotation = dynamic_cast<const parquet::IntLogicalType *>(
        descriptor.logical_type().get());
    if (!annotation || annotation->bit_width() != leaf_type->bit_width() ||
        annotation->is_signed() != arrow::is_signed_integer(leaf_type->id())) {
      return arrow::Status::Invalid(
          "Parquet integer annotation disagrees with narrow projected type");
    }
    // Parquet encodes these logical integers as INT32. Safe Arrow casting
    // checks each non-null physical value before narrowing it.
    physical_arrow_type = arrow::int32();
  }
  if (leaf_type->id() == arrow::Type::DATE32 ||
      leaf_type->id() == arrow::Type::DATE64) {
    if (!descriptor.logical_type()->is_date())
      return arrow::Status::Invalid("Parquet date has no DATE annotation");
    physical_arrow_type = arrow::date32();
  }
  if (leaf_type->id() == arrow::Type::TIMESTAMP) {
    const auto *annotation =
        dynamic_cast<const parquet::TimestampLogicalType *>(
            descriptor.logical_type().get());
    if (!annotation)
      return arrow::Status::Invalid(
          "Parquet timestamp has no TIMESTAMP annotation");
    const auto &ts = static_cast<const arrow::TimestampType &>(*leaf_type);
    arrow::TimeUnit::type unit;
    switch (annotation->time_unit()) {
      case parquet::LogicalType::TimeUnit::MILLIS:
        unit = arrow::TimeUnit::MILLI;
        break;
      case parquet::LogicalType::TimeUnit::MICROS:
        unit = arrow::TimeUnit::MICRO;
        break;
      case parquet::LogicalType::TimeUnit::NANOS:
        unit = arrow::TimeUnit::NANO;
        break;
      default:
        return arrow::Status::NotImplemented(
            "Unsupported Parquet timestamp unit");
    }
    if (ts.unit() != unit)
      physical_arrow_type = arrow::timestamp(unit, ts.timezone());
  }

  return physical_arrow_type;
}

arrow::Result<std::shared_ptr<arrow::Array>> ConvertParquetLeafValues(
    std::shared_ptr<arrow::Array> values,
    const std::shared_ptr<arrow::DataType> &target, arrow::MemoryPool *pool) {
  if (values->type()->Equals(*target)) return values;
  if (target->id() == arrow::Type::EXTENSION) {
    const auto &ext = static_cast<const arrow::ExtensionType &>(*target);
    if (!values->type()->Equals(*ext.storage_type()))
      return arrow::Status::Invalid("Parquet extension storage type mismatch");
    return arrow::ExtensionType::WrapArray(target, values);
  }
  if (target->id() == arrow::Type::DECIMAL128)
    return DecimalValues<arrow::Decimal128>(*values, target, pool);
  if (target->id() == arrow::Type::DECIMAL256)
    return DecimalValues<arrow::Decimal256>(*values, target, pool);
  arrow::compute::ExecContext context(pool);
  return arrow::compute::Cast(*values, target,
                              arrow::compute::CastOptions::Safe(), &context);
}
namespace {
// Arrow 21 builds nested all-null buffers by multiplying child counts and
// byte widths. Check the full path before asking Arrow to materialize padding.
bool FitsPaddedValues(const arrow::DataType &type, int64_t count) {
  constexpr int64_t limit = std::numeric_limits<int64_t>::max();
  if (type.id() == arrow::Type::FIXED_SIZE_LIST) {
    const auto &list = static_cast<const arrow::FixedSizeListType &>(type);
    const int32_t width = list.list_size();
    return width >= 0 && (!width || count <= limit / width) &&
           FitsPaddedValues(*list.value_type(), count * width);
  }
  if (type.id() == arrow::Type::STRUCT) {
    for (const auto &field : type.fields()) {
      if (!FitsPaddedValues(*field->type(), count)) return false;
    }
    return true;
  }
  if (type.id() == arrow::Type::EXTENSION)
    return FitsPaddedValues(
        *static_cast<const arrow::ExtensionType &>(type).storage_type(), count);
  // Every physical buffer width supported by the decoder fits in int32.
  // Common batch sizes need no layout allocation or per-buffer check.
  if (count < limit / std::numeric_limits<int32_t>::max()) return true;
  const bool trailing_offset =
      arrow::is_base_binary_like(type) || arrow::is_var_length_list(type);
  if (trailing_offset && count == limit) return false;
  const auto slots = count + static_cast<int64_t>(trailing_offset);
  for (const auto &buffer : type.layout().buffers) {
    if (buffer.kind == arrow::DataTypeLayout::FIXED_WIDTH &&
        buffer.byte_width > 0 && slots > limit / buffer.byte_width)
      return false;
  }
  return true;
}
}  // namespace

arrow::Result<std::shared_ptr<arrow::ArrayData>> PadFixedParquetValues(
    std::shared_ptr<arrow::ArrayData> child, int32_t width, int64_t count,
    int64_t nulls, const std::shared_ptr<arrow::Buffer> &validity,
    arrow::MemoryPool *pool) {
  if (width < 0 || count < 0 || nulls < 0 || nulls > count)
    return arrow::Status::Invalid("Invalid Parquet fixed-list counts");
  if (width && count > std::numeric_limits<int64_t>::max() / width)
    return arrow::Status::OutOfMemory(
               "Fixed-size Parquet list exceeds Arrow capacity")
        .WithDetail(ParquetLimitDetail());
  if (child->length != (count - nulls) * width)
    return arrow::Status::Invalid(
        "Fixed-list child count disagrees with present parents");
  if (!nulls || !width) return child;
  if (!FitsPaddedValues(*child->type, count * width))
    return arrow::Status::OutOfMemory(
               "Padded Parquet fixed-list values exceed Arrow capacity")
        .WithDetail(ParquetLimitDetail());
  if (!validity || validity->size() < arrow::bit_util::BytesForBits(count))
    return arrow::Status::Invalid("Missing Parquet fixed-list parent validity");
  if (nulls == count) {
    ARROW_ASSIGN_OR_RAISE(
        auto result, arrow::MakeArrayOfNull(child->type, count * width, pool));
    return result->data();
  }
  // Null parents consume no elements on disk but have width positions in
  // Arrow. Gather only real child values and pad the remaining slots with
  // nulls.
  if (count * width >
      std::numeric_limits<int64_t>::max() / int64_t{sizeof(int64_t)})
    return arrow::Status::OutOfMemory(
               "Fixed-list gather indices exceed Arrow capacity")
        .WithDetail(ParquetLimitDetail());
  arrow::Int64Builder indices(pool);
  ARROW_RETURN_NOT_OK(indices.Reserve(count * width));
  int64_t pos = 0;
  for (int64_t i = 0; i < count; ++i) {
    if (!arrow::bit_util::GetBit(validity->data(), i)) {
      ARROW_RETURN_NOT_OK(indices.AppendNulls(width));
    } else {
      for (int32_t j = 0; j < width; ++j) indices.UnsafeAppend(pos++);
    }
  }
  if (pos != child->length)
    return arrow::Status::Invalid("Wrong fixed-list parent null count");
  ARROW_ASSIGN_OR_RAISE(auto take, indices.Finish());
  arrow::compute::ExecContext ctx(pool);
  ARROW_ASSIGN_OR_RAISE(
      auto values,
      arrow::compute::Take(*arrow::MakeArray(child), *take,
                           arrow::compute::TakeOptions::Defaults(), &ctx));
  return values->data();
}

arrow::Result<std::shared_ptr<arrow::Array>> FixedParquetList(
    const arrow::ListArray &lists,
    const std::shared_ptr<arrow::DataType> &target, arrow::MemoryPool *pool) {
  const auto width =
      static_cast<const arrow::FixedSizeListType &>(*target).list_size();
  for (int64_t i = 0; i < lists.length(); ++i) {
    if (lists.IsValid(i) && lists.value_length(i) != width)
      return arrow::Status::Invalid(
          "Parquet list length differs from its fixed-size projection");
  }
  // Reconstructed lists are unsliced and contain no physical child values for
  // absent parents.
  ARROW_ASSIGN_OR_RAISE(
      auto data,
      PadFixedParquetValues(lists.values()->data(), width, lists.length(),
                            lists.null_count(), lists.null_bitmap(), pool));
  return std::make_shared<arrow::FixedSizeListArray>(
      target, lists.length(), arrow::MakeArray(std::move(data)),
      lists.null_bitmap(), lists.null_count());
}

}  // namespace zvec::detail
