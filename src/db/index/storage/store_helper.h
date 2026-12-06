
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

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/options.h>
#include <arrow/ipc/reader.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/util/byte_size.h>
#include <parquet/arrow/reader.h>
#include <zvec/db/doc.h>
#include <zvec/db/schema.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/parquet_read_mode.h"
#include "db/index/common/meta.h"
#include "db/index/storage/bounded_parquet_file.h"
#include "chunked_file_writer.h"
#include "parquet_memory_pool.h"
#include "parquet_metadata_budget.h"


namespace zvec {

inline FileFormat InferFileFormat(const std::string &file_path) {
  std::string ext =
      ailego::FileHelper::PathFromUtf8(file_path).extension().u8string();
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  if (ext == ".parquet") {
    return FileFormat::PARQUET;
  } else if (ext == ".feather" || ext == ".ipc" || ext == ".arrow") {
    return FileFormat::IPC;
  } else {
    return FileFormat::UNKNOWN;
  }
}

inline arrow::Status ConvertFieldSchemaToArrowField(
    const FieldSchema *field, std::shared_ptr<arrow::Field> *out) {
  switch (field->data_type()) {
    case DataType::BINARY:
      *out = arrow::field(field->name(), arrow::binary(), field->nullable());
      break;
    case DataType::STRING:
      *out = arrow::field(field->name(), arrow::utf8(), field->nullable());
      break;
    case DataType::BOOL:
      *out = arrow::field(field->name(), arrow::boolean(), field->nullable());
      break;
    case DataType::INT32:
      *out = arrow::field(field->name(), arrow::int32(), field->nullable());
      break;
    case DataType::INT64:
      *out = arrow::field(field->name(), arrow::int64(), field->nullable());
      break;
    case DataType::UINT32:
      *out = arrow::field(field->name(), arrow::uint32(), field->nullable());
      break;
    case DataType::UINT64:
      *out = arrow::field(field->name(), arrow::uint64(), field->nullable());
      break;
    case DataType::FLOAT:
      *out = arrow::field(field->name(), arrow::float32(), field->nullable());
      break;
    case DataType::DOUBLE:
      *out = arrow::field(field->name(), arrow::float64(), field->nullable());
      break;
    case DataType::ARRAY_BINARY:
      *out = arrow::field(field->name(), arrow::list(arrow::binary()),
                          field->nullable());
      break;
    case DataType::ARRAY_STRING:
      *out = arrow::field(field->name(), arrow::list(arrow::utf8()),
                          field->nullable());
      break;
    case DataType::ARRAY_BOOL:
      *out = arrow::field(field->name(), arrow::list(arrow::boolean()),
                          field->nullable());
      break;
    case DataType::ARRAY_INT32:
      *out = arrow::field(field->name(), arrow::list(arrow::int32()),
                          field->nullable());
      break;
    case DataType::ARRAY_INT64:
      *out = arrow::field(field->name(), arrow::list(arrow::int64()),
                          field->nullable());
      break;
    case DataType::ARRAY_UINT32:
      *out = arrow::field(field->name(), arrow::list(arrow::uint32()),
                          field->nullable());
      break;
    case DataType::ARRAY_UINT64:
      *out = arrow::field(field->name(), arrow::list(arrow::uint64()),
                          field->nullable());
      break;
    case DataType::ARRAY_FLOAT:
      *out = arrow::field(field->name(), arrow::list(arrow::float32()),
                          field->nullable());
      break;
    case DataType::ARRAY_DOUBLE:
      *out = arrow::field(field->name(), arrow::list(arrow::float64()),
                          field->nullable());
      break;
    default:
      return arrow::Status::Invalid(
          "Unsupported data type ",
          DataTypeCodeBook::AsString(field->data_type()));
  }

  return arrow::Status::OK();
}

inline arrow::Status ConvertCollectionSchemaToArrowFields(
    const CollectionSchema::Ptr &schema, arrow::FieldVector *out) {
  arrow::FieldVector fields;
  fields.push_back(arrow::field(GLOBAL_DOC_ID, arrow::uint64(), false));
  fields.push_back(arrow::field(USER_ID, arrow::utf8(), false));
  for (auto &field : schema->forward_fields()) {
    std::shared_ptr<arrow::Field> arrow_field;
    ARROW_RETURN_NOT_OK(
        ConvertFieldSchemaToArrowField(field.get(), &arrow_field));
    fields.push_back(arrow_field);
  }
  *out = std::move(fields);
  return arrow::Status::OK();
}

template <typename BuilderType, typename ScalarType>
inline arrow::Status ConvertScalarVectorToArray(
    const std::vector<std::shared_ptr<arrow::Scalar>> &ordered_scalars,
    std::shared_ptr<arrow::Array> *out,
    arrow::MemoryPool *pool = arrow::default_memory_pool()) {
  std::shared_ptr<arrow::Array> arr;
  BuilderType builder(pool);
  for (const auto &scalar : ordered_scalars) {
    if (scalar == nullptr || scalar->is_valid == false) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    ARROW_RETURN_NOT_OK(
        builder.Append(dynamic_cast<const ScalarType &>(*scalar).value));
  }
  ARROW_RETURN_NOT_OK(builder.Finish(&arr));
  *out = arr;
  return arrow::Status::OK();
}

template <>
inline arrow::Status
ConvertScalarVectorToArray<arrow::StringBuilder, arrow::StringScalar>(
    const std::vector<std::shared_ptr<arrow::Scalar>> &ordered_scalars,
    std::shared_ptr<arrow::Array> *out, arrow::MemoryPool *pool) {
  std::shared_ptr<arrow::Array> arr;
  arrow::StringBuilder builder(pool);
  for (const auto &scalar : ordered_scalars) {
    if (scalar == nullptr || scalar->is_valid == false) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    const auto &str = dynamic_cast<const arrow::StringScalar &>(*scalar).value;
    ARROW_RETURN_NOT_OK(
        builder.Append(str->data(), static_cast<int>(str->size())));
  }
  ARROW_RETURN_NOT_OK(builder.Finish(&arr));
  *out = arr;
  return arrow::Status::OK();
}

template <>
inline arrow::Status
ConvertScalarVectorToArray<arrow::BinaryBuilder, arrow::BinaryScalar>(
    const std::vector<std::shared_ptr<arrow::Scalar>> &ordered_scalars,
    std::shared_ptr<arrow::Array> *out, arrow::MemoryPool *pool) {
  std::shared_ptr<arrow::Array> arr;
  arrow::BinaryBuilder builder(pool);
  for (const auto &scalar : ordered_scalars) {
    if (scalar == nullptr || scalar->is_valid == false) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    const auto &binary_scalar =
        dynamic_cast<const arrow::BinaryScalar &>(*scalar);
    if (binary_scalar.value) {
      ARROW_RETURN_NOT_OK(
          builder.Append(binary_scalar.value->data(),
                         static_cast<int>(binary_scalar.value->size())));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendEmptyValue());
    }
  }
  ARROW_RETURN_NOT_OK(builder.Finish(&arr));
  *out = arr;
  return arrow::Status::OK();
}

inline arrow::Status ConvertScalarVectorToArrayByType(
    const std::vector<std::shared_ptr<arrow::Scalar>> &ordered_scalars,
    std::shared_ptr<arrow::Array> *out,
    arrow::MemoryPool *pool = arrow::default_memory_pool()) {
  auto type = ordered_scalars.empty() ? nullptr : ordered_scalars[0]->type;
  if (type == nullptr)
    return arrow::Status::Invalid("Cannot convert empty vector to array");
  arrow::Status status;
  switch (type->id()) {
    case arrow::Type::BINARY:
      status =
          ConvertScalarVectorToArray<arrow::BinaryBuilder, arrow::BinaryScalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::BOOL:
      status = ConvertScalarVectorToArray<arrow::BooleanBuilder,
                                          arrow::BooleanScalar>(ordered_scalars,
                                                                out, pool);
      break;
    case arrow::Type::INT32:
      status =
          ConvertScalarVectorToArray<arrow::Int32Builder, arrow::Int32Scalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::UINT32:
      status =
          ConvertScalarVectorToArray<arrow::UInt32Builder, arrow::UInt32Scalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::INT64:
      status =
          ConvertScalarVectorToArray<arrow::Int64Builder, arrow::Int64Scalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::UINT64:
      status =
          ConvertScalarVectorToArray<arrow::UInt64Builder, arrow::UInt64Scalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::FLOAT:
      status =
          ConvertScalarVectorToArray<arrow::FloatBuilder, arrow::FloatScalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::DOUBLE:
      status =
          ConvertScalarVectorToArray<arrow::DoubleBuilder, arrow::DoubleScalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::STRING:
      status =
          ConvertScalarVectorToArray<arrow::StringBuilder, arrow::StringScalar>(
              ordered_scalars, out, pool);
      break;
    case arrow::Type::LIST: {
      if (ordered_scalars.empty()) {
        return arrow::Status::Invalid(
            "Cannot convert empty vector to list array");
      }
      auto list_type = std::static_pointer_cast<arrow::ListType>(type);
      std::unique_ptr<arrow::ArrayBuilder> value_builder;
      ARROW_RETURN_NOT_OK(
          arrow::MakeBuilder(pool, list_type->value_type(), &value_builder));

      arrow::ListBuilder builder(pool, std::move(value_builder), list_type);

      for (const auto &scalar : ordered_scalars) {
        if (scalar == nullptr || scalar->is_valid == false) {
          ARROW_RETURN_NOT_OK(builder.AppendNull());
          continue;
        }

        // Same rationale: scalar->type->id() == LIST implies the
        // scalar IS a ListScalar; avoid RTTI-dependent cast.
        auto list_scalar = std::static_pointer_cast<arrow::ListScalar>(scalar);

        ARROW_RETURN_NOT_OK(builder.Append());
        auto value_builder_ptr = builder.value_builder();
        ARROW_RETURN_NOT_OK(value_builder_ptr->AppendArraySlice(
            *list_scalar->value->data(), 0, list_scalar->value->length()));
      }

      std::shared_ptr<arrow::Array> arr;
      ARROW_RETURN_NOT_OK(builder.Finish(&arr));
      *out = arr;
      return arrow::Status::OK();
    }
    default:
      // TODO other type
      return arrow::Status::NotImplemented("Unsupported type");
  }

  return status;
}

template <typename ArrowBuilderType, typename ValueType>
inline arrow::Status AppendValue(ArrowBuilderType *builder, const Doc &doc,
                                 std::shared_ptr<arrow::Field> field) {
  auto value = doc.get<ValueType>(field->name());
  if (!value.has_value()) {
    return builder->AppendNull();
  }
  return builder->Append(value.value());
}

inline arrow::Status AppendFieldValueToBuilder(
    const Doc &doc, const std::shared_ptr<arrow::Field> &field,
    arrow::ArrayBuilder *builder) {
  auto type = field->type()->id();
  switch (type) {
    case arrow::Type::STRING: {
      auto string_builder = dynamic_cast<arrow::StringBuilder *>(builder);
      return AppendValue<arrow::StringBuilder, std::string>(string_builder, doc,
                                                            field);
    }
    case arrow::Type::INT32: {
      auto int32_builder = dynamic_cast<arrow::Int32Builder *>(builder);
      return AppendValue<arrow::Int32Builder, int32_t>(int32_builder, doc,
                                                       field);
    }
    case arrow::Type::INT64: {
      auto int64_builder = dynamic_cast<arrow::Int64Builder *>(builder);
      return AppendValue<arrow::Int64Builder, int64_t>(int64_builder, doc,
                                                       field);
    }
    case arrow::Type::UINT32: {
      auto uint32_builder = dynamic_cast<arrow::UInt32Builder *>(builder);
      return AppendValue<arrow::UInt32Builder, uint32_t>(uint32_builder, doc,
                                                         field);
    }
    case arrow::Type::UINT64: {
      auto uint64_builder = dynamic_cast<arrow::UInt64Builder *>(builder);
      return AppendValue<arrow::UInt64Builder, uint64_t>(uint64_builder, doc,
                                                         field);
    }
    case arrow::Type::DOUBLE: {
      auto double_builder = dynamic_cast<arrow::DoubleBuilder *>(builder);
      return AppendValue<arrow::DoubleBuilder, double>(double_builder, doc,
                                                       field);
    }
    case arrow::Type::FLOAT: {
      auto float_builder = dynamic_cast<arrow::FloatBuilder *>(builder);
      return AppendValue<arrow::FloatBuilder, float>(float_builder, doc, field);
    }
    case arrow::Type::BOOL: {
      auto bool_builder = dynamic_cast<arrow::BooleanBuilder *>(builder);
      return AppendValue<arrow::BooleanBuilder, bool>(bool_builder, doc, field);
    }
    case arrow::Type::BINARY: {
      auto binary_builder = dynamic_cast<arrow::BinaryBuilder *>(builder);
      return AppendValue<arrow::BinaryBuilder, std::string>(binary_builder, doc,
                                                            field);
    }
    case arrow::Type::LIST: {
      auto list_builder = dynamic_cast<arrow::ListBuilder *>(builder);
      // Use static_pointer_cast: the switch guarantees type == LIST;
      // dynamic_pointer_cast fails on Android due to RTTI divergence
      // when Arrow is linked as a static archive.
      auto list_type = std::static_pointer_cast<arrow::ListType>(field->type());

      auto value_type = list_type->value_type()->id();

      switch (value_type) {
        case arrow::Type::BINARY: {
          auto value = doc.get<std::vector<std::string>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto binary_builder = dynamic_cast<arrow::BinaryBuilder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(binary_builder->Append(item));
          }
          break;
        }

        case arrow::Type::BOOL: {
          auto value = doc.get<std::vector<bool>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto bool_builder = dynamic_cast<arrow::BooleanBuilder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(bool_builder->Append(item));
          }
          break;
        }

        case arrow::Type::INT32: {
          auto value = doc.get<std::vector<int32_t>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto int32_builder = dynamic_cast<arrow::Int32Builder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(int32_builder->Append(item));
          }
          break;
        }

        case arrow::Type::INT64: {
          auto value = doc.get<std::vector<int64_t>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto int64_builder = dynamic_cast<arrow::Int64Builder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(int64_builder->Append(item));
          }
          break;
        }

        case arrow::Type::UINT32: {
          auto value = doc.get<std::vector<uint32_t>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto uint32_builder = dynamic_cast<arrow::UInt32Builder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(uint32_builder->Append(item));
          }
          break;
        }

        case arrow::Type::UINT64: {
          auto value = doc.get<std::vector<uint64_t>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto uint64_builder = dynamic_cast<arrow::UInt64Builder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(uint64_builder->Append(item));
          }
          break;
        }

        case arrow::Type::FLOAT: {
          auto value = doc.get<std::vector<float>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto float_builder = dynamic_cast<arrow::FloatBuilder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(float_builder->Append(item));
          }
          break;
        }

        case arrow::Type::DOUBLE: {
          auto value = doc.get<std::vector<double>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto double_builder = dynamic_cast<arrow::DoubleBuilder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(double_builder->Append(item));
          }
          break;
        }

        case arrow::Type::STRING: {
          auto value = doc.get<std::vector<std::string>>(field->name());
          if (!value.has_value()) {
            return list_builder->AppendNull();
          }

          const auto &list_value = value.value();
          auto string_builder = dynamic_cast<arrow::StringBuilder *>(
              list_builder->value_builder());

          ARROW_RETURN_NOT_OK(list_builder->Append());
          for (const auto &item : list_value) {
            ARROW_RETURN_NOT_OK(string_builder->Append(item));
          }
          break;
        }

        default:
          return arrow::Status::NotImplemented(
              "unsupported list element type: ", value_type);
      }

      return arrow::Status::OK();
    }
    default:
      return arrow::Status::NotImplemented("unsupported type: ", type,
                                           ", field: ", field->name());
  }
}

template <typename ArrowArrayType, typename BuilderType>
inline arrow::Status BuildArrayFromIndices(
    const std::shared_ptr<arrow::ChunkedArray> &chunked_array,
    const std::vector<std::pair<int64_t, int64_t>> &indices_in_chunked_array,
    std::shared_ptr<arrow::Array> *out_array,
    arrow::MemoryPool *memory_pool = arrow::default_memory_pool()) {
  BuilderType builder(memory_pool);
  ARROW_RETURN_NOT_OK(
      builder.Reserve(static_cast<int64_t>(indices_in_chunked_array.size())));

  int64_t last_chunk_index = -1;
  const ArrowArrayType *cached_chunk{nullptr};

  bool no_null = chunked_array->null_count() == 0;
  for (const auto &pair : indices_in_chunked_array) {
    if (pair.first != last_chunk_index) {
      const auto &chunk = chunked_array->chunk(pair.first);
      cached_chunk = static_cast<const ArrowArrayType *>(chunk.get());
      last_chunk_index = pair.first;
    }

    if (no_null || !cached_chunk->IsNull(pair.second)) {
      ARROW_RETURN_NOT_OK(builder.Append(cached_chunk->Value(pair.second)));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }

  return builder.Finish(out_array);
}

template <>
inline arrow::Status
BuildArrayFromIndices<arrow::StringArray, arrow::StringBuilder>(
    const std::shared_ptr<arrow::ChunkedArray> &chunked_array,
    const std::vector<std::pair<int64_t, int64_t>> &indices_in_chunked_array,
    std::shared_ptr<arrow::Array> *out_array, arrow::MemoryPool *memory_pool) {
  arrow::StringBuilder builder(memory_pool);
  ARROW_RETURN_NOT_OK(
      builder.Reserve(static_cast<int64_t>(indices_in_chunked_array.size())));

  bool no_null = chunked_array->null_count() == 0;
  const arrow::StringArray *cached_chunk{nullptr};

  int64_t last_chunk_index = -1;
  int64_t data_size = 0;
  for (const auto &pair : indices_in_chunked_array) {
    if (pair.first != last_chunk_index) {
      const auto &chunk = chunked_array->chunk(pair.first);
      cached_chunk = static_cast<const arrow::StringArray *>(chunk.get());
      last_chunk_index = pair.first;
    }

    if (no_null || !cached_chunk->IsNull(pair.second)) {
      data_size += cached_chunk->Value(pair.second).size();
    }
  }
  ARROW_RETURN_NOT_OK(builder.ReserveData(data_size));


  last_chunk_index = -1;
  for (const auto &pair : indices_in_chunked_array) {
    if (pair.first != last_chunk_index) {
      const auto &chunk = chunked_array->chunk(pair.first);
      cached_chunk = static_cast<const arrow::StringArray *>(chunk.get());
      last_chunk_index = pair.first;
    }

    if (no_null || !cached_chunk->IsNull(pair.second)) {
      ARROW_RETURN_NOT_OK(builder.Append(cached_chunk->Value(pair.second)));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }

  return builder.Finish(out_array);
}

inline arrow::Status BuildListArrayFromIndices(
    const std::shared_ptr<arrow::ChunkedArray> &chunked_array,
    const std::vector<std::pair<int64_t, int64_t>> &indices_in_chunked_array,
    const std::shared_ptr<arrow::ListType> &list_type,
    std::shared_ptr<arrow::Array> *out_array,
    arrow::MemoryPool *memory_pool = arrow::default_memory_pool()) {
  std::unique_ptr<arrow::ArrayBuilder> value_builder;
  ARROW_RETURN_NOT_OK(
      arrow::MakeBuilder(memory_pool, list_type->value_type(), &value_builder));

  arrow::ListBuilder builder(memory_pool, std::move(value_builder), list_type);
  ARROW_RETURN_NOT_OK(
      builder.Reserve(static_cast<int64_t>(indices_in_chunked_array.size())));

  int64_t last_chunk_index = -1;
  const arrow::ListArray *cached_chunk{nullptr};

  for (const auto &pair : indices_in_chunked_array) {
    if (pair.first != last_chunk_index) {
      const auto &chunk = chunked_array->chunk(pair.first);
      cached_chunk = std::static_pointer_cast<arrow::ListArray>(chunk).get();
      last_chunk_index = pair.first;
    }

    if (cached_chunk->IsValid(pair.second)) {
      auto offset = cached_chunk->value_offset(pair.second);
      auto length = cached_chunk->value_length(pair.second);

      ARROW_RETURN_NOT_OK(builder.Append());
      auto value_builder_ptr = builder.value_builder();
      auto values = cached_chunk->values();
      ARROW_RETURN_NOT_OK(
          value_builder_ptr->AppendArraySlice(*values->data(), offset, length));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }

  return builder.Finish(out_array);
}

inline arrow::Status BuildArrayFromIndicesWithType(
    const std::shared_ptr<arrow::ChunkedArray> &chunked_array,
    const std::vector<std::pair<int64_t, int64_t>> &indices_in_table,
    std::shared_ptr<arrow::Array> *out_array,
    arrow::MemoryPool *memory_pool = arrow::default_memory_pool()) {
  auto col_data_type = chunked_array->type();
  switch (col_data_type->id()) {
    case arrow::Type::STRING:
      return BuildArrayFromIndices<arrow::StringArray, arrow::StringBuilder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::INT32:
      return BuildArrayFromIndices<arrow::Int32Array, arrow::Int32Builder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::INT64:
      return BuildArrayFromIndices<arrow::Int64Array, arrow::Int64Builder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::UINT32:
      return BuildArrayFromIndices<arrow::UInt32Array, arrow::UInt32Builder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::UINT64:
      return BuildArrayFromIndices<arrow::UInt64Array, arrow::UInt64Builder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::DOUBLE:
      return BuildArrayFromIndices<arrow::DoubleArray, arrow::DoubleBuilder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::FLOAT:
      return BuildArrayFromIndices<arrow::FloatArray, arrow::FloatBuilder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::BOOL:
      return BuildArrayFromIndices<arrow::BooleanArray, arrow::BooleanBuilder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::BINARY:
      return BuildArrayFromIndices<arrow::BinaryArray, arrow::BinaryBuilder>(
          chunked_array, indices_in_table, out_array, memory_pool);
    case arrow::Type::LIST: {
      // static_pointer_cast: switch guarantees type == LIST; avoids
      // Android RTTI divergence with Arrow static archive.
      auto list_type = std::static_pointer_cast<arrow::ListType>(col_data_type);
      return BuildListArrayFromIndices(chunked_array, indices_in_table,
                                       list_type, out_array, memory_pool);
    }
    default:
      return arrow::Status::NotImplemented("Unsupported element type: ",
                                           col_data_type->name().c_str());
  }
}

inline arrow::Status CreateRandomAccessFileByUri(
    const std::string &uri,
    std::shared_ptr<arrow::io::RandomAccessFile> *out_file,
    std::string *out_file_path, bool enable_mmap = true,
    arrow::MemoryPool *memory_pool = arrow::default_memory_pool()) {
  std::string path_from_uri, file_path;
  std::shared_ptr<arrow::fs::FileSystem> fs;
  const arrow::io::IOContext io_context(memory_pool);
  auto maybe_fs = arrow::fs::FileSystemFromUri(uri, io_context, &path_from_uri);

  if (maybe_fs.ok()) {
    fs = maybe_fs.ValueOrDie();
    *out_file_path = path_from_uri;
    // Buffer storage must not retain file-backed mappings outside its budget,
    // even when a local file URI explicitly requests mmap. Keep URI parsing
    // and the existing mmap caller's behavior unchanged.
    if (!enable_mmap && fs->type_name() == "local") {
      arrow::fs::LocalFileSystemOptions options;
      options.use_mmap = false;
      fs = std::make_shared<arrow::fs::LocalFileSystem>(options, io_context);
    }
  } else {
    arrow::fs::LocalFileSystemOptions options;
    options.use_mmap = enable_mmap;
    fs = std::make_shared<arrow::fs::LocalFileSystem>(options, io_context);
    if (uri.length() >= 2 && uri.substr(0, 2) == "./") {
      *out_file_path = uri.substr(2);
    } else {
      *out_file_path = uri;
    }
  }

  auto result = fs->OpenInputFile(*out_file_path);
  if (!result.ok()) {
    return result.status();
  }
  *out_file = result.ValueOrDie();
  return arrow::Status::OK();
}

inline std::vector<std::shared_ptr<arrow::Field>> SelectFields(
    const std::shared_ptr<arrow::Schema> &schema,
    const std::vector<std::string> &column_names) {
  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (const auto &name : column_names) {
    if (name == LOCAL_ROW_ID) {
      fields.push_back(arrow::field(LOCAL_ROW_ID, arrow::uint64()));
    } else {
      fields.push_back(schema->field(schema->GetFieldIndex(name)));
    }
  }
  return fields;
}

inline arrow::Result<std::shared_ptr<arrow::Array>> SelectArrayByIndices(
    const std::shared_ptr<arrow::Array> &arr,
    const std::vector<int32_t> &indices) {
  arrow::Int32Builder builder;
  ARROW_RETURN_NOT_OK(builder.AppendValues(indices));
  std::shared_ptr<arrow::Array> indices_array;
  ARROW_RETURN_NOT_OK(builder.Finish(&indices_array));

  return arrow::compute::Take(*arr, *indices_array);
}

inline arrow::Result<std::shared_ptr<arrow::Table>> ReadProjectedParquetBlock(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    const std::vector<std::string> &columns, arrow::MemoryPool *pool) {
  ARROW_ASSIGN_OR_RAISE(const auto mode, detail::GetParquetReadMode());
  if (mode == detail::ParquetReadMode::kBounded) {
    ARROW_ASSIGN_OR_RAISE(auto input,
                          detail::BoundedParquetFile::Open(file, pool));
    ARROW_ASSIGN_OR_RAISE(auto projection, input->project(columns));
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
    for (int group = 0; group < input->num_row_groups(); ++group) {
      if (input->row_group_rows(group) == 0) continue;
      ARROW_ASSIGN_OR_RAISE(
          auto reader, input->open_row_group(group, projection.columns, pool));
      for (;;) {
        ARROW_ASSIGN_OR_RAISE(auto batch, reader->Next());
        if (!batch) break;
        batches.push_back(std::move(batch));
      }
    }
    return arrow::Table::FromRecordBatches(projection.schema, batches);
  }

  ARROW_ASSIGN_OR_RAISE(
      auto native_reader,
      detail::OpenBudgetedParquetReader(
          file, parquet::ReaderProperties(detail::ParquetPagePool(pool))));
  std::unique_ptr<parquet::arrow::FileReader> reader;
  ARROW_RETURN_NOT_OK(parquet::arrow::FileReader::Make(
      pool, std::move(native_reader), detail::BudgetedParquetArrowProperties(),
      &reader));
  std::shared_ptr<arrow::Schema> schema;
  ARROW_RETURN_NOT_OK(reader->GetSchema(&schema));
  std::vector<int> fields;
  fields.reserve(columns.size());
  for (const auto &name : columns) {
    const auto index = schema->GetFieldIndex(name);
    if (index < 0) {
      return arrow::Status::Invalid("Missing projected Parquet column: ", name);
    }
    fields.push_back(index);
  }
  const auto leaves =
      detail::ParquetLeafColumns(*reader->parquet_reader()->metadata(), fields);
  std::shared_ptr<arrow::Table> table;
  ARROW_RETURN_NOT_OK(reader->ReadTable(leaves, &table));
  return table;
}

inline arrow::Result<std::shared_ptr<arrow::Table>> ReadProjectedIpcBlock(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    const std::vector<std::string> &columns) {
  ARROW_ASSIGN_OR_RAISE(auto source,
                        arrow::ipc::RecordBatchFileReader::Open(file));
  auto options = arrow::ipc::IpcReadOptions::Defaults();
  for (const auto &name : columns) {
    const auto index = source->schema()->GetFieldIndex(name);
    if (index < 0) {
      return arrow::Status::Invalid("Missing projected IPC column: ", name);
    }
    options.included_fields.push_back(index);
  }
  if (options.included_fields.size() !=
      static_cast<size_t>(source->schema()->num_fields())) {
    ARROW_ASSIGN_OR_RAISE(
        source, arrow::ipc::RecordBatchFileReader::Open(file, options));
  }

  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  for (int i = 0; i < source->num_record_batches(); ++i) {
    ARROW_ASSIGN_OR_RAISE(auto batch, source->ReadRecordBatch(i));
    batches.push_back(std::move(batch));
  }
  return arrow::Table::FromRecordBatches(source->schema(), batches);
}

inline arrow::Result<std::shared_ptr<arrow::Table>> ReadBlocksAsTable(
    const std::vector<BlockMeta> &scalar_blocks, const std::string &base_path,
    uint32_t segment_id, bool use_parquet,
    const std::vector<std::string> &columns) try {
  struct RowRange {
    uint32_t rows;
    std::map<std::string, std::pair<std::shared_ptr<arrow::Field>,
                                    std::shared_ptr<arrow::ChunkedArray>>>
        columns;
  };
  std::map<uint64_t, RowRange> ranges;
  auto *pool = use_parquet ? detail::GetParquetQueryMemoryPool().get()
                           : arrow::default_memory_pool();

  for (const auto &block : scalar_blocks) {
    if (block.doc_count() == 0 || block.columns().empty()) continue;

    auto &range =
        ranges.try_emplace(block.min_doc_id(), RowRange{block.doc_count(), {}})
            .first->second;
    if (range.rows != block.doc_count()) {
      return arrow::Status::Invalid("Inconsistent rows in forward block ",
                                    block.id());
    }

    std::vector<std::string> selected;
    for (const auto &name : columns) {
      if (block.contain_column(name)) selected.push_back(name);
    }
    if (selected.empty()) continue;

    const auto path = FileHelper::MakeForwardBlockPath(base_path, segment_id,
                                                       block.id(), use_parquet);
    std::shared_ptr<arrow::io::RandomAccessFile> file;
    std::string resolved_path;
    ARROW_RETURN_NOT_OK(CreateRandomAccessFileByUri(
        path, &file, &resolved_path, /*enable_mmap=*/false, pool));
    ARROW_ASSIGN_OR_RAISE(auto table,
                          use_parquet
                              ? ReadProjectedParquetBlock(file, selected, pool)
                              : ReadProjectedIpcBlock(file, selected));
    if (table->num_rows() != range.rows) {
      return arrow::Status::Invalid("Unexpected row count in forward block ",
                                    block.id());
    }
    for (const auto &name : selected) {
      const auto index = table->schema()->GetFieldIndex(name);
      if (index < 0) {
        return arrow::Status::Invalid("Missing column ", name,
                                      " in forward block ", block.id());
      }
      range.columns[name] = {table->field(index), table->column(index)};
    }
  }

  if (ranges.empty()) {
    return arrow::Status::Invalid("No valid data blocks found");
  }
  if (columns.empty()) {
    int64_t rows = 0;
    for (const auto &range : ranges) {
      rows += range.second.rows;
    }
    // ConcatenateTables derives the row count from the first column, so a
    // constant expression needs one empty table with an explicit row count.
    return arrow::Table::Make(arrow::schema({}), arrow::ChunkedArrayVector{},
                              rows);
  }
  std::vector<std::shared_ptr<arrow::Table>> tables;
  tables.reserve(ranges.size());
  for (const auto &[start_row, range] : ranges) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;
    for (const auto &column : columns) {
      auto match = range.columns.find(column);
      if (match == range.columns.end()) {
        return arrow::Status::Invalid("Missing forward column ", column,
                                      " for row range ", start_row);
      }
      fields.push_back(match->second.first);
      arrays.push_back(match->second.second);
    }
    tables.push_back(arrow::Table::Make(arrow::schema(std::move(fields)),
                                        std::move(arrays), range.rows));
  }
  return arrow::ConcatenateTables(tables);
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("DDL block read budget exhausted");
} catch (const std::exception &error) {
  return arrow::Status::IOError("Failed to read DDL blocks: ", error.what());
}

inline arrow::Result<std::shared_ptr<arrow::Table>> EvaluateExpressionOnTable(
    const std::shared_ptr<arrow::Table> &table,
    const std::string &new_column_name, const arrow::compute::Expression &expr,
    const std::shared_ptr<arrow::DataType> &expected_type,
    arrow::MemoryPool *pool = arrow::default_memory_pool()) {
  arrow::compute::ExecContext context(pool);
  arrow::compute::CastOptions cast_options;
  cast_options.to_type = expected_type;
  cast_options.allow_int_overflow = true;
  cast_options.allow_float_truncate = true;
  arrow::compute::Expression cast_expr =
      arrow::compute::call("cast", {expr}, cast_options);

  ARROW_ASSIGN_OR_RAISE(auto bound_expr,
                        cast_expr.Bind(*table->schema(), &context));

  auto batches = arrow::TableBatchReader(*table);
  std::vector<std::shared_ptr<arrow::Array>> result_arrays;

  std::shared_ptr<arrow::RecordBatch> batch;
  while (true) {
    ARROW_RETURN_NOT_OK(batches.ReadNext(&batch));
    if (!batch) break;

    arrow::compute::ExecBatch exec_batch(*batch);
    ARROW_ASSIGN_OR_RAISE(auto datum, arrow::compute::ExecuteScalarExpression(
                                          bound_expr, exec_batch, &context));

    if (datum.is_array()) {
      result_arrays.push_back(datum.make_array());
    } else if (datum.is_scalar()) {
      ARROW_ASSIGN_OR_RAISE(
          auto arr,
          arrow::MakeArrayFromScalar(*datum.scalar(), batch->num_rows(), pool));
      result_arrays.push_back(arr);
    } else {
      return arrow::Status::Invalid(
          "Expression result is neither array nor scalar");
    }
  }

  auto result_chunked =
      std::make_shared<arrow::ChunkedArray>(result_arrays, expected_type);
  auto result_field = arrow::field(new_column_name, expected_type);
  auto result_schema = arrow::schema({result_field});
  auto result_table =
      arrow::Table::Make(result_schema, {result_chunked}, table->num_rows());
  return result_table;
}

inline arrow::Status WriteColumnInBlocks(
    const std::string &column_name,
    const std::shared_ptr<arrow::ChunkedArray> &data,
    const std::vector<BlockMeta> &blocks, const std::string &base_path,
    uint32_t segment_id, std::function<BlockID()> allocate_block_id,
    bool use_parquet, std::vector<BlockMeta> *out) {
  int offset = 0;
  for (const auto &block : blocks) {
    auto slice = data->Slice(offset, block.doc_count_);
    auto field = arrow::field(column_name, slice->type());
    auto physic_schema = arrow::schema({field});
    auto table = arrow::Table::Make(arrow::schema({field}), {slice});

    BlockID block_id = allocate_block_id();
    std::string path = FileHelper::MakeForwardBlockPath(base_path, segment_id,
                                                        block_id, use_parquet);
    auto writer = ChunkedFileWriter::Open(
        path, physic_schema,
        use_parquet ? FileFormat::PARQUET : FileFormat::IPC);
    if (!writer) {
      return arrow::Status::IOError("Failed to open column writer: ", path);
    }
    ARROW_RETURN_NOT_OK(writer->write(*table));
    ARROW_RETURN_NOT_OK(writer->close());

    BlockMeta new_block(block_id, BlockType::SCALAR, block.min_doc_id_,
                        block.max_doc_id_, block.doc_count_, {column_name});

    out->push_back(new_block);

    offset += block.doc_count_;
  }
  return arrow::Status::OK();
}

inline int64_t MemorySize(const arrow::RecordBatch &batch) {
  // List offsets are not the payload: include child arrays and dictionaries.
  // Otherwise array-heavy ingestion can grow indefinitely without reaching
  // max_buffer_size, even though scalar-string ingestion flushes correctly.
  return arrow::util::TotalBufferSize(batch);
}

}  // namespace zvec
