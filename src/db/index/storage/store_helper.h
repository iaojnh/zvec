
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
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/options.h>
#include <arrow/ipc/reader.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <parquet/arrow/reader.h>
#include <parquet/exception.h>
#include <zvec/db/doc.h>
#include <zvec/db/schema.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/index/common/meta.h"
#include "db/index/storage/parquet_managed_reader.h"
#include "db/index/storage/parquet_memory_pool.h"
#include "chunked_file_writer.h"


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
    std::vector<std::shared_ptr<arrow::Scalar>> ordered_scalars,
    std::shared_ptr<arrow::Array> *out, arrow::MemoryPool *pool) {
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
    std::vector<std::shared_ptr<arrow::Scalar>> ordered_scalars,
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
    std::vector<std::shared_ptr<arrow::Scalar>> ordered_scalars,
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
    std::vector<std::shared_ptr<arrow::Scalar>> ordered_scalars,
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
    std::shared_ptr<arrow::Array> *out_array) {
  BuilderType builder;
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
    std::shared_ptr<arrow::Array> *out_array) {
  arrow::StringBuilder builder;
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
    std::shared_ptr<arrow::Array> *out_array) {
  std::unique_ptr<arrow::ArrayBuilder> value_builder;
  ARROW_RETURN_NOT_OK(arrow::MakeBuilder(
      arrow::default_memory_pool(), list_type->value_type(), &value_builder));

  arrow::ListBuilder builder(arrow::default_memory_pool(),
                             std::move(value_builder), list_type);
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
    std::shared_ptr<arrow::Array> *out_array) {
  auto col_data_type = chunked_array->type();
  switch (col_data_type->id()) {
    case arrow::Type::STRING:
      return BuildArrayFromIndices<arrow::StringArray, arrow::StringBuilder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::INT32:
      return BuildArrayFromIndices<arrow::Int32Array, arrow::Int32Builder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::INT64:
      return BuildArrayFromIndices<arrow::Int64Array, arrow::Int64Builder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::UINT32:
      return BuildArrayFromIndices<arrow::UInt32Array, arrow::UInt32Builder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::UINT64:
      return BuildArrayFromIndices<arrow::UInt64Array, arrow::UInt64Builder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::DOUBLE:
      return BuildArrayFromIndices<arrow::DoubleArray, arrow::DoubleBuilder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::FLOAT:
      return BuildArrayFromIndices<arrow::FloatArray, arrow::FloatBuilder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::BOOL:
      return BuildArrayFromIndices<arrow::BooleanArray, arrow::BooleanBuilder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::BINARY:
      return BuildArrayFromIndices<arrow::BinaryArray, arrow::BinaryBuilder>(
          chunked_array, indices_in_table, out_array);
    case arrow::Type::LIST: {
      // static_pointer_cast: switch guarantees type == LIST; avoids
      // Android RTTI divergence with Arrow static archive.
      auto list_type = std::static_pointer_cast<arrow::ListType>(col_data_type);
      return BuildListArrayFromIndices(chunked_array, indices_in_table,
                                       list_type, out_array);
    }
    default:
      return arrow::Status::NotImplemented("Unsupported element type: ",
                                           col_data_type->name().c_str());
  }
}

inline arrow::Status CreateRandomAccessFileByUri(
    const std::string &uri,
    std::shared_ptr<arrow::io::RandomAccessFile> *out_file,
    std::string *out_file_path,
    const arrow::io::IOContext &io = arrow::io::default_io_context(),
    bool use_mmap = true) {
  std::string path_from_uri, file_path;
  std::shared_ptr<arrow::fs::FileSystem> fs;
  auto maybe_fs = arrow::fs::FileSystemFromUri(uri, io, &path_from_uri);

  if (maybe_fs.ok()) {
    fs = maybe_fs.ValueOrDie();
    *out_file_path = path_from_uri;
  } else {
    arrow::fs::LocalFileSystemOptions options;
    options.use_mmap = use_mmap;
    fs = std::make_shared<arrow::fs::LocalFileSystem>(options, io);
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

class BlockBatchStream {
 public:
  static arrow::Result<BlockBatchStream> Open(
      const std::string &path, const std::vector<std::string> &columns,
      bool use_parquet, arrow::MemoryPool *pool) {
    BlockBatchStream stream;
    stream.use_parquet_ = use_parquet;
    ARROW_ASSIGN_OR_RAISE(stream.file_,
                          arrow::io::ReadableFile::Open(path, pool));
    if (use_parquet) {
      ARROW_ASSIGN_OR_RAISE(
          stream.parquet_reader_,
          detail::OpenManagedParquetReader(stream.file_, pool));
      std::shared_ptr<arrow::Schema> schema;
      ARROW_RETURN_NOT_OK(stream.parquet_reader_->GetSchema(&schema));
      std::vector<int> fields;
      fields.reserve(columns.size());
      for (const auto &name : columns) {
        const int index = schema->GetFieldIndex(name);
        if (index < 0) {
          return arrow::Status::Invalid("Missing projected Parquet column: ",
                                        name);
        }
        fields.push_back(index);
      }
      stream.parquet_leaves_ = detail::ParquetLeafColumns(
          *stream.parquet_reader_->parquet_reader()->metadata(), fields);
      stream.num_groups_ = stream.parquet_reader_->num_row_groups();
    } else {
      ARROW_ASSIGN_OR_RAISE(
          stream.ipc_reader_,
          arrow::ipc::RecordBatchFileReader::Open(stream.file_));
      auto options = arrow::ipc::IpcReadOptions::Defaults();
      for (const auto &name : columns) {
        const int index = stream.ipc_reader_->schema()->GetFieldIndex(name);
        if (index < 0) {
          return arrow::Status::Invalid("Missing projected IPC column: ", name);
        }
        options.included_fields.push_back(index);
      }
      if (options.included_fields.size() !=
          static_cast<size_t>(stream.ipc_reader_->schema()->num_fields())) {
        ARROW_ASSIGN_OR_RAISE(
            stream.ipc_reader_,
            arrow::ipc::RecordBatchFileReader::Open(stream.file_, options));
      }
      stream.num_groups_ = stream.ipc_reader_->num_record_batches();
    }
    return stream;
  }

  arrow::Status ensure_ready() {
    while (!current_) {
      if (use_parquet_) {
        if (!group_reader_) {
          if (next_group_ >= num_groups_) return arrow::Status::OK();
          const auto &metadata = *parquet_reader_->parquet_reader()->metadata();
          const int64_t batch_rows = detail::ParquetDecodeBatchRows(
              metadata, next_group_, parquet_leaves_);
          ARROW_ASSIGN_OR_RAISE(
              group_reader_,
              detail::BudgetedParquetBatchReader::Make(
                  *parquet_reader_, next_group_, parquet_leaves_, batch_rows));
          ++next_group_;
        }
        ARROW_RETURN_NOT_OK(group_reader_->ReadNext(&current_));
        if (!current_) {
          group_reader_.reset();
          continue;
        }
      } else {
        if (next_group_ >= num_groups_) return arrow::Status::OK();
        ARROW_ASSIGN_OR_RAISE(current_,
                              ipc_reader_->ReadRecordBatch(next_group_++));
      }
      if (current_ && current_->num_rows() == 0) {
        current_.reset();
      }
    }
    return arrow::Status::OK();
  }

  bool eof() const {
    return !current_;
  }

  int64_t remaining() const {
    return current_ ? current_->num_rows() - offset_ : 0;
  }

  std::shared_ptr<arrow::RecordBatch> take(int64_t count) {
    auto slice = (offset_ == 0 && count == current_->num_rows())
                     ? current_
                     : current_->Slice(offset_, count);
    offset_ += count;
    if (offset_ >= current_->num_rows()) {
      current_.reset();
      offset_ = 0;
    }
    return slice;
  }

 private:
  bool use_parquet_{false};
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  std::unique_ptr<parquet::arrow::FileReader> parquet_reader_;
  std::vector<int> parquet_leaves_;
  std::unique_ptr<arrow::RecordBatchReader> group_reader_;
  std::shared_ptr<arrow::ipc::RecordBatchFileReader> ipc_reader_;
  int next_group_{0};
  int num_groups_{0};
  std::shared_ptr<arrow::RecordBatch> current_;
  int64_t offset_{0};
};

// Stream a new or altered scalar column block-by-block and batch-by-batch,
// releasing decoded input and evaluated output buffers after each batch so
// peak DDL memory stays bounded by a single batch instead of the whole segment.
inline arrow::Status StreamColumnInBlocks(
    const std::string &column_name,
    const std::shared_ptr<arrow::DataType> &expected_type,
    const std::optional<arrow::compute::Expression> &expr,
    const std::vector<std::string> &projected_columns,
    const std::vector<BlockMeta> &scalar_blocks,
    const std::vector<BlockMeta> &target_blocks, const std::string &base_path,
    uint32_t segment_id,
    std::function<arrow::Result<BlockID>()> allocate_block_id, bool use_parquet,
    arrow::MemoryPool *eval_pool, std::vector<BlockMeta> *out) try {
  if (target_blocks.empty()) {
    return arrow::Status::Invalid("No valid data blocks found");
  }
  auto *read_pool = use_parquet ? detail::GetParquetQueryMemoryPool().get()
                                : arrow::default_memory_pool();
  auto out_field = arrow::field(column_name, expected_type);
  auto out_schema = arrow::schema({out_field});

  arrow::compute::ExecContext context(eval_pool);
  std::optional<arrow::compute::Expression> cast_expr;
  if (expr.has_value()) {
    arrow::compute::CastOptions cast_options;
    cast_options.to_type = expected_type;
    cast_options.allow_int_overflow = true;
    cast_options.allow_float_truncate = true;
    cast_expr = arrow::compute::call("cast", {*expr}, cast_options);
  }

  auto eval_batch = [&](const arrow::compute::Expression &bound_expr,
                        const arrow::RecordBatch &in_batch)
      -> arrow::Result<std::shared_ptr<arrow::Array>> {
    arrow::compute::ExecBatch exec_batch(in_batch);
    ARROW_ASSIGN_OR_RAISE(auto datum, arrow::compute::ExecuteScalarExpression(
                                          bound_expr, exec_batch, &context));
    if (datum.is_array()) {
      return datum.make_array();
    }
    if (datum.is_scalar()) {
      return arrow::MakeArrayFromScalar(*datum.scalar(), in_batch.num_rows(),
                                        eval_pool);
    }
    return arrow::Status::Invalid(
        "Expression result is neither array nor scalar");
  };

  constexpr int64_t kGeneratedBatchRows = 8192;
  out->reserve(target_blocks.size());

  std::vector<std::filesystem::path> created_paths;
  created_paths.reserve(target_blocks.size());
  std::unique_ptr<ChunkedFileWriter> active_writer;
  bool committed = false;
  auto cleanup_outputs = ailego::ScopeGuard::Make([&] {
    if (committed) {
      return;
    }
    try {
      // Close any open file handle before removing partial files (required on
      // Windows and keeps descriptor cleanup deterministic on POSIX).
      active_writer.reset();
      for (const auto &path : created_paths) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
      }
      out->clear();
    } catch (...) {
      // Never allow cleanup to throw out of a ScopeGuard destructor.
    }
  });

  for (const auto &target : target_blocks) {
    ARROW_ASSIGN_OR_RAISE(BlockID block_id, allocate_block_id());
    const std::string out_path = FileHelper::MakeForwardBlockPath(
        base_path, segment_id, block_id, use_parquet);
    created_paths.push_back(std::filesystem::u8path(out_path));
    ARROW_ASSIGN_OR_RAISE(
        active_writer,
        ChunkedFileWriter::OpenResult(
            out_path, out_schema,
            use_parquet ? FileFormat::PARQUET : FileFormat::IPC,
            use_parquet ? eval_pool : arrow::default_memory_pool(),
            use_parquet ? kGeneratedBatchRows : 0));
    auto &writer = active_writer;

    if (!cast_expr.has_value()) {
      int64_t remaining = target.doc_count_;
      while (remaining > 0) {
        const int64_t step = std::min(remaining, kGeneratedBatchRows);
        ARROW_ASSIGN_OR_RAISE(
            auto null_array,
            arrow::MakeArrayOfNull(expected_type, step, eval_pool));
        auto out_batch =
            arrow::RecordBatch::Make(out_schema, step, {std::move(null_array)});
        ARROW_RETURN_NOT_OK(writer->write(*out_batch));
        remaining -= step;
      }
    } else if (projected_columns.empty()) {
      auto empty_schema = arrow::schema({});
      ARROW_ASSIGN_OR_RAISE(auto bound_expr,
                            cast_expr->Bind(*empty_schema, &context));
      int64_t remaining = target.doc_count_;
      while (remaining > 0) {
        const int64_t step = std::min(remaining, kGeneratedBatchRows);
        auto empty_batch =
            arrow::RecordBatch::Make(empty_schema, step, arrow::ArrayVector{});
        ARROW_ASSIGN_OR_RAISE(auto arr, eval_batch(bound_expr, *empty_batch));
        auto out_batch =
            arrow::RecordBatch::Make(out_schema, step, {std::move(arr)});
        ARROW_RETURN_NOT_OK(writer->write(*out_batch));
        remaining -= step;
      }
    } else {
      // Group projected columns by source block covering this row range.
      std::vector<BlockBatchStream> streams;
      std::vector<std::vector<std::string>> stream_columns;
      std::vector<std::string> remaining_cols = projected_columns;

      for (const auto &src : scalar_blocks) {
        if (src.min_doc_id() != target.min_doc_id()) continue;
        if (src.doc_count() != target.doc_count()) {
          return arrow::Status::Invalid("Inconsistent rows in forward block ",
                                        src.id());
        }
        std::vector<std::string> selected;
        for (auto it = remaining_cols.begin(); it != remaining_cols.end();) {
          if (src.contain_column(*it)) {
            selected.push_back(*it);
            it = remaining_cols.erase(it);
          } else {
            ++it;
          }
        }
        if (selected.empty()) continue;
        const auto src_path = FileHelper::MakeForwardBlockPath(
            base_path, segment_id, src.id(), use_parquet);
        ARROW_ASSIGN_OR_RAISE(
            auto stream,
            BlockBatchStream::Open(src_path, selected, use_parquet, read_pool));
        streams.push_back(std::move(stream));
        stream_columns.push_back(std::move(selected));
        if (remaining_cols.empty()) break;
      }
      if (!remaining_cols.empty()) {
        return arrow::Status::Invalid("Missing forward column ",
                                      remaining_cols.front(), " for row range ",
                                      target.min_doc_id());
      }

      std::optional<arrow::compute::Expression> bound_expr;
      int64_t rows_written = 0;
      while (true) {
        int64_t step = std::numeric_limits<int64_t>::max();
        bool any_eof = false;
        for (auto &stream : streams) {
          ARROW_RETURN_NOT_OK(stream.ensure_ready());
          if (stream.eof()) {
            any_eof = true;
          } else {
            step = std::min(step, stream.remaining());
          }
        }
        if (any_eof) {
          for (const auto &stream : streams) {
            if (!stream.eof()) {
              return arrow::Status::Invalid(
                  "Mismatched row counts across column blocks for row range ",
                  target.min_doc_id());
            }
          }
          break;
        }
        arrow::FieldVector batch_fields;
        arrow::ArrayVector batch_arrays;
        batch_fields.reserve(projected_columns.size());
        batch_arrays.reserve(projected_columns.size());
        for (size_t s = 0; s < streams.size(); ++s) {
          auto slice = streams[s].take(step);
          for (const auto &col_name : stream_columns[s]) {
            const int idx = slice->schema()->GetFieldIndex(col_name);
            if (idx < 0) {
              return arrow::Status::Invalid("Missing column ", col_name,
                                            " in forward block");
            }
            batch_fields.push_back(slice->schema()->field(idx));
            batch_arrays.push_back(slice->column(idx));
          }
        }
        auto in_batch =
            arrow::RecordBatch::Make(arrow::schema(std::move(batch_fields)),
                                     step, std::move(batch_arrays));
        if (!bound_expr.has_value()) {
          ARROW_ASSIGN_OR_RAISE(bound_expr,
                                cast_expr->Bind(*in_batch->schema(), &context));
        }
        ARROW_ASSIGN_OR_RAISE(auto arr, eval_batch(*bound_expr, *in_batch));
        in_batch.reset();
        auto out_batch =
            arrow::RecordBatch::Make(out_schema, step, {std::move(arr)});
        ARROW_RETURN_NOT_OK(writer->write(*out_batch));
        rows_written += step;
      }
      if (rows_written != target.doc_count_) {
        return arrow::Status::Invalid("Unexpected row count in forward block ",
                                      block_id);
      }
    }

    ARROW_RETURN_NOT_OK(writer->close());
    active_writer.reset();
    out->emplace_back(block_id, BlockType::SCALAR, target.min_doc_id_,
                      target.max_doc_id_, target.doc_count_,
                      std::vector<std::string>{column_name});
  }
  committed = true;
  return arrow::Status::OK();
} catch (const parquet::ParquetStatusException &error) {
  return error.status();
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("DDL block read budget exhausted");
} catch (const std::exception &error) {
  return arrow::Status::IOError("Failed to stream DDL blocks: ", error.what());
}

inline int64_t MemorySize(const arrow::RecordBatch &batch) {
  int64_t total = 0;
  for (int i = 0; i < batch.num_columns(); ++i) {
    const auto &array = batch.column(i);
    const auto &data = array->data();
    for (const auto &buffer : data->buffers) {
      if (buffer) {
        total += buffer->size();
      }
    }
  }
  return total;
}

}  // namespace zvec
