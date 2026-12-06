// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/index/storage/parquet_nested_decode.h"
#include <algorithm>
#include <limits>
#include <arrow/array.h>
#include <arrow/buffer.h>
#include <arrow/stl_allocator.h>
#include <arrow/util/bit_util.h>
#include <parquet/schema.h>
#include "db/index/storage/parquet_leaf_values.h"

namespace zvec::detail {
namespace {
using PNode = parquet::schema::Node;
using PGroup = parquet::schema::GroupNode;
enum class Kind { leaf, structure, list, large_list, fixed_list, map };
struct Plan {
  const arrow::Field *field;
  Kind kind;
  int definition, repetition, ancestor;
  size_t first_leaf, end_leaf, subtree_end;
};
struct Leaf {
  std::unique_ptr<ParquetLeafDecoder> reader;
  ParquetLeafBatch batch;
};
// STL signals allocation failure with bad_alloc. Preserve the original pool
// status so permanent allocation limits survive construction of cursor state.
class CursorControlPool : public arrow::ProxyMemoryPool {
 public:
  using arrow::ProxyMemoryPool::ProxyMemoryPool;
  arrow::Status Allocate(int64_t size, int64_t alignment,
                         uint8_t **out) override {
    auto status = arrow::ProxyMemoryPool::Allocate(size, alignment, out);
    if (!status.ok()) failure = status;
    return status;
  }
  arrow::Status failure;
};
template <class T>
using ManagedVector = std::vector<T, arrow::stl::allocator<T>>;

struct Shape {
  int64_t slots = 0, nulls = 0, children = 0;
};

// Each physical descendant independently describes when this parent is
// absent, null, empty, or has a new child. Descendant continuations do not
// create another parent slot. A batch always starts on a complete row.
template <class OnSlot>
arrow::Result<Shape> VisitSlots(const Plan &p, const ParquetLeafBatch &b,
                                OnSlot emit) {
  const bool list = p.kind != Kind::leaf && p.kind != Kind::structure;
  Shape shape;
  bool active = false, valid = false, has_elements = false;
  int64_t count = 0;
  auto finish = [&] {
    if (!active) return arrow::Status::OK();
    auto status = emit(shape.slots, valid, count, shape.children);
    ++shape.slots;
    shape.nulls += !valid;
    shape.children += count;
    return status;
  };
  for (int64_t i = 0; i < b.num_levels; ++i) {
    const int r = b.repetitions ? b.repetitions[i] : 0;
    const int d = b.definitions ? b.definitions[i] : 0;
    if (r <= p.repetition) {
      ARROW_RETURN_NOT_OK(finish());
      active = d >= p.ancestor;
      valid = d >= p.definition;
      has_elements = d > p.definition;
      count = 0;
    }
    if (list && r > p.repetition &&
        (!active || !has_elements || d <= p.definition)) {
      return arrow::Status::Invalid(
          "Parquet continuation of missing or empty list in ", p.field->name());
    }
    if (list && active && d > p.definition && r <= p.repetition + 1) ++count;
  }
  ARROW_RETURN_NOT_OK(finish());
  return shape;
}
struct CountOnly {
  arrow::Status operator()(int64_t, bool, int64_t, int64_t) const {
    return arrow::Status::OK();
  }
};

class NestedDecoder final : public ParquetColumnDecoder {
 public:
  NestedDecoder(std::shared_ptr<arrow::Field> field, arrow::MemoryPool *pool,
                int64_t rows)
      : field_(std::move(field)),
        pool_(pool),
        remaining_(rows),
        control_pool_(pool),
        plans_(arrow::stl::allocator<Plan>(&control_pool_)),
        leaves_(arrow::stl::allocator<Leaf>(&control_pool_)) {}

  arrow::Status Init(const std::shared_ptr<arrow::io::RandomAccessFile> &file,
                     const parquet::SchemaDescriptor &schema,
                     const std::vector<ParquetDecodeChunk> &chunks,
                     arrow::MemoryPool *page_pool) try {
    auto *root = schema.group_node();
    if (!root || root->field_count() != 1 || schema.num_columns() < 1 ||
        static_cast<size_t>(schema.num_columns()) != chunks.size())
      return arrow::Status::Invalid(
          "Expected one projected Parquet field and its physical chunks");
    leaves_.reserve(chunks.size());
    size_t next_leaf = 0;
    ARROW_RETURN_NOT_OK(AddPlan(*field_, *root->field(0), schema, 0, 0, 0,
                                false, 0, &next_leaf));
    if (next_leaf != chunks.size())
      return arrow::Status::Invalid("Projected Parquet leaf count differs");
    for (const auto &p : plans_) {
      if (p.kind != Kind::leaf) continue;
      const size_t k = p.first_leaf;
      ARROW_ASSIGN_OR_RAISE(
          auto reader,
          ParquetLeafDecoder::Open(file, p.field->type(),
                                   *schema.Column(static_cast<int>(k)),
                                   chunks[k], remaining_, pool_, page_pool));
      leaves_.push_back({std::move(reader), {}});
    }
    return arrow::Status::OK();
  } catch (const std::bad_alloc &) {
    if (!control_pool_.failure.ok()) return std::move(control_pool_.failure);
    throw;
  }

  arrow::Result<std::shared_ptr<arrow::Array>> NextRows(
      int64_t max_rows) override {
    if (!failure_.ok()) return failure_;
    if (max_rows <= 0)
      return arrow::Status::Invalid("Non-positive nested Parquet batch size");
    if (!remaining_) return nullptr;
    const auto rows = std::min(max_rows, remaining_);
    auto result = Read(rows);
    for (auto &leaf : leaves_) leaf.batch = {};
    if (!result.ok()) {
      leaves_.clear();
      failure_ = result.status();
      return failure_;
    }
    remaining_ -= rows;
    if (!remaining_) leaves_.clear();
    return result;
  }

 private:
  arrow::Status AddPlan(const arrow::Field &field, const PNode &physical,
                        const parquet::SchemaDescriptor &schema, int def,
                        int rep, int ancestor, bool map_entry, int depth,
                        size_t *next_leaf) {
    if (depth > 64)
      return arrow::Status::NotImplemented(
          "Nested Parquet projection exceeds depth limit");
    if (physical.is_repeated() != map_entry)
      return arrow::Status::NotImplemented(
          "Expected a standard three-level Parquet list or map");
    def += physical.is_optional();
    auto type = field.type();
    Kind kind = Kind::leaf;
    switch (type->id()) {
      case arrow::Type::STRUCT:
        kind = Kind::structure;
        break;
      case arrow::Type::LIST:
        kind = Kind::list;
        break;
      case arrow::Type::FIXED_SIZE_LIST:
        kind = Kind::fixed_list;
        break;
      case arrow::Type::LARGE_LIST:
        kind = Kind::large_list;
        break;
      case arrow::Type::MAP:
        kind = Kind::map;
        break;
      default:
        break;
    }
    size_t ix = plans_.size();
    plans_.push_back({&field, kind, def, rep, ancestor, *next_leaf, 0, 0});
    if (kind == Kind::leaf) {
      if (!physical.is_primitive() ||
          *next_leaf >= static_cast<size_t>(schema.num_columns()))
        return arrow::Status::NotImplemented(
            "Unsupported nested Parquet field ", field.name());
      const auto *descriptor = schema.Column(static_cast<int>(*next_leaf));
      if (descriptor->schema_node().get() != &physical ||
          descriptor->max_definition_level() != def ||
          descriptor->max_repetition_level() != rep)
        return arrow::Status::Invalid(
            "Nested Parquet physical path mismatch for ", field.name());
      ++*next_leaf;
    } else {
      if (!physical.is_group())
        return arrow::Status::Invalid("Expected Parquet group ", field.name());
      auto &group = static_cast<const PGroup &>(physical);
      if (kind == Kind::structure) {
        if (group.field_count() == 0 ||
            group.field_count() != type->num_fields())
          return arrow::Status::Invalid(
              "Invalid Parquet struct field count for ", field.name());
        for (int i = 0; i < group.field_count(); ++i) {
          if (group.field(i)->name() != type->field(i)->name())
            return arrow::Status::Invalid(
                "Parquet struct child path differs for ", field.name());
          ARROW_RETURN_NOT_OK(AddPlan(*type->field(i), *group.field(i), schema,
                                      def, rep, ancestor, false, depth + 1,
                                      next_leaf));
        }
      } else {
        if (group.field_count() != 1 || !group.field(0)->is_group() ||
            !group.field(0)->is_repeated())
          return arrow::Status::NotImplemented(
              "Expected repeated group in three-level list or map ",
              field.name());
        const auto &repeated = static_cast<const PGroup &>(*group.field(0));
        const bool map = kind == Kind::map;
        if (map ? (repeated.field_count() != 2 ||
                   !repeated.field(0)->is_required())
                : repeated.field_count() != 1)
          return arrow::Status::Invalid(
              "Invalid list element or map entry for ", field.name());
        ARROW_RETURN_NOT_OK(AddPlan(
            *type->field(0),
            map ? static_cast<const PNode &>(repeated) : *repeated.field(0),
            schema, def + 1, rep + 1, def + 1, map, depth + 1, next_leaf));
      }
    }
    plans_[ix].subtree_end = plans_.size();
    plans_[ix].end_leaf = *next_leaf;
    return arrow::Status::OK();
  }

  arrow::Result<std::shared_ptr<arrow::Array>> Read(int64_t rows) try {
    for (auto &l : leaves_) {
      ARROW_ASSIGN_OR_RAISE(l.batch, l.reader->NextRows(rows));
      if (l.batch.num_rows != rows || !l.batch.values ||
          l.batch.num_levels < rows ||
          (l.batch.repetitions && l.batch.repetitions[0] != 0))
        return arrow::Status::Invalid(
            "Inconsistent Parquet nested row boundary");
    }
    ARROW_ASSIGN_OR_RAISE(auto data, Build(0));
    if (data->length != rows)
      return arrow::Status::Invalid("Nested Parquet row count differs");
    return arrow::MakeArray(std::move(data));
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Allocating nested Parquet batch");
  }

  arrow::Result<std::shared_ptr<arrow::ArrayData>> Build(size_t ix) {
    const Plan &p = plans_[ix];
    auto &anchor = leaves_[p.first_leaf].batch;
    if (p.kind == Kind::leaf) {
      ARROW_ASSIGN_OR_RAISE(
          auto shape,
          VisitSlots(p, anchor,
                     [&](int64_t slot, bool valid, int64_t, int64_t) {
                       if (slot >= anchor.values->length() ||
                           anchor.values->IsValid(slot) != valid)
                         return arrow::Status::Invalid(
                             "Parquet value validity differs from levels in ",
                             p.field->name());
                       return arrow::Status::OK();
                     }));
      if (shape.slots != anchor.values->length())
        return arrow::Status::Invalid("Leaf slot count mismatch in ",
                                      p.field->name());
      return anchor.values->data();
    }
    ARROW_ASSIGN_OR_RAISE(auto shape, VisitSlots(p, anchor, CountOnly{}));
    const bool list = p.kind != Kind::structure;
    const bool wide = p.kind == Kind::large_list;
    const bool fixed = p.kind == Kind::fixed_list;
    const int32_t fixed_width =
        fixed ? static_cast<const arrow::FixedSizeListType &>(*p.field->type())
                    .list_size()
              : 0;
    const bool variable_offsets = list && !fixed;
    std::shared_ptr<arrow::Buffer> valid, offsets;
    if (shape.nulls) {
      ARROW_ASSIGN_OR_RAISE(valid,
                            arrow::AllocateEmptyBitmap(shape.slots, pool_));
    }
    if (variable_offsets) {
      int width = wide ? sizeof(int64_t) : sizeof(int32_t);
      if (shape.slots >= INT64_MAX / width ||
          (!wide && shape.children > INT32_MAX))
        return arrow::Status::CapacityError(
            "Nested Parquet offsets exceed Arrow type");
      ARROW_ASSIGN_OR_RAISE(
          offsets, arrow::AllocateBuffer((shape.slots + 1) * width, pool_));
      if (wide)
        offsets->mutable_data_as<int64_t>()[0] = 0;
      else
        offsets->mutable_data_as<int32_t>()[0] = 0;
    }
    for (size_t k = p.first_leaf; k < p.end_leaf; ++k) {
      auto slot = [&](int64_t i, bool is_valid, int64_t count, int64_t start) {
        if (i >= shape.slots)
          return arrow::Status::Invalid("Extra shared parent slot in ",
                                        p.field->name());
        if (fixed && count != (is_valid ? fixed_width : 0))
          return arrow::Status::Invalid(
              "Parquet cardinality differs from fixed-size list ",
              p.field->name());
        if (k == p.first_leaf) {
          if (valid && is_valid)
            arrow::bit_util::SetBit(valid->mutable_data(), i);
          if (variable_offsets && wide)
            offsets->mutable_data_as<int64_t>()[i + 1] = start + count;
          if (variable_offsets && !wide)
            offsets->mutable_data_as<int32_t>()[i + 1] =
                static_cast<int32_t>(start + count);
        } else {
          bool expected = !valid || arrow::bit_util::GetBit(valid->data(), i);
          if (is_valid != expected ||
              (variable_offsets &&
               (wide ? offsets->data_as<int64_t>()[i + 1]
                     : offsets->data_as<int32_t>()[i + 1]) != start + count))
            return arrow::Status::Invalid(
                "Parquet leaf streams disagree on shared parent in ",
                p.field->name());
        }
        return arrow::Status::OK();
      };
      ARROW_ASSIGN_OR_RAISE(auto other, VisitSlots(p, leaves_[k].batch, slot));
      if (other.slots != shape.slots)
        return arrow::Status::Invalid("Missing shared parent slots in ",
                                      p.field->name());
    }
    // ArrayData owns one child handle per schema field. All buffers whose
    // sizes depend on rows, levels or values come from the output pool.
    std::vector<std::shared_ptr<arrow::ArrayData>> children;
    children.reserve(p.field->type()->num_fields());
    for (size_t child = ix + 1; child < p.subtree_end;
         child = plans_[child].subtree_end) {
      ARROW_ASSIGN_OR_RAISE(auto data, Build(child));
      if (data->length != (list ? shape.children : shape.slots))
        return arrow::Status::Invalid("Parquet child cardinality differs in ",
                                      p.field->name());
      if (fixed) {
        ARROW_ASSIGN_OR_RAISE(
            data,
            PadFixedParquetValues(std::move(data), fixed_width, shape.slots,
                                  shape.nulls, valid, pool_));
      }
      children.push_back(std::move(data));
    }
    if (p.kind == Kind::map && (children[0]->GetNullCount() ||
                                children[0]->child_data[0]->GetNullCount()))
      return arrow::Status::Invalid("Null Parquet map entry or key");
    std::vector<std::shared_ptr<arrow::Buffer>> buffers{std::move(valid)};
    if (variable_offsets) buffers.push_back(std::move(offsets));
    return arrow::ArrayData::Make(p.field->type(), shape.slots,
                                  std::move(buffers), std::move(children),
                                  shape.nulls);
  }
  std::shared_ptr<arrow::Field> field_;
  arrow::MemoryPool *pool_;
  int64_t remaining_;
  CursorControlPool control_pool_;
  ManagedVector<Plan> plans_;
  ManagedVector<Leaf> leaves_;
  arrow::Status failure_;
};
}  // namespace

arrow::Result<std::unique_ptr<ParquetColumnDecoder>> OpenNestedParquetColumn(
    std::shared_ptr<arrow::io::RandomAccessFile> file,
    std::shared_ptr<arrow::Field> field,
    const parquet::SchemaDescriptor &schema,
    const std::vector<ParquetDecodeChunk> &chunks, int64_t group_rows,
    arrow::MemoryPool *output_pool, arrow::MemoryPool *page_pool) {
  if (!field || !file || !output_pool || !page_pool || group_rows < 0)
    return arrow::Status::Invalid("Invalid Parquet nested decoder input");
  try {
    auto out = std::make_unique<NestedDecoder>(std::move(field), output_pool,
                                               group_rows);
    ARROW_RETURN_NOT_OK(out->Init(file, schema, chunks, page_pool));
    return out;
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Cannot allocate nested Parquet decoder");
  }
}
}  // namespace zvec::detail
