// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/index/storage/parquet_field_projection.h"
#include <atomic>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <parquet/arrow/schema.h>
#include <parquet/exception.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::detail {
namespace {
using Directory = ParquetFooterDirectory;
using Input = Directory::Input;
using Node = Directory::Node;
using Logical = parquet::LogicalType;
using Legacy = parquet::ConvertedType;
using ailego::MemoryLimitPool;
using ailego::ProcessRssBudget;
using parquet::schema::GroupNode;
using parquet::schema::NodePtr;
using parquet::schema::NodeVector;
using parquet::schema::PrimitiveNode;

constexpr char kProjectionPressure[] = "zvec.parquet.projection_pressure";

class ProjectionPressure final : public arrow::StatusDetail {
 public:
  explicit ProjectionPressure(bool over_capacity)
      : exceeds_limit(over_capacity) {}

  const char *type_id() const override {
    return kProjectionPressure;
  }
  std::string ToString() const override {
    return "Parquet schema projection estimate";
  }
  const bool exceeds_limit;
};

arrow::Status EstimateRefused(size_t peak_bytes, bool exceeds_limit) {
  static const auto pressure = std::make_shared<ProjectionPressure>(false);
  static const auto capacity = std::make_shared<ProjectionPressure>(true);
  auto message = exceeds_limit ? " exceeds configured capacity"
                               : " is temporarily unavailable";
  return arrow::Status::OutOfMemory("Parquet schema projection estimate of ",
                                    peak_bytes, " bytes", message)
      .WithDetail(exceeds_limit ? capacity : pressure);
}

bool AddProduct(size_t &total, uint64_t count, uint64_t width) {
  if (width && count > (std::numeric_limits<size_t>::max() - total) / width)
    return false;
  total += static_cast<size_t>(count * width);
  return true;
}

struct ProjectionCounters {
  std::atomic<size_t> attempts{0};
  std::atomic<size_t> refusals{0};
  std::atomic<size_t> over_capacity_refusals{0};
  std::atomic<size_t> live_bytes{0};
  std::atomic<size_t> peak_bytes{0};
  std::atomic<size_t> builders{0};
  std::atomic<size_t> peak_builders{0};
};

ProjectionCounters &Counters(ParquetProjectionShape shape) {
  static ProjectionCounters flat;
  static ProjectionCounters nested;
  return shape == ParquetProjectionShape::Flat ? flat : nested;
}

void AddToGauge(std::atomic<size_t> &live, std::atomic<size_t> &peak,
                size_t amount) {
  const auto value = live.fetch_add(amount, std::memory_order_relaxed) + amount;
  auto high = peak.load(std::memory_order_relaxed);
  while (high < value &&
         !peak.compare_exchange_weak(high, value, std::memory_order_relaxed)) {
  }
}

// Destroy the private heap objects before relinquishing their estimate.
class ProjectionLease {
 public:
  ProjectionLease() = default;
  ProjectionLease(const ProjectionLease &) = delete;
  ProjectionLease &operator=(const ProjectionLease &) = delete;
  ~ProjectionLease() {
    if (!counters_) return;
    MemoryLimitPool::get_instance().release_heap_external(
        charge_, ProcessRssBudget::HeapProjection::Full(charge_, stamp_));
    counters_->live_bytes.fetch_sub(estimate_, std::memory_order_relaxed);
  }

  void Adopt(ProjectionCounters &counters, size_t estimate, size_t charge,
             ProcessRssBudget::MaterializationStamp stamp) {
    counters_ = &counters;
    estimate_ = estimate;
    charge_ = charge;
    stamp_ = stamp;
  }

 private:
  ProjectionCounters *counters_ = nullptr;
  size_t estimate_ = 0;
  size_t charge_ = 0;
  ProcessRssBudget::MaterializationStamp stamp_{};
};

class ProjectionAdmission {
 public:
  explicit ProjectionAdmission(ProjectionCounters &counters)
      : counters_(counters),
        pending_(pool_, MemoryLimitPool::PendingAllocation::Kind::kWorkspace) {}
  ~ProjectionAdmission() {
    if (!active_) return;
    counters_.live_bytes.fetch_sub(remaining_, std::memory_order_relaxed);
    counters_.builders.fetch_sub(1, std::memory_order_relaxed);
  }

  arrow::Status Reserve(size_t estimate, size_t retained) {
    counters_.attempts.fetch_add(1, std::memory_order_relaxed);
    const bool exceeds_limit =
        charged_ && estimate > pool_.native_allocation_limit(retained);
    if (exceeds_limit || !pending_.reserve(charged_ ? estimate : 0)) {
      counters_.refusals.fetch_add(1, std::memory_order_relaxed);
      if (exceeds_limit)
        counters_.over_capacity_refusals.fetch_add(1,
                                                   std::memory_order_relaxed);
      return EstimateRefused(estimate, exceeds_limit);
    }
    active_ = true;
    remaining_ = estimate;
    AddToGauge(counters_.live_bytes, counters_.peak_bytes, estimate);
    AddToGauge(counters_.builders, counters_.peak_builders, 1);
    return arrow::Status::OK();
  }

  void Retain(ProjectionLease &lease, size_t estimate) {
    const auto charge = charged_ ? estimate : 0;
    lease.Adopt(counters_, estimate, charge, pending_.commit(charge));
    remaining_ -= estimate;
  }

 private:
  ProjectionCounters &counters_;
  MemoryLimitPool &pool_ = MemoryLimitPool::get_instance();
  const bool charged_ = pool_.capacity() != 0;
  MemoryLimitPool::PendingAllocation pending_;
  size_t remaining_ = 0;
  bool active_ = false;
};

struct ProjectedFieldStorage {
  ProjectionLease reservation;
  std::shared_ptr<arrow::DataType> type;
  std::shared_ptr<const arrow::KeyValueMetadata> metadata;
};

struct ProjectedArrowField {
  ProjectedArrowField(std::shared_ptr<ProjectedFieldStorage> storage,
                      const arrow::Field &source)
      : parts(std::move(storage)),
        field(source.name(), {parts, parts->type.get()}, source.nullable(),
              parts->metadata ? std::shared_ptr<const arrow::KeyValueMetadata>(
                                    parts, parts->metadata.get())
                              : nullptr) {}

  // The lease outlives the field's name, type and metadata on destruction.
  std::shared_ptr<ProjectedFieldStorage> parts;
  arrow::Field field;
};

struct ProjectedDescriptorStorage {
  ProjectionLease reservation;
  parquet::SchemaDescriptor descriptor;
};

arrow::Status AtField(const arrow::Status &status, const std::string &name) {
  return status.WithMessage("field '", name, "': ", status.message());
}

arrow::Result<std::shared_ptr<const Logical>> ModernType(const Node &n) {
  switch (n.logical_tag) {
    case 1:
      return Logical::String();
    case 2:
      return Logical::Map();
    case 3:
      return Logical::List();
    case 4:
      return Logical::Enum();
    case 5:
      if (n.logical_scale < 0 || n.logical_precision <= 0 ||
          n.logical_precision < n.logical_scale)
        return arrow::Status::Invalid("invalid decimal parameters");
      return Logical::Decimal(n.logical_precision, n.logical_scale);
    case 6:
      return Logical::Date();
    case 7:
    case 8: {
      if (n.time_unit < 1 || n.time_unit > 3)
        return arrow::Status::NotImplemented("unknown temporal unit");
      auto unit = static_cast<Logical::TimeUnit::unit>(n.time_unit);
      if (n.logical_tag == 7) return Logical::Time(n.adjusted_to_utc, unit);
      return Logical::Timestamp(n.adjusted_to_utc, unit);
    }
    case 10:
      if (n.int_width != 8 && n.int_width != 16 && n.int_width != 32 &&
          n.int_width != 64)
        return arrow::Status::Invalid("unsupported integer width");
      return Logical::Int(n.int_width, n.int_signed);
    case 11:
      return Logical::Null();
    case 12:
      return Logical::JSON();
    case 13:
      return Logical::BSON();
    case 14:
      return Logical::UUID();
    case 15:
      return Logical::Float16();
    default:
      return arrow::Status::NotImplemented("unsupported logical annotation ",
                                           n.logical_tag);
  }
}

arrow::Status CheckLegacy(const Node &n, Legacy::type legacy,
                          const Logical &logical) {
  if (logical.is_decimal() &&
      ((n.has_scale && n.scale != n.logical_scale) ||
       (n.has_precision && n.precision != n.logical_precision)))
    return arrow::Status::Invalid("inconsistent decimal annotations");
  if (legacy == Legacy::NONE) return arrow::Status::OK();
  if (logical.is_timestamp() || logical.is_time()) {
    if (logical.is_timestamp() &&
        ((legacy == Legacy::TIMESTAMP_MILLIS && n.time_unit == 1) ||
         (legacy == Legacy::TIMESTAMP_MICROS && n.time_unit == 2)))
      return arrow::Status::OK();
    if (logical.is_time() &&
        ((legacy == Legacy::TIME_MILLIS && n.time_unit == 1) ||
         (legacy == Legacy::TIME_MICROS && n.time_unit == 2)))
      return arrow::Status::OK();
  }
  parquet::schema::DecimalMetadata decimal{
      logical.is_decimal(), n.logical_scale, n.logical_precision};
  if (!logical.is_compatible(legacy, decimal))
    return arrow::Status::Invalid("conflicting logical and converted types");
  return arrow::Status::OK();
}

arrow::Result<NodePtr> BuildNode(Input file, const Directory &, int &next);

arrow::Result<NodePtr> BuildNamedNode(Input file, const Directory &directory,
                                      int index, int &next,
                                      const std::string &name) {
  const Node &n = directory.node(index);
  if (n.converted_type < -1 || n.converted_type > 21)
    return arrow::Status::NotImplemented("unsupported converted type ",
                                         n.converted_type);
  // The public enum reserves zero for NONE. The Thrift enum starts at UTF8 = 0.
  const auto legacy = static_cast<Legacy::type>(n.converted_type + 1);
  auto rep = static_cast<parquet::Repetition::type>(n.repetition);
  std::shared_ptr<const Logical> logical;
  if (n.logical_tag) {
    ARROW_ASSIGN_OR_RAISE(logical, ModernType(n));
    ARROW_RETURN_NOT_OK(CheckLegacy(n, legacy, *logical));
  }
  if (n.physical_type >= 0) {
    auto physical = static_cast<parquet::Type::type>(n.physical_type);
    const int length = n.type_length < 0 ? 0 : n.type_length;
    if (logical) {
      if (!logical->is_applicable(physical, length))
        return arrow::Status::Invalid(
            "logical annotation incompatible with storage type");
      return PrimitiveNode::Make(name, rep, logical, physical, length,
                                 n.field_id);
    }
    return PrimitiveNode::Make(name, rep, physical, legacy, length, n.precision,
                               n.has_scale ? n.scale : 0, n.field_id);
  }
  NodeVector children;
  // GroupNode takes Arrow's standard-allocator NodeVector. Charge the schema
  // estimate before entering this path and avoid reallocation as it grows.
  children.reserve(static_cast<size_t>(n.num_children));
  for (int i = 0; i < n.num_children; ++i) {
    if (next >= directory.num_nodes() || directory.node(next).parent != index)
      return arrow::Status::Invalid("missing child in projected group");
    ARROW_ASSIGN_OR_RAISE(auto child, BuildNode(file, directory, next));
    children.push_back(std::move(child));
  }
  if (logical) return GroupNode::Make(name, rep, children, logical, n.field_id);
  return GroupNode::Make(name, rep, children, legacy, n.field_id);
}

arrow::Result<NodePtr> BuildNode(Input file, const Directory &directory,
                                 int &next) {
  const int index = next++;
  if (index >= directory.num_nodes())
    return arrow::Status::Invalid("missing schema element");
  const Node &node = directory.node(index);
  // Nodes in Arrow take std::string names. Read directly into that string
  // under the estimate so no separate unmanaged name buffer is needed.
  std::string name(static_cast<size_t>(node.name.length), '\0');
  if (!name.empty() &&
      !file.read_at(file.context, node.name.offset, name.data(), name.size()))
    return arrow::Status::IOError("unable to read projected field name");
  try {
    auto result = BuildNamedNode(file, directory, index, next, name);
    if (!result.ok()) return AtField(result.status(), name);
    return result;
  } catch (const parquet::ParquetStatusException &error) {
    return AtField(error.status(), name);
  } catch (const parquet::ParquetException &error) {
    return AtField(arrow::Status::IOError(error.what()), name);
  }
}

arrow::Status BuildDescriptor(const NodePtr &field, const Directory &directory,
                              int first_leaf, int leaf_count,
                              parquet::SchemaDescriptor &descriptor) {
  BEGIN_PARQUET_CATCH_EXCEPTIONS
  descriptor.Init(
      GroupNode::Make("schema", parquet::Repetition::REQUIRED, {field}));
  if (descriptor.num_columns() != leaf_count)
    return arrow::Status::Invalid(
        "projected descriptor disagrees with footer leaf count");
  for (int i = 0; i < descriptor.num_columns(); ++i) {
    const auto &leaf = directory.leaf(first_leaf + i);
    const auto *column = descriptor.Column(i);
    if (column->max_definition_level() != leaf.max_definition_level ||
        column->max_repetition_level() != leaf.max_repetition_level)
      return arrow::Status::Invalid(
          "projected descriptor disagrees with footer levels");
  }
  return arrow::Status::OK();
  END_PARQUET_CATCH_EXCEPTIONS
}

arrow::Result<std::shared_ptr<arrow::Field>> InferField(
    const parquet::SchemaDescriptor &descriptor) {
  BEGIN_PARQUET_CATCH_EXCEPTIONS
  std::shared_ptr<arrow::Schema> inferred;
  ARROW_RETURN_NOT_OK(
      parquet::arrow::FromParquetSchema(&descriptor, &inferred));
  return inferred->field(0);
  END_PARQUET_CATCH_EXCEPTIONS
}
}  // namespace

arrow::Result<ParquetProjectionEstimate> EstimateParquetFieldProjection(
    const Directory &directory, int node_index) {
  if (node_index < 1 || node_index >= directory.num_nodes() ||
      directory.node(node_index).parent != 0)
    return arrow::Status::Invalid("Expected a top-level Parquet field");
  ParquetProjectionEstimate estimate;
  estimate.leaves = directory.node(node_index).leaf_count;
  // The footer directory is in pre-order and stores descendant leaf counts.
  // Arrow builds a dotted path per physical leaf. A shared ancestor of 128
  // leaves is copied into 128 paths, even though it occurs once in the tree.
  for (int i = node_index; i < directory.num_nodes(); ++i) {
    const auto &node = directory.node(i);
    if (i != node_index && node.parent < node_index) break;
    ++estimate.nodes;
    if (!AddProduct(estimate.name_bytes, node.name.length, 1) ||
        !AddProduct(estimate.path_segments, node.leaf_count, 1) ||
        !AddProduct(estimate.path_name_bytes, node.name.length,
                    node.leaf_count))
      return EstimateRefused(std::numeric_limits<size_t>::max(), true);
  }

  const auto nodes = estimate.nodes;
  const auto leaves = estimate.leaves;
  const auto names = estimate.name_bytes;
  // This is a reservation model calibrated against Arrow 21 allocations for
  // scalar, nested, wide and long-name projections. It includes allocator
  // size-class headroom plus overlapping conversion and path temporaries.
  estimate.field_bytes = 384;
  estimate.descriptor_bytes = 640;
  estimate.peak_bytes = 640;
  if (!AddProduct(estimate.field_bytes, nodes, 384) ||
      !AddProduct(estimate.field_bytes, names, 2) ||
      !AddProduct(estimate.descriptor_bytes, nodes, 464) ||
      !AddProduct(estimate.descriptor_bytes, leaves, 272) ||
      !AddProduct(estimate.descriptor_bytes, estimate.path_segments, 40) ||
      !AddProduct(estimate.descriptor_bytes, names, 2) ||
      !AddProduct(estimate.descriptor_bytes, estimate.path_name_bytes, 2) ||
      !AddProduct(estimate.peak_bytes, nodes, 96) ||
      !AddProduct(estimate.peak_bytes, leaves, 96) ||
      !AddProduct(estimate.peak_bytes, names, 3) ||
      !AddProduct(estimate.peak_bytes, estimate.field_bytes, 1) ||
      !AddProduct(estimate.peak_bytes, estimate.descriptor_bytes, 1))
    return EstimateRefused(std::numeric_limits<size_t>::max(), true);
  return estimate;
}

ParquetProjectionHeapStats GetParquetProjectionHeapStats(
    ParquetProjectionShape shape) {
  const auto &counters = Counters(shape);
  return {counters.attempts.load(std::memory_order_relaxed),
          counters.refusals.load(std::memory_order_relaxed),
          counters.over_capacity_refusals.load(std::memory_order_relaxed),
          counters.live_bytes.load(std::memory_order_relaxed),
          counters.peak_bytes.load(std::memory_order_relaxed),
          counters.builders.load(std::memory_order_relaxed),
          counters.peak_builders.load(std::memory_order_relaxed)};
}

bool IsParquetProjectionPressure(const arrow::Status &status) {
  return status.IsOutOfMemory() &&
         dynamic_cast<const ProjectionPressure *>(status.detail().get());
}

bool IsParquetProjectionOverCapacity(const arrow::Status &status) {
  if (!status.IsOutOfMemory()) return false;
  auto *pressure =
      dynamic_cast<const ProjectionPressure *>(status.detail().get());
  return pressure && pressure->exceeds_limit;
}

namespace {
arrow::Result<ParquetFieldProjection> Project(Input file,
                                              const Directory &directory,
                                              int node_index,
                                              bool include_field,
                                              size_t retained) try {
  ARROW_ASSIGN_OR_RAISE(auto estimate,
                        EstimateParquetFieldProjection(directory, node_index));
  auto shape = estimate.nodes == 1 ? ParquetProjectionShape::Flat
                                   : ParquetProjectionShape::Nested;
  ProjectionAdmission admission(Counters(shape));
  const auto peak = include_field ? estimate.peak_bytes
                                  : estimate.peak_bytes - estimate.field_bytes;
  ARROW_RETURN_NOT_OK(admission.Reserve(peak, retained));

  const auto &top = directory.node(node_index);
  int next = node_index;
  ARROW_ASSIGN_OR_RAISE(auto node, BuildNode(file, directory, next));
  auto physical = std::make_shared<ProjectedDescriptorStorage>();
  auto built = BuildDescriptor(node, directory, top.first_leaf, top.leaf_count,
                               physical->descriptor);
  if (!built.ok()) return AtField(built, node->name());

  std::shared_ptr<arrow::Field> field;
  if (include_field) {
    auto inferred = InferField(physical->descriptor);
    if (!inferred.ok()) return AtField(inferred.status(), node->name());

    // A schema can retain the Arrow field after the temporary descriptor has
    // been destroyed. Give each its own lease for compact column planning.
    const auto &source = *inferred;
    auto logical = std::make_shared<ProjectedFieldStorage>();
    logical->type = source->type();
    logical->metadata = source->metadata();
    auto projected = std::make_shared<ProjectedArrowField>(logical, *source);
    field = {projected, &projected->field};
    admission.Retain(logical->reservation, estimate.field_bytes);
  }
  admission.Retain(physical->reservation, estimate.descriptor_bytes);
  std::shared_ptr<parquet::SchemaDescriptor> descriptor(physical,
                                                        &physical->descriptor);
  return ParquetFieldProjection{top.first_leaf, std::move(descriptor),
                                std::move(field),
                                include_field ? estimate.field_bytes : 0};
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Building Parquet field projection");
}
}  // namespace

arrow::Result<ParquetFieldProjection> ProjectParquetField(
    Input file, const Directory &directory, int node_index, size_t retained) {
  return Project(file, directory, node_index, true, retained);
}

arrow::Result<ParquetFieldProjection> ProjectParquetDescriptor(
    Input file, const Directory &directory, int node_index, size_t retained) {
  return Project(file, directory, node_index, false, retained);
}

arrow::Result<parquet::Compression::type> ParquetChunkCompression(int codec) {
  using C = parquet::Compression;
  static constexpr C::type codecs[] = {
      C::UNCOMPRESSED, C::SNAPPY,     C::GZIP, C::LZO,
      C::BROTLI,       C::LZ4_HADOOP, C::ZSTD, C::LZ4};
  if (codec < 0 || codec > 7)
    return arrow::Status::NotImplemented("unsupported codec");
  return codecs[codec];
}
}  // namespace zvec::detail
