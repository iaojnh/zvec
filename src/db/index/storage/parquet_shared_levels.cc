// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/index/storage/parquet_shared_levels.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <vector>
#include <arrow/buffer_builder.h>
#include <parquet/column_page.h>
#include <parquet/exception.h>
#include <parquet/schema.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::detail {
namespace {

struct Levels {
  int16_t def = 0;
  int16_t rep = 0;
};

Levels CommonAncestor(const parquet::ColumnDescriptor &left,
                      const parquet::ColumnDescriptor &right) {
  for (auto a = left.schema_node()->parent(); a; a = a->parent()) {
    for (auto b = right.schema_node()->parent(); b; b = b->parent()) {
      if (a != b) continue;
      Levels levels;
      for (; a->parent(); a = a->parent()) {
        levels.def += a->is_optional() || a->is_repeated();
        levels.rep += a->is_repeated();
      }
      return levels;
    }
  }
  return {};
}

// Page boundaries can differ between leaves. Keep only unmatched occurrences,
// run-length encoded, in the read's memory pool. Each leaf participates in at
// most two comparisons regardless of the width or depth of its projection.
class Comparison {
 public:
  Comparison(Levels common, arrow::MemoryPool *pool)
      : common_(common), runs_(pool) {}
  bool needed() const {
    return common_.def != 0;
  }
  bool empty() const {
    return runs_.length() == 0;
  }

  arrow::Status Visit(bool right, int16_t def, int16_t rep) {
    if (rep > common_.rep) return arrow::Status::OK();
    const auto shared_def = std::min(def, common_.def);
    Run run{};
    if (!empty() && right != pending_right_) {
      auto *front = runs_.mutable_data() + offset_;
      std::memcpy(&run, front, sizeof(run));
      if (run.def != shared_def || run.rep != rep)
        return arrow::Status::Invalid(
            "Inconsistent shared Parquet parent levels");
      if (--run.count) {
        std::memcpy(front, &run, sizeof(run));
      } else if ((offset_ += sizeof(run)) == runs_.length()) {
        runs_.Rewind(0);
        offset_ = 0;
      }
      return arrow::Status::OK();
    }
    pending_right_ = right;
    if (!empty()) {
      auto *back = runs_.mutable_data() + runs_.length() - sizeof(run);
      std::memcpy(&run, back, sizeof(run));
      if (run.def == shared_def && run.rep == rep &&
          run.count < std::numeric_limits<uint32_t>::max()) {
        ++run.count;
        std::memcpy(back, &run, sizeof(run));
        return arrow::Status::OK();
      }
      if (offset_ && offset_ >= runs_.length() - offset_) {
        const auto bytes = runs_.length() - offset_;
        std::memmove(runs_.mutable_data(), runs_.data() + offset_, bytes);
        runs_.Rewind(bytes);
        offset_ = 0;
      }
    }
    run = {shared_def, rep, 1};
    return runs_.Append(&run, sizeof(run));
  }

 private:
  struct Run {
    int16_t def, rep;
    uint32_t count;
  };
  Levels common_;
  arrow::BufferBuilder runs_;
  int64_t offset_ = 0;
  bool pending_right_ = false;
};

class ObservedPages final : public parquet::PageReader {
 public:
  ObservedPages(std::unique_ptr<PageReader> pages, Levels leaf,
                Comparison *previous, Comparison *next,
                std::shared_ptr<ParquetSharedLevels> owner)
      : pages_(std::move(pages)),
        leaf_(leaf),
        previous_(previous),
        next_(next),
        owner_(std::move(owner)) {}

  void set_max_page_header_size(uint32_t size) override {
    pages_->set_max_page_header_size(size);
  }

  std::shared_ptr<parquet::Page> NextPage() override {
    auto page = pages_->NextPage();
    if (!page || (page->type() != parquet::PageType::DATA_PAGE &&
                  page->type() != parquet::PageType::DATA_PAGE_V2))
      return page;
    const auto &data = static_cast<const parquet::DataPage &>(*page);
    if (data.num_values() > 0) PARQUET_THROW_NOT_OK(Observe(data));
    return page;
  }

 private:
  arrow::Status Observe(const parquet::DataPage &page) {
    const int32_t count = page.num_values();
    const auto *data = page.data();
    if (page.type() == parquet::PageType::DATA_PAGE_V2) {
      const auto &v2 = static_cast<const parquet::DataPageV2 &>(page);
      const auto r = v2.repetition_levels_byte_length();
      const auto d = v2.definition_levels_byte_length();
      if (r < 0 || d < 0 || r > page.size() || d > page.size() - r)
        return arrow::Status::Invalid("Invalid Parquet V2 level lengths");
      if (leaf_.rep) rep_.SetDataV2(r, leaf_.rep, count, data);
      def_.SetDataV2(d, leaf_.def, count, data + r);
    } else {
      const auto &v1 = static_cast<const parquet::DataPageV1 &>(page);
      const int32_t r = leaf_.rep
                            ? rep_.SetData(v1.repetition_level_encoding(),
                                           leaf_.rep, count, data, page.size())
                            : 0;
      def_.SetData(v1.definition_level_encoding(), leaf_.def, count, data + r,
                   page.size() - r);
    }

    const auto read = ailego::MemoryLimitPool::CurrentReadAdmission();
    std::array<int16_t, 256> defs, reps{};
    for (int32_t left = count; left;) {
      if (read && read->cancelled())
        return arrow::Status::Cancelled("Parquet level comparison cancelled");
      int n = std::min<int32_t>(left, defs.size());
      if (def_.Decode(n, defs.data()) != n ||
          (leaf_.rep && rep_.Decode(n, reps.data()) != n))
        return arrow::Status::Invalid("Truncated Parquet parent levels");
      for (int i = 0; i < n; ++i) {
        if (previous_)
          ARROW_RETURN_NOT_OK(previous_->Visit(true, defs[i], reps[i]));
        if (next_) ARROW_RETURN_NOT_OK(next_->Visit(false, defs[i], reps[i]));
      }
      left -= n;
    }
    return arrow::Status::OK();
  }

  std::unique_ptr<PageReader> pages_;
  Levels leaf_;
  Comparison *previous_, *next_;
  std::shared_ptr<ParquetSharedLevels> owner_;
  parquet::LevelDecoder def_, rep_;
};

class SharedLevels final : public ParquetSharedLevels,
                           public std::enable_shared_from_this<SharedLevels> {
 public:
  SharedLevels(const parquet::SchemaDescriptor &schema,
               arrow::MemoryPool *pool) {
    const int n = schema.num_columns();
    sides_.reserve(n - 1);
    leaves_.reserve(n);
    for (int i = 0; i < n; ++i) {
      const auto &c = *schema.Column(i);
      leaves_.push_back({c.max_definition_level(), c.max_repetition_level()});
      if (i)
        sides_.emplace_back(CommonAncestor(*schema.Column(i - 1), c), pool);
    }
  }
  std::unique_ptr<parquet::PageReader> Observe(
      int leaf, std::unique_ptr<parquet::PageReader> pages) override {
    auto *previous =
        leaf && sides_[leaf - 1].needed() ? &sides_[leaf - 1] : nullptr;
    auto *next = size_t(leaf) < sides_.size() && sides_[leaf].needed()
                     ? &sides_[leaf]
                     : nullptr;
    if (!previous && !next) return pages;
    return std::make_unique<ObservedPages>(std::move(pages), leaves_[leaf],
                                           previous, next, shared_from_this());
  }
  arrow::Status Finish() const override {
    for (const auto &pair : sides_)
      if (!pair.empty())
        return arrow::Status::Invalid("Missing shared Parquet parent levels");
    return arrow::Status::OK();
  }

 private:
  std::vector<Comparison> sides_;
  std::vector<Levels> leaves_;
};
}  // namespace

arrow::Result<std::shared_ptr<ParquetSharedLevels>> ParquetSharedLevels::Make(
    const parquet::SchemaDescriptor &schema, arrow::MemoryPool *pool) {
  if (schema.num_columns() < 2) return nullptr;
  return std::make_shared<SharedLevels>(schema, pool);
}

}  // namespace zvec::detail
