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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <new>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_framework.h>
#include "algorithm/diskann/diskann_builder_entity.h"
#include "interface/indexes/holder_builder.h"
#include "tests/test_util.h"
#include "utility/graph_scratch_target.h"
#include "utility/mapped_vector_holder.h"
#include "utility/owned_vector_holder.h"

#if DISKANN_SUPPORTED
namespace zvec::core_interface {
namespace {

TEST(DiskAnnOwnedHolder, OwnedVectorsSurviveCacheHolderAndIteratorRelease) {
  constexpr size_t kDimension = 16;
  std::vector<std::pair<uint64_t, std::string>> cache;
  for (uint64_t key : {0U, 6U, 42U}) {
    std::vector<float> data(kDimension, static_cast<float>(key));
    cache.emplace_back(key,
                       std::string(reinterpret_cast<const char *>(data.data()),
                                   data.size() * sizeof(float)));
  }
  cache.emplace_back(kInvalidKey, std::string{});
  core::IndexHolder::Pointer holder;
  ASSERT_EQ(0, BuildMultiPassHolder(DataType::DT_FP32, kDimension, cache,
                                    nullptr, &holder));
  ASSERT_EQ(3U, holder->count());
  auto *stable = dynamic_cast<core::StableVectorHolder *>(holder.get());
  ASSERT_NE(nullptr, stable);
  std::shared_ptr<const void> lifetime;
  ASSERT_EQ(core::IndexError_InvalidArgument,
            stable->retain_stable_data(nullptr));
  ASSERT_EQ(0, stable->retain_stable_data(&lifetime));
  ASSERT_NE(nullptr, lifetime);
  std::weak_ptr<core::IndexHolder> owner = holder;
  auto iter = holder->create_iterator();
  cache.clear();
  holder.reset();
  ASSERT_FALSE(owner.expired());
  std::vector<uint64_t> keys;
  std::vector<const void *> pointers;
  for (; iter->is_valid(); iter->next()) {
    keys.push_back(iter->key());
    pointers.push_back(iter->data());
  }
  ASSERT_EQ(0, iter->status());
  ASSERT_EQ((std::vector<uint64_t>{0U, 6U, 42U}), keys);
  iter.reset();
  std::vector<std::future<bool>> readers;
  for (int thread = 0; thread < 4; ++thread) {
    readers.emplace_back(std::async(
        std::launch::async, [&keys, &pointers, dimension = kDimension]() {
          for (size_t i = 0; i < pointers.size(); ++i) {
            auto *data = static_cast<const float *>(pointers[i]);
            for (size_t d = 0; d < dimension; ++d) {
              if (data[d] != static_cast<float>(keys[i])) return false;
            }
          }
          return true;
        }));
  }
  for (auto &reader : readers) EXPECT_TRUE(reader.get());

  core::IndexMeta meta(core::IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  core::DiskAnnBuilderEntity entity;
  ASSERT_EQ(0, entity.init(meta, 8, 10, 0, 4));
  ASSERT_EQ(0, entity.reserve_space(keys.size(), std::move(lifetime)));
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_EQ(0, entity.add_vector(keys[i], pointers[i]));
    EXPECT_EQ(pointers[i], entity.get_vector(i));
  }
  EXPECT_FALSE(owner.expired());
  entity.release_vectors();
  EXPECT_TRUE(owner.expired());
}

TEST(DiskAnnOwnedHolder, SupportsOwnedNumericalTypes) {
  for (DataType type :
       {DataType::DT_FP32, DataType::DT_FP16, DataType::DT_INT8}) {
    SCOPED_TRACE(static_cast<int>(type));
    const size_t bytes = 16 * core::IndexMeta::UnitSizeof(type);
    std::vector<std::pair<uint64_t, std::string>> cache{
        {5U, std::string(bytes, '\x01')}};
    core::IndexHolder::Pointer holder;
    ASSERT_EQ(0, BuildMultiPassHolder(type, 16, cache, nullptr, &holder));
    auto *stable = dynamic_cast<core::StableVectorHolder *>(holder.get());
    ASSERT_NE(nullptr, stable);
    std::shared_ptr<const void> lifetime;
    ASSERT_EQ(0, stable->retain_stable_data(&lifetime));
    auto iter = holder->create_iterator();
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(5U, iter->key());
    EXPECT_EQ(0, std::memcmp(iter->data(), cache[0].second.data(), bytes));
  }
}

TEST(DiskAnnOwnedHolder, MissingSharedOwnerLeavesLifetimeUnchanged) {
  StableMultiPassIndexHolder<DataType::DT_FP32> holder(16);
  std::shared_ptr<const void> lifetime = std::make_shared<int>(7);
  auto previous = lifetime;
  EXPECT_EQ(core::IndexError_NoReady, holder.retain_stable_data(&lifetime));
  EXPECT_EQ(previous, lifetime);
}

TEST(DiskAnnOwnedHolder, LazyConversionDoesNotAdvertiseStableVectors) {
  core::IndexMeta meta(core::IndexMeta::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto converter = core::IndexFactory::CreateConverter("HalfFloatConverter");
  ASSERT_NE(nullptr, converter);
  ASSERT_EQ(0, converter->init(meta, ailego::Params()));
  std::vector<float> vector(16, 1.0F);
  std::vector<std::pair<uint64_t, std::string>> cache{
      {3U, std::string(reinterpret_cast<const char *>(vector.data()),
                       vector.size() * sizeof(float))}};
  core::IndexHolder::Pointer holder;
  ASSERT_EQ(0, BuildMultiPassHolder(DataType::DT_FP32, 16, cache, converter,
                                    &holder));
  EXPECT_EQ(nullptr, dynamic_cast<core::StableVectorHolder *>(holder.get()));
  EXPECT_EQ(DataType::DT_FP16, holder->data_type());
  EXPECT_EQ(1U, holder->count());

  core::OwnedVectorHolder::Pointer snapshot;
  ASSERT_EQ(0, core::OwnedVectorHolder::CopyFrom(holder, &snapshot));
  holder.reset();
  converter.reset();
  auto iter = snapshot->create_iterator();
  ASSERT_TRUE(iter->is_valid());
  EXPECT_EQ(3U, iter->key());
  auto *data = static_cast<const uint16_t *>(iter->data());
  for (size_t d = 0; d < 16; ++d) EXPECT_EQ(0x3c00U, data[d]);
}

// Models providers and decoders that reuse one temporary record buffer.
class ScratchVectorHolder : public core::IndexHolder {
 public:
  enum class Fault { kNone, kKey, kData, kNext };
  class Iterator : public core::IndexHolder::Iterator {
   public:
    Iterator(size_t count, Fault fault, size_t extra_floats)
        : count_(count),
          fault_(fault),
          extra_floats_(extra_floats),
          buffer_(16 + extra_floats) {}
    bool is_valid() const override {
      return position_ < count_ && status_ == 0;
    }
    uint64_t key() const override {
      if (fault_ == Fault::kKey && position_ == count_ - 1) {
        status_ = core::IndexError_ReadData;
      }
      return position_ * 7 + 3;
    }
    const void *data() const override {
      if (extra_floats_ == 0) {
        std::fill(buffer_.begin(), buffer_.end(),
                  static_cast<float>(position_ + 1));
      } else {
        float norm_sq = 0.0F;
        for (size_t d = 0; d < 16; ++d) {
          const float v = std::sin(static_cast<float>(position_ * 13 + d + 1));
          buffer_[d] = v;
          norm_sq += v * v;
        }
        const float norm = std::sqrt(norm_sq);
        for (size_t d = 0; d < 16; ++d) buffer_[d] /= norm;
        for (size_t e = 0; e < extra_floats_; ++e) buffer_[16 + e] = norm;
      }
      if (fault_ == Fault::kData && position_ == count_ - 1) {
        status_ = core::IndexError_ReadData;
      }
      return buffer_.data();
    }
    void next() override {
      std::fill(buffer_.begin(), buffer_.end(), -1.0F);
      ++position_;
      if (fault_ == Fault::kNext && position_ == count_) {
        status_ = core::IndexError_ReadData;
      }
    }
    int status() const override {
      return status_;
    }

   private:
    size_t count_;
    Fault fault_;
    size_t extra_floats_;
    size_t position_{0};
    mutable int status_{0};
    mutable std::vector<float> buffer_;
  };
  size_t count() const override {
    return declared_count;
  }
  size_t dimension() const override {
    return 16;
  }
  DataType data_type() const override {
    return DataType::DT_FP32;
  }
  size_t element_size() const override {
    return (16 + extra_floats) * sizeof(float);
  }
  bool multipass() const override {
    return true;
  }
  core::IndexHolder::Iterator::Pointer create_iterator() override {
    ++iterator_calls;
    return std::make_unique<Iterator>(actual_count, fault, extra_floats);
  }
  size_t declared_count{3};
  size_t actual_count{3};
  size_t extra_floats{0};
  size_t iterator_calls{0};
  Fault fault{Fault::kNone};
};

// Keep the first task pending until the builder joins it. Never run a task
// after the builder has unwound, even if the regression is present.
class FailSecondSubmitGroup final : public core::IndexThreads::TaskGroup {
 public:
  void submit(ailego::ClosureHandler &&task) override {
    if (++submissions == 2) throw std::bad_alloc();
    pending_ = std::move(task);
  }
  bool is_finished() const override {
    return !pending_;
  }
  void wait_finish() override {
    ++waits;
    if (pending_) {
      pending_->run();
      pending_.reset();
    }
  }

  int submissions{0};
  int waits{0};

 private:
  ailego::ClosureHandler pending_;
};

class FailSubmitThreads final : public core::SingleQueueIndexThreads {
 public:
  explicit FailSubmitThreads(int fail_group)
      : SingleQueueIndexThreads(2, false), fail_group_(fail_group) {}
  size_t count() const override {
    return 2;
  }
  TaskGroup::Pointer make_group() override {
    if (++groups_ == fail_group_) return failing;
    return SingleQueueIndexThreads::make_group();
  }

  std::shared_ptr<FailSecondSubmitGroup> failing =
      std::make_shared<FailSecondSubmitGroup>();

 private:
  const int fail_group_;
  int groups_{0};
};

TEST(DiskAnnOwnedHolder, JoinsPartialSubmissionsBeforeReleasingScratch) {
  const std::string parent = "diskann_partial_submit";
  test_util::RemoveTestPath(parent);
  auto source = std::make_shared<ScratchVectorHolder>();
  source->declared_count = source->actual_count = 64;
  core::IndexMeta meta(core::IndexMeta::DataType::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  // build() creates groups for graph construction, pruning and PQ in order.
  for (int phase : {1, 2, 3}) {
    SCOPED_TRACE(phase);
    auto builder = core::IndexFactory::CreateBuilder("DiskAnnBuilder");
    ASSERT_NE(nullptr, builder);
    ASSERT_EQ(0, builder->init(meta, ailego::Params()));
    ASSERT_EQ(0, builder->train(source));
    auto *target = dynamic_cast<core::GraphScratchTarget *>(builder.get());
    ASSERT_NE(nullptr, target);
    target->set_graph_scratch_target(parent + "/index");
    auto threads = std::make_shared<FailSubmitThreads>(phase);
    EXPECT_THROW(builder->build(threads, source), std::bad_alloc);
    EXPECT_EQ(2, threads->failing->submissions);
    EXPECT_EQ(1, threads->failing->waits);
    EXPECT_TRUE(threads->failing->is_finished());
    EXPECT_TRUE(std::filesystem::is_empty(parent));
  }
  test_util::RemoveTestPath(parent);
}

TEST(DiskAnnOwnedHolder, MappedGraphPinsRowsAcrossWriteBatches) {
  const std::string parent = "diskann_mapped_graph_rows";
  test_util::RemoveTestPath(parent);
  auto source = std::make_shared<ScratchVectorHolder>();
  // One 4 MiB write and a partial final batch.
  constexpr size_t kRows = 65539;
  source->declared_count = source->actual_count = kRows;
  core::IndexHolder::Pointer snapshot;
  using Holder = core::MappedVectorHolder;
  std::shared_ptr<Holder::Mapping> mapping;
  ASSERT_EQ(0,
            Holder::CopyFrom(source, parent + "/index", &snapshot, &mapping));
  source.reset();
  ASSERT_EQ(kRows * 16 * sizeof(float), mapping->size());
  ASSERT_EQ(kRows, mapping->count());
  ASSERT_EQ(16 * sizeof(float), mapping->stride());
  ASSERT_NE(nullptr, mapping->data());
#if !defined(_WIN32)
  // POSIX backing files are anonymous (O_TMPFILE or immediately unlinked) with
  // no staging subdirectory, leaving zero directory entries even while mapped.
  EXPECT_TRUE(std::filesystem::is_empty(parent));
#endif
  EXPECT_EQ(core::IndexError_InvalidArgument,
            Holder::Mapping::Release(nullptr));
  auto *stable = dynamic_cast<core::StableVectorHolder *>(snapshot.get());
  ASSERT_NE(nullptr, stable);
  std::shared_ptr<const void> lifetime;
  ASSERT_EQ(0, stable->retain_stable_data(&lifetime));
  auto iter = snapshot->create_iterator();
  snapshot.reset();
  EXPECT_EQ(core::IndexError_Runtime, Holder::Mapping::Release(&mapping));
  mapping.reset();
  const auto *first = static_cast<const float *>(iter->data());
  for (size_t i = 0; i < kRows; ++i, iter->next()) {
    ASSERT_TRUE(iter->is_valid());
    ASSERT_EQ(i * 7 + 3, iter->key());
    ASSERT_EQ(first + i * 16, iter->data());
  }
  EXPECT_FALSE(iter->is_valid());
  iter.reset();
  for (size_t i = 0; i < kRows; ++i) {
    ASSERT_EQ(float(i + 1), first[i * 16 + 15]);
  }
  lifetime.reset();
  EXPECT_TRUE(std::filesystem::is_empty(parent));
  test_util::RemoveTestPath(parent);
}

TEST(DiskAnnOwnedHolder, MappedScratchReusedForPqEncodingWithCosineTail) {
  const std::string parent = "diskann_mapped_pq_reuse";
  test_util::RemoveTestPath(parent);
  auto source = std::make_shared<ScratchVectorHolder>();
  source->declared_count = source->actual_count = 64;
  // Append a 4-byte Cosine norm tail so raw_meta_.element_size() >
  // build_meta_.element_size().
  source->extra_floats = 1;

  core::IndexMeta meta(core::IndexMeta::DataType::DT_FP32, 16);
  meta.set_metric("Cosine", 0, ailego::Params());
  meta.set_extra_meta_size(sizeof(float));

  ailego::Params params;
  params.set("zvec.diskann.builder.thread_count", 2U);
  params.set("zvec.diskann.builder.max_pq_chunk_num", 4U);

  auto builder = core::IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(nullptr, builder);
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(source));
  source->iterator_calls = 0;

  auto *target = dynamic_cast<core::GraphScratchTarget *>(builder.get());
  ASSERT_NE(nullptr, target);
  target->set_graph_scratch_target(parent + "/index");
  ASSERT_EQ(0, builder->build(source));
  // build() reads source once during MappedVectorHolder::CopyFrom and reuses
  // the contiguous mapping for PQ encoding without re-iterating source.
  EXPECT_EQ(1U, source->iterator_calls);
  EXPECT_TRUE(std::filesystem::is_empty(parent));

  // Dump still reads from the retained original holder_ and succeeds after the
  // scratch mapping has been released.
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(parent + "/index"));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());
  EXPECT_EQ(2U, source->iterator_calls);
  test_util::RemoveTestPath(parent);
}

TEST(DiskAnnOwnedHolder, MappedGraphDiscardsIncompleteSnapshots) {
  const std::string parent = "diskann_mapped_graph_error";
  test_util::RemoveTestPath(parent);
  auto source = std::make_shared<ScratchVectorHolder>();
  core::IndexHolder::Pointer snapshot = source;
  using Holder = core::MappedVectorHolder;
  std::shared_ptr<Holder::Mapping> mapping;
  auto check = [&](int expected) {
    EXPECT_EQ(expected,
              Holder::CopyFrom(source, parent + "/index", &snapshot, &mapping));
    EXPECT_EQ(source, snapshot);
    EXPECT_EQ(nullptr, mapping);
    EXPECT_TRUE(std::filesystem::is_empty(parent));
  };
  for (auto fault :
       {ScratchVectorHolder::Fault::kKey, ScratchVectorHolder::Fault::kData,
        ScratchVectorHolder::Fault::kNext}) {
    source->fault = fault;
    check(core::IndexError_ReadData);
  }
  source->fault = ScratchVectorHolder::Fault::kNone;
  for (size_t count : {2U, 4U}) {
    source->declared_count = count;
    check(core::IndexError_Mismatch);
  }
  source->declared_count = (std::numeric_limits<size_t>::max)();
  check(core::IndexError_Overflow);
  test_util::RemoveTestPath(parent);
}

TEST(DiskAnnOwnedHolder, FallbackCopiesScratchAndPinsContiguousStorage) {
  auto source = std::make_shared<ScratchVectorHolder>();
  std::weak_ptr<ScratchVectorHolder> source_owner = source;
  core::OwnedVectorHolder::Pointer snapshot;
  ASSERT_EQ(0, core::OwnedVectorHolder::CopyFrom(source, &snapshot));
  source.reset();
  EXPECT_TRUE(source_owner.expired());
  ASSERT_EQ(3U, snapshot->count());
  std::shared_ptr<const void> lifetime;
  ASSERT_EQ(0, snapshot->retain_stable_data(&lifetime));
  std::weak_ptr<const void> storage = lifetime;
  auto iter = snapshot->create_iterator();
  snapshot.reset();
  std::vector<const float *> pointers;
  for (uint64_t i = 0; i < 3; ++i, iter->next()) {
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(i * 7 + 3, iter->key());
    pointers.push_back(static_cast<const float *>(iter->data()));
  }
  EXPECT_FALSE(iter->is_valid());
  iter.reset();
  for (size_t i = 0; i < pointers.size(); ++i) {
    EXPECT_EQ(pointers[0] + i * 16, pointers[i]);
    for (size_t d = 0; d < 16; ++d) EXPECT_EQ(float(i + 1), pointers[i][d]);
  }
  lifetime.reset();
  EXPECT_TRUE(storage.expired());
}

TEST(DiskAnnOwnedHolder, FailedSnapshotPreservesOutputAndIteratorErrors) {
  auto source = std::make_shared<ScratchVectorHolder>();
  core::OwnedVectorHolder::Pointer snapshot;
  ASSERT_EQ(0, core::OwnedVectorHolder::CopyFrom(source, &snapshot));
  auto previous = snapshot;
  for (auto fault :
       {ScratchVectorHolder::Fault::kKey, ScratchVectorHolder::Fault::kData,
        ScratchVectorHolder::Fault::kNext}) {
    source->fault = fault;
    EXPECT_EQ(core::IndexError_ReadData,
              core::OwnedVectorHolder::CopyFrom(source, &snapshot));
    EXPECT_EQ(previous, snapshot);
  }
  source->fault = ScratchVectorHolder::Fault::kNone;
  for (size_t count : {2U, 4U}) {
    source->declared_count = count;
    EXPECT_EQ(core::IndexError_Mismatch,
              core::OwnedVectorHolder::CopyFrom(source, &snapshot));
    EXPECT_EQ(previous, snapshot);
  }
  source->declared_count = std::numeric_limits<size_t>::max();
  EXPECT_EQ(core::IndexError_NoMemory,
            core::OwnedVectorHolder::CopyFrom(source, &snapshot));
  EXPECT_EQ(previous, snapshot);
  EXPECT_EQ(core::IndexError_InvalidArgument,
            core::OwnedVectorHolder::CopyFrom(nullptr, &snapshot));
  EXPECT_EQ(previous, snapshot);
  EXPECT_EQ(core::IndexError_InvalidArgument,
            core::OwnedVectorHolder::CopyFrom(source, nullptr));
}

TEST(DiskAnnOwnedHolder, EntityRequiresPinnedVectorStorage) {
  core::IndexMeta meta(core::IndexMeta::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  core::DiskAnnBuilderEntity entity;
  ASSERT_EQ(0, entity.init(meta, 8, 10, 0, 4));
  auto data = std::make_shared<std::vector<float>>(16, 1.0F);
  EXPECT_EQ(core::IndexError_InvalidArgument, entity.reserve_space(1, {}));
  EXPECT_EQ(core::IndexError_NoReady, entity.add_vector(0, data->data()));
  ASSERT_EQ(0, entity.reserve_space(1, data));
  ASSERT_EQ(0, entity.add_vector(0, data->data()));
  EXPECT_EQ(data->data(), entity.get_vector(0));
  entity.release_vectors();
  EXPECT_EQ(core::IndexError_NoReady, entity.add_vector(1, data->data()));
}

}  // namespace
}  // namespace zvec::core_interface
#endif
