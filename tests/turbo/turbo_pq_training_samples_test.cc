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

#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <tuple>
#include <type_traits>
#include <ailego/algorithm/lloyd_cluster.h>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include "core/utility/prefix_index_holder.h"
#include "preprocessor/preprocessor.h"
#include "quantizer/common/pq_training_samples.h"
#include "quantizer/pq_fast_quantizer/pq_fast_quantizer.h"
#include "quantizer/pq_int4_quantizer/pq_int4_quantizer.h"
#include "quantizer/pq_int8_quantizer/pq_int8_quantizer.h"

namespace zvec::turbo {
namespace {

using core::IndexHolder;
using core::IndexMeta;

// Immutable MultiPass holders keep every row stable. The lifetime directly
// owns the source, so tests can destroy the wrapper and its iterator.
class StableHolder : public IndexHolder, public core::StableVectorHolder {
 public:
  explicit StableHolder(IndexHolder::Pointer source)
      : source_(std::move(source)) {}
  size_t count() const override {
    return source_->count();
  }
  size_t dimension() const override {
    return source_->dimension();
  }
  IndexMeta::DataType data_type() const override {
    return source_->data_type();
  }
  size_t element_size() const override {
    return source_->element_size();
  }
  bool multipass() const override {
    return true;
  }
  Iterator::Pointer create_iterator() override {
    ++iterator_calls;
    return source_->create_iterator();
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    ++retain_calls;
    if (retain_result != 0) return retain_result;
    if (!null_lifetime) *lifetime = source_;
    return 0;
  }
  bool budget_workspace() const override {
    return core::ShouldBudgetWorkspace(source_.get());
  }
  bool budget_borrowed_tables() const override {
    auto *stable =
        dynamic_cast<const core::StableVectorHolder *>(source_.get());
    return stable != nullptr && stable->budget_borrowed_tables();
  }

  int retain_result = 0;
  bool null_lifetime = false;
  size_t retain_calls = 0;
  size_t iterator_calls = 0;

 protected:
  IndexHolder::Pointer source_;
};

template <IndexMeta::DataType Type>
IndexHolder::Pointer MakeSource(size_t count, size_t dim) {
  using T =
      std::conditional_t<Type == IndexMeta::DT_FP32, float, ailego::Float16>;
  auto holder = std::make_shared<core::MultiPassIndexHolder<Type>>(dim);
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  for (size_t i = 0; i < count; ++i) {
    ailego::NumericalVector<T> row(dim);
    for (size_t d = 0; d < dim; ++d) row[d] = T(distribution(rng));
    holder->emplace(i, std::move(row));
  }
  return holder;
}

IndexHolder::Pointer MakeSource(IndexMeta::DataType type, size_t count,
                                size_t dim) {
  return type == IndexMeta::DT_FP32
             ? MakeSource<IndexMeta::DT_FP32>(count, dim)
             : MakeSource<IndexMeta::DT_FP16>(count, dim);
}

TEST(PqTrainingSamples, BorrowedOrderMatchesCopiedSamples) {
  constexpr size_t kCount = 65573, kLimit = 65536, kDim = 2;
  auto source = MakeSource<IndexMeta::DT_FP32>(kCount, kDim);
  auto stable = std::make_shared<StableHolder>(source);
  for (size_t limit : {kLimit, kCount, kCount + 1}) {
    SCOPED_TRACE(limit);
    std::vector<uint8_t> copied;
    ASSERT_TRUE(
        CollectPqTrainingSamples(source, limit, kDim * sizeof(float), &copied));
    std::vector<const void *> rows;
    std::shared_ptr<const void> lifetime;
    ASSERT_EQ(0, BorrowPqTrainingSamples(stable, limit, kDim * sizeof(float),
                                         &rows, &lifetime));
    ASSERT_TRUE(lifetime);
    ASSERT_EQ(std::min(kCount, limit), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      ASSERT_EQ(0,
                std::memcmp(rows[i], copied.data() + i * kDim * sizeof(float),
                            kDim * sizeof(float)));
    }
  }
}

TEST(PqTrainingSamples, PrefixForwardsLifetimeAndBounds) {
  auto source = MakeSource<IndexMeta::DT_FP32>(512, 3);
  std::weak_ptr<IndexHolder> weak = source;
  auto stable = std::make_shared<StableHolder>(source);
  auto prefix = std::make_shared<core::PrefixIndexHolder>(
      stable, 300, IndexMeta(IndexMeta::DT_FP32, 3));
  std::vector<uint8_t> copied;
  ASSERT_TRUE(
      CollectPqTrainingSamples(prefix, 300, 3 * sizeof(float), &copied));
  std::vector<const void *> rows;
  std::shared_ptr<const void> lifetime;
  ASSERT_EQ(0, BorrowPqTrainingSamples(prefix, 65536, 3 * sizeof(float), &rows,
                                       &lifetime));
  ASSERT_EQ(300u, rows.size());
  EXPECT_EQ(1u, stable->retain_calls);
  prefix.reset();
  stable.reset();
  source.reset();
  ASSERT_FALSE(weak.expired());
  for (size_t i = 0; i < rows.size(); ++i) {
    EXPECT_EQ(0, std::memcmp(rows[i], copied.data() + i * 3 * sizeof(float),
                             3 * sizeof(float)));
  }
  lifetime.reset();
  EXPECT_TRUE(weak.expired());
}

// Deliberately recycles the iterator's scratch row and has no stable-data
// capability. Copying must happen before the next row is read.
class ReusingHolder : public IndexHolder {
 public:
  size_t count() const override {
    return 512;
  }
  size_t dimension() const override {
    return 4;
  }
  IndexMeta::DataType data_type() const override {
    return IndexMeta::DT_FP32;
  }
  size_t element_size() const override {
    return 4 * sizeof(float);
  }
  bool multipass() const override {
    return true;
  }
  Iterator::Pointer create_iterator() override {
    ++iterator_calls;
    struct ReusingIterator : Iterator {
      const void *data() const override {
        for (size_t d = 0; d < row.size(); ++d) row[d] = float(index * 4 + d);
        return row.data();
      }
      bool is_valid() const override {
        return index < 512;
      }
      uint64_t key() const override {
        return index;
      }
      void next() override {
        ++index;
      }
      size_t index = 0;
      mutable std::array<float, 4> row{};
    };
    return std::make_unique<ReusingIterator>();
  }
  size_t iterator_calls = 0;
};

TEST(PqTrainingSamples, ReusedIteratorBuffersRequireCopying) {
  auto holder = std::make_shared<ReusingHolder>();
  int sentinel = 0;
  std::vector<const void *> rows{&sentinel};
  std::shared_ptr<const void> lifetime = std::make_shared<int>(7);
  const auto owner = lifetime;
  EXPECT_EQ(core::IndexError_NotImplemented,
            BorrowPqTrainingSamples(holder, 65536, holder->element_size(),
                                    &rows, &lifetime));
  EXPECT_EQ(0u, holder->iterator_calls);
  ASSERT_EQ(1u, rows.size());
  EXPECT_EQ(&sentinel, rows[0]);
  EXPECT_EQ(owner, lifetime);
  std::vector<uint8_t> copied;
  ASSERT_TRUE(
      CollectPqTrainingSamples(holder, 65536, holder->element_size(), &copied));
  for (size_t i = 0; i < holder->count(); ++i) {
    std::array<float, 4> row;
    std::memcpy(row.data(), copied.data() + i * sizeof(row), sizeof(row));
    for (size_t d = 0; d < row.size(); ++d) EXPECT_EQ(float(i * 4 + d), row[d]);
  }
}

class FailingHolder : public StableHolder {
 public:
  using StableHolder::StableHolder;
  size_t count() const override {
    return reported_count ? reported_count : source_->count();
  }
  Iterator::Pointer create_iterator() override {
    struct FailingIterator : Iterator {
      FailingIterator(Iterator::Pointer input, const FailingHolder &owner)
          : input_(std::move(input)), owner_(owner) {}
      const void *data() const override {
        if (owner_.fail_on_data && position_ == 3) {
          error_ = owner_.injected_error;
        }
        return input_->data();
      }
      bool is_valid() const override {
        bool valid = input_->is_valid();
        if (!valid) error_ = owner_.injected_error;
        return valid;
      }
      int status() const override {
        return error_;
      }
      uint64_t key() const override {
        return input_->key();
      }
      void next() override {
        input_->next();
        ++position_;
      }
      Iterator::Pointer input_;
      const FailingHolder &owner_;
      size_t position_ = 0;
      mutable int error_ = 0;
    };
    return std::make_unique<FailingIterator>(source_->create_iterator(), *this);
  }
  size_t reported_count = 0;
  int injected_error = core::IndexError_ReadData;
  bool fail_on_data = false;
};

TEST(PqTrainingSamples, ReadErrorsLeaveBothOutputsUnchanged) {
  for (bool on_data : {false, true}) {
    auto holder =
        std::make_shared<FailingHolder>(MakeSource<IndexMeta::DT_FP32>(512, 4));
    holder->fail_on_data = on_data;
    IndexHolder::Pointer input = holder;
    if (on_data) {
      input = std::make_shared<core::PrefixIndexHolder>(
          input, 300, IndexMeta(IndexMeta::DT_FP32, 4));
    }
    int sentinel = 0;
    std::vector<const void *> rows{&sentinel};
    std::shared_ptr<const void> lifetime = std::make_shared<int>(7);
    const auto owner = lifetime;
    EXPECT_EQ(core::IndexError_ReadData,
              BorrowPqTrainingSamples(input, 65536, 4 * sizeof(float), &rows,
                                      &lifetime));
    ASSERT_EQ(1u, rows.size());
    EXPECT_EQ(&sentinel, rows[0]);
    EXPECT_EQ(owner, lifetime);
    std::vector<uint8_t> copied{0x5a};
    EXPECT_EQ(core::IndexError_ReadData,
              ReadPqTrainingSamples(input, 65536, 4 * sizeof(float), &copied));
    EXPECT_EQ(std::vector<uint8_t>{0x5a}, copied);
  }
}

struct PqTrainingConfig {
  PqTrainingConfig(size_t dim, uint32_t chunks,
                   const char *metric = "SquaredEuclidean")
      : meta(IndexMeta::DT_FP32, dim) {
    meta.set_metric(metric, 0, ailego::Params());
    params.set("num_chunk", chunks);
    params.set("thread_count", uint32_t{1});
  }

  IndexMeta meta;
  ailego::Params params;
};

class PqTrainingBudgetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, pool.init(64UL << 20));
  }
  void TearDown() override {
    EXPECT_EQ(0, pool.init(previous));
  }

  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
};

TEST_F(PqTrainingBudgetTest, QuantizersPropagateInputMemoryFailureAndCanRetry) {
  constexpr size_t kDim = 16;
  // Fewer rows than centroids also exercises the short random sample path.
  auto source = MakeSource<IndexMeta::DT_FP32>(8, kDim);
  auto failing = std::make_shared<FailingHolder>(source);
  failing->injected_error = core::IndexError_NoMemory;
  PqTrainingConfig config(kDim, 4, "Cosine");
  config.params.set("markov_chain_length", uint32_t{0});
  for (bool buffered : {false, true}) {
    SCOPED_TRACE(buffered);
    config.params.set("buffered_training", buffered);
    PqInt8Quantizer pq8;
    PqInt4Quantizer pq4;
    PqFastQuantizer fast_pq4;
    const std::array<Quantizer *, 3> quantizers{&pq8, &pq4, &fast_pq4};
    for (auto *quantizer : quantizers) {
      SCOPED_TRACE(static_cast<int>(quantizer->type()));
      ASSERT_EQ(0, quantizer->init(config.meta, config.params));
      for (bool on_data : {false, true}) {
        failing->fail_on_data = on_data;
        EXPECT_EQ(core::IndexError_NoMemory, quantizer->train(failing));
      }
      EXPECT_EQ(0, quantizer->train(source));
    }
  }
}

TEST_F(PqTrainingBudgetTest, OpqModelAndWorkspacePoliciesAreIndependent) {
  auto source = MakeSource<IndexMeta::DT_FP32>(32, 64);
  PqTrainingConfig config(64, 4);
  config.params.set("rotate_type", std::string("opq"));
  config.params.set("opq_iter", 1U);
  config.params.set("opq_pq_iter", 1U);
  for (bool paged : {false, true}) {
    for (bool model : {false, true}) {
      SCOPED_TRACE(paged);
      SCOPED_TRACE(model);
      const size_t before = pool.external_used();
      {
        PqInt4Quantizer q;
        ASSERT_EQ(0, q.set_budget_memory(model));
        ASSERT_EQ(0, q.init(config.meta, config.params));
        q.set_buffered_training(paged);
        ASSERT_EQ(0, q.train(source, 1));
        EXPECT_EQ(model, pool.external_used() > before);
      }
      EXPECT_EQ(before, pool.external_used());
    }
  }
}

TEST_F(PqTrainingBudgetTest, PagedOpqChargesQrBeforeWritingRotatedRows) {
  using Storage = ailego::LloydClusterMatrixStorage;
  static std::atomic<size_t> sample_writes{0}, rotated_writes{0};
  struct CountWrites : Storage {
    std::shared_ptr<Storage> inner;
    size_t region;
    int read(size_t offset, void *data, size_t bytes) const override {
      return inner->read(offset, data, bytes);
    }
    int write(size_t offset, const void *data, size_t bytes) override {
      if (offset < region) ++sample_writes;
      if (offset >= region && offset < 2 * region) ++rotated_writes;
      return inner->write(offset, data, bytes);
    }
  };
  ASSERT_NE(nullptr, Quantizer::DefaultScratchStorageFactory());
  auto factory = +[](const std::string &prefix, size_t bytes,
                    std::shared_ptr<Storage> *out) -> int {
    auto recorder = std::make_shared<CountWrites>();
    recorder->region = bytes / 4;  // OPQ uses four equal scratch regions.
    int ret = Quantizer::DefaultScratchStorageFactory()(prefix, bytes,
                                                       &recorder->inner);
    if (!ret) *out = recorder;
    return ret;
  };
  ASSERT_EQ(0, pool.init(96UL << 20));
  constexpr size_t kDim = 1280;
  PqTrainingConfig config(kDim, 16);
  config.params.set("rotate_type", std::string("opq"));
  config.params.set("opq_iter", 1U);
  config.params.set("opq_pq_iter", 1U);
  PqInt4Quantizer q;
  ASSERT_EQ(0, q.init(config.meta, config.params));
  q.set_buffered_training(true, "", factory);
  // Zero covariance keeps the successful retry's SVD inexpensive.
  auto source =
      std::make_shared<core::MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  for (uint32_t i = 0; i < 32; ++i) {
    ailego::NumericalVector<float> row(kDim);
    std::fill_n(row.data(), kDim, 0.0f);
    ASSERT_TRUE(source->emplace(i, std::move(row)));
  }
  ASSERT_EQ(0, q.train(source, 1));
  std::string before, after;
  ASSERT_EQ(0, q.serialize(&before));
  const size_t used = pool.external_used();
  sample_writes = 0;
  rotated_writes = 0;
  {
    // QR alone requires 6.25 MiB. The resident matrix is on the heap.
    constexpr size_t kRoom = 6UL << 20;
    ASSERT_GT(pool.available(), kRoom);
    ailego::MemoryReservation filler;
    filler.add(pool.available() - kRoom);
    EXPECT_EQ(core::IndexError_NoMemory, q.train(source, 1));
    EXPECT_GT(sample_writes.load(), 0u);
    EXPECT_EQ(0u, rotated_writes.load());
  }
  EXPECT_EQ(used, pool.external_used());
  ASSERT_EQ(0, q.serialize(&after));
  EXPECT_EQ(before, after);
  ASSERT_EQ(0, q.train(source, 1));
  EXPECT_GT(rotated_writes.load(), 0u);
  EXPECT_EQ(used, pool.external_used());
}

TEST_F(PqTrainingBudgetTest, BufferedOpqCodebookReopensOnHeap) {
  constexpr size_t kDimension = 8;
  PqTrainingConfig config(kDimension, 2);
  config.params.set("rotate_type", std::string("opq"));
  config.params.set("opq_iter", uint32_t{2});
  PqInt8Quantizer quantizer;
  std::string model;
  std::array<float, kDimension> vector{1, 3, 5, 7, 9, 11, 13, 15};
  std::array<uint8_t, 2> before{}, after{}, other{};
  float direct_distance = 0.0f;
  {
    PqInt8Quantizer buffered;
    ASSERT_EQ(0, buffered.init(config.meta, config.params));
    buffered.set_buffered_training(true);
    ASSERT_EQ(0,
              buffered.train(MakeSource<IndexMeta::DT_FP32>(512, kDimension)));
    buffered.quantize_data(vector.data(), before.data());
    auto second = vector;
    for (auto &value : second) value = -value;
    buffered.quantize_data(second.data(), other.data());
    ASSERT_EQ(0, buffered.prepare_build());
    direct_distance = buffered.calc_distance_dp_dp(before.data(), other.data());
    ASSERT_EQ(0, buffered.serialize(&model));
  }

  ASSERT_EQ(0, pool.init(0));
  // Replace an existing layout and its cached centroid pointers.
  ailego::Params old_params;
  old_params.set("num_chunk", uint32_t{4});
  old_params.set("use_zero_mean", true);
  ASSERT_EQ(0, quantizer.init(config.meta, old_params));
  ASSERT_EQ(0, quantizer.train_for_encoding(
                   MakeSource<IndexMeta::DT_FP32>(64, kDimension), 1));
  ASSERT_EQ(0, quantizer.deserialize(model));
  quantizer.quantize_data(vector.data(), after.data());
  EXPECT_EQ(before, after);
  ASSERT_EQ(0, quantizer.prepare_build());
  EXPECT_FLOAT_EQ(direct_distance,
                  quantizer.calc_distance_dp_dp(after.data(), other.data()));
}

TEST(PqTrainingSamples, FourBitTrainingRejectsIncompleteInputBeforePublishing) {
  PqInt4Quantizer ordinary;
  PqFastQuantizer fast;
  Quantizer *variants[] = {&ordinary, &fast};
  PqTrainingConfig config(8, 4);
  auto good = MakeSource<IndexMeta::DT_FP32>(64, 8);

  for (Quantizer *quantizer : variants) {
    SCOPED_TRACE(static_cast<int>(quantizer->type()));
    ASSERT_EQ(0, quantizer->init(config.meta, config.params));
    ASSERT_EQ(0, quantizer->train(good));
    std::string before;
    ASSERT_EQ(0, quantizer->serialize(&before));
    auto broken = std::make_shared<FailingHolder>(good);
    auto reject = [&](int error) {
      EXPECT_EQ(error, quantizer->train(broken));
      std::string after;
      ASSERT_EQ(0, quantizer->serialize(&after));
      EXPECT_EQ(before, after);
    };

    broken->fail_on_data = true;
    broken->injected_error = core::IndexError_Canceled;
    reject(core::IndexError_Canceled);
    broken->fail_on_data = false;
    broken->injected_error = 0;
    for (size_t declared : {good->count() - 1, good->count() + 1}) {
      broken->reported_count = declared;
      reject(core::IndexError_Mismatch);
    }
  }
}

TEST(PqTrainingSamples, ReadOnlyTrainingBorrowsForBothPrecisionsAndMetrics) {
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    for (const char *metric : {"SquaredEuclidean", "InnerProduct"}) {
      SCOPED_TRACE(static_cast<int>(type));
      SCOPED_TRACE(metric);
      auto source = MakeSource(type, 512, 17);
      auto stable = std::make_shared<StableHolder>(source);
      IndexMeta meta(type, 17);
      meta.set_metric(metric, 0, ailego::Params());
      ailego::Params params;
      params.set("num_chunk", uint32_t{4});
      params.set("thread_count", uint32_t{2});
      PqInt8Quantizer quantizer;
      ASSERT_EQ(0, quantizer.init(meta, params));
      std::vector<uint8_t> before;
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &before));
      ASSERT_EQ(0, quantizer.train(stable));
      EXPECT_EQ(1u, stable->retain_calls);
      std::vector<uint8_t> after;
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &after));
      EXPECT_EQ(before, after);
      auto iter = source->create_iterator();
      std::vector<uint8_t> code(quantizer.quantized_datapoint_vector_length());
      std::vector<float> lut(quantizer.quantized_query_vector_length() / 4);
      quantizer.quantize_data(iter->data(), code.data());
      quantizer.quantize_query(iter->data(), lut.data());
      EXPECT_TRUE(std::isfinite(
          quantizer.calc_distance_dp_query(code.data(), lut.data())));
      std::string blob;
      ASSERT_EQ(0, quantizer.serialize(&blob));
      PqInt8Quantizer restored;
      ASSERT_EQ(0, restored.init(meta, params));
      ASSERT_EQ(0, restored.deserialize(blob));
      EXPECT_EQ(quantizer.calc_distance_dp_query(code.data(), lut.data()),
                restored.calc_distance_dp_query(code.data(), lut.data()));
    }
  }
}

TEST(PqTrainingSamples, MutatingTrainingKeepsTheCopyingPath) {
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    for (int mode : {0, 1, 2}) {
      if (mode == 2 && type == IndexMeta::DT_FP16) continue;
      auto source = MakeSource(type, 512, 8);
      auto stable = std::make_shared<StableHolder>(source);
      stable->retain_result = core::IndexError_ReadData;
      IndexMeta meta(type, 8);
      meta.set_metric(mode == 0 ? "Cosine" : "SquaredEuclidean", 0,
                      ailego::Params());
      ailego::Params params;
      params.set("num_chunk", uint32_t{4});
      params.set("thread_count", uint32_t{1});
      if (mode == 1) params.set("use_zero_mean", true);
      if (mode == 2) {
        params.set("rotate_type", "opq");
        params.set("opq_iter", uint32_t{2});
        params.set("opq_pq_iter", uint32_t{1});
      }
      PqInt8Quantizer quantizer;
      ASSERT_EQ(0, quantizer.init(meta, params));
      std::vector<uint8_t> before, after;
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &before));
      ASSERT_EQ(0, quantizer.train(stable));
      EXPECT_EQ(0u, stable->retain_calls);
      ASSERT_TRUE(CollectPqTrainingSamples(source, 512, source->element_size(),
                                           &after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(PqTrainingSamples, OnlyUnsupportedCapabilitiesPermitFallback) {
  for (int error : {core::IndexError_NotImplemented, core::IndexError_ReadData,
                    core::IndexError_Canceled}) {
    auto stable =
        std::make_shared<StableHolder>(MakeSource<IndexMeta::DT_FP32>(512, 8));
    stable->retain_result = error;
    IndexMeta meta(IndexMeta::DT_FP32, 8);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    ailego::Params params;
    params.set("num_chunk", uint32_t{4});
    PqInt8Quantizer quantizer;
    ASSERT_EQ(0, quantizer.init(meta, params));
    EXPECT_EQ(error == core::IndexError_NotImplemented ? 0 : error,
              quantizer.train(stable));
    EXPECT_EQ(error == core::IndexError_NotImplemented ? 1u : 0u,
              stable->iterator_calls);
  }
  auto stable =
      std::make_shared<StableHolder>(MakeSource<IndexMeta::DT_FP32>(512, 8));
  stable->null_lifetime = true;
  std::vector<const void *> rows;
  std::shared_ptr<const void> lifetime;
  EXPECT_EQ(core::IndexError_Runtime,
            BorrowPqTrainingSamples(stable, 65536, 8 * sizeof(float), &rows,
                                    &lifetime));
  EXPECT_EQ(0u, stable->iterator_calls);
}

TEST(PqTrainingSamples, TrainingReleasesBorrowedSourceAfterWorkersFinish) {
  auto source = MakeSource<IndexMeta::DT_FP32>(512, 8);
  std::weak_ptr<IndexHolder> weak = source;
  auto stable = std::make_shared<StableHolder>(source);
  source.reset();
  IndexMeta meta(IndexMeta::DT_FP32, 8);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", uint32_t{4});
  params.set("thread_count", uint32_t{2});
  PqInt8Quantizer quantizer;
  ASSERT_EQ(0, quantizer.init(meta, params));
  ASSERT_EQ(0, quantizer.train(std::move(stable)));
  EXPECT_TRUE(weak.expired());
}

TEST_F(PqTrainingBudgetTest, Pq8L2RestoresWithoutCosineTables) {
  constexpr uint32_t kChunks = 128;
  constexpr size_t kEntries = kChunks * 256;
  IndexMeta meta(IndexMeta::DT_FP32, kChunks);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", kChunks);
  std::vector<float> book(kEntries, 1.0f);
  PqInt8Quantizer source;
  ASSERT_EQ(0, source.init(meta, params));
  const size_t bytes = book.size() * sizeof(float);
  ASSERT_EQ(0, source.import_codebook(book.data(), bytes));
  std::string model;
  ASSERT_EQ(0, source.serialize(&model));

  // Fit the codebook, pointers and chunk metadata, but not another float
  // per centroid. Cover both current and legacy codebooks and heap migration.
  constexpr size_t kHeadroom =
      kEntries * (sizeof(float) + sizeof(void *)) + 64 * 1024;
  ailego::MemoryReservation filler;
  ASSERT_GT(pool.capacity(), pool.used() + kHeadroom);
  filler.add(pool.capacity() - pool.used() - kHeadroom);
  for (bool legacy : {false, true}) {
    PqInt8Quantizer q;
    ASSERT_EQ(0, q.set_budget_memory(true));
    ASSERT_EQ(0, q.init(meta, params));
    ASSERT_EQ(0, legacy ? q.import_codebook(book.data(), bytes)
                        : q.deserialize(model));
    // Replacing values in place must not allocate a second pointer table.
    ASSERT_EQ(0, q.import_codebook(book.data(), bytes));
    ASSERT_EQ(0, q.prepare_build());
    std::array<uint8_t, kChunks> code{};
    EXPECT_FLOAT_EQ(0.0f, q.calc_distance_dp_dp(code.data(), code.data()));
  }
  ASSERT_EQ(0, source.set_budget_memory(true));
}

TEST_F(PqTrainingBudgetTest, FailedMigrationPreservesModel) {
  constexpr size_t kDim = 64;
  constexpr uint32_t kChunks = 8;
  PqTrainingConfig config(kDim, kChunks);
  config.params.set("rotate_type", std::string("opq"));
  config.params.set("opq_iter", uint32_t{1});
  config.params.set("opq_pq_iter", uint32_t{1});
  config.params.set("precompute_sdc", false);

  auto source = MakeSource<IndexMeta::DT_FP32>(128, kDim);
  const auto input = source->create_iterator();
  ASSERT_TRUE(input && input->is_valid());
  auto verify = [&](Quantizer &quantizer, size_t codebook_and_tables_bytes,
                    size_t cache_bytes) {
    SCOPED_TRACE(static_cast<int>(quantizer.type()));
    ASSERT_EQ(0, quantizer.init(config.meta, config.params));
    ASSERT_EQ(0, quantizer.train(source));
    auto snapshot = [&] {
      std::string blob;
      EXPECT_EQ(0, quantizer.serialize(&blob));
      std::vector<uint8_t> code(quantizer.quantized_datapoint_vector_length());
      std::vector<uint8_t> lut(quantizer.quantized_query_vector_length());
      quantizer.quantize_data(input->data(), code.data());
      quantizer.quantize_query(input->data(), lut.data());
      return std::make_tuple(std::move(blob), std::move(code), std::move(lut));
    };
    const auto original = snapshot();

    // Deny the centroid pointer cache first, then the OPQ matrix.
    for (size_t headroom : {codebook_and_tables_bytes + 128,
                            codebook_and_tables_bytes + cache_bytes + 4096}) {
      SCOPED_TRACE(headroom);
      {
        ailego::MemoryReservation filler;
        ASSERT_GT(pool.available(), headroom);
        filler.add(pool.available() - headroom);
        EXPECT_EQ(core::IndexError_NoMemory, quantizer.set_budget_memory(true));
      }
      EXPECT_FALSE(quantizer.budget_memory());
      EXPECT_EQ(original, snapshot());
    }
    ASSERT_EQ(0, quantizer.set_budget_memory(true));
    EXPECT_TRUE(quantizer.budget_memory());
    EXPECT_EQ(original, snapshot());
  };

  PqFastQuantizer fast;
  PqInt4Quantizer pq4;
  PqInt8Quantizer pq8;
  verify(fast, 4096, 2048);
  verify(pq4, 4096 + 8192, 2048);  // Includes the centroid distance table.
  verify(pq8, 65536, 18 * 1024);
}

TEST_F(PqTrainingBudgetTest, SampleSlotsMatchForwardShuffleAndBoundWorkspace) {
  constexpr size_t kLimit = 65536;
  for (size_t count : {kLimit - 1, kLimit, kLimit + 1, 3 * kLimit - 1,
                       3 * kLimit, 3 * kLimit + 1, 16 * kLimit}) {
    SCOPED_TRACE(count);
    const size_t num = std::min(count, kLimit);
    std::vector<uint32_t> expected(count);
    std::iota(expected.begin(), expected.end(), 0U);
    if (count > num) {
      std::mt19937 rng(42);
      for (size_t i = 0; i < num; ++i) {
        std::uniform_int_distribution<size_t> dist(i, count - 1);
        std::swap(expected[i], expected[dist(rng)]);
      }
    }
    expected.resize(num);
    const size_t before = pool.external_used();
    {
      PqSampleSlots<uint32_t> slots(count, num, true);
      const size_t charged = pool.external_used() - before;
      if (count == num) {
        EXPECT_EQ(0u, charged);
      } else {
        const size_t payload = std::min(count, 3 * num) * sizeof(uint32_t);
        EXPECT_GE(charged, payload);
        EXPECT_LE(charged, payload + 1024);
      }
      std::vector<uint32_t> actual(num, UINT32_MAX);
      for (size_t row = 0; row < count; ++row) {
        const size_t slot = slots.next(row);
        if (slot < num) actual[slot] = static_cast<uint32_t>(row);
      }
      EXPECT_EQ(expected, actual);
    }
    EXPECT_EQ(before, pool.external_used());
  }
}

TEST_F(PqTrainingBudgetTest, SamplingFailurePreservesOutputAndCanRetry) {
  constexpr size_t kLimit = 4096;
  for (size_t count : {kLimit + 1, 3 * kLimit + 1}) {
    auto source = MakeSource<IndexMeta::DT_FP32>(count, 1);
    std::vector<uint8_t> output{0x5a};
    const size_t before = pool.external_used();
    {
      // The sparse case must release its first allocation if the tail fails.
      const size_t room = count > 3 * kLimit ? 24 * 1024 : 4096;
      ASSERT_GT(pool.available(), room);
      ailego::MemoryReservation filler;
      filler.add(pool.available() - room);
      EXPECT_EQ(core::IndexError_NoMemory,
                ReadPqTrainingSamples(source, kLimit, sizeof(float), &output,
                                      true));
      EXPECT_EQ(std::vector<uint8_t>{0x5a}, output);
    }
    EXPECT_EQ(before, pool.external_used());
    ASSERT_EQ(0, ReadPqTrainingSamples(source, kLimit, sizeof(float), &output,
                                       true));
    EXPECT_EQ(kLimit * sizeof(float), output.size());
    EXPECT_EQ(before, pool.external_used());
  }
}

TEST_F(PqTrainingBudgetTest, SerializeStringChargesCapacityUntilPublication) {
  const std::string input(524332, 'x');
  std::string output = "unchanged";
  const size_t before = pool.external_used();
  size_t charged = 0;
  auto emit = [&](const SerializationSink &sink) {
    charged = pool.external_used() - before;
    return sink(input.data(), input.size());
  };
  EXPECT_EQ(core::IndexError_Overflow,
            SerializeString(SIZE_MAX, emit, &output, true));
  EXPECT_EQ(0u, charged);
  EXPECT_EQ(core::IndexError_InvalidLength,
            SerializeString(input.size() - 1, emit, &output, true));
  EXPECT_EQ("unchanged", output);
  EXPECT_EQ(before, pool.external_used());
  ASSERT_EQ(0, SerializeString(input.size(), emit, &output, true));
  EXPECT_EQ(output.capacity() + 1, charged);
  EXPECT_EQ(input, output);
  EXPECT_EQ(before, pool.external_used());
}

TEST_F(PqTrainingBudgetTest, SamplingRespectsSourceAndTargetBudgets) {
  struct BudgetedSource : StableHolder {
    using StableHolder::StableHolder;
    bool budget_workspace() const override {
      return true;
    }
    bool budget_borrowed_tables() const override {
      return false;
    }
  };

  constexpr size_t kDim = 8;
  constexpr size_t kLimit = 4096;
  auto source = MakeSource<IndexMeta::DT_FP32>(2 * kLimit, kDim);
  ailego::MemoryReservation filler;
  ASSERT_GT(pool.available(), 4096u);
  filler.add(pool.available() - 4096);

  // The same MMAP input only charges sampling tables for a paged target.
  size_t seen = 0;
  auto collect = [&](bool paged) {
    return CollectPqTrainingSamplesTo(
        source, kLimit, kDim * sizeof(float),
        [&](size_t, const void *) {
          ++seen;
          return 0;
        },
        paged);
  };
  ASSERT_EQ(0, collect(false));
  EXPECT_EQ(kLimit, seen);
  EXPECT_THROW(collect(true), std::bad_alloc);

  // A budgeted source still charges borrowed pointers for a heap target.
  PqTrainingConfig config(kDim, 2);
  config.params.set("precompute_sdc", false);
  PqInt8Quantizer pq8;
  ASSERT_EQ(0, pq8.set_budget_memory(false));
  ASSERT_EQ(0, pq8.init(config.meta, config.params));
  EXPECT_EQ(core::IndexError_NoMemory,
            pq8.train(std::make_shared<BudgetedSource>(source)));
}

TEST_F(PqTrainingBudgetTest, ScratchStorageFactoryPriorityAndPreservation) {
  static std::atomic<int> custom_calls{0};
  static std::atomic<int> default_calls{0};
  static Quantizer::ScratchStorageFactory original_default = nullptr;
  original_default = Quantizer::DefaultScratchStorageFactory();
  ASSERT_NE(nullptr, original_default);
  auto restore_default = ailego::ScopeGuard::Make([&] {
    Quantizer::RegisterDefaultScratchStorageFactory(original_default);
  });

  auto custom_factory =
      +[](const std::string &prefix, size_t bytes,
          std::shared_ptr<ailego::LloydClusterMatrixStorage> *out) -> int {
    custom_calls.fetch_add(1, std::memory_order_relaxed);
    return original_default(prefix, bytes, out);
  };
  auto counting_default =
      +[](const std::string &prefix, size_t bytes,
          std::shared_ptr<ailego::LloydClusterMatrixStorage> *out) -> int {
    default_calls.fetch_add(1, std::memory_order_relaxed);
    return original_default(prefix, bytes, out);
  };

  constexpr size_t kDim = 16;
  auto source = MakeSource<IndexMeta::DT_FP32>(64, kDim);
  PqTrainingConfig config(kDim, 4);
  config.params.set("buffered_training", true);
  config.params.set("markov_chain_length", uint32_t{0});

  // 1. Instance factory takes priority over default factory AND is preserved
  //    across init_buffered_training() inside init().
  Quantizer::RegisterDefaultScratchStorageFactory(counting_default);
  {
    custom_calls.store(0);
    default_calls.store(0);
    PqInt8Quantizer pq8;
    PqInt4Quantizer pq4;
    PqFastQuantizer fast;
    for (Quantizer *q : std::array<Quantizer *, 3>{&pq8, &pq4, &fast}) {
      q->set_scratch_storage_factory(custom_factory);
      ASSERT_EQ(0, q->init(config.meta, config.params));
      ASSERT_EQ(0, q->train_for_encoding(source, 2));
    }
    EXPECT_EQ(3, custom_calls.load());
    EXPECT_EQ(0, default_calls.load());
  }

  // 2. Without an instance factory, default registered factory is used.
  {
    custom_calls.store(0);
    default_calls.store(0);
    PqInt8Quantizer pq8;
    ASSERT_EQ(0, pq8.init(config.meta, config.params));
    ASSERT_EQ(0, pq8.train(source, 2));
    EXPECT_EQ(0, custom_calls.load());
    EXPECT_EQ(1, default_calls.load());
  }

  // 3. Without either factory, buffered training fails with NotImplemented.
  Quantizer::RegisterDefaultScratchStorageFactory(nullptr);
  {
    PqInt8Quantizer pq8;
    PqInt4Quantizer pq4;
    PqFastQuantizer fast;
    for (Quantizer *q : std::array<Quantizer *, 3>{&pq8, &pq4, &fast}) {
      ASSERT_EQ(0, q->init(config.meta, config.params));
      EXPECT_EQ(core::IndexError_NotImplemented, q->train(source));
      EXPECT_EQ(core::IndexError_NotImplemented,
                q->train_for_encoding(source, 1));
    }
  }
}

TEST_F(PqTrainingBudgetTest, FailedFactoryPreservesModelDistTableAndBudget) {
  static std::atomic<int> injected_factory_error{0};
  auto failing_factory =
      +[](const std::string &, size_t,
          std::shared_ptr<ailego::LloydClusterMatrixStorage> *) -> int {
    return injected_factory_error.load(std::memory_order_relaxed);
  };
  const auto original_default = Quantizer::DefaultScratchStorageFactory();
  ASSERT_NE(nullptr, original_default);
  auto restore_default = ailego::ScopeGuard::Make([&] {
    Quantizer::RegisterDefaultScratchStorageFactory(original_default);
  });

  constexpr size_t kDim = 16;
  auto source = MakeSource<IndexMeta::DT_FP32>(64, kDim);
  PqTrainingConfig config(kDim, 4);
  config.params.set("markov_chain_length", uint32_t{0});

  auto verify = [&](Quantizer &quantizer, bool check_sdc) {
    ASSERT_EQ(0, quantizer.set_budget_memory(true));
    ASSERT_EQ(0, quantizer.init(config.meta, config.params));
    ASSERT_EQ(0, quantizer.train(source, 2));
    ASSERT_EQ(0, quantizer.prepare_build());

    std::string before_blob;
    ASSERT_EQ(0, quantizer.serialize(&before_blob));
    std::vector<uint8_t> code_a(quantizer.quantized_datapoint_vector_length());
    std::vector<uint8_t> code_b(quantizer.quantized_datapoint_vector_length());
    auto iter = source->create_iterator();
    ASSERT_TRUE(iter && iter->is_valid());
    quantizer.quantize_data(iter->data(), code_a.data());
    iter->next();
    ASSERT_TRUE(iter->is_valid());
    quantizer.quantize_data(iter->data(), code_b.data());
    const float sdc_before =
        check_sdc ? quantizer.calc_distance_dp_dp(code_a.data(), code_b.data())
                  : 0.0f;
    const size_t used_before = pool.external_used();

    // Missing factory before any state mutation leaves old model & dist_table_.
    Quantizer::RegisterDefaultScratchStorageFactory(nullptr);
    quantizer.set_scratch_storage_factory(nullptr);
    quantizer.set_buffered_training(true);
    EXPECT_EQ(core::IndexError_NotImplemented,
              quantizer.train_for_encoding(source, 1));
    EXPECT_EQ(used_before, pool.external_used());

    // Factory returning NoMemory or OpenFile preserves model & dist_table_.
    for (int err : {core::IndexError_NoMemory, core::IndexError_OpenFile}) {
      injected_factory_error.store(err, std::memory_order_relaxed);
      quantizer.set_scratch_storage_factory(failing_factory);
      EXPECT_EQ(err, quantizer.train_for_encoding(source, 1));
      EXPECT_EQ(used_before, pool.external_used());
      std::string after_blob;
      ASSERT_EQ(0, quantizer.serialize(&after_blob));
      EXPECT_EQ(before_blob, after_blob);
      if (check_sdc) {
        EXPECT_FLOAT_EQ(sdc_before, quantizer.calc_distance_dp_dp(
                                        code_a.data(), code_b.data()));
      }
    }

    // Retry with working factory succeeds cleanly.
    Quantizer::RegisterDefaultScratchStorageFactory(original_default);
    quantizer.set_scratch_storage_factory(original_default);
    ASSERT_EQ(0, quantizer.train_for_encoding(source, 2));
  };

  PqInt4Quantizer pq4;
  PqInt8Quantizer pq8;
  PqFastQuantizer fast;
  verify(pq4, true);
  verify(pq8, true);
  verify(fast, false);
}

struct ChunkFailSpec {
  size_t chunk0_matrix_begin{0};
  size_t chunk0_matrix_end{0};
  size_t chunk1_subspace_begin{0};
  size_t chunk1_subspace_end{0};
  int error_code{core::IndexError_ReadData};
  std::atomic<size_t> chunk0_matrix_reads{0};
  std::atomic<size_t> injected_failures{0};

  void configure(size_t samples_bytes, size_t chunk0_bytes, int err) {
    chunk0_matrix_begin = 2 * samples_bytes;
    chunk0_matrix_end = 2 * samples_bytes + chunk0_bytes;
    chunk1_subspace_begin = samples_bytes + chunk0_bytes;
    chunk1_subspace_end = 2 * samples_bytes;
    error_code = err;
    chunk0_matrix_reads.store(0, std::memory_order_relaxed);
    injected_failures.store(0, std::memory_order_relaxed);
  }
};

class ChunkBoundaryFailingMatrixStorage final
    : public ailego::LloydClusterMatrixStorage {
 public:
  ChunkBoundaryFailingMatrixStorage(
      std::shared_ptr<ailego::LloydClusterMatrixStorage> inner,
      ChunkFailSpec *spec)
      : inner_(std::move(inner)), spec_(spec) {}

  int write(size_t offset, const void *data, size_t len) override {
    return inner_->write(offset, data, len);
  }

  int read(size_t offset, void *data, size_t len) const override {
    if (spec_) {
      if (offset >= spec_->chunk0_matrix_begin &&
          offset < spec_->chunk0_matrix_end) {
        spec_->chunk0_matrix_reads.fetch_add(1, std::memory_order_relaxed);
      } else if (offset >= spec_->chunk1_subspace_begin &&
                 offset < spec_->chunk1_subspace_end &&
                 spec_->chunk0_matrix_reads.load(std::memory_order_relaxed) >
                     0) {
        spec_->injected_failures.fetch_add(1, std::memory_order_relaxed);
        return spec_->error_code;
      }
    }
    return inner_->read(offset, data, len);
  }

 private:
  std::shared_ptr<ailego::LloydClusterMatrixStorage> inner_;
  ChunkFailSpec *spec_{nullptr};
};

TEST_F(PqTrainingBudgetTest,
       FirstTrainMidwayFailureRestoresInitStateAndAvoidsDoubleCentroids) {
  static ChunkFailSpec g_fail_spec;
  static Quantizer::ScratchStorageFactory g_base_factory = nullptr;
  g_base_factory = Quantizer::DefaultScratchStorageFactory();
  ASSERT_NE(nullptr, g_base_factory);

  auto failing_read_factory =
      +[](const std::string &prefix, size_t bytes,
          std::shared_ptr<ailego::LloydClusterMatrixStorage> *out) -> int {
    std::shared_ptr<ailego::LloydClusterMatrixStorage> inner;
    int ret = g_base_factory(prefix, bytes, &inner);
    if (ret != 0) return ret;
    *out = std::make_shared<ChunkBoundaryFailingMatrixStorage>(std::move(inner),
                                                               &g_fail_spec);
    return 0;
  };

  constexpr size_t kNum = 64;
  constexpr size_t kDim = 64;
  constexpr uint32_t kChunks = 8;
  constexpr size_t kSamplesBytes = kNum * kDim * sizeof(float);
  constexpr size_t kChunk0Bytes = kNum * (kDim / kChunks) * sizeof(float);
  auto source = MakeSource<IndexMeta::DT_FP32>(kNum, kDim);
  PqTrainingConfig config(kDim, kChunks);
  config.params.set("rotate_type", std::string("opq"));
  config.params.set("opq_iter", uint32_t{1});
  config.params.set("opq_pq_iter", uint32_t{1});
  config.params.set("markov_chain_length", uint32_t{0});

  auto verify_first_train_failure = [&](Quantizer &q) {
    ASSERT_EQ(0, q.set_budget_memory(true));
    ASSERT_EQ(0, q.init(config.meta, config.params));
    std::string init_blob;
    ASSERT_EQ(0, q.serialize(&init_blob));
    const size_t init_used = pool.external_used();

    // With workers=1, fail on chunk 1's first subspace read strictly after
    // chunk 0 has completed Lloyd KMeans and written its centroids back.
    g_fail_spec.configure(kSamplesBytes, kChunk0Bytes,
                          core::IndexError_ReadData);
    q.set_buffered_training(true, "", failing_read_factory);
    EXPECT_EQ(core::IndexError_ReadData, q.train(source, 1));
    EXPECT_GT(g_fail_spec.chunk0_matrix_reads.load(), 0u);
    EXPECT_EQ(1u, g_fail_spec.injected_failures.load());
    EXPECT_EQ(init_used, pool.external_used());
    std::string after_blob;
    ASSERT_EQ(0, q.serialize(&after_blob));
    EXPECT_EQ(init_blob, after_blob);

    // Retry with working factory succeeds cleanly.
    q.set_buffered_training(true, "", g_base_factory);
    ASSERT_EQ(0, q.train(source, 2));
    std::string trained_blob;
    ASSERT_EQ(0, q.serialize(&trained_blob));
    EXPECT_GT(trained_blob.size(), init_blob.size());
  };

  PqInt4Quantizer pq4;
  PqInt8Quantizer pq8;
  PqFastQuantizer fast;
  verify_first_train_failure(pq4);
  verify_first_train_failure(pq8);
  verify_first_train_failure(fast);

  // Verify first train reuses pre-allocated centroids_ without allocating a
  // second full copy, while re-train requires a candidate copy to protect the
  // existing model and fails cleanly with IndexError_NoMemory if headroom is
  // smaller than a second centroids_ copy.
  constexpr size_t kLargeDim = 512;
  constexpr uint32_t kLargeChunks = 8;
  PqTrainingConfig no_opq_config(kLargeDim, kLargeChunks);
  no_opq_config.params.set("markov_chain_length", uint32_t{0});
  no_opq_config.params.set("precompute_sdc", false);
  auto small_source = MakeSource<IndexMeta::DT_FP32>(16, kLargeDim);

  PqInt8Quantizer budget_q;
  ASSERT_EQ(0, budget_q.set_budget_memory(true));
  ASSERT_EQ(0, budget_q.init(no_opq_config.meta, no_opq_config.params));
  // PQ8 centroids_ = 256 * 512 * 4 = 512 KiB. Leave 480 KiB headroom (< 512 KiB
  // so a second full centroids_ allocation cannot fit, while single-threaded
  // non-buffered training workspace for 16 rows + 1 chunk of 64 dims fits).
  constexpr size_t kHeadroom = 480UL << 10;
  {
    ASSERT_GT(pool.available(), kHeadroom);
    ailego::MemoryReservation filler;
    filler.add(pool.available() - kHeadroom);
    ASSERT_EQ(0, budget_q.train_for_encoding(small_source, 1));
  }

  std::string first_blob;
  ASSERT_EQ(0, budget_q.serialize(&first_blob));
  const size_t used_after_first = pool.external_used();
  // Re-train under the same < 512 KiB headroom cannot allocate a second
  // candidate centroids_ buffer, so it must return NoMemory and keep the
  // first trained model intact.
  {
    ASSERT_GT(pool.available(), kHeadroom);
    ailego::MemoryReservation filler;
    filler.add(pool.available() - kHeadroom);
    EXPECT_EQ(core::IndexError_NoMemory,
              budget_q.train_for_encoding(small_source, 1));
  }
  EXPECT_EQ(used_after_first, pool.external_used());
  std::string preserved_blob;
  ASSERT_EQ(0, budget_q.serialize(&preserved_blob));
  EXPECT_EQ(first_blob, preserved_blob);
}

TEST_F(PqTrainingBudgetTest,
       RetrainMidwayFailurePreservesTrainedDeserializedAndImportedModels) {
  static ChunkFailSpec g_fail_spec;
  static Quantizer::ScratchStorageFactory g_base_factory = nullptr;
  g_base_factory = Quantizer::DefaultScratchStorageFactory();
  ASSERT_NE(nullptr, g_base_factory);

  auto failing_read_factory =
      +[](const std::string &prefix, size_t bytes,
          std::shared_ptr<ailego::LloydClusterMatrixStorage> *out) -> int {
    std::shared_ptr<ailego::LloydClusterMatrixStorage> inner;
    int ret = g_base_factory(prefix, bytes, &inner);
    if (ret != 0) return ret;
    *out = std::make_shared<ChunkBoundaryFailingMatrixStorage>(std::move(inner),
                                                               &g_fail_spec);
    return 0;
  };

  constexpr size_t kNumB = 80;
  constexpr size_t kDim = 256;
  constexpr uint32_t kChunks = 8;
  constexpr size_t kSamplesBytesB = kNumB * kDim * sizeof(float);
  constexpr size_t kChunk0BytesB = kNumB * (kDim / kChunks) * sizeof(float);
  auto source_a = MakeSource<IndexMeta::DT_FP32>(64, kDim);
  auto source_b = MakeSource<IndexMeta::DT_FP32>(kNumB, kDim);
  PqTrainingConfig config(kDim, kChunks);
  config.params.set("rotate_type", std::string("opq"));
  config.params.set("opq_iter", uint32_t{1});
  config.params.set("opq_pq_iter", uint32_t{1});
  config.params.set("markov_chain_length", uint32_t{0});

  auto check_in_memory_matches_reloaded =
      [&](const Quantizer &q, const std::string &expected_blob, bool check_sdc,
          std::unique_ptr<Quantizer> fresh_for_reload) {
        std::string actual_blob;
        ASSERT_EQ(0, q.serialize(&actual_blob));
        ASSERT_EQ(expected_blob, actual_blob);

        ASSERT_EQ(0, fresh_for_reload->init(config.meta, config.params));
        ASSERT_EQ(0, fresh_for_reload->deserialize(actual_blob));
        if (check_sdc) ASSERT_EQ(0, fresh_for_reload->prepare_build());

        auto iter = source_a->create_iterator();
        ASSERT_TRUE(iter && iter->is_valid());
        std::vector<uint8_t> code_a1(q.quantized_datapoint_vector_length());
        std::vector<uint8_t> code_a2(q.quantized_datapoint_vector_length());
        q.quantize_data(iter->data(), code_a1.data());
        fresh_for_reload->quantize_data(iter->data(), code_a2.data());
        EXPECT_EQ(code_a1, code_a2);

        iter->next();
        ASSERT_TRUE(iter->is_valid());
        std::vector<uint8_t> code_b1(q.quantized_datapoint_vector_length());
        q.quantize_data(iter->data(), code_b1.data());
        if (check_sdc) {
          const float mem_sdc =
              q.calc_distance_dp_dp(code_a1.data(), code_b1.data());
          const float reloaded_sdc = fresh_for_reload->calc_distance_dp_dp(
              code_a1.data(), code_b1.data());
          EXPECT_FLOAT_EQ(reloaded_sdc, mem_sdc);
        }
      };

  auto verify_quantizer = [&](auto make_q, bool check_sdc) {
    auto q = make_q();
    ASSERT_EQ(0, q->set_budget_memory(true));
    ASSERT_EQ(0, q->init(config.meta, config.params));
    q->set_buffered_training(true, "", g_base_factory);
    ASSERT_EQ(0, q->train(source_a, 2));
    ASSERT_EQ(0, q->prepare_build());

    std::string before_blob;
    ASSERT_EQ(0, q->serialize(&before_blob));
    const size_t used_before = pool.external_used();

    // 1. Fail after chunk 0 has written centroids back during paged OPQ
    // re-train (on chunk 1's first subspace read).
    g_fail_spec.configure(kSamplesBytesB, kChunk0BytesB,
                          core::IndexError_ReadData);
    q->set_buffered_training(true, "", failing_read_factory);
    EXPECT_EQ(core::IndexError_ReadData, q->train(source_b, 1));
    EXPECT_GT(g_fail_spec.chunk0_matrix_reads.load(), 0u);
    EXPECT_EQ(1u, g_fail_spec.injected_failures.load());
    EXPECT_EQ(used_before, pool.external_used());
    ASSERT_NO_FATAL_FAILURE(
        check_in_memory_matches_reloaded(*q, before_blob, check_sdc, make_q()));

    // 2. Fail during OPQ SVD solver due to insufficient budget (OPQ SVD needs
    // (4*d^2 + d)*8 = ~2 MiB for d=256).
    q->set_buffered_training(true, "", g_base_factory);
    {
      constexpr size_t kTightOpqHeadroom = 1536UL << 10;
      ASSERT_GT(pool.available(), kTightOpqHeadroom);
      ailego::MemoryReservation filler;
      filler.add(pool.available() - kTightOpqHeadroom);
      EXPECT_EQ(core::IndexError_NoMemory, q->train(source_b, 1));
    }
    EXPECT_EQ(used_before, pool.external_used());
    ASSERT_NO_FATAL_FAILURE(
        check_in_memory_matches_reloaded(*q, before_blob, check_sdc, make_q()));

    // 3. Deserialized model must also be protected on mid-way re-train failure.
    auto deserialized = make_q();
    ASSERT_EQ(0, deserialized->set_budget_memory(true));
    ASSERT_EQ(0, deserialized->init(config.meta, config.params));
    ASSERT_EQ(0, deserialized->deserialize(before_blob));
    if (check_sdc) ASSERT_EQ(0, deserialized->prepare_build());
    const size_t deser_used = pool.external_used();
    g_fail_spec.configure(kSamplesBytesB, kChunk0BytesB,
                          core::IndexError_ReadData);
    deserialized->set_buffered_training(true, "", failing_read_factory);
    EXPECT_EQ(core::IndexError_ReadData, deserialized->train(source_b, 1));
    EXPECT_GT(g_fail_spec.chunk0_matrix_reads.load(), 0u);
    EXPECT_EQ(1u, g_fail_spec.injected_failures.load());
    EXPECT_EQ(deser_used, pool.external_used());
    ASSERT_NO_FATAL_FAILURE(check_in_memory_matches_reloaded(
        *deserialized, before_blob, check_sdc, make_q()));

    // 4. Subsequent retry succeeds cleanly.
    q->set_buffered_training(true, "", g_base_factory);
    ASSERT_EQ(0, q->train(source_b, 2));
    std::string retried_blob;
    ASSERT_EQ(0, q->serialize(&retried_blob));
    EXPECT_EQ(before_blob.size(), retried_blob.size());
  };

  verify_quantizer([] { return std::make_unique<PqInt4Quantizer>(); }, true);
  verify_quantizer([] { return std::make_unique<PqInt8Quantizer>(); }, true);
  verify_quantizer([] { return std::make_unique<PqFastQuantizer>(); }, false);

  // 5. Final compute_dist_table() OOM failure on PQ4 preserves previous model.
  {
    constexpr size_t kDistDim = 64;
    constexpr uint32_t kDistChunks = 64;
    // centroids_ = 16 * 64 * 4 = 4 KiB, dist_table_ = 64 * 256 * 4 = 64 KiB.
    PqTrainingConfig dist_config(kDistDim, kDistChunks);
    dist_config.params.set("markov_chain_length", uint32_t{0});
    auto tiny_source = MakeSource<IndexMeta::DT_FP32>(16, kDistDim);
    PqInt4Quantizer pq4;
    ASSERT_EQ(0, pq4.set_budget_memory(true));
    ASSERT_EQ(0, pq4.init(dist_config.meta, dist_config.params));
    ASSERT_EQ(0, pq4.train(tiny_source, 1));
    std::string before_blob;
    ASSERT_EQ(0, pq4.serialize(&before_blob));
    const size_t used_before = pool.external_used();
    {
      // Enough for candidate centroids (4 KiB), all_data (4 KiB), and 1-dim
      // KMeans workspaces (~8 KiB), but not for the 64 KiB dist_table_.
      constexpr size_t kNoDistHeadroom = 48UL << 10;
      ASSERT_GT(pool.available(), kNoDistHeadroom);
      ailego::MemoryReservation filler;
      filler.add(pool.available() - kNoDistHeadroom);
      EXPECT_EQ(core::IndexError_NoMemory, pq4.train(tiny_source, 1));
    }
    EXPECT_EQ(used_before, pool.external_used());
    std::string after_blob;
    ASSERT_EQ(0, pq4.serialize(&after_blob));
    EXPECT_EQ(before_blob, after_blob);
    ASSERT_EQ(0, pq4.train(tiny_source, 1));
  }

  // 6. Imported codebook (PQ8::import_codebook) must also be protected on
  // mid-way re-train failure.
  {
    constexpr size_t kImpDim = 32;
    constexpr uint32_t kImpChunks = 4;
    PqTrainingConfig imp_config(kImpDim, kImpChunks);
    imp_config.params.set("markov_chain_length", uint32_t{0});
    imp_config.params.set("precompute_sdc", false);
    std::vector<float> book(kImpDim * 256);
    for (size_t i = 0; i < book.size(); ++i) {
      book[i] = static_cast<float>((i % 37) - 18) * 0.25f;
    }
    PqInt8Quantizer imported;
    ASSERT_EQ(0, imported.set_budget_memory(true));
    ASSERT_EQ(0, imported.init(imp_config.meta, imp_config.params));
    ASSERT_EQ(0, imported.import_codebook(book.data(),
                                          book.size() * sizeof(float)));
    std::string before_blob;
    ASSERT_EQ(0, imported.serialize(&before_blob));
    const size_t used_before = pool.external_used();

    constexpr size_t kImpNum = 48;
    constexpr size_t kImpSamplesBytes = kImpNum * kImpDim * sizeof(float);
    constexpr size_t kImpChunk0Bytes =
        kImpNum * (kImpDim / kImpChunks) * sizeof(float);
    auto imp_source = MakeSource<IndexMeta::DT_FP32>(kImpNum, kImpDim);
    g_fail_spec.configure(kImpSamplesBytes, kImpChunk0Bytes,
                          core::IndexError_ReadData);
    imported.set_buffered_training(true, "", failing_read_factory);
    EXPECT_EQ(core::IndexError_ReadData,
              imported.train_for_encoding(imp_source, 1));
    EXPECT_GT(g_fail_spec.chunk0_matrix_reads.load(), 0u);
    EXPECT_EQ(1u, g_fail_spec.injected_failures.load());
    EXPECT_EQ(used_before, pool.external_used());
    std::string after_blob;
    ASSERT_EQ(0, imported.serialize(&after_blob));
    EXPECT_EQ(before_blob, after_blob);

    // Retry succeeds cleanly.
    imported.set_buffered_training(true, "", g_base_factory);
    ASSERT_EQ(0, imported.train_for_encoding(imp_source, 1));
  }
}

}  // namespace
}  // namespace zvec::turbo
