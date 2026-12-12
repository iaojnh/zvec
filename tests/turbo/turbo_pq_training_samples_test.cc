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
#include <random>
#include <type_traits>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include "core/utility/prefix_index_holder.h"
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
    if (null_iterator) return nullptr;
    struct FailingIterator : Iterator {
      FailingIterator(Iterator::Pointer input, const FailingHolder &owner)
          : input_(std::move(input)), owner_(owner) {}
      const void *data() const override {
        if (owner_.fail_on_data && position_ == 3) {
          error_ = owner_.injected_error;
          if (owner_.null_data) return nullptr;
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
  bool null_data = false;
  bool null_iterator = false;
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

template <typename Pq>
struct PqTrainingPolicyProbe : Pq {
  using Pq::buffered_training_;
  using Pq::training_scratch_prefix_;
};

TEST(PqTrainingSamples, ReinitAppliesBufferedTrainingOptionAndClearsScratch) {
  IndexMeta meta(IndexMeta::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params defaults;
  defaults.set("num_chunk", uint32_t{4});
  ailego::Params buffered = defaults;
  buffered.set("buffered_training", true);

  auto check = [&](auto &quantizer) {
    quantizer.set_buffered_training(false, "previous-workspace");
    ASSERT_EQ(0, quantizer.init(meta, buffered));
    EXPECT_TRUE(quantizer.buffered_training_);
    EXPECT_TRUE(quantizer.training_scratch_prefix_.empty());

    quantizer.set_buffered_training(true, "previous-workspace");
    ASSERT_EQ(0, quantizer.init(meta, defaults));
    EXPECT_FALSE(quantizer.buffered_training_);
    EXPECT_TRUE(quantizer.training_scratch_prefix_.empty());
  };

  PqTrainingPolicyProbe<PqInt8Quantizer> pq8;
  PqTrainingPolicyProbe<PqInt4Quantizer> pq4;
  PqTrainingPolicyProbe<PqFastQuantizer> fast_pq4;
  check(pq8);
  check(pq4);
  check(fast_pq4);
}

TEST(PqTrainingSamples, QuantizersPropagateInputMemoryFailureAndCanRetry) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr size_t kDim = 16;
  auto source = MakeSource<IndexMeta::DT_FP32>(512, kDim);
  auto failing = std::make_shared<FailingHolder>(source);
  failing->injected_error = core::IndexError_NoMemory;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("Cosine", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", uint32_t{4});
  params.set("thread_count", uint32_t{1});

  for (bool buffered : {false, true}) {
    SCOPED_TRACE(buffered);
    PqInt8Quantizer pq8;
    PqInt4Quantizer pq4;
    PqFastQuantizer fast_pq4;
    const std::array<Quantizer *, 3> quantizers{&pq8, &pq4, &fast_pq4};
    for (auto *quantizer : quantizers) {
      SCOPED_TRACE(static_cast<int>(quantizer->type()));
      params.set("buffered_training", buffered);
      ASSERT_EQ(0, quantizer->init(meta, params));
      for (bool on_data : {false, true}) {
        failing->fail_on_data = on_data;
        EXPECT_EQ(core::IndexError_NoMemory, quantizer->train(failing));
      }
      EXPECT_EQ(0, quantizer->train(source));
    }
  }
}

TEST(PqTrainingSamples, BufferedOpqCodebookReopensOnHeap) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr size_t kDimension = 8;
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", uint32_t{2});
  params.set("thread_count", uint32_t{1});
  params.set("rotate_type", std::string("opq"));
  params.set("opq_iter", uint32_t{2});
  PqInt8Quantizer quantizer;
  std::string model;
  std::array<float, kDimension> vector{1, 3, 5, 7, 9, 11, 13, 15};
  std::array<uint8_t, 2> before{}, after{}, other{};
  float direct_distance = 0.0f;
  {
    ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
    PqInt8Quantizer buffered;
    ASSERT_EQ(0, buffered.init(meta, params));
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
  ASSERT_EQ(0, quantizer.init(meta, params));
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
  IndexMeta meta(IndexMeta::DT_FP32, 8);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", uint32_t{4});
  params.set("thread_count", uint32_t{1});
  auto good = MakeSource<IndexMeta::DT_FP32>(64, 8);

  for (Quantizer *quantizer : variants) {
    SCOPED_TRACE(static_cast<int>(quantizer->type()));
    ASSERT_EQ(0, quantizer->init(meta, params));
    for (bool retrain : {false, true}) {
      if (retrain) ASSERT_EQ(0, quantizer->train(good));
      std::string before;
      ASSERT_EQ(0, quantizer->serialize(&before));
      auto expect_failure = [&](const std::shared_ptr<FailingHolder> &holder,
                                int error) {
        EXPECT_EQ(error, quantizer->train(holder));
        std::string after;
        ASSERT_EQ(0, quantizer->serialize(&after));
        EXPECT_EQ(before, after);
      };

      auto broken = std::make_shared<FailingHolder>(good);
      broken->null_iterator = true;
      expect_failure(broken, core::IndexError_ReadData);
      broken->null_iterator = false;
      broken->fail_on_data = true;
      broken->null_data = true;
      broken->injected_error = 0;
      expect_failure(broken, core::IndexError_ReadData);
      broken->injected_error = core::IndexError_NoMemory;
      expect_failure(broken, core::IndexError_NoMemory);
      // A storage backend may return a pointer and set a sticky read error.
      broken->null_data = false;
      broken->injected_error = core::IndexError_Canceled;
      expect_failure(broken, core::IndexError_Canceled);
      // A terminal iterator error must survive even when all rows were seen.
      broken->fail_on_data = false;
      expect_failure(broken, core::IndexError_Canceled);
      broken->injected_error = 0;
      for (size_t declared : {good->count() - 1, good->count() + 1}) {
        broken->reported_count = declared;
        expect_failure(broken, core::IndexError_Mismatch);
      }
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

TEST(PqTrainingSamples, BufferedSmallDatasetWithRandomInitAndNegativeThreads) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  // Fewer samples than codebook centroids (k=256 for int8, k=16 for int4/fast)
  // with markov_chain_length=0 exercises RandomSelectBenches returning < k.
  auto source = MakeSource<IndexMeta::DT_FP32>(8, 16);
  IndexMeta meta(IndexMeta::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", uint32_t{4});
  params.set("thread_count", uint32_t{1});
  params.set("markov_chain_length", uint32_t{0});
  params.set("buffered_training", true);

  PqInt8Quantizer pq8;
  PqInt4Quantizer pq4;
  PqFastQuantizer fast_pq4;
  ASSERT_EQ(0, pq8.init(meta, params));
  ASSERT_EQ(0, pq8.train(source));
  ASSERT_EQ(0, pq4.init(meta, params));
  ASSERT_EQ(0, pq4.train(source));
  ASSERT_EQ(0, fast_pq4.init(meta, params));
  ASSERT_EQ(0, fast_pq4.train(source, -1));

  std::string blob;
  EXPECT_EQ(0, pq8.serialize(&blob));
  EXPECT_EQ(0, pq4.serialize(&blob));
  EXPECT_EQ(0, fast_pq4.serialize(&blob));
}

TEST(PqTrainingSamples, DeserializeClearsZeroMeanAndRejectsUninitialized) {
  IndexMeta meta(IndexMeta::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params plain_params;
  plain_params.set("num_chunk", uint32_t{4});
  plain_params.set("thread_count", uint32_t{1});
  ailego::Params centered_params = plain_params;
  centered_params.set("use_zero_mean", true);
  centered_params.set("num_chunk", uint32_t{8});

  auto source = MakeSource<IndexMeta::DT_FP32>(64, 16);
  std::array<float, 16> sample{};
  for (size_t i = 0; i < sample.size(); ++i) sample[i] = float(i) * 0.1f;

  auto check = [&](auto &trained, auto &restored) {
    // Uninitialized quantizer must report 0 serialized_size and reject train.
    EXPECT_EQ(0u, restored.serialized_size());
    EXPECT_NE(0, restored.train(source));
    EXPECT_NE(0, restored.serialize_to(
                     [](const void *, size_t) { return 0; }));

    ASSERT_EQ(0, trained.init(meta, plain_params));
    ASSERT_EQ(0, trained.train(source));
    std::string blob;
    ASSERT_EQ(0, trained.serialize(&blob));

    // Populate the pointer cache with a different layout before replacing it.
    ASSERT_EQ(0, restored.init(meta, centered_params));
    ASSERT_EQ(0, restored.train_for_encoding(source, 1));
    EXPECT_NE(0, restored.deserialize(nullptr, blob.size()));
    ASSERT_EQ(0, restored.deserialize(blob));

    std::vector<uint8_t> code_a(trained.quantized_datapoint_vector_length());
    std::vector<uint8_t> code_b(restored.quantized_datapoint_vector_length());
    trained.quantize_data(sample.data(), code_a.data());
    restored.quantize_data(sample.data(), code_b.data());
    EXPECT_EQ(code_a, code_b);
  };

  PqInt8Quantizer pq8_a, pq8_b;
  PqInt4Quantizer pq4_a, pq4_b;
  PqFastQuantizer fast_a, fast_b;
  check(pq8_a, pq8_b);
  check(pq4_a, pq4_b);
  check(fast_a, fast_b);
}

TEST(PqTrainingSamples, BufferedOpqFitRowsAdaptsToTightBudget) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(32 * 1024 * 1024));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  // Directly verify OpqRotator::fit_rows shrinks its pair tiles below the old
  // hardcoded 512 KiB (2 * 256 KiB) allocation when pool headroom is 384 KiB.
  constexpr size_t kDim = 16;
  constexpr size_t kRows = 8192;  // 512 KiB per side > 256 KiB cap
  OpqRotator::Pointer rotator;
  ASSERT_EQ(0, OpqRotator::create_for_training(kDim, &rotator));
  {
    ailego::MemoryReservation pressure;
    const size_t used = pool.used();
    constexpr size_t kHeadroom = 384 * 1024;
    ASSERT_GT(pool.capacity(), used + kHeadroom);
    pressure.add(pool.capacity() - used - kHeadroom);
    size_t max_tile_seen = 0;
    const int ret = rotator->fit_rows(
        kRows, [&](size_t first, size_t count, float *x, float *x_hat) {
          max_tile_seen = std::max(max_tile_seen, count);
          for (size_t i = 0; i < count; ++i) {
            for (size_t d = 0; d < kDim; ++d) {
              const float v = float(((first + i) + d) % 17) * 0.1f;
              x[i * kDim + d] = v;
              x_hat[i * kDim + d] = v;
            }
          }
          return 0;
        });
    ASSERT_EQ(0, ret);
    // 2 * max_tile_seen * kDim * sizeof(float) must stay well below 384 KiB.
    EXPECT_LT(2 * max_tile_seen * kDim * sizeof(float), kHeadroom);
  }
}

TEST(PqTrainingSamples, RejectsUnknownCountAndFp16OpqBlob) {
  auto source = MakeSource<IndexMeta::DT_FP32>(64, 16);
  auto unknown = std::make_shared<FailingHolder>(source);
  unknown->reported_count = static_cast<size_t>(-1);
  EXPECT_EQ(core::IndexError_InvalidArgument,
            CollectPqTrainingSamplesTo(
                unknown, 16, source->element_size(),
                [](size_t, const void *) { return 0; }));

  IndexMeta meta(IndexMeta::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", uint32_t{4});
  params.set("thread_count", uint32_t{1});
  params.set("rotate_type", std::string("opq"));
  params.set("opq_iter", uint32_t{1});
  params.set("opq_pq_iter", uint32_t{1});

  auto check_reject = [&](auto &quantizer) {
    ASSERT_EQ(0, quantizer.init(meta, params));
    EXPECT_EQ(kErrUnsupported, quantizer.train(unknown));
    ASSERT_EQ(0, quantizer.train(source));
    std::string blob;
    ASSERT_EQ(0, quantizer.serialize(&blob));
    // Rewrite input_data_type in the PQ payload header to kFp16 while keeping
    // rotate_type == kOpq: deserialize must reject FP16 + OPQ.
    // Payload layout: [QuantizerSerHeader(24)][u32,u32,u32,u32,u8,u8(dtype),u8(rot),u8]
    ASSERT_GT(blob.size(), sizeof(QuantizerSerHeader) + 18);
    blob[sizeof(QuantizerSerHeader) + 17] =
        static_cast<char>(DataType::kFp16);
    EXPECT_EQ(kErrUnsupported, quantizer.deserialize(blob));
  };

  PqInt8Quantizer pq8;
  PqInt4Quantizer pq4;
  PqFastQuantizer fast_pq4;
  check_reject(pq8);
  check_reject(pq4);
  check_reject(fast_pq4);
}

TEST(PqTrainingSamples, Pq8L2RestoresWithoutCosineTables) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(32 * 1024 * 1024));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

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

TEST(PqTrainingSamples, SetBudgetMemoryRollsBackMidMigrationAndPreservesModel) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(32 * 1024 * 1024));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr size_t kDim = 64;
  constexpr uint32_t kChunks = 8;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", kChunks);
  params.set("thread_count", uint32_t{1});
  params.set("rotate_type", std::string("opq"));
  params.set("opq_iter", uint32_t{1});
  params.set("opq_pq_iter", uint32_t{1});
  params.set("precompute_sdc", false);

  auto source = MakeSource<IndexMeta::DT_FP32>(128, kDim);
  std::array<float, kDim> vec_a{}, vec_b{};
  for (size_t i = 0; i < kDim; ++i) {
    vec_a[i] = static_cast<float>(i + 1) * 0.1f;
    vec_b[i] = static_cast<float>(kDim - i) * 0.05f;
  }

  auto verify = [&](auto &quantizer, size_t codebook_and_tables_bytes,
                    size_t cache_bytes, bool has_dp_dp) {
    ASSERT_FALSE(quantizer.budget_memory());
    ASSERT_EQ(0, quantizer.init(meta, params));
    ASSERT_EQ(0, quantizer.train(source));

    std::vector<uint8_t> code_a(quantizer.quantized_datapoint_vector_length());
    std::vector<uint8_t> code_b(quantizer.quantized_datapoint_vector_length());
    std::vector<uint8_t> query_lut(quantizer.quantized_query_vector_length());
    quantizer.quantize_data(vec_a.data(), code_a.data());
    quantizer.quantize_data(vec_b.data(), code_b.data());
    quantizer.quantize_query(vec_a.data(), query_lut.data());
    const float expected_dp_dp =
        has_dp_dp ? quantizer.calc_distance_dp_dp(code_a.data(), code_b.data())
                  : 0.0f;
    std::string expected_blob;
    ASSERT_EQ(0, quantizer.serialize(&expected_blob));

    auto check_intact = [&] {
      EXPECT_FALSE(quantizer.budget_memory());
      std::vector<uint8_t> got_a(quantizer.quantized_datapoint_vector_length());
      std::vector<uint8_t> got_b(quantizer.quantized_datapoint_vector_length());
      std::vector<uint8_t> got_lut(quantizer.quantized_query_vector_length());
      quantizer.quantize_data(vec_a.data(), got_a.data());
      quantizer.quantize_data(vec_b.data(), got_b.data());
      quantizer.quantize_query(vec_a.data(), got_lut.data());
      EXPECT_EQ(code_a, got_a);
      EXPECT_EQ(code_b, got_b);
      EXPECT_EQ(query_lut, got_lut);
      if (has_dp_dp) {
        EXPECT_FLOAT_EQ(
            expected_dp_dp,
            quantizer.calc_distance_dp_dp(got_a.data(), got_b.data()));
      }
      std::string got_blob;
      ASSERT_EQ(0, quantizer.serialize(&got_blob));
      EXPECT_EQ(expected_blob, got_blob);
    };

    // Failure point 1: codebook copy fits, centroid_ptrs_cache_ fails.
    {
      ailego::MemoryReservation filler;
      const size_t headroom = codebook_and_tables_bytes + 128;
      ASSERT_GT(pool.capacity(), pool.used() + headroom);
      filler.add(pool.capacity() - pool.used() - headroom);
      EXPECT_EQ(core::IndexError_NoMemory, quantizer.set_budget_memory(true));
    }
    check_intact();

    // Failure point 2: codebook + centroid_ptrs_cache_ fit, OPQ matrix
    // (64*64*4 = 16 KiB) fails mid-migration.
    {
      ailego::MemoryReservation filler;
      const size_t headroom = codebook_and_tables_bytes + cache_bytes + 4096;
      ASSERT_GT(pool.capacity(), pool.used() + headroom);
      filler.add(pool.capacity() - pool.used() - headroom);
      EXPECT_EQ(core::IndexError_NoMemory, quantizer.set_budget_memory(true));
    }
    check_intact();

    // With full headroom, migration succeeds and preserves model semantics.
    ASSERT_EQ(0, quantizer.set_budget_memory(true));
    EXPECT_TRUE(quantizer.budget_memory());
    std::vector<uint8_t> migrated_a(
        quantizer.quantized_datapoint_vector_length());
    std::vector<uint8_t> migrated_lut(quantizer.quantized_query_vector_length());
    quantizer.quantize_data(vec_a.data(), migrated_a.data());
    quantizer.quantize_query(vec_a.data(), migrated_lut.data());
    EXPECT_EQ(code_a, migrated_a);
    EXPECT_EQ(query_lut, migrated_lut);
    std::string migrated_blob;
    ASSERT_EQ(0, quantizer.serialize(&migrated_blob));
    EXPECT_EQ(expected_blob, migrated_blob);
  };

  // PqFast: centroids = 8*16*8*4 = 4 KiB, cache ~ 1.2 KiB.
  {
    PqFastQuantizer fast;
    verify(fast, 4096, 2048, /*has_dp_dp=*/false);
  }
  // PqInt4: centroids = 4 KiB, dist_table = 8*16*16*4 = 8 KiB, cache ~ 1.2 KiB.
  {
    PqInt4Quantizer pq4;
    verify(pq4, 4096 + 8192, 2048, /*has_dp_dp=*/true);
  }
  // PqInt8 (precompute_sdc=false): centroids = 64*256*4 = 64 KiB,
  // cache = 8*256*8 = 16 KiB.
  {
    PqInt8Quantizer pq8;
    verify(pq8, 65536, 18 * 1024, /*has_dp_dp=*/true);
  }
}

TEST(PqTrainingSamples, BufferedTrainingBudgetsSamplingTablesForMmapSource) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(16 * 1024 * 1024));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  // Unbudgeted (MMAP-like) holder with more rows than limit so Fisher-Yates
  // allocates both selected and permutation tables.
  constexpr size_t kDim = 4;
  constexpr size_t kLimit = 4096;
  auto unbudgeted = MakeSource<IndexMeta::DT_FP32>(kLimit * 2, kDim);
  ASSERT_FALSE(core::ShouldBudgetWorkspace(unbudgeted.get()));

  {
    ailego::MemoryReservation filler;
    constexpr size_t kLowHeadroom = 4 * 1024;
    ASSERT_GT(pool.capacity(), pool.used() + kLowHeadroom);
    filler.add(pool.capacity() - pool.used() - kLowHeadroom);

    // Unbudgeted source + unbudgeted target: stays on heap and succeeds.
    size_t seen = 0;
    EXPECT_EQ(0, CollectPqTrainingSamplesTo(
                     unbudgeted, kLimit, kDim * sizeof(float),
                     [&](size_t, const void *) {
                       ++seen;
                       return 0;
                     },
                     /*budget_samples=*/false));
    EXPECT_EQ(kLimit, seen);

    // Paged training explicitly budgets sampling tables even for MMAP sources.
    EXPECT_THROW(
        CollectPqTrainingSamplesTo(
            unbudgeted, kLimit, kDim * sizeof(float),
            [](size_t, const void *) { return 0; }, /*budget_samples=*/true),
        std::bad_alloc);
  }
}

TEST(PqTrainingSamples,
     NonPagedSourceSamplingAndBorrowedPointersDecoupleFromTargetSolver) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(16 * 1024 * 1024));
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  auto reserve_all_except = [&](ailego::MemoryReservation *filler,
                                size_t remaining) {
    const size_t reserved = std::max(pool.used(), pool.committed());
    ASSERT_GT(pool.capacity(), reserved + remaining);
    filler->add(pool.capacity() - reserved - remaining);
  };

  class BudgetedStableHolder final : public core::IndexHolder,
                                     public core::StableVectorHolder {
   public:
    BudgetedStableHolder(size_t rows, size_t dim)
        : rows_(rows), dim_(dim), data_(std::make_shared<std::vector<float>>()) {
      data_->resize(rows * dim);
      for (size_t i = 0; i < data_->size(); ++i) {
        (*data_)[i] = static_cast<float>((i % 37) + 1) * 0.125f;
      }
    }
    class Iter final : public core::IndexHolder::Iterator {
     public:
      explicit Iter(const BudgetedStableHolder *owner) : owner_(owner) {}
      const void *data() const override {
        return owner_->data_->data() + pos_ * owner_->dim_;
      }
      bool is_valid() const override {
        return pos_ < owner_->rows_;
      }
      uint64_t key() const override {
        return pos_;
      }
      void next() override {
        ++pos_;
      }

     private:
      const BudgetedStableHolder *owner_;
      size_t pos_{0};
    };

    size_t count() const override {
      return rows_;
    }
    size_t dimension() const override {
      return dim_;
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DataType::DT_FP32;
    }
    size_t element_size() const override {
      return dim_ * sizeof(float);
    }
    bool multipass() const override {
      return true;
    }
    Iterator::Pointer create_iterator() override {
      return std::make_unique<Iter>(this);
    }
    int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
      *lifetime = data_;
      return 0;
    }
    bool budget_workspace() const override {
      return true;
    }
    bool budget_borrowed_tables() const override {
      return false;
    }

   private:
    size_t rows_;
    size_t dim_;
    std::shared_ptr<std::vector<float>> data_;
  };

  // 1) PQ8 borrowed-sample pointer table (rows_ * 8 = 64 KiB) is budgeted by
  //    source budget even when target codebook is on the normal heap.
  {
    constexpr size_t kRows = 8192;
    constexpr size_t kDim = 8;
    auto holder = std::make_shared<BudgetedStableHolder>(kRows, kDim);
    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    ailego::Params params;
    params.set("num_chunk", uint32_t{2});
    params.set("thread_count", uint32_t{1});
    params.set("precompute_sdc", false);
    PqInt8Quantizer pq8;
    ASSERT_EQ(0, pq8.set_budget_memory(false));
    ASSERT_EQ(0, pq8.init(meta, params));

    ailego::MemoryReservation filler;
    reserve_all_except(&filler, 32 * 1024);  // < 64 KiB pointer table
    EXPECT_EQ(core::IndexError_NoMemory, pq8.train(holder));
  }

  // 2) Budgeted source -> unbudgeted (MMAP) target with OPQ:
  //    - Below all_data (32 * 128 * 4 = 16 KiB): rejects in sampling copy.
  //    - Above all_data (64 KiB), below OPQ solver (4d^2 = 513 KiB):
  //      MMAP target succeeds while Buffer Pool target rejects at OPQ solver.
  {
    constexpr size_t kRows = 32;
    constexpr size_t kDim = 128;
    constexpr size_t kSampleBytes = kRows * kDim * sizeof(float);  // 16 KiB
    constexpr size_t kSolverBytes =
        (4 * kDim * kDim + kDim) * sizeof(double);  // ~513 KiB
    auto holder = std::make_shared<BudgetedStableHolder>(kRows, kDim);
    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    ailego::Params params;
    params.set("num_chunk", uint32_t{16});
    params.set("thread_count", uint32_t{1});
    params.set("rotate_type", std::string("opq"));
    params.set("opq_iter", uint32_t{1});
    params.set("opq_pq_iter", uint32_t{1});

    PqFastQuantizer mmap_target;
    ASSERT_EQ(0, mmap_target.set_budget_memory(false));
    ASSERT_EQ(0, mmap_target.init(meta, params));
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, kSampleBytes / 2);
      EXPECT_EQ(core::IndexError_NoMemory, mmap_target.train(holder));
    }
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, 256 * 1024);  // > all_data, < 513 KiB solver
      static_assert(256 * 1024 < kSolverBytes);
      EXPECT_EQ(0, mmap_target.train(holder));
    }

    PqFastQuantizer bp_target;
    ASSERT_EQ(0, bp_target.set_budget_memory(true));
    ASSERT_EQ(0, bp_target.init(meta, params));
    {
      ailego::MemoryReservation filler;
      reserve_all_except(&filler, 256 * 1024);  // > QR & all_data, < solver
      EXPECT_EQ(core::IndexError_NoMemory, bp_target.train(holder));
    }
  }
}

}  // namespace
}  // namespace zvec::turbo
