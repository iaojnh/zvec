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

#include <atomic>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_trainer.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/cluster/holder_cluster.h"
#include "utility/budgeted_input_policy.h"
#include "utility/ordinal_access_holder.h"
#include "utility/reservoir_sample_holder.h"
#include "utility/temporary_buffer_storage.h"

using zvec::ailego::Params;

namespace zvec {
namespace core {
namespace {

struct ClusterCalls {
  int holder_result{0};
  size_t holder_calls{0};
  size_t mount_calls{0};
  std::vector<float> values;
  std::vector<bool> init_budgets;
  std::vector<std::string> init_paths;
};

ClusterCalls calls;

// Record the actual trainer input independently of KMeans' implementation.
class RecordingHolderCluster : public IndexCluster, public HolderCluster {
 public:
  int init(const IndexMeta &, const Params &params) override {
    calls.init_budgets.push_back(params.get_as_bool(CLUSTER_BUDGET_WORKSPACE));
    calls.init_paths.push_back(
        params.get_as_string(CLUSTER_TRAINING_STORAGE_PATH));
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int reset() override {
    calls.values.clear();
    return 0;
  }
  int update(const Params &) override {
    return 0;
  }
  void suggest(uint32_t) override {}
  int mount(IndexFeatures::Pointer features) override {
    ++calls.mount_calls;
    mounted_features_ = features;
    calls.values.clear();
    for (size_t i = 0; i < features->count(); ++i) {
      append(features->element(i));
    }
    return 0;
  }
  int cluster(IndexThreads::Pointer, CentroidList &cents) override {
    if (calls.values.empty()) {
      return IndexError_InvalidArgument;
    }
    cents.emplace_back(&calls.values.front(), sizeof(float));
    cents.back().set_follows(calls.values.size());
    return 0;
  }
  int classify(IndexThreads::Pointer, CentroidList &cents) override {
    if (cents.empty() || !mounted_features_) return IndexError_NotImplemented;
    for (size_t i = 0; i < mounted_features_->count(); ++i) {
      cents[i % cents.size()].mutable_similars()->push_back(
          mounted_features_->element(i));
    }
    return 0;
  }
  int label(IndexThreads::Pointer, const CentroidList &,
            std::vector<uint32_t> *) override {
    return IndexError_NotImplemented;
  }
  int cluster_holder(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                     CentroidList &cents) override {
    ++calls.holder_calls;
    if (calls.holder_result != 0) {
      return calls.holder_result;
    }
    for (auto iter = holder->create_iterator(); iter->is_valid();
         iter->next()) {
      append(iter->data());
    }
    return cluster(std::move(threads), cents);
  }

 private:
  static void append(const void *data) {
    float value = 0.0f;
    std::memcpy(&value, data, sizeof(value));
    calls.values.push_back(value);
  }
  IndexFeatures::Pointer mounted_features_;
};

INDEX_FACTORY_REGISTER_CLUSTER(RecordingHolderCluster);

class TrainerTestHolder : public MultiPassIndexHolder<IndexMeta::DT_FP32> {
 public:
  TrainerTestHolder() : MultiPassIndexHolder(1) {
    for (uint32_t i = 0; i < 16; ++i) {
      zvec::ailego::NumericalVector<float> value(1);
      value[0] = static_cast<float>(i);
      emplace(i, std::move(value));
    }
  }
  size_t count() const override {
    return reported_count;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    ++iterator_calls;
    auto source = MultiPassIndexHolder::create_iterator();
    if (failed_row == std::numeric_limits<size_t>::max()) return source;
    return std::make_unique<ReadErrorIterator>(std::move(source), failed_row);
  }
  size_t reported_count{16};
  size_t iterator_calls{0};
  size_t failed_row{std::numeric_limits<size_t>::max()};

 private:
  class ReadErrorIterator : public IndexHolder::Iterator {
   public:
    ReadErrorIterator(Pointer source, size_t failed_row)
        : source_(std::move(source)), failed_row_(failed_row) {}
    const void *data() const override {
      return source_->data();
    }
    bool is_valid() const override {
      return status() == 0 && source_->is_valid();
    }
    int status() const override {
      return row_ == failed_row_ ? IndexError_ReadData : 0;
    }
    uint64_t key() const override {
      return source_->key();
    }
    void next() override {
      ++row_;
      source_->next();
    }

   private:
    Pointer source_;
    const size_t failed_row_;
    size_t row_{0};
  };
};

class StratifiedTrainerInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    calls = {};
  }
  IndexTrainer::Pointer make_trainer(uint32_t sample_count,
                                     float ratio = 0.0f) {
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    Params params;
    params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "1");
    params.set(STRATIFIED_TRAINER_CLASS_NAME, "RecordingHolderCluster");
    params.set(STRATIFIED_TRAINER_SAMPLE_COUNT, sample_count);
    params.set(STRATIFIED_TRAINER_SAMPLE_RATIO, ratio);
    EXPECT_NE(nullptr, trainer);
    if (trainer) {
      EXPECT_EQ(0, trainer->init(IndexMeta(IndexMeta::DT_FP32, 1), params));
    }
    return trainer;
  }
  IndexThreads::Pointer threads =
      std::make_shared<SingleQueueIndexThreads>(1, false);
};

TEST_F(StratifiedTrainerInputTest, FullSamplesUseHolderAndPreserveOrder) {
  for (uint32_t sample_count : {0u, 16u, 32u}) {
    SCOPED_TRACE(sample_count);
    calls = {};
    auto trainer = make_trainer(sample_count);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    ASSERT_EQ(0, trainer->train(threads, holder));
    EXPECT_EQ(1u, calls.holder_calls);
    EXPECT_EQ(0u, calls.mount_calls);
    EXPECT_EQ(16u, trainer->stats().trained_count());
    ASSERT_EQ(16u, calls.values.size());
    for (size_t i = 0; i < calls.values.size(); ++i) {
      EXPECT_FLOAT_EQ(static_cast<float>(i), calls.values[i]);
    }
  }
}

TEST_F(StratifiedTrainerInputTest, SamplingKeepsTheReservoirSequence) {
  for (bool use_ratio : {false, true}) {
    SCOPED_TRACE(use_ratio);
    calls = {};
    auto trainer = make_trainer(use_ratio ? 0u : 4u, use_ratio ? 0.25f : 0.0f);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    SampleIndexFeatures<CompactIndexFeatures> expected(
        IndexMeta(IndexMeta::DT_FP32, 1), 4);
    for (auto iter = holder->create_iterator(); iter->is_valid();
         iter->next()) {
      expected.emplace(iter->data());
    }
    ASSERT_EQ(0, trainer->train(threads, holder));
    EXPECT_EQ(0u, calls.holder_calls);
    EXPECT_EQ(1u, calls.mount_calls);
    EXPECT_EQ(4u, trainer->stats().trained_count());
    ASSERT_EQ(expected.count(), calls.values.size());
    for (size_t i = 0; i < calls.values.size(); ++i) {
      float value = 0.0f;
      std::memcpy(&value, expected.element(i), sizeof(value));
      EXPECT_FLOAT_EQ(value, calls.values[i]);
    }
  }
}

TEST_F(StratifiedTrainerInputTest, UnsupportedHolderFallsBackButErrorsDoNot) {
  for (int result : {IndexError_NotImplemented, IndexError_InvalidArgument,
                     IndexError_NoMemory}) {
    SCOPED_TRACE(result);
    calls = {};
    calls.holder_result = result;
    auto trainer = make_trainer(32);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    const bool fallback = result == IndexError_NotImplemented;
    EXPECT_EQ(fallback ? 0 : result, trainer->train(threads, holder));
    EXPECT_EQ(1u, calls.holder_calls);
    EXPECT_EQ(fallback ? 1u : 0u, calls.mount_calls);
    EXPECT_EQ(fallback ? 1u : 0u, holder->iterator_calls);
    if (fallback) {
      EXPECT_EQ(16u, trainer->stats().trained_count());
    }
  }
}

TEST_F(StratifiedTrainerInputTest, UnknownSizeMaterializesActualSampleCount) {
  for (uint32_t sample_count : {0u, 4u, 32u}) {
    SCOPED_TRACE(sample_count);
    calls = {};
    auto trainer = make_trainer(sample_count);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    holder->reported_count = std::numeric_limits<size_t>::max();
    ASSERT_EQ(0, trainer->train(threads, holder));
    EXPECT_EQ(0u, calls.holder_calls);
    EXPECT_EQ(1u, calls.mount_calls);
    EXPECT_EQ(sample_count == 4u ? 4u : 16u, trainer->stats().trained_count());
  }
}

TEST_F(StratifiedTrainerInputTest, FailedInputNeverMountsPartialSamples) {
  class FailingHolder : public TrainerTestHolder {
   public:
    explicit FailingHolder(bool fail_on_next) : fail_on_next_(fail_on_next) {}
    IndexHolder::Iterator::Pointer create_iterator() override {
      class FailingRow : public IndexHolder::Iterator {
       public:
        explicit FailingRow(bool fail_on_next) : fail_on_next_(fail_on_next) {}
        bool is_valid() const override {
          return status_ == 0;
        }
        const void *data() const override {
          if (!fail_on_next_) {
            status_ = IndexError_Canceled;
            return nullptr;
          }
          return &value_;
        }
        uint64_t key() const override {
          return 0;
        }
        void next() override {
          status_ = IndexError_ReadData;
        }
        int status() const override {
          return status_;
        }

       private:
        bool fail_on_next_;
        mutable int status_{0};
        float value_{1.0f};
      };
      return std::make_unique<FailingRow>(fail_on_next_);
    }

   private:
    bool fail_on_next_;
  };

  for (uint32_t sample_count : {0u, 4u}) {
    for (bool fail_on_next : {false, true}) {
      SCOPED_TRACE(sample_count);
      SCOPED_TRACE(fail_on_next);
      calls = {};
      calls.holder_result = IndexError_NotImplemented;
      auto trainer = make_trainer(sample_count);
      auto source = std::make_shared<FailingHolder>(fail_on_next);
      ASSERT_NE(nullptr, trainer);
      EXPECT_EQ(fail_on_next ? IndexError_ReadData : IndexError_Canceled,
                trainer->train(threads, source));
      EXPECT_EQ(0u, calls.mount_calls);
      EXPECT_EQ(0u, trainer->stats().trained_count());
      EXPECT_EQ(0,
                trainer->train(threads, std::make_shared<TrainerTestHolder>()));
      EXPECT_EQ(1u, calls.mount_calls);
    }
  }
}

TEST_F(StratifiedTrainerInputTest, FullRatiosAvoidOverflowAndUseHolder) {
  for (float ratio : {1.0f, 2.0f, std::numeric_limits<float>::max()}) {
    SCOPED_TRACE(ratio);
    calls = {};
    auto trainer = make_trainer(0, ratio);
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0,
              trainer->train(threads, std::make_shared<TrainerTestHolder>()));
    EXPECT_EQ(1u, calls.holder_calls);
    EXPECT_EQ(0u, calls.mount_calls);
    EXPECT_EQ(16u, trainer->stats().trained_count());
  }
}

TEST_F(StratifiedTrainerInputTest, InvalidRatiosDoNotConsumeInput) {
  for (float ratio : {-1.0f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(ratio);
    auto trainer = make_trainer(0, ratio);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    EXPECT_EQ(IndexError_InvalidArgument, trainer->train(threads, holder));
    EXPECT_EQ(0u, holder->iterator_calls);
  }
  auto trainer = make_trainer(4, 0.25f);
  ASSERT_NE(nullptr, trainer);
  auto holder = std::make_shared<TrainerTestHolder>();
  holder->reported_count = std::numeric_limits<size_t>::max();
  EXPECT_EQ(IndexError_InvalidArgument, trainer->train(threads, holder));
  EXPECT_EQ(0u, holder->iterator_calls);
  EXPECT_EQ(0u, calls.holder_calls);
  EXPECT_EQ(0u, calls.mount_calls);
}

TEST_F(StratifiedTrainerInputTest, MaterializationPropagatesReadErrors) {
  for (uint32_t sample_count : {0u, 4u}) {
    for (size_t failed_row : {0u, 15u}) {
      SCOPED_TRACE(sample_count);
      SCOPED_TRACE(failed_row);
      calls = {};
      auto trainer = make_trainer(sample_count);
      ASSERT_NE(nullptr, trainer);
      auto holder = std::make_shared<TrainerTestHolder>();
      holder->reported_count = std::numeric_limits<size_t>::max();
      holder->failed_row = failed_row;
      EXPECT_EQ(IndexError_ReadData, trainer->train(threads, holder));
      EXPECT_EQ(0u, calls.mount_calls);
      EXPECT_EQ(0u, trainer->stats().trained_count());
    }
  }
}

TEST_F(StratifiedTrainerInputTest, OptKmeansHolderClusterPropagatesReadErrors) {
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "2");
  params.set(STRATIFIED_TRAINER_CLASS_NAME, "OptKmeansCluster");
  for (size_t failed_row : {0u, 15u}) {
    SCOPED_TRACE(failed_row);
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0, trainer->init(meta, params));
    auto holder = std::make_shared<TrainerTestHolder>();
    holder->failed_row = failed_row;
    EXPECT_EQ(IndexError_ReadData, trainer->train(threads, holder));
  }
}

TEST_F(StratifiedTrainerInputTest, KmeansFailuresLeaveSeedsRetryable) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  auto *stream = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, stream);
  Params params;
  params.set(CLUSTER_BUDGET_WORKSPACE, true);
  ASSERT_EQ(0, cluster->init(meta, params));
  auto input = std::make_shared<TrainerTestHolder>();
  const float seed = 1;
  IndexCluster::CentroidList centers;
  centers.emplace_back(&seed, sizeof(seed));
  ASSERT_EQ(0, pool.init(32u << 20));
  {
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - 1);
    EXPECT_EQ(IndexError_NoMemory,
              stream->cluster_holder(threads, input, centers));
    EXPECT_FLOAT_EQ(seed, centers.front().vector<float>()[0]);
  }
  for (size_t row : {0u, 15u, 16u}) {
    input->failed_row = row;
    const size_t before = input->iterator_calls;
    EXPECT_EQ(IndexError_ReadData,
              stream->cluster_holder(threads, input, centers));
    EXPECT_EQ(before + 1, input->iterator_calls);
    EXPECT_FLOAT_EQ(seed, centers.front().vector<float>()[0]);
    EXPECT_EQ(0u, centers.front().follows());
  }
  input->failed_row = std::numeric_limits<size_t>::max();
  ASSERT_EQ(0, stream->cluster_holder(threads, input, centers));
  EXPECT_FLOAT_EQ(7.5f, centers.front().vector<float>()[0]);
  EXPECT_EQ(16u, centers.front().follows());
}

TEST(StratifiedTrainerLoad, OwnsCentroidsWithoutTemporaryStorage) {
  const std::filesystem::path root = "stratified-readonly-load";
  std::filesystem::create_directories(root);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(root); });
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore_budget =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  const std::string file = (root / "model").string();
  const IndexMeta meta(IndexMeta::DT_FP32, 512);
  std::vector<float> row(meta.dimension());
  IndexCluster::CentroidList centroids;
  for (size_t i = 0; i < 64; ++i) {
    row.front() = static_cast<float>(i);
    centroids.emplace_back(row.data(), meta.element_size());
  }
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->init({}));
  ASSERT_EQ(0, dumper->create(file));
  ASSERT_EQ(0, IndexHelper::SerializeToDumper(meta, dumper.get()));
  ASSERT_EQ(0, IndexCluster::Dump(meta, centroids, dumper));
  ASSERT_EQ(0, dumper->close());

  const std::string buffered_file = (root / "buffered-model").string();
  {
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(buffered_file, true));
    ASSERT_EQ(0, IndexHelper::SerializeToStorage(meta, storage.get()));
    IndexBundle::Pointer bundle;
    ASSERT_EQ(0, IndexCluster::Serialize(meta, centroids, &bundle));
    for (const auto &[name, blob] : bundle->all()) {
      ASSERT_EQ(0, storage->append(name, blob.size()));
      auto segment = storage->get(name);
      ASSERT_NE(nullptr, segment);
      ASSERT_EQ(blob.size(), segment->write(0, blob.buffer(), blob.size()));
    }
    ASSERT_EQ(0, storage->close());
  }

  for (const char *backend : {"MMapFileReadStorage", "BufferStorage"}) {
    SCOPED_TRACE(backend);
    auto storage = IndexFactory::CreateStorage(backend);
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(std::strcmp(backend, "BufferStorage") == 0
                                   ? buffered_file
                                   : file,
                               false));
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0, trainer->load(storage));
    ASSERT_EQ(0, storage->close());
    auto model = trainer->indexes();
    ASSERT_NE(nullptr, model);
    IndexCluster::CentroidList loaded;
    ASSERT_EQ(0, IndexCluster::Deserialize(meta, std::move(model), &loaded));
    ASSERT_EQ(centroids.size(), loaded.size());
    for (size_t i = 0; i < loaded.size(); ++i) {
      ASSERT_EQ(meta.element_size(), loaded[i].size());
      std::memcpy(row.data(), loaded[i].feature(), meta.element_size());
      EXPECT_EQ(static_cast<float>(i), row.front());
    }
  }
}

TEST(StratifiedTrainerBudgetRestore,
     FallbackRestoresClusterBudgetPolicyForOptKmeansAndTwoLevelStratified) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  auto restore_pool =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr size_t kDim = 256;
  constexpr size_t kRows = 64;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());

  struct PolicyTestHolder : MultiPassIndexHolder<IndexMeta::DT_FP32>,
                            BudgetedInputPolicy {
    explicit PolicyTestHolder(size_t dim) : MultiPassIndexHolder(dim) {}
    bool budget_workspace() const override {
      return budgeted;
    }
    bool budgeted = false;
  };
  auto input = std::make_shared<PolicyTestHolder>(kDim);
  for (size_t i = 0; i < kRows; ++i) {
    ailego::NumericalVector<float> row(kDim);
    for (size_t d = 0; d < kDim; ++d)
      row[d] = static_cast<float>(i + 1) * 0.5f + static_cast<float>(d) / 16;
    input->emplace(i, std::move(row));
  }

  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  for (bool two_levels : {false, true}) {
    SCOPED_TRACE(two_levels);
    ailego::Params params;
    params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, two_levels ? "2*4" : "8");
    params.set(STRATIFIED_TRAINER_CLASS_NAME, "OptKmeansCluster");
    if (!two_levels) params.set(STRATIFIED_TRAINER_SAMPLE_COUNT, 32u);
    params.set(CLUSTER_BUDGET_WORKSPACE, false);
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0, trainer->init(meta, params));

    // Leave room for the samples and only 16 KiB of clustering workspace.
    auto train = [&](bool budgeted, size_t bytes, int expected) {
      input->budgeted = budgeted;
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.available(), bytes);
      filler.add(pool.available() - bytes);
      EXPECT_EQ(expected, trainer->train(threads, input));
    };
    train(true, (two_levels ? 80UL : 48UL) << 10, IndexError_NoMemory);
    // Retry with the original heap policy, including sub-clusters.
    train(false, 4UL << 10, 0);
  }
}

TEST(StratifiedTrainerBudgetRestore,
     TwoLevelStratifiedForwardsBudgetAndTrainingStoragePath) {
  calls = {};
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(1);
  for (size_t i = 0; i < 8; ++i) {
    ailego::NumericalVector<float> row(1);
    row[0] = static_cast<float>(i);
    input->emplace(i, std::move(row));
  }

  Params params;
  params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "2*2");
  params.set(STRATIFIED_TRAINER_CLASS_NAME,
             "RecordingHolderCluster*RecordingHolderCluster");
  params.set(CLUSTER_BUDGET_WORKSPACE, true);
  params.set(CLUSTER_TRAINING_STORAGE_PATH, std::string("./two-level-scratch"));

  auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, trainer);
  ASSERT_EQ(0, trainer->init(meta, params));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  ASSERT_EQ(0, trainer->train(threads, input));
  // First level + at least one second-level sub-cluster initialized.
  ASSERT_GE(calls.init_budgets.size(), 2u);
  ASSERT_EQ(calls.init_budgets.size(), calls.init_paths.size());
  for (size_t i = 0; i < calls.init_budgets.size(); ++i) {
    EXPECT_TRUE(calls.init_budgets[i]);
    EXPECT_EQ("./two-level-scratch", calls.init_paths[i]);
  }
}

TEST(ReservoirSampleHolderTest,
     OrdinalFastPathMatchesMaterializedAndPreservesErrorSemantics) {
  class OrdinalTestHolder final : public IndexHolder,
                                  public OrdinalAccessHolder {
   public:
    OrdinalTestHolder(size_t count, size_t dim) : dim_(dim) {
      rows_.resize(count * dim);
      for (size_t i = 0; i < count; ++i) {
        for (size_t d = 0; d < dim; ++d) {
          rows_[i * dim + d] = static_cast<float>(i * 100 + d);
        }
      }
    }

    size_t count() const override {
      return rows_.size() / dim_;
    }
    size_t dimension() const override {
      return dim_;
    }
    size_t element_size() const override {
      return dim_ * sizeof(float);
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DT_FP32;
    }
    bool multipass() const override {
      return true;
    }

    int create_ordinal_reader(Reader::Pointer *out) override {
      ++reader_calls;
      if (reader_error != 0) return reader_error;
      class DirectReader : public Reader {
       public:
        explicit DirectReader(const OrdinalTestHolder *owner) : owner_(owner) {}
        int read(size_t ordinal, uint64_t *key, const void **data) override {
          if (ordinal >= owner_->count()) return IndexError_OutOfRange;
          *key = ordinal;
          *data = owner_->rows_.data() + ordinal * owner_->dim_;
          return 0;
        }
        void reset() override {}

       private:
        const OrdinalTestHolder *owner_;
      };
      *out = std::make_unique<DirectReader>(this);
      return 0;
    }

    int create_sequential_iterator(
        IndexHolder::Iterator::Pointer *out) override {
      *out = create_iterator();
      return *out ? 0 : IndexError_NoMemory;
    }

    Iterator::Pointer create_iterator() override {
      ++iterator_calls;
      class Iter : public Iterator {
       public:
        explicit Iter(const OrdinalTestHolder *owner) : owner_(owner) {}
        const void *data() const override {
          if (pos_ == owner_->fail_row) {
            status_ = IndexError_ReadData;
            return nullptr;
          }
          return owner_->rows_.data() + pos_ * owner_->dim_;
        }
        uint64_t key() const override {
          return pos_;
        }
        bool is_valid() const override {
          return status_ == 0 && pos_ < owner_->count();
        }
        int status() const override {
          return status_;
        }
        void next() override {
          ++pos_;
        }

       private:
        const OrdinalTestHolder *owner_;
        size_t pos_{0};
        mutable int status_{0};
      };
      return std::make_unique<Iter>(this);
    }

    size_t dim_;
    std::vector<float> rows_;
    int reader_error{0};
    size_t fail_row{std::numeric_limits<size_t>::max()};
    size_t reader_calls{0};
    size_t iterator_calls{0};
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  auto restore_pool =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr size_t kRows = 200;
  constexpr size_t kDim = 8;
  constexpr size_t kSample = 32;

  // 1. Reader creation OOM propagates immediately without consuming input.
  auto oom_src = std::make_shared<OrdinalTestHolder>(kRows, kDim);
  oom_src->reader_error = IndexError_NoMemory;
  IndexHolder::Pointer sample;
  EXPECT_EQ(IndexError_NoMemory,
            CreateReservoirSampleHolder(oom_src, kSample, "", &sample));
  EXPECT_EQ(0u, oom_src->iterator_calls);
  EXPECT_EQ(nullptr, sample);

  // Retry after clearing OOM succeeds cleanly via ordinal view.
  oom_src->reader_error = 0;
#if !defined(_WIN32)
  static std::atomic<size_t> temp_files_created{0};
  temp_files_created.store(0);
  auto *prev_hook = TemporaryBufferStorage::before_early_unlink_hook();
  TemporaryBufferStorage::before_early_unlink_hook() =
      +[](int, const std::string &, const std::string &) {
        temp_files_created.fetch_add(1, std::memory_order_relaxed);
      };
  auto restore_hook = ailego::ScopeGuard::Make(
      [&] { TemporaryBufferStorage::before_early_unlink_hook() = prev_hook; });
#endif
  ASSERT_EQ(0, CreateReservoirSampleHolder(oom_src, kSample, "", &sample));
  ASSERT_NE(nullptr, sample);
  EXPECT_EQ(kSample, sample->count());
  EXPECT_TRUE(ShouldBudgetWorkspace(sample.get()));
#if !defined(_WIN32)
  EXPECT_EQ(0u, temp_files_created.load());
#endif

  // 2. Ordinal NotImplemented falls back to materialization in a single pass.
  auto fallback_src = std::make_shared<OrdinalTestHolder>(kRows, kDim);
  fallback_src->reader_error = IndexError_NotImplemented;
  IndexHolder::Pointer materialized;
  ASSERT_EQ(
      0, CreateReservoirSampleHolder(fallback_src, kSample, "", &materialized));
  ASSERT_NE(nullptr, materialized);
  EXPECT_EQ(1u, fallback_src->iterator_calls);
  EXPECT_TRUE(ShouldBudgetWorkspace(materialized.get()));
#if !defined(_WIN32)
  EXPECT_GE(temp_files_created.load(), 1u);
#endif

  // 3. Ordinal and materialized samples match row-for-row via both iterator
  //    and ordinal reader.
  auto it_ord = sample->create_iterator();
  auto it_mat = materialized->create_iterator();
  auto *ord_access = dynamic_cast<OrdinalAccessHolder *>(sample.get());
  ASSERT_NE(nullptr, ord_access);
  OrdinalAccessHolder::Reader::Pointer ord_reader;
  ASSERT_EQ(0, ord_access->create_ordinal_reader(&ord_reader));
  for (size_t i = 0; i < kSample; ++i, it_ord->next(), it_mat->next()) {
    ASSERT_TRUE(it_ord->is_valid());
    ASSERT_TRUE(it_mat->is_valid());
    EXPECT_EQ(
        0, std::memcmp(it_ord->data(), it_mat->data(), kDim * sizeof(float)));
    uint64_t key = 0;
    const void *row = nullptr;
    ASSERT_EQ(0, ord_reader->read(i, &key, &row));
    EXPECT_EQ(i, key);
    EXPECT_EQ(0, std::memcmp(row, it_mat->data(), kDim * sizeof(float)));
  }
  EXPECT_FALSE(it_ord->is_valid());
  EXPECT_FALSE(it_mat->is_valid());

  // 4. An unselected row's read error is never masked on the ordinal path.
  std::set<size_t> selected_rows;
  for (size_t i = 0; i < kSample; ++i) {
    uint64_t key = 0;
    const void *row = nullptr;
    ASSERT_EQ(0, ord_reader->read(i, &key, &row));
    selected_rows.insert(
        static_cast<size_t>(static_cast<const float *>(row)[0]) / 100);
  }
  size_t unselected = kRows;
  for (size_t i = 0; i < kRows; ++i) {
    if (selected_rows.count(i) == 0) {
      unselected = i;
      break;
    }
  }
  ASSERT_LT(unselected, kRows);
  auto err_src = std::make_shared<OrdinalTestHolder>(kRows, kDim);
  err_src->fail_row = unselected;
  IndexHolder::Pointer failed_sample;
  EXPECT_EQ(IndexError_ReadData,
            CreateReservoirSampleHolder(err_src, kSample, "", &failed_sample));
  EXPECT_EQ(nullptr, failed_sample);
}

}  // namespace
}  // namespace core
}  // namespace zvec
