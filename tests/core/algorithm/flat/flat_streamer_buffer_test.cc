#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <ailego/utility/math_helper.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_memory.h>
#include <zvec/core/framework/index_segment_storage.h>
#include <zvec/core/framework/index_streamer.h>
#include "algorithm/flat/flat_streamer.h"
#include "tests/test_util.h"
#include "utility/paged_record_sort.h"
#include "utility/positioned_index_iterator.h"
#include "utility/temporary_buffer_storage.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

#if !defined(_WIN32)
#include <sys/resource.h>
#include <limits.h>
#include <signal.h>
#include <unistd.h>
#endif

namespace zvec::ailego {
struct VecBufferPoolTestPeer {
  static VectorPageTable &page_table(VecBufferPool &pool) {
    return pool.page_table_;
  }
};
}  // namespace zvec::ailego

using namespace zvec::core;
using namespace zvec::ailego;
using namespace std;

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

constexpr size_t static dim = 16;

class FlatStreamerTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;
  void hybrid_scale(std::vector<float> &dense_value,
                    std::vector<float> &sparse_value, float alpha_scale);

  static std::string dir_;
  static std::shared_ptr<IndexMeta> index_meta_ptr_;
};

std::string FlatStreamerTest::dir_("flat_streamer_buffer_test_dir/");
std::shared_ptr<IndexMeta> FlatStreamerTest::index_meta_ptr_;

void FlatStreamerTest::SetUp() {
  index_meta_ptr_.reset(new (std::nothrow)
                            IndexMeta(IndexMeta::DataType::DT_FP32, dim));
  index_meta_ptr_->set_metric("SquaredEuclidean", 0, Params());

  zvec::test_util::RemoveTestPath(dir_);
}

void FlatStreamerTest::TearDown() {
  zvec::test_util::RemoveTestPath(dir_);
}

TEST_F(FlatStreamerTest, SparsePositionsSurviveReopen) {
  auto &budget = PoolPayloadBudget::get_instance();
  const auto old_budget = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  auto restore =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(old_budget)); });
  const std::string path = dir_ + "sparse-cursor.index";
  constexpr size_t kDimension = 2;
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params{});
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, kDimension);
  static constexpr size_t count = 101;
  const auto key_at = [](size_t i) { return 7 + 5 * (count - 1 - i); };
  {
    auto storage = IndexFactory::CreateStorage("MMapFileStorage");
    auto flat = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, storage);
    ASSERT_NE(nullptr, flat);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, flat->init(meta, {}));
    ASSERT_EQ(0, flat->open(storage));
    auto context = flat->create_context();
    ASSERT_NE(nullptr, context);
    for (size_t i = 0; i < count; ++i) {
      const float row[kDimension] = {static_cast<float>(i),
                                     -static_cast<float>(i)};
      ASSERT_EQ(0, flat->add_impl(key_at(i), row, query_meta, context));
    }
    ASSERT_EQ(0, flat->flush(0));
    ASSERT_EQ(0, flat->close());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = IndexFactory::CreateStorage("BufferReadStorage");
  auto flat = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, flat);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  ASSERT_EQ(0, flat->init(meta, {}));
  ASSERT_EQ(0, flat->open(storage));
  auto provider = flat->create_provider();
  ASSERT_NE(nullptr, provider);
  auto iter = provider->create_iterator();
  auto *cursor = dynamic_cast<PositionedIndexIterator *>(iter.get());
  ASSERT_NE(nullptr, cursor);
  std::vector<uint64_t> positions;
  for (; iter->is_valid(); iter->next()) {
    ASSERT_EQ(key_at(positions.size()), iter->key());
    positions.push_back(cursor->position());
  }
  ASSERT_EQ(0, iter->status());
  ASSERT_EQ(count, positions.size());
  // Restore positions on a fresh cursor as the holder does at dump time.
  iter = provider->create_iterator();
  cursor = dynamic_cast<PositionedIndexIterator *>(iter.get());
  ASSERT_NE(nullptr, cursor);
  for (size_t bucket = 0; bucket < 16; ++bucket) {
    for (size_t rank = bucket; rank < count; rank += 16) {
      ASSERT_EQ(0, cursor->seek(positions[rank], rank));
      ASSERT_EQ(key_at(rank), iter->key());
      ASSERT_EQ(positions[rank], cursor->position());
      const auto *row = static_cast<const float *>(iter->data());
      ASSERT_NE(nullptr, row);
      ASSERT_EQ(static_cast<float>(rank), row[0]);
      ASSERT_EQ(-static_cast<float>(rank), row[1]);
    }
  }
}

TEST_F(FlatStreamerTest, TestLinearSearch) {
  PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL * 1024UL);
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearch", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearch", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}

TEST_F(FlatStreamerTest, TestLinearSearchBuffer) {
  PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL * 1024UL);
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearchBuffer", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearchBuffer", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}

TEST_F(FlatStreamerTest, TestLinearSearchBufferMMap) {
  PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL * 1024UL);
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearchBuffer", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearchBuffer", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}


TEST_F(FlatStreamerTest, TestLinearSearchWithLRU) {
  PoolPayloadBudget::get_instance().init(100 * 1024UL * 1024UL);
#ifdef __ANDROID__
  GTEST_SKIP()
      << "Skipped on Android: requires ~6GB memory/disk (emulator limit)";
#endif
  constexpr size_t static dim = 1600;
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  IndexMeta meta = IndexMeta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(0, write_streamer->init(meta, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/Test/LinearSearchWithLRU", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 50000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();


  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(meta, params));
  auto read_storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "/Test/LinearSearchWithLRU", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  ElapsedTime elapsed_time;
  for (size_t i = 0; i < 10; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}

TEST_F(FlatStreamerTest, TestLinearSearchMMap) {
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearchMMap", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearchMMap", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    for (size_t j = 0; j < dim; ++j) {
      const float *data = (float *)provider->get_vector(result1[0].key());
      EXPECT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  read_streamer->close();
  read_streamer.reset();
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;
}

namespace {

template <typename Func>
void WithTemporaryDirectory(const std::filesystem::path &path, Func run) {
#ifdef _WIN32
  static constexpr char kTempEnv[] = "TMP";
  auto set_temp = [](const char *value) {
    return _putenv_s(kTempEnv, value ? value : "");
  };
#else
  static constexpr char kTempEnv[] = "TMPDIR";
  auto set_temp = [](const char *value) {
    return value ? setenv(kTempEnv, value, 1) : unsetenv(kTempEnv);
  };
#endif
  const char *previous = std::getenv(kTempEnv);
  const bool had_previous = previous != nullptr;
  const std::string saved = had_previous ? previous : "";
  auto restore_temp = ScopeGuard::Make(
      [&] { EXPECT_EQ(0, set_temp(had_previous ? saved.c_str() : nullptr)); });
  ASSERT_EQ(0, set_temp(path.string().c_str()));
  run();
}

template <typename Func>
void WithInvalidTemporaryDirectory(const std::string &path, Func run) {
  const auto blocked = std::filesystem::absolute(path);
  ASSERT_TRUE(std::ofstream(blocked).good());
  WithTemporaryDirectory(blocked, [&] {
    std::error_code error;
    std::filesystem::temp_directory_path(error);
    ASSERT_TRUE(error);
    run();
  });
}

template <typename RowKey, typename SortedPosition>
void CheckFlatDump(const IndexStorage::Pointer &reader, uint32_t count,
                   size_t dimension, RowKey key_at,
                   SortedPosition position_at) {
  auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
  ASSERT_NE(nullptr, searcher);
  ASSERT_EQ(0, searcher->init({}));
  ASSERT_EQ(0, searcher->load(reader, nullptr));
  auto provider = searcher->create_provider();
  ASSERT_NE(nullptr, provider);
  EXPECT_EQ(count, provider->count());

  auto keys = reader->get(FLAT_SEGMENT_KEYS_SEG_ID);
  auto mapping = reader->get(FLAT_SEGMENT_MAPPING_SEG_ID);
  ASSERT_NE(nullptr, keys);
  ASSERT_NE(nullptr, mapping);
  IndexStorage::MemoryBlock key_data, mapping_data;
  const size_t key_bytes = count * sizeof(uint64_t);
  const size_t mapping_bytes = count * sizeof(uint32_t);
  ASSERT_EQ(key_bytes, keys->data_size());
  ASSERT_EQ(mapping_bytes, mapping->data_size());
  ASSERT_EQ(key_bytes, keys->read(0, key_data, key_bytes));
  ASSERT_EQ(mapping_bytes, mapping->read(0, mapping_data, mapping_bytes));
  ASSERT_NE(nullptr, key_data.data());
  ASSERT_NE(nullptr, mapping_data.data());
  const auto *stored_keys = static_cast<const uint64_t *>(key_data.data());
  const auto *positions = static_cast<const uint32_t *>(mapping_data.data());
  for (uint32_t i = 0; i < count; ++i) {
    EXPECT_EQ(key_at(i), stored_keys[i]);
    EXPECT_EQ(position_at(i), positions[i]);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(key_at(i), block));
    const auto *data = static_cast<const float *>(block.data());
    ASSERT_NE(nullptr, data);
    EXPECT_TRUE(std::all_of(data, data + dimension, [i](float v) {
      return v == static_cast<float>(i);
    }));
  }
}

template <typename Func>
void WithColdFlatDumpBudget(IndexStreamer &streamer, size_t working_memory,
                            Func run) {
  ASSERT_EQ(0, streamer.flush(0));
  auto &queue = BlockEvictionQueue::get_instance();
  for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(64UL << 20);
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t available = pool.available();
  ASSERT_GT(available, working_memory);
  const size_t held = available - working_memory;
  ASSERT_TRUE(pool.try_charge_external(held));
  const auto release = ScopeGuard::Make([&] { pool.release_external(held); });
  ASSERT_EQ(working_memory, pool.available());
  run();
}

struct FlatStorageFailure {
  size_t remaining_writes{0};
  size_t failure_count{0};
  size_t remaining_fetches{0};
  size_t fetch_count{0};
};

class FailingFlatSegment : public IndexStorage::Segment {
 public:
  FailingFlatSegment(Pointer segment,
                     std::shared_ptr<FlatStorageFailure> failure)
      : segment_(std::move(segment)), failure_(std::move(failure)) {}

  size_t data_size() const override {
    return segment_->data_size();
  }
  size_t data_offset() const override {
    return segment_->data_offset();
  }
  uint32_t data_crc() const override {
    return segment_->data_crc();
  }
  size_t padding_size() const override {
    return segment_->padding_size();
  }
  size_t capacity() const override {
    return segment_->capacity();
  }
  size_t fetch(size_t offset, void *data, size_t length) const override {
    ++failure_->fetch_count;
    fail_read_ =
        failure_->remaining_fetches != 0 && --failure_->remaining_fetches == 0;
    if (fail_read_) return 0;
    return segment_->fetch(offset, data, length);
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &block,
              size_t length) override {
    fail_read_ = false;
    return segment_->read(offset, block, length);
  }
  int read_error() const override {
    return fail_read_ ? IndexError_NoMemory : segment_->read_error();
  }
  size_t write(size_t offset, const void *data, size_t length) override {
    write_error_ = 0;
    if (failure_->remaining_writes != 0 && --failure_->remaining_writes == 0) {
      ++failure_->failure_count;
      write_error_ = IndexError_WriteData;
      return 0;
    }
    return segment_->write(offset, data, length);
  }
  int write_error() const override {
    return write_error_ != 0 ? write_error_ : segment_->write_error();
  }
  size_t resize(size_t size) override {
    return segment_->resize(size);
  }
  void update_data_crc(uint32_t crc) override {
    segment_->update_data_crc(crc);
  }
  Pointer clone() override {
    auto segment = segment_->clone();
    return segment ? std::make_shared<FailingFlatSegment>(segment, failure_)
                   : nullptr;
  }

 private:
  Pointer segment_;
  std::shared_ptr<FlatStorageFailure> failure_;
  mutable bool fail_read_{false};
  int write_error_{0};
};

class FailingFlatStorage : public IndexStorage {
 public:
  explicit FailingFlatStorage(IndexStorage::Pointer storage)
      : storage_(std::move(storage)),
        failure_(std::make_shared<FlatStorageFailure>()) {}

  int init(const Params &params) override {
    return storage_->init(params);
  }
  int cleanup() override {
    return storage_->cleanup();
  }
  int open(const std::string &path, bool create) override {
    return storage_->open(path, create);
  }
  int flush() override {
    return storage_->flush();
  }
  int close() override {
    return storage_->close();
  }
  int append(const std::string &id, size_t size) override {
    return storage_->append(id, size);
  }
  void refresh(uint64_t checkpoint) override {
    storage_->refresh(checkpoint);
  }
  uint64_t check_point() const override {
    return storage_->check_point();
  }
  Segment::Pointer get(const std::string &id, int level = -1) override {
    auto segment = storage_->get(id, level);
    return segment ? std::make_shared<FailingFlatSegment>(segment, failure_)
                   : nullptr;
  }
  bool has(const std::string &id) const override {
    return storage_->has(id);
  }
  uint32_t magic() const override {
    return storage_->magic();
  }
  MemoryBlock::MemoryBlockType memory_block_type() const override {
    return storage_->memory_block_type();
  }
  std::shared_ptr<VecBufferPool> vec_buffer_pool() const override {
    return storage_->vec_buffer_pool();
  }
  std::string file_path() const override {
    return storage_->file_path();
  }
  void fail_write(size_t ordinal) {
    failure_->remaining_writes = ordinal;
  }
  void fail_fetch(size_t ordinal) {
    failure_->remaining_fetches = ordinal;
  }
  size_t fetch_count() const {
    return failure_->fetch_count;
  }
  size_t failure_count() const {
    return failure_->failure_count;
  }

 private:
  IndexStorage::Pointer storage_;
  std::shared_ptr<FlatStorageFailure> failure_;
};

class FlatStreamerStorageFailureTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto &pool = PoolPayloadBudget::get_instance();
    previous_capacity_ = pool.capacity();
    ASSERT_EQ(0u, pool.used());
    ASSERT_EQ(0, pool.init(8 * 1024UL * 1024UL));
    zvec::test_util::RemoveTestPath(path_);
    auto backing = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_NE(nullptr, backing);
    storage_ = std::make_shared<FailingFlatStorage>(backing);
    ASSERT_EQ(0, storage_->init(Params()));
    ASSERT_EQ(0, storage_->open(path_ + "/index", true));
    IndexMeta meta(IndexMeta::DT_FP32, 4);
    meta.set_metric("SquaredEuclidean", 0, Params());
    entity_ = std::make_shared<FlatStreamerEntity>(stats_);
    *entity_->mutable_meta() = meta;
    entity_->set_block_vector_count(8);
    entity_->set_linear_list_count(1);
    entity_->set_segment_size(65536);
    ASSERT_EQ(0, entity_->open(storage_, meta));
  }

  void TearDown() override {
    if (entity_) {
      EXPECT_EQ(0, entity_->close());
      entity_.reset();
    }
    if (storage_) {
      EXPECT_EQ(0, storage_->close());
      storage_.reset();
    }
    zvec::test_util::RemoveTestPath(path_);
    auto &pool = PoolPayloadBudget::get_instance();
    EXPECT_EQ(0u, pool.used());
    EXPECT_EQ(0, pool.init(previous_capacity_));
  }

  std::string path_{"flat_streamer_write_failure_test_dir"};
  size_t previous_capacity_{0};
  IndexStreamer::Stats stats_;
  std::shared_ptr<FailingFlatStorage> storage_;
  std::shared_ptr<FlatStreamerEntity> entity_;
};

}  // namespace

#if !defined(_WIN32)
TEST_F(FlatStreamerTest, OpensExistingIndexViaShortPathFromDeepDirectory) {
  namespace fs = std::filesystem;
  const auto original_directory = fs::current_path();
  const auto source = original_directory / dir_ / "index";
  const auto deep_root = original_directory / dir_ / "deep";
  const size_t target_depth = PATH_MAX - 128;
  size_t depth = deep_root.native().size();
  if (depth >= target_depth) GTEST_SKIP() << "Test directory already too deep";
  ASSERT_TRUE(fs::create_directories(deep_root));

  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  const size_t dimension = std::max<size_t>(16384, kVectorPageSize);
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(FileHelper::PathToUtf8(source), true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension);
  std::vector<float> row(dimension, 7.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(0, row.data(), query_meta, context));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());

  const std::string relative_index(156, 'i');
  bool index_moved = false;
  const auto restore_directory = ScopeGuard::Make([&] {
    if (index_moved) EXPECT_EQ(0, unlink(relative_index.c_str()));
    std::error_code error;
    fs::current_path(original_directory, error);
    EXPECT_FALSE(error);
  });
  fs::current_path(deep_root);
  // Resolve each component relative to the current directory so the full path
  // is never passed to a system call while creating the fixture.
  while (depth + 1 < target_depth) {
    const std::string component(std::min<size_t>(200, target_depth - depth - 1),
                                'd');
    ASSERT_TRUE(fs::create_directory(component));
    fs::current_path(component);
    depth += component.size() + 1;
  }
  fs::rename(source, relative_index);
  index_moved = true;
  std::error_code error;
  EXPECT_FALSE(fs::exists(fs::current_path() / relative_index, error));
  ASSERT_EQ(std::errc::filename_too_long, error);
  ASSERT_TRUE(fs::is_regular_file(relative_index));

  for (bool writable : {false, true, false}) {
    ASSERT_EQ(0, storage->open(relative_index, writable));
    ASSERT_EQ(0, streamer->open(storage));
    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(0, block));
    EXPECT_EQ(
        0, std::memcmp(row.data(), block.data(), row.size() * sizeof(float)));
    block.reset();
    provider.reset();
    if (writable) {
      context = streamer->create_context();
      ASSERT_NE(nullptr, context);
      std::fill(row.begin(), row.end(), 9.0f);
      ASSERT_EQ(0,
                streamer->add_with_id_impl(0, row.data(), query_meta, context));
    }
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

#endif

namespace {

class FlatWideOverwriteTest : public FlatStreamerTest {
 protected:
  void SetUp() override {
    FlatStreamerTest::SetUp();
    original_capacity_ = budget_.capacity();
    ASSERT_EQ(0, budget_.init(64UL << 20));
  }

  void TearDown() override {
    context_.reset();
    if (streamer_) EXPECT_EQ(0, streamer_->close());
    if (storage_) EXPECT_EQ(0, storage_->close());
    streamer_.reset();
    storage_.reset();
    EXPECT_EQ(0, budget_.init(original_capacity_));
    FlatStreamerTest::TearDown();
  }

  void open_row(bool use_key_map, uint64_t key) {
    // Four full vector pages, with the first row's key on a separate page.
    const size_t dimension = original_.size();
    IndexMeta meta(IndexMeta::DT_FP32, dimension);
    meta.set_metric("SquaredEuclidean", 0, Params());
    storage_ = IndexFactory::CreateStorage("BufferStorage");
    streamer_ = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, storage_);
    ASSERT_NE(nullptr, streamer_);
    use_key_map_ = use_key_map;
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, use_key_map);
    ASSERT_EQ(0, storage_->init({}));
    ASSERT_EQ(0, storage_->open(dir_ + "index", true));
    ASSERT_EQ(0, streamer_->init(meta, params));
    ASSERT_EQ(0, streamer_->open(storage_));
    context_ = streamer_->create_context();
    ASSERT_NE(nullptr, context_);
    old_key_ = key;
    if (old_key_ != 0) {
      ASSERT_EQ(0, streamer_->add_impl(old_key_, original_.data(), query_meta_,
                                       context_));
    } else {
      ASSERT_EQ(0, streamer_->add_with_id_impl(0, original_.data(), query_meta_,
                                               context_));
    }
    ASSERT_EQ(0, streamer_->flush(0));
    revision_ = streamer_->stats().revision_id();
    auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer_.get());
    ASSERT_NE(nullptr, flat);
    auto data = storage_->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
    ASSERT_NE(nullptr, data);
    const size_t offset = data->data_offset();
    const size_t bytes = dimension * sizeof(float);
    for (block_id_t page = offset / kVectorPageSize;
         page <= (offset + bytes - 1) / kVectorPageSize; ++page)
      row_pages_.push_back(page);
    key_page_ = (offset + flat->entity().block_vector_count() * bytes) /
                kVectorPageSize;
    ASSERT_GT(key_page_, row_pages_.back());
  }

  void reclaim_row() {
    auto &table =
        VecBufferPoolTestPeer::page_table(*storage_->vec_buffer_pool());
    for (auto page : row_pages_)
      if (table.is_loaded(page)) ASSERT_TRUE(table.reclaim_clean_block(page));
    if (table.is_loaded(key_page_))
      ASSERT_TRUE(table.reclaim_clean_block(key_page_));
  }

  void verify_row(uint64_t key, const std::vector<float> &value) {
    auto provider = streamer_->create_provider();
    ASSERT_NE(nullptr, provider);
    EXPECT_EQ(1u, provider->count());
    auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer_.get());
    uint64_t stored_key = kInvalidKey;
    ASSERT_EQ(0, flat->entity().get_key(0, &stored_key));
    EXPECT_EQ(key, stored_key);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(key, block));
    EXPECT_EQ(0, std::memcmp(value.data(), block.data(),
                             value.size() * sizeof(float)));
    if (old_key_ != 0) {
      if (key == 0 || use_key_map_) {
        const auto missing = key == 0 ? old_key_ : 0;
        EXPECT_EQ(IndexError_NoExist, provider->get_vector(missing, block));
      } else {
        ASSERT_EQ(0, provider->get_vector(0, block));
        EXPECT_EQ(0, std::memcmp(value.data(), block.data(),
                                 value.size() * sizeof(float)));
      }
    }
  }

  int overwrite() {
    return streamer_->add_with_id_impl(0, updated_.data(), query_meta_,
                                       context_);
  }

  void expect_budget_refusal(size_t available) {
    for (int i = 0; i < 4; ++i)
      BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
    const auto capacity = budget_.available();
    ASSERT_GT(capacity, available);
    const auto held = capacity - available;
    ASSERT_TRUE(budget_.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget_.release_external(held); });
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(IndexError_NoMemory, overwrite());
    EXPECT_LT(std::chrono::steady_clock::now() - start,
              std::chrono::seconds(1));
  }

  void verify_failure_and_retry() {
    EXPECT_EQ(revision_, streamer_->stats().revision_id());
    // Every partially acquired pin was released, and no page was dirtied.
    ASSERT_NO_FATAL_FAILURE(reclaim_row());
    ASSERT_NO_FATAL_FAILURE(verify_row(old_key_, original_));
    ASSERT_EQ(0, overwrite());
    ASSERT_NO_FATAL_FAILURE(verify_row(0, updated_));
  }

  PoolPayloadBudget &budget_ = PoolPayloadBudget::get_instance();
  size_t original_capacity_{};
  IndexStorage::Pointer storage_;
  IndexStreamer::Pointer streamer_;
  IndexStreamer::Context::Pointer context_;
  const std::vector<float> original_ =
      std::vector<float>(kVectorPageSize, 1.0f);
  const std::vector<float> updated_ = std::vector<float>(kVectorPageSize, 7.0f);
  const IndexQueryMeta query_meta_{IndexMeta::DT_FP32,
                                   static_cast<uint32_t>(kVectorPageSize)};
  std::vector<block_id_t> row_pages_;
  block_id_t key_page_{};
  uint64_t old_key_{};
  bool use_key_map_{false};
  size_t revision_{};
};

TEST_F(FlatWideOverwriteTest, InsufficientPagesPreserveWholeRow) {
  ASSERT_NO_FATAL_FAILURE(open_row(/*use_key_map=*/true, 41));
  ASSERT_NO_FATAL_FAILURE(reclaim_row());
  ASSERT_NO_FATAL_FAILURE(expect_budget_refusal(2 * kVectorPageSize));
  verify_failure_and_retry();
}

TEST_F(FlatWideOverwriteTest, ColdKeyWithNoBudgetPreservesWholeRow) {
  // The old key is an alias. Replacing it by the physical ID needs no map node.
  ASSERT_NO_FATAL_FAILURE(open_row(/*use_key_map=*/false, 41));
  ASSERT_NO_FATAL_FAILURE(verify_row(old_key_, original_));
  ASSERT_NO_FATAL_FAILURE(reclaim_row());
  {
    // Leave only the old key cold. The vector's pages already fit.
    auto pool = storage_->vec_buffer_pool();
    std::vector<char *> pages(row_pages_.size());
    ASSERT_TRUE(
        pool->acquire_pages(row_pages_.data(), pages.size(), pages.data()));
    const auto unpin = ScopeGuard::Make(
        [&] { pool->release_pages(row_pages_.data(), pages.size()); });
    ASSERT_NO_FATAL_FAILURE(expect_budget_refusal(0));
  }
  verify_failure_and_retry();
}

TEST_F(FlatWideOverwriteTest, LoadingKeyFailsWithoutWaitingForLoader) {
  ASSERT_NO_FATAL_FAILURE(open_row(/*use_key_map=*/true, 41));
  ASSERT_NO_FATAL_FAILURE(reclaim_row());
  auto &table = VecBufferPoolTestPeer::page_table(*storage_->vec_buffer_pool());
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            table.try_claim_block_load(key_page_));
  std::promise<void> finished;
  auto done = finished.get_future();
  auto loader = std::async(std::launch::async, [&] {
    // Bound the wait even if a regression makes the writer join this load.
    const auto status = done.wait_for(std::chrono::seconds(1));
    EXPECT_TRUE(table.cancel_block_load(key_page_));
    return status;
  });
  const auto result = overwrite();
  finished.set_value();
  EXPECT_EQ(std::future_status::ready, loader.get());
  ASSERT_EQ(IndexError_NoMemory, result);
  verify_failure_and_retry();
}

TEST_F(FlatWideOverwriteTest, ColdKeyReadErrorPreservesWholeRow) {
  ASSERT_NO_FATAL_FAILURE(open_row(/*use_key_map=*/false, 41));
  ASSERT_NO_FATAL_FAILURE(reclaim_row());
  File index;
  ASSERT_TRUE(index.open(dir_ + "index", false));
  const size_t key_offset = key_page_ * kVectorPageSize;
  ASSERT_GT(index.size(), key_offset);
  std::vector<char> tail(index.size() - key_offset);
  ASSERT_EQ(tail.size(), index.read(key_offset, tail.data(), tail.size()));
  ASSERT_TRUE(index.truncate(key_offset));
  // Vector pages remain readable. Only the mandatory key read meets EOF.
  EXPECT_EQ(IndexError_ReadData, overwrite());
  ASSERT_EQ(tail.size(), index.write(key_offset, tail.data(), tail.size()));
  ASSERT_TRUE(index.flush());
  verify_failure_and_retry();
}

TEST_F(FlatWideOverwriteTest, PositionalOverwriteSkipsSeparateKeyPage) {
  ASSERT_NO_FATAL_FAILURE(open_row(/*use_key_map=*/false, 0));
  ASSERT_NO_FATAL_FAILURE(reclaim_row());
  ASSERT_FALSE(storage_->vec_buffer_pool()->is_page_resident(key_page_));
  ASSERT_EQ(0, overwrite());
  EXPECT_FALSE(storage_->vec_buffer_pool()->is_page_resident(key_page_));
  verify_row(0, updated_);
}

TEST_F(FlatStreamerTest, WideOrdinaryAndPreparedAppendsFitTwoPages) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const size_t dimension = std::max<size_t>(16384, kVectorPageSize);
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension);
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  const auto path = dir_ + "wide-append";
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  const std::vector<float> first(dimension, 1.0f);
  const std::vector<float> ordinary(dimension, 2.0f);
  const std::vector<float> prepared(dimension, 3.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(0, first.data(), qmeta, context));
  ASSERT_EQ(0, streamer->flush(0));
  for (int i = 0; i < 4; ++i)
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);

  const size_t working_pages = 2 * kVectorPageSize;
  ASSERT_GT(budget.available(), working_pages);
  {
    const size_t held = budget.available() - working_pages;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });
    ASSERT_EQ(0, streamer->add_impl(1, ordinary.data(), qmeta, context));

    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);
    IndexStorage::MemoryBlock missing;
    std::unique_ptr<IndexStreamer::PreparedAdd> pending;
    ASSERT_EQ(0, streamer->prepare_add_with_id(2, ordinary.data(), qmeta,
                                               context, &pending));
    ASSERT_NE(nullptr, pending);
    EXPECT_EQ(IndexError_NoExist, provider->get_vector(2, missing));
    pending.reset();
    EXPECT_EQ(IndexError_NoExist, provider->get_vector(2, missing));

    ASSERT_EQ(0, streamer->prepare_add_with_id(2, prepared.data(), qmeta,
                                               context, &pending));
    ASSERT_NE(nullptr, pending);
    const size_t remaining = budget.available();
    ASSERT_TRUE(budget.try_charge_external(remaining));
    pending->commit();
    budget.release_external(remaining);
  }

  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  ASSERT_EQ(3u, provider->count());
  const std::vector<float> *expected[] = {&first, &ordinary, &prepared};
  for (size_t id = 0; id < 3; ++id) {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(id, block));
    EXPECT_EQ(0, std::memcmp(expected[id]->data(), block.data(),
                             dimension * sizeof(float)));
  }
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerStorageFailureTest, PropagatesShortWritesAndRetriesSameId) {
  constexpr uint32_t id = 3;
  constexpr size_t failed_write = 3;
  const std::vector<float> first{1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> added{5.0f, 6.0f, 7.0f, 8.0f};
  const uint32_t bytes = static_cast<uint32_t>(first.size() * sizeof(float));
  ASSERT_EQ(0, entity_->add_vector_with_id(0, first.data(), bytes));
  ASSERT_EQ(1u, entity_->vector_count());
  ASSERT_EQ(1u, stats_.added_count());
  const size_t revision = stats_.revision_id();

  // The existing block has room: writes 1/2/3 update the vector, key and
  // block header. For id=3 these are writes for the first ID-hole filler.
  storage_->fail_write(failed_write);
  ASSERT_EQ(IndexError_WriteData,
            entity_->add_vector_with_id(id, added.data(), bytes));
  EXPECT_EQ(1u, storage_->failure_count());
  EXPECT_EQ(1u, entity_->vector_count());
  EXPECT_EQ(1u, stats_.added_count());
  EXPECT_EQ(revision, stats_.revision_id());
  {
    IndexStorage::MemoryBlock missing;
    EXPECT_NE(0, entity_->get_vector_by_key(id, missing));
  }

  ASSERT_EQ(0, entity_->add_vector_with_id(id, added.data(), bytes));
  EXPECT_EQ(id + 1u, entity_->vector_count());
  EXPECT_EQ(2u, stats_.added_count());
  for (uint32_t key : {0u, id}) {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, entity_->get_vector_by_key(key, block));
    ASSERT_NE(nullptr, block.data());
    const auto *values = static_cast<const float *>(block.data());
    const auto &expected = key == 0 ? first : added;
    for (size_t column = 0; column < expected.size(); ++column) {
      EXPECT_FLOAT_EQ(expected[column], values[column]);
    }
  }
  for (uint32_t hole = 1; hole < id; ++hole) {
    EXPECT_EQ(kInvalidKey, entity_->key(hole));
  }
}

TEST_F(FlatStreamerStorageFailureTest,
       AppendPropagatesHeaderRefusalAndRetries) {
  const float values[] = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_EQ(0, entity_->add_vector_with_id(0, values, sizeof(values)));
  for (size_t ordinal : {1u, 2u}) {
    SCOPED_TRACE(ordinal);
    const uint32_t id = entity_->vector_count();
    const size_t added = stats_.added_count();
    storage_->fail_fetch(ordinal);
    EXPECT_EQ(IndexError_NoMemory,
              entity_->add_vector_with_id(id, values, sizeof(values)));
    ASSERT_EQ(id, entity_->vector_count());
    EXPECT_EQ(added, stats_.added_count());
    ASSERT_EQ(0, entity_->add_vector_with_id(id, values, sizeof(values)));
    EXPECT_EQ(id + 1, entity_->vector_count());
  }
}

TEST_F(FlatStreamerStorageFailureTest, PagedIteratorFetchesVectorsOnDemand) {
  const uint32_t block_rows = entity_->block_vector_count();
  const uint32_t rows = block_rows + 2;
  for (uint32_t id = 0; id < rows; ++id) {
    const float values[] = {static_cast<float>(id), 1.0f, 2.0f, 3.0f};
    ASSERT_EQ(0, entity_->add_vector_with_id(id, values, sizeof(values)));
  }

  const size_t before = storage_->fetch_count();
  auto iter = entity_->creater_iterator();
  ASSERT_NE(nullptr, iter);
  for (uint32_t id = 0; id < rows; ++id, iter->next()) {
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(id, iter->key());
    if (id == 0 || id == block_rows) {
      const auto *data = static_cast<const float *>(iter->data());
      ASSERT_NE(nullptr, data);
      EXPECT_FLOAT_EQ(static_cast<float>(id), data[0]);
      EXPECT_EQ(data, iter->data());
    }
  }
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(0, iter->status());
  EXPECT_EQ(nullptr, iter->data());
  // One key batch per block, two block headers, and two requested vectors.
  EXPECT_EQ(6u, storage_->fetch_count() - before);

  iter = entity_->creater_iterator();
  ASSERT_NE(nullptr, iter);
  const size_t before_payload = storage_->fetch_count();
  for (uint32_t id = 0; id < 4; ++id, iter->next()) {
    ASSERT_TRUE(iter->is_valid());
    const auto *data = static_cast<const float *>(iter->data());
    ASSERT_NE(nullptr, data);
    EXPECT_FLOAT_EQ(static_cast<float>(id), data[0]);
  }
  // Read the first row, then fill and reuse the window for adjacent rows.
  EXPECT_EQ(2u, storage_->fetch_count() - before_payload);
}

TEST_F(FlatStreamerStorageFailureTest, PagedIteratorReportsRowAndKeyRefusal) {
  const float values[] = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_EQ(0, entity_->add_vector_with_id(0, values, sizeof(values)));
  ASSERT_NE(nullptr, storage_->vec_buffer_pool());

  storage_->fail_fetch(2);  // First key, after the block header.
  auto iter = entity_->creater_iterator();
  ASSERT_NE(nullptr, iter);
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_NoMemory, iter->status());
  EXPECT_EQ(nullptr, iter->data());

  iter = entity_->creater_iterator();
  ASSERT_NE(nullptr, iter);
  storage_->fail_fetch(1);
  ASSERT_TRUE(iter->is_valid());
  EXPECT_EQ(0u, iter->key());
  EXPECT_EQ(nullptr, iter->data());
  EXPECT_EQ(IndexError_NoMemory, iter->status());
  iter->next();
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(nullptr, iter->data());

  auto retry = entity_->creater_iterator();
  ASSERT_NE(nullptr, retry);
  ASSERT_NE(nullptr, retry->data());
  EXPECT_EQ(0, std::memcmp(values, retry->data(), sizeof(values)));
}

}  // namespace

TEST_F(FlatStreamerTest, MmapDumpDoesNotRequireSystemScratch) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore_pool =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "mmap-source", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  std::array<float, dim> first, second;
  first.fill(3.0f);
  second.fill(7.0f);
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  ASSERT_EQ(0, streamer->add_impl(90, first.data(), query_meta, context));
  ASSERT_EQ(0, streamer->add_impl(17, second.data(), query_meta, context));

  const auto output = dir_ + "mmap-dump";
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(output));
  WithInvalidTemporaryDirectory(dir_ + "not-a-directory", [&] {
    std::string system_scratch;
    ASSERT_FALSE(FileHelper::GetTemporaryDirectory(&system_scratch));
    EXPECT_EQ(0, streamer->dump(dumper));
  });
  ASSERT_EQ(0, dumper->close());
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());

  auto read_storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_NE(nullptr, searcher);
  ASSERT_EQ(0, read_storage->init({}));
  ASSERT_EQ(0, read_storage->open(output, false));
  ASSERT_EQ(0, searcher->init({}));
  ASSERT_EQ(0, searcher->load(read_storage, nullptr));
  auto provider = searcher->create_provider();
  ASSERT_NE(nullptr, provider);
  EXPECT_EQ(2u, provider->count());
  for (const auto &[key, expected] :
       {std::pair{90u, first.data()}, std::pair{17u, second.data()}}) {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(key, block));
    ASSERT_NE(nullptr, block.data());
    EXPECT_EQ(0, std::memcmp(expected, block.data(), sizeof(float) * dim));
  }
}

TEST_F(FlatStreamerTest, BufferPoolDumpSpillsToOutputWhenBudgetIsTight) {
  class RecordingSegmentDumper : public IndexSegmentDumper {
   public:
    using IndexSegmentDumper::IndexSegmentDumper;

    std::string scratch_directory() const override {
      ++scratch_requests;
      return IndexSegmentDumper::scratch_directory();
    }

    mutable size_t scratch_requests{0};
  };

  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  const auto restore_pool =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  const auto output_directory =
      std::filesystem::absolute(std::filesystem::path(dir_) / "output");
  constexpr size_t kDimension = 4;
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  IndexQueryMeta query_meta(IndexMeta::DT_FP32, kDimension);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  // Leave room for the scratch pool's staging and merge workspace. The
  // larger stream cannot admit its non-ordinal keys under this budget.
  const size_t working_memory =
      VecBufferPool::kWritebackBatchPages * kVectorPageSize + (4UL << 20);
  const auto spill_count =
      static_cast<uint32_t>(working_memory / sizeof(KeyOrderRecord) + 1);
  for (const uint32_t count : {2u, spill_count}) {
    SCOPED_TRACE(count);
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, storage);
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(dir_ + "bp-dump-source", true));
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    ASSERT_NE(nullptr, context);

    const auto key_at = [count](uint32_t i) -> uint64_t {
      return count + 17 - i;
    };
    std::array<float, kDimension> vector{};
    for (uint32_t i = 0; i < count; ++i) {
      vector.fill(static_cast<float>(i));
      ASSERT_EQ(
          0, streamer->add_impl(key_at(i), vector.data(), query_meta, context));
    }

    const auto output = FileHelper::PathToUtf8(output_directory / "dump");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(output));
    auto segment_dumper =
        std::make_shared<RecordingSegmentDumper>(dumper, "flat");
    const bool limit_memory = count > 2;
    if (limit_memory) {
      ASSERT_EQ(0, streamer->flush(0));
      for (int i = 0; i < 16; ++i) {
        BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
      }
    }
    const auto dump = [&] {
      std::string system_scratch;
      ASSERT_FALSE(FileHelper::GetTemporaryDirectory(&system_scratch));
      size_t held = 0;
      const auto release =
          ScopeGuard::Make([&] { pool.release_external(held); });
      if (limit_memory) {
        const size_t available = pool.available();
        ASSERT_GT(available, working_memory);
        ASSERT_TRUE(pool.try_charge_external(available - working_memory));
        held = available - working_memory;
        EXPECT_LE(pool.available(), working_memory);
      }
      ASSERT_EQ(0, streamer->dump(segment_dumper));
    };
    ASSERT_NO_FATAL_FAILURE(
        WithInvalidTemporaryDirectory(dir_ + "not-a-directory", dump));
    EXPECT_EQ(limit_memory ? 1u : 0u, segment_dumper->scratch_requests);
    ASSERT_EQ(0, segment_dumper->close());
    ASSERT_EQ(0, dumper->close());
    EXPECT_EQ(
        1, std::distance(std::filesystem::directory_iterator(output_directory),
                         std::filesystem::directory_iterator{}));
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
    ASSERT_TRUE(File::Delete(dir_ + "bp-dump-source"));

    auto read_storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, read_storage);
    ASSERT_EQ(0, read_storage->init({}));
    ASSERT_EQ(0, read_storage->open(output, false));
    auto flat =
        std::make_shared<IndexSegmentStorage>(read_storage->get("flat"));
    ASSERT_EQ(0, flat->open("", false));
    const auto position_at = [count](uint32_t i) { return count - 1 - i; };
    ASSERT_NO_FATAL_FAILURE(
        CheckFlatDump(flat, count, kDimension, key_at, position_at));
  }
}

TEST_F(FlatStreamerTest, BufferPoolDumpSpillsWithSmallWorkspace) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  const auto restore_pool =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 16384;
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, kDimension);
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "small-workspace-source", true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  const auto key_at = [](uint32_t i) { return kCount - i; };
  std::array<float, kDimension> row{};
  for (uint32_t i = 0; i < kCount; ++i) {
    row.fill(static_cast<float>(i));
    ASSERT_EQ(0,
              streamer->add_impl(key_at(i), row.data(), query_meta, context));
  }

  const auto output_directory = std::filesystem::path(dir_) / "small-workspace";
  const auto output = FileHelper::PathToUtf8(output_directory / "dump");
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(output));
  constexpr size_t kWorkingMemory = 176UL << 10;
  ASSERT_NO_FATAL_FAILURE(
      WithInvalidTemporaryDirectory(dir_ + "not-a-directory", [&] {
        WithColdFlatDumpBudget(*streamer, kWorkingMemory, [&] {
          const auto waits = pool.stats().capacity_waits;
          ASSERT_EQ(0, streamer->dump(dumper));
          EXPECT_EQ(waits, pool.stats().capacity_waits);
          ASSERT_EQ(0, dumper->close());
        });
      }));
  EXPECT_EQ(1,
            std::distance(std::filesystem::directory_iterator(output_directory),
                          std::filesystem::directory_iterator{}));

  auto reader = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->init({}));
  ASSERT_EQ(0, reader->open(output, false));
  CheckFlatDump(reader, kCount, kDimension, key_at,
                [](uint32_t i) { return kCount - 1 - i; });
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, DenseBufferPoolDumpLeavesMemoryForSourceReads) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  const auto restore_pool =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr size_t kDimension = 4;
  constexpr uint32_t kCount = 262144;
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, kDimension);
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "dense-source", true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  const auto key_at = [](uint32_t i) { return kCount - i; };
  std::array<float, kDimension> row{};
  for (uint32_t i = 0; i < kCount; ++i) {
    row.fill(static_cast<float>(i));
    ASSERT_EQ(0,
              streamer->add_impl(key_at(i), row.data(), query_meta, context));
  }

  const auto check_dump = [&](size_t working_memory, bool in_memory) {
    SCOPED_TRACE(working_memory);
    const auto output = dir_ + (in_memory ? "dense-memory-dump" : "dense-dump");
    const auto remove_memory = ScopeGuard::Make([&] {
      if (in_memory) IndexMemory::Instance()->remove(output);
    });
    auto dumper =
        IndexFactory::CreateDumper(in_memory ? "MemoryDumper" : "FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(output));
    const auto dump = [&] { ASSERT_EQ(0, streamer->dump(dumper)); };
    const auto limit_pool = [&] {
      std::string system_scratch;
      ASSERT_FALSE(FileHelper::GetTemporaryDirectory(&system_scratch));
      WithColdFlatDumpBudget(*streamer, working_memory, dump);
    };
    ASSERT_NO_FATAL_FAILURE(
        WithInvalidTemporaryDirectory(dir_ + "not-a-directory", limit_pool));
    ASSERT_EQ(0, dumper->close());

    auto reader = IndexFactory::CreateStorage(
        in_memory ? "MemoryReadStorage" : "MMapFileReadStorage");
    ASSERT_NE(nullptr, reader);
    ASSERT_EQ(0, reader->init({}));
    ASSERT_EQ(0, reader->open(output, false));
    CheckFlatDump(reader, kCount, kDimension, key_at,
                  [](uint32_t i) { return kCount - 1 - i; });
  };
  constexpr size_t key_bytes = kCount * sizeof(KeyOrderRecord);
  // All key records fit on their own, with less than one spare page on macOS.
  ASSERT_NO_FATAL_FAILURE(check_dump(key_bytes + (4UL << 10), false));
  // Allow for the source's current copy window, cache pages, and allocation
  // bookkeeping. The same dump can then run without a scratch file.
  ASSERT_NO_FATAL_FAILURE(check_dump(key_bytes + 8 * kVectorPageSize, true));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, BufferPoolDumpCountsLiveKeysBeforeSpilling) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  const auto restore_pool =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "source-with-holes", true));
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  constexpr uint32_t kLastPosition = 65536;
  constexpr uint64_t kFirstKey = kLastPosition + 1;
  std::array<float, dim> row{};
  ASSERT_EQ(0, streamer->add_impl(kFirstKey, row.data(), query_meta, context));
  row.fill(1.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(kLastPosition, row.data(), query_meta,
                                          context));
  constexpr size_t key_bytes = (kLastPosition + 1) * sizeof(KeyOrderRecord);
  const auto check_dump = [&](size_t working_memory) {
    SCOPED_TRACE(working_memory);
    const auto output = dir_ + "dump-with-holes";
    const auto remove_memory =
        ScopeGuard::Make([&] { IndexMemory::Instance()->remove(output); });
    auto dumper = IndexFactory::CreateDumper("MemoryDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(output));
    const auto dump = [&] { ASSERT_EQ(0, streamer->dump(dumper)); };
    const auto limit_pool = [&] {
      std::string system_scratch;
      ASSERT_FALSE(FileHelper::GetTemporaryDirectory(&system_scratch));
      WithColdFlatDumpBudget(*streamer, working_memory, dump);
    };
    ASSERT_NO_FATAL_FAILURE(
        WithInvalidTemporaryDirectory(dir_ + "not-a-directory", limit_pool));
    ASSERT_EQ(0, dumper->close());

    auto reader = IndexFactory::CreateStorage("MemoryReadStorage");
    ASSERT_NE(nullptr, reader);
    ASSERT_EQ(0, reader->init({}));
    ASSERT_EQ(0, reader->open(output, false));
    CheckFlatDump(
        reader, 2u, dim, [](uint32_t i) { return kFirstKey - i; },
        [](uint32_t i) { return 1 - i; });
  };
  // The two nearby budgets fall immediately below and above the cost of
  // reserving a key record for every position, including holes.
  for (size_t working_memory : {size_t{512UL << 10}, key_bytes - (4UL << 10),
                                key_bytes + (4UL << 10)}) {
    ASSERT_NO_FATAL_FAILURE(check_dump(working_memory));
  }
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, BufferPoolDumpUsesBudgetedMemoryWithoutScratch) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  const auto restore_pool =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "source", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> row{};
  constexpr uint32_t kHighestKey = 100000;
  constexpr uint32_t kInitialRows = 4096;
  const auto add_row = [&](uint32_t position) {
    row.fill(static_cast<float>(position));
    ASSERT_EQ(0, streamer->add_impl(kHighestKey - position, row.data(),
                                    query_meta, context));
  };
  enum class ScratchFailure { kDirectory, kDescriptors, kGrowth };
  const auto check_dump = [&](uint32_t count, ScratchFailure failure,
                              size_t scratch_limit = 0) {
    SCOPED_TRACE(count);
    SCOPED_TRACE(static_cast<int>(failure));
    const bool memory = failure != ScratchFailure::kDescriptors;
    const auto output = dir_ + "dump-" + std::to_string(count) + "-" +
                        std::to_string(static_cast<int>(failure));
    const auto remove_memory = ScopeGuard::Make([&] {
      if (memory) IndexMemory::Instance()->remove(output);
    });
    auto dumper =
        IndexFactory::CreateDumper(memory ? "MemoryDumper" : "FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(output));
    if (failure == ScratchFailure::kDirectory) {
      ASSERT_NO_FATAL_FAILURE(WithInvalidTemporaryDirectory(
          dir_ + "not-a-directory",
          [&] { ASSERT_EQ(0, streamer->dump(dumper)); }));
#if !defined(_WIN32)
    } else if (failure == ScratchFailure::kDescriptors) {
      struct rlimit saved_limit {};
      ASSERT_EQ(0, getrlimit(RLIMIT_NOFILE, &saved_limit));
      const auto restore_limit = ScopeGuard::Make(
          [&] { EXPECT_EQ(0, setrlimit(RLIMIT_NOFILE, &saved_limit)); });
      File probe;
      ASSERT_TRUE(probe.open("/dev/null", true));
      const struct rlimit no_spare {
        static_cast<rlim_t>(probe.native_handle()), saved_limit.rlim_max
      };
      ASSERT_EQ(0, setrlimit(RLIMIT_NOFILE, &no_spare));
      probe.close();
      ASSERT_EQ(0, streamer->dump(dumper));
    } else {
      ASSERT_EQ(0, streamer->flush(0));
      ASSERT_GT(pool.available(), 50UL << 20);
      const auto scratch =
          std::filesystem::absolute(dir_ + "scratch-" + std::to_string(count));
      ASSERT_TRUE(std::filesystem::create_directory(scratch));
      ASSERT_NO_FATAL_FAILURE(WithTemporaryDirectory(scratch, [&] {
        std::string configured_scratch;
        ASSERT_TRUE(FileHelper::GetTemporaryDirectory(&configured_scratch));
        ASSERT_TRUE(std::filesystem::equivalent(
            scratch, FileHelper::PathFromUtf8(configured_scratch)));
        struct rlimit saved_limit {};
        ASSERT_EQ(0, getrlimit(RLIMIT_FSIZE, &saved_limit));
        struct sigaction ignored {
        }, saved_handler{};
        ignored.sa_handler = SIG_IGN;
        sigemptyset(&ignored.sa_mask);
        ASSERT_EQ(0, sigaction(SIGXFSZ, &ignored, &saved_handler));
        const auto restore = ScopeGuard::Make([&] {
          EXPECT_EQ(0, setrlimit(RLIMIT_FSIZE, &saved_limit));
          EXPECT_EQ(0, sigaction(SIGXFSZ, &saved_handler, nullptr));
        });
        constexpr size_t kChunkSize = 1UL << 20;
        const struct rlimit limit {
          static_cast<rlim_t>(scratch_limit), saved_limit.rlim_max
        };
        ASSERT_EQ(0, setrlimit(RLIMIT_FSIZE, &limit));
        // Verify the limit allows scratch creation but rejects the targeted
        // growth.
        TemporaryBufferStorage::Pointer probe;
        ASSERT_EQ(0, TemporaryBufferStorage::CreateEmpty(
                         FileHelper::PathToUtf8(scratch / "probe"), &probe));
        const bool allow_first_chunk = scratch_limit >= kChunkSize;
        if (allow_first_chunk) {
          ASSERT_EQ(0, probe->storage()->append("chunk0", kChunkSize));
        }
        ASSERT_EQ(IndexError_Runtime,
                  probe->storage()->append(
                      allow_first_chunk ? "chunk1" : "chunk0", kChunkSize));
        probe.reset();
        ASSERT_EQ(0, streamer->dump(dumper));
        EXPECT_TRUE(std::filesystem::is_empty(scratch));
      }));
#endif
    }
    ASSERT_EQ(0, dumper->close());

    auto reader = IndexFactory::CreateStorage(memory ? "MemoryReadStorage"
                                                     : "MMapFileReadStorage");
    ASSERT_NE(nullptr, reader);
    ASSERT_EQ(0, reader->init({}));
    ASSERT_EQ(0, reader->open(output, false));
    const auto key_at = [](uint32_t i) { return kHighestKey - i; };
    const auto position_at = [count](uint32_t i) { return count - 1 - i; };
    CheckFlatDump(reader, count, dim, key_at, position_at);
  };

  uint32_t size = 0;
  const auto grow_to = [&](uint32_t count) {
    for (; size < count; ++size) ASSERT_NO_FATAL_FAILURE(add_row(size));
  };
  for (const uint32_t count : {kInitialRows, kInitialRows + 1}) {
    ASSERT_NO_FATAL_FAILURE(grow_to(count));
    ASSERT_NO_FATAL_FAILURE(check_dump(count, ScratchFailure::kDirectory));
#if !defined(_WIN32)
    ASSERT_NO_FATAL_FAILURE(check_dump(count, ScratchFailure::kDescriptors));
#endif
  }
#if !defined(_WIN32)
  // The smaller limit rejects the first scratch chunk. The larger one allows
  // it but rejects growth during mapping sort or key collection, respectively.
  check_dump(kInitialRows + 1, ScratchFailure::kGrowth, 256UL << 10);
  constexpr size_t kOneAndAHalfMiB = 1536UL << 10;
  for (uint32_t count : {40000u, 65537u}) {
    ASSERT_NO_FATAL_FAILURE(grow_to(count));
    check_dump(count, ScratchFailure::kGrowth, kOneAndAHalfMiB);
  }
#endif
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif
