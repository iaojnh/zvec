#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <utility>
#include <vector>
#include <ailego/utility/math_helper.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_memory.h>
#include <zvec/core/framework/index_segment_storage.h>
#include <zvec/core/framework/index_streamer.h>
#include "ailego/pattern/scope_guard.h"
#include "flat/flat_index_format.h"
#include "flat/flat_streamer.h"
#include "flat/flat_utility.h"
#include "tests/test_util.h"
#include "utility/paged_record_sort.h"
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

TEST_F(FlatStreamerTest, TestLinearSearch) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL *
                                                         1024UL);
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
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL *
                                                         1024UL);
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
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL *
                                                         1024UL);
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
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(100 * 1024UL * 1024UL);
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

template <typename Func>
void WithTwoAvailableBufferPages(Func run) {
  for (int i = 0; i < 4; ++i)
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t available = budget.available();
  const size_t working_pages = 2 * kVectorPageSize;
  ASSERT_GT(available, working_pages);
  const size_t held = available - working_pages;
  ASSERT_TRUE(budget.try_charge_external(held));
  const auto release = ScopeGuard::Make([&] { budget.release_external(held); });
  run();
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
  size_t length{0};
  size_t remaining{0};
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
    fail_read_ = length == failure_->length && failure_->remaining != 0 &&
                 --failure_->remaining == 0;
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
    return segment_->write(offset, data, length);
  }
  int write_error() const override {
    return segment_->write_error();
  }
  bool write_batch(const IndexStorage::SegmentData *writes,
                   size_t count) override {
    return segment_->write_batch(writes, count);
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
  void fail_fetch(size_t length, size_t matching_fetch) {
    failure_->length = length;
    failure_->remaining = matching_fetch;
  }

 private:
  IndexStorage::Pointer storage_;
  std::shared_ptr<FlatStorageFailure> failure_;
};

}  // namespace

TEST_F(FlatStreamerTest, PositionalReopenOnlyReadsMetadata) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  constexpr size_t kDimension = 128;
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, kDimension);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);

  struct ReopenCase {
    FlatKeyLayout layout;
    uint32_t count;
    bool has_hole;
  };
  const ReopenCase cases[] = {
      {FlatKeyLayout::kDensePositional, 64, false},
      {FlatKeyLayout::kDensePositional, 8192, false},
      {FlatKeyLayout::kPositionalWithHoles, 64, false},
      {FlatKeyLayout::kPositionalWithHoles, 8192, true},
  };
  for (const auto &[layout, count, has_hole] : cases) {
    SCOPED_TRACE(count);
    SCOPED_TRACE(has_hole);
    params.set(PARAM_FLAT_KEY_LAYOUT, static_cast<uint32_t>(layout));
    const auto path = dir_ + std::to_string(static_cast<uint32_t>(layout)) +
                      "_" + std::to_string(count);
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    std::array<float, kDimension> row{};
    ASSERT_EQ(IndexError_InvalidArgument,
              streamer->add_impl(42, row.data(), query_meta, context));
    for (uint32_t id = 0; id < count; ++id) {
      if (has_hole && id == 1) continue;
      row.fill(static_cast<float>(id));
      ASSERT_EQ(
          0, streamer->add_with_id_impl(id, row.data(), query_meta, context));
    }
    context.reset();
    ASSERT_EQ(0, streamer->close());
    {
      auto segment = storage->get(FLAT_LINEAR_META_SEG_ID);
      ASSERT_NE(nullptr, segment);
      StreamerLinearMeta stored;
      ASSERT_EQ(sizeof(stored), segment->fetch(0, &stored, sizeof(stored)));
      EXPECT_TRUE(std::all_of(std::begin(stored.reserved_),
                              std::end(stored.reserved_),
                              [](uint8_t byte) { return byte == 0; }));
      std::vector<char> serialized(stored.header.index_meta_size);
      ASSERT_EQ(
          serialized.size(),
          segment->fetch(sizeof(stored), serialized.data(), serialized.size()));
      IndexMeta stored_meta;
      ASSERT_TRUE(
          stored_meta.deserialize(serialized.data(), serialized.size()));
      EXPECT_FALSE(stored_meta.streamer_params().has(PARAM_FLAT_KEY_LAYOUT));
    }
    ASSERT_EQ(0, storage->close());

    streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, storage->open(path, false));
    const auto pool = storage->vec_buffer_pool();
    ASSERT_NE(nullptr, pool);
    const auto before = pool->stats().miss;
    ASSERT_EQ(0, streamer->open(storage));
    // Reading the linear metadata is independent of the number of blocks.
    EXPECT_LE(pool->stats().miss - before, 4u);

    context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    context->set_topk(1);
    const auto before_search = pool->stats().miss;
    ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(row.data(), {{0}},
                                                    query_meta, 1, context));
    // The first vector and its key are on different pages.
    EXPECT_LE(pool->stats().miss - before_search, 1u);
    ASSERT_EQ(1u, context->result().size());
    EXPECT_EQ(0u, context->result().front().key());
    context.reset();

    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(count - 1, block));
    EXPECT_EQ(0, std::memcmp(row.data(), block.data(), sizeof(row)));
    if (has_hole) {
      ASSERT_EQ(0, provider->get_vector(1, block));
      ASSERT_NE(nullptr, block.data());
      EXPECT_FLOAT_EQ(0.0f, static_cast<const float *>(block.data())[0]);
    }
    block.reset();
    provider.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, GenericReopenPreservesAliasesAndPositionalReads) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  const auto path = dir_ + "aliases";
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  const std::array<float, dim> positional_row{1.0f};
  const std::array<float, dim> alias_row{2.0f};
  constexpr uint64_t kAlias = 42;
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_EQ(0, streamer->add_with_id_impl(0, positional_row.data(), query_meta,
                                          context));
  ASSERT_EQ(0,
            streamer->add_impl(kAlias, alias_row.data(), query_meta, context));
  ASSERT_EQ(0, streamer->add_with_id_impl(3, positional_row.data(), query_meta,
                                          context));
  context.reset();
  ASSERT_EQ(0, streamer->close());

  {
    auto segment = storage->get(FLAT_LINEAR_META_SEG_ID);
    ASSERT_NE(nullptr, segment);
    StreamerLinearMeta stored;
    ASSERT_EQ(sizeof(stored), segment->fetch(0, &stored, sizeof(stored)));
    // The former marker occupied these reserved bytes. Even a matching
    // revision and count must have no effect on generic reopening.
    constexpr uint32_t kFormerTag = 0x46504b31;
    auto *reserved = stored.reserved_;
    std::memcpy(reserved, &stored.revision_id, sizeof(stored.revision_id));
    reserved += sizeof(stored.revision_id);
    std::memcpy(reserved, &stored.header.total_vector_count,
                sizeof(stored.header.total_vector_count));
    reserved += sizeof(stored.header.total_vector_count);
    std::memcpy(reserved, &kFormerTag, sizeof(kFormerTag));
    ASSERT_EQ(sizeof(stored), segment->write(0, &stored, sizeof(stored)));
  }
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, false));
  ASSERT_EQ(0, streamer->open(storage));

  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, provider->get_vector(kAlias, block));
  EXPECT_EQ(0, std::memcmp(alias_row.data(), block.data(), sizeof(alias_row)));
  ASSERT_EQ(0, provider->get_vector(1, block));
  EXPECT_EQ(0, std::memcmp(alias_row.data(), block.data(), sizeof(alias_row)));
  ASSERT_EQ(0, provider->get_vector(2, block));
  const std::array<float, dim> hole{};
  EXPECT_EQ(0, std::memcmp(hole.data(), block.data(), sizeof(hole)));
  ASSERT_EQ(0, provider->get_vector(3, block));
  EXPECT_EQ(0, std::memcmp(positional_row.data(), block.data(),
                           sizeof(positional_row)));
  block.reset();
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, WideOverwritePreservesRowAndCanRetry) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const size_t dimension = std::max<size_t>(16384, kVectorPageSize);
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension);
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  ASSERT_EQ(0, storage->init({}));
  const auto path = dir_ + "wide-overwrite";
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  constexpr uint64_t old_key = 42;
  constexpr uint32_t new_key = 0;
  const std::vector<float> original(dimension, 1.0f);
  const std::vector<float> updated(dimension, 7.0f);
  const size_t bytes = original.size() * sizeof(float);
  ASSERT_EQ(0,
            streamer->add_impl(old_key, original.data(), query_meta, context));
  ASSERT_EQ(0, streamer->flush(0));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);

  auto features = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
  ASSERT_NE(nullptr, features);
  auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
  ASSERT_NE(nullptr, flat);
  const size_t key_page =
      (features->data_offset() + flat->entity().block_vector_count() * bytes) /
      kVectorPageSize;
  auto &table = VecBufferPoolTestPeer::page_table(*storage->vec_buffer_pool());
  const auto overwrite = [&] {
    return streamer->add_with_id_impl(new_key, updated.data(), query_meta,
                                      context);
  };
  const auto revision = streamer->stats().revision_id();
  const auto check_original = [&] {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(old_key, block));
    EXPECT_EQ(0, std::memcmp(original.data(), block.data(), bytes));
    uint64_t stored_key = kInvalidKey;
    ASSERT_EQ(0, flat->entity().get_key(new_key, &stored_key));
    EXPECT_EQ(old_key, stored_key);
    ASSERT_EQ(0, provider->get_vector(new_key, block));
    EXPECT_EQ(0, std::memcmp(original.data(), block.data(), bytes));
    EXPECT_EQ(revision, streamer->stats().revision_id());
  };

  std::vector<float> readback(dimension);
  ASSERT_NO_FATAL_FAILURE(WithTwoAvailableBufferPages([&] {
    const auto start = std::chrono::steady_clock::now();
    ASSERT_EQ(IndexError_NoMemory, overwrite());
    EXPECT_LT(std::chrono::steady_clock::now() - start,
              std::chrono::seconds(1));
    auto iterator = provider->create_iterator();
    ASSERT_NE(nullptr, iterator);
    ASSERT_TRUE(iterator->is_valid());
    EXPECT_EQ(old_key, iterator->key());
    EXPECT_EQ(0, iterator->status());

    // Fetch the first row into caller-owned memory under the same page limit.
    ASSERT_EQ(bytes, features->fetch(0, readback.data(), bytes));
    EXPECT_EQ(0, std::memcmp(original.data(), readback.data(), bytes));
  }));
  ASSERT_NO_FATAL_FAILURE(check_original());

  // Another loader owns the key page. It must still own the claim when the
  // overwrite returns. Bound the wait so a regression cannot hang this test.
  if (table.is_loaded(key_page))
    ASSERT_TRUE(table.reclaim_clean_block(key_page));
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            table.try_claim_block_load(key_page));
  std::promise<void> finished;
  auto done = finished.get_future();
  auto loader = std::async(std::launch::async, [&] {
    const auto status = done.wait_for(std::chrono::seconds(1));
    EXPECT_TRUE(table.cancel_block_load(key_page));
    return status;
  });
  const int busy_status = overwrite();
  finished.set_value();
  EXPECT_EQ(std::future_status::ready, loader.get());
  EXPECT_EQ(IndexError_NoMemory, busy_status);
  ASSERT_NO_FATAL_FAILURE(check_original());

  // Leave the vector readable and force the old key's page read to meet EOF.
  if (table.is_loaded(key_page))
    ASSERT_TRUE(table.reclaim_clean_block(key_page));
  {
    File file;
    ASSERT_TRUE(file.open(path, false));
    const size_t offset = key_page * kVectorPageSize;
    ASSERT_GT(file.size(), offset);
    std::vector<char> tail(file.size() - offset);
    ASSERT_EQ(tail.size(), file.read(offset, tail.data(), tail.size()));
    ASSERT_TRUE(file.truncate(offset));
    EXPECT_EQ(IndexError_ReadData, overwrite());
    ASSERT_EQ(tail.size(), file.write(offset, tail.data(), tail.size()));
    ASSERT_TRUE(file.flush());
  }
  ASSERT_NO_FATAL_FAILURE(check_original());
  features.reset();

  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, overwrite());
  auto check_replacement = [&] {
    auto current = streamer->create_provider();
    ASSERT_NE(nullptr, current);
    EXPECT_EQ(IndexError_NoExist, current->get_vector(old_key, block));
    ASSERT_EQ(0, current->get_vector(new_key, block));
    EXPECT_EQ(0, std::memcmp(updated.data(), block.data(), bytes));
    block.reset();
  };
  ASSERT_NO_FATAL_FAILURE(check_replacement());
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, false));
  ASSERT_EQ(0, streamer->open(storage));
  ASSERT_NO_FATAL_FAILURE(check_replacement());
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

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

TEST_F(FlatStreamerTest, DumpReportsDeferredBufferPoolReadFailure) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  const std::array<float, dim> vector{};
  IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  for (const auto major_order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(major_order);
    auto backing = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_NE(nullptr, backing);
    auto storage = std::make_shared<FailingFlatStorage>(backing);
    ASSERT_EQ(0, storage->init({}));
    const auto path = dir_ + "dump-" + std::to_string(major_order);
    ASSERT_EQ(0, storage->open(path, true));

    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, streamer);
    IndexMeta meta(*index_meta_ptr_);
    meta.set_major_order(major_order);
    ASSERT_EQ(0, streamer->init(meta, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    // The last row starts a second Flat block.
    for (uint32_t id = 0; id < 33; ++id) {
      ASSERT_EQ(0, streamer->add_with_id_impl(id, vector.data(), query_meta,
                                              context));
    }

    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path + "-row-error"));
    storage->fail_fetch(sizeof(vector), 1);
    EXPECT_EQ(IndexError_NoMemory, streamer->dump(dumper));
    dumper.reset();

    dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path + "-next-block-error"));
    storage->fail_fetch(sizeof(BlockHeader), 2);
    EXPECT_EQ(IndexError_NoMemory, streamer->dump(dumper));
    dumper.reset();

    dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path + "-retry"));
    ASSERT_EQ(0, streamer->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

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

  std::array<float, dim> first{}, second{};
  first.fill(3.0f);
  second.fill(7.0f);
  IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  ASSERT_EQ(0, streamer->add_impl(90, first.data(), query_meta, context));
  ASSERT_EQ(0, streamer->add_impl(17, second.data(), query_meta, context));

  const auto output = dir_ + "mmap-dump";
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(output));
  WithInvalidTemporaryDirectory(dir_ + "not-a-directory",
                                [&] { EXPECT_EQ(0, streamer->dump(dumper)); });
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
    const auto *row = static_cast<const float *>(block.data());
    ASSERT_NE(nullptr, row);
    EXPECT_TRUE(std::equal(expected, expected + dim, row));
  }
}

TEST_F(FlatStreamerTest, BufferPoolDumpSpillsToOutputWhenBudgetIsTight) {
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
  // Leave room for the scratch pool but less than all non-ordinal records need.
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
    const bool limit_memory = count > 2;
    if (limit_memory) {
      ASSERT_EQ(0, streamer->flush(0));
      for (int i = 0; i < 16; ++i) {
        BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
      }
    }
    const auto dump = [&] {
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
      {
        // A memory output cannot supply scratch when the system directory
        // is unavailable. Its result distinguishes in-memory sort from spill.
        const auto memory_output = output + "-memory";
        const auto remove_memory = ScopeGuard::Make(
            [&] { IndexMemory::Instance()->remove(memory_output); });
        auto memory_dumper = IndexFactory::CreateDumper("MemoryDumper");
        ASSERT_NE(nullptr, memory_dumper);
        ASSERT_EQ(0, memory_dumper->create(memory_output));
        ASSERT_EQ(limit_memory ? IndexError_OpenFile : 0,
                  streamer->dump(memory_dumper));
      }
      ASSERT_EQ(0, streamer->dump(dumper));
    };
    ASSERT_NO_FATAL_FAILURE(
        WithInvalidTemporaryDirectory(dir_ + "not-a-directory", dump));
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
    const auto position_at = [count](uint32_t i) { return count - 1 - i; };
    ASSERT_NO_FATAL_FAILURE(
        CheckFlatDump(read_storage, count, kDimension, key_at, position_at));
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
  static_assert(kWorkingMemory < kCount * sizeof(KeyOrderRecord));
  ASSERT_NO_FATAL_FAILURE(
      WithInvalidTemporaryDirectory(dir_ + "not-a-directory", [&] {
        WithColdFlatDumpBudget(*streamer, kWorkingMemory, [&] {
#if !defined(_WIN32)
          struct rlimit saved_limit{};
          ASSERT_EQ(0, getrlimit(RLIMIT_NOFILE, &saved_limit));
          const auto restore_limit = ScopeGuard::Make(
              [&] { EXPECT_EQ(0, setrlimit(RLIMIT_NOFILE, &saved_limit)); });
          File probe;
          ASSERT_TRUE(probe.open("/dev/null", true));
          const struct rlimit one_spare{
              static_cast<rlim_t>(probe.native_handle()) + 1,
              saved_limit.rlim_max};
          ASSERT_EQ(0, setrlimit(RLIMIT_NOFILE, &one_spare));
          probe.close();
#endif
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
  // With room for source pages, the same dump can run entirely in memory.
  ASSERT_NO_FATAL_FAILURE(check_dump(key_bytes + 4 * kVectorPageSize, true));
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
    check_dump(working_memory);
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
