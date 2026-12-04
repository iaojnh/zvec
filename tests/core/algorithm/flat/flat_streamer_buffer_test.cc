#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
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
#include <zvec/core/framework/index_segment_storage.h>
#include <zvec/core/framework/index_streamer.h>
#include "ailego/pattern/scope_guard.h"
#include "flat/flat_index_format.h"
#include "tests/test_util.h"
#include "utility/rollback_file.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <unistd.h>
#endif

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

  enum class OverwriteLocation {
    kAfterChdir,
    kAttachAfterChdir,
    kSymlink,
    kMovedParent,
    kMovedParentWithBlocker,
    kTwoSpareDescriptors,
  };
  void verify_wide_overwrite_location(OverwriteLocation location);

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
void WithInvalidTemporaryDirectory(const std::string &path, Func run) {
  const auto blocked = std::filesystem::absolute(path);
  ASSERT_TRUE(std::ofstream(blocked).good());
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
  ASSERT_EQ(0, set_temp(blocked.string().c_str()));
  std::error_code error;
  std::filesystem::temp_directory_path(error);
  ASSERT_TRUE(error);
  run();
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

#if !defined(_WIN32)
template <typename Func>
void WithTwoSpareFileDescriptors(Func run) {
  struct rlimit saved_limit {};
  ASSERT_EQ(0, getrlimit(RLIMIT_NOFILE, &saved_limit));
  const auto restore_limit = ScopeGuard::Make(
      [&] { EXPECT_EQ(0, setrlimit(RLIMIT_NOFILE, &saved_limit)); });
  // Reserve the two lowest unused descriptors to locate the soft limit.
  File first;
  File second;
  ASSERT_TRUE(first.open("/dev/null", true));
  ASSERT_TRUE(second.open("/dev/null", true));
  const struct rlimit limit {
    static_cast<rlim_t>(second.native_handle()) + 1, saved_limit.rlim_max
  };
  ASSERT_EQ(0, setrlimit(RLIMIT_NOFILE, &limit));
  first.close();
  second.close();
  run();
}
#endif

struct FlatStorageFailure {
  size_t length{0};
  size_t remaining{0};
  size_t write_length{0};
  size_t write_prefix{0};
  bool fail_restore{false};
  std::function<void(size_t, size_t)> after_fetch;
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
    const size_t fetched = segment_->fetch(offset, data, length);
    if (fetched == length && failure_->after_fetch)
      failure_->after_fetch(offset, length);
    return fetched;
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
    fail_write_ = false;
    if (length == failure_->write_length && failure_->write_length != 0) {
      failure_->write_length = 0;
      fail_write_ = true;
      return segment_->write(offset, data, failure_->write_prefix);
    }
    if (failure_->write_length == 0 && failure_->fail_restore) {
      failure_->fail_restore = false;
      fail_write_ = true;
      return 0;
    }
    return segment_->write(offset, data, length);
  }
  int write_error() const override {
    return fail_write_ ? IndexError_NoMemory : segment_->write_error();
  }
  bool write_batch(const IndexStorage::SegmentData *writes,
                   size_t count) override {
    fail_write_ = false;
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
  bool fail_write_{false};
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
  std::string resolved_file_path() const override {
    return storage_->resolved_file_path();
  }
  bool create_rollback_file(RollbackFile *scratch) const override {
    if (!storage_->create_rollback_file(scratch)) return false;
    if (after_create_rollback_file_)
      after_create_rollback_file_(scratch->file().native_handle());
    return true;
  }
  void after_create_rollback_file(
      std::function<void(File::NativeHandle)> callback) {
    after_create_rollback_file_ = std::move(callback);
  }
  void fail_fetch(size_t length, size_t matching_fetch) {
    failure_->length = length;
    failure_->remaining = matching_fetch;
  }
  void fail_overwrite(size_t length, size_t prefix, bool fail_restore) {
    failure_->write_length = length;
    failure_->write_prefix = prefix;
    failure_->fail_restore = fail_restore;
  }
  void after_fetch(std::function<void(size_t, size_t)> callback) {
    failure_->after_fetch = std::move(callback);
  }

 private:
  IndexStorage::Pointer storage_;
  std::shared_ptr<FlatStorageFailure> failure_;
  std::function<void(File::NativeHandle)> after_create_rollback_file_;
};

}  // namespace

TEST_F(FlatStreamerTest, WideOverwriteRestoresBeforeRetry) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const size_t dimension = std::max<size_t>(16384, kVectorPageSize);
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension);
  auto backing = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, backing);
  auto storage = std::make_shared<FailingFlatStorage>(backing);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  const auto path = dir_ + "wide-overwrite";
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const std::vector<float> original(dimension, 1.0f);
  const std::vector<float> updated(dimension, 7.0f);
  ASSERT_EQ(
      0, streamer->add_with_id_impl(0, original.data(), query_meta, context));
  ASSERT_EQ(0, streamer->flush(0));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);

  const auto overwrite_with_two_pages = [&](int expected) {
    for (int i = 0; i < 4; ++i)
      BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
    const size_t available = budget.available();
    const size_t working_pages = 2 * kVectorPageSize;
    ASSERT_GT(available, working_pages);
    const size_t held = available - working_pages;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });
    EXPECT_EQ(expected, streamer->add_with_id_impl(0, updated.data(),
                                                   query_meta, context));
  };

  const size_t bytes = original.size() * sizeof(float);
  storage->fail_overwrite(bytes, kVectorPageSize, false);
  overwrite_with_two_pages(IndexError_NoMemory);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, provider->get_vector(0, block));
  EXPECT_EQ(0, std::memcmp(original.data(), block.data(), bytes));
  block.reset();

  // A failed restore must never allow a read of the partially replaced row.
  storage->fail_overwrite(bytes, kVectorPageSize, true);
  overwrite_with_two_pages(IndexError_WriteData);
  EXPECT_EQ(IndexError_WriteData, provider->get_vector(0, block));
  EXPECT_EQ(nullptr, block.data());
  auto iter = provider->create_iterator();
  ASSERT_NE(nullptr, iter);
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_WriteData, iter->status());
  iter.reset();
  context->set_topk(1);
  EXPECT_EQ(IndexError_WriteData,
            streamer->search_impl(updated.data(), query_meta, context));

  WithInvalidTemporaryDirectory(dir_ + "not-a-directory",
                                [&] { overwrite_with_two_pages(0); });
  ASSERT_EQ(0, provider->get_vector(0, block));
  EXPECT_EQ(0, std::memcmp(updated.data(), block.data(), bytes));
  block.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  ASSERT_EQ(0, provider->get_vector(0, block));
  EXPECT_EQ(0, std::memcmp(updated.data(), block.data(), bytes));
  block.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

void FlatStreamerTest::verify_wide_overwrite_location(
    OverwriteLocation location) {
  namespace fs = std::filesystem;
  const auto original_directory = fs::current_path();
  const auto restore_directory = ScopeGuard::Make([&] {
    std::error_code error;
    fs::current_path(original_directory, error);
    EXPECT_FALSE(error);
  });
  const auto relative_path = fs::path(dir_) / "index" / "data";
  const auto index_path = original_directory / relative_path;
  const auto relative_index = FileHelper::PathToUtf8(relative_path);
  const auto other_directory = original_directory / dir_ / "other";
  if (location == OverwriteLocation::kAfterChdir ||
      location == OverwriteLocation::kAttachAfterChdir) {
    const auto blocked_parent = other_directory / relative_path.parent_path();
    ASSERT_TRUE(fs::create_directories(blocked_parent.parent_path()));
    // A regular file blocks the incorrectly resolved parent for any user.
    ASSERT_TRUE(std::ofstream(blocked_parent).good());
  }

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
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(relative_index, true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  std::vector<float> row(dimension, 1.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(0, row.data(), query_meta, context));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  auto reopen_path = relative_path;
  fs::perms alias_permissions = fs::perms::unknown;
  const auto restore_alias_permissions = ScopeGuard::Make([&] {
    if (alias_permissions == fs::perms::unknown) return;
    std::error_code error;
    fs::permissions(reopen_path.parent_path(), alias_permissions, error);
    EXPECT_FALSE(error);
  });
  if (location == OverwriteLocation::kSymlink) {
    ASSERT_TRUE(fs::create_directory(other_directory));
    reopen_path = other_directory / "alias";
    fs::create_symlink(index_path, reopen_path);
    alias_permissions = fs::status(other_directory).permissions();
    fs::permissions(other_directory,
                    fs::perms::owner_read | fs::perms::owner_exec);
    std::error_code error;
    ASSERT_FALSE(fs::create_directory(other_directory / "probe", error));
    ASSERT_EQ(std::errc::permission_denied, error);
  }
  ASSERT_EQ(0, storage->open(FileHelper::PathToUtf8(reopen_path), true));
  if (location == OverwriteLocation::kAttachAfterChdir)
    fs::current_path(other_directory);
  ASSERT_EQ(0, streamer->open(storage));
  if (location == OverwriteLocation::kAttachAfterChdir)
    fs::current_path(original_directory);
  context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  auto current_index = index_path;
  const auto original_parent = index_path.parent_path();
  if (location == OverwriteLocation::kMovedParent ||
      location == OverwriteLocation::kMovedParentWithBlocker) {
    fs::rename(original_parent, other_directory);
    current_index = other_directory / index_path.filename();
    if (location == OverwriteLocation::kMovedParentWithBlocker)
      ASSERT_TRUE(std::ofstream(original_parent).good());
  }

  for (int i = 0; i < 4; ++i)
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
  const size_t available = budget.available();
  const size_t working_pages = 2 * kVectorPageSize;
  ASSERT_GT(available, working_pages);
  std::fill(row.begin(), row.end(), 7.0f);
  WithInvalidTemporaryDirectory(dir_ + "not-a-directory", [&] {
    if (location == OverwriteLocation::kAfterChdir)
      fs::current_path(other_directory);
    const size_t held = available - working_pages;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });
    const auto overwrite = [&] {
      EXPECT_EQ(0,
                streamer->add_with_id_impl(0, row.data(), query_meta, context));
    };
#if !defined(_WIN32)
    if (location == OverwriteLocation::kTwoSpareDescriptors) {
      WithTwoSpareFileDescriptors(overwrite);
      return;
    }
#endif
    overwrite();
  });
  fs::current_path(original_directory);

  if (location == OverwriteLocation::kMovedParent)
    EXPECT_FALSE(fs::exists(original_parent));
  if (location == OverwriteLocation::kMovedParentWithBlocker)
    EXPECT_TRUE(fs::is_regular_file(original_parent));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(FileHelper::PathToUtf8(current_index), false));
  ASSERT_EQ(0, streamer->open(storage));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, provider->get_vector(0, block));
  EXPECT_EQ(0,
            std::memcmp(row.data(), block.data(), row.size() * sizeof(float)));
  block.reset();
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, WideOverwriteUsesOriginalIndexPathAfterChdir) {
  verify_wide_overwrite_location(OverwriteLocation::kAfterChdir);
}

TEST_F(FlatStreamerTest, WideOverwriteUsesStoragePathWhenAttachedAfterChdir) {
  verify_wide_overwrite_location(OverwriteLocation::kAttachAfterChdir);
}

#if !defined(_WIN32)
TEST_F(FlatStreamerTest, WideOverwriteUsesIndexParentBehindSymlink) {
  if (geteuid() == 0) GTEST_SKIP() << "Requires directory permissions";
  verify_wide_overwrite_location(OverwriteLocation::kSymlink);
}

TEST_F(FlatStreamerTest, WideOverwriteFollowsMovedIndexParent) {
  verify_wide_overwrite_location(OverwriteLocation::kMovedParent);
}

TEST_F(FlatStreamerTest, WideOverwriteIgnoresBlockerAtOldIndexParent) {
  verify_wide_overwrite_location(OverwriteLocation::kMovedParentWithBlocker);
}

TEST_F(FlatStreamerTest, WideOverwriteWithTwoSpareFileDescriptors) {
  verify_wide_overwrite_location(OverwriteLocation::kTwoSpareDescriptors);
}

TEST_F(FlatStreamerTest, PendingOverwriteRecoveryCleansMovedDirectory) {
  namespace fs = std::filesystem;
  const auto parent = fs::path(dir_) / "original";
  const auto moved_parent = fs::path(dir_) / "moved";
  const auto index = parent / "index";
  const auto moved_index = moved_parent / index.filename();
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const size_t dimension = std::max<size_t>(16384, kVectorPageSize);
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension);
  auto backing = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, backing);
  auto storage = std::make_shared<FailingFlatStorage>(backing);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(FileHelper::PathToUtf8(index), true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const std::vector<float> original(dimension, 1.0f);
  const std::vector<float> updated(dimension, 7.0f);
  ASSERT_EQ(
      0, streamer->add_with_id_impl(0, original.data(), query_meta, context));
  ASSERT_EQ(0, streamer->flush(0));

  const size_t bytes = original.size() * sizeof(float);
  storage->fail_overwrite(bytes, kVectorPageSize, true);
  WithInvalidTemporaryDirectory(dir_ + "not-a-directory", [&] {
    WithTwoAvailableBufferPages([&] {
      EXPECT_EQ(
          IndexError_WriteData,
          streamer->add_with_id_impl(0, updated.data(), query_meta, context));
    });
  });
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(IndexError_WriteData, provider->get_vector(0, block));
  EXPECT_EQ(nullptr, block.data());

  for (const auto &entry : fs::directory_iterator(parent))
    EXPECT_EQ(index, entry.path());
  fs::rename(parent, moved_parent);
  {
    const auto permissions = fs::status(moved_parent).permissions();
    const auto restore_permissions = ScopeGuard::Make([&] {
      std::error_code error;
      fs::permissions(moved_parent, permissions, error);
      EXPECT_FALSE(error);
    });
    fs::permissions(moved_parent,
                    fs::perms::owner_read | fs::perms::owner_exec);
    ASSERT_EQ(0, streamer->flush(0));
    EXPECT_TRUE(fs::is_regular_file(moved_index));
    for (const auto &entry : fs::directory_iterator(moved_parent))
      EXPECT_EQ(moved_index, entry.path());
  }
  EXPECT_FALSE(fs::exists(parent));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(FileHelper::PathToUtf8(moved_index), false));
  ASSERT_EQ(0, streamer->open(storage));
  ASSERT_EQ(0, provider->get_vector(0, block));
  EXPECT_EQ(0, std::memcmp(original.data(), block.data(), bytes));
  block.reset();
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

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
      WithInvalidTemporaryDirectory(
          FileHelper::PathToUtf8(original_directory / dir_ / "not-a-directory"),
          [&] {
            WithTwoAvailableBufferPages([&] {
              EXPECT_EQ(0, streamer->add_with_id_impl(0, row.data(), query_meta,
                                                      context));
            });
          });
    }
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, WideOverwriteUsesScratchWhenIndexParentIsReadOnly) {
  if (geteuid() == 0) GTEST_SKIP() << "Requires directory permissions";
  namespace fs = std::filesystem;
  const auto parent = fs::absolute(dir_ + "protected-index");
  const auto scratch = fs::absolute(dir_ + "scratch");
  ASSERT_TRUE(fs::create_directories(parent));
  ASSERT_TRUE(fs::create_directory(scratch));
  const char *previous_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = previous_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? previous_tmpdir : "";
  const auto restore_tmpdir = ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", scratch.c_str(), 1));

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
  const auto path = (parent / "data").string();
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  std::vector<float> row(dimension, 1.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(0, row.data(), query_meta, context));
  ASSERT_EQ(0, streamer->flush(0));

  const auto permissions = fs::status(parent).permissions();
  const auto restore_permissions = ScopeGuard::Make([&] {
    std::error_code error;
    fs::permissions(parent, permissions, error);
    EXPECT_FALSE(error);
  });
  std::error_code error;
  fs::permissions(parent, fs::perms::owner_read | fs::perms::owner_exec, error);
  ASSERT_FALSE(error);
  ASSERT_FALSE(fs::create_directory(parent / "probe", error));
  ASSERT_EQ(std::errc::permission_denied, error);

  for (int i = 0; i < 4; ++i)
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
  const size_t available = budget.available();
  const size_t working_pages = 2 * kVectorPageSize;
  ASSERT_GT(available, working_pages);
  std::fill(row.begin(), row.end(), 7.0f);
  {
    const size_t held = available - working_pages;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });
    ASSERT_EQ(0,
              streamer->add_with_id_impl(0, row.data(), query_meta, context));
  }
  EXPECT_TRUE(fs::is_empty(scratch));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, false));
  ASSERT_EQ(0, streamer->open(storage));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, provider->get_vector(0, block));
  EXPECT_EQ(0,
            std::memcmp(row.data(), block.data(), row.size() * sizeof(float)));
  block.reset();
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, WideOverwriteRetriesAfterShortUndoWrite) {
  namespace fs = std::filesystem;
  const auto parent = fs::absolute(dir_ + "index");
  const auto path = parent / "data";
  const auto scratch = fs::absolute(dir_ + "scratch");
  ASSERT_TRUE(fs::create_directories(parent));
  ASSERT_TRUE(fs::create_directory(scratch));
  const char *temp = std::getenv("TMPDIR");
  const std::string saved_temp = temp ? temp : "";
  const bool had_temp = temp != nullptr;
  const auto restore_temp = ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_temp ? setenv("TMPDIR", saved_temp.c_str(), 1)
                          : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", scratch.c_str(), 1));

  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });
  const size_t dimension = std::max<size_t>(16384, kVectorPageSize);
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension);
  auto backing = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, backing);
  auto storage = std::make_shared<FailingFlatStorage>(backing);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path.string(), true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const std::vector<float> original(dimension, 1.0f);
  const std::vector<float> updated(dimension, 7.0f);
  ASSERT_EQ(
      0, streamer->add_with_id_impl(0, original.data(), query_meta, context));
  ASSERT_EQ(0, streamer->flush(0));

  for (int i = 0; i < 4; ++i)
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
  const size_t available = budget.available();
  const size_t working_pages = 2 * kVectorPageSize;
  ASSERT_GT(available, working_pages);

  struct rlimit saved_limit;
  ASSERT_EQ(0, getrlimit(RLIMIT_FSIZE, &saved_limit));
  int primary_undo = -1;
  const auto close_primary = ScopeGuard::Make([&] {
    if (primary_undo != -1) close(primary_undo);
  });
  storage->after_create_rollback_file([&](File::NativeHandle descriptor) {
    ASSERT_EQ(-1, primary_undo);
    primary_undo = fcntl(descriptor, F_DUPFD_CLOEXEC, 0);
    ASSERT_GE(primary_undo, 0);
  });
  size_t first_offset = 0;
  size_t first_length = 0;
  bool used_fallback = false;
  int result;
  {
    struct sigaction ignore {};
    struct sigaction saved_action;
    ignore.sa_handler = SIG_IGN;
    sigemptyset(&ignore.sa_mask);
    ASSERT_EQ(0, sigaction(SIGXFSZ, &ignore, &saved_action));
    const auto restore_limit = ScopeGuard::Make([&] {
      EXPECT_EQ(0, setrlimit(RLIMIT_FSIZE, &saved_limit));
      EXPECT_EQ(0, sigaction(SIGXFSZ, &saved_action, nullptr));
    });
    const size_t held = available - working_pages;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });

    // The undo file is already open when the first source chunk is fetched.
    // Limit only the ensuing write, then lift the limit for the fallback.
    storage->after_fetch([&](size_t offset, size_t length) {
      if (primary_undo == -1 || used_fallback) return;
      if (first_length != 0) {
        ASSERT_EQ(0, setrlimit(RLIMIT_FSIZE, &saved_limit));
        EXPECT_EQ(first_offset, offset);
        EXPECT_EQ(first_length, length);
        used_fallback = true;
        return;
      }
      struct stat info {};
      ASSERT_EQ(0, fstat(primary_undo, &info));
      EXPECT_EQ(0, info.st_size);
      EXPECT_EQ(0, info.st_nlink);
      first_offset = offset;
      first_length = length;
      const struct rlimit limit {
        static_cast<rlim_t>(length / 2), saved_limit.rlim_max
      };
      ASSERT_EQ(0, setrlimit(RLIMIT_FSIZE, &limit));
    });
    result = streamer->add_with_id_impl(0, updated.data(), query_meta, context);
    storage->after_fetch({});
  }
  storage->after_create_rollback_file({});
  ASSERT_GE(primary_undo, 0);
  struct stat info {};
  ASSERT_EQ(0, fstat(primary_undo, &info));
  EXPECT_GT(info.st_size, 0);
  EXPECT_EQ(static_cast<off_t>(first_length / 2), info.st_size);
  EXPECT_TRUE(used_fallback);
  EXPECT_TRUE(fs::is_empty(scratch));
  auto remaining = fs::directory_iterator(parent);
  ASSERT_NE(fs::directory_iterator{}, remaining);
  EXPECT_EQ(path, remaining->path());
  EXPECT_EQ(fs::directory_iterator{}, ++remaining);
  ASSERT_EQ(0, result);

  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path.string(), false));
  ASSERT_EQ(0, streamer->open(storage));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, provider->get_vector(0, block));
  EXPECT_EQ(0, std::memcmp(updated.data(), block.data(),
                           updated.size() * sizeof(float)));
  block.reset();
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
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

TEST_F(FlatStreamerTest, BufferPoolDumpUsesMemoryThenOutputScratch) {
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
  IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  // The larger case promotes a non-ordinal prefix and exercises merge sorting.
  for (const uint32_t count : {2u, 5000u}) {
    SCOPED_TRACE(count);
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, storage);
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(dir_ + "bp-dump-source", true));
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    ASSERT_NE(nullptr, context);

    std::array<float, dim> vector{};
    for (uint32_t i = 0; i < count; ++i) {
      vector.fill(static_cast<float>(i));
      ASSERT_EQ(0, streamer->add_impl(count + 17 - i, vector.data(), query_meta,
                                      context));
    }

    const auto output = FileHelper::PathToUtf8(output_directory / "dump");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(output));
    auto segment_dumper =
        std::make_shared<RecordingSegmentDumper>(dumper, "flat");
    WithInvalidTemporaryDirectory(dir_ + "not-a-directory", [&] {
      ASSERT_EQ(0, streamer->dump(segment_dumper));
    });
    EXPECT_EQ(count == 2 ? 0u : 1u, segment_dumper->scratch_requests);
    ASSERT_EQ(0, segment_dumper->close());
    ASSERT_EQ(0, dumper->close());
    EXPECT_EQ(
        1, std::distance(std::filesystem::directory_iterator(output_directory),
                         std::filesystem::directory_iterator{}));
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
    ASSERT_TRUE(File::Delete(dir_ + "bp-dump-source"));

    auto read_storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, read_storage);
    ASSERT_NE(nullptr, searcher);
    ASSERT_EQ(0, read_storage->init({}));
    ASSERT_EQ(0, read_storage->open(output, false));
    auto flat =
        std::make_shared<IndexSegmentStorage>(read_storage->get("flat"));
    ASSERT_EQ(0, flat->open("", false));
    ASSERT_EQ(0, searcher->init({}));
    ASSERT_EQ(0, searcher->load(flat, nullptr));
    auto provider = searcher->create_provider();
    ASSERT_NE(nullptr, provider);
    EXPECT_EQ(count, provider->count());
    for (uint32_t i = 0; i < count; ++i) {
      vector.fill(static_cast<float>(i));
      IndexStorage::MemoryBlock block;
      ASSERT_EQ(0, provider->get_vector(count + 17 - i, block));
      ASSERT_NE(nullptr, block.data());
      EXPECT_TRUE(std::equal(vector.begin(), vector.end(),
                             static_cast<const float *>(block.data())));
    }
  }
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif
