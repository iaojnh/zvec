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
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "interface/indexes/buffered_input.h"
#include "utility/temporary_buffer_storage.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if !defined(_WIN32)
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace zvec {
namespace core::testing {
int &merged_iterator_create_skip();
int &merged_iterator_create_failures();
int &merged_iterator_read_skip();
int &merged_iterator_read_failures();
}  // namespace core::testing
namespace core_interface::testing {
int &buffered_ordinal_read_failures();
}  // namespace core_interface::testing

namespace {

class SharedBuildInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto &pool = ailego::PoolPayloadBudget::get_instance();
    previous_capacity_ = pool.capacity();
    ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    auto directory =
        std::filesystem::path("shared-build-input-" + std::to_string(stamp));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    directory_ = std::move(directory);
  }

  void TearDown() override {
    if (!directory_.empty()) {
      std::error_code error;
      std::filesystem::remove_all(directory_, error);
      EXPECT_FALSE(error);
    }
    EXPECT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(previous_capacity_));
  }

  std::filesystem::path directory_;
  size_t previous_capacity_{0};
};

TEST_F(SharedBuildInputTest, BufferedInputOrdersSparseKeysAndKeepsLatestValue) {
  const std::string prefix =
      ailego::FileHelper::PathToUtf8(directory_ / "input");
  auto input = std::make_shared<core_interface::BufferedInput>(
      core::IndexQueryMeta(core::IndexMeta::DT_FP32, 2), prefix);
  const std::array<float, 2> first{1.0F, 2.0F};
  const std::array<float, 2> original{4.0F, 5.0F};
  const std::array<float, 2> updated{8.0F, 9.0F};
  ASSERT_EQ(0, input->add(500003, original.data()));
  ASSERT_EQ(0, input->add(2, first.data()));
  ASSERT_EQ(0, input->add(500003, updated.data()));
  EXPECT_EQ(2u, input->count());

  auto unprepared = input->create_iterator();
  ASSERT_NE(nullptr, unprepared);
  EXPECT_FALSE(unprepared->is_valid());
  EXPECT_EQ(core::IndexError_NoReady, unprepared->status());
  EXPECT_EQ(core::IndexError_NoReady, input->status());
  unprepared.reset();
  ASSERT_EQ(0, input->prepare());
  EXPECT_EQ(0, input->status());

  std::string fetched;
  EXPECT_EQ(core::IndexError_NoExist, input->fetch(3, &fetched));
  ASSERT_EQ(0, input->fetch(500003, &fetched));
  ASSERT_EQ(sizeof(updated), fetched.size());
  EXPECT_EQ(0, std::memcmp(updated.data(), fetched.data(), fetched.size()));

  auto reader = input->create_iterator();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(2u, reader->key());
  EXPECT_EQ(0, std::memcmp(first.data(), reader->data(), sizeof(first)));
  reader->next();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(500003u, reader->key());
  EXPECT_EQ(0, std::memcmp(updated.data(), reader->data(), sizeof(updated)));
  reader->next();
  EXPECT_FALSE(reader->is_valid());
  EXPECT_EQ(0, reader->status());
  reader.reset();
  input->clear();
  EXPECT_EQ(0u, input->count());
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, TemporaryScratchIsDiscardedWithoutPublishing) {
  const auto output = directory_ / "index";
  core::TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(
                   ailego::FileHelper::PathToUtf8(output), &scratch));
#if defined(_WIN32)
  const std::filesystem::directory_iterator end;
  auto entry = std::filesystem::directory_iterator(directory_);
  ASSERT_NE(end, entry);
  ASSERT_TRUE(entry->is_directory());
  const auto private_directory = entry->path();
  ASSERT_EQ(end, ++entry);
  auto file = std::filesystem::directory_iterator(private_directory);
  ASSERT_NE(end, file);
  ASSERT_TRUE(file->is_regular_file());
  ASSERT_EQ(end, ++file);
#else
  // POSIX unlinks the scratch file and its private directory immediately after
  // open so abnormal process termination cannot leave scratch files behind.
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
#endif
  EXPECT_FALSE(std::filesystem::exists(output));
  ASSERT_EQ(0, scratch->storage()->append("rows", ailego::kVectorPageSize));
  auto segment = scratch->storage()->get("rows");
  ASSERT_NE(nullptr, segment);
  const std::vector<char> row(ailego::kVectorPageSize, 'x');
  {
    auto &budget = ailego::PoolPayloadBudget::get_instance();
    const size_t held = budget.available();
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ailego::ScopeGuard::Make([&] { budget.release_external(held); });
    EXPECT_EQ(0u, segment->write(0, row.data(), row.size()));
    EXPECT_EQ(core::IndexError_NoMemory, segment->write_error());
    EXPECT_EQ(0u, segment->data_size());
  }
  ASSERT_EQ(row.size(), segment->write(0, row.data(), row.size()));
  std::vector<char> fetched(row.size());
  ASSERT_EQ(fetched.size(), segment->fetch(0, fetched.data(), fetched.size()));
  EXPECT_EQ(row, fetched);
  segment.reset();

  auto pool = scratch->storage()->vec_buffer_pool();
  ASSERT_NE(nullptr, pool);
  const auto flushed = pool->stats().dirty_flush;
  ASSERT_EQ(0, scratch->storage()->close());
  EXPECT_EQ(flushed, pool->stats().dirty_flush);
  pool.reset();
  scratch.reset();
#if defined(_WIN32)
  EXPECT_FALSE(std::filesystem::exists(private_directory));
#endif
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
  EXPECT_FALSE(std::filesystem::exists(output));
  EXPECT_TRUE(std::filesystem::is_directory(directory_));
}

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest, ClosingAfterChangingDirectoryDiscardsInput) {
  using namespace core_interface;
  constexpr uint32_t kDimension = 64;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  const auto input_directory = directory_ / "input";
  const auto other_directory = directory_ / "other";
  ASSERT_TRUE(std::filesystem::create_directory(input_directory));
  ASSERT_TRUE(std::filesystem::create_directory(other_directory));

  const auto param = IVFIndexParamBuilder()
                         .with_metric_type(MetricType::kL2sq)
                         .with_data_type(DataType::DT_FP32)
                         .with_dimension(kDimension)
                         .with_n_list(1)
                         .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(input_directory / "index");
  ASSERT_EQ(0, index->open(path, {bp, true}));
  const std::array<float, kDimension> row{};
  ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));
#if defined(_WIN32)
  ASSERT_FALSE(std::filesystem::is_empty(input_directory));
#else
  EXPECT_TRUE(std::filesystem::is_empty(input_directory));
#endif

  const auto original_directory = std::filesystem::current_path();
  const auto restore_directory = ailego::ScopeGuard::Make([&] {
    std::error_code error;
    std::filesystem::current_path(original_directory, error);
    EXPECT_FALSE(error);
  });
  std::filesystem::current_path(other_directory);
  ASSERT_EQ(0, index->close());
  EXPECT_TRUE(std::filesystem::is_empty(original_directory / input_directory));
}

#endif

TEST_F(SharedBuildInputTest, ScratchNameDoesNotDependOnOutputNameLength) {
  const auto output = directory_ / std::string(255, 'x');
  const auto prefix = ailego::FileHelper::PathToUtf8(output) + ".input";
  core::TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
#if defined(_WIN32)
  const std::filesystem::directory_iterator end;
  auto entry = std::filesystem::directory_iterator(directory_);
  ASSERT_NE(end, entry);
  ASSERT_TRUE(entry->is_directory());
  auto file = std::filesystem::directory_iterator(entry->path());
  ASSERT_EQ(end, ++entry);
  ASSERT_NE(end, file);
  ASSERT_TRUE(file->is_regular_file());
  ASSERT_EQ(end, ++file);
#else
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
#endif
  scratch.reset();
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, FailedScratchAdmissionCleansUpBeforeRetry) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(512));
  const std::string prefix =
      ailego::FileHelper::PathToUtf8(directory_ / "retry");
  core::TemporaryBufferStorage::Pointer scratch;
  EXPECT_EQ(core::IndexError_NoMemory,
            core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  EXPECT_EQ(nullptr, scratch);
  EXPECT_TRUE(std::filesystem::is_empty(directory_));

  ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  scratch.reset();
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, ConcurrentAddAndCountFlushAreSynchronized) {
  using namespace core_interface;
  constexpr uint32_t kDimension = 32;
  constexpr uint32_t kCount = 256;
  const auto param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(directory_ / "concurrent");
  ASSERT_EQ(
      0, index->open(path, {StorageOptions::StorageType::kBufferPool, true}));

  std::atomic<bool> done{false};
  std::atomic<int> flush_error{0};
  std::atomic<bool> count_regressed{false};
  std::thread reader([&] {
    uint32_t previous = 0;
    while (!done.load(std::memory_order_acquire)) {
      const uint32_t current = index->get_doc_count();
      if (current < previous || current > kCount) {
        count_regressed.store(true, std::memory_order_relaxed);
      }
      previous = current;
      const int ret = index->flush();
      if (ret != 0) flush_error.store(ret, std::memory_order_relaxed);
    }
  });

  std::array<float, kDimension> row;
  for (uint32_t id = 0; id < kCount; ++id) {
    row.fill(static_cast<float>(id + 1));
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
  }
  done.store(true, std::memory_order_release);
  reader.join();

  EXPECT_EQ(0, flush_error.load());
  EXPECT_FALSE(count_regressed.load());
  EXPECT_EQ(kCount, index->get_doc_count());
  ASSERT_EQ(0, index->close());
}

#if RABITQ_SUPPORTED
TEST_F(SharedBuildInputTest, IvfRabitqReopenTrainedIndexSwitchesTarget) {
  using namespace core_interface;
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kFirstCount = 32;
  constexpr uint32_t kSecondCount = 48;
  const auto param = IVFRabitqIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
  const auto first_path = ailego::FileHelper::PathToUtf8(directory_ / "first");
  const auto second_path =
      ailego::FileHelper::PathToUtf8(directory_ / "second");
  auto build_file = [&](const std::string &path, uint32_t count) {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kMMAP, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < count; ++id) {
      row.fill(static_cast<float>(id + 1));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());
  };
  build_file(first_path, kFirstCount);
  build_file(second_path, kSecondCount);

  auto reader = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->open(first_path,
                            {StorageOptions::StorageType::kMMAP, false, true}));
  EXPECT_EQ(kFirstCount, reader->get_doc_count());
  // A failed reopen must keep the currently loaded index usable.
  EXPECT_NE(0,
            reader->open(ailego::FileHelper::PathToUtf8(directory_ / "missing"),
                         {StorageOptions::StorageType::kMMAP, false, true}));
  EXPECT_EQ(kFirstCount, reader->get_doc_count());
  ASSERT_EQ(0, reader->open(second_path,
                            {StorageOptions::StorageType::kMMAP, false, true}));
  EXPECT_EQ(kSecondCount, reader->get_doc_count());
  ASSERT_EQ(0, reader->close());
}

#endif

#if !defined(_WIN32)
TEST_F(SharedBuildInputTest, ClosingAfterRenamingOutputParentDiscardsInput) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  const auto input_directory = directory_ / "input";
  const auto moved_directory = directory_ / "moved";
  ASSERT_TRUE(fs::create_directory(input_directory));

  const auto param = IVFIndexParamBuilder()
                         .with_metric_type(MetricType::kL2sq)
                         .with_data_type(DataType::DT_FP32)
                         .with_dimension(4)
                         .with_n_list(1)
                         .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto path = ailego::FileHelper::PathToUtf8(input_directory / "index");
  ASSERT_EQ(0, index->open(path, {bp, true}));
  const std::array<float, 4> row{1.0F, 2.0F, 3.0F, 4.0F};
  ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));
  EXPECT_TRUE(fs::is_empty(input_directory));

  fs::rename(input_directory, moved_directory);
  const auto unrelated_directory = input_directory / "unrelated";
  ASSERT_TRUE(fs::create_directories(unrelated_directory));

  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(0, &fetched));
  EXPECT_EQ(
      std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
      std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->close());
  EXPECT_TRUE(fs::is_empty(moved_directory));
  EXPECT_TRUE(fs::is_directory(unrelated_directory));
}

TEST_F(SharedBuildInputTest, DeepDirectoryRelativePathBuildsAndCleansUp) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kCount = 64;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  const int original_cwd_fd = ::open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  ASSERT_NE(-1, original_cwd_fd);
  const auto root = fs::absolute(directory_ / "deep");
  ASSERT_TRUE(fs::create_directory(root));
  std::vector<std::string> segments;
  auto restore_and_cleanup = ailego::ScopeGuard::Make([&] {
    for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
      if (::chdir("..") == 0) {
        (void)::rmdir(it->c_str());
      }
    }
    EXPECT_EQ(0, ::fchdir(original_cwd_fd));
    ::close(original_cwd_fd);
    std::error_code ec;
    fs::remove_all(root, ec);
  });

  ASSERT_EQ(0, ::chdir(root.c_str()));
  size_t absolute_len = root.string().size();
  const std::string segment(80, 'd');
  while (absolute_len <= 1073) {
    ASSERT_EQ(0, ::mkdir(segment.c_str(), S_IRWXU));
    ASSERT_EQ(0, ::chdir(segment.c_str()));
    segments.push_back(segment);
    absolute_len += 1 + segment.size();
  }
  ASSERT_GT(absolute_len, 1073u);

  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build());
#endif
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif

  for (const auto &param : params) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    const std::string output = "output.index";
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(output, {bp, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < kCount; ++id) {
      row.fill(static_cast<float>(id + 1));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());

    // Only the published output file should remain in the deep directory.
    size_t entries = 0;
    for (const auto &entry : fs::directory_iterator(".")) {
      EXPECT_EQ(output, entry.path().filename().string());
      ++entries;
    }
    EXPECT_EQ(1u, entries);

    ASSERT_EQ(0, index->open(output, {bp, false, true}));
    EXPECT_EQ(kCount, index->get_doc_count());
    if (param->index_type != IndexType::kIVFRabitq) {
      for (uint32_t id : {0u, kCount / 2, kCount - 1}) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, index->fetch(id, &fetched));
        row.fill(static_cast<float>(id + 1));
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
    }
    ASSERT_EQ(0, index->close());
    ASSERT_EQ(0, ::unlink(output.c_str()));
  }
}

TEST_F(SharedBuildInputTest, CloseRetriesFailedEarlyFileAndDirectoryUnlinks) {
  using namespace core_interface;
  namespace fs = std::filesystem;
  constexpr uint32_t kDimension = 32;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;

  struct HookState {
    bool fail_file_unlink{false};
    fs::path parent_dir;
    std::string scratch_dir_name;
    bool invoked{false};
  };
  static HookState hook_state;
  const auto reset_hook = ailego::ScopeGuard::Make([&] {
    core::TemporaryBufferStorage::before_early_unlink_hook() = nullptr;
    hook_state = {};
  });
  core::TemporaryBufferStorage::before_early_unlink_hook() =
      [](int parent_fd, const std::string &directory_name,
         const std::string & /*relative_path*/) {
        hook_state.invoked = true;
        hook_state.scratch_dir_name = directory_name;
        if (hook_state.fail_file_unlink) {
          (void)::fchmodat(parent_fd, directory_name.c_str(), 0500, 0);
        } else {
          std::error_code ec;
          fs::permissions(hook_state.parent_dir, static_cast<fs::perms>(0555),
                          ec);
        }
      };

  for (bool fail_file_unlink : {true, false}) {
    SCOPED_TRACE(fail_file_unlink ? "file_unlink_fails" : "dir_unlink_fails");
    const auto input_dir =
        directory_ / (fail_file_unlink ? "retry_file" : "retry_dir");
    ASSERT_TRUE(fs::create_directory(input_dir));
    const auto restore_perms = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      fs::permissions(input_dir, static_cast<fs::perms>(0755), ec);
      if (!hook_state.scratch_dir_name.empty()) {
        fs::permissions(input_dir / hook_state.scratch_dir_name,
                        static_cast<fs::perms>(0700), ec);
      }
    });

    hook_state = {};
    hook_state.fail_file_unlink = fail_file_unlink;
    hook_state.parent_dir = input_dir;

    const auto param = IVFIndexParamBuilder()
                           .with_data_type(DataType::DT_FP32)
                           .with_metric_type(MetricType::kL2sq)
                           .with_dimension(kDimension)
                           .with_n_list(1)
                           .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0,
              index->open(ailego::FileHelper::PathToUtf8(input_dir / "index"),
                          {bp, true}));
    std::array<float, kDimension> row;
    row.fill(3.5F);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));
    ASSERT_TRUE(hook_state.invoked);
    ASSERT_FALSE(hook_state.scratch_dir_name.empty());

    const auto scratch_dir = input_dir / hook_state.scratch_dir_name;
    if (!fs::exists(scratch_dir)) {
      ASSERT_EQ(0, index->close());
      GTEST_SKIP() << "Directory write permissions are not enforced";
    }
    if (fail_file_unlink) {
      EXPECT_TRUE(fs::exists(scratch_dir / "data"));
      fs::permissions(scratch_dir, static_cast<fs::perms>(0700));
    } else {
      EXPECT_TRUE(fs::is_empty(scratch_dir));
      fs::permissions(input_dir, static_cast<fs::perms>(0755));
    }

    VectorDataBuffer fetched;
    ASSERT_EQ(0, index->fetch(0, &fetched));
    EXPECT_EQ(
        std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

    ASSERT_EQ(0, index->close());
    EXPECT_TRUE(fs::is_empty(input_dir));
  }
}

TEST_F(SharedBuildInputTest,
       BufferedInputPrivateTempDescriptorsSetCloseOnExec) {
  using namespace core_interface;
  constexpr size_t kDimension = 16;

  auto list_open_fds = []() {
    std::vector<int> fds;
    for (int fd = 3; fd < 512; ++fd) {
      if (::fcntl(fd, F_GETFD) != -1) {
        fds.push_back(fd);
      }
    }
    return fds;
  };

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .with_n_iters(2)
                       .build();
  const auto target_path = directory_ / "cloexec_temp.ivf";
  auto index = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(ailego::FileHelper::PathToUtf8(target_path),
                           {StorageOptions::StorageType::kBufferPool, true}));

  const auto before_fds = list_open_fds();
  std::array<float, kDimension> row{};
  row.fill(1.0F);
  ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 0));

  const auto after_fds = list_open_fds();
  std::vector<int> newly_opened;
  for (int fd : after_fds) {
    if (std::find(before_fds.begin(), before_fds.end(), fd) ==
        before_fds.end()) {
      newly_opened.push_back(fd);
      const int flags = ::fcntl(fd, F_GETFD);
      ASSERT_NE(-1, flags) << "fd=" << fd;
      EXPECT_NE(0, flags & FD_CLOEXEC) << "fd=" << fd << " missing FD_CLOEXEC";
    }
  }
  EXPECT_GE(newly_opened.size(), 2u);

  ASSERT_EQ(0, index->close());
  for (int fd : newly_opened) {
    EXPECT_EQ(-1, ::fcntl(fd, F_GETFD)) << "fd=" << fd << " leaked after close";
  }
}

#endif

TEST_F(SharedBuildInputTest,
       MergeSequentialIteratorNoMemoryPropagatesAndRetries) {
  using core_interface::DataType;
  using core_interface::DenseVector;
  using core_interface::DenseVectorBuffer;
  using core_interface::DiskAnnIndexParamBuilder;
  using core_interface::FlatIndexParamBuilder;
  using core_interface::Index;
  using core_interface::IndexFactory;
  using core_interface::IVFIndexParamBuilder;
  using core_interface::MetricType;
  using core_interface::StorageOptions;
  using core_interface::VectorData;
  using core_interface::VectorDataBuffer;
  namespace fs = std::filesystem;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core::testing::merged_iterator_create_failures() = 0;
      core::testing::merged_iterator_read_failures() = 0;
    }
  } reset_guard;

  constexpr size_t kDimension = 8;
  constexpr uint32_t kIvfCount = 32;
  const auto bp = StorageOptions::StorageType::kBufferPool;

  auto verify_vectors = [&](const Index::Pointer &index, uint32_t count) {
    ASSERT_EQ(count, index->get_doc_count());
    for (uint32_t id = 0; id < count; ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, index->fetch(id, &fetched));
      std::array<float, kDimension> expected;
      for (size_t d = 0; d < kDimension; ++d) {
        expected[d] = static_cast<float>(id * kDimension + d + 1);
      }
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            sizeof(expected)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
  };

  // 1. IVF merge(): both iterator creation NoMemory and row-read NoMemory
  // propagate IndexError_NoMemory to public merge(), then retry succeeds and
  // publishes matching keys and vectors.
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(
        0, source->open(ailego::FileHelper::PathToUtf8(directory_ / "ivf_src"),
                        {StorageOptions::StorageType::kMMAP, true}));
    std::array<float, kDimension> row;
    for (uint32_t id = 0; id < kIvfCount; ++id) {
      for (size_t d = 0; d < kDimension; ++d) {
        row[d] = static_cast<float>(id * kDimension + d + 1);
      }
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto ivf_param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
    for (bool fail_create : {true, false}) {
      SCOPED_TRACE(fail_create ? "ivf_create_oom" : "ivf_read_oom");
      const auto target_path =
          directory_ / (fail_create ? "ivf_create_retry" : "ivf_read_retry");
      auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, true}));
      if (fail_create) {
        core::testing::merged_iterator_create_failures() = 1;
      } else {
        core::testing::merged_iterator_read_failures() = 1;
      }
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_FALSE(target->is_trained());

      ASSERT_EQ(0, target->merge({source}, {}));
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());

      auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                  {bp, false, true}));
      verify_vectors(reopened, kIvfCount);
      ASSERT_EQ(0, reopened->close());
    }
    ASSERT_EQ(0, source->close());
  }

  // 2. DiskANN deferred dump retry under low BP budget (sequential fallback):
  // both create-iterator NoMemory and row-read NoMemory return
  // IndexError_NoMemory without poisoning the retained holder, and retrying
  // train() succeeds and publishes matching keys and vectors.
}

class ScopedLogCapture {
 public:
  ScopedLogCapture() : logger_(std::make_shared<CaptureLogger>()) {
    previous_level_ = ailego::Logger::LEVEL_DEBUG;
    while (previous_level_ < ailego::Logger::LEVEL_FATAL &&
           !ailego::LoggerBroker::IsLevelEnabled(previous_level_)) {
      ++previous_level_;
    }
    previous_ = ailego::LoggerBroker::Register(logger_);
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  }

  ~ScopedLogCapture() {
    ailego::LoggerBroker::SetLevel(previous_level_);
    ailego::LoggerBroker::Register(std::move(previous_));
  }

  void clear() {
    logger_->clear();
  }

  bool contains(std::string_view needle) const {
    return logger_->contains(needle);
  }

 private:
  class CaptureLogger : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format,
             va_list args) override {
      char buf[512];
      va_list copy;
      va_copy(copy, args);
      const int n = std::vsnprintf(buf, sizeof(buf), format, copy);
      va_end(copy);
      std::lock_guard<std::mutex> lk(mu_);
      if (n > 0) {
        messages_.emplace_back(
            buf, std::min<size_t>(static_cast<size_t>(n), sizeof(buf) - 1));
      } else if (format) {
        messages_.emplace_back(format);
      }
    }
    void clear() {
      std::lock_guard<std::mutex> lk(mu_);
      messages_.clear();
    }
    bool contains(std::string_view needle) const {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto &msg : messages_) {
        if (msg.find(needle) != std::string::npos) return true;
      }
      return false;
    }

   private:
    mutable std::mutex mu_;
    std::vector<std::string> messages_;
  };

  std::shared_ptr<CaptureLogger> logger_;
  ailego::Logger::Pointer previous_;
  int previous_level_{ailego::Logger::LEVEL_WARN};
};

TEST_F(SharedBuildInputTest,
       MergeSequentialIteratorNoMemoryCoversGraphCopyPqSamplingAndMips) {
  using core_interface::DataType;
  using core_interface::DenseVector;
  using core_interface::DenseVectorBuffer;
  using core_interface::DiskAnnIndexParamBuilder;
  using core_interface::FlatIndexParamBuilder;
  using core_interface::Index;
  using core_interface::IndexFactory;
  using core_interface::IVFIndexParamBuilder;
  using core_interface::MetricType;
  using core_interface::QuantizerParam;
  using core_interface::QuantizerType;
  using core_interface::StorageOptions;
  using core_interface::VectorData;
  using core_interface::VectorDataBuffer;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core::testing::merged_iterator_create_skip() = 0;
      core::testing::merged_iterator_create_failures() = 0;
      core::testing::merged_iterator_read_skip() = 0;
      core::testing::merged_iterator_read_failures() = 0;
    }
  } reset_guard;

  ScopedLogCapture logs;
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 64;
  const auto bp = StorageOptions::StorageType::kBufferPool;
  const auto mmap = StorageOptions::StorageType::kMMAP;

  // Exact in IEEE-754 FP16 so FP32 -> FP16 quantized Flat -> FP32 DiskANN
  // round-trips bit-for-bit.
  auto expected_fp32 = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] =
          static_cast<float>(id + 1) * 0.25F + static_cast<float>(d) * 0.125F;
    }
    return row;
  };

#if DISKANN_SUPPORTED
  // 1. DiskANN PQ borrowed sampling (FP32 mmap source) via PrefixIndexHolder
  // and BorrowPqTrainingSamples().
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kL2sq)
                          .with_dimension(kDimension)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "da_fp32_src"),
                     {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = expected_fp32(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto diskann_param = DiskAnnIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kDimension)
                             .with_max_degree(8)
                             .with_list_size(16)
                             .with_pq_chunk_num(4)
                             .build();
    const auto target_path = directory_ / "da_fp32_borrowed_pq";
    auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, true}));

    logs.clear();
    core::testing::merged_iterator_create_skip() = 0;
    core::testing::merged_iterator_create_failures() = 1;
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
    EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
    EXPECT_FALSE(target->is_trained());
    EXPECT_TRUE(logs.contains("Begin DiskAnnBuilder::train"));
    EXPECT_TRUE(logs.contains("PqInt8Quantizer train failed, ret=-19"));
    EXPECT_FALSE(logs.contains("Start DiskAnnBuilder::build"));

    logs.clear();
    ASSERT_EQ(0, target->merge({source}, {}));
    EXPECT_TRUE(target->is_trained());
    EXPECT_TRUE(logs.contains("Using stable source vectors for graph"));
    EXPECT_FALSE(
        logs.contains("Copied source vectors into owned graph holder"));
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*diskann_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, false, true}));
    ASSERT_EQ(kCount, reopened->get_doc_count());
    for (uint32_t id = 0; id < kCount; ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched));
      const auto row = expected_fp32(id);
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, reopened->close());
  }

  // 2 & 3. FP32 input stored with FP16 quantization in Flat -> FP32 DiskANN.
  // Decoding requires revert (non-stable pointers), so:
  //   - skip=0 / read_skip=0 hits copied PQ sampling
  //   (CollectPqTrainingSamplesStatus)
  //   - skip=1 / read_skip=kCount hits pre-graph copy
  //   (OwnedVectorHolder::CopyFrom)
  {
    auto flat_param =
        FlatIndexParamBuilder()
            .with_data_type(DataType::DT_FP32)
            .with_metric_type(MetricType::kL2sq)
            .with_dimension(kDimension)
            .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
            .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "da_fp16_src"),
                     {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = expected_fp32(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto diskann_param = DiskAnnIndexParamBuilder()
                             .with_data_type(DataType::DT_FP32)
                             .with_metric_type(MetricType::kL2sq)
                             .with_dimension(kDimension)
                             .with_max_degree(8)
                             .with_list_size(16)
                             .with_pq_chunk_num(4)
                             .build();
    struct Fp16FaultCase {
      const char *name;
      bool expect_copy_stage;
      int create_skip;
      int create_failures;
      int read_skip;
      int read_failures;
    };
    const Fp16FaultCase cases[] = {
        {"diskann_fp16_copied_pq_create_oom", false, 0, 1, 0, 0},
        {"diskann_fp16_copied_pq_read_oom", false, 0, 0, 0, 1},
        {"diskann_fp16_owned_copy_create_oom", true, 1, 1, 0, 0},
        {"diskann_fp16_owned_copy_read_oom", true, 0, 0,
         static_cast<int>(kCount), 1},
    };
    for (const auto &tc : cases) {
      SCOPED_TRACE(tc.name);
      const auto target_path = directory_ / tc.name;
      auto target = IndexFactory::CreateAndInitIndex(*diskann_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, true}));

      logs.clear();
      core::testing::merged_iterator_create_skip() = tc.create_skip;
      core::testing::merged_iterator_create_failures() = tc.create_failures;
      core::testing::merged_iterator_read_skip() = tc.read_skip;
      core::testing::merged_iterator_read_failures() = tc.read_failures;
      EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
      EXPECT_EQ(0, core::testing::merged_iterator_create_skip());
      EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
      EXPECT_EQ(0, core::testing::merged_iterator_read_skip());
      EXPECT_EQ(0, core::testing::merged_iterator_read_failures());
      EXPECT_FALSE(target->is_trained());
      if (tc.read_failures > 0) {
        EXPECT_TRUE(logs.contains("Failed to read source vector"));
      }
      if (!tc.expect_copy_stage) {
        EXPECT_TRUE(logs.contains("Begin DiskAnnBuilder::train"));
        EXPECT_TRUE(logs.contains("PqInt8Quantizer train failed, ret=-19"));
        EXPECT_FALSE(logs.contains("Start DiskAnnBuilder::build"));
      } else {
        EXPECT_TRUE(logs.contains("End DiskAnnBuilder::train"));
        EXPECT_TRUE(logs.contains("Start DiskAnnBuilder::build"));
        EXPECT_FALSE(logs.contains("Using stable source vectors for graph"));
        EXPECT_FALSE(
            logs.contains("Copied source vectors into owned graph holder"));
        EXPECT_FALSE(logs.contains("Finished saving vector"));
        EXPECT_FALSE(logs.contains("Start to generate quantized data"));
        EXPECT_FALSE(logs.contains("Create iterator for holder failed"));
      }

      logs.clear();
      ASSERT_EQ(0, target->merge({source}, {}));
      EXPECT_TRUE(target->is_trained());
      EXPECT_TRUE(
          logs.contains("Copied source vectors into owned graph holder"));
      EXPECT_FALSE(logs.contains("Using stable source vectors for graph"));
      ASSERT_EQ(0, target->close());

      auto reopened = IndexFactory::CreateAndInitIndex(*diskann_param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                  {bp, false, true}));
      ASSERT_EQ(kCount, reopened->get_doc_count());
      for (uint32_t id = 0; id < kCount; ++id) {
        VectorDataBuffer fetched;
        ASSERT_EQ(0, reopened->fetch(id, &fetched));
        const auto row = expected_fp32(id);
        EXPECT_EQ(std::string(reinterpret_cast<const char *>(row.data()),
                              sizeof(row)),
                  std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      }
      ASSERT_EQ(0, reopened->close());
    }
    ASSERT_EQ(0, source->close());
  }
#endif

  // 4. IVF InnerProduct merge: MipsConverter::train() propagates NoMemory and
  // retries cleanly on the same target.
  {
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(MetricType::kInnerProduct)
                          .with_dimension(kDimension)
                          .build();
    auto source = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(
                     ailego::FileHelper::PathToUtf8(directory_ / "ivf_ip_src"),
                     {mmap, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto row = expected_fp32(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
    }
    ASSERT_EQ(0, source->train());

    auto ivf_param = IVFIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kInnerProduct)
                         .with_dimension(kDimension)
                         .with_n_list(2)
                         .build();
    const auto target_path = directory_ / "ivf_ip_target";
    auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, true}));

    logs.clear();
    core::testing::merged_iterator_create_skip() = 0;
    core::testing::merged_iterator_create_failures() = 1;
    EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
    EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
    EXPECT_FALSE(target->is_trained());
    EXPECT_TRUE(logs.contains("Failed to create iterator of holder, ret=-19"));
    EXPECT_TRUE(logs.contains(
        "Failed to train or transform by converter MipsConverter"));

    ASSERT_EQ(0, target->merge({source}, {}));
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                                {bp, false, true}));
    ASSERT_EQ(kCount, reopened->get_doc_count());
    for (uint32_t id = 0; id < kCount; ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, reopened->fetch(id, &fetched));
      const auto row = expected_fp32(id);
      const auto &actual =
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
      ASSERT_EQ(sizeof(row), actual.size());
      std::array<float, kDimension> got{};
      std::memcpy(got.data(), actual.data(), sizeof(got));
      for (size_t d = 0; d < kDimension; ++d) {
        EXPECT_NEAR(row[d], got[d], 1e-4F);
      }
    }
    ASSERT_EQ(0, reopened->close());
  }
}

class IvfTurboPqNoMemoryTest
    : public SharedBuildInputTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(IvfTurboPqNoMemoryTest, PropagatesNoMemoryAndRetriesOnSameTarget) {
  using core_interface::DataType;
  using core_interface::DenseVector;
  using core_interface::DenseVectorBuffer;
  using core_interface::FlatIndexParamBuilder;
  using core_interface::IndexFactory;
  using core_interface::IVFIndexParamBuilder;
  using core_interface::IVFQueryParam;
  using core_interface::MetricType;
  using core_interface::PqQuantizerParam;
  using core_interface::SearchResult;
  using core_interface::StorageOptions;
  using core_interface::VectorData;
  using core_interface::VectorDataBuffer;

  struct ResetFaultGuard {
    ~ResetFaultGuard() {
      core::testing::merged_iterator_create_skip() = 0;
      core::testing::merged_iterator_create_failures() = 0;
      core::testing::merged_iterator_read_skip() = 0;
      core::testing::merged_iterator_read_failures() = 0;
    }
  } reset_guard;

  const bool fast_scan = std::get<0>(GetParam());
  const bool fail_create = std::get<1>(GetParam());
  constexpr size_t kDimension = 16;
  constexpr uint32_t kCount = 64;
  const auto bp = StorageOptions::StorageType::kBufferPool;

  auto make_row = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      const size_t sub = d / 4;
      float base = 0.0F;
      if (sub == 0) {
        base = static_cast<float>(id & 3u) * 2.0F;
      } else if (sub == 1) {
        base = static_cast<float>((id >> 2u) & 3u) * 2.0F;
      } else if (sub == 2) {
        base = static_cast<float>((id >> 4u) & 3u) * 2.0F;
      } else {
        base = static_cast<float>(id) * 0.1F;
      }
      row[d] = base + static_cast<float>(d % 4) * 0.05F;
    }
    return row;
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .with_dimension(kDimension)
                        .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0,
            source->open(ailego::FileHelper::PathToUtf8(directory_ / "pq_src"),
                         {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t id = 0; id < kCount; ++id) {
    const auto row = make_row(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->train());

  PqQuantizerParam pq(4, 4, false);
  pq.fast_scan = fast_scan;
  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .with_quantizer_param(pq)
                       .build();

  const auto target_path = directory_ / "pq_target";
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(
      0, target->open(ailego::FileHelper::PathToUtf8(target_path), {bp, true}));

  // Calls #1 (OptKmeansCluster) and #2 (IVFBuilder::build_label_index) pass;
  // call #3 enters prepare_quantizer() -> PqInt4Quantizer / PqFastQuantizer.
  ScopedLogCapture logs;
  if (fail_create) {
    core::testing::merged_iterator_create_skip() = 2;
    core::testing::merged_iterator_create_failures() = 1;
  } else {
    core::testing::merged_iterator_read_skip() = static_cast<int>(2 * kCount);
    core::testing::merged_iterator_read_failures() = 1;
  }
  EXPECT_EQ(core::IndexError_NoMemory, target->merge({source}, {}));
  EXPECT_EQ(0, core::testing::merged_iterator_create_skip());
  EXPECT_EQ(0, core::testing::merged_iterator_create_failures());
  EXPECT_EQ(0, core::testing::merged_iterator_read_skip());
  EXPECT_EQ(0, core::testing::merged_iterator_read_failures());
  EXPECT_FALSE(target->is_trained());
  EXPECT_TRUE(logs.contains("Failed to train Turbo IVF posting quantizer"));
  if (!fail_create) {
    EXPECT_TRUE(logs.contains("Failed to read source vector"));
  }

  ASSERT_EQ(0, target->merge({source}, {}));
  EXPECT_TRUE(target->is_trained());
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0, reopened->open(ailego::FileHelper::PathToUtf8(target_path),
                              {bp, false, true}));
  ASSERT_EQ(kCount, reopened->get_doc_count());
  for (uint32_t id = 0; id < kCount; ++id) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(id, &fetched));
    const auto &actual =
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    ASSERT_EQ(kDimension * sizeof(float), actual.size());
    std::array<float, kDimension> got{};
    std::memcpy(got.data(), actual.data(), sizeof(got));
    const auto expected = make_row(id);
    for (size_t d = 0; d < kDimension; ++d) {
      EXPECT_NEAR(expected[d], got[d], 2.5F);
    }
  }
  auto query_param = std::make_shared<IVFQueryParam>();
  query_param->topk = 5;
  query_param->nprobe = 2;
  for (uint32_t id : {0u, kCount / 2, kCount - 1}) {
    const auto row = make_row(id);
    SearchResult result;
    ASSERT_EQ(0, reopened->search(VectorData{DenseVector{row.data()}},
                                  query_param, &result));
    bool found = false;
    for (const auto &doc : result.doc_list_) {
      if (doc.key() == id) found = true;
    }
    EXPECT_TRUE(found) << "Missing doc_id " << id;
  }
  ASSERT_EQ(0, reopened->close());
}

INSTANTIATE_TEST_SUITE_P(Pq4AndFastScan, IvfTurboPqNoMemoryTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool()));

TEST_F(SharedBuildInputTest, NewOutputReadFailureClearsFileForRetry) {
  using namespace core_interface;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr size_t kDimension = 16;
  const auto ivf = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build();
  std::vector<BaseIndexParam::Pointer> params{ivf};
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif
  for (const auto &param : params) {
    const auto output =
        directory_ / std::to_string(static_cast<int>(param->index_type));
    const auto path = ailego::FileHelper::PathToUtf8(output);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {bp, true}));
    std::array<float, kDimension> row{};
    for (uint32_t id = 0; id < 32; ++id) {
      row.fill(static_cast<float>(id + 1));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }

    auto &failures = core_interface::testing::buffered_ordinal_read_failures();
    const auto reset_failure = ailego::ScopeGuard::Make([&] { failures = 0; });
    failures = 1;
    EXPECT_EQ(core::IndexError_NoMemory, index->train());
    EXPECT_EQ(0, failures);
    EXPECT_FALSE(std::filesystem::exists(output));
    EXPECT_EQ(32u, index->get_doc_count());

    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());
    ASSERT_EQ(0, index->open(path, {bp, false, true}));
    EXPECT_EQ(32u, index->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, index->fetch(31, &fetched));
    EXPECT_EQ(
        std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, index->close());

    ASSERT_EQ(0, index->open(path, {bp, true}));
    for (uint32_t id = 0; id < 32; ++id) {
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    failures = 1;
    ASSERT_EQ(0, index->train());
    EXPECT_EQ(1, failures);
    ASSERT_EQ(0, index->close());
  }
}

}  // namespace
}  // namespace zvec
