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
#include <chrono>
#include <climits>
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
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_storage.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "../../ailego/buffer/pool_payload_budget.h"
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/ivf/ivf_params.h"
#include "interface/indexes/staged_index_publish.h"
#if !defined(_WIN32) && !defined(_WIN64)
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace zvec {
namespace {

namespace fs = std::filesystem;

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

#if !defined(_WIN32) && !defined(_WIN64)
class StagingPermissionObserver {
 public:
  explicit StagingPermissionObserver(fs::path watch_dir)
      : logger_(std::make_shared<ObserverLogger>(std::move(watch_dir))) {
    previous_level_ = ailego::Logger::LEVEL_DEBUG;
    while (previous_level_ < ailego::Logger::LEVEL_FATAL &&
           !ailego::LoggerBroker::IsLevelEnabled(previous_level_)) {
      ++previous_level_;
    }
    previous_ = ailego::LoggerBroker::Register(logger_);
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  }

  ~StagingPermissionObserver() {
    ailego::LoggerBroker::SetLevel(previous_level_);
    ailego::LoggerBroker::Register(std::move(previous_));
  }

  size_t observed_checks() const {
    return logger_->observed_checks();
  }
  bool observed_nonzero_0600_file() const {
    return logger_->observed_nonzero_0600_file();
  }
  bool all_dirs_0700() const {
    return logger_->all_dirs_0700();
  }
  bool all_files_0600() const {
    return logger_->all_files_0600();
  }

 private:
  class ObserverLogger : public ailego::Logger {
   public:
    explicit ObserverLogger(fs::path watch_dir)
        : watch_dir_(std::move(watch_dir)) {}
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format,
             va_list args) override {
      char buf[256];
      va_list copy;
      va_copy(copy, args);
      const int n = std::vsnprintf(buf, sizeof(buf), format, copy);
      va_end(copy);
      const std::string_view msg(
          buf,
          n > 0 ? std::min<size_t>(static_cast<size_t>(n), sizeof(buf) - 1)
                : 0);
      if (msg.find("Begin IVFBuilder::dump") == std::string_view::npos &&
          msg.find("End IVFBuilder::dump") == std::string_view::npos &&
          msg.find("Begin DiskAnnBuilder::dump") == std::string_view::npos &&
          msg != "DiskAnnBuilder::dump") {
        return;
      }
      std::lock_guard<std::mutex> lk(mu_);
      std::error_code ec;
      for (const auto &entry : fs::directory_iterator(watch_dir_, ec)) {
        if (ec) break;
        const auto name = entry.path().filename().string();
        if (name.rfind(".zvec-create-", 0) != 0) continue;
        const auto dir_mode =
            fs::status(entry.path(), ec).permissions() & fs::perms::mask;
        if (ec || dir_mode != fs::perms::owner_all) {
          all_dirs_0700_ = false;
        }
        const fs::path data_path = entry.path() / "data";
        const auto file_status = fs::status(data_path, ec);
        if (ec || !fs::is_regular_file(file_status)) continue;
        ++observed_checks_;
        const auto file_mode = file_status.permissions() & fs::perms::mask;
        if (file_mode != (fs::perms::owner_read | fs::perms::owner_write)) {
          all_files_0600_ = false;
        }
        const auto sz = fs::file_size(data_path, ec);
        if (!ec && sz > 0 &&
            file_mode == (fs::perms::owner_read | fs::perms::owner_write)) {
          observed_nonzero_0600_file_ = true;
        }
      }
    }

    size_t observed_checks() const {
      std::lock_guard<std::mutex> lk(mu_);
      return observed_checks_;
    }
    bool observed_nonzero_0600_file() const {
      std::lock_guard<std::mutex> lk(mu_);
      return observed_nonzero_0600_file_;
    }
    bool all_dirs_0700() const {
      std::lock_guard<std::mutex> lk(mu_);
      return all_dirs_0700_;
    }
    bool all_files_0600() const {
      std::lock_guard<std::mutex> lk(mu_);
      return all_files_0600_;
    }

   private:
    fs::path watch_dir_;
    mutable std::mutex mu_;
    size_t observed_checks_{0};
    bool observed_nonzero_0600_file_{false};
    bool all_dirs_0700_{true};
    bool all_files_0600_{true};
  };

  std::shared_ptr<ObserverLogger> logger_;
  ailego::Logger::Pointer previous_;
  int previous_level_{ailego::Logger::LEVEL_WARN};
};
#endif

class StagedIndexPublishTest : public ::testing::Test {
 protected:
  static constexpr size_t kDimension = 16;

  void SetUp() override {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    directory_ = fs::path("staged-publish-" + std::to_string(stamp));
    ASSERT_TRUE(fs::create_directories(directory_));
  }

  void TearDown() override {
    core_interface::testing::staged_replace_failures() = 0;
    std::error_code ec;
    fs::remove_all(directory_, ec);
  }

  static std::array<float, kDimension> MakeRow(uint32_t id, float base) {
    std::array<float, kDimension> row;
    for (size_t d = 0; d < kDimension; ++d) {
      row[d] = base + static_cast<float>(id) * 0.5F +
               static_cast<float>(d) * 0.125F;
    }
    return row;
  }

  static std::string ReadFileBytes(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
  }

  static int BuildDirect(const core_interface::BaseIndexParam &param,
                         const fs::path &path, uint32_t count, float base) {
    using namespace core_interface;
    auto idx = IndexFactory::CreateAndInitIndex(param);
    if (!idx) return core::IndexError_Runtime;
    int ret = idx->open(ailego::FileHelper::PathToUtf8(path),
                        {StorageOptions::StorageType::kMMAP, true});
    if (ret != 0) return ret;
    for (uint32_t id = 0; id < count; ++id) {
      const auto row = MakeRow(id, base);
      ret = idx->add(VectorData{DenseVector{row.data()}}, id);
      if (ret != 0) {
        idx->close();
        return ret;
      }
    }
    ret = idx->train();
    const int close_ret = idx->close();
    return ret != 0 ? ret : close_ret;
  }

  static core_interface::Index::Pointer BuildFlatSource(
      core_interface::MetricType metric, const fs::path &path, uint32_t count,
      float base) {
    using namespace core_interface;
    auto flat_param = FlatIndexParamBuilder()
                          .with_data_type(DataType::DT_FP32)
                          .with_metric_type(metric)
                          .with_dimension(kDimension)
                          .build();
    auto src = IndexFactory::CreateAndInitIndex(*flat_param);
    EXPECT_NE(nullptr, src);
    EXPECT_EQ(0, src->open(ailego::FileHelper::PathToUtf8(path),
                           {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t id = 0; id < count; ++id) {
      const auto row = MakeRow(id, base);
      EXPECT_EQ(0, src->add(VectorData{DenseVector{row.data()}}, id));
    }
    EXPECT_EQ(0, src->train());
    return src;
  }

  static void VerifyVectors(const core_interface::BaseIndexParam &param,
                            const fs::path &path, uint32_t count, float base) {
    using namespace core_interface;
    auto idx = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(ailego::FileHelper::PathToUtf8(path),
                           {StorageOptions::StorageType::kMMAP, false, true}));
    ASSERT_EQ(count, idx->get_doc_count());
    for (uint32_t id : {0u, count / 2, count - 1}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, idx->fetch(id, &fetched)) << "doc_id=" << id;
      const auto row = MakeRow(id, base);
      const auto &raw = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
      ASSERT_EQ(sizeof(row), raw.size());
      std::array<float, kDimension> actual;
      std::memcpy(actual.data(), raw.data(), sizeof(actual));
      for (size_t d = 0; d < kDimension; ++d) {
        EXPECT_NEAR(row[d], actual[d], 1e-3F) << "doc_id=" << id << " d=" << d;
      }
    }
    ASSERT_EQ(0, idx->close());
  }

  static void VerifyPersistedIvfBuilderParams(const fs::path &path,
                                              uint32_t expected_nlist,
                                              uint32_t expected_niters) {
    auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(ailego::Params()));
    ASSERT_EQ(0, storage->open(ailego::FileHelper::PathToUtf8(path), false));
    const auto close_storage = ailego::ScopeGuard::Make([&] {
      storage->close();
    });
    core::IndexMeta persisted_meta;
    ASSERT_EQ(0, core::IndexHelper::DeserializeFromStorage(storage.get(),
                                                           &persisted_meta));
    EXPECT_EQ("IVFBuilder", persisted_meta.builder_name());
    const ailego::Params &builder_params = persisted_meta.builder_params();
    EXPECT_EQ(expected_nlist,
              builder_params.get_as_uint32(
                  core::PARAM_IVF_BUILDER_CENTROID_COUNT));
    ailego::Params level1_cluster_params;
    ASSERT_TRUE(builder_params.get(
        core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
        &level1_cluster_params));
    EXPECT_EQ(expected_niters, level1_cluster_params.get_as_uint32(
                                   core::KMEANS_CLUSTER_MAX_ITERATIONS));
    EXPECT_EQ(expected_niters, level1_cluster_params.get_as_uint32(
                                   core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
  }

  static void ExpectNoStagingLeftovers(const fs::path &dir) {
    for (const auto &entry : fs::directory_iterator(dir)) {
      const auto name = entry.path().filename().string();
      EXPECT_EQ(std::string::npos, name.find(".zvec-create-")) << name;
    }
  }

  fs::path directory_;
};

TEST_F(StagedIndexPublishTest, DumpFailurePreservesExistingFileByteForByte) {
  using namespace core_interface;
  constexpr uint32_t kOldCount = 16;

  auto ivf_param = IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build();

  // 1. Existing target + external-source dump fails mid-write -> old index file
  // stays byte-for-byte identical, queryable, and zero staging dirs remain.
  const fs::path case_dir = directory_ / "dump_fail";
  ASSERT_TRUE(fs::create_directories(case_dir));
  const fs::path target_path = case_dir / "existing.index";
  ASSERT_EQ(0, BuildDirect(*ivf_param, target_path, kOldCount, 10.0F));
  const std::string original_bytes = ReadFileBytes(target_path);
  ASSERT_FALSE(original_bytes.empty());

  const std::string target_utf8 = ailego::FileHelper::PathToUtf8(target_path);
  const int ret = PublishDumpedIndex(
      target_utf8, /*dump_reads_external_source=*/true,
      [](const core::IndexDumper::Pointer &dumper) -> int {
        const std::string partial(1024, 'x');
        dumper->append("partial", partial.size(), 0, 0);
        dumper->write(partial.data(), partial.size());
        return core::IndexError_NoMemory;
      });
  EXPECT_EQ(core::IndexError_NoMemory, ret);
  EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
  VerifyVectors(*ivf_param, target_path, kOldCount, 10.0F);
  ExpectNoStagingLeftovers(case_dir);

  // 2. Non-existent target + dump failure -> newly created partial file is
  // removed so no broken index is left behind.
  const fs::path new_path = case_dir / "brand_new.index";
  const int new_ret = PublishDumpedIndex(
      ailego::FileHelper::PathToUtf8(new_path),
      /*dump_reads_external_source=*/true,
      [](const core::IndexDumper::Pointer &dumper) -> int {
        const std::string partial(128, 'z');
        dumper->append("partial", partial.size(), 0, 0);
        dumper->write(partial.data(), partial.size());
        return core::IndexError_ReadData;
      });
  EXPECT_EQ(core::IndexError_ReadData, new_ret);
  EXPECT_FALSE(fs::exists(new_path));
  ExpectNoStagingLeftovers(case_dir);
}

#if !defined(_WIN32) && !defined(_WIN64)
#if DISKANN_SUPPORTED
TEST_F(StagedIndexPublishTest,
       RealMergeDumpSourceReadFailurePreservesExistingIndex) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 64;
  constexpr size_t kGenerousPoolBytes = 16UL << 20;
  constexpr uint64_t kHighRss = uint64_t{1} << 40;
  // Sub-page cache (4095 B) forces BufferReadStorage reads through the uncached
  // RSS-budgeted path so toggling process_rss_limit deterministically gates
  // dump-time source reads.
  constexpr size_t kSubPagePoolBytes = 4095;

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t prev_rss = pool.process_rss_limit();
  const size_t prev_cap = ailego::PoolPayloadBudget::get_instance().capacity();
  const auto restore_budget = ailego::ScopeGuard::Make([&] {
    EXPECT_TRUE(pool.configure_process_rss_limit(prev_rss));
    EXPECT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(prev_cap));
  });
  ASSERT_EQ(0,
            ailego::PoolPayloadBudget::get_instance().init(kGenerousPoolBytes));
  ASSERT_TRUE(pool.configure_process_rss_limit(0));

  struct TargetSpec {
    const char *name;
    const char *dump_log;
    BaseIndexParam::Pointer param;
  };
  std::vector<TargetSpec> specs;
  specs.push_back({"ivf", "Begin IVFBuilder::dump",
                   IVFIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(3)
                       .with_n_iters(17)
                       .build()});
  specs.push_back({"diskann", "Begin DiskAnnBuilder::dump",
                   DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build()});

  const char *prev_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = prev_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? prev_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });

  ScopedLogCapture logs;
  for (const auto &spec : specs) {
    SCOPED_TRACE(spec.name);
    const fs::path case_dir =
        directory_ / ("real_dump_fail_" + std::string(spec.name));
    const fs::path out_dir = case_dir / "out";
    const fs::path writable_tmp = fs::absolute(case_dir / "tmp");
    ASSERT_TRUE(fs::create_directories(out_dir));
    ASSERT_TRUE(fs::create_directories(writable_tmp));

    const fs::path target_path = out_dir / "existing.index";
    ASSERT_EQ(0, BuildDirect(*spec.param, target_path, kOldCount, 10.0F));
    const std::string original_bytes = ReadFileBytes(target_path);
    ASSERT_FALSE(original_bytes.empty());

    // Build a DiskANN source and reopen it read-only on BufferPool with a
    // sub-page cache so dump-time source reads hit process_rss_limit.
    const fs::path src_path = case_dir / "src.diskann";
    auto src_param = DiskAnnIndexParamBuilder()
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(MetricType::kL2sq)
                         .with_dimension(kDimension)
                         .with_max_degree(8)
                         .with_list_size(16)
                         .with_pq_chunk_num(4)
                         .build();
    ASSERT_EQ(0, BuildDirect(*src_param, src_path, kNewCount, 500.0F));
    ASSERT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(kSubPagePoolBytes));
    ASSERT_TRUE(pool.configure_process_rss_limit(kHighRss));
    auto source = IndexFactory::CreateAndInitIndex(*src_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(0, source->open(ailego::FileHelper::PathToUtf8(src_path),
                              {bp, false, true}));
    const auto close_source = ailego::ScopeGuard::Make([&] {
      if (source) source->close();
      EXPECT_TRUE(pool.configure_process_rss_limit(0));
      EXPECT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(
                       kGenerousPoolBytes));
    });

    // Block parent directory staging even when TMPDIR is writable: merge()
    // must refuse publication with CreateFile and leave the old index intact.
    const auto saved_dir_perms = fs::status(out_dir).permissions();
    const auto restore_dir = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      fs::permissions(out_dir, saved_dir_perms, ec);
      EXPECT_FALSE(ec);
    });
    fs::permissions(out_dir, static_cast<fs::perms>(0555));
    std::error_code probe_ec;
    if (fs::create_directory(out_dir / "perm-probe", probe_ec)) {
      fs::remove(out_dir / "perm-probe", probe_ec);
      continue;
    }
    ASSERT_EQ(std::errc::permission_denied, probe_ec);
    ASSERT_EQ(0, setenv("TMPDIR", writable_tmp.c_str(), 1));

    auto target = IndexFactory::CreateAndInitIndex(*spec.param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {mmap, true}));
    ASSERT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
    EXPECT_TRUE(fs::is_empty(writable_tmp));

    // Re-enable same-directory staging, then tighten the process RSS budget so
    // the deferred dump() fails with NoMemory while reading source pages.
    fs::permissions(out_dir, saved_dir_perms);
    ASSERT_TRUE(pool.configure_process_rss_limit(1));

    logs.clear();
    const int dump_ret = target->train();
    EXPECT_NE(0, dump_ret);
    EXPECT_NE(core::IndexError_CreateFile, dump_ret);
    EXPECT_TRUE(logs.contains(spec.dump_log));
    EXPECT_FALSE(target->is_trained());

    // Existing index file must remain byte-for-byte intact and queryable,
    // with zero leaked staging directories.
    EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
    ExpectNoStagingLeftovers(out_dir);
    EXPECT_TRUE(fs::is_empty(writable_tmp));

    // Release the sub-page pool source before restoring the pool budget,
    // verify the untouched old index is still queryable, then retry merge.
    ASSERT_EQ(0, target->close());
    target.reset();
    ASSERT_EQ(0, source->close());
    source.reset();
    ASSERT_TRUE(pool.configure_process_rss_limit(0));
    ASSERT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(kGenerousPoolBytes));
    VerifyVectors(*spec.param, target_path, kOldCount, 10.0F);

    auto retry_source = IndexFactory::CreateAndInitIndex(*src_param);
    ASSERT_NE(nullptr, retry_source);
    ASSERT_EQ(0, retry_source->open(ailego::FileHelper::PathToUtf8(src_path),
                                    {bp, false, true}));
    const auto close_retry_source = ailego::ScopeGuard::Make([&] {
      if (retry_source) retry_source->close();
    });
    auto retry_target = IndexFactory::CreateAndInitIndex(*spec.param);
    ASSERT_NE(nullptr, retry_target);
    ASSERT_EQ(0, retry_target->open(ailego::FileHelper::PathToUtf8(target_path),
                                    {mmap, true}));
    ASSERT_EQ(0, retry_target->merge({retry_source}, {}));
    EXPECT_TRUE(retry_target->is_trained());
    ASSERT_EQ(0, retry_target->close());

    VerifyVectors(*spec.param, target_path, kNewCount, 500.0F);
    if (std::string_view(spec.name) == "ivf") {
      VerifyPersistedIvfBuilderParams(target_path, 3u, 17u);
    }
    ExpectNoStagingLeftovers(out_dir);
    EXPECT_TRUE(fs::is_empty(writable_tmp));
  }
}
#endif  // DISKANN_SUPPORTED

TEST_F(StagedIndexPublishTest,
       AtomicReplaceSymlinksHardLinksAndRenameRetry) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 32;
  constexpr uint32_t kIvfNList = 3;
  constexpr uint32_t kIvfNIters = 17;
  const fs::perms mode_0400 = fs::perms::owner_read;
  const fs::perms mode_0600 = fs::perms::owner_read | fs::perms::owner_write;
  const fs::perms mode_0700 = fs::perms::owner_all;

  // 0. StagedPath::prepare_in_directory preserves short relative paths, uses
  // 0700 private directory, replaces an existing file, and cleans up on exit.
  {
    const auto rel_case = directory_ / "staged_rel_case";
    ASSERT_TRUE(fs::create_directories(rel_case));
    const fs::path saved_cwd = fs::current_path();
    const auto restore_cwd = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      fs::current_path(saved_cwd, ec);
      EXPECT_FALSE(ec);
    });
    fs::current_path(rel_case);
    ASSERT_TRUE(fs::create_directories("sub"));
    {
      std::ofstream out("sub/target.bin", std::ios::binary);
      out << "old";
    }
    std::string staged_dir;
    {
      ailego::StagedPath staged;
      ASSERT_TRUE(staged.prepare_in_directory("sub"));
      EXPECT_FALSE(fs::path(staged.path()).is_absolute());
      EXPECT_EQ(0u, staged.path().rfind("sub/.zvec-create-", 0));
      const fs::path dir_path = fs::path(staged.path()).parent_path();
      staged_dir = dir_path.string();
      EXPECT_EQ(mode_0700,
                fs::status(dir_path).permissions() & fs::perms::mask);
      {
        std::ofstream out(staged.path(), std::ios::binary);
        out << "new-payload";
      }
      ASSERT_TRUE(staged.replace("sub/target.bin"));
    }
    EXPECT_FALSE(fs::exists(staged_dir));
    EXPECT_EQ("new-payload", ReadFileBytes("sub/target.bin"));
  }

  auto source = BuildFlatSource(MetricType::kL2sq, directory_ / "l2_src.flat",
                                kNewCount, 300.0F);
  ASSERT_NE(nullptr, source);
  const auto close_source = ailego::ScopeGuard::Make([&] {
    if (source) source->close();
  });

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> specs{
      {"ivf", IVFIndexParamBuilder()
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kL2sq)
                  .with_dimension(kDimension)
                  .with_n_list(kIvfNList)
                  .with_n_iters(kIvfNIters)
                  .build()}};
#if DISKANN_SUPPORTED
  specs.push_back({"diskann", DiskAnnIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .with_max_degree(8)
                                  .with_list_size(16)
                                  .with_pq_chunk_num(4)
                                  .build()});
#endif

  for (const auto &[name, param_ptr] : specs) {
    const auto &param = *param_ptr;
    SCOPED_TRACE(name);
    const fs::path case_dir = directory_ / ("sem_" + std::string(name));
    ASSERT_TRUE(fs::create_directories(case_dir));

    auto run_merge = [&](const fs::path &target_path) -> int {
      auto target = IndexFactory::CreateAndInitIndex(param);
      if (!target) return core::IndexError_Runtime;
      int ret = target->open(ailego::FileHelper::PathToUtf8(target_path),
                             {mmap, true});
      if (ret != 0) return ret;
      ret = target->merge({source}, {});
      const int close_ret = target->close();
      return ret != 0 ? ret : close_ret;
    };

    // 1. Normal single-link 0600 file: 0700 dir + 0600 staged file during dump,
    // atomic rename (new inode), final permissions stay 0600, no leftovers.
    {
      const fs::path dir = case_dir / "single_link";
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path target_path = dir / "secret.index";
      ASSERT_EQ(0, BuildDirect(param, target_path, kOldCount, 10.0F));
      fs::permissions(target_path, mode_0600, fs::perm_options::replace);
      const auto old_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(target_path));
      ASSERT_TRUE(old_id.valid);

      {
        StagingPermissionObserver observer(dir);
        ASSERT_EQ(0, run_merge(target_path));
        EXPECT_GE(observer.observed_checks(), 2u);
        EXPECT_TRUE(observer.observed_nonzero_0600_file());
        EXPECT_TRUE(observer.all_dirs_0700());
        EXPECT_TRUE(observer.all_files_0600());
      }
      const auto new_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(target_path));
      ASSERT_TRUE(new_id.valid);
      EXPECT_FALSE(old_id == new_id);  // Atomic rename replaced inode.
      EXPECT_EQ(mode_0600,
                fs::status(target_path).permissions() & fs::perms::mask);
      VerifyVectors(param, target_path, kNewCount, 300.0F);
      ExpectNoStagingLeftovers(dir);

      // Read-only (0400) existing file in writable directory must fail with
      // CreateFile instead of replacing it via rename.
      const std::string ro_bytes = ReadFileBytes(target_path);
      fs::permissions(target_path, mode_0400, fs::perm_options::replace);
      const auto restore_ro = ailego::ScopeGuard::Make([&] {
        std::error_code ec;
        fs::permissions(target_path, mode_0600, fs::perm_options::replace, ec);
      });
      EXPECT_EQ(core::IndexError_CreateFile, run_merge(target_path));
      EXPECT_EQ(ro_bytes, ReadFileBytes(target_path));
      ExpectNoStagingLeftovers(dir);
    }

    // 2. Symlink target: preserve symlink and atomically replace its resolved
    // target file.
    {
      const fs::path dir = case_dir / "symlink";
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path real_path = dir / "real.index";
      const fs::path link_path = dir / "link.index";
      ASSERT_EQ(0, BuildDirect(param, real_path, kOldCount, 10.0F));
      fs::create_symlink(real_path.filename(), link_path);
      ASSERT_TRUE(fs::is_symlink(fs::symlink_status(link_path)));
      const auto old_real_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(real_path));
      ASSERT_TRUE(old_real_id.valid);

      ASSERT_EQ(0, run_merge(link_path));
      EXPECT_TRUE(fs::is_symlink(fs::symlink_status(link_path)));
      EXPECT_EQ(real_path.filename(), fs::read_symlink(link_path));
      const auto new_real_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(real_path));
      ASSERT_TRUE(new_real_id.valid);
      EXPECT_FALSE(old_real_id == new_real_id);
      VerifyVectors(param, real_path, kNewCount, 300.0F);
      VerifyVectors(param, link_path, kNewCount, 300.0F);
      ExpectNoStagingLeftovers(dir);
    }

    // 3. Hard-linked target: refuse overwrite with Unsupported and preserve
    // the old index byte-for-byte across all hard-link aliases.
    {
      const fs::path dir = case_dir / "hard_link";
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path target_path = dir / "primary.index";
      const fs::path alias_path = dir / "alias.index";
      ASSERT_EQ(0, BuildDirect(param, target_path, kOldCount, 10.0F));
      fs::permissions(target_path, mode_0600, fs::perm_options::replace);
      fs::create_hard_link(target_path, alias_path);
      const std::string original_bytes = ReadFileBytes(target_path);
      const auto old_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(target_path));
      ASSERT_TRUE(old_id.valid);
      ASSERT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(alias_path)));

      EXPECT_EQ(core::IndexError_Unsupported, run_merge(target_path));
      EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(target_path)));
      EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(alias_path)));
      EXPECT_EQ(mode_0600,
                fs::status(target_path).permissions() & fs::perms::mask);
      EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
      EXPECT_EQ(original_bytes, ReadFileBytes(alias_path));
      VerifyVectors(param, target_path, kOldCount, 10.0F);
      VerifyVectors(param, alias_path, kOldCount, 10.0F);
      ExpectNoStagingLeftovers(dir);
    }

    // 4. Rename failure: must return CreateFile without truncating or
    // in-place copying; old index stays queryable; train() retry succeeds
    // atomically and preserves non-default IVF builder metadata.
    {
      const fs::path dir = case_dir / "rename_retry";
      ASSERT_TRUE(fs::create_directories(dir));
      const fs::path target_path = dir / "target.index";
      ASSERT_EQ(0, BuildDirect(param, target_path, kOldCount, 10.0F));
      fs::permissions(target_path, mode_0600, fs::perm_options::replace);
      const std::string original_bytes = ReadFileBytes(target_path);
      const auto old_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(target_path));
      ASSERT_TRUE(old_id.valid);

      auto target = IndexFactory::CreateAndInitIndex(param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                                {mmap, true}));

      core_interface::testing::staged_replace_failures() = 1;
      EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
      EXPECT_EQ(0, core_interface::testing::staged_replace_failures());
      EXPECT_FALSE(target->is_trained());

      // Old index must remain untouched and queryable, with zero leftovers.
      EXPECT_EQ(old_id, ailego::File::IdentifyPath(
                            ailego::FileHelper::PathToUtf8(target_path)));
      EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
      VerifyVectors(param, target_path, kOldCount, 10.0F);
      ExpectNoStagingLeftovers(dir);

      // Once rename failure clears, train() retries and atomically publishes.
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      ASSERT_EQ(0, target->close());

      const auto new_id =
          ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(target_path));
      ASSERT_TRUE(new_id.valid);
      EXPECT_FALSE(old_id == new_id);
      EXPECT_EQ(mode_0600,
                fs::status(target_path).permissions() & fs::perms::mask);
      VerifyVectors(param, target_path, kNewCount, 300.0F);
      if (std::string_view(name) == "ivf") {
        VerifyPersistedIvfBuilderParams(target_path, kIvfNList, kIvfNIters);
      }
      ExpectNoStagingLeftovers(dir);
    }
  }
}

TEST_F(StagedIndexPublishTest,
       ReadOnlyParentRejectsDeferredMergeAndRetriesWhenWritable) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 32;
  const fs::perms mode_0600 = fs::perms::owner_read | fs::perms::owner_write;

  struct IndexSpec {
    const char *name;
    MetricType metric;
    bool mmap_merge_reads_external;
    BaseIndexParam::Pointer param;
  };
  std::vector<IndexSpec> specs;
  specs.push_back(
      {"ivf_l2", MetricType::kL2sq, /*mmap_merge_reads_external=*/true,
       IVFIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kL2sq)
           .with_dimension(kDimension)
           .with_n_list(3)
           .with_n_iters(17)
           .build()});
  // IVF IP merge borrows source mmap vectors via RandomAccessIndexHolder.
  specs.push_back(
      {"ivf_ip", MetricType::kInnerProduct, /*mmap_merge_reads_external=*/true,
       IVFIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kInnerProduct)
           .with_dimension(kDimension)
           .with_n_list(2)
           .build()});
  specs.push_back(
      {"ivf_cosine", MetricType::kCosine, /*mmap_merge_reads_external=*/false,
       IVFIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kCosine)
           .with_dimension(kDimension)
           .with_n_list(2)
           .build()});
#if DISKANN_SUPPORTED
  specs.push_back(
      {"diskann_l2", MetricType::kL2sq, /*mmap_merge_reads_external=*/true,
       DiskAnnIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kL2sq)
           .with_dimension(kDimension)
           .with_max_degree(8)
           .with_list_size(16)
           .with_pq_chunk_num(4)
           .build()});
  specs.push_back(
      {"diskann_cosine", MetricType::kCosine,
       /*mmap_merge_reads_external=*/true,
       DiskAnnIndexParamBuilder()
           .with_data_type(DataType::DT_FP32)
           .with_metric_type(MetricType::kCosine)
           .with_dimension(kDimension)
           .with_max_degree(8)
           .with_list_size(16)
           .with_pq_chunk_num(4)
           .build()});
#endif

  const char *prev_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = prev_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? prev_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });

  for (const auto &spec : specs) {
    const auto &param = *spec.param;
    SCOPED_TRACE(spec.name);
    const fs::path case_dir = directory_ / ("ro_" + std::string(spec.name));
    const fs::path ro_dir = case_dir / "ro_parent";
    const fs::path writable_tmp = fs::absolute(case_dir / "writable_tmp");
    ASSERT_TRUE(fs::create_directories(ro_dir));
    ASSERT_TRUE(fs::create_directories(writable_tmp));

    const fs::path direct_path = ro_dir / "direct.index";
    const fs::path merge_path = ro_dir / "merge.index";
    ASSERT_EQ(0, BuildDirect(param, direct_path, kOldCount, 10.0F));
    ASSERT_EQ(0, BuildDirect(param, merge_path, kOldCount, 10.0F));
    fs::permissions(direct_path, mode_0600, fs::perm_options::replace);
    fs::permissions(merge_path, mode_0600, fs::perm_options::replace);
    const std::string merge_old_bytes = ReadFileBytes(merge_path);
    const auto old_merge_id =
        ailego::File::IdentifyPath(ailego::FileHelper::PathToUtf8(merge_path));
    ASSERT_TRUE(old_merge_id.valid);

    auto merge_source = BuildFlatSource(
        spec.metric, case_dir / "src.flat", kNewCount, 500.0F);
    ASSERT_NE(nullptr, merge_source);
    const auto close_source = ailego::ScopeGuard::Make([&] {
      if (merge_source) merge_source->close();
    });

    const auto saved_dir_perms = fs::status(ro_dir).permissions();
    const auto restore_dir = ailego::ScopeGuard::Make([&] {
      std::error_code ec;
      fs::permissions(ro_dir, saved_dir_perms, ec);
      EXPECT_FALSE(ec);
    });
    fs::permissions(ro_dir, static_cast<fs::perms>(0555));
    std::error_code probe_ec;
    if (fs::create_directory(ro_dir / "perm-probe", probe_ec)) {
      fs::remove(ro_dir / "perm-probe", probe_ec);
      continue;
    }
    ASSERT_EQ(std::errc::permission_denied, probe_ec);

    // Even with a writable TMPDIR, deferred external-source publish must NOT
    // fall back to TMPDIR or in-place copy.
    ASSERT_EQ(0, setenv("TMPDIR", writable_tmp.c_str(), 1));

    // Pure in-memory MMAP direct overwrite (including COSINE) still succeeds.
    ASSERT_EQ(0, BuildDirect(param, direct_path, kNewCount, 400.0F));
    EXPECT_EQ(mode_0600,
              fs::status(direct_path).permissions() & fs::perms::mask);
    VerifyVectors(param, direct_path, kNewCount, 400.0F);

    auto merge_target = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, merge_target);
    ASSERT_EQ(0, merge_target->open(ailego::FileHelper::PathToUtf8(merge_path),
                                    {mmap, true}));
    if (spec.mmap_merge_reads_external) {
      EXPECT_EQ(core::IndexError_CreateFile,
                merge_target->merge({merge_source}, {}));
      EXPECT_FALSE(merge_target->is_trained());
      EXPECT_EQ(merge_old_bytes, ReadFileBytes(merge_path));
      EXPECT_TRUE(fs::is_empty(writable_tmp));
      VerifyVectors(param, merge_path, kOldCount, 10.0F);

      // Once parent directory becomes writable, train() retries via
      // same-directory atomic staging + rename.
      fs::permissions(ro_dir, saved_dir_perms);
      {
        StagingPermissionObserver observer(ro_dir);
        ASSERT_EQ(0, merge_target->train());
        EXPECT_TRUE(merge_target->is_trained());
        EXPECT_GE(observer.observed_checks(), 2u);
        EXPECT_TRUE(observer.observed_nonzero_0600_file());
        EXPECT_TRUE(observer.all_dirs_0700());
        EXPECT_TRUE(observer.all_files_0600());
      }
      ASSERT_EQ(0, merge_target->close());
      EXPECT_TRUE(fs::is_empty(writable_tmp));
      ExpectNoStagingLeftovers(ro_dir);
      const auto new_merge_id = ailego::File::IdentifyPath(
          ailego::FileHelper::PathToUtf8(merge_path));
      ASSERT_TRUE(new_merge_id.valid);
      EXPECT_FALSE(old_merge_id == new_merge_id);
      EXPECT_EQ(mode_0600,
                fs::status(merge_path).permissions() & fs::perms::mask);
      VerifyVectors(param, merge_path, kNewCount, 500.0F);
      if (std::string_view(spec.name) == "ivf_l2") {
        VerifyPersistedIvfBuilderParams(merge_path, 3u, 17u);
      }
    } else {
      ASSERT_EQ(0, merge_target->merge({merge_source}, {}));
      EXPECT_TRUE(merge_target->is_trained());
      ASSERT_EQ(0, merge_target->close());
      EXPECT_EQ(mode_0600,
                fs::status(merge_path).permissions() & fs::perms::mask);
      VerifyVectors(param, merge_path, kNewCount, 500.0F);
    }
  }
}

TEST_F(StagedIndexPublishTest,
       RejectsWhenSiblingStagedFilePathExceedsLimit) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 32;

  size_t staged_dir_name_len = 0;
  {
    ailego::StagedPath probe;
    ASSERT_TRUE(
        probe.prepare_in_directory(ailego::FileHelper::PathToUtf8(directory_)));
    staged_dir_name_len =
        fs::path(probe.path()).parent_path().filename().string().size();
  }

  constexpr size_t kPathLimit = PATH_MAX - 1;
  const size_t target_parent_len = kPathLimit - 1 - staged_dir_name_len - 1;
  fs::path long_parent = fs::absolute(directory_ / "lp");
  ASSERT_TRUE(fs::create_directories(long_parent));
  while (long_parent.string().size() + 1 < target_parent_len) {
    const size_t remaining = target_parent_len - long_parent.string().size() - 1;
    const size_t seg_len = std::min<size_t>(remaining, 200u);
    long_parent /= std::string(seg_len, 'a');
    ASSERT_TRUE(fs::create_directories(long_parent));
  }
  const std::string long_parent_utf8 =
      ailego::FileHelper::PathToUtf8(long_parent);
  ASSERT_EQ(target_parent_len, long_parent_utf8.size());

  {
    ailego::StagedPath probe;
    if (!probe.prepare_in_directory(long_parent_utf8)) {
      GTEST_SKIP() << "Filesystem path limit differs from PATH_MAX";
    }
    ailego::File data_probe;
    if (data_probe.create_exclusive(probe.path().c_str())) {
      data_probe.close();
      GTEST_SKIP() << "Filesystem allows paths longer than PATH_MAX";
    }
  }
  ASSERT_TRUE(fs::is_empty(long_parent));

  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path short_tmp =
      fs::path("/tmp") / ("zvec-p1-tmp-" + std::to_string(stamp));
  ASSERT_TRUE(fs::create_directories(short_tmp));
  const auto cleanup_short_tmp = ailego::ScopeGuard::Make([&] {
    std::error_code ec;
    fs::remove_all(short_tmp, ec);
  });

  const char *prev_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = prev_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? prev_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", short_tmp.c_str(), 1));

  auto source = BuildFlatSource(MetricType::kL2sq, directory_ / "lp_src.flat",
                                kNewCount, 500.0F);
  ASSERT_NE(nullptr, source);
  const auto close_source = ailego::ScopeGuard::Make([&] {
    if (source) source->close();
  });

  std::vector<BaseIndexParam::Pointer> target_params{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if DISKANN_SUPPORTED
  target_params.push_back(DiskAnnIndexParamBuilder()
                              .with_data_type(DataType::DT_FP32)
                              .with_metric_type(MetricType::kL2sq)
                              .with_dimension(kDimension)
                              .with_max_degree(8)
                              .with_list_size(16)
                              .with_pq_chunk_num(4)
                              .build());
#endif

  for (size_t i = 0; i < target_params.size(); ++i) {
    const auto &param = *target_params[i];
    SCOPED_TRACE(static_cast<int>(param.index_type));
    const fs::path target_path = long_parent / ("i" + std::to_string(i));
    ASSERT_EQ(0, BuildDirect(param, target_path, kOldCount, 10.0F));
    const std::string original_bytes = ReadFileBytes(target_path);

    auto target = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {mmap, true}));
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());
    ASSERT_EQ(0, target->close());

    EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
    VerifyVectors(param, target_path, kOldCount, 10.0F);
    ExpectNoStagingLeftovers(long_parent);
    EXPECT_TRUE(fs::is_empty(short_tmp));
    ASSERT_TRUE(fs::remove(target_path));
  }
}

#if defined(__APPLE__)
TEST_F(StagedIndexPublishTest,
       DenyDeleteChildAclRejectsWithoutLeakingDir) {
  using namespace core_interface;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  constexpr uint32_t kOldCount = 16;
  constexpr uint32_t kNewCount = 32;
  const fs::perms mode_0600 = fs::perms::owner_read | fs::perms::owner_write;

  const fs::path acl_dir = fs::absolute(directory_ / "acl_no_delete_child");
  const fs::path tmp_dir = fs::absolute(directory_ / "acl_tmp");
  ASSERT_TRUE(fs::create_directories(acl_dir));
  ASSERT_TRUE(fs::create_directories(tmp_dir));

  auto run_chmod = [](const std::string &args) -> int {
    const int status = std::system(args.c_str());
    return (status != -1 && WIFEXITED(status)) ? WEXITSTATUS(status) : -1;
  };
  const std::string acl_dir_quoted = "'" + acl_dir.string() + "'";

  auto source = BuildFlatSource(MetricType::kL2sq, directory_ / "acl_src.flat",
                                kNewCount, 600.0F);
  ASSERT_NE(nullptr, source);
  const auto close_source = ailego::ScopeGuard::Make([&] {
    if (source) source->close();
  });

  std::vector<std::pair<const char *, BaseIndexParam::Pointer>> specs{
      {"ivf", IVFIndexParamBuilder()
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kL2sq)
                  .with_dimension(kDimension)
                  .with_n_list(2)
                  .build()}};
#if DISKANN_SUPPORTED
  specs.push_back({"diskann", DiskAnnIndexParamBuilder()
                                  .with_data_type(DataType::DT_FP32)
                                  .with_metric_type(MetricType::kL2sq)
                                  .with_dimension(kDimension)
                                  .with_max_degree(8)
                                  .with_list_size(16)
                                  .with_pq_chunk_num(4)
                                  .build()});
#endif

  // Pre-create initial index files before applying the deny delete_child ACL.
  std::vector<fs::path> targets;
  for (const auto &[name, param_ptr] : specs) {
    const fs::path target_path = acl_dir / (std::string(name) + ".index");
    ASSERT_EQ(0, BuildDirect(*param_ptr, target_path, kOldCount, 10.0F));
    fs::permissions(target_path, mode_0600, fs::perm_options::replace);
    targets.push_back(target_path);
  }

  const auto clear_acl = ailego::ScopeGuard::Make([&] {
    run_chmod("/bin/chmod -N " + acl_dir_quoted);
  });
  if (run_chmod("/bin/chmod +a 'everyone deny delete_child' " +
                acl_dir_quoted) != 0) {
    GTEST_SKIP() << "Filesystem does not support macOS extended ACLs";
  }

  const char *prev_tmpdir = std::getenv("TMPDIR");
  const bool had_tmpdir = prev_tmpdir != nullptr;
  const std::string saved_tmpdir = had_tmpdir ? prev_tmpdir : "";
  const auto restore_tmpdir = ailego::ScopeGuard::Make([&] {
    EXPECT_EQ(0, had_tmpdir ? setenv("TMPDIR", saved_tmpdir.c_str(), 1)
                            : unsetenv("TMPDIR"));
  });
  ASSERT_EQ(0, setenv("TMPDIR", tmp_dir.c_str(), 1));

  std::vector<Index::Pointer> pending_targets;
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto &[name, param_ptr] = specs[i];
    const auto &param = *param_ptr;
    const fs::path &target_path = targets[i];
    SCOPED_TRACE(name);

    const std::string original_bytes = ReadFileBytes(target_path);
    EXPECT_EQ(core::IndexError_CreateFile,
              PublishDumpedIndex(
                  ailego::FileHelper::PathToUtf8(target_path),
                  /*dump_reads_external_source=*/true,
                  [](const core::IndexDumper::Pointer &) -> int {
                    return core::IndexError_NoMemory;
                  }));
    EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
    ExpectNoStagingLeftovers(acl_dir);
    EXPECT_TRUE(fs::is_empty(tmp_dir));

    auto target = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(ailego::FileHelper::PathToUtf8(target_path),
                              {mmap, true}));
    EXPECT_EQ(core::IndexError_CreateFile, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());
    EXPECT_EQ(original_bytes, ReadFileBytes(target_path));
    VerifyVectors(param, target_path, kOldCount, 10.0F);
    ExpectNoStagingLeftovers(acl_dir);
    EXPECT_TRUE(fs::is_empty(tmp_dir));
    pending_targets.push_back(std::move(target));
  }

  // Clearing the ACL allows train() retry to atomically publish in acl_dir.
  ASSERT_EQ(0, run_chmod("/bin/chmod -N " + acl_dir_quoted));
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto &[name, param_ptr] = specs[i];
    const auto &param = *param_ptr;
    const fs::path &target_path = targets[i];
    SCOPED_TRACE(name);

    ASSERT_EQ(0, pending_targets[i]->train());
    EXPECT_TRUE(pending_targets[i]->is_trained());
    ASSERT_EQ(0, pending_targets[i]->close());
    EXPECT_EQ(mode_0600,
              fs::status(target_path).permissions() & fs::perms::mask);
    VerifyVectors(param, target_path, kNewCount, 600.0F);
    ExpectNoStagingLeftovers(acl_dir);
    EXPECT_TRUE(fs::is_empty(tmp_dir));
  }
}
#endif  // __APPLE__
#endif  // !_WIN32

}  // namespace
}  // namespace zvec
