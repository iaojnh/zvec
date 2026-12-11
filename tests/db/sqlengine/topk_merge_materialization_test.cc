// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#include <arrow/api.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/index/storage/parquet_buffer_pool.h"
#include "db/sqlengine/planner/topk_merge_node.h"
#include "zvec/db/collection.h"
#include "zvec/db/index_params.h"
#include "mock_segment.h"

namespace {

struct ThreadAllocFailConfig {
  size_t min_size{0};
  size_t max_size{0};
  int remaining{0};
  int hits{0};
  bool fail_all_after_trigger{false};
  bool latched{false};
};

thread_local ThreadAllocFailConfig g_tl_alloc_fail;

class ScopedThreadAllocFailure {
 public:
  ScopedThreadAllocFailure(size_t min_size, size_t max_size, int count = 1,
                           bool fail_all_after_trigger = false) {
    g_tl_alloc_fail = {min_size, max_size, count, 0, fail_all_after_trigger,
                       false};
  }
  ~ScopedThreadAllocFailure() {
    g_tl_alloc_fail.remaining = 0;
    g_tl_alloc_fail.fail_all_after_trigger = false;
    g_tl_alloc_fail.latched = false;
  }
  int hits() const {
    return g_tl_alloc_fail.hits;
  }
};

}  // namespace

void *operator new(std::size_t size) {
  if (g_tl_alloc_fail.latched) {
    ++g_tl_alloc_fail.hits;
    throw std::bad_alloc();
  }
  if (g_tl_alloc_fail.remaining > 0 && size >= g_tl_alloc_fail.min_size &&
      size <= g_tl_alloc_fail.max_size) {
    --g_tl_alloc_fail.remaining;
    ++g_tl_alloc_fail.hits;
    if (g_tl_alloc_fail.fail_all_after_trigger) {
      g_tl_alloc_fail.latched = true;
    }
    throw std::bad_alloc();
  }
  if (size == 0) size = 1;
  void *ptr = std::malloc(size);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}

void operator delete(void *ptr) noexcept {
  std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept {
  std::free(ptr);
}

namespace zvec::sqlengine {
namespace {

std::string EncodeDense(const std::vector<float> &values) {
  std::string raw(values.size() * sizeof(float), '\0');
  std::memcpy(raw.data(), values.data(), raw.size());
  return raw;
}

std::pair<std::string, std::string> EncodeSparse(
    const std::vector<uint32_t> &indices, const std::vector<float> &values) {
  std::string raw_indices(indices.size() * sizeof(uint32_t), '\0');
  std::string raw_values(values.size() * sizeof(float), '\0');
  std::memcpy(raw_indices.data(), indices.data(), raw_indices.size());
  std::memcpy(raw_values.data(), values.data(), raw_values.size());
  return {std::move(raw_indices), std::move(raw_values)};
}

int EnsureMemoryPoolInitialized() {
  static const int pool_initialized =
      ailego::MemoryLimitPool::get_instance().init(2UL << 30);
  return pool_initialized;
}

TEST(TopKMergeMaterializationTest, FtsGroupedAndInterleavedRanksMatchMmap) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());
  const std::string path = "fts_merge_materialization_test_collection";
  std::vector<std::vector<Doc::Ptr>> expected;
  for (const bool mmap : {true, false}) {
    FileHelper::RemoveDirectory(path);
    auto schema = std::make_shared<CollectionSchema>("fts_merge_order");
    schema->set_max_doc_count_per_segment(1000);
    for (const auto &field : {"tied", "content"})
      ASSERT_TRUE(schema
                      ->add_field(std::make_shared<FieldSchema>(
                          field, DataType::STRING, false,
                          std::make_shared<FtsIndexParams>()))
                      .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "payload", DataType::STRING, true))
                    .ok());
    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, mmap});
    ASSERT_TRUE(created) << created.error().message();
    auto collection = std::move(*created);
    const std::string content[] = {"needle needle needle",
                                   "needle hay hay hay hay hay hay hay hay",
                                   "needle needle", "hay"};
    for (int batch = 0; batch < 2; ++batch) {
      std::vector<Doc> docs;
      // A persisted segment requires at least 1000 rows; only four match.
      for (int row = 0; row < 1000; ++row) {
        const int key = batch * 1000 + row;
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<std::string>("tied", row < 4 ? "same" : "other");
        doc.set<std::string>("content", row < 4 ? content[row] : "hay");
        if (key % 3)
          doc.set<std::string>("payload", "payload" + std::to_string(key));
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(collection->insert(docs));
      ASSERT_TRUE(collection->flush().ok());
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();
    auto opened = Collection::Open(path, CollectionOptions{true, mmap});
    ASSERT_TRUE(opened) << opened.error().message();
    collection = std::move(*opened);
    for (size_t test = 0; test < 3; ++test) {
      SearchQuery query;
      query.target_.field_name_ = test == 2 ? "content" : "tied";
      FtsClause fts;
      fts.query_string_ = test == 2 ? "needle" : "same";
      query.target_.clause_ = fts;
      query.topk_ = test == 1 ? 1 : 8;
      query.include_vector_ = false;
      query.output_fields_ = std::vector<std::string>{"payload"};
      auto result = collection->query(query);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(result->size(), test == 1 ? 1u : test == 2 ? 6u : 8u);
      size_t switches = 0;
      for (size_t row = 0; row < result->size(); ++row) {
        const auto &doc = (*result)[row];
        const int key = std::stoi(doc->pk());
        const int seg_row = key % 1000;
        EXPECT_LT(seg_row, test == 2 ? 3 : 4);
        if (key % 3) {
          EXPECT_EQ(doc->get<std::string>("payload"),
                    "payload" + std::to_string(key));
        } else {
          EXPECT_FALSE(doc->has("payload"));
        }
        if (row > 0) {
          EXPECT_GE((*result)[row - 1]->score(), doc->score());
          switches += std::stoi((*result)[row - 1]->pk()) / 1000 != key / 1000;
        }
      }
      if (test == 0) {
        EXPECT_EQ(switches, 1u);
      }
      if (test == 2) {
        EXPECT_GT(switches, 1u);
      }
      if (mmap) {
        expected.push_back(std::move(*result));
      } else {
        // Equal scores do not define a cross-backend row order. For topk=1,
        // any of the full tied result set is a valid winner at the boundary.
        const auto &candidates = expected[test == 1 ? 0 : test];
        std::unordered_set<std::string> seen;
        for (size_t row = 0; row < result->size(); ++row) {
          const auto &actual = (*result)[row];
          EXPECT_TRUE(seen.insert(actual->pk()).second);
          EXPECT_FLOAT_EQ(actual->score(), expected[test][row]->score());
          const auto reference = std::find_if(
              candidates.begin(), candidates.end(),
              [&](const Doc::Ptr &doc) { return doc->pk() == actual->pk(); });
          ASSERT_NE(reference, candidates.end()) << actual->pk();
          EXPECT_FLOAT_EQ(actual->score(), (*reference)->score());
          EXPECT_EQ(actual->get<std::string>("payload"),
                    (*reference)->get<std::string>("payload"));
        }
      }
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();
  }
  expected.clear();
  FileHelper::RemoveDirectory(path);
}

TEST(TopKMergeMaterializationTest, VectorInterleavedDenseAndSparseMatchMmap) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());
  const std::string path = "vector_merge_materialization_test_collection";

  static constexpr int kSegments = 3;
  static constexpr int kRowsPerSeg = 1000;

  // Expected vector payloads keyed by pk so we verify every returned vector
  // stays paired with its exact primary key and score.
  auto make_ip_vec = [](int seg, int row) -> std::vector<float> {
    const int key = seg * kRowsPerSeg + row;
    // Dim 0 produces interleaved IP scores across segments:
    // rank = row * 3 + seg -> score = 10000 - rank.
    // Dim 1 produces non-monotonic grouped IP scores across segments
    // (seg 2, then seg 0, then seg 1: 2,2,2,2,0,0,0,0,1,1,1,1).
    // Dims 2..3 uniquely identify (seg, row).
    const float interleaved_score =
        10000.0f - static_cast<float>(row * kSegments + seg);
    const int seg_group_rank = seg == 2 ? 3 : (seg == 0 ? 2 : 1);
    const float grouped_score =
        row < 4 ? static_cast<float>(seg_group_rank * 10000 - row)
                : static_cast<float>(1000 - row);
    return {interleaved_score, grouped_score, static_cast<float>(key),
            static_cast<float>(seg * 17 + row % 13) + 0.25f};
  };

  auto make_l2_vec = [](int seg, int row) -> std::vector<float> {
    // Query is {0, 0, 0, 0}. Squared L2 distance is strictly increasing by
    // (row * 3 + seg), interleaving winners across segments 0, 1, 2, 0, 1, 2...
    const float dist_base = static_cast<float>(row * kSegments + seg + 1);
    return {dist_base, static_cast<float>(seg) * 0.1f,
            static_cast<float>(row) * 0.01f, 0.5f};
  };

  auto make_sparse_vec =
      [](int seg,
         int row) -> std::pair<std::vector<uint32_t>, std::vector<float>> {
    const uint32_t key = static_cast<uint32_t>(seg * kRowsPerSeg + row);
    // Index 0 carries the interleaved IP score; index (10 + key) uniquely
    // identifies the document.
    const float score = 10000.0f - static_cast<float>(row * kSegments + seg);
    return {{0u, 10u + key}, {score, static_cast<float>(key + 1) * 0.5f}};
  };

  struct QueryCase {
    std::string name;
    SearchQuery query;
    bool expect_interleaved;
    bool descending;
    std::string vector_field;
    bool is_sparse;
  };

  std::vector<QueryCase> cases;
  auto add_dense_case = [&](const std::string &name, const std::string &field,
                            const std::vector<float> &qvec, bool include_vector,
                            bool expect_interleaved, bool descending,
                            const std::string &filter = "") {
    SearchQuery q;
    q.target_.field_name_ = field;
    q.target_.set_vector(EncodeDense(qvec));
    q.topk_ = 12;
    q.filter_ = filter;
    q.include_vector_ = include_vector;
    q.output_fields_ = std::vector<std::string>{"payload"};
    cases.push_back(
        {name, std::move(q), expect_interleaved, descending, field, false});
  };

  add_dense_case("ip_interleaved_no_vec", "vec_ip", {1.0f, 0.0f, 0.0f, 0.0f},
                 false, true, true);
  add_dense_case("ip_interleaved_with_vec", "vec_ip", {1.0f, 0.0f, 0.0f, 0.0f},
                 true, true, true);
  add_dense_case("ip_grouped_with_vec", "vec_ip", {0.0f, 1.0f, 0.0f, 0.0f},
                 true, false, true);
  add_dense_case("l2_interleaved_no_vec", "vec_l2", {0.0f, 0.0f, 0.0f, 0.0f},
                 false, true, false);
  add_dense_case("l2_interleaved_with_vec", "vec_l2", {0.0f, 0.0f, 0.0f, 0.0f},
                 true, true, false);
  add_dense_case("ip_filtered_with_vec", "vec_ip", {1.0f, 0.0f, 0.0f, 0.0f},
                 true, true, true, "tag >= 5");

  for (bool include_vector : {false, true}) {
    SearchQuery q;
    q.target_.field_name_ = "vec_sparse";
    auto [idx_raw, val_raw] = EncodeSparse({0u}, {1.0f});
    q.target_.set_sparse_vector(std::move(idx_raw), std::move(val_raw));
    q.topk_ = 12;
    q.include_vector_ = include_vector;
    q.output_fields_ = std::vector<std::string>{"payload"};
    cases.push_back({include_vector ? "sparse_interleaved_with_vec"
                                    : "sparse_interleaved_no_vec",
                     std::move(q), true, true, "vec_sparse", true});
  }

  std::vector<std::vector<Doc::Ptr>> expected;
  std::vector<GroupResult> expected_group_by;

  for (const bool mmap : {true, false}) {
    FileHelper::RemoveDirectory(path);
    auto schema = std::make_shared<CollectionSchema>("vector_merge_order");
    schema->set_max_doc_count_per_segment(kRowsPerSeg);
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT64, false,
                        std::make_shared<InvertIndexParams>()))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "grp", DataType::STRING, false))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "payload", DataType::STRING, true))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec_ip", DataType::VECTOR_FP32, uint32_t{4}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::IP, QuantizeType::UNDEFINED)))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec_l2", DataType::VECTOR_FP32, uint32_t{4}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::L2, QuantizeType::UNDEFINED)))
                    .ok());
    ASSERT_TRUE(
        schema
            ->add_field(std::make_shared<FieldSchema>(
                "vec_sparse", DataType::SPARSE_VECTOR_FP32, uint32_t{0}, false,
                std::make_shared<FlatIndexParams>(MetricType::IP,
                                                  QuantizeType::UNDEFINED)))
            .ok());

    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, mmap});
    ASSERT_TRUE(created) << created.error().message();
    auto collection = std::move(*created);
    for (int seg = 0; seg < kSegments; ++seg) {
      std::vector<Doc> docs;
      docs.reserve(kRowsPerSeg);
      for (int row = 0; row < kRowsPerSeg; ++row) {
        const int key = seg * kRowsPerSeg + row;
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<int64_t>("tag", row);
        doc.set<std::string>("grp", "g" + std::to_string(key % 3));
        if (key % 4 != 0) {
          doc.set<std::string>("payload", "payload_" + std::to_string(key));
        }
        doc.set<std::vector<float>>("vec_ip", make_ip_vec(seg, row));
        doc.set<std::vector<float>>("vec_l2", make_l2_vec(seg, row));
        doc.set<std::pair<std::vector<uint32_t>, std::vector<float>>>(
            "vec_sparse", make_sparse_vec(seg, row));
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(collection->insert(docs));
      ASSERT_TRUE(collection->flush().ok());
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();

    auto opened = Collection::Open(path, CollectionOptions{true, mmap});
    ASSERT_TRUE(opened) << opened.error().message();
    collection = std::move(*opened);

    for (size_t idx = 0; idx < cases.size(); ++idx) {
      const auto &tc = cases[idx];
      SCOPED_TRACE(tc.name + (mmap ? "_mmap" : "_buffered"));
      auto result = collection->query(tc.query);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(result->size(), static_cast<size_t>(tc.query.topk_));

      size_t switches = 0;
      for (size_t i = 0; i < result->size(); ++i) {
        const auto &doc = (*result)[i];
        const int key = std::stoi(doc->pk());
        const int seg = key / kRowsPerSeg;
        const int row = key % kRowsPerSeg;
        if (i > 0) {
          if (tc.descending) {
            EXPECT_GE((*result)[i - 1]->score(), doc->score());
          } else {
            EXPECT_LE((*result)[i - 1]->score(), doc->score());
          }
          switches += std::stoi((*result)[i - 1]->pk()) / kRowsPerSeg != seg;
        }
        EXPECT_FALSE(doc->has("tag"));
        if (key % 4 != 0) {
          EXPECT_EQ(doc->get<std::string>("payload"),
                    "payload_" + std::to_string(key));
        } else {
          EXPECT_FALSE(doc->has("payload"));
        }
        if (tc.query.include_vector_) {
          auto ip = doc->get<std::vector<float>>("vec_ip");
          ASSERT_TRUE(ip.has_value());
          EXPECT_EQ(*ip, make_ip_vec(seg, row));
          auto l2 = doc->get<std::vector<float>>("vec_l2");
          ASSERT_TRUE(l2.has_value());
          EXPECT_EQ(*l2, make_l2_vec(seg, row));
          auto sp =
              doc->get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
                  "vec_sparse");
          ASSERT_TRUE(sp.has_value());
          EXPECT_EQ(*sp, make_sparse_vec(seg, row));
        } else {
          EXPECT_FALSE(doc->has("vec_ip"));
          EXPECT_FALSE(doc->has("vec_l2"));
          EXPECT_FALSE(doc->has("vec_sparse"));
        }
      }
      if (tc.expect_interleaved) {
        EXPECT_GT(switches, 2u);
      } else {
        EXPECT_EQ(switches, 2u);
        const std::vector<int> expected_segs = {2, 2, 2, 2, 0, 0,
                                                0, 0, 1, 1, 1, 1};
        for (size_t i = 0; i < result->size(); ++i) {
          EXPECT_EQ(std::stoi((*result)[i]->pk()) / kRowsPerSeg,
                    expected_segs[i]);
        }
      }

      if (mmap) {
        expected.push_back(std::move(*result));
      } else {
        ASSERT_EQ(result->size(), expected[idx].size());
        for (size_t i = 0; i < result->size(); ++i) {
          EXPECT_EQ((*result)[i]->pk(), expected[idx][i]->pk());
          EXPECT_FLOAT_EQ((*result)[i]->score(), expected[idx][i]->score());
          EXPECT_EQ((*result)[i]->get<std::string>("payload"),
                    expected[idx][i]->get<std::string>("payload"));
        }
      }
    }

    // Verify GROUP BY remains on its existing path and matches mmap.
    GroupByVectorQuery gq;
    gq.target_.field_name_ = "vec_ip";
    gq.target_.set_vector(EncodeDense({1.0f, 0.0f, 0.0f, 0.0f}));
    gq.group_by_field_name_ = "grp";
    gq.group_count_ = 3;
    gq.topk_per_group_ = 2;
    gq.include_vector_ = true;
    gq.output_fields_ = std::vector<std::string>{"payload"};
    auto group_res = collection->group_by_query(gq);
    ASSERT_TRUE(group_res) << group_res.error().message();
    ASSERT_EQ(group_res->size(), 3u);
    if (mmap) {
      expected_group_by = std::move(*group_res);
    } else {
      ASSERT_EQ(group_res->size(), expected_group_by.size());
      for (size_t g = 0; g < group_res->size(); ++g) {
        EXPECT_EQ((*group_res)[g].group_by_value_,
                  expected_group_by[g].group_by_value_);
        ASSERT_EQ((*group_res)[g].docs_.size(),
                  expected_group_by[g].docs_.size());
        for (size_t d = 0; d < (*group_res)[g].docs_.size(); ++d) {
          EXPECT_EQ((*group_res)[g].docs_[d].pk(),
                    expected_group_by[g].docs_[d].pk());
          EXPECT_FLOAT_EQ((*group_res)[g].docs_[d].score(),
                          expected_group_by[g].docs_[d].score());
        }
      }
    }

    // Verify GROUP BY handles duplicate output_fields across both normal and
    // single-stage (invert->forward rewrite, hitting PlanInfo::project) paths.
    for (const std::string &filter :
         {std::string(""), std::string("tag >= 0")}) {
      for (const std::vector<std::string> &fields :
           {std::vector<std::string>{"payload", "payload"},
            std::vector<std::string>{"*", "payload"}}) {
        GroupByVectorQuery dup_gq;
        dup_gq.target_.field_name_ = "vec_ip";
        dup_gq.target_.set_vector(EncodeDense({1.0f, 0.0f, 0.0f, 0.0f}));
        dup_gq.group_by_field_name_ = "grp";
        dup_gq.group_count_ = 3;
        dup_gq.topk_per_group_ = 2;
        dup_gq.filter_ = filter;
        dup_gq.include_vector_ = true;
        dup_gq.output_fields_ = fields;
        auto dup_res = collection->group_by_query(dup_gq);
        ASSERT_TRUE(dup_res) << dup_res.error().message();
        ASSERT_EQ(dup_res->size(), 3u);
        for (const auto &group : *dup_res) {
          ASSERT_EQ(group.docs_.size(), 2u);
          for (const auto &doc : group.docs_) {
            const int key = std::stoi(doc.pk());
            if (key % 4 != 0) {
              EXPECT_EQ(doc.get<std::string>("payload"),
                        "payload_" + std::to_string(key));
            } else {
              EXPECT_FALSE(doc.has("payload"));
            }
          }
        }
      }
    }

    ASSERT_TRUE(collection->close().ok());
    collection.reset();
  }
  expected.clear();
  expected_group_by.clear();
  FileHelper::RemoveDirectory(path);
}

TEST(TopKMergeMaterializationTest, CreateReturnsErrorOnEmptySegments) {
  auto result = TopKMergeNode::Create({}, {}, nullptr, true, nullptr);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);

  std::vector<Segment::Ptr> segments{nullptr};
  auto mismatch = TopKMergeNode::Create({}, segments, nullptr, true, nullptr);
  ASSERT_FALSE(mismatch.has_value());
  EXPECT_EQ(mismatch.error().code(), StatusCode::INTERNAL_ERROR);
}

TEST(TopKMergeMaterializationTest, CandidatesHeapOrderAndCompactLayout) {
  static_assert(sizeof(RankedDoc) <= 24);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  TopKCandidates desc(3, true);
  desc.offer({0, 0, 10, 1.0f});
  desc.offer({1, 0, 11, 2.0f});
  desc.offer({2, 0, 12, 2.0f});
  desc.offer({0, 1, 13, nan});
  desc.offer({1, 1, 14, 3.0f});
  desc.finish();
  ASSERT_EQ(desc.rows().size(), 3u);
  EXPECT_EQ(desc.rows()[0].row, 14);
  // Tie on score 2.0 breaks by higher segment index first.
  EXPECT_EQ(desc.rows()[1].segment, 2u);
  EXPECT_EQ(desc.rows()[2].segment, 1u);

  TopKCandidates asc(3, false);
  asc.offer({0, 0, 20, nan});
  asc.offer({0, 1, 21, 5.0f});
  asc.offer({1, 0, 22, 1.0f});
  asc.offer({2, 0, 23, 3.0f});
  asc.finish();
  ASSERT_EQ(asc.rows().size(), 3u);
  EXPECT_EQ(asc.rows()[0].row, 22);
  EXPECT_EQ(asc.rows()[1].row, 23);
  EXPECT_EQ(asc.rows()[2].row, 21);
}

TEST(TopKMergeMaterializationTest, CandidatesHeapGrowsOnDemandForHugeLimit) {
  TopKCandidates zero(0, true);
  zero.offer({0, 0, 1, 1.0f});
  zero.finish();
  EXPECT_TRUE(zero.rows().empty());
  EXPECT_EQ(zero.rows().capacity(), 0u);

  TopKCandidates huge_empty(5000003u, true);
  huge_empty.finish();
  EXPECT_TRUE(huge_empty.rows().empty());
  EXPECT_EQ(huge_empty.rows().capacity(), 0u);

  TopKCandidates huge(static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                      true);
  EXPECT_EQ(huge.rows().capacity(), 0u);
  huge.offer({0, 0, 10, 1.5f});
  huge.offer({1, 0, 20, 2.5f});
  huge.finish();
  ASSERT_EQ(huge.rows().size(), 2u);
  EXPECT_LE(huge.rows().capacity(), 16u);
  EXPECT_EQ(huge.rows()[0].row, 20);
  EXPECT_EQ(huge.rows()[1].row, 10);

  // Growing up to a bounded limit must cap both size and capacity at limit.
  TopKCandidates bounded(100, true);
  EXPECT_EQ(bounded.rows().capacity(), 0u);
  for (int i = 0; i < 250; ++i) {
    bounded.offer({static_cast<size_t>(i % 3), static_cast<uint64_t>(i), i,
                   static_cast<float>(i)});
  }
  bounded.finish();
  ASSERT_EQ(bounded.rows().size(), 100u);
  EXPECT_LE(bounded.rows().capacity(), 100u);
  EXPECT_EQ(bounded.rows().front().row, 249);
  EXPECT_EQ(bounded.rows().back().row, 150);
}

TEST(TopKMergeMaterializationTest,
     FtsDuplicateOutputFieldsAndHugeMultiQueryCandidates) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());
  const std::string path = "fts_dup_fields_and_huge_candidates_collection";
  for (const bool mmap : {true, false}) {
    SCOPED_TRACE(mmap ? "mmap" : "buffered");
    FileHelper::RemoveDirectory(path);
    auto schema = std::make_shared<CollectionSchema>("fts_dup_and_huge");
    schema->set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "content", DataType::STRING, false,
                        std::make_shared<FtsIndexParams>()))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "payload", DataType::STRING, true))
                    .ok());
    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, mmap});
    ASSERT_TRUE(created) << created.error().message();
    auto collection = std::move(*created);
    for (int seg = 0; seg < 2; ++seg) {
      std::vector<Doc> docs;
      docs.reserve(1000);
      for (int row = 0; row < 1000; ++row) {
        const int key = seg * 1000 + row;
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<std::string>("content",
                             row == 0 ? "raretoken needle" : "common hay");
        doc.set<std::string>("payload", "payload_" + std::to_string(key));
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(collection->insert(docs));
      ASSERT_TRUE(collection->flush().ok());
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();

    auto opened = Collection::Open(path, CollectionOptions{true, mmap});
    ASSERT_TRUE(opened) << opened.error().message();
    collection = std::move(*opened);

    // Repeated scalar output fields (explicit duplicate and "*" + explicit)
    // must match the deduplicated query on pk, score, and field values for both
    // single-segment and multi-segment collections.
    auto run_fts = [&](const std::vector<std::string> &fields) {
      SearchQuery query;
      query.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = "raretoken";
      query.target_.clause_ = fts;
      query.topk_ = 4;
      query.output_fields_ = fields;
      return collection->query(query);
    };
    auto baseline = run_fts({"payload"});
    ASSERT_TRUE(baseline) << baseline.error().message();
    ASSERT_EQ(baseline->size(), 2u);
    for (const std::vector<std::string> &fields :
         {std::vector<std::string>{"payload", "payload"},
          std::vector<std::string>{"*", "payload"}}) {
      auto result = run_fts(fields);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(result->size(), baseline->size());
      std::unordered_set<std::string> pks;
      for (size_t i = 0; i < result->size(); ++i) {
        const auto &doc = (*result)[i];
        pks.insert(doc->pk());
        EXPECT_EQ(doc->pk(), (*baseline)[i]->pk());
        EXPECT_FLOAT_EQ(doc->score(), (*baseline)[i]->score());
        EXPECT_EQ(doc->get<std::string>("payload"), "payload_" + doc->pk());
      }
      EXPECT_TRUE(pks.count("0") && pks.count("1000"));
    }

    // MultiQuery with unchecked huge sub-query num_candidates_ and only 2 hits.
    MultiQuery mq;
    mq.topk = 2;
    mq.output_fields = std::vector<std::string>{"payload", "payload"};
    for (const char *term : {"raretoken", "needle"}) {
      SubQuery sub;
      sub.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = term;
      sub.target_.clause_ = fts;
      sub.num_candidates_ = std::numeric_limits<int32_t>::max();
      mq.queries.push_back(std::move(sub));
    }
    auto mq_result = collection->query(mq);
    ASSERT_TRUE(mq_result) << mq_result.error().message();
    ASSERT_EQ(mq_result->size(), 2u);
    std::unordered_set<std::string> mq_pks;
    for (const auto &doc : *mq_result) {
      mq_pks.insert(doc->pk());
      EXPECT_EQ(doc->get<std::string>("payload"), "payload_" + doc->pk());
    }
    EXPECT_TRUE(mq_pks.count("0") && mq_pks.count("1000"));

    ASSERT_TRUE(collection->close().ok());
    collection.reset();
  }
  FileHelper::RemoveDirectory(path);
}

class MinimalFetchSegment : public MockSegment {
 public:
  explicit MinimalFetchSegment(SegmentID id) : id_(id) {}

  SegmentID id() const override {
    return id_;
  }

  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices) const override {
    arrow::FieldVector fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto &col : columns) {
      fields.push_back(arrow::field(col, arrow::utf8()));
      arrow::StringBuilder builder;
      for (int row : indices) {
        if (!builder
                 .Append("s" + std::to_string(id_) + "_" + std::to_string(row))
                 .ok()) {
          return nullptr;
        }
      }
      auto arr = builder.Finish();
      if (!arr.ok()) return nullptr;
      arrays.push_back(arr.MoveValueUnsafe());
    }
    return arrow::Table::Make(arrow::schema(std::move(fields)),
                              std::move(arrays),
                              static_cast<int64_t>(indices.size()));
  }

 private:
  SegmentID id_;
};

class TrackedIndexResults : public IndexResults {
 public:
  TrackedIndexResults(std::vector<std::pair<idx_t, float>> entries,
                      std::shared_ptr<std::atomic<int>> live_counter,
                      std::shared_ptr<std::atomic<int>> peak_counter,
                      std::function<void()> on_destroy = nullptr)
      : entries_(std::move(entries)),
        live_counter_(std::move(live_counter)),
        peak_counter_(std::move(peak_counter)),
        on_destroy_(std::move(on_destroy)) {
    const int cur = live_counter_->fetch_add(1, std::memory_order_acq_rel) + 1;
    int prev = peak_counter_->load(std::memory_order_relaxed);
    while (cur > prev && !peak_counter_->compare_exchange_weak(
                             prev, cur, std::memory_order_relaxed)) {
    }
  }

  ~TrackedIndexResults() override {
    live_counter_->fetch_sub(1, std::memory_order_acq_rel);
    if (on_destroy_) {
      on_destroy_();
    }
  }

  size_t count() const override {
    return entries_.size();
  }

  class VecIterator : public Iterator {
   public:
    explicit VecIterator(const std::vector<std::pair<idx_t, float>> &entries)
        : entries_(entries) {}
    idx_t doc_id() const override {
      return pos_ < entries_.size() ? entries_[pos_].first : INVALID_DOC_ID;
    }
    float score() const override {
      return pos_ < entries_.size() ? entries_[pos_].second : 0.0f;
    }
    void next() override {
      if (pos_ < entries_.size()) ++pos_;
    }
    bool valid() const override {
      return pos_ < entries_.size();
    }

   private:
    const std::vector<std::pair<idx_t, float>> &entries_;
    size_t pos_{0};
  };

  IteratorUPtr create_iterator() override {
    return std::make_unique<VecIterator>(entries_);
  }

 private:
  std::vector<std::pair<idx_t, float>> entries_;
  std::shared_ptr<std::atomic<int>> live_counter_;
  std::shared_ptr<std::atomic<int>> peak_counter_;
  std::function<void()> on_destroy_;
};

TEST(TopKMergeMaterializationTest,
     SlidingWindowPoolDispatchOverlapAndSlotRelease) {
  auto drain_merge = [](const std::shared_ptr<TopKMergeNode> &merge,
                        std::vector<std::string> *out_pks = nullptr) {
    auto reader = merge->make_reader();
    int64_t total_rows = 0;
    for (;;) {
      std::shared_ptr<arrow::RecordBatch> batch;
      auto st = reader->ReadNext(&batch);
      EXPECT_TRUE(st.ok()) << st.ToString();
      if (!st.ok() || !batch) break;
      total_rows += batch->num_rows();
      if (out_pks) {
        auto arr =
            std::static_pointer_cast<arrow::StringArray>(batch->column(0));
        for (int64_t i = 0; i < arr->length(); ++i) {
          out_pks->push_back(arr->GetString(i));
        }
      }
    }
    return total_rows;
  };

  auto make_fts_task = [](std::vector<fts::FtsResult> rows,
                          std::function<void()> on_run =
                              nullptr) -> TopKMergeNode::RecallTask {
    return [rows = std::move(rows),
            on_run = std::move(on_run)]() -> Result<IndexResults::Ptr> {
      if (on_run) on_run();
      return std::static_pointer_cast<IndexResults>(
          std::make_shared<FtsIndexResults>(rows));
    };
  };

  // Case 1: query_thread_count=1 (2 segments) and query_thread_count=2 with 3
  // segments (trailing single segment) must dispatch every recall onto pool_.
  for (const auto &[pool_threads, num_segments] :
       std::vector<std::pair<uint32_t, size_t>>{{1, 2}, {2, 3}}) {
    ailego::ThreadPool pool(pool_threads, false);
    const auto caller_tid = std::this_thread::get_id();
    std::mutex mu;
    std::vector<std::thread::id> recall_tids;
    std::vector<TopKMergeNode::RecallTask> tasks;
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < num_segments; ++s) {
      tasks.push_back(
          make_fts_task({{0, 4.0f}, {1, 3.0f}, {2, 2.0f}, {3, 1.0f}}, [&]() {
            std::lock_guard<std::mutex> lock(mu);
            recall_tids.push_back(std::this_thread::get_id());
          }));
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(4);
    auto merge_res =
        TopKMergeNode::Create(std::move(tasks), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    EXPECT_EQ(drain_merge(*merge_res), 4);
    ASSERT_EQ(recall_tids.size(), num_segments);
    for (const auto &tid : recall_tids) {
      EXPECT_NE(tid, caller_tid);
      EXPECT_GE(pool.indexof(tid), 0);
    }
  }

  // Case 2: Calling from a thread already inside the pool runs inline without
  // deadlocking.
  {
    ailego::ThreadPool pool(1, false);
    int64_t rows_on_worker = -1;
    pool.execute_and_wait([&]() {
      std::vector<TopKMergeNode::RecallTask> tasks;
      std::vector<Segment::Ptr> segments;
      for (size_t s = 0; s < 2; ++s) {
        tasks.push_back(make_fts_task({{0, 3.0f}, {1, 2.0f}, {2, 1.0f}}));
        segments.push_back(std::make_shared<MinimalFetchSegment>(s));
      }
      auto query_info = std::make_shared<QueryInfo>();
      query_info->set_query_topn(3);
      auto merge_res = TopKMergeNode::Create(std::move(tasks),
                                             std::move(segments), query_info,
                                             /*descending=*/true, &pool);
      ASSERT_TRUE(merge_res) << merge_res.error().message();
      rows_on_worker = drain_merge(*merge_res);
    });
    EXPECT_EQ(rows_on_worker, 3);
  }

  // Case 3: Deterministic synchronization test for sliding window on 2 threads
  // with 4 segments [heavy0, light1, heavy2, light3] (dispatched 3, 2, 1, 0).
  // - Proves heavy0 starts BEFORE heavy2 exits (two heavy segments overlap).
  // - Proves a slot is held until the completed segment's IndexResults is
  //   merged and destroyed (seg3 result destroyed before seg1 starts; peak live
  //   IndexResults <= 2).
  // - Proves equal-score tie-breaking remains independent of completion order.
  {
    ailego::ThreadPool pool(2, false);
    auto live = std::make_shared<std::atomic<int>>(0);
    auto peak = std::make_shared<std::atomic<int>>(0);
    std::mutex sync_mu;
    std::condition_variable sync_cv;
    bool heavy2_entered = false;
    bool heavy0_entered = false;
    bool seg3_released = false;
    bool seg1_saw_seg3_released = false;
    bool heavy0_saw_heavy2_active = false;

    std::vector<TopKMergeNode::RecallTask> tasks(4);
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < 4; ++s) {
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }

    // seg3 (light): returns immediately; records destruction of its results.
    tasks[3] = [&]() -> Result<IndexResults::Ptr> {
      return std::make_shared<TrackedIndexResults>(
          std::vector<std::pair<idx_t, float>>{{0, 10.0f}}, live, peak, [&]() {
            std::lock_guard<std::mutex> lock(sync_mu);
            seg3_released = true;
          });
    };

    // seg2 (heavy2): waits until heavy0 has started before finishing!
    // Under a fixed 2-segment barrier window this would deadlock; under a
    // sliding window seg3 finishes, releases its slot, seg1 runs & releases,
    // and heavy0 starts and unblocks heavy2.
    tasks[2] = [&]() -> Result<IndexResults::Ptr> {
      {
        std::unique_lock<std::mutex> lock(sync_mu);
        heavy2_entered = true;
        sync_cv.notify_all();
        sync_cv.wait(lock, [&]() { return heavy0_entered; });
      }
      return std::make_shared<TrackedIndexResults>(
          std::vector<std::pair<idx_t, float>>{{0, 10.0f}}, live, peak);
    };

    // seg1 (light): verifies seg3's IndexResults was already destroyed before
    // this refill started.
    tasks[1] = [&]() -> Result<IndexResults::Ptr> {
      {
        std::lock_guard<std::mutex> lock(sync_mu);
        seg1_saw_seg3_released = seg3_released;
      }
      return std::make_shared<TrackedIndexResults>(
          std::vector<std::pair<idx_t, float>>{{0, 10.0f}}, live, peak);
    };

    // seg0 (heavy0): asserts heavy2 is already running and unblocks it.
    tasks[0] = [&]() -> Result<IndexResults::Ptr> {
      {
        std::unique_lock<std::mutex> lock(sync_mu);
        sync_cv.wait(lock, [&]() { return heavy2_entered; });
        heavy0_saw_heavy2_active = true;
        heavy0_entered = true;
        sync_cv.notify_all();
      }
      return std::make_shared<TrackedIndexResults>(
          std::vector<std::pair<idx_t, float>>{{0, 10.0f}}, live, peak);
    };

    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(4);
    auto merge_res =
        TopKMergeNode::Create(std::move(tasks), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    std::vector<std::string> pks;
    ASSERT_EQ(drain_merge(*merge_res, &pks), 4);
    EXPECT_TRUE(seg1_saw_seg3_released);
    EXPECT_TRUE(heavy0_saw_heavy2_active);
    EXPECT_LE(peak->load(), 2);
    EXPECT_EQ(live->load(), 0);
    // All four segments tied at score 10.0; deterministic tie-break prefers
    // higher segment index first regardless of completion order.
    EXPECT_EQ(pks, (std::vector<std::string>{"s3_0", "s2_0", "s1_0", "s0_0"}));
  }

  // Case 4a: On a 1-thread pool, a worker failure (Status error or bad_alloc)
  // deterministically prevents subsequent segments from ever being submitted,
  // releases all results, and leaves the pool healthy for the next query.
  for (const bool throw_bad_alloc : {false, true}) {
    ailego::ThreadPool pool(1, false);
    std::atomic<int> unsubmitted_ran{0};
    std::vector<TopKMergeNode::RecallTask> tasks(3);
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < 3; ++s) {
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    tasks[2] = [throw_bad_alloc]() -> Result<IndexResults::Ptr> {
      if (throw_bad_alloc) {
        throw std::bad_alloc();
      }
      return tl::make_unexpected(
          Status::InternalError("injected recall error"));
    };
    for (size_t s = 0; s < 2; ++s) {
      tasks[s] = [&]() -> Result<IndexResults::Ptr> {
        unsubmitted_ran.fetch_add(1, std::memory_order_relaxed);
        return std::static_pointer_cast<IndexResults>(
            std::make_shared<FtsIndexResults>(
                std::vector<fts::FtsResult>{{0, 1.0f}}));
      };
    }

    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(4);
    auto merge_res =
        TopKMergeNode::Create(std::move(tasks), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    auto reader = (*merge_res)->make_reader();
    std::shared_ptr<arrow::RecordBatch> batch;
    auto st = reader->ReadNext(&batch);
    ASSERT_FALSE(st.ok());
    if (throw_bad_alloc) {
      EXPECT_TRUE(st.IsOutOfMemory()) << st.ToString();
    } else {
      EXPECT_TRUE(st.IsExecutionError()) << st.ToString();
    }
    EXPECT_EQ(unsubmitted_ran.load(), 0);

    // Subsequent normal query on the same pool must succeed cleanly.
    std::vector<TopKMergeNode::RecallTask> followup_tasks;
    std::vector<Segment::Ptr> followup_segments;
    for (size_t s = 0; s < 2; ++s) {
      followup_tasks.push_back(make_fts_task({{0, 3.0f}, {1, 2.0f}}));
      followup_segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    auto followup_qi = std::make_shared<QueryInfo>();
    followup_qi->set_query_topn(4);
    auto followup_merge = TopKMergeNode::Create(
        std::move(followup_tasks), std::move(followup_segments), followup_qi,
        /*descending=*/true, &pool);
    ASSERT_TRUE(followup_merge) << followup_merge.error().message();
    EXPECT_EQ(drain_merge(*followup_merge), 4);
  }

  // Case 4b: On a 2-thread pool, when one in-flight segment fails in merge
  // while the peer segment is still running, seg3's result destructor runs
  // strictly AFTER failed=true is recorded; unblocking seg2 from that
  // destructor deterministically proves seg0/seg1 are never admitted and seg2
  // exits and releases its results before the query returns.
  {
    ailego::ThreadPool pool(2, false);
    auto live = std::make_shared<std::atomic<int>>(0);
    auto peak = std::make_shared<std::atomic<int>>(0);
    std::atomic<int> unsubmitted_ran{0};
    std::atomic<bool> peer_exited{false};
    std::mutex mu;
    std::condition_variable cv;
    bool peer_started = false;
    bool seg3_failed_and_released = false;

    std::vector<TopKMergeNode::RecallTask> tasks(4);
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < 4; ++s) {
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }

    // seg3 returns an out-of-range doc_id so merge_result() sets failed=true,
    // then destroys seg3's TrackedIndexResults which unblocks seg2.
    tasks[3] = [&]() -> Result<IndexResults::Ptr> {
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&]() { return peer_started; });
      }
      const idx_t overflow_id =
          static_cast<idx_t>(std::numeric_limits<int32_t>::max()) + 1;
      return std::make_shared<TrackedIndexResults>(
          std::vector<std::pair<idx_t, float>>{{overflow_id, 5.0f}}, live, peak,
          [&]() {
            std::lock_guard<std::mutex> lock(mu);
            seg3_failed_and_released = true;
            cv.notify_all();
          });
    };
    tasks[2] = [&]() -> Result<IndexResults::Ptr> {
      {
        std::unique_lock<std::mutex> lock(mu);
        peer_started = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return seg3_failed_and_released; });
      }
      auto res = std::make_shared<TrackedIndexResults>(
          std::vector<std::pair<idx_t, float>>{{0, 5.0f}}, live, peak);
      peer_exited.store(true, std::memory_order_release);
      return res;
    };
    for (size_t s = 0; s < 2; ++s) {
      tasks[s] = [&]() -> Result<IndexResults::Ptr> {
        unsubmitted_ran.fetch_add(1, std::memory_order_relaxed);
        return std::make_shared<TrackedIndexResults>(
            std::vector<std::pair<idx_t, float>>{{0, 1.0f}}, live, peak);
      };
    }

    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(4);
    auto merge_res =
        TopKMergeNode::Create(std::move(tasks), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    auto reader = (*merge_res)->make_reader();
    std::shared_ptr<arrow::RecordBatch> batch;
    auto st = reader->ReadNext(&batch);
    ASSERT_FALSE(st.ok());
    EXPECT_TRUE(st.IsInvalid()) << st.ToString();
    EXPECT_TRUE(peer_exited.load(std::memory_order_acquire));
    EXPECT_EQ(unsubmitted_ran.load(), 0);
    EXPECT_EQ(live->load(), 0);

    // Subsequent normal query on the same pool must succeed cleanly.
    std::vector<TopKMergeNode::RecallTask> followup_tasks;
    std::vector<Segment::Ptr> followup_segments;
    for (size_t s = 0; s < 2; ++s) {
      followup_tasks.push_back(make_fts_task({{0, 3.0f}, {1, 2.0f}}));
      followup_segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    auto followup_qi = std::make_shared<QueryInfo>();
    followup_qi->set_query_topn(4);
    auto followup_merge = TopKMergeNode::Create(
        std::move(followup_tasks), std::move(followup_segments), followup_qi,
        /*descending=*/true, &pool);
    ASSERT_TRUE(followup_merge) << followup_merge.error().message();
    EXPECT_EQ(drain_merge(*followup_merge), 4);
  }

  // Case 5a: Last worker still tearing down after publishing to `ready` and
  // calling `cv.notify_one()` — TaskGroup::wait_finish() must guarantee that
  // prepare()/ReadNext() does not return (and destroy stack mu/cv) before the
  // worker's closure has actually exited.
  {
    ailego::ThreadPool pool(2, false);
    std::atomic<bool> last_worker_exited{false};
    std::vector<TopKMergeNode::RecallTask> tasks(2);
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < 2; ++s) {
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    tasks[1] = make_fts_task({{0, 2.0f}});
    auto exit_guard = std::shared_ptr<void>(nullptr, [&](void *) {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      last_worker_exited.store(true, std::memory_order_release);
    });
    tasks[0] = [exit_guard =
                    std::move(exit_guard)]() -> Result<IndexResults::Ptr> {
      (void)exit_guard;
      return std::static_pointer_cast<IndexResults>(
          std::make_shared<FtsIndexResults>(
              std::vector<fts::FtsResult>{{0, 5.0f}}));
    };

    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(2);
    auto merge_res =
        TopKMergeNode::Create(std::move(tasks), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    auto reader = (*merge_res)->make_reader();
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_TRUE(reader->ReadNext(&batch).ok());
    ASSERT_TRUE(batch != nullptr);
    EXPECT_EQ(batch->num_rows(), 2);
    // Must already be true the instant ReadNext() returns.
    EXPECT_TRUE(last_worker_exited.load(std::memory_order_acquire));
  }

  // Case 5b: Post-dequeue ToArrowError() throwing std::bad_alloc while a peer
  // worker is still running — PoppedSlotGuard must decrement in_flight once so
  // DrainGuard never blocks waiting on the already-dequeued slot, waits for
  // the peer worker to exit, returns OutOfMemory, and leaves the pool healthy.
  {
    ailego::ThreadPool pool(2, false);
    auto live = std::make_shared<std::atomic<int>>(0);
    auto peak = std::make_shared<std::atomic<int>>(0);
    std::atomic<bool> peer_exited{false};
    std::mutex mu;
    std::condition_variable cv;
    bool peer_started = false;
    bool fail_submitted = false;

    std::vector<TopKMergeNode::RecallTask> tasks(3);
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < 3; ++s) {
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }

    // seg2 returns a Status with a 5 KiB message so ToArrowError() allocates
    // within [4096, 8192] on the query thread after slot dequeue.
    const std::string long_err(5000, 'e');
    tasks[2] = [&]() -> Result<IndexResults::Ptr> {
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&]() { return peer_started; });
        fail_submitted = true;
        cv.notify_all();
      }
      return tl::make_unexpected(Status::InternalError(long_err));
    };
    tasks[1] = [&]() -> Result<IndexResults::Ptr> {
      {
        std::unique_lock<std::mutex> lock(mu);
        peer_started = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return fail_submitted; });
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      auto res = std::make_shared<TrackedIndexResults>(
          std::vector<std::pair<idx_t, float>>{{0, 5.0f}}, live, peak);
      peer_exited.store(true, std::memory_order_release);
      return res;
    };
    tasks[0] = make_fts_task({{0, 1.0f}});

    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(4);
    auto merge_res =
        TopKMergeNode::Create(std::move(tasks), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    auto reader = (*merge_res)->make_reader();
    std::shared_ptr<arrow::RecordBatch> batch;
    arrow::Status st;
    int injected_hits = 0;
    {
      ScopedThreadAllocFailure fail_to_arrow_error(4096, 8192, 10);
      st = reader->ReadNext(&batch);
      injected_hits = fail_to_arrow_error.hits();
    }
    EXPECT_GE(injected_hits, 1);
    ASSERT_FALSE(st.ok());
    EXPECT_TRUE(st.IsOutOfMemory()) << st.ToString();
    EXPECT_TRUE(peer_exited.load(std::memory_order_acquire));
    EXPECT_EQ(live->load(), 0);

    // Follow-up query on the same pool succeeds cleanly.
    std::vector<TopKMergeNode::RecallTask> followup_tasks;
    std::vector<Segment::Ptr> followup_segments;
    for (size_t s = 0; s < 2; ++s) {
      followup_tasks.push_back(make_fts_task({{0, 3.0f}, {1, 2.0f}}));
      followup_segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    auto followup_qi = std::make_shared<QueryInfo>();
    followup_qi->set_query_topn(4);
    auto followup_merge = TopKMergeNode::Create(
        std::move(followup_tasks), std::move(followup_segments), followup_qi,
        /*descending=*/true, &pool);
    ASSERT_TRUE(followup_merge) << followup_merge.error().message();
    EXPECT_EQ(drain_merge(*followup_merge), 4);
  }
}

TEST(TopKMergeMaterializationTest,
     BufferedNarrowAndWideProjectionBatchingAndPeakMemory) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());

  // 1. Narrow projection (2 segments x 4,096 rows = 8,192 interleaved winners,
  // PK + int64 tag): must materialize in 1 single batch so ParquetBufferPool
  // acquire count matches baseline (4 = 2 segments * 2 columns).
  {
    const std::string path = "buffered_narrow_batch_test_collection";
    FileHelper::RemoveDirectory(path);
    constexpr int kSegments = 2;
    constexpr int kRowsPerSeg = 4096;
    constexpr int kTotalRows = kSegments * kRowsPerSeg;

    auto schema = std::make_shared<CollectionSchema>("narrow_batch_test");
    schema->set_max_doc_count_per_segment(kRowsPerSeg);
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT64, false))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "b1", DataType::BOOL, false))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "b2", DataType::BOOL, false))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "short_str", DataType::STRING, false))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, uint32_t{2}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::IP, QuantizeType::UNDEFINED)))
                    .ok());
    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created) << created.error().message();
    auto col = std::move(*created);
    for (int seg = 0; seg < kSegments; ++seg) {
      for (int base = 0; base < kRowsPerSeg; base += 1024) {
        std::vector<Doc> docs;
        const int chunk = std::min(1024, kRowsPerSeg - base);
        docs.reserve(chunk);
        for (int row = base; row < base + chunk; ++row) {
          const int key = seg * kRowsPerSeg + row;
          const float score =
              static_cast<float>(kTotalRows - (row * kSegments + seg));
          Doc doc;
          doc.set_pk(std::to_string(key));
          doc.set<int64_t>("tag", key * 7);
          doc.set<bool>("b1", (key % 2) == 0);
          doc.set<bool>("b2", (key % 3) == 0);
          doc.set<std::string>("short_str", "s_" + std::to_string(key));
          doc.set<std::vector<float>>("vec", {score, 0.0f});
          docs.push_back(std::move(doc));
        }
        auto ins = col->insert(docs);
        ASSERT_TRUE(ins) << ins.error().message();
      }
      ASSERT_TRUE(col->flush().ok());
    }
    ASSERT_TRUE(col->close().ok());
    col.reset();

    auto opened = Collection::Open(path, CollectionOptions{true, false});
    ASSERT_TRUE(opened) << opened.error().message();
    col = std::move(*opened);

    // 1a. PK + int64 tag -> 4 acquires (2 segments * 2 columns = 1 batch).
    {
      SearchQuery query;
      query.target_.field_name_ = "vec";
      query.target_.set_vector(EncodeDense({1.0f, 0.0f}));
      query.topk_ = kTotalRows;
      query.include_vector_ = false;
      query.output_fields_ = std::vector<std::string>{"tag"};

      auto warmup = col->query(query);
      ASSERT_TRUE(warmup) << warmup.error().message();
      ASSERT_EQ(warmup->size(), static_cast<size_t>(kTotalRows));

      const uint64_t before_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      auto res = col->query(query);
      const uint64_t after_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      ASSERT_TRUE(res) << res.error().message();
      ASSERT_EQ(res->size(), static_cast<size_t>(kTotalRows));
      EXPECT_EQ(after_acquires - before_acquires, 4u);

      for (int i = 0; i < kTotalRows; ++i) {
        const int expected_row = i / kSegments;
        const int expected_seg = i % kSegments;
        const int expected_key = expected_seg * kRowsPerSeg + expected_row;
        EXPECT_EQ((*res)[i]->pk(), std::to_string(expected_key));
        EXPECT_EQ((*res)[i]->get<int64_t>("tag"),
                  static_cast<int64_t>(expected_key) * 7);
        if (i > 0) {
          EXPECT_GE((*res)[i - 1]->score(), (*res)[i]->score());
        }
      }
    }

    // 1b. PK + two bit-packed BOOL columns -> 6 acquires (2 segments * 3
    // columns = 1 batch, not split by misclassifying byte_width()==0).
    {
      SearchQuery query;
      query.target_.field_name_ = "vec";
      query.target_.set_vector(EncodeDense({1.0f, 0.0f}));
      query.topk_ = kTotalRows;
      query.include_vector_ = false;
      query.output_fields_ = std::vector<std::string>{"b1", "b2"};

      auto warmup = col->query(query);
      ASSERT_TRUE(warmup) << warmup.error().message();
      ASSERT_EQ(warmup->size(), static_cast<size_t>(kTotalRows));

      const uint64_t before_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      auto res = col->query(query);
      const uint64_t after_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      ASSERT_TRUE(res) << res.error().message();
      ASSERT_EQ(res->size(), static_cast<size_t>(kTotalRows));
      EXPECT_EQ(after_acquires - before_acquires, 6u);

      for (int i = 0; i < kTotalRows; ++i) {
        const int expected_row = i / kSegments;
        const int expected_seg = i % kSegments;
        const int expected_key = expected_seg * kRowsPerSeg + expected_row;
        EXPECT_EQ((*res)[i]->pk(), std::to_string(expected_key));
        EXPECT_EQ((*res)[i]->get<bool>("b1"), (expected_key % 2) == 0);
        EXPECT_EQ((*res)[i]->get<bool>("b2"), (expected_key % 3) == 0);
        if (i > 0) {
          EXPECT_GE((*res)[i - 1]->score(), (*res)[i]->score());
        }
      }
    }

    // 1c. PK + short variable-length STRING -> single-ReadNext() scope measures
    // real Arrow offset lengths (~200 KiB << 16 MiB), fitting all 8,192 rows in
    // 1 batch with exactly 4 Parquet acquires (matching baseline) and 0 pins
    // retained after return.
    {
      SearchQuery query;
      query.target_.field_name_ = "vec";
      query.target_.set_vector(EncodeDense({1.0f, 0.0f}));
      query.topk_ = kTotalRows;
      query.include_vector_ = false;
      query.output_fields_ = std::vector<std::string>{"short_str"};

      auto warmup = col->query(query);
      ASSERT_TRUE(warmup) << warmup.error().message();
      ASSERT_EQ(warmup->size(), static_cast<size_t>(kTotalRows));

      const int64_t pins_before =
          ParquetBufferPool::get_instance().active_pin_count();
      const uint64_t before_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      auto res = col->query(query);
      const uint64_t after_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      const int64_t pins_after =
          ParquetBufferPool::get_instance().active_pin_count();
      ASSERT_TRUE(res) << res.error().message();
      ASSERT_EQ(res->size(), static_cast<size_t>(kTotalRows));
      EXPECT_EQ(after_acquires - before_acquires, 4u);
      EXPECT_EQ(pins_after, pins_before);

      for (int i = 0; i < kTotalRows; ++i) {
        const int expected_row = i / kSegments;
        const int expected_seg = i % kSegments;
        const int expected_key = expected_seg * kRowsPerSeg + expected_row;
        EXPECT_EQ((*res)[i]->pk(), std::to_string(expected_key));
        EXPECT_EQ((*res)[i]->get<std::string>("short_str"),
                  "s_" + std::to_string(expected_key));
        if (i > 0) {
          EXPECT_GE((*res)[i - 1]->score(), (*res)[i]->score());
        }
      }
    }

    ASSERT_TRUE(col->close().ok());
    col.reset();
    FileHelper::RemoveDirectory(path);
  }

  // 2. Wide projection (4 segments x 2,048 rows = 8,192 interleaved winners,
  // three 4 KiB text columns -> ~96 MiB total payload): adaptive batch sizing
  // must split materialization into multiple batches while keeping correctness
  // and bounding transient Arrow peak memory well below unbatched full-result
  // materialization (~192 MiB for table + Take).
  {
    const std::string path = "buffered_wide_batch_test_collection";
    FileHelper::RemoveDirectory(path);
    constexpr int kSegments = 4;
    constexpr int kRowsPerSeg = 2048;
    constexpr int kTotalRows = kSegments * kRowsPerSeg;
    constexpr size_t kWideBytes = 4096;

    auto schema = std::make_shared<CollectionSchema>("wide_batch_test");
    schema->set_max_doc_count_per_segment(kRowsPerSeg);
    for (const char *col_name : {"p1", "p2", "p3"}) {
      ASSERT_TRUE(schema
                      ->add_field(std::make_shared<FieldSchema>(
                          col_name, DataType::STRING, false))
                      .ok());
    }
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, uint32_t{2}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::IP, QuantizeType::UNDEFINED)))
                    .ok());
    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created) << created.error().message();
    auto col = std::move(*created);
    const std::string pad(kWideBytes - 16, 'x');
    for (int seg = 0; seg < kSegments; ++seg) {
      for (int base = 0; base < kRowsPerSeg; base += 1024) {
        std::vector<Doc> docs;
        const int chunk = std::min(1024, kRowsPerSeg - base);
        docs.reserve(chunk);
        for (int row = base; row < base + chunk; ++row) {
          const int key = seg * kRowsPerSeg + row;
          const float score =
              static_cast<float>(kTotalRows - (row * kSegments + seg));
          Doc doc;
          doc.set_pk(std::to_string(key));
          doc.set<std::string>("p1", "a_" + std::to_string(key) + "_" + pad);
          doc.set<std::string>("p2", "b_" + std::to_string(key) + "_" + pad);
          doc.set<std::string>("p3", "c_" + std::to_string(key) + "_" + pad);
          doc.set<std::vector<float>>("vec", {score, 0.0f});
          docs.push_back(std::move(doc));
        }
        auto ins = col->insert(docs);
        ASSERT_TRUE(ins) << ins.error().message();
      }
      ASSERT_TRUE(col->flush().ok());
    }
    ASSERT_TRUE(col->close().ok());
    col.reset();

    auto opened = Collection::Open(path, CollectionOptions{true, false});
    ASSERT_TRUE(opened) << opened.error().message();
    col = std::move(*opened);

    // 2a. Single 4 KiB wide column on real buffered Collection::query():
    // real-width batching splits 8,192 rows (~32 MiB) into ~3 batches (<= 16
    // MiB each) instead of a single 32+ MiB batch.
    {
      SearchQuery single_wide;
      single_wide.target_.field_name_ = "vec";
      single_wide.target_.set_vector(EncodeDense({1.0f, 0.0f}));
      single_wide.topk_ = kTotalRows;
      single_wide.include_vector_ = false;
      single_wide.output_fields_ = std::vector<std::string>{"p1"};

      const int64_t pins_before =
          ParquetBufferPool::get_instance().active_pin_count();
      const uint64_t before_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      auto res = col->query(single_wide);
      const uint64_t after_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      const int64_t pins_after =
          ParquetBufferPool::get_instance().active_pin_count();
      ASSERT_TRUE(res) << res.error().message();
      ASSERT_EQ(res->size(), static_cast<size_t>(kTotalRows));
      // 4 segments * 2 columns = 8 acquires per batch -> >= 3 batches (>= 24).
      EXPECT_GE(after_acquires - before_acquires, 8u * 3u);
      EXPECT_EQ(pins_after, pins_before);
      for (int i : {0, 255, 256, 1279, 1280, 5375, 5376, kTotalRows - 1}) {
        const int expected_row = i / kSegments;
        const int expected_seg = i % kSegments;
        const int expected_key = expected_seg * kRowsPerSeg + expected_row;
        EXPECT_EQ((*res)[i]->pk(), std::to_string(expected_key));
        EXPECT_EQ((*res)[i]->get<std::string>("p1"),
                  "a_" + std::to_string(expected_key) + "_" + pad);
      }
    }

    // 2b. Three 4 KiB wide columns (~96 MiB total) on real buffered
    // Collection::query(): calibrates at 256 rows, adapts to ~1,363 rows/batch.
    {
      SearchQuery query;
      query.target_.field_name_ = "vec";
      query.target_.set_vector(EncodeDense({1.0f, 0.0f}));
      query.topk_ = kTotalRows;
      query.include_vector_ = false;
      query.output_fields_ = std::vector<std::string>{"p1", "p2", "p3"};

      const uint64_t before_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      auto res = col->query(query);
      const uint64_t after_acquires =
          ParquetBufferPool::get_instance().acquire_count();
      ASSERT_TRUE(res) << res.error().message();
      ASSERT_EQ(res->size(), static_cast<size_t>(kTotalRows));
      // 4 segments * 4 columns = 16 acquires per batch -> >= 6 batches.
      EXPECT_GE(after_acquires - before_acquires, 16u * 6u);

      for (int i : {0, 255, 256, 1279, 1280, 2642, 2643, kTotalRows - 1}) {
        const int expected_row = i / kSegments;
        const int expected_seg = i % kSegments;
        const int expected_key = expected_seg * kRowsPerSeg + expected_row;
        EXPECT_EQ((*res)[i]->pk(), std::to_string(expected_key));
        EXPECT_EQ((*res)[i]->get<std::string>("p1"),
                  "a_" + std::to_string(expected_key) + "_" + pad);
        EXPECT_EQ((*res)[i]->get<std::string>("p2"),
                  "b_" + std::to_string(expected_key) + "_" + pad);
        EXPECT_EQ((*res)[i]->get<std::string>("p3"),
                  "c_" + std::to_string(expected_key) + "_" + pad);
      }
    }

    ASSERT_TRUE(col->close().ok());
    col.reset();
    FileHelper::RemoveDirectory(path);
  }
}

size_t MeasureArrayDataBytes(const arrow::ArrayData &data) {
  size_t total = 0;
  for (const auto &buf : data.buffers) {
    if (buf) total += static_cast<size_t>(buf->size());
  }
  for (const auto &child : data.child_data) {
    if (child) total += MeasureArrayDataBytes(*child);
  }
  return total;
}

size_t MeasureBatchBytes(const arrow::RecordBatch &batch) {
  size_t total = 0;
  for (int i = 0; i < batch.num_columns(); ++i) {
    const auto &col = batch.column(i);
    if (col && col->data()) {
      total += MeasureArrayDataBytes(*col->data());
    }
  }
  return total;
}

class ConfigurableWideSegment : public MockSegment {
 public:
  ConfigurableWideSegment(SegmentID id,
                          std::function<size_t(int)> payload_bytes_fn,
                          arrow::MemoryPool *pool,
                          std::shared_ptr<std::atomic<size_t>> fetched_rows)
      : id_(id),
        payload_bytes_fn_(std::move(payload_bytes_fn)),
        pool_(pool),
        fetched_rows_(std::move(fetched_rows)) {}

  SegmentID id() const override {
    return id_;
  }

  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices) const override {
    if (!indices.empty() && fetched_rows_) {
      fetched_rows_->fetch_add(indices.size(), std::memory_order_acq_rel);
    }
    arrow::FieldVector fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto &col : columns) {
      fields.push_back(arrow::field(col, arrow::utf8()));
      arrow::StringBuilder builder(pool_);
      for (int row : indices) {
        if (col == USER_ID) {
          if (!builder
                   .Append("s" + std::to_string(id_) + "_" +
                           std::to_string(row))
                   .ok()) {
            return nullptr;
          }
        } else {
          const size_t target_len = payload_bytes_fn_(row);
          std::string value =
              "p_" + std::to_string(id_) + "_" + std::to_string(row) + "_";
          if (value.size() < target_len) {
            value.append(target_len - value.size(), 'x');
          }
          if (!builder.Append(value).ok()) {
            return nullptr;
          }
        }
      }
      auto arr = builder.Finish();
      if (!arr.ok()) return nullptr;
      arrays.push_back(arr.MoveValueUnsafe());
    }
    return arrow::Table::Make(arrow::schema(std::move(fields)),
                              std::move(arrays),
                              static_cast<int64_t>(indices.size()));
  }

 private:
  SegmentID id_;
  std::function<size_t(int)> payload_bytes_fn_;
  arrow::MemoryPool *pool_;
  std::shared_ptr<std::atomic<size_t>> fetched_rows_;
};

TEST(TopKMergeMaterializationTest,
     QueryIsolatedWideCalibrationWidthJumpAndSlowConsumer) {
  auto make_interleaved_node =
      [](size_t rows_per_seg, std::function<size_t(int)> width_fn,
         arrow::MemoryPool *query_pool,
         std::shared_ptr<std::atomic<size_t>> fetched_rows) {
        constexpr size_t kSegments = 2;
        const size_t total_rows = kSegments * rows_per_seg;
        std::vector<TopKMergeNode::RecallTask> tasks;
        std::vector<Segment::Ptr> segments;
        for (size_t seg = 0; seg < kSegments; ++seg) {
          std::vector<fts::FtsResult> hits;
          hits.reserve(rows_per_seg);
          for (size_t row = 0; row < rows_per_seg; ++row) {
            const float score =
                static_cast<float>(total_rows - (row * kSegments + seg));
            hits.push_back(fts::FtsResult{static_cast<uint64_t>(row), score});
          }
          tasks.push_back(
              [hits = std::move(hits)]() -> Result<IndexResults::Ptr> {
                return std::static_pointer_cast<IndexResults>(
                    std::make_shared<FtsIndexResults>(hits));
              });
          segments.push_back(std::make_shared<ConfigurableWideSegment>(
              seg, width_fn, query_pool, fetched_rows));
        }
        auto query_info = std::make_shared<QueryInfo>();
        query_info->set_query_topn(static_cast<uint32_t>(total_rows));
        static const FieldSchema payload_schema("payload", DataType::STRING,
                                                false);
        query_info->add_select_item_schema_ptr("payload", &payload_schema);
        return TopKMergeNode::Create(std::move(tasks), std::move(segments),
                                     std::move(query_info), /*descending=*/true,
                                     /*pool=*/nullptr, query_pool);
      };

  // Case 1: Single 4 KiB wide column (12,000 interleaved rows ~= 48 MiB).
  // Isolated ProxyMemoryPool proves Batch #1 is calibrated (~1 MiB, not 41.8
  // MiB), every batch stays near the 16 MiB soft target, and per-query peak
  // Arrow memory stays far below unbatched (~96 MiB for table + Take).
  {
    arrow::ProxyMemoryPool query_pool(arrow::default_memory_pool());
    auto fetched_rows = std::make_shared<std::atomic<size_t>>(0);
    auto node_res = make_interleaved_node(
        6000, [](int) { return size_t{4096}; }, &query_pool, fetched_rows);
    ASSERT_TRUE(node_res) << node_res.error().message();
    auto reader = (*node_res)->make_reader();

    std::vector<int64_t> batch_rows;
    std::vector<size_t> batch_bytes;
    int64_t total = 0;
    std::shared_ptr<arrow::RecordBatch> batch;
    for (;;) {
      ASSERT_TRUE(reader->ReadNext(&batch).ok());
      if (!batch) break;
      batch_rows.push_back(batch->num_rows());
      batch_bytes.push_back(MeasureBatchBytes(*batch));
      total += batch->num_rows();
    }
    EXPECT_EQ(total, 12000);
    ASSERT_GE(batch_rows.size(), 4u);
    EXPECT_EQ(batch_rows[0], 256);
    EXPECT_LE(batch_bytes[0], 2u * 1024u * 1024u);
    for (size_t bytes : batch_bytes) {
      EXPECT_LE(bytes, 20u * 1024u * 1024u);
    }
    // Peak is ~48 MiB (16 MiB input batch + 32 MiB power-of-2 Take output
    // buffer), far below unbatched single-batch materialization (~372 MiB).
    EXPECT_LT(query_pool.max_memory(), 56LL * 1024 * 1024)
        << "query_pool.max_memory=" << query_pool.max_memory();
    EXPECT_EQ(query_pool.bytes_allocated(), 0);
  }

  // Case 2: Sudden width jump — first 256 rows (row < 128 per segment) are
  // tiny (32 B), remaining rows jump 512x to 16 KiB each (~124 MiB total).
  // Bounded ramp-up keeps Batch #2 at 1,024 rows (~16 MiB) instead of jumping
  // to all remaining rows (~124 MiB).
  {
    arrow::ProxyMemoryPool query_pool(arrow::default_memory_pool());
    auto fetched_rows = std::make_shared<std::atomic<size_t>>(0);
    auto node_res = make_interleaved_node(
        4096, [](int row) { return row < 128 ? size_t{32} : size_t{16384}; },
        &query_pool, fetched_rows);
    ASSERT_TRUE(node_res) << node_res.error().message();
    auto reader = (*node_res)->make_reader();

    std::vector<int64_t> batch_rows;
    std::vector<size_t> batch_bytes;
    int64_t total = 0;
    std::shared_ptr<arrow::RecordBatch> batch;
    for (;;) {
      ASSERT_TRUE(reader->ReadNext(&batch).ok());
      if (!batch) break;
      batch_rows.push_back(batch->num_rows());
      batch_bytes.push_back(MeasureBatchBytes(*batch));
      total += batch->num_rows();
    }
    EXPECT_EQ(total, 8192);
    ASSERT_GE(batch_rows.size(), 8u);
    EXPECT_EQ(batch_rows[0], 256);
    EXPECT_LT(batch_bytes[0], 64u * 1024u);
    EXPECT_EQ(batch_rows[1], 1024);
    EXPECT_LE(batch_bytes[1], 20u * 1024u * 1024u);
    for (size_t bytes : batch_bytes) {
      EXPECT_LE(bytes, 20u * 1024u * 1024u);
    }
    // Peak is ~48 MiB (16 MiB input batch + 32 MiB power-of-2 Take output
    // buffer), far below unbatched single-batch materialization (~372 MiB).
    EXPECT_LT(query_pool.max_memory(), 56LL * 1024 * 1024)
        << "query_pool.max_memory=" << query_pool.max_memory();
    EXPECT_EQ(query_pool.bytes_allocated(), 0);
  }

  // Case 3: Slow consumer — pull-based reader must not eagerly queue future
  // batches while the consumer is paused; pending unconsumed bytes stay 0.
  {
    arrow::ProxyMemoryPool query_pool(arrow::default_memory_pool());
    auto fetched_rows = std::make_shared<std::atomic<size_t>>(0);
    auto node_res = make_interleaved_node(
        4096, [](int) { return size_t{4096}; }, &query_pool, fetched_rows);
    ASSERT_TRUE(node_res) << node_res.error().message();
    auto reader = (*node_res)->make_reader();

    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_TRUE(reader->ReadNext(&batch).ok());
    ASSERT_TRUE(batch != nullptr);
    EXPECT_EQ(batch->num_rows(), 256);
    EXPECT_EQ(fetched_rows->load(std::memory_order_acquire), 256u);

    // Pause as a slow consumer: zero background fetches may occur.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(fetched_rows->load(std::memory_order_acquire), 256u);

    // Once caller releases its current batch, zero Arrow bytes remain queued.
    batch.reset();
    EXPECT_EQ(query_pool.bytes_allocated(), 0);

    // Pulling the next batch materializes only the next adaptive chunk on
    // demand (1,024 rows) and drains cleanly to 8,192 rows.
    ASSERT_TRUE(reader->ReadNext(&batch).ok());
    ASSERT_TRUE(batch != nullptr);
    EXPECT_EQ(batch->num_rows(), 1024);
    EXPECT_EQ(fetched_rows->load(std::memory_order_acquire), 1280u);

    int64_t total = 256 + batch->num_rows();
    for (;;) {
      ASSERT_TRUE(reader->ReadNext(&batch).ok());
      if (!batch) break;
      total += batch->num_rows();
    }
    EXPECT_EQ(total, 8192);
    EXPECT_EQ(fetched_rows->load(std::memory_order_acquire), 8192u);
    EXPECT_EQ(query_pool.bytes_allocated(), 0);
  }
}

TEST(TopKMergeMaterializationTest,
     PublicQueryOomFallbackDoesNotThrowAndRecovers) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());

  // 1. Direct Reader: once OOM triggers inside ReadNext(), latch ALL
  // subsequent allocations on the query thread to fail as well. Moving the
  // pre-built oom_status_ must not allocate, must return OutOfMemory without
  // throwing, and must put the reader into a terminal state.
  {
    std::vector<TopKMergeNode::RecallTask> tasks(2);
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < 2; ++s) {
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    tasks[1] = []() -> Result<IndexResults::Ptr> { throw std::bad_alloc(); };
    tasks[0] = []() -> Result<IndexResults::Ptr> {
      return std::static_pointer_cast<IndexResults>(
          std::make_shared<FtsIndexResults>(
              std::vector<fts::FtsResult>{{0, 1.0f}}));
    };
    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(4);
    auto merge_res =
        TopKMergeNode::Create(std::move(tasks), std::move(segments), query_info,
                              /*descending=*/true,
                              /*pool=*/nullptr);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    auto reader = (*merge_res)->make_reader();
    std::shared_ptr<arrow::RecordBatch> batch;
    arrow::Status st;
    {
      // Fail every single allocation on the query thread during ReadNext().
      ScopedThreadAllocFailure fail_all(0, std::numeric_limits<size_t>::max(),
                                        1, /*fail_all_after_trigger=*/true);
      EXPECT_NO_THROW(st = reader->ReadNext(&batch));
    }
    ASSERT_FALSE(st.ok());
    EXPECT_TRUE(st.IsOutOfMemory()) << st.ToString();
    EXPECT_EQ(batch, nullptr);

    // Terminal state: a second ReadNext() returns EOF cleanly without rerun.
    EXPECT_TRUE(reader->ReadNext(&batch).ok());
    EXPECT_EQ(batch, nullptr);
  }

  // 2. Public Collection::query(): trigger OOM inside TopKMergeNode::prepare()
  // (during global heap growth on the query thread) AND latch all subsequent
  // allocations to fail through Reader::ReadNext() and SQLEngineImpl.
  // Collection::query() must return RESOURCE_EXHAUSTED (not throw bad_alloc),
  // and once OOM clears, the next query on the same Collection must succeed.
  const std::string path = "public_query_oom_fallback_collection";
  FileHelper::RemoveDirectory(path);
  constexpr int kSegments = 2;
  constexpr int kRowsPerSeg = 1000;
  auto schema = std::make_shared<CollectionSchema>("oom_fallback_test");
  schema->set_max_doc_count_per_segment(kRowsPerSeg);
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "content", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>()))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, false))
                  .ok());
  auto created =
      Collection::CreateAndOpen(path, *schema, CollectionOptions{false, false});
  ASSERT_TRUE(created) << created.error().message();
  auto col = std::move(*created);
  for (int seg = 0; seg < kSegments; ++seg) {
    std::vector<Doc> docs;
    docs.reserve(kRowsPerSeg);
    for (int row = 0; row < kRowsPerSeg; ++row) {
      const int key = seg * kRowsPerSeg + row;
      Doc doc;
      doc.set_pk(std::to_string(key));
      doc.set<std::string>("content", "needle common");
      doc.set<std::string>("payload", "p_" + std::to_string(key));
      docs.push_back(std::move(doc));
    }
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins) << ins.error().message();
    ASSERT_TRUE(col->flush().ok());
  }
  ASSERT_TRUE(col->close().ok());
  col.reset();

  auto opened = Collection::Open(path, CollectionOptions{true, false});
  ASSERT_TRUE(opened) << opened.error().message();
  col = std::move(*opened);

  SearchQuery query;
  query.target_.field_name_ = "content";
  FtsClause fts;
  fts.query_string_ = "needle";
  query.target_.clause_ = fts;
  query.topk_ = 500;
  query.output_fields_ = std::vector<std::string>{"payload"};

  // Warm up caches before injecting OOM so the first [10000, 16384] query-
  // thread allocation is TopKCandidates::offer() growing to 512 RankedDocs
  // (12,288 bytes) inside TopKMergeNode::prepare().
  auto warmup = col->query(query);
  ASSERT_TRUE(warmup) << warmup.error().message();
  ASSERT_EQ(warmup->size(), 500u);

  Result<DocPtrList> oom_res = tl::make_unexpected(Status::InternalError(""));
  int hits = 0;
  {
    ScopedThreadAllocFailure fail_and_latch(10000, 16384, 1,
                                            /*fail_all_after_trigger=*/true);
    EXPECT_NO_THROW(oom_res = col->query(query));
    hits = fail_and_latch.hits();
  }
  EXPECT_GE(hits, 1);
  ASSERT_FALSE(oom_res.has_value());
  EXPECT_EQ(oom_res.error().code(), StatusCode::RESOURCE_EXHAUSTED);

  // Follow-up query on the same Collection must succeed cleanly.
  auto recovered = col->query(query);
  ASSERT_TRUE(recovered) << recovered.error().message();
  ASSERT_EQ(recovered->size(), 500u);
  for (const auto &doc : *recovered) {
    EXPECT_EQ(doc->get<std::string>("payload"), "p_" + doc->pk());
  }

  ASSERT_TRUE(col->close().ok());
  col.reset();
  FileHelper::RemoveDirectory(path);
}

TEST(TopKMergeMaterializationTest,
     BufferedParquetScopedBatchingPinReleaseAndDegradation) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());

  auto open_persisted_segments = [](const std::string &path,
                                    const CollectionSchema &schema,
                                    const std::string &name) {
    auto vm_res = VersionManager::Recovery(path);
    EXPECT_TRUE(vm_res.has_value());
    auto vm = vm_res.value();
    Version ver = vm->get_current_version();
    auto id_map = std::make_shared<IDMap>(name);
    const std::string idmap_path = FileHelper::MakeFilePath(
        path, FileID::ID_FILE, ver.id_map_path_suffix());
    EXPECT_TRUE(id_map->open(idmap_path, false, false).ok());
    const std::string del_path = FileHelper::MakeFilePath(
        path, FileID::DELETE_FILE, ver.delete_snapshot_path_suffix());
    auto del_store = DeleteStore::CreateAndLoad(name, del_path);
    EXPECT_NE(del_store, nullptr);
    SegmentOptions seg_opts;
    seg_opts.read_only_ = true;
    seg_opts.enable_mmap_ = false;
    std::vector<Segment::Ptr> segments;
    for (const auto &meta : ver.persisted_segment_metas()) {
      auto seg_res =
          Segment::Open(path, schema, *meta, id_map, del_store, vm, seg_opts);
      EXPECT_TRUE(seg_res.has_value());
      segments.push_back(std::move(seg_res).value());
    }
    if (ver.writing_segment_meta() &&
        ver.writing_segment_meta()->doc_count() > 0) {
      auto seg_res = Segment::Open(path, schema, *ver.writing_segment_meta(),
                                   id_map, del_store, vm, seg_opts);
      EXPECT_TRUE(seg_res.has_value());
      segments.push_back(std::move(seg_res).value());
    }
    return segments;
  };

  // Case 1: Real buffered Parquet segments with wide 4 KiB text column +
  // width-jump column + 3 columns for pin-budget degradation.
  {
    const std::string path = "buffered_parquet_scoped_test_collection";
    FileHelper::RemoveDirectory(path);
    constexpr int kSegments = 2;
    constexpr int kRowsPerSeg = 3000;
    constexpr int kTotalRows = kSegments * kRowsPerSeg;

    auto schema = std::make_shared<CollectionSchema>("parquet_scoped_test");
    schema->set_max_doc_count_per_segment(kRowsPerSeg);
    for (const char *col_name : {"wide", "jump", "extra"}) {
      ASSERT_TRUE(schema
                      ->add_field(std::make_shared<FieldSchema>(
                          col_name, DataType::STRING, false))
                      .ok());
    }
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, uint32_t{2}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::IP, QuantizeType::UNDEFINED)))
                    .ok());

    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created) << created.error().message();
    auto col = std::move(*created);
    const std::string pad_4k(4096 - 16, 'w');
    const std::string pad_16k(16384 - 16, 'j');
    for (int seg = 0; seg < kSegments; ++seg) {
      for (int base = 0; base < kRowsPerSeg; base += 1000) {
        std::vector<Doc> docs;
        docs.reserve(1000);
        for (int row = base; row < base + 1000; ++row) {
          const int key = seg * kRowsPerSeg + row;
          const float score =
              static_cast<float>(kTotalRows - (row * kSegments + seg));
          Doc doc;
          doc.set_pk(std::to_string(key));
          doc.set<std::string>("wide",
                               "w_" + std::to_string(key) + "_" + pad_4k);
          // First 256 interleaved rows (row < 128 per segment) are tiny; the
          // rest jump to 16 KiB each.
          if (row < 128) {
            doc.set<std::string>("jump", "tiny_" + std::to_string(key));
          } else {
            doc.set<std::string>("jump",
                                 "j_" + std::to_string(key) + "_" + pad_16k);
          }
          doc.set<std::string>("extra",
                               "e_" + std::to_string(key) + "_" + pad_4k);
          doc.set<std::vector<float>>("vec", {score, 0.0f});
          docs.push_back(std::move(doc));
        }
        auto ins = col->insert(docs);
        ASSERT_TRUE(ins) << ins.error().message();
      }
      ASSERT_TRUE(col->flush().ok());
    }
    ASSERT_TRUE(col->close().ok());
    col.reset();

    auto segments =
        open_persisted_segments(path, *schema, "parquet_scoped_test");
    ASSERT_EQ(segments.size(), static_cast<size_t>(kSegments));

    auto make_tasks = [&](int rows_per_seg) {
      const int total = kSegments * rows_per_seg;
      std::vector<TopKMergeNode::RecallTask> tasks;
      for (int seg = 0; seg < kSegments; ++seg) {
        std::vector<fts::FtsResult> hits;
        hits.reserve(rows_per_seg);
        for (int row = 0; row < rows_per_seg; ++row) {
          const float score =
              static_cast<float>(total - (row * kSegments + seg));
          hits.push_back(fts::FtsResult{static_cast<uint64_t>(row), score});
        }
        tasks.push_back(
            [hits = std::move(hits)]() -> Result<IndexResults::Ptr> {
              return std::static_pointer_cast<IndexResults>(
                  std::make_shared<FtsIndexResults>(hits));
            });
      }
      return tasks;
    };

    // 1a. Single 4 KiB wide column (6,000 rows ~= 24 MiB): Batch #1 stops
    // right at <= 16 MiB (no 41.8 MiB overshoot), and active Parquet pins
    // return to baseline immediately after ReadNext() while consumer pauses.
    {
      arrow::ProxyMemoryPool query_pool(arrow::default_memory_pool());
      auto qi = std::make_shared<QueryInfo>();
      qi->set_query_topn(kTotalRows);
      qi->add_select_item_schema_ptr("wide", schema->get_field("wide"));
      auto node_res = TopKMergeNode::Create(make_tasks(kRowsPerSeg), segments,
                                            qi, /*descending=*/true,
                                            /*pool=*/nullptr, &query_pool);
      ASSERT_TRUE(node_res) << node_res.error().message();
      auto reader = (*node_res)->make_reader();

      const int64_t pins_baseline =
          ParquetBufferPool::get_instance().active_pin_count();
      int64_t total = 0;
      size_t batches = 0;
      std::shared_ptr<arrow::RecordBatch> batch;
      for (;;) {
        ASSERT_TRUE(reader->ReadNext(&batch).ok());
        // Pins must already be released when ReadNext() returns (slow consumer
        // pausing here holds 0 ParquetBufferPool pins).
        EXPECT_EQ(ParquetBufferPool::get_instance().active_pin_count(),
                  pins_baseline);
        if (!batch) break;
        const size_t bytes = MeasureBatchBytes(*batch);
        EXPECT_LE(bytes, 16u * 1024u * 1024u)
            << "batch=" << batches << " rows=" << batch->num_rows();
        if (batches == 0) {
          // Real-width scan fills ~16 MiB on Batch #1 (not 256 rows, not 24
          // MiB).
          EXPECT_GT(bytes, 12u * 1024u * 1024u);
        }
        total += batch->num_rows();
        ++batches;
        // Pause as slow consumer and verify pins remain released.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        EXPECT_EQ(ParquetBufferPool::get_instance().active_pin_count(),
                  pins_baseline);
      }
      EXPECT_EQ(total, kTotalRows);
      EXPECT_EQ(batches, 2u);
      EXPECT_EQ(query_pool.bytes_allocated(), 0);
    }

    // 1b. Sudden width jump (rows 0..255 tiny, rows 256..5999 16 KiB) on real
    // buffered Parquet segments: exact Arrow offset accounting keeps EVERY
    // batch <= 16 MiB with zero overshoot and 0 pins held between calls.
    {
      arrow::ProxyMemoryPool query_pool(arrow::default_memory_pool());
      auto qi = std::make_shared<QueryInfo>();
      qi->set_query_topn(kTotalRows);
      qi->add_select_item_schema_ptr("jump", schema->get_field("jump"));
      auto node_res = TopKMergeNode::Create(make_tasks(kRowsPerSeg), segments,
                                            qi, /*descending=*/true,
                                            /*pool=*/nullptr, &query_pool);
      ASSERT_TRUE(node_res) << node_res.error().message();
      auto reader = (*node_res)->make_reader();

      const int64_t pins_baseline =
          ParquetBufferPool::get_instance().active_pin_count();
      int64_t total = 0;
      size_t batches = 0;
      std::shared_ptr<arrow::RecordBatch> batch;
      for (;;) {
        ASSERT_TRUE(reader->ReadNext(&batch).ok());
        EXPECT_EQ(ParquetBufferPool::get_instance().active_pin_count(),
                  pins_baseline);
        if (!batch) break;
        EXPECT_LE(MeasureBatchBytes(*batch), 16u * 1024u * 1024u);
        total += batch->num_rows();
        ++batches;
      }
      EXPECT_EQ(total, kTotalRows);
      EXPECT_GE(batches, 5u);
      EXPECT_EQ(query_pool.bytes_allocated(), 0);
    }

    // 1c. Oversized first row (> output_budget_bytes) AND multi-column first
    // row exceeding pin_budget_bytes (wide + jump + extra chunks together >>
    // pin_budget_bytes): column-by-column borrow/copy/release must make forward
    // progress, return exact values, and release all pins on every ReadNext().
    {
      arrow::ProxyMemoryPool query_pool(arrow::default_memory_pool());
      auto qi = std::make_shared<QueryInfo>();
      qi->set_query_topn(8);
      qi->add_select_item_schema_ptr("wide", schema->get_field("wide"));
      qi->add_select_item_schema_ptr("jump", schema->get_field("jump"));
      qi->add_select_item_schema_ptr("extra", schema->get_field("extra"));
      TopKMergeNode::MaterializeOptions tight_opts;
      tight_opts.output_budget_bytes = 2 * 1024;  // smaller than a single row
      tight_opts.pin_budget_bytes =
          1024 * 1024;  // smaller than 1 wide chunk (~12 MiB)
      auto node_res = TopKMergeNode::Create(
          make_tasks(4), segments, qi, /*descending=*/true, /*pool=*/nullptr,
          &query_pool, tight_opts);
      ASSERT_TRUE(node_res) << node_res.error().message();
      auto reader = (*node_res)->make_reader();

      const int64_t pins_baseline =
          ParquetBufferPool::get_instance().active_pin_count();
      int64_t total = 0;
      std::shared_ptr<arrow::RecordBatch> batch;
      for (;;) {
        ASSERT_TRUE(reader->ReadNext(&batch).ok());
        EXPECT_EQ(ParquetBufferPool::get_instance().active_pin_count(),
                  pins_baseline);
        if (!batch) break;
        EXPECT_EQ(batch->num_rows(), 1);
        const int expected_row = static_cast<int>(total / kSegments);
        const int expected_seg = static_cast<int>(total % kSegments);
        const int expected_key = expected_seg * kRowsPerSeg + expected_row;
        auto pk_arr = std::static_pointer_cast<arrow::StringArray>(
            batch->GetColumnByName(USER_ID));
        auto wide_arr = std::static_pointer_cast<arrow::StringArray>(
            batch->GetColumnByName("wide"));
        auto jump_arr = std::static_pointer_cast<arrow::StringArray>(
            batch->GetColumnByName("jump"));
        auto extra_arr = std::static_pointer_cast<arrow::StringArray>(
            batch->GetColumnByName("extra"));
        ASSERT_TRUE(pk_arr && wide_arr && jump_arr && extra_arr);
        EXPECT_EQ(pk_arr->GetString(0), std::to_string(expected_key));
        EXPECT_EQ(wide_arr->GetString(0),
                  "w_" + std::to_string(expected_key) + "_" + pad_4k);
        EXPECT_EQ(jump_arr->GetString(0),
                  "tiny_" + std::to_string(expected_key));
        EXPECT_EQ(extra_arr->GetString(0),
                  "e_" + std::to_string(expected_key) + "_" + pad_4k);
        ++total;
      }
      EXPECT_EQ(total, 8);
      EXPECT_EQ(query_pool.bytes_allocated(), 0);
    }

    segments.clear();
    FileHelper::RemoveDirectory(path);
  }

  // Case 2: Multi-file segment (DDL add_column creates a second Parquet file
  // per segment that also has row_group 0). Physical-store-keyed
  // ParquetChunkKey must read exact values from both files without colliding on
  // row_group 0.
  {
    const std::string path = "buffered_multifile_segment_test_collection";
    FileHelper::RemoveDirectory(path);
    constexpr int kSegments = 2;
    constexpr int kRowsPerSeg = 1000;

    auto schema = std::make_shared<CollectionSchema>("multifile_seg_test");
    schema->set_max_doc_count_per_segment(kRowsPerSeg);
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "base_val", DataType::INT64, false))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, uint32_t{2}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::IP, QuantizeType::UNDEFINED)))
                    .ok());
    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created) << created.error().message();
    auto col = std::move(*created);
    for (int seg = 0; seg < kSegments; ++seg) {
      std::vector<Doc> docs;
      docs.reserve(kRowsPerSeg);
      for (int row = 0; row < kRowsPerSeg; ++row) {
        const int key = seg * kRowsPerSeg + row;
        const float score = static_cast<float>(kSegments * kRowsPerSeg -
                                               (row * kSegments + seg));
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<int64_t>("base_val", key * 3);
        doc.set<std::vector<float>>("vec", {score, 0.0f});
        docs.push_back(std::move(doc));
      }
      auto ins = col->insert(docs);
      ASSERT_TRUE(ins) << ins.error().message();
      ASSERT_TRUE(col->flush().ok());
    }
    // Add a computed column in a separate Parquet file (also row_group 0) per
    // segment.
    auto added =
        std::make_shared<FieldSchema>("added_val", DataType::INT64, true);
    ASSERT_TRUE(col->add_column(added, "base_val + 100").ok());
    ASSERT_TRUE(col->close().ok());
    col.reset();

    auto opened = Collection::Open(path, CollectionOptions{true, false});
    ASSERT_TRUE(opened) << opened.error().message();
    col = std::move(*opened);

    SearchQuery query;
    query.target_.field_name_ = "vec";
    query.target_.set_vector(EncodeDense({1.0f, 0.0f}));
    query.topk_ = 20;
    query.include_vector_ = false;
    query.output_fields_ = std::vector<std::string>{"base_val", "added_val"};

    const int64_t pins_before =
        ParquetBufferPool::get_instance().active_pin_count();
    auto res = col->query(query);
    const int64_t pins_after =
        ParquetBufferPool::get_instance().active_pin_count();
    ASSERT_TRUE(res) << res.error().message();
    ASSERT_EQ(res->size(), 20u);
    EXPECT_EQ(pins_after, pins_before);
    for (int i = 0; i < 20; ++i) {
      const int expected_row = i / kSegments;
      const int expected_seg = i % kSegments;
      const int expected_key = expected_seg * kRowsPerSeg + expected_row;
      EXPECT_EQ((*res)[i]->pk(), std::to_string(expected_key));
      EXPECT_EQ((*res)[i]->get<int64_t>("base_val"),
                static_cast<int64_t>(expected_key) * 3);
      EXPECT_EQ((*res)[i]->get<int64_t>("added_val"),
                static_cast<int64_t>(expected_key) * 3 + 100);
    }

    ASSERT_TRUE(col->close().ok());
    col.reset();
    FileHelper::RemoveDirectory(path);
  }
}

}  // namespace
}  // namespace zvec::sqlengine
