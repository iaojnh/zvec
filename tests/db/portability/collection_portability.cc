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
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <zvec/db/collection.h>
#include <zvec/db/index_params.h>
#include <zvec/db/schema.h>

namespace {
using namespace zvec;

constexpr int kCount = 1024;
constexpr int kDim = 128;
constexpr int kTopK = 10;
enum class State { Original, Changed, Returned };

// Flush before each operation so a crash still identifies the failing step.
void Step(const char *name) {
  std::cout << "ZVEC_STEP " << name << std::endl;
}

void Environment() {
  using ailego::internal::CpuFeatures;
  std::cout << "ZVEC_CPU";
  if (CpuFeatures::SSE2()) std::cout << " SSE2";
  if (CpuFeatures::AVX2()) std::cout << " AVX2";
  if (CpuFeatures::AVX512F()) std::cout << " AVX512F";
  if (CpuFeatures::NEON()) std::cout << " NEON";
  std::cout << "\nZVEC_COMPILER ";
#if defined(__clang__)
  std::cout << "Clang " << __clang_version__;
#elif defined(_MSC_VER)
  std::cout << "MSVC " << _MSC_FULL_VER;
#else
  std::cout << "GCC " << __VERSION__;
#endif
  std::cout << std::endl;
}

void Check(bool ok, const std::string &message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

void Check(const Status &status) {
  Check(status.ok(), status.message());
}

template <typename T>
T Take(Result<T> result) {
  if (!result) {
    throw std::runtime_error(result.error().message());
  }
  return std::move(result).value();
}

void CheckWrites(Result<WriteResults> result, size_t count) {
  auto rows = Take(std::move(result));
  Check(rows.size() == count, "Wrong number of write results");
  for (const auto &row : rows) {
    Check(row);
  }
}

CollectionSchema Schema(bool hnsw) {
  CollectionSchema schema("portable");
  Check(schema.add_field(
      std::make_shared<FieldSchema>("category", DataType::INT32, false)));
  IndexParams::Ptr index;
  if (hnsw) {
    index = std::make_shared<HnswIndexParams>(MetricType::L2, 16, 200);
  } else {
    index = std::make_shared<FlatIndexParams>(MetricType::L2);
  }
  Check(schema.add_field(std::make_shared<FieldSchema>(
      "embedding", DataType::VECTOR_FP32, kDim, false, index)));
  return schema;
}

std::string Key(int id) {
  return "pk_" + std::to_string(id);
}

// The largest squared L2 sum is 128 * 127^2 / 128^2. Every partial
// sum is exactly representable in FP32, independent of SIMD reduction order.
std::vector<float> Vector(int seed) {
  uint32_t x = seed + 1;
  std::vector<float> v(kDim);
  for (float &f : v) {
    x = 1664525u * x + 1013904223u;
    f = (static_cast<int>(x >> 25) - 64) / 128.0f;
  }
  return v;
}

Doc Row(int id, int seed) {
  Doc doc;
  doc.set_pk(Key(id));
  doc.set<int32_t>("category", seed % 4);
  doc.set<std::vector<float>>("embedding", Vector(seed));
  return doc;
}

int Seed(int id, State state) {
  return id == 1 && state != State::Original ? kCount + 2 : id;
}

int CheckSearch(Collection &c, const std::vector<int> &ids, State state,
                int probe, bool filtered, bool hnsw) {
  auto v = Vector(probe);
  SearchQuery query;
  query.target_.field_name_ = "embedding";
  query.target_.set_vector(std::string(reinterpret_cast<const char *>(v.data()),
                                       v.size() * sizeof(float)));
  query.topk_ = kTopK;
  if (hnsw) {
    query.target_.query_params_ = std::make_shared<HnswQueryParams>(200);
  }
  if (filtered) {
    query.filter_ = "category = 2";
  }

  std::vector<std::pair<double, int>> expected;
  for (int id : ids) {
    int seed = Seed(id, state);
    if (filtered && seed % 4 != 2) {
      continue;
    }
    auto candidate = Vector(seed);
    double score = 0;
    for (int j = 0; j < kDim; ++j) {
      double delta = static_cast<double>(candidate[j]) - v[j];
      score += delta * delta;
    }
    expected.emplace_back(score, id);
  }
  std::sort(expected.begin(), expected.end());
  auto hits = Take(c.query(query));
  Check(hits.size() == kTopK, "Unexpected hit count");
  int correct = 0;
  for (int i = 0; i < kTopK; ++i) {
    Check(expected[i].first < expected[i + 1].first,
          "Ambiguous fixture ranking");
    const auto &hit = hits[i];
    Check(hit != nullptr, "Missing search hit");
    auto match = std::find_if(
        expected.begin(), expected.end(),
        [&hit](const auto &item) { return Key(item.second) == hit->pk(); });
    Check(match != expected.end() && hit->score() == match->first &&
              (hnsw || match == expected.begin() + i),
          "Wrong hit or score for probe " + Key(probe) + " filter [" +
              query.filter_ + "] at rank " + std::to_string(i + 1) + ", got " +
              hit->pk());
    Check(i == 0 || hits[i - 1]->score() <= hit->score(), "Unsorted hits");
    for (int j = 0; j < i; ++j) {
      Check(hits[j]->pk() != hit->pk(), "Duplicate hit " + hit->pk());
    }
    if (match < expected.begin() + kTopK) ++correct;
  }
  return correct;
}

void Verify(Collection &c, State state, bool hnsw) {
  Step("schema");
  Check(Take(c.schema()) == Schema(hnsw), "Schema mismatch");
  Check(Take(c.options()).enable_mmap_, "Wrong storage mode");
  Step("fetch");
  std::vector<std::string> keys;
  for (int i = 0; i <= kCount + 1; ++i) {
    keys.push_back(Key(i));
  }
  auto rows = Take(c.fetch(keys));
  std::vector<int> ids;
  for (int i = 0; i <= kCount + 1; ++i) {
    const auto &doc = rows.at(keys[i]);
    const bool present =
        state == State::Original
            ? i < kCount
            : i != 2 && (i <= kCount || state == State::Returned);
    Check(static_cast<bool>(doc) == present, "Wrong visibility for " + keys[i]);
    if (present) {
      ids.push_back(i);
      int seed = Seed(i, state);
      Check(doc->pk() == keys[i] && doc->get<int32_t>("category") == seed % 4 &&
                doc->get<std::vector<float>>("embedding") == Vector(seed),
            "Wrong data for " + keys[i]);
    }
  }
  auto stats = Take(c.stats());
  Check(stats.doc_count == ids.size(), "Wrong live row count");
  std::cout << "ZVEC_ROWS " << ids.size() << " "
            << stats.index_completeness.at("embedding") << '\n';
  for (bool filtered : {false, true}) {
    Step(filtered ? "filtered-query" : "query");
    int correct = 0;
    int total = 0;
    for (int probe : {1, 2, 531, kCount, kCount + 1, kCount + 2}) {
      correct += CheckSearch(c, ids, state, probe, filtered, hnsw);
      total += kTopK;
    }
    std::cout << "ZVEC_RECALL " << correct << " " << total << std::endl;
    Check(correct * 100 >= 95 * total, "Recall@10 below 95%");
  }
}

void Run(const std::string &mode, const std::string &path, bool hnsw) {
  if (mode == "create" || mode == "create-optimized") {
    Step("create");
    auto c = Take(Collection::CreateAndOpen(path, Schema(hnsw), {false, true}));
    Step("insert");
    std::vector<Doc> docs;
    for (int i = 0; i < kCount; ++i) {
      docs.push_back(Row(i, i));
    }
    CheckWrites(c->insert(docs), kCount);
    Step("flush");
    Check(c->flush());
    if (mode == "create-optimized") {
      Step("optimize");
      Check(c->optimize());
      Check(Take(c->stats()).index_completeness.at("embedding") == 1.0f,
            "Incomplete optimized index");
    }
    Step("close");
    Check(c->close());
    return;
  }

  const bool mutate = mode == "mutate";
  const bool append = mode == "append";
  Check(mutate || append || mode == "check" || mode == "check-changed" ||
            mode == "check-returned",
        "Unknown mode " + mode);
  Step("open");
  auto c = Take(Collection::Open(path, {!mutate && !append, true}));
  if (mutate || mode == "check") {
    Verify(*c, State::Original, hnsw);
  } else if (append || mode == "check-changed") {
    Verify(*c, State::Changed, hnsw);
  } else {
    Verify(*c, State::Returned, hnsw);
  }
  if (mutate) {
    std::vector<Doc> added{Row(kCount, kCount)};
    std::vector<Doc> updated{Row(1, kCount + 2)};
    Step("insert");
    CheckWrites(c->insert(added), 1);
    Step("update");
    CheckWrites(c->update(updated), 1);
    Step("delete");
    CheckWrites(c->delete_({Key(2)}), 1);
    Step("flush");
    Check(c->flush());
  } else if (append) {
    Step("append");
    std::vector<Doc> added{Row(kCount + 1, kCount + 1)};
    CheckWrites(c->insert(added), 1);
    Step("flush");
    Check(c->flush());
  }
  Step("close");
  Check(c->close());
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "Usage: collection_portability <mode> <path> [flat|hnsw]\n";
    return 2;
  }
  try {
    const std::string index = argc == 4 ? argv[3] : "flat";
    Check(index == "flat" || index == "hnsw", "Unknown index " + index);
    Environment();
    Run(argv[1], argv[2], index == "hnsw");
    std::cout << "PASS " << argv[1] << " " << argv[2] << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << argv[1] << " " << argv[2] << " " << error.what()
              << '\n';
    return 1;
  }
}
