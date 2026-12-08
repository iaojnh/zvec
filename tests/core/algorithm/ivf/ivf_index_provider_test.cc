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

#include "ivf_index_provider.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "ivf_test_segment_storage.h"

using namespace zvec::core;

namespace {

constexpr size_t kMappingChunkEntries = 4096;
constexpr size_t kVectorCount = kMappingChunkEntries + 17;
constexpr size_t kDimension = 2;

template <typename Value>
class TestSegment : public IndexStorage::Segment {
 public:
  explicit TestSegment(size_t count) : values_(count) {}

  size_t data_size() const override {
    return values_.size() * sizeof(Value);
  }
  uint32_t data_crc() const override {
    return 0;
  }
  size_t padding_size() const override {
    return 0;
  }
  size_t capacity() const override {
    return data_size();
  }
  size_t fetch(size_t offset, void *buffer, size_t length) const override {
    ++fetch_calls_;
    if (length > max_read_ || offset > data_size() ||
        length > data_size() - offset) {
      return 0;
    }
    if (offset == failed_offset_) {
      length = short_read_ && length != 0 ? length - 1 : 0;
    }
    if (length != 0) {
      ++read_calls_;
      read_bytes_ += length;
      std::memcpy(buffer,
                  reinterpret_cast<const uint8_t *>(values_.data()) + offset,
                  length);
    }
    return length;
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &block,
              size_t length) override {
    if (length > max_read_ || offset > data_size() ||
        length > data_size() - offset) {
      block.reset();
      return 0;
    }
    ++read_calls_;
    read_bytes_ += length;
    block.reset(reinterpret_cast<uint8_t *>(values_.data()) + offset);
    return length;
  }
  size_t write(size_t, const void *, size_t) override {
    return 0;
  }
  size_t resize(size_t) override {
    return 0;
  }
  void update_data_crc(uint32_t) override {}
  Pointer clone() override {
    return std::make_shared<TestSegment<Value>>(*this);
  }

  void fail_at(size_t offset, bool short_read) {
    failed_offset_ = offset;
    short_read_ = short_read;
  }
  void clear_failure() {
    failed_offset_ = std::numeric_limits<size_t>::max();
  }
  size_t fetch_calls() const {
    return fetch_calls_;
  }
  int read_error() const override {
    return read_error_;
  }
  void limit_read(size_t bytes, int error) {
    max_read_ = bytes;
    read_error_ = error;
  }
  size_t read_calls() const {
    return read_calls_;
  }
  size_t read_bytes() const {
    return read_bytes_;
  }
  std::vector<Value> &values() {
    return values_;
  }

 private:
  std::vector<Value> values_;
  size_t failed_offset_{std::numeric_limits<size_t>::max()};
  bool short_read_{false};
  mutable size_t fetch_calls_{0};
  mutable size_t read_calls_{0}, read_bytes_{0};
  size_t max_read_{SIZE_MAX};
  int read_error_{IndexError_ReadData};
};

struct MappingProvider {
  explicit MappingProvider(bool column_major = false,
                           size_t block_rows = kVectorCount,
                           bool keep_original = true,
                           size_t row_block = SIZE_MAX, size_t list_count = 1)
      : mapping(std::make_shared<TestSegment<uint32_t>>(kVectorCount)),
        entity(std::make_shared<IVFEntity>()) {
    // IVFEntity contains a header with a flexible array member, so MSVC
    // cannot use it as a base class. Load a real entity through its public
    // storage interface instead of subclassing it to populate its fields.
    auto storage = std::make_shared<test::TestSegmentStorage>();
    IndexMeta meta(IndexMeta::DataType::DT_FP32, kDimension);
    if (column_major) meta.set_major_order(IndexMeta::MO_COLUMN);
    std::string serialized_meta;
    meta.serialize(&serialized_meta);

    InvertedIndexHeader header{};
    header.index_meta_size = static_cast<uint32_t>(serialized_meta.size());
    header.header_size = sizeof(header) + header.index_meta_size;
    header.total_vector_count = kVectorCount;
    header.inverted_list_count = list_count;
    header.block_vector_count = block_rows;
    header.block_size = block_rows * meta.element_size();
    header.block_count = (kVectorCount + block_rows - 1) / block_rows;
    header.inverted_body_size = kVectorCount * meta.element_size();
    auto header_segment =
        std::make_shared<TestSegment<uint8_t>>(header.header_size);
    std::memcpy(header_segment->values().data(), &header, sizeof(header));
    std::memcpy(header_segment->values().data() + sizeof(header),
                serialized_meta.data(), serialized_meta.size());

    auto keys = std::make_shared<TestSegment<uint64_t>>(kVectorCount);
    features = std::make_shared<TestSegment<float>>(kVectorCount * kDimension);
    auto offsets = std::make_shared<TestSegment<uint8_t>>(
        kVectorCount * sizeof(InvertedVecLocation));
    for (size_t id = 0; id < kVectorCount; ++id) {
      keys->values()[id] = kVectorCount - id;
      const size_t first = id / block_rows * block_rows;
      const size_t lane = id - first;
      const bool column_block = column_major &&
                                kVectorCount - first >= block_rows &&
                                first / block_rows != row_block;
      for (size_t column = 0; column < kDimension; ++column) {
        const size_t at = column_block
                              ? first * kDimension + column * block_rows + lane
                              : id * kDimension + column;
        features->values()[at] = static_cast<float>(kVectorCount - id);
      }
      mapping->values()[id] = static_cast<uint32_t>(kVectorCount - id - 1);
      const InvertedVecLocation location(
          first * meta.element_size() +
              lane * (column_block ? sizeof(float) : meta.element_size()),
          column_block);
      std::memcpy(offsets->values().data() + id * sizeof(location), &location,
                  sizeof(location));
    }
    inverted_meta = std::make_shared<TestSegment<InvertedListMeta>>(list_count);
    size_t next = 0;
    for (size_t list = 0; list < list_count && next < kVectorCount; ++list) {
      auto &entry = inverted_meta->values()[list];
      const size_t remaining = kVectorCount - next;
      const size_t rows =
          list + 1 == list_count ? remaining : std::min(block_rows, remaining);
      entry.id_offset = static_cast<uint32_t>(next);
      entry.offset = next * meta.element_size();
      entry.vector_count = static_cast<uint32_t>(rows);
      entry.block_count = static_cast<uint32_t>(1 + (rows - 1) / block_rows);
      next += rows;
    }
    storage->segments = {{IVF_INVERTED_HEADER_SEG_ID, header_segment},
                         {IVF_INVERTED_BODY_SEG_ID, features},
                         {IVF_INVERTED_META_SEG_ID, inverted_meta},
                         {IVF_KEYS_SEG_ID, keys},
                         {IVF_OFFSETS_SEG_ID, offsets},
                         {IVF_MAPPING_SEG_ID, mapping},
                         {IVF_FEATURES_SEG_ID, features}};

    if (column_major || !keep_original) {
      storage->segments.erase(IVF_FEATURES_SEG_ID);
    }
    load_status = entity->load(storage);
    if (load_status == 0) {
      provider = std::make_shared<IVFIndexProvider>(entity->meta(), entity,
                                                    "MappingProviderTest");
    }
  }

  int load_status{IndexError_Runtime};
  std::shared_ptr<TestSegment<uint32_t>> mapping;
  std::shared_ptr<TestSegment<float>> features;
  std::shared_ptr<TestSegment<InvertedListMeta>> inverted_meta;
  IVFEntity::Pointer entity;
  IndexProvider::Pointer provider;
};

}  // namespace

TEST(IVFIndexProviderTest, MappingFetchFailuresAreStickyAndNotNormalEof) {
  for (size_t failed_rank : {size_t{0}, kMappingChunkEntries}) {
    for (bool short_read : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "failed_rank=" << failed_rank
                                        << " short_read=" << short_read);
      MappingProvider fixture;
      ASSERT_EQ(fixture.load_status, 0);
      fixture.mapping->fail_at(failed_rank * sizeof(uint32_t), short_read);
      auto iter = fixture.provider->create_iterator();
      ASSERT_NE(iter, nullptr);
      for (size_t rank = 0; rank < failed_rank; ++rank) {
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(iter->key(), rank + 1);
        ASSERT_NE(iter->data(), nullptr);
        iter->next();
      }
      EXPECT_FALSE(iter->is_valid());
      EXPECT_EQ(iter->status(), IndexError_ReadData);
      const size_t failed_fetch_calls = fixture.mapping->fetch_calls();

      // A consumer must reject even a complete first chunk instead of
      // accepting a truncated provider when the next chunk cannot be read.
      EXPECT_EQ(convert_holder_to_provider(fixture.provider), nullptr);
      fixture.mapping->clear_failure();
      const size_t fetch_calls_after_conversion =
          fixture.mapping->fetch_calls();
      EXPECT_GE(fetch_calls_after_conversion, failed_fetch_calls);
      for (size_t retry = 0; retry < 3; ++retry) {
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(iter->status(), IndexError_ReadData);
        EXPECT_EQ(iter->key(), kInvalidKey);
        EXPECT_EQ(iter->data(), nullptr);
        iter->next();
      }
      EXPECT_EQ(fixture.mapping->fetch_calls(), fetch_calls_after_conversion);

      // The error belongs to the failed iterator, not to later traversals.
      auto fresh = fixture.provider->create_iterator();
      ASSERT_NE(fresh, nullptr);
      EXPECT_TRUE(fresh->is_valid());
      EXPECT_EQ(fresh->status(), 0);
    }
  }
}

TEST(IVFIndexProviderTest,
     SortedIterationOwnsMappingChunksAndEndsWithoutError) {
  MappingProvider fixture;
  ASSERT_EQ(fixture.load_status, 0);
  auto iter = fixture.provider->create_iterator();
  ASSERT_NE(iter, nullptr);
  ASSERT_TRUE(iter->is_valid());
  ASSERT_EQ(fixture.mapping->fetch_calls(), 1U);

  // Reusing storage-owned memory after fetch must not overwrite the chunk
  // already copied into the iterator. Leave the next chunk valid to exercise
  // the transition across the 4096-entry boundary as well.
  std::fill_n(fixture.mapping->values().begin(), kMappingChunkEntries,
              std::numeric_limits<uint32_t>::max());
  for (size_t rank = 0; rank < kVectorCount; ++rank) {
    ASSERT_TRUE(iter->is_valid()) << rank;
    EXPECT_EQ(iter->status(), 0);
    EXPECT_EQ(iter->key(), rank + 1);
    const auto *data = static_cast<const float *>(iter->data());
    ASSERT_NE(data, nullptr);
    for (size_t column = 0; column < kDimension; ++column) {
      EXPECT_FLOAT_EQ(data[column], static_cast<float>(rank + 1));
    }
    iter->next();
  }
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(iter->status(), 0);
  EXPECT_EQ(fixture.mapping->fetch_calls(), 2U);
}

TEST(IVFIndexProviderTest, InvalidMappingIdsHaveStickyFormatError) {
  for (size_t corrupt_rank : {size_t{0}, kMappingChunkEntries}) {
    SCOPED_TRACE(corrupt_rank);
    MappingProvider fixture;
    ASSERT_EQ(fixture.load_status, 0);
    fixture.mapping->values()[corrupt_rank] = kVectorCount;
    auto iter = fixture.provider->create_iterator();
    ASSERT_NE(iter, nullptr);
    for (size_t rank = 0; rank < corrupt_rank; ++rank) {
      ASSERT_TRUE(iter->is_valid());
      EXPECT_EQ(iter->key(), rank + 1);
      iter->next();
    }
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(iter->status(), IndexError_InvalidFormat);
    EXPECT_EQ(convert_holder_to_provider(fixture.provider), nullptr);

    fixture.mapping->values()[corrupt_rank] =
        static_cast<uint32_t>(kVectorCount - corrupt_rank - 1);
    const size_t fetch_calls = fixture.mapping->fetch_calls();
    iter->next();
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(iter->status(), IndexError_InvalidFormat);
    EXPECT_EQ(iter->key(), kInvalidKey);
    EXPECT_EQ(iter->data(), nullptr);
    EXPECT_EQ(fixture.mapping->fetch_calls(), fetch_calls);

    auto fresh = fixture.provider->create_iterator();
    ASSERT_NE(fresh, nullptr);
    EXPECT_TRUE(fresh->is_valid());
    EXPECT_EQ(fresh->status(), 0);
  }
}

TEST(IVFIndexProviderTest, ColumnMajorReadsDoNotOverwriteIteratorData) {
  MappingProvider fixture(true);
  ASSERT_EQ(0, fixture.load_status);
  auto first = fixture.provider->create_iterator();
  auto second = fixture.provider->create_iterator();
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  const auto *data = static_cast<const float *>(first->data());
  ASSERT_NE(nullptr, data);
  second->next();
  ASSERT_NE(nullptr, second->data());
  const auto *random =
      static_cast<const float *>(fixture.provider->get_vector(3));
  ASSERT_NE(nullptr, random);
  EXPECT_FLOAT_EQ(3.0f, random[0]);
  for (size_t column = 0; column < kDimension; ++column) {
    EXPECT_FLOAT_EQ(1.0f, data[column]);
  }
  EXPECT_EQ(data, first->data());
}

TEST(IVFIndexProviderTest,
     BatchOrdinalsGroupColumnLanesAndKeepSparseRowsSmall) {
  for (auto layout : {0, 1, 2}) {
    // 0 has retained originals, 1 has row postings, 2 has column postings.
    MappingProvider fixture(layout == 2, 32, layout == 0);
    ASSERT_EQ(0, fixture.load_status);
    auto *access = dynamic_cast<OrdinalAccessHolder *>(fixture.provider.get());
    ASSERT_NE(nullptr, access);
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, access->create_ordinal_reader(&reader));
    auto *batch =
        dynamic_cast<OrdinalAccessHolder::BatchReader *>(reader.get());
    ASSERT_NE(nullptr, batch);
    constexpr uint32_t n = kVectorCount;
    const uint32_t ranks[] = {n - 30, n - 2, n - 30};
    uint64_t keys[3];
    float rows[3][kDimension];
    const size_t old_calls = fixture.features->read_calls();
    const size_t old_bytes = fixture.features->read_bytes();
    ASSERT_EQ(0, batch->read_batch(3, ranks, keys, rows, sizeof(rows[0])));
    EXPECT_EQ(layout == 2 ? 1u : 2u,
              fixture.features->read_calls() - old_calls);
    EXPECT_EQ((layout == 2 ? 32u : 2u) * sizeof(rows[0]),
              fixture.features->read_bytes() - old_bytes);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(ranks[i] + 1, keys[i]);
      for (float v : rows[i]) EXPECT_FLOAT_EQ(ranks[i] + 1, v);
    }

    float without_keys[3][kDimension];
    ASSERT_EQ(0, batch->read_batch(3, ranks, nullptr, without_keys,
                                   sizeof(without_keys[0])));
    EXPECT_EQ(0, std::memcmp(rows, without_keys, sizeof(rows)));

    // The first ranks map to the row-major tail. Cross the mapping/batch
    // boundary and read older ranks again after reset.
    std::vector<uint32_t> ordinals(527);
    std::iota(ordinals.begin(), ordinals.end(), 0u);
    std::vector<uint64_t> batch_keys(ordinals.size());
    std::vector<float> batch_rows(ordinals.size() * kDimension);
    reader->reset();
    ASSERT_EQ(0, batch->read_batch(ordinals.size(), ordinals.data(),
                                   batch_keys.data(), batch_rows.data(),
                                   sizeof(rows[0])));
    for (size_t i = 0; i < ordinals.size(); ++i) {
      EXPECT_EQ(i + 1, batch_keys[i]);
      for (size_t d = 0; d < kDimension; ++d)
        EXPECT_FLOAT_EQ(i + 1, batch_rows[i * kDimension + d]);
    }
    const void *row = nullptr;
    ASSERT_EQ(0, reader->read(7, keys, &row));
    EXPECT_EQ(8u, keys[0]);
    ASSERT_NE(nullptr, row);
    EXPECT_FLOAT_EQ(8, static_cast<const float *>(row)[0]);
    EXPECT_EQ(IndexError_OutOfRange, reader->read(n, keys, &row));
    EXPECT_EQ(nullptr, row);
  }
}

TEST(IVFIndexProviderTest, BatchOrdinalsPropagateMappingReadErrors) {
  MappingProvider fixture;
  auto *access = dynamic_cast<OrdinalAccessHolder *>(fixture.provider.get());
  ASSERT_NE(nullptr, access);
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, access->create_ordinal_reader(&reader));
  auto *batch = dynamic_cast<OrdinalAccessHolder::BatchReader *>(reader.get());
  ASSERT_NE(nullptr, batch);
  uint32_t rank = 1;
  uint64_t key;
  float row[kDimension];
  fixture.mapping->fail_at(0, true);
  EXPECT_EQ(IndexError_ReadData,
            batch->read_batch(1, &rank, &key, row, sizeof(row)));
  fixture.mapping->clear_failure();
  fixture.mapping->values()[rank] = kVectorCount;
  EXPECT_EQ(IndexError_InvalidFormat,
            batch->read_batch(1, &rank, &key, row, sizeof(row)));
}

TEST(IVFIndexProviderTest, ScalarFallbackReusesModeUntilBatchReadsRecover) {
  constexpr size_t list_count = 128;
  MappingProvider fixture(true, 32, false, SIZE_MAX, list_count);
  ASSERT_EQ(0, fixture.load_status);
  auto *access = dynamic_cast<OrdinalAccessHolder *>(fixture.provider.get());
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, access->create_ordinal_reader(&reader));
  auto *batch = dynamic_cast<OrdinalAccessHolder::BatchReader *>(reader.get());
  ASSERT_NE(nullptr, batch);
  fixture.features->limit_read(sizeof(float), IndexError_NoMemory);
  const uint32_t rank = kVectorCount - 2;
  uint64_t key;
  float output[kDimension];
  const size_t initial_reads = fixture.inverted_meta->fetch_calls();
  EXPECT_EQ(IndexError_NoMemory,
            batch->read_batch(1, &rank, &key, output, sizeof(output)));
  const void *row = nullptr;
  for (uint32_t i = 0; i < 16; ++i) {
    ASSERT_EQ(0, reader->read(rank - i, &key, &row));
    ASSERT_NE(nullptr, row);
    EXPECT_EQ(rank - i + 1, key);
    for (size_t d = 0; d < kDimension; ++d)
      EXPECT_FLOAT_EQ(key, static_cast<const float *>(row)[d]);
  }
  EXPECT_EQ(list_count, fixture.inverted_meta->fetch_calls() - initial_reads);

  // Rank maps to lane 1 in the first block. Its first component fails.
  fixture.features->limit_read(sizeof(float), IndexError_ReadData);
  fixture.features->fail_at(sizeof(float), false);
  EXPECT_EQ(IndexError_ReadData, reader->read(rank, &key, &row));
  EXPECT_EQ(nullptr, row);
  fixture.features->clear_failure();
  reader->reset();
  ASSERT_EQ(0, reader->read(rank, &key, &row));
  EXPECT_EQ(list_count, fixture.inverted_meta->fetch_calls() - initial_reads);

  fixture.features->limit_read(SIZE_MAX, IndexError_ReadData);
  ASSERT_EQ(0, batch->read_batch(1, &rank, &key, output, sizeof(output)));
  EXPECT_EQ(2 * list_count,
            fixture.inverted_meta->fetch_calls() - initial_reads);
  const size_t mapping_reads = fixture.mapping->fetch_calls();
  ASSERT_EQ(0, reader->read(rank - 1, &key, &row));
  EXPECT_EQ(rank, key);
  EXPECT_EQ(mapping_reads, fixture.mapping->fetch_calls());
}

TEST(IVFIndexProviderTest, AlternatingReadersReuseEachSourceListDirectory) {
  constexpr size_t list_count = 128;
  constexpr float second_source_offset = 10000;
  MappingProvider sources[] = {
      MappingProvider(true, 32, false, SIZE_MAX, list_count),
      MappingProvider(true, 32, false, SIZE_MAX, list_count)};
  size_t initial_reads[2];
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_EQ(0, sources[i].load_status);
    initial_reads[i] = sources[i].inverted_meta->fetch_calls();
  }
  for (float &v : sources[1].features->values()) v += second_source_offset;
  OrdinalAccessHolder::ReaderState::Pointer states[2];
  for (uint32_t i = 0; i < 256; ++i) {
    const size_t index = i % 2;
    // Model the reader/provider recreation at every source switch in dump.
    auto &source = sources[index];
    IVFIndexProvider provider(source.entity->meta(), source.entity, "test");
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(
        0, provider.create_ordinal_reader_with_state(&reader, &states[index]));
    auto *batch =
        dynamic_cast<OrdinalAccessHolder::BatchReader *>(reader.get());
    ASSERT_NE(nullptr, batch);
    const uint32_t rank = i / 2 * 32;
    uint64_t key;
    float row[kDimension];
    ASSERT_EQ(0, batch->read_batch(1, &rank, &key, row, sizeof(row)));
    ASSERT_EQ(rank + 1, key);
    for (float v : row) {
      EXPECT_FLOAT_EQ(key + (index ? second_source_offset : 0), v);
    }
  }
  for (size_t i = 0; i < 2; ++i)
    EXPECT_EQ(list_count,
              sources[i].inverted_meta->fetch_calls() - initial_reads[i]);
}

TEST(IVFIndexProviderTest, ScalarReadStopsRetryingRejectedListDirectory) {
  constexpr size_t failed_list = 62;
  MappingProvider fixture(true, 32, false, SIZE_MAX, 128);
  ASSERT_EQ(0, fixture.load_status);
  OrdinalAccessHolder::ReaderState::Pointer state;
  fixture.inverted_meta->limit_read(SIZE_MAX, IndexError_NoMemory);
  fixture.inverted_meta->fail_at(failed_list * sizeof(InvertedListMeta), false);
  const size_t initial_reads = fixture.inverted_meta->fetch_calls();

  for (uint32_t rank = 8; rank < 24; ++rank) {
    IVFIndexProvider provider(fixture.entity->meta(), fixture.entity, "test");
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, provider.create_ordinal_reader_with_state(&reader, &state));
    uint64_t key;
    const void *row = nullptr;
    float output[kDimension];
    auto *batch =
        dynamic_cast<OrdinalAccessHolder::BatchReader *>(reader.get());
    ASSERT_NE(nullptr, batch);
    ASSERT_EQ(IndexError_NoMemory,
              batch->read_batch(1, &rank, &key, output, sizeof(output)));
    ASSERT_EQ(0, reader->read(rank, &key, &row));
    ASSERT_NE(nullptr, row);
    EXPECT_EQ(rank + 1, key);
    for (size_t d = 0; d < kDimension; ++d)
      EXPECT_FLOAT_EQ(key, static_cast<const float *>(row)[d]);
  }
  EXPECT_EQ(failed_list + 1,
            fixture.inverted_meta->fetch_calls() - initial_reads);
}

TEST(IVFIndexProviderTest, CoalescesOnlyAdjacentFullColumnPostings) {
  const uint32_t tail = kVectorCount - kVectorCount % 32;
  for (bool middle_row_block : {false, true}) {
    // Exercise mixed persisted location flags as well as a row-major tail.
    MappingProvider fixture(true, 32, false,
                            middle_row_block ? tail / 32 - 1 : SIZE_MAX);
    ASSERT_EQ(0, fixture.load_status);
    auto *access = dynamic_cast<OrdinalAccessHolder *>(fixture.provider.get());
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, access->create_ordinal_reader(&reader));
    auto *batch =
        dynamic_cast<OrdinalAccessHolder::BatchReader *>(reader.get());
    const uint32_t ids[] = {tail + 7, tail - 29, tail - 63, tail - 29,
                            tail - 46};
    uint32_t ranks[5];
    for (size_t i = 0; i < 5; ++i) ranks[i] = kVectorCount - 1 - ids[i];
    float rows[5][kDimension];
    uint64_t keys[5];
    const size_t before_calls = fixture.features->read_calls();
    const size_t before_bytes = fixture.features->read_bytes();
    ASSERT_EQ(0, batch->read_batch(5, ranks, keys, rows, sizeof(rows[0])));
    // All-column case reads two full blocks in one call, then one tail row.
    // With a stored row block between them three distinct reads are needed.
    EXPECT_EQ(middle_row_block ? 3u : 2u,
              fixture.features->read_calls() - before_calls);
    EXPECT_EQ((middle_row_block ? 34u : 65u) * sizeof(rows[0]),
              fixture.features->read_bytes() - before_bytes);
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(ranks[i] + 1, keys[i]);
      for (float value : rows[i]) EXPECT_FLOAT_EQ(keys[i], value);
    }
  }
}
