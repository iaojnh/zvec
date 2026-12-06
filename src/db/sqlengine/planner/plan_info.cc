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

#include "plan_info.h"
#include <arrow/api.h>
#include <zvec/ailego/pattern/expected.hpp>
#include "db/common/managed_arrow.h"
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::sqlengine {

Result<std::unique_ptr<arrow::RecordBatchReader>>
PlanInfo::execute_to_reader() try {
  auto make_reader =
      [&]() -> arrow::Result<std::unique_ptr<arrow::RecordBatchReader>> {
    if (!managed_) return arrow::acero::DeclarationToReader(plan_);
    arrow::acero::QueryOptions options;
    options.memory_pool = detail::GetParquetQueryMemoryPool().get();
    if (reads_segment_plans_) {
      // The merge source reads child plans synchronously. Run the merge on the
      // consumer thread so child work does not block on the same pool.
      options.use_threads = false;
    }
    return arrow::acero::DeclarationToReader(plan_, options);
  };
  auto reader = make_reader();
  if (!reader.ok()) {
    return tl::make_unexpected(detail::ArrowQueryError(reader.status()));
  }
  return std::move(*reader);
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                    "Query reader allocation refused"));
}

}  // namespace zvec::sqlengine
