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

#pragma once

#if !defined(_WIN32)
#include <sys/resource.h>
#include <array>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/io/file.h>

namespace zvec::test_util {

template <size_t Count, typename Func>
void WithSpareFileDescriptors(Func run) {
  static_assert(Count > 0);
  struct rlimit saved_limit {};
  ASSERT_EQ(0, getrlimit(RLIMIT_NOFILE, &saved_limit));
  const auto restore_limit = ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, setrlimit(RLIMIT_NOFILE, &saved_limit)); });

  // Reserve the lowest unused descriptors to locate the soft limit.
  std::array<ailego::File, Count> reservations;
  for (auto &file : reservations) {
    ASSERT_TRUE(file.open("/dev/null", true));
  }
  const struct rlimit limit {
    static_cast<rlim_t>(reservations.back().native_handle()) + 1,
        saved_limit.rlim_max
  };
  ASSERT_EQ(0, setrlimit(RLIMIT_NOFILE, &limit));
  for (auto &file : reservations) {
    file.close();
  }
  run();
}

}  // namespace zvec::test_util
#endif
