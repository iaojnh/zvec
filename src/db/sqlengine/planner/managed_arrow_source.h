// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arrow/acero/exec_plan.h>

namespace zvec::detail {

// Deliver each managed source batch before requesting the next one.
arrow::Status BindManagedArrowSources(arrow::acero::Declaration &declaration);

}  // namespace zvec::detail
