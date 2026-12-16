// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <turbo/quantizer/quantizer.h>
#include <zvec/core/framework/index_provider.h>

namespace zvec::core {

// Optional internal interface for streamers whose providers decode postings
// before returning rows. A serial merge can prepare scratch for every source
// without keeping all providers (and their cloned entities) open at once.
class DecodingStreamer {
 public:
  using Workspace = turbo::Quantizer::QuantizeWorkspace;
  virtual ~DecodingStreamer() = default;
  virtual const turbo::Quantizer *provider_decoder() const = 0;
  virtual IndexProvider::Pointer create_provider_with_workspace(
      std::shared_ptr<Workspace> workspace) const = 0;
};

}  // namespace zvec::core
