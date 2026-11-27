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

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "token_filter.h"
#include "tokenizer.h"
#include "../fts_types.h"

namespace zvec::fts {

/*! Tokenizer pipeline: contains one tokenizer and a set of token filters
 *  Execution order: tokenizer → filter[0] → filter[1] → ...
 */
class TokenizerPipeline {
 public:
  TokenizerPipeline(TokenizerPtr tokenizer, std::vector<TokenFilterPtr> filters)
      : tokenizer_(std::move(tokenizer)), filters_(std::move(filters)) {}

  /*! Tokenize text and apply all filters
   */
  std::vector<Token> process(const std::string &text) const;

 private:
  TokenizerPtr tokenizer_;
  std::vector<TokenFilterPtr> filters_;
};

using TokenizerPipelinePtr = std::shared_ptr<TokenizerPipeline>;
// Copies share one initialization. Cache success, so a temporary budget
// refusal can be retried through the same indexer and configuration.
class PreparedTokenizerPipeline {
 public:
  PreparedTokenizerPipeline() = default;
  explicit PreparedTokenizerPipeline(TokenizerPipelinePtr pipeline,
                                     std::function<Status()> initialize = {})
      : state_(std::make_shared<State>(std::move(pipeline),
                                       std::move(initialize))) {}

  bool valid() const {
    return static_cast<bool>(state_);
  }

  bool ready() const {
    return state_ && state_->ready.load(std::memory_order_acquire);
  }

  Result<TokenizerPipelinePtr> get() const;

 private:
  struct State {
    State(TokenizerPipelinePtr value, std::function<Status()> load)
        : pipeline(std::move(value)),
          initialize(std::move(load)),
          ready(!initialize) {}

    TokenizerPipelinePtr pipeline;
    std::function<Status()> initialize;
    std::mutex mutex;
    std::atomic<bool> ready;
  };
  std::shared_ptr<State> state_;
};

/*! Tokenizer factory
 *  Create TokenizerPipeline based on FtsIndexParams configuration.
 */
class TokenizerFactory {
 public:
  /*! Create tokenizer pipeline from FtsIndexParams.
   *  \param params  FTS index parameters containing tokenizer_name, filters,
   *                 and extra_params (JSON string for tokenizer-specific
   *                 configuration). The stemmer filter reads stemmer_lang from
   *                 extra_params and uses Snowball English by default.
   *  \return        Tokenizer pipeline, or a detailed error status.
   */
  static Result<TokenizerPipelinePtr> create(const FtsIndexParams &params);
  static Status validate(const FtsIndexParams &params);

  // Validate the configuration and bind external resources now. The embedded
  // Jieba dictionary can wait until a caller actually needs the pipeline.
  static Result<PreparedTokenizerPipeline> prepare(
      const FtsIndexParams &params);

 private:
  static Status create_tokenizer(const std::string &tokenizer_name,
                                 const ailego::JsonObject &extra_json,
                                 TokenizerPtr *tokenizer);
  static Result<std::vector<TokenFilterPtr>> create_filters(
      const FtsIndexParams &params, const ailego::JsonObject &extras);
  static TokenFilterPtr create_filter(const std::string &filter_name);
};

}  // namespace zvec::fts
