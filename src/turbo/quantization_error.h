// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <exception>
#include <new>
#include <zvec/core/framework/index_error.h>

namespace zvec::turbo {

// Carries an I/O status through legacy quantizer APIs that return void.
class QuantizationError final : public std::exception {
 public:
  explicit QuantizationError(int status) noexcept : status_(status) {}

  int status() const noexcept {
    return status_;
  }

  const char *what() const noexcept override {
    return "Quantization failed";
  }

 private:
  int status_;
};

inline void CheckQuantizationStatus(int status) {
  if (status == core::IndexError_NoMemory) throw std::bad_alloc();
  if (status != 0) throw QuantizationError(status);
}

}  // namespace zvec::turbo
