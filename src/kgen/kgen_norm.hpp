// Kernel generator: RMSNorm and the fused a/b Q4 projections used by Qwen4.
// Pure C++ (no Metal types).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// RowNormRt (mometal_abi.h NormParams layout). Needs prelude() before it.
std::string norm_helpers();

// RMSNorm with BF16 weights over rows of D, one threadgroup of TG threads per row; out is "f32", "f16" or "dual"
// (FP32 to buffer 2 and FP16 to buffer 4).
std::string rmsnorm_rows(const std::string& name, uint32_t D, uint32_t TG, const std::string& out);

// The fused a/b projections (two Q4 g64 matrices of N outputs sharing X of K columns), 1..8 rows and 16-row blocks.
std::string ab_proj8(const std::string& name, uint32_t N, uint32_t K);
std::string ab_proj16(const std::string& name, uint32_t N, uint32_t K);

}  // namespace kgen
