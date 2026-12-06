// Kernel generator, vocabulary head: the Q4 LM-head kernel with fused per-threadgroup maxima (2..8 rows) and the
// BitScreen draft head (sign(W) build, X bitplanes, popcount screen, candidate selection, Q4 rescore).
//
// Hidden size H (the LM head's K) and vocabulary size V are baked into indexing and loop bounds. Row counts and the
// BitScreen vocabulary (bs_vocab_, R) stay run-time values read from the engine's own parameter structs (QmmParams,
// BitScreenParams, mometal_abi.h layouts), at the buffer indexes of the hand-written kernels.
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// BitScreenParams (mometal_abi.h layout). Needs prelude() before it.
std::string head_helpers();

// ---- Q4 LM head with per-threadgroup maxima.
// 2..8 rows (QmmParams.M), dense, N = V baked: gemm_q4's argmax epilogue with X rows >= M never read.
// Grid N / 32, 256 threads.
std::string head_mma_max(const std::string& name, uint32_t N, uint32_t K, bool aligned);

// ---- BitScreen for hidden size D.
// sign(W) bits and (mean |W|, -3.5 * sum sign) per row of the first V (buffer 5) rows, slot-interleaved by 2048.
// Grid ceil(V / 4), (32, 4).
std::string bs_build(const std::string& name, uint32_t D);
// Three bitplanes and the weighted popcount of each of B (buffer 3) FP16 rows.
// Grid B, ceil32(D / 32) threads.
std::string bs_quant_x(const std::string& name, uint32_t D);
// Popcount screen of NB rows, per-simdgroup top 2 over BitScreenParams.R rows each. Grid 512, (32, 4).
std::string bs_score(const std::string& name, uint32_t D, uint32_t NB);
// 64-bin selection of up to 256 candidates per row from the 4,096 top-2 items. Grid B, 256 threads.
std::string bs_select(const std::string& name);
// Q4 rescore of up to 256 candidates per row (K = hidden). Grid (64, B), (32, 4).
std::string bs_rescore(const std::string& name, uint32_t K);

}  // namespace kgen
