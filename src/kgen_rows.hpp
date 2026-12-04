// Kernel generator: row-invariant Q4 GEMV for 1..MR rows (decode and speculative verify).
//
// gemv_rows computes every row with the arithmetic gemv1 (kgen.cpp) spells for its single row: the same split of K over
// lanes (4 words per lane, 128-word stride), the same 32-value dot product (dot32), the same x sum and fma chain and the
// same simd_sum, with one accumulator pair per row and rows at or past the run-time QmmParams.M skipped. One binary
// serves every row count, so a row's result does not depend on how many rows share the call: decode steps and the
// rows of a speculative verify call get the same bits (test_qwen4_rowinv checks it). The MR = 1 instance gives each row
// the same bits as the MR = 4 instance (measured; test_qwen4_rowinv covers it, since one-row calls use it) and is what
// decode runs. It does not match gemv1 bit for bit (the compiler schedules the two differently under relaxed math), so
// decode must use gemv_rows too. Weights are read once per call. Pure C++ (no Metal types).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// Y[m, :] = X[m, :] W^T for m < QmmParams.M <= MR (N % 8 == 0, K % 32 == 0). Needs prelude() and gemv_helpers().
// Buffers: W 0, S 1, B 2 (Q4 g64), X 3 (half [M, K]), Y 4 (float [M, N]); epi "store": QmmParams 5;
// epi "argmax": parts 5 (ArgmaxOut [M, N / 8], one per row and threadgroup), QmmParams 6, logits written unless
// add_residual (gemv1's argmax epilogue per row). Grid ceil(N / 8) threadgroups of (32, 4) threads, as gemv1.
std::string gemv_rows(const std::string& name, uint32_t N, uint32_t K, uint32_t MR, const std::string& epi);

// MTP input fusion (SGLang Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared): H[m, s, :] = FE[m, :] + FH[m * HC + s, :]
// for m < M (uint at buffer 3). FE float [M, D] (buffer 0), FH float [M * HC, D] (1), H float [M, HC, D] (2).
// Grid M * HC * D / 4 threads.
std::string mtp_fuse(const std::string& name, uint32_t D, uint32_t HC);

// GPU embedding gather (the MTP input rows whose token the GPU chose): Y[r, :] = dequant(W row ids[r]) for the Q4 g64
// table W [V, D / 8] u32, S and B bf16 [V, D / 64] (byte-wise loads; buffers 0, 1, 2), ids uint (3), Y float [rows, D]
// (4); value = fma(scale, q, bias). An id >= V reads row 0. Needs prelude() and gemv_helpers(). Grid (D / 8, rows)
// threads, (D / 8, 1) per threadgroup when D / 8 <= 1024.
std::string embed_q4_rows(const std::string& name, uint32_t D, uint32_t V);

// Speculative verify, the MTP row of the last kept token: n = the number of leading draft tokens (uint [k], buffer 0)
// equal to the verify's argmax rows (uint, 1), written to n_out (6); TH row n -> hlast (2 -> 4) and H row n -> hpend
// (3 -> 5), rows of HCD floats; k at buffer 7. One threadgroup of 1024 threads.
std::string mtp_pick(const std::string& name, uint32_t HCD);

}  // namespace kgen
