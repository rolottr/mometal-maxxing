// Kernel generator, vocabulary head: the Q4 LM-head kernels with fused per-threadgroup maxima (1 row, 2..8 rows,
// 64-row tiles; dense and row_map-indexed), the logit-compaction pair of sampled verify, and the BitScreen draft head
// (sign(W) build, X bitplanes, popcount screen, candidate selection, Q4 rescore).
//
// Hidden size H (the LM head's K) and vocabulary size V are baked into indexing and loop bounds. Row counts, the
// indexed vocabulary count, the BitScreen vocabulary (bs_vocab_, R), margins, penalties and part counts stay run-time
// values read from the engine's own parameter structs (QmmParams, VerifyCompactParams, BitScreenParams, mometal_abi.h
// layouts), at the buffer indexes of the hand-written kernels. Each kernel keeps the grid, threadgroup size and
// bindings of the kernel it replaces and its summation order, so outputs match it bit for bit under MTLMathModeSafe.
// Rows at or past the run-time row count are neither read nor written.
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct HeadShape {
    uint32_t H = 0;   // hidden size = lm_head in_dim
    uint32_t V = 0;   // vocabulary size = lm_head out_dim (= vocab_size_)
};

// LogitCand, VerifyCompactParams and BitScreenParams (mometal_abi.h layouts). Needs prelude() before it.
std::string head_helpers();

// ---- Q4 LM head with per-threadgroup maxima.
// 1 row over a row_map subset of N (run-time QmmParams.N) vocabulary rows: Y[o] for o < N and one ArgmaxOut per
// threadgroup (original row ids). Replaces qmv_q4_g64_f16x_max_unified with FC_COMMON_INDEXED. Grid ceil(N / 8), (32, 4).
std::string head_qmv_max_indexed(const std::string& name, uint32_t K);
// 2..8 rows (QmmParams.M), dense, N = V baked: gemm_q4's argmax epilogue with X rows >= M never read.
// Replaces mma_qmm8_lmhead_max_f16x_unified (FC_COMMON_INDEXED false; aligned: FC_Q4_ALIGNED16). Grid N / 32, 256 threads.
std::string head_mma_max(const std::string& name, uint32_t N, uint32_t K, bool aligned);
// 2..8 rows over a row_map subset of N (run-time QmmParams.N) rows; Y always written. Replaces
// mma_qmm8_lmhead_max_f16x_unified with FC_COMMON_INDEXED (byte-wise loads). Grid ceil(N / 32), 256 threads.
std::string head_mma_max_indexed(const std::string& name, uint32_t K);
// 64-row tiles (any QmmParams.M), dense, one ArgmaxOut per row and 64-column tile, no logits: tiled_q4 with an argmax
// epilogue. Replaces qmm_q4_g64_tiled_lmhead_max_f16x (aligned: FC_Q4_ALIGNED16). Grid (N / 64, ceil(M / 64)), 128.
std::string head_tiled_max(const std::string& name, uint32_t N, uint32_t K, bool aligned);

// ---- Sampled-verify logit compaction (TG threads per threadgroup, the engine's 256).
// row_max[row] = max finite val over VerifyCompactParams.n_parts parts, cand_cnt[row] = 0. Replaces logit_max_stage2.
// Grid (1, rows).
std::string head_logit_max2(const std::string& name, uint32_t TG);
// Logits of row r (V per row) within the margin cut of row_max[r] appended to cands[r] through one atomic counter.
// Replaces logit_compact_scan. Grid (n, rows), any n.
std::string head_logit_compact(const std::string& name, uint32_t V, uint32_t TG);

// ---- BitScreen for hidden size D (FC_BS_D).
// sign(W) bits and (mean |W|, -3.5 * sum sign) per row of the first V (buffer 5) rows, slot-interleaved by 2048.
// Replaces lmh_build_bitscreen. Grid ceil(V / 4), (32, 4).
std::string bs_build(const std::string& name, uint32_t D);
// Three bitplanes and the weighted popcount of each of B (buffer 3) FP16 rows. Replaces bitscreen_quant_x.
// Grid B, ceil32(D / 32) threads.
std::string bs_quant_x(const std::string& name, uint32_t D);
// Popcount screen of NB rows, per-simdgroup top 2 over BitScreenParams.R rows each. Replaces bitscreen_score_unified
// with FC_BS_NB = NB. Grid 512, (32, 4).
std::string bs_score(const std::string& name, uint32_t D, uint32_t NB);
// 64-bin selection of up to 256 candidates per row from the 4,096 top-2 items. Replaces bitscreen_select_cands.
// Grid B, 256 threads. Has no shape: generated so the hand-written kernel can go.
std::string bs_select(const std::string& name);
// Q4 rescore of up to 256 candidates per row (K = hidden). Replaces bitscreen_rescore_q4. Grid (64, B), (32, 4).
std::string bs_rescore(const std::string& name, uint32_t K);

// Kernel roles of head_library, in the order of Library::kernels.
enum HeadRole : int {
    HD_QMV_MAX = 0,                    // qmv_q4_g64_f16x_max_unified dense (FC_Q4_ALIGNED16 true or false: same bits)
    HD_QMV_MAX_IDX,                    // qmv_q4_g64_f16x_max_unified, FC_COMMON_INDEXED
    HD_MMA_MAX_A16, HD_MMA_MAX_U,      // mma_qmm8_lmhead_max_f16x_unified dense, aligned / byte-wise
    HD_MMA_MAX_IDX,                    // mma_qmm8_lmhead_max_f16x_unified, FC_COMMON_INDEXED
    HD_TILED_MAX_A16, HD_TILED_MAX_U,  // qmm_q4_g64_tiled_lmhead_max_f16x, aligned / byte-wise
    HD_LOGIT_MAX2,                     // logit_max_stage2
    HD_LOGIT_COMPACT,                  // logit_compact_scan
    HD_BS_BUILD,                       // lmh_build_bitscreen
    HD_BS_QUANT_X,                     // bitscreen_quant_x
    HD_BS_SCORE1, HD_BS_SCORE2, HD_BS_SCORE3,   // bitscreen_score_unified, FC_BS_NB 1, 2, 3
    HD_BS_SELECT,                      // bitscreen_select_cands
    HD_BS_RESCORE,                     // bitscreen_rescore_q4
    HD_COUNT
};
std::string head_name(int role, const HeadShape& s);
bool head_supported(const HeadShape& s, std::string* why_not = nullptr);

// Every kernel above for one head shape, kernels[i] = head_name(i, s). With with_prelude, the source starts with
// prelude(), gemv_helpers() and tiled_helpers(); without it the caller puts those three in front (engine_library's
// source starts with them). Empty source (and *why_not) when the shape is unsupported.
Library head_library(const HeadShape& s, bool with_prelude = true, std::string* why_not = nullptr);

}  // namespace kgen
