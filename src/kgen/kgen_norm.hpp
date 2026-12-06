// Kernel generator: the split-K reducers, RMSNorms, SwiGLU and small projections of the Qwen3.8 layer loop that the
// GEMM templates leave to common.metal: mma_qmm8_sk_reduce, mma_qmm8_sk_reduce_rmsnorm_f16_unified (FC 4 off / on),
// mma_sk_reduce_rmsnorm_mt_p1, mma_sk_reduce_rmsnorm_mt_p2_unified (FC 4 off / on), rmsnorm_f32_bf16w_unified
// (FC 3/4 = f32, f16, dual), swiglu_f32_unified (FC 3 on), mma_qmm8_in_proj_ab_f16x, qmm_q4_g64_in_proj_ab16_f16x and
// qmm_q4_g64_smalln_f16x.
//
// Every kernel takes the hand-written kernel's buffer indices and parameter struct (QmmSkParams, QmmParams from
// prelude(); QmmSkNormRt and RowNormRt below have the layouts of mometal_abi.h's QmmSkNormParams and NormParams), so it
// replaces that pipeline at its dispatch site with the same grid. The row width, threadgroup width and projection shapes
// are baked into indexing and loop bounds. Row counts, split counts, add_residual, eps and the norm length stay run-time
// values, and every sum keeps the hand-written order, so the results match bit for bit under MTLMathModeSafe.
// The hand-written kernels pick a float4 or a scalar form at run time (row width % 4, row width / threadgroup width);
// the templates pick the same form from the baked shape, so every row width and threadgroup width has a generated form.
// Pure C++ (no Metal types).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// Threadgroup widths, as the engine dispatches them (qwen38.mm): the one-row reducers and the dual-output RMSNorm at
// clamp_tg_width(pso, 1024) (NormShape::tg_wide, default NORM_TG_WIDE), the two-pass reducer at 128, the other
// RMSNorms at 256.
constexpr uint32_t NORM_TG_WIDE = 1024u, NORM_TG_MT = 128u, NORM_TG_ROW = 256u;

// QmmSkNormRt, RowNormRt and the split-K sum. Needs prelude() before it.
std::string norm_helpers();

// Y = (add_residual ? Y : 0) + the p.sk partials at stride p.M * N (p.sk at run time; two splits add their pair first).
// One thread per element of the M x N output. Replaces mma_qmm8_sk_reduce.
std::string sk_reduce_rt(const std::string& name, uint32_t N);
// One threadgroup of TG threads per row: h += split-K partials, then x = RMSNorm(h) * w as FP16 (and FP32 with dual).
// Replaces mma_qmm8_sk_reduce_rmsnorm_f16_unified (FC_COMMON_DUAL = dual) dispatched at TG threads: float4 slots for
// N % 4 == 0 and N / 4 <= 5 TG, otherwise its scalar form (strided floats, partials added one by one).
std::string sk_reduce_norm1(const std::string& name, uint32_t N, uint32_t TG, bool dual);
// The same in two passes over (TILES, M) threadgroups, TILES = ceil(N / (4 TG)) (ceil(N / TG) when N % 4 != 0, the
// scalar form): h += partials with one sum of squares per threadgroup, then the normalized row.
// Replace mma_sk_reduce_rmsnorm_mt_p1 and mma_sk_reduce_rmsnorm_mt_p2_unified.
std::string sk_reduce_sumsq(const std::string& name, uint32_t N, uint32_t TG);
std::string sk_norm_apply(const std::string& name, uint32_t N, uint32_t TG, bool dual);
// RMSNorm with BF16 weights over rows of D, one threadgroup of TG threads per row; out is "f32", "f16" or "dual" (FP32 to
// buffer 2 and FP16 to buffer 4). Replaces rmsnorm_f32_bf16w_unified with FC 3/4 = false/false, true/false, true/true
// (float4 slots for D % 4 == 0 and D / 4 <= 5 TG, otherwise its strided scalar form).
std::string rmsnorm_rows(const std::string& name, uint32_t D, uint32_t TG, const std::string& out);
// out = SiLU(gate) * up as FP16, elementwise over N at run time. Replaces swiglu_f32_unified with FC_COMMON_OUT_F16.
std::string swiglu_f16(const std::string& name);
// The fused a/b projections (two Q4 g64 matrices of N outputs sharing X of K columns), 1..8 rows and 16-row blocks.
// Replace mma_qmm8_in_proj_ab_f16x and qmm_q4_g64_in_proj_ab16_f16x (byte-wise weight loads, as the engine builds them).
std::string ab_proj8(const std::string& name, uint32_t N, uint32_t K);
std::string ab_proj16(const std::string& name, uint32_t N, uint32_t K);
// Q4 g64 GEMM for small N (prefill), 32x16 tiles of 64 threads, store or residual add (p.add_residual).
// Replaces qmm_q4_g64_smalln_f16x.
std::string smalln_q4(const std::string& name, uint32_t N, uint32_t K);

// Kernel roles of norm_library, in the order of Library::kernels. The a/b and small-N roles exist only with Hv > 0.
enum NormRole : int {
    NR_SK_REDUCE = 0, NR_SKN1, NR_SKN1_DUAL, NR_MT_P1, NR_MT_P2, NR_MT_P2_DUAL, NR_RMS_F32, NR_RMS_F16, NR_RMS_DUAL,
    NR_SWIGLU_F16, NR_AB8, NR_AB16, NR_SMALLN, NR_COUNT
};
struct NormShape {
    uint32_t H = 0;    // hidden size: residual width and norm length
    uint32_t Hv = 0;   // outputs of in_proj_a and of in_proj_b (recurrent value heads); 0 for no recurrent layers
    // Threadgroup width baked into NR_SKN1, NR_SKN1_DUAL and NR_RMS_DUAL (a multiple of 32, 32..1024), which the engine
    // dispatches at clamp_tg_width(pso, 1024). If clamp_tg_width of one of these generated pipelines is below 1024,
    // regenerate with tg_wide = that width (the smallest of the three) and dispatch them at tg_wide; repeat until
    // clamp_tg_width(pso, tg_wide) == tg_wide for all three.
    uint32_t tg_wide = NORM_TG_WIDE;
};
std::string norm_name(int role, const NormShape& s);
// H > 0; tg_wide a multiple of 32 in 32..1024; with Hv > 0 also H % 64 == 0 (the Q4 g64 projections read K = H).
bool norm_supported(const NormShape& s, std::string* why_not = nullptr);

// Every kernel above for one model, kernels[i] = norm_name(i, s) (the first NR_AB8 roles only when Hv == 0). With
// with_prelude the source starts with prelude(). Empty source (and *why_not) when the shape is unsupported.
Library norm_library(const NormShape& s, bool with_prelude = true, std::string* why_not = nullptr);

}  // namespace kgen
