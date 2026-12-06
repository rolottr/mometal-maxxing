// Generated kernels for the Qwen4 hyper-connection residual (src/qwen4_hc.mm): layers.py GatedResidual (with and
// without combine), _inject, and the tile of the embedding into HC streams.
//
// Shapes are baked into the source; eps and the row count stay run-time values. Two paths cover M = 1 .. max_rows:
//   small M (1..HC_MAX_MR rows per dispatch, GEMV):
//     DOWNV_{C,F}<MR>  per-stream RMSNorm folded into the down projection: t = sum_s rinv_s * (W_s . (h_s * w_s));
//                      writes a = silu(t[:R] / HC) (float), inject = 2 sigmoid(t[R:] / HC) (C only) and rinv.
//     UPV<MR>          u = up(a), then x = mean over s of sigmoid(u_s) * h_s * rinv_s * w_s as half (the combine).
//   large M (simdgroup-matrix GEMM, any M):
//     NORM_{C,F}       rinv, n = RMSNorm(h) * w as half, and (C only) inject from float n.
//     DOWN_MM_{S,L}    a = silu(n W_down[:R]^T / HC) as half; with split-K (grid z > 1) float partials instead,
//     REDUCE           which this sums into a.
//     UP_MM_{S,L}      u = a W_up^T, then the same combine as UPV, as half.
//   _S tiles have 16 rows (M <= mm_small_max), _L tiles 64.
// Q4 weight words are read with 32-bit or wider loads in the aligned ("_a") library and byte-wise in the unaligned
// ("_u") one; scales, biases and the bf16 norm weight are always read byte-wise. Pure C++ (no Metal types).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct HcShape {
    uint32_t D = 2048;   // stream width (hidden size)
    uint32_t HC = 4;     // streams
    uint32_t R = 256;    // low rank of the mix
};

// Tile choices. Defaults are what qwen4_hc.mm uses.
struct HcTune {
    uint32_t down_rb = 4;     // DOWNV: output rows per threadgroup
    uint32_t down_sps = 4;    // DOWNV: simdgroups per stream (threadgroup = HC * down_sps * 32 threads)
    uint32_t up_nsg = 8;      // UPV: simdgroups per threadgroup
    uint32_t mm_down_bm = 64, mm_down_bm_s = 16, mm_down_bn = 32;   // DOWN_MM tiles (rows x outputs), large and small M
    uint32_t mm_up_bm = 64, mm_up_bm_s = 16, mm_up_bd = 8, mm_up_bd_s = 8;   // UP_MM tiles (rows x stream columns; HC * bd outputs)
    uint32_t mm_small_max = 48;    // M up to this uses the _S tiles
    uint32_t mm_target_tgs = 512;  // DOWN_MM split-K: double the splits while the grid stays at or below this (_L tiles)
    uint32_t mm_target_tgs_s = 256;   // ... (_S tiles)
    uint32_t mm_min_steps = 4;     // ... and each split keeps at least this many 64-column steps
};

constexpr uint32_t HC_MAX_MR = 4;   // rows per small-path dispatch

enum HcRole : int {
    HC_TILE = 0, HC_INJECT,
    HC_DOWNV_C1, HC_DOWNV_C2, HC_DOWNV_C3, HC_DOWNV_C4,   // N = R + HC (combine)
    HC_DOWNV_F1, HC_DOWNV_F2, HC_DOWNV_F3, HC_DOWNV_F4,   // N = R (final mixer)
    HC_UPV1, HC_UPV2, HC_UPV3, HC_UPV4,
    HC_NORM_C, HC_NORM_F, HC_DOWN_MM_S, HC_DOWN_MM_L, HC_REDUCE, HC_UP_MM_S, HC_UP_MM_L,
    HC_NORM_CI,   // NORM_C after h += inject * y (the previous branch's inject), h written back
    HC_DOWN_T, HC_UP_T,   // DOWN_MM and UP_MM on 64 x 64 tiles (DOWN_T split-K: hc_split_k_t)
    HC_NORM_M8, HC_NORM_CI8, HC_DOWN_C8, HC_DOWN_F8, HC_UP_M8,   // fast register-MMA path for M <= 8
    HC_COUNT
};

// Threadgroups (x, y) and threads per threadgroup of one dispatch of `role` over M rows (M = MR for the small path).
struct HcGrid { uint32_t x = 1, y = 1, z = 1, threads = 32; };
HcGrid hc_grid(int role, const HcShape& s, const HcTune& t, uint32_t M);
bool hc_mm_small(const HcTune& t, uint32_t M);                          // use the _S GEMM tiles
uint32_t hc_split_k(const HcShape& s, const HcTune& t, uint32_t M);     // DOWN_MM splits (grid z); > 1 needs REDUCE
uint32_t hc_split_k_t(const HcShape& s, uint32_t M);                    // DOWN_T splits (grid z); > 1 needs REDUCE

std::string hc_name(int role, const HcShape& s, bool aligned);
bool hc_supported(const HcShape& s, const HcTune& t, std::string* why_not = nullptr);
// Every kernel above, kernels[i] = hc_name(i, s, aligned), with prelude(). Empty source (and *why_not) when unsupported.
Library hc_library(const HcShape& s, bool aligned, const HcTune& t = {}, std::string* why_not = nullptr);

// Buffer indices.
//   TILE     E f32 [M, D] (0), H f32 [M, HC, D] (1), M (2: uint)
//   INJECT   H (0), Y f32 [M, D] (1), INJ f32 [M, HC] (2), M (3)
//   DOWNV    W S B (0-2: down), H (3), norm w (4), A f32 [MR, R] (5), RINV f32 [MR, HC] (6), INJ (7: C only), eps (8: float)
//   UPV      W S B (0-2: up), A (3), H (4), norm w (5), RINV (6), X half [MR, D] (7)
//   NORM     H (0), norm w (1), W S B (2-4: down, C only), N half [M, HC * D] (5), RINV (6), INJ (7: C only), eps (8);
//            NORM_CI also Y f32 [M, D] (9), and reads INJ (the previous inject) before it writes it
//   DOWN_MM  W S B (0-2: down), N (3), A half [M, R] (4), M (5), P f32 [splits, M, R] (6)
//   REDUCE   P (0), A half (1), (M, splits) (2: uint2)
//   UP_MM    W S B (0-2: up), A half (3), H (4), norm w (5), RINV (6), X (7), M (8)
//   DOWN_T:  as DOWN_MM
//   UP_T     W S B (0-2: up), A half (3), N half [M, HC * D] (4), X (5), M (6)
//   NORM_M8  H (0), norm w (1), N half [M, HC * D] (2), eps (3: float);
//            NORM_CI8 also Y f32 [M, D] (4) and INJ f32 [M, HC] (5), updating H += Y * INJ in place
//   DOWN_C8/F8 W S B (0-2: down), N (3), A half [M, R] (4), INJ f32 [M, HC] (5: C8 only), M (6: uint)
//   UP_M8    W S B (0-2: up), A half [M, R] (3), N half [M, HC * D] (4), X half [M, D] (5), M (6: uint)

}  // namespace kgen
