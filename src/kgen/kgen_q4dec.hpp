// Kernel generator, Qwen4 decode (1..8 rows): fused kernels that remove dispatches and barriers from the per-token chain.
//
//   MoE   router + shared-expert gate in one dispatch; top-k folded into the gate/up kernel (each threadgroup ranks the
//         token's router logits itself); the down kernel adds its output into the hyper-connection residual
//         (h[m, s, :] += inject[m, s] * y[m, :], the HyperConn inject) as its epilogue.
//   GEMV  a 1-row Q4 linear layer with the same inject epilogue (the GDN and attention output projections).
//   GDN   one dispatch for the recurrent core of 1..8 tokens: conv1d + SiLU, q/k normalize, g and beta, the FP32
//         delta-rule step and the gated RMSNorm per token, one threadgroup per value head; the conv taps go to a second
//         state buffer.
// Each kernel does the arithmetic of the kernels it replaces in the same order (kgen_moe router1/topk/gu1/dn1,
// kgen.cpp gemv1, kgen_gdn_rest prework/recurrence/gated norm, kgen_hc inject), so its results match them bit for bit.
// Weight words, scales and biases are read byte-wise (any offset).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct GdnRestShape {
    uint32_t Hk = 0, Hv = 0;   // key/query heads, value heads
    uint32_t Dk = 0, Dv = 0;   // key and value head dims
    uint32_t KC = 4;           // conv kernel width (the conv state holds KC - 1 rows)
    uint32_t C() const { return 2 * Hk * Dk + Hv * Dv; }
};

struct MoeShape {
    uint32_t D = 2048;
    uint32_t E = 256;
    uint32_t K = 8;
    uint32_t I = 512;
    uint32_t SI = 512;
    uint32_t max_rows = 512;
};

constexpr uint32_t MOE_DECODE_MAX_ROWS = 8;
constexpr uint32_t MOE_GEMV_MAX_ROWS = 96;
constexpr uint32_t MOE_R1_ROWS = 2;
constexpr uint32_t MOE_RT_BM = 32;
constexpr uint32_t MOE_RT_BN = 64;
constexpr uint32_t MOE_TOPK_ROWS = 4;
constexpr uint32_t MOE_SORT_TG = 1024;
constexpr uint32_t MOE_GU1_R = 2;
constexpr uint32_t MOE_DN1_R = 2;
constexpr uint32_t MOE_BM = 32;
constexpr uint32_t MOE_GU_BN = 64;
constexpr uint32_t MOE_DN_BN = 128;
constexpr uint32_t MOE_RED_TG = 256;
constexpr uint32_t MOE_BMV = 8;
constexpr uint32_t MOE_GUV_R = 2;
constexpr uint32_t MOE_DNV_R = 4;
constexpr uint32_t MOE_BM64 = 64;

enum MoeRole : int {
    MOE_ROUTER1_A16 = 0, MOE_ROUTER1_U,
    MOE_ROUTERT_A16, MOE_ROUTERT_U,
    MOE_TOPK_A16, MOE_TOPK_U,
    MOE_SORT,
    MOE_GU1_A16, MOE_GU1_U,
    MOE_DN1_A16, MOE_DN1_U,
    MOE_GUT_A16, MOE_GUT_U,
    MOE_DNT_A16, MOE_DNT_U,
    MOE_REDUCE,
    MOE_SORT8,
    MOE_GUV_A16, MOE_GUV_U,
    MOE_DNV_A16, MOE_DNV_U,
    MOE_SORT64,
    MOE_GUT64_A16, MOE_GUT64_U,
    MOE_DNT64_A16, MOE_DNT64_U,
    MOE_COUNT
};

inline uint32_t moe_max_items(const MoeShape& s, uint32_t M, uint32_t BM) {
    const uint64_t slots = static_cast<uint64_t>(M) * s.K;
    const uint64_t used = slots < s.E ? slots : s.E;
    return static_cast<uint32_t>(slots / BM + used + (M + BM - 1) / BM);
}

std::string moe_helpers();

// Buffer bindings:
//   ROUTER: 0 router bf16 [E, D], 1 x half [M, D], 2 logits float [M, E], 3..5 shared_expert_gate w/s/b,
//           6 sg float [M], 7 MoeRt, 8..13 shared expert gate and up (w/s/b each), 14 mid half [M * (K + 1), I].
//           Grid E / MOE_R1_ROWS + 1 + M * SI / 4 threadgroups of 128: the router rows, the shared gate, then the
//           shared expert's gate/up + SwiGLU (mid row M * K + m), which needs no routing.
//   GU:     0..5 gate, up (w/s/b each), 6 x, 7 logits, 8 idx uint [M, K] (written), 9 wt float [M, K] (written),
//           10 mid, 11 MoeRt. Grid (I / (NSG * R), M * K): the routed slots.
//   DN:     0..5 down, shared down, 6 mid, 7 idx, 8 wt, 9 sg, 10 y float [M, D], 11 MoeRt, 12 h float [M, HC, D],
//           13 inject float [M, HC]. Grid (D / (4 * MOE_DN1_R), M).
//   GEMV_INJ: 0..2 w/s/b, 3 x half [K], 4 y float [N], 5 h float [HC, N], 6 inject float [HC]. Grid N / 8, 128 threads.
//   GDN_CORE: 0 qkv float [M, C], 1 conv_w bf16 [C, 4], 2 conv state in float [3, C], 3 conv state out, 4 a float
//           [M, Hv], 5 b float [M, Hv], 6 A_log bf16, 7 dt_bias bf16, 8 state in float [Hv, Dv, Dk], 9 z float
//           [M, Hv Dv], 10 norm weight bf16 [Dv], 11 out half [M, Hv Dv], 12 Q4GdnCoreRt (M tokens, run one after another),
//           13 state out (may be the state in buffer: each threadgroup reads its rows before it writes them).
//           Grid Hv threadgroups of 32 * Q4D_GDN_SG.
std::string q4d_moe_router1(const std::string& name, const MoeShape& s);
// Multi-row (M <= MR) router + shared gate + shared-expert gate/up (reads W_G/W_U once across all M rows).
std::string q4d_moe_router_m(const std::string& name, const MoeShape& s, uint32_t MR);
// Register-direct MMA fused router (FP32 exact) + shared gate + shared-expert gate/up (SwiGLU) for M = 3..8.
// Grid (E / 8 + 1 + SI / 8, 1, 1), threads (256, 1, 1).
std::string q4d_moe_router_nb(const std::string& name, const MoeShape& s);
// Top-K selection per token (grid M, 32 threads): writes ascending expert IDs IDX [M, K] and softmax weights WT [M, K].
std::string q4d_moe_topk(const std::string& name, const MoeShape& s);
// R rows per simdgroup, NSG simdgroups per threadgroup: GU grid (I / (NSG * R), M * K); DN grid (D / (NSG * R), M).
std::string q4d_moe_gu(const std::string& name, const MoeShape& s, uint32_t R, uint32_t NSG);
std::string q4d_moe_dn(const std::string& name, const MoeShape& s, uint32_t HC, uint32_t R, uint32_t NSG);
// 1-row Q4 GEMV y = x W^T with R rows per simdgroup and NSG simdgroups per threadgroup (grid N / (R * NSG)); the
// per-row arithmetic of kgen gemv1. HC > 0 adds the inject epilogue (buffers 5 h [HC, N] and 6 inject [HC]).
std::string q4d_gemv(const std::string& name, uint32_t N, uint32_t K, uint32_t R, uint32_t NSG, uint32_t HC);
// Multi-row (M <= MR) Q4 output projection with fused HC inject: y[m] = x[m] W^T, h[m, s] += inj[m, s] * y[m].
// Buffers: 0..2 W/S/B, 3 X [M, K], 4 Y [M, N], 5 H [M, HC, N], 6 INJ [M, HC], 7 QmmParams.
// MR == 2 uses R = 2 rows/simdgroup (grid N / 8, 128 threads); MR >= 3 uses R = 1 (grid N / 4, 128 threads).
std::string q4d_gemv_rows_inj(const std::string& name, uint32_t N, uint32_t K, uint32_t MR, uint32_t HC);
// Register-only simdgroup_half8x8 MMA output projection with fused HC inject for M = 3..8.
// Buffers: 0..2 W/S/B, 3 X half [M, K], 4 Y float [M, N], 5 H float [M, HC, N], 6 INJ float [M, HC], 7 QmmParams.
// Grid (N / (8 * TN), 1, 1), threads (256, 1, 1).
std::string q4d_mma_out_inj_m8(const std::string& name, uint32_t N, uint32_t K, uint32_t HC, uint32_t TN = 2);
// 1-row multi-segment Q4 GEMV fusing up to 4 projections sharing the same input X (N3 == 0 for 3 projections).
// Buffers: 0..2 (W0,S0,B0), 3..5 (W1,S1,B1), 6..8 (W2,S2,B2), 9..11 (W3,S3,B3), 12 X, 13..16 (Y0..Y3).
// Grid ((N0 + N1 + N2 + N3) / (R * NSG), 1, 1), threads (32 * NSG, 1, 1).
std::string q4d_gemv4(const std::string& name, uint32_t N0, uint32_t N1, uint32_t N2, uint32_t N3, uint32_t K, uint32_t R, uint32_t NSG);
// Multi-row (M <= MR) multi-segment Q4 GEMV fusing up to 4 projections sharing X [M, K], reading weights once.
// Buffers: 0..16 as q4d_gemv4, 17 constant uint& M.
// Grid ((N0 + N1 + N2 + N3) / (R * NSG), 1, 1), threads (32 * NSG, 1, 1).
std::string q4d_gemv4_m(const std::string& name, uint32_t N0, uint32_t N1, uint32_t N2, uint32_t N3, uint32_t K, uint32_t R, uint32_t NSG, uint32_t MR);
// Dedicated FP32-accumulating GQA FlashDecoding pass for M <= 8 dense full-attention rows (Dh = 256).
// Flat (paged=false, kv_bits=16): 1 K_cache f16, 2 V_cache f16.
// Paged (paged=true, kv_bits in {16, 8, 4}): 1 KvSlabTableRO, 2 phys_page_table.
// Buffers: 0 Q f32 [M, Hq, 256], 1 K/slabs, 2 V/phys_pt, 3 Z_gate f32 [M, Hq, 256], 4 Out_or_PartO f16, 5 Part_LSE f32,
//          6 UnifiedAttnParams. Grid (Hkv, num_splits, M), threads (32 * (Hq / Hkv), 1, 1).
std::string q4d_attn_dec(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh,
                         uint32_t kv_bits = 16, bool paged = false);
// Exact M == 2 single-KV-pass GQA FlashDecoding (grid (Hkv, num_splits, 1)): reads and dequantizes KV once for both queries.
std::string q4d_attn_dec_m2(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh,
                            uint32_t kv_bits = 16, bool paged = false);
// Fused attention prep: Q RMSNorm + RoPE + gate split, KV RMSNorm + RoPE + store/quant (16/8/4-bit, flat or paged),
// and optional QSA indexer prep (flat or paged bk_slab, FP32 or FP16).
// Grid (Hq + Hkv + (has_qsa ? IH + 1 : 0), M, 1), threads (32, 1, 1).
std::string q4d_attn_prep(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh, uint32_t qsa_ih, uint32_t qsa_cr,
                          uint32_t kv_bits = 16, bool paged = false, bool bkeys_f16 = false);
// Paged KV COW page copy (K, V, scales/mins when kv_bits < 16, and completed QSA block keys in the partial page).
// Buffers: 0 Q4KvSlabTableRW, 1 Q4KvCopyPageParams. Grid (Hkv, num_tokens, 1), threads (32, 1, 1).
std::string q4d_kv_copy_page(const std::string& name, uint32_t Hkv, uint32_t Dh, uint32_t kv_bits, bool bkeys_f16);
// Paged <-> flat KV + QSA block-keys transfer for MICACHE3 disk checkpoints.
// Buffers: 0 Q4KvSlabTableRW, 1 phys_pt, 2 flat_k, 3 flat_v, 4 flat_ksb, 5 flat_vsb, 6 flat_bk, 7 Q4KvPagedTransferParams.
// Grid (Hkv, num_tokens, 1), threads (32, 1, 1).
std::string q4d_kv_paged_transfer(const std::string& name, uint32_t Hkv, uint32_t Dh, uint32_t kv_bits, bool bkeys_f16);
constexpr uint32_t Q4D_GDN_SG = 32;            // simdgroups per GDN core threadgroup (4 value rows each, 1024 threads)
constexpr uint32_t Q4D_GDN_SG_FALLBACK = 16;   // 512-thread fallback (2 passes of 4 value rows/sg) for GPUs capping <1024
std::string q4d_gdn_core(const std::string& name, const GdnRestShape& s, bool gate_sigmoid);
std::string q4d_gdn_core_512(const std::string& name, const GdnRestShape& s, bool gate_sigmoid);
// Two-dispatch 512-thread verify fallback for M = 9..32 (when write_tape is set and state is not overwritten).
std::string q4d_gdn_core_512_p1(const std::string& name, const GdnRestShape& s);
std::string q4d_gdn_core_512_p2(const std::string& name, const GdnRestShape& s, bool gate_sigmoid);

// Q4GdnCoreRt and the helpers. Needs prelude() and gemv_helpers() before it.
std::string q4d_helpers();

}  // namespace kgen
