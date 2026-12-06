// Kernel generator templates for the rest of the DFlash 2 drafter: draft-step attention, candidate selector, and the
// lm_head + top-K pass 1 pair. See kgen_dflash_rest.hpp.
#include "kgen_dflash_rest.hpp"
#include "kgen_util.hpp"

#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

// ---- The drafter's 8-row Q4 tile. Same text as q4_prologue / q4_kloop / q4_args / q4_consts in kgen_dflash.cpp, whose
// anonymous namespace keeps them out of reach; the consolidation step can share one copy. TN tiles of 8 weight rows
// (ids in orig_n[t]) against up to 8 X rows: lane (fm, fn) owns weight row fm and X rows fn, fn + 1; simdgroup sg takes
// every 8th group of 64 K values. Needs constexpr KIN, KW, KG, TN and W, S, B, X, p.M in scope; leaves ct[TN][2].
std::string q4_prologue() {
    return R"K(    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * KIN;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * KIN;)K";
}

std::string q4_kloop(bool aligned) {
    const std::string w = aligned ? "*(const device uint2*)(W + ((ulong)n * KW + 8u * g + 2u * b) * 4u)"
                                  : "df_ld_u32x2(W, (ulong)n * KW + 8u * g + 2u * b)";
    const std::string s = aligned ? "((const device ushort*)S)[(ulong)n * KG + g]" : "df_ld_u16(S, (ulong)n * KG + g)";
    const std::string bb = aligned ? "((const device ushort*)B)[(ulong)n * KG + g]" : "df_ld_u16(B, (ulong)n * KG + g)";
    return F(R"K(    for (uint g = sg; g < KG; g += 8u) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        $
        for (uint t = 0u; t < TN; ++t) {
            const uint n = orig_n[t];
            wqs[t] = $;
            scs[t] = bf16f($);
            bis[t] = bf16f($);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2); s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4); s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        $
        for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wqs[t];
            const float sc = scs[t];
            const float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            $
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                $
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    })K",
             U, w, s, bb, U, U, U);
}

std::string q4_args() {
    return "const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]], ";
}

std::string q4_consts(uint32_t K, uint32_t TN) { return F("constexpr uint KIN = $u, KW = $u, KG = $u, TN = $u;", K, K / 8, K / 64, TN); }

// ---- Draft-step attention, head_dim 128: BQ = 16 query rows (token x query head) per threadgroup, BK = 32 KV rows per
// step, 4 simdgroups of 32 head dims, the hand-written kernel's 16,064-byte threadgroup layout.
constexpr uint32_t kAttnD = 128;

// Rows kv_base_tok .. kv_base_tok + 31 of KV head kv_h into sKV: ring slot (ring_k_begin + idx) mod WIN for idx < n_ring,
// block row idx - n_ring for idx < total_kv, zeros past it. 16 threads per 128-half row, 4 passes of 8 rows. (Fetching the
// next tile into registers one phase early was measured slower at the engine's split counts.)
std::string attn_tile_load(const char* ring, const char* extra, bool pow2) {
    return F(R"K(        #pragma clang loop unroll(full)
        for (uint it4 = 0u; it4 < 4u; ++it4) {
            const uint tk = it4 * 8u + (tid >> 4), idx = kv_base_tok + tk;
            uint4 raw = uint4(0u);
            if (idx < n_ring) raw = *(const device uint4*)($ + ((ulong)kv_h * WIN + ($)) * D + (tid & 15u) * 8u);
            else if (idx < total_kv) raw = *(const device uint4*)($ + ((ulong)kv_h * p.Q_batch + (idx - n_ring)) * D + (tid & 15u) * 8u);
            *(threadgroup uint4*)(sKV + tk * KVS + (tid & 15u) * 8u) = raw;
        })K",
             ring, pow2 ? "(ring_k_begin + idx) & (WIN - 1u)" : "(ring_k_begin + idx) % WIN", extra);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ helpers
std::string dflash_rest_helpers() {
    return R"K(struct UnifiedAttnParams { uint Q_batch; uint kv_len; uint q_start_pos; uint num_splits; float scale_log2; uint window_size;
                           uint sink_tokens; uint ring_capacity; uint mask_mode; uint mask_base_pos; uint min_q_pos; uint max_q_pos;
                           uint use_page_table; uint num_active_pages; uint page_table_stride; uint num_q_heads; uint num_kv_heads;
                           uint head_dim; uint flags; uint pad0; };
struct DFlashLmHeadQ4Params { uint M; uint N; uint K_in; uint use_row_map; uint vocab_size; uint _pad; };
struct DFlashTopKIndexedParams { uint M; uint V; uint K; uint num_chunks; uint use_row_map; uint vocab_size; };
struct DFlashDraftDist { uint count; uint sampled_id; float sampled_q; float q_top1; uint alt_id[3]; uint alt_count; DFlashLogitCand cands[256]; };
struct DFlashSelectorParams { uint P; uint K; uint R; uint V; int anchor_token; uint flags; float temperature; uint top_k; float top_p;
                              float repeat_penalty; float presence_penalty; uint seen_mask_len; uint seed_lo; uint seed_hi; };
inline half2 dfr_clamp_h2(float2 x) { return half2(clamp(x, float2(-65504.0f), float2(65504.0f))); }
inline ushort2 dfr_ld_bf16x2(const device uchar* base, ulong i) { return as_type<ushort2>(uchar4(*(const device packed_uchar4*)(base + (i << 1)))); }
inline ulong dfr_splitmix64_u52(thread ulong& state) {
    state += 0x9E3779B97F4A7C15ul;
    ulong z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31u);
    return z >> 12u;
}
inline ulong dfr_prob_to_q52(float p) {
    if (!(p > 0.0f) || (as_type<uint>(p) & 0x7F800000u) == 0x7F800000u) return 0ul;
    if (p >= 1.0f) return (1ul << 52u);
    uint bits = as_type<uint>(p);
    int exp2 = int((bits >> 23u) & 0xFFu) - 127;
    if (exp2 < -52) return 0ul;
    ulong mant = ulong((bits & 0x007FFFFFu) | 0x00800000u);
    int sh = exp2 + 29;
    return (sh >= 0) ? (mant << uint(sh)) : (mant >> uint(-sh));
}
// 10-stage bitonic sort that leaves lanes 0..15 descending (K <= 16, lanes 16..31 invalid).
inline void dfr_warp_bitonic_sort16_desc(thread float& v, thread uint& id, uint lane) {
    df_bitonic_cas(v, id, lane, 1u, (lane & 2u) == 0u);
    const bool dir4 = ((lane & 4u) == 0u);
    df_bitonic_cas(v, id, lane, 2u, dir4); df_bitonic_cas(v, id, lane, 1u, dir4);
    const bool dir8 = ((lane & 8u) == 0u);
    df_bitonic_cas(v, id, lane, 4u, dir8); df_bitonic_cas(v, id, lane, 2u, dir8); df_bitonic_cas(v, id, lane, 1u, dir8);
    const bool dir16 = ((lane & 16u) == 0u);
    df_bitonic_cas(v, id, lane, 8u, dir16); df_bitonic_cas(v, id, lane, 4u, dir16);
    df_bitonic_cas(v, id, lane, 2u, dir16); df_bitonic_cas(v, id, lane, 1u, dir16);
}
)K";
}

// ------------------------------------------------------------------------------------------------ draft-step attention
std::string df_attn_p1(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh, uint32_t window, bool is_causal) {
    check(Dh == kAttnD && Hkv > 0 && Hq > 0 && Hq % Hkv == 0 && window > 0, "df_attn_p1 (head_dim 128, Hq % Hkv == 0, window > 0)");
    const bool pow2 = (window & (window - 1)) == 0;
    const std::string interior_cond = is_causal
        ? "(tile_valid_k == BK) && (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= q_min_max)"
        : "(tile_valid_k == BK) &&\n                ((kv_base_tok >= n_ring) || (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= q_min_max))";
    const std::string ok0_expr = is_causal
        ? "q_ok && (c < tile_valid_k) &&\n                                         (v0 >= n_ring ? ((v0 - n_ring) <= qt) : ((ring_k_begin + v0) >= q_min && (ring_k_begin + v0) < p.kv_len))"
        : "q_ok && (c < tile_valid_k) &&\n                                         (v0 >= n_ring || ((ring_k_begin + v0) >= q_min && (ring_k_begin + v0) < p.kv_len))";
    const std::string ok1_expr = is_causal
        ? "q_ok && (c + 1u < tile_valid_k) &&\n                                         (v1 >= n_ring ? ((v1 - n_ring) <= qt) : ((ring_k_begin + v1) >= q_min && (ring_k_begin + v1) < p.kv_len))"
        : "q_ok && (c + 1u < tile_valid_k) &&\n                                         (v1 >= n_ring || ((ring_k_begin + v1) >= q_min && (ring_k_begin + v1) < p.kv_len))";
    return F(R"K(// Draft-step attention pass 1 (mask_mode 2): query rows q_row = qt * GQA + head-in-group of KV head tgid.y, against the
// ring rows ring_k_begin .. kv_len - 1 (visible from q_min of the row's position) and every block row (always visible).
// Grid (ceil(Q_batch * GQA / 16), Hkv, num_splits), 128 threads.
kernel void $(const device half* Q [[buffer(0)]], const device half* K_ring [[buffer(1)]], const device half* V_ring [[buffer(2)]],
    device half* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]], constant UnifiedAttnParams& p [[buffer(8)]],
    const device half* K_extra [[buffer(12)]], const device half* V_extra [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, BQ = 16u, BK = 32u, KVS = 136u, PS = 36u, N_Q8 = 2u, N_K8 = 4u, D_SUB = 32u, N_D8 = 4u;
    constexpr uint GQA = $u, HQ = $u, HKV = $u, WIN = $u;
    threadgroup half sKV[BK * KVS];
    threadgroup float sRed[3u * BQ * BK];
    threadgroup half sP[BQ * PS];
    threadgroup float sAlpha[BQ];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_max = (q_row_end - 1u) / GQA;
    const uint ring_k_begin = max((p.min_q_pos + 1u > WIN) ? (p.min_q_pos + 1u - WIN) : 0u, p.sink_tokens);
    const uint n_ring = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
    const uint total_kv = n_ring + p.Q_batch;
    const uint total_v_tiles = (total_kv + BK - 1u) / BK;
    const uint q_div = total_v_tiles / p.num_splits, r_rem = total_v_tiles % p.num_splits;
    const uint v_start = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end = v_start + q_div + (split_idx < r_rem ? 1u : 0u);
    if (v_start >= v_end) {   // empty split: -INFINITY log-sum-exp, or a zero output with one split
        if (p.num_splits > 1u) {
            if (tid < BQ) {
                const uint q_row = q_row_base + tid;
                if (q_row < total_q_rows)
                    Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] = -INFINITY;
            }
        } else {
            for (uint idx = tid; idx < BQ * (D / 4u); idx += 128u) {
                const uint q_row = q_row_base + idx / (D / 4u);
                if (q_row < total_q_rows)
                    *(device half4*)(Out_or_PartO + ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D + (idx % (D / 4u)) * 4u) = half4(0.0h);
            }
        }
        return;
    }
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    // Q [BQ, D] straight into the 8x8 fragments (lane holds row fm, columns fn and fn + 1), pre-scaled by scale_log2.
    simdgroup_half8x8 Q_reg[N_Q8][N_D8];
    simdgroup_float8x8 O_acc[N_Q8][N_D8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        const uint q_row = q_row_base + qi * 8u + fm;
        const bool q_ok = q_row < total_q_rows;
        const device half* qsrc = Q + ((ulong)(kv_h * GQA + (q_row % GQA)) * 8ul + (q_ok ? q_row / GQA : 0u)) * D + sg * D_SUB + fn;
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            half2 qv = half2(0.0h);
            if (q_ok) qv = half2(float2(*(const device half2*)(qsrc + di * 8u)) * p.scale_log2);
            Q_reg[qi][di].thread_elements()[0] = qv.x;
            Q_reg[qi][di].thread_elements()[1] = qv.y;
            O_acc[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    threadgroup float* sRed0 = sRed;
    threadgroup float* sRed1 = sRed + BQ * BK;
    threadgroup float* sRed2 = sRed + 2u * BQ * BK;
    float row_max[N_Q8], row_sum[N_Q8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) { row_max[qi] = -INFINITY; row_sum[qi] = 0.0f; }
    const uint q_min_max = max((p.q_start_pos + qt_max + 1u > WIN) ? (p.q_start_pos + qt_max + 1u - WIN) : 0u, p.sink_tokens);
    for (uint vt = v_start; vt < v_end; ++vt) {
        const uint kv_base_tok = vt * BK;
        const uint tile_valid_k = min(BK, total_kv - kv_base_tok);   // >= 1: vt < total_v_tiles
        if (vt > v_start) threadgroup_barrier(mem_flags::mem_threadgroup);   // P @ V has read sKV
        // K tile, then S = Q K^T over this simdgroup's 32 dims; simdgroups 1..3 park their partial S in sRed.
$
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S_part[N_Q8][N_K8];
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) S_part[qi][ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 K_frag;
                simdgroup_load(K_frag, sKV + (ki * 8u) * KVS + sg * D_SUB + di * 8u, KVS, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_multiply_accumulate(S_part[qi][ki], Q_reg[qi][di], K_frag, S_part[qi][ki]);
            }
        }
        if (sg > 0u) {
            threadgroup float* my_red = sRed0 + (sg - 1u) * (BQ * BK);
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const uint r = qi * 8u + fm;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    my_red[r * BK + c + 0u] = S_part[qi][ki].thread_elements()[0];
                    my_red[r * BK + c + 1u] = S_part[qi][ki].thread_elements()[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // V tile into sKV; simdgroup 0 runs the online softmax (base 2) from S_part + sRed0 + sRed1 + sRed2 meanwhile.
$
        if (sg == 0u) {
            const bool interior = $;
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint idx0 = r * BK + ki * 8u + fn, idx1 = idx0 + 1u;
                        sc0[ki] = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        sc1[ki] = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max[qi];
                    const float m_new = max(m_prev, rmax);
                    const float alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                    float tile_l = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const float p0 = exp2(sc0[ki] - m_new);
                        const float p1 = exp2(sc1[ki] - m_new);
                        tile_l += p0 + p1;
                        *(threadgroup half2*)(sP + r * PS + ki * 8u + fn) = half2(half(p0), half(p1));
                    }
                    tile_l += simd_shuffle_xor(tile_l, 1u);
                    tile_l += simd_shuffle_xor(tile_l, 8u);
                    row_max[qi] = m_new;
                    row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    const uint q_row = q_row_base + r;
                    const bool q_ok = (q_row < total_q_rows);
                    const uint qt = q_ok ? (q_row / GQA) : 0u;
                    const uint qp = p.q_start_pos + qt;
                    const uint q_min = max((qp + 1u > WIN) ? (qp + 1u - WIN) : 0u, p.sink_tokens);
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const uint idx0 = r * BK + c, idx1 = idx0 + 1u;
                        const uint v0 = kv_base_tok + c, v1 = v0 + 1u;
                        const bool ok0 = $;
                        const bool ok1 = $;
                        const float raw0 = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        const float raw1 = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        sc0[ki] = ok0 ? raw0 : -INFINITY;
                        sc1[ki] = ok1 ? raw1 : -INFINITY;
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max[qi];
                    float alpha = 1.0f;
                    if (rmax > -INFINITY) {
                        const float m_new = max(m_prev, rmax);
                        alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                        float tile_l = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                            const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                            tile_l += p0 + p1;
                            *(threadgroup half2*)(sP + r * PS + ki * 8u + fn) = half2(half(p0), half(p1));
                        }
                        tile_l += simd_shuffle_xor(tile_l, 1u);
                        tile_l += simd_shuffle_xor(tile_l, 8u);
                        row_max[qi] = m_new;
                        row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) *(threadgroup half2*)(sP + r * PS + ki * 8u + fn) = half2(0.0h);
                    }
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Rescale O by alpha, then O += P V; each V fragment is loaded once for both query blocks.
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const float alpha = sAlpha[qi * 8u + fm];
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[qi][di].thread_elements()[0] *= alpha;
                    O_acc[qi][di].thread_elements()[1] *= alpha;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < N_K8; ++ki) {
            simdgroup_half8x8 P_frag[N_Q8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_load(P_frag[qi], sP + (qi * 8u) * PS + ki * 8u, PS);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_half8x8 V_frag;
                simdgroup_load(V_frag, sKV + (ki * 8u) * KVS + sg * D_SUB + di * 8u, KVS, ulong2(0, 0), false);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_multiply_accumulate(O_acc[qi][di], P_frag[qi], V_frag, O_acc[qi][di]);
            }
        }
    }
    // 1/l through sRed0[0..BQ-1]; Part_LSE when split; then Part_O (half, 1/l-normalized) or the half output.
    if (sg == 0u && fn == 0u) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r = qi * 8u + fm, q_row = q_row_base + r;
            const float m = row_max[qi], l = row_sum[qi];
            const bool valid_l = (l > 0.0f && m > -INFINITY);
            sRed0[r] = valid_l ? (1.0f / l) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows)
                Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] = valid_l ? (m + log2(l)) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        const uint r = qi * 8u + fm, q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const ulong head_row = (ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA);
            const float inv_l = sRed0[r];
            device half* dst = Out_or_PartO + (head_row * p.num_splits + split_idx) * D;   // Out when num_splits == 1
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                const uint col = sg * D_SUB + di * 8u + fn;
                *(device half2*)(dst + col) = dfr_clamp_h2(float2(O_acc[qi][di].thread_elements()[0] * inv_l, O_acc[qi][di].thread_elements()[1] * inv_l));
            }
        }
    }
})K",
             name, Dh, Hq / Hkv, Hq, Hkv, window, attn_tile_load("K_ring", "K_extra", pow2), attn_tile_load("V_ring", "V_extra", pow2),
             interior_cond, ok0_expr, ok1_expr);
}

std::string df_attn_combine(const std::string& name, uint32_t Hq, uint32_t Dh) {
    check(Dh > 0 && Dh % 32 == 0 && Hq > 0, "df_attn_combine (head_dim a multiple of 32)");
    const std::string d_loop = (Dh <= 128) ? std::string("const uint d = tid; if (d < D)") : std::string("for (uint d = tid; d < D; d += 128u)");
    return F(R"K(// Combines the KV splits of each (query row, query head) by their log-sum-exp into the half output.
// Grid (Hq, Q_batch), 128 threads, one head dimension per thread and pass.
kernel void $(const device half* Part_O [[buffer(0)]], const device float* Part_LSE [[buffer(1)]], device half* Out [[buffer(3)]],
    constant UnifiedAttnParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HQ = $u;
    const uint qh = tgid.x, qt = tgid.y;
    if (qh >= HQ || qt >= p.Q_batch) return;
    const ulong slot_base = ((ulong)qt * HQ + qh) * p.num_splits;
    const ulong out_base = ((ulong)qt * HQ + qh) * D;
    if (p.num_splits <= 128u) {
        threadgroup float sRed4[4], sW[128];
        const float raw_lse = (tid < p.num_splits) ? Part_LSE[slot_base + tid] : -INFINITY;
        const float lse = isfinite(raw_lse) ? raw_lse : -INFINITY;
        const float sg_max = simd_max(lse);
        if (lane == 0u) sRed4[sg] = sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = max(max(sRed4[0], sRed4[1]), max(sRed4[2], sRed4[3]));
        const float w = (tid < p.num_splits && isfinite(g_max) && isfinite(lse)) ? exp2(lse - g_max) : 0.0f;
        const float sg_sum = simd_sum(w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sRed4[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_sum = (sRed4[0] + sRed4[1]) + (sRed4[2] + sRed4[3]);
        const float inv_s = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (tid < p.num_splits) sW[tid] = w * inv_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        $ {
            float acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float ws = sW[s];
                if (ws == 0.0f) continue;
                acc = fma(float(Part_O[(slot_base + s) * D + d]), ws, acc);
            }
            Out[out_base + d] = clamp_h(acc);
        }
    } else {   // more than 128 splits: one running maximum per thread
        $ {
            float m_acc = -INFINITY, l_acc = 0.0f, o_acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float lse = Part_LSE[slot_base + s];
                if (isfinite(lse)) {
                    const float m_new = max(m_acc, lse);
                    const float alpha = isfinite(m_acc) ? exp2(m_acc - m_new) : 0.0f;
                    const float w = exp2(lse - m_new);
                    o_acc = fma(o_acc, alpha, w * float(Part_O[(slot_base + s) * D + d]));
                    l_acc = fma(l_acc, alpha, w);
                    m_acc = m_new;
                }
            }
            Out[out_base + d] = clamp_h((l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f);
        }
    }
})K",
             name, Dh, Hq, d_loop, d_loop);
}

// ------------------------------------------------------------------------------------------------ lm_head and top-K pass 1
std::string df_lmhead_q4(const std::string& name, uint32_t K, bool aligned) {
    check(K > 0 && K % 64 == 0, "df_lmhead_q4 (K a multiple of 64)");
    return F(R"K(// FP32 logits [M, N] of the Q4 lm_head rows 0..N-1, or rows row_map[0..N-1] (a row id >= vocab_size scores -INFINITY).
// Grid (ceil(N / 32)), 256 threads: 4 tiles of 8 rows, every 8th group of 64 inputs per simdgroup.
kernel void $($const device half* X [[buffer(3)]], const device uint* row_map [[buffer(4)]], device float* Y [[buffer(5)]],
    constant DFlashLmHeadQ4Params& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    $
    const uint n0 = tgid * 32u;
    if (n0 >= p.N || p.M == 0u || p.M > 8u) return;
$
    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        const uint gn_loc = n0 + 8u * t + fm;
        const uint rn = (gn_loc < p.N) ? ((p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc) : 0u;
        orig_n[t] = (gn_loc < p.N && rn < p.vocab_size) ? rn : 0u;
    }
    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }
$
    threadgroup float red[8][TN][8][9];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        const uint gn = n0 + lane;
        if (gn < p.N) {
            const uint t_col = lane >> 3, r_col = lane & 7u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][sg];
            if (p.use_row_map != 0u && row_map[gn] >= p.vocab_size) acc = -INFINITY;
            Y[(ulong)sg * p.N + gn] = acc;
        }
    }
})K",
             name, q4_args(), q4_consts(K, 4), q4_prologue(), q4_kloop(aligned));
}

std::string df_topk_p1_indexed(const std::string& name, uint32_t top_k) {
    check(top_k >= 1 && top_k <= 32, "df_topk_p1_indexed (top_k <= 32)");
    const std::string merge_guard = (8 * top_k < 256) ? "if (pos < 8u * K) " : "";
    return F(R"K(// Top-K of each 2048-column chunk of logits [M, V] (column -> token id through row_map when use_row_map), feeding
// the top-K merge. Grid (ceil(V / 2048), M), 256 threads: each simdgroup takes K maxima of its 256 columns, simdgroup 0
// merges the 8 lists.
kernel void $(const device float* logits [[buffer(0)]], const device uint* row_map [[buffer(1)]],
    device DFlashLogitCand* part_cands [[buffer(2)]], constant DFlashTopKIndexedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint K = $u;
    const uint chunk = tgid.x, row = tgid.y;
    if (chunk >= p.num_chunks || row >= p.M) return;
    const device float* lrow = logits + (ulong)row * p.V;
    const uint sg_base = chunk * 2048u + sg * 256u;
    float vals[8];
    uint ids[8];
    float my_v = -INFINITY;
    uint my_slot = 0u, my_id = 0xFFFFFFFFu;
    const uint idx0 = sg_base + lane * 4u, idx1 = sg_base + 128u + lane * 4u;
    float4 f0 = float4(-INFINITY), f1 = float4(-INFINITY);
    if (idx0 + 4u <= p.V) f0 = float4(*(const device packed_float4*)(lrow + idx0));
    else { for (uint j = 0u; j < 4u; ++j) if (idx0 + j < p.V) f0[j] = lrow[idx0 + j]; }
    if (idx1 + 4u <= p.V) f1 = float4(*(const device packed_float4*)(lrow + idx1));
    else { for (uint j = 0u; j < 4u; ++j) if (idx1 + j < p.V) f1[j] = lrow[idx1 + j]; }
    const float raw_v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
    const uint raw_i[8] = {idx0, idx0 + 1u, idx0 + 2u, idx0 + 3u, idx1, idx1 + 1u, idx1 + 2u, idx1 + 3u};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint loc = raw_i[i];
        float v = -INFINITY;
        uint id = 0xFFFFFFFFu;
        if (loc < p.V && is_finite(raw_v[i])) {
            const uint rid = (p.use_row_map != 0u) ? row_map[loc] : loc;
            if (rid < p.vocab_size) { v = raw_v[i]; id = rid; }
        }
        vals[i] = v;
        ids[i] = id;
        if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) { my_v = v; my_slot = i; my_id = id; }
    }
    threadgroup float sm_v[8][32];
    threadgroup uint sm_id[8][32];
    for (uint k = 0u; k < K; ++k) {
        const float sg_v = simd_max(my_v);
        const uint sg_id = simd_min((my_v == sg_v) ? my_id : 0xFFFFFFFFu);
        const uint sg_lane = simd_min((my_v == sg_v && my_id == sg_id) ? lane : 32u);
        if (lane == 0u) { sm_v[sg][k] = sg_v; sm_id[sg][k] = sg_id; }
        if (lane == sg_lane && sg_id != 0xFFFFFFFFu) {
            vals[my_slot] = -INFINITY;
            ids[my_slot] = 0xFFFFFFFFu;
            my_v = -INFINITY; my_slot = 0u; my_id = 0xFFFFFFFFu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const float v = vals[i];
                const uint id = ids[i];
                if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) { my_v = v; my_slot = i; my_id = id; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mv_a[8];
        uint mi_a[8];
        float b_v = -INFINITY;
        uint b_s = 0u, b_i = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint pos = i * 32u + lane;
            float v = -INFINITY;
            uint id = 0xFFFFFFFFu;
            ${ v = sm_v[pos / K][pos % K]; id = sm_id[pos / K][pos % K]; }
            mv_a[i] = v;
            mi_a[i] = id;
            if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) { b_v = v; b_s = i; b_i = id; }
        }
        device DFlashLogitCand* dst = part_cands + ((ulong)row * p.num_chunks + chunk) * K;
        for (uint k = 0u; k < K; ++k) {
            const float wv = simd_max(b_v);
            const uint wid = simd_min((b_v == wv) ? b_i : 0xFFFFFFFFu);
            const uint wlane = simd_min((b_v == wv && b_i == wid) ? lane : 32u);
            if (lane == 0u) dst[k] = DFlashLogitCand{wv, wid};
            if (lane == wlane && wid != 0xFFFFFFFFu) {
                mv_a[b_s] = -INFINITY;
                mi_a[b_s] = 0xFFFFFFFFu;
                b_v = -INFINITY; b_s = 0u; b_i = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const float v = mv_a[i];
                    const uint id = mi_a[i];
                    if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) { b_v = v; b_s = i; b_i = id; }
                }
            }
        }
    }
})K",
             name, top_k, merge_guard);
}

// ------------------------------------------------------------------------------------------------ candidate selector
std::string df_cand_select(const std::string& name, uint32_t R, uint32_t K) {
    check(R > 0 && K >= 1 && K <= 32, "df_cand_select (R > 0, K <= 32)");
    const uint32_t RH = R / 2;
    const bool odd = (R & 1) != 0, small = R <= 1024;
    // 1. v[r] = pred_cb[pred, r] * sel_h[pos, r] in threadgroup memory, as even and odd halves (R <= 1024).
    std::string v_build, dot;
    if (small) {
        v_build = F(R"K(        for (uint r2 = tid; r2 < RH; r2 += tg_size) {
            const uint r = r2 << 1;
            const ushort2 pb = dfr_ld_bf16x2(pred_cb, pred_row_elem + r);
            s_v_e[r2] = bf16f(pb.x) * float(sel_h[sh_row_off + r]);
            s_v_o[r2] = bf16f(pb.y) * float(sel_h[sh_row_off + r + 1u]);
        }
$        threadgroup_barrier(mem_flags::mem_threadgroup);)K",
                    odd ? "        if (tid == 0u) s_v_e[RH] = bf16f(df_ld_u16(pred_cb, pred_row_elem + (R - 1u))) * float(sel_h[sh_row_off + (R - 1u)]);\n"
                        : "");
        dot = F(R"K(            for (uint r2 = lane; r2 < RH; r2 += 32u) {
                const ushort2 sb = dfr_ld_bf16x2(succ_cb, succ_row_elem + (r2 << 1));
                acc = fma(s_v_e[r2], bf16f(sb.x), fma(s_v_o[r2], bf16f(sb.y), acc));
            }$)K",
                odd ? "\n            if (lane == 0u) acc = fma(s_v_e[RH], bf16f(df_ld_u16(succ_cb, succ_row_elem + (R - 1u))), acc);" : "");
    } else {
        dot = R"K(            for (uint r = lane; r < R; r += 32u) {
                const float vr = bf16f(df_ld_u16(pred_cb, pred_row_elem + r)) * float(sel_h[sh_row_off + r]);
                acc = fma(vr, bf16f(df_ld_u16(succ_cb, succ_row_elem + r)), acc);
            })K";
    }
    const std::string tg_v = small ? F("    threadgroup float s_v_e[$], s_v_o[$];\n", RH + (odd ? 1 : 0), RH > 0 ? RH : 1) : "";
    const char* sort = (K <= 16) ? "dfr_warp_bitonic_sort16_desc(sorted_v, sorted_id, lane);"
                                 : "df_warp_bitonic_sort32(sorted_v, sorted_id, lane, true);";
    return F(R"K(// DFlash 2 candidate selector: P autoregressive codebook steps in one threadgroup, one simdgroup per candidate, greedy
// or sampled (top_k, top_p at 0.85 x temperature, SplitMix64), with repeat / presence penalties and DraftDist output.
// Grid (1, 1, 1), any multiple of 32 threads (the engine asks for 512 when K <= 16, else 1024).
kernel void $(const device uchar* pred_cb [[buffer(0)]], const device uchar* succ_cb [[buffer(1)]],
    const device DFlashLogitCand* topk_cands [[buffer(2)]], const device half* sel_h [[buffer(3)]], const device uchar* seen_mask [[buffer(4)]],
    device int* out_token_ids [[buffer(5)]], device DFlashDraftDist* out_draft_dists [[buffer(6)]], constant DFlashSelectorParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    constexpr uint K = $u, R = $u, RH = $u;
    const uint P = min(p.P, 32u);
    if (P == 0u || p.V == 0u) return;
    const bool sampled = ((p.flags & 1u) != 0u) && is_finite(p.temperature) && (p.temperature > 0.0f);
    const bool write_anchor_at_0 = ((p.flags & 2u) != 0u);
    const bool write_draft_dists = ((p.flags & 4u) != 0u);
    const bool has_seen_mask = ((p.flags & 8u) != 0u);
    const float rp = (is_finite(p.repeat_penalty) && p.repeat_penalty > 0.0f) ? p.repeat_penalty : 1.0f;
    const float pp = is_finite(p.presence_penalty) ? p.presence_penalty : 0.0f;
    const bool has_pen = (pp != 0.0f || rp != 1.0f);
    const uint nsg = max(1u, tg_size >> 5);
$    threadgroup float s_scores[32];
    threadgroup uint s_ids[32];
    threadgroup uint s_chosen[32];
    threadgroup int s_pred;
    ulong rng_state = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32);
    if (tid == 0u) {
        s_pred = p.anchor_token;
        if (write_anchor_at_0) out_token_ids[0] = p.anchor_token;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pos = 0u; pos < P; ++pos) {
        const int pred = s_pred;
        const uint pred_u = (pred >= 0 && uint(pred) < p.V) ? uint(pred) : 0u;
        const ulong pred_row_elem = (ulong)pred_u * R;
        const ulong sh_row_off = (ulong)pos * R;
$
        // 2. Score the K candidates: cand.val + v . succ_cb[id], penalties for seen ids.
        const device DFlashLogitCand* row_cands = topk_cands + (ulong)pos * K;
        for (uint k = sg; k < K; k += nsg) {
            const DFlashLogitCand cand = row_cands[k];
            const uint raw_id = cand.id;
            if (raw_id >= p.V || !is_finite(cand.val)) {
                if (lane == 0u) { s_scores[k] = -INFINITY; s_ids[k] = 0xFFFFFFFFu; }
                continue;
            }
            const ulong succ_row_elem = (ulong)raw_id * R;
            float acc = 0.0f;
$
            const float dot = simd_sum(acc);
            if (lane == 0u) {
                float sc = cand.val + dot;
                if (has_pen) {
                    bool is_seen = (has_seen_mask && raw_id < p.seen_mask_len && seen_mask[raw_id] != 0u) ||
                                   (p.anchor_token >= 0 && raw_id == uint(p.anchor_token));
                    for (uint prev = 0u; !is_seen && prev < pos; ++prev) {
                        if (raw_id == s_chosen[prev]) is_seen = true;
                    }
                    if (is_seen) {
                        if (pp != 0.0f) sc -= pp;
                        if (rp != 1.0f) sc = (sc > 0.0f) ? (sc / rp) : (sc * rp);
                    }
                }
                s_scores[k] = sc;
                s_ids[k] = raw_id;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 3. Simdgroup 0, one candidate per lane: the best valid candidate, or a sample, and the DraftDist.
        if (sg == 0u) {
            const uint dst_idx = write_anchor_at_0 ? (1u + pos) : pos;
            const bool ok_lane = (lane < K) && (s_ids[lane] < p.V) && is_finite(s_scores[lane]);
            float my_v = ok_lane ? s_scores[lane] : -INFINITY;
            uint my_id = ok_lane ? s_ids[lane] : 0xFFFFFFFFu;
            const uint n_valid = simd_sum(uint(ok_lane));
            if (n_valid == 0u) {
                if (lane == 0u) {
                    s_pred = 0;
                    s_chosen[pos] = 0u;
                    out_token_ids[dst_idx] = 0;
                    if (write_draft_dists) {
                        device DFlashDraftDist& dd = out_draft_dists[pos];
                        dd.count = 1u; dd.sampled_id = 0u; dd.sampled_q = 1.0f; dd.q_top1 = 1.0f;
                        dd.alt_id[0] = 0u; dd.alt_id[1] = 0u; dd.alt_id[2] = 0u; dd.alt_count = 0u;
                        dd.cands[0] = DFlashLogitCand{1.0f, 0u};
                    }
                }
            } else if (!sampled) {
                const float wv = simd_max(ok_lane ? my_v : -FLT_MAX);
                const uint wid = simd_min((ok_lane && my_v == wv) ? my_id : 0xFFFFFFFFu);
                float ex = ok_lane ? exp(my_v - wv) : 0.0f;
                if (!is_finite(ex)) ex = 0.0f;
                const float sum_ex = simd_sum(ex);
                const float q1 = (sum_ex > 0.0f && is_finite(sum_ex)) ? (1.0f / sum_ex) : 1.0f;
                if (lane == 0u) {
                    s_pred = int(wid);
                    s_chosen[pos] = wid;
                    out_token_ids[dst_idx] = int(wid);
                    if (write_draft_dists) {
                        device DFlashDraftDist& dd = out_draft_dists[pos];
                        dd.count = 1u; dd.sampled_id = wid; dd.sampled_q = 1.0f; dd.q_top1 = q1;
                        dd.alt_id[0] = 0u; dd.alt_id[1] = 0u; dd.alt_id[2] = 0u; dd.alt_count = 0u;
                        dd.cands[0] = DFlashLogitCand{1.0f, wid};
                    }
                }
            } else {
                uint keep = (p.top_k > 0u && p.top_k < n_valid) ? p.top_k : n_valid;
                float sorted_v = ok_lane ? my_v : -FLT_MAX;
                uint sorted_id = ok_lane ? my_id : 0xFFFFFFFFu;
                $
                const float eff_temp = max(p.temperature * 0.85f, 1e-4f);
                const float inv_t = 1.0f / eff_temp;
                const float top_s = simd_broadcast(sorted_v, 0u);
                float w = (lane < keep) ? exp((sorted_v - top_s) * inv_t) : 0.0f;
                if (!is_finite(w)) w = 0.0f;
                const float sum_q = simd_sum(w);
                float prob = 0.0f;
                if (!(sum_q > 0.0f) || !is_finite(sum_q)) {
                    prob = (lane == 0u) ? 1.0f : 0.0f;
                    keep = 1u;
                } else {
                    prob = (lane < keep) ? (w * (1.0f / sum_q)) : 0.0f;
                    if (p.top_p >= 0.0f && p.top_p < 1.0f && keep > 1u) {
                        const float cum = simd_prefix_inclusive_sum(prob);
                        const uint hit_p = simd_min((lane < keep && cum >= p.top_p) ? (lane + 1u) : keep);
                        keep = max(1u, hit_p);
                        if (lane >= keep) prob = 0.0f;
                        const float renorm = simd_sum(prob);
                        if (!(renorm > 0.0f) || !is_finite(renorm)) {
                            prob = (lane == 0u) ? 1.0f : 0.0f;
                            keep = 1u;
                        } else {
                            prob = (lane < keep) ? (prob * (1.0f / renorm)) : 0.0f;
                        }
                    }
                }
                // Exact 52-bit unsigned fixed-point CDF draw (immune to FP32 mantissa truncation; uint2 for Metal 3.0 simd ops).
                ulong u52_raw = (lane == 0u) ? dfr_splitmix64_u52(rng_state) : 0ul;
                const uint2 u52_b = simd_broadcast(uint2(uint(u52_raw & 0xFFFFFFFFul), uint(u52_raw >> 32u)), 0u);
                const ulong u52 = (ulong(u52_b.y) << 32u) | ulong(u52_b.x);
                const ulong my_w52 = (lane < keep) ? dfr_prob_to_q52(prob) : 0ul;
                ulong acc_q52 = my_w52;
                for (ushort off = 1u; off < 32u; off <<= 1u) {
                    const uint2 cur2 = uint2(uint(acc_q52 & 0xFFFFFFFFul), uint(acc_q52 >> 32u));
                    const uint2 sh2 = simd_shuffle_up(cur2, off);
                    if (lane >= off) acc_q52 += (ulong(sh2.y) << 32u) | ulong(sh2.x);
                }
                const uint2 tot2 = simd_broadcast(uint2(uint(acc_q52 & 0xFFFFFFFFul), uint(acc_q52 >> 32u)), 31u);
                const ulong total_q52 = (ulong(tot2.y) << 32u) | ulong(tot2.x);
                const ulong u_hi = u52 >> 26u, u_lo = u52 & 0x3FFFFFFul;
                const ulong t_hi = total_q52 >> 26u, t_lo = total_q52 & 0x3FFFFFFul;
                const ulong thresh = u_hi * t_hi + ((u_hi * t_lo + u_lo * t_hi + ((u_lo * t_lo) >> 26u)) >> 26u);
                const uint last_pos = simd_max((lane < keep && my_w52 > 0ul) ? lane : 0u);
                const uint hit_i = simd_min((lane < keep && my_w52 > 0ul && thresh < acc_q52) ? lane : 32u);
                const uint chosen_i = (hit_i < keep) ? hit_i : last_pos;
                const uint chosen_id = simd_broadcast(sorted_id, ushort(chosen_i));
                const float chosen_q = simd_broadcast(prob, ushort(chosen_i));
                const float q_top1 = simd_broadcast(prob, 0u);
                if (lane == 0u) {
                    s_pred = int(chosen_id);
                    s_chosen[pos] = chosen_id;
                    out_token_ids[dst_idx] = int(chosen_id);
                }
                if (write_draft_dists) {
                    device DFlashDraftDist& dd = out_draft_dists[pos];
                    if (lane < keep) dd.cands[lane] = DFlashLogitCand{prob, sorted_id};
                    if (lane == 0u) {
                        dd.count = keep; dd.sampled_id = chosen_id; dd.sampled_q = chosen_q; dd.q_top1 = q_top1;
                        dd.alt_id[0] = 0u; dd.alt_id[1] = 0u; dd.alt_id[2] = 0u; dd.alt_count = 0u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
})K",
             name, K, R, RH, tg_v, v_build, dot, sort);
}

// ------------------------------------------------------------------------------------------------ library
std::string df_rest_name(int role, const DflashShapes& s) {
    switch (role) {
        case DFR_ATTN_P1: return F("g_df_attn_p1_q$_kv$_d$_w$$", s.Hq, s.Hkv, s.Dh, s.window, s.is_causal ? "_c" : "");
        case DFR_ATTN_P2: return F("g_df_attn_p2_q$_d$", s.Hq, s.Dh);
        case DFR_LMHEAD_A16: return F("g_df_lmhead_k$_a16", s.H);
        case DFR_LMHEAD_U: return F("g_df_lmhead_k$_u", s.H);
        case DFR_TOPK_P1_IDX: return F("g_df_topk_p1_idx_k$", s.top_k);
        case DFR_CAND_SELECT: return F("g_df_cand_select_r$_k$", s.R, s.top_k);
        default: break;
    }
    throw std::invalid_argument("kgen: unknown DFlash rest role");
}

bool dflash_rest_supported(const DflashShapes& s, std::string* why_not) {
    const char* bad = nullptr;
    if (s.H == 0 || s.H % 64 != 0) bad = "hidden size must be a positive multiple of 64";
    else if (s.Dh != kAttnD) bad = "head_dim must be 128";
    else if (s.Hq == 0 || s.Hkv == 0 || s.Hq % s.Hkv != 0) bad = "query heads must be a nonzero multiple of KV heads";
    else if (s.window == 0) bad = "sliding window must be positive";
    else if (s.R == 0) bad = "selector rank must be positive";
    else if (s.top_k == 0 || s.top_k > 32) bad = "top_k must be 1..32";
    if (bad != nullptr && why_not != nullptr) *why_not = bad;
    return bad == nullptr;
}

Library dflash_rest_library(const DflashShapes& s, std::string* why_not) {
    if (!dflash_rest_supported(s, why_not)) return {};
    Library out;
    std::vector<std::string> parts = {prelude(), dflash_helpers(), dflash_rest_helpers()};
    for (int role = 0; role < DFR_COUNT; ++role) {
        const std::string n = df_rest_name(role, s);
        std::string code;
        switch (role) {
            case DFR_ATTN_P1: code = df_attn_p1(n, s.Hq, s.Hkv, s.Dh, s.window, s.is_causal); break;
            case DFR_ATTN_P2: code = df_attn_combine(n, s.Hq, s.Dh); break;
            case DFR_LMHEAD_A16: code = df_lmhead_q4(n, s.H, true); break;
            case DFR_LMHEAD_U: code = df_lmhead_q4(n, s.H, false); break;
            case DFR_TOPK_P1_IDX: code = df_topk_p1_indexed(n, s.top_k); break;
            case DFR_CAND_SELECT: code = df_cand_select(n, s.R, s.top_k); break;
            default: break;
        }
        parts.push_back(std::move(code));
        out.kernels.push_back(n);
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
