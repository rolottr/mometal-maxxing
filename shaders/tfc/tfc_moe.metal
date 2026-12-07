// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 Sparse MoE.
// Preserves deterministic ascending expert-ID ordering, precise::exp softmax/sigmoid, and FP32 accumulation.
// Retires runtime string generation in src/kgen/kgen_moe.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"

using namespace metal;

#define MOE_UNROLL _Pragma("clang loop unroll(full)")

constant bool FC_MOE_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_MOE_D         [[function_constant(FC_DIM_D)]];
constant uint FC_MOE_E         [[function_constant(FC_NUM_EXPERTS)]];
constant uint FC_MOE_K         [[function_constant(FC_TOP_K)]];
constant uint FC_MOE_I         [[function_constant(FC_DIM_INTER)]];

struct TfcMoeRt { uint M; };

inline uint4 moe_ld16(const device uchar* p, bool a16) {
    if (a16) return *(const device uint4*)p;
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline uint2 moe_ld8(const device uchar* p, bool a16) {
    if (a16) return *(const device uint2*)p;
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

inline float moe_bf(const device uchar* p) {
    return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16u);
}

inline float4 moe_bf4(uint2 w) {
    return float4(as_type<float>(w.x << 16u), as_type<float>(w.x & 0xFFFF0000u),
                  as_type<float>(w.y << 16u), as_type<float>(w.y & 0xFFFF0000u));
}

inline float moe_dot8bf(uint4 w, uint4 xu) {
    const float4 p = fma(moe_bf4(w.xy), float4(as_type<half4>(xu.xy)),
                         moe_bf4(w.zw) * float4(as_type<half4>(xu.zw)));
    return (p.x + p.y) + (p.z + p.w);
}

inline float moe_silu(float x) { return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f; }

inline float moe_dot32(uint4 uq, const thread half4* xv) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    MOE_UNROLL for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        acc0 = fma(float4(h0.x, h1.x, h2.x, h3.x), float4(xv[2u * t]), acc0);
        acc1 = fma(float4(h0.y, h1.y, h2.y, h3.y), float4(xv[2u * t + 1u]), acc1);
    }
    const float4 s = acc0 + acc1;
    return (s.x + s.y) + (s.z + s.w);
}

// ============================================================================
// 1. Router GEMV (1..8 rows) & Router Tiled GEMM (any M)
// ============================================================================
kernel void tfc_moe_router1(
    const device uchar* WR [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       L  [[buffer(2)]],
    constant TfcMoeRt&  rt [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint RT = 2u, MR = 8u;
    const uint D = FC_MOE_D, E = FC_MOE_E, KQ = D >> 2u;
    const uint M = rt.M, e0 = tgid * RT;
    float acc[RT][MR];
    MOE_UNROLL for (uint r = 0u; r < RT; ++r)
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) acc[r][m] = 0.0f;

    for (uint st = 0u; st < KQ / 256u; ++st) {
        const uint k = sg * KQ + st * 256u + lane * 8u;
        uint4 wv[RT];
        MOE_UNROLL for (uint r = 0u; r < RT; ++r) wv[r] = moe_ld16(WR + (ulong(e0 + r) * D + k) * 2u, FC_MOE_ALIGNED16);
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const uint4 xu = *(const device uint4*)(X + ulong(m) * D + k);
                MOE_UNROLL for (uint r = 0u; r < RT; ++r) acc[r][m] += moe_dot8bf(wv[r], xu);
            }
        }
    }
    threadgroup float red[4][RT][MR];
    MOE_UNROLL for (uint r = 0u; r < RT; ++r) {
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float v = simd_sum(acc[r][m]);
                if (lane == 0u) red[sg][r][m] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RT * MR) {
        const uint r = tid / MR, m = tid % MR;
        if (m < M) L[ulong(m) * E + e0 + r] = (red[0][r][m] + red[1][r][m]) + (red[2][r][m] + red[3][r][m]);
    }
}

kernel void tfc_moe_routert(
    const device uchar* WR [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       L  [[buffer(2)]],
    constant TfcMoeRt&  rt [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BK = 32u;
    const uint D = FC_MOE_D, E = FC_MOE_E;
    const uint M = rt.M, m0 = tgid.y * 32u, e0 = tgid.x * 64u;
    threadgroup float sA[32][BK];
    threadgroup float sB[64][BK];
    const uint sg_m = (sg >> 1u) * 16u, sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    MOE_UNROLL for (uint i = 0u; i < 2u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = (m0 + ar) < M;
    const device half* xr = X + ulong(aok ? (m0 + ar) : 0u) * D + ac;
    const uint br = tid >> 1u, bc = (tid & 1u) * 16u;
    const device uchar* wr = WR + (ulong(e0 + br) * D + bc) * 2u;
    for (uint k0 = 0u; k0 < D; k0 += BK) {
        const uint4 xu = aok ? *(const device uint4*)(xr + k0) : uint4(0u);
        *(threadgroup float4*)(&sA[ar][ac])      = float4(as_type<half4>(xu.xy));
        *(threadgroup float4*)(&sA[ar][ac + 4u]) = float4(as_type<half4>(xu.zw));
        const uint4 w0 = moe_ld16(wr + k0 * 2u, FC_MOE_ALIGNED16);
        const uint4 w1 = moe_ld16(wr + k0 * 2u + 16u, FC_MOE_ALIGNED16);
        *(threadgroup float4*)(&sB[br][bc])       = moe_bf4(w0.xy);
        *(threadgroup float4*)(&sB[br][bc + 4u])  = moe_bf4(w0.zw);
        *(threadgroup float4*)(&sB[br][bc + 8u])  = moe_bf4(w1.xy);
        *(threadgroup float4*)(&sB[br][bc + 12u]) = moe_bf4(w1.zw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a[2], b[4];
            MOE_UNROLL for (uint i = 0u; i < 2u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], BK);
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[sg_n + 8u * j][kk], BK, ulong2(0, 0), true);
            MOE_UNROLL for (uint i = 0u; i < 2u; ++i)
                MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
        const uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < M) {
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j)
                *(device float2*)(L + ulong(gm) * E + e0 + sg_n + 8u * j + fn) =
                    float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
        }
    }
}

// ============================================================================
// 2. Top-K Router Selection + Shared Gate Sigmoid (deterministic ascending IDs)
// ============================================================================
template <uint EPL_CAP, uint K_CAP>
kernel void tfc_moe_topk_impl(
    const device float* L  [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    const device uchar* SW [[buffer(2)]],
    const device uchar* SS [[buffer(3)]],
    const device uchar* SB [[buffer(4)]],
    device uint*  IDX [[buffer(5)]],
    device float* WT  [[buffer(6)]],
    device float* SG  [[buffer(7)]],
    constant TfcMoeRt& rt [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_MOE_D, E = FC_MOE_E, K = FC_MOE_K, EPL = E >> 5u, G = D >> 6u;
    const uint m = tgid * 4u + sg;
    if (m >= rt.M) return;
    float v[EPL_CAP];
    MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j)
        v[j] = (j < EPL) ? L[ulong(m) * E + j * 32u + lane] : -INFINITY;

    uint  sel_i[K_CAP];
    float sel_v[K_CAP];
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < K) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j)
                if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint  oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            sel_i[t] = bi;
            sel_v[t] = bv;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j)
                if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
        } else {
            sel_i[t] = 0xFFFFFFFFu;
            sel_v[t] = -INFINITY;
        }
    }
    uint  my_i = 0u;
    float my_v = 0.0f;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) if (t < K && lane == t) { my_i = sel_i[t]; my_v = sel_v[t]; }
    uint rank = 0u;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) if (t < K) rank += (sel_i[t] < my_i) ? 1u : 0u;
    const float ex = (lane < K) ? precise::exp(my_v - sel_v[0]) : 0.0f;
    const float tot = simd_sum(ex);
    if (lane < K) {
        IDX[ulong(m) * K + rank] = my_i;
        WT[ulong(m) * K + rank] = ex / tot;
    }
    float acc = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        const uint4 q0 = moe_ld16(SW + g * 32u, FC_MOE_ALIGNED16);
        const uint4 q1 = moe_ld16(SW + g * 32u + 16u, FC_MOE_ALIGNED16);
        const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
        const device half4* xp = (const device half4*)(X + ulong(m) * D + g * 64u);
        half4 xv[16];
        float xs = 0.0f;
        MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
            const half4 h = xp[j];
            xv[j] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        acc += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
    }
    const float z = simd_sum(acc);
    if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
}

#define INST_MOE_TOPK(EPL, K) \
    template [[host_name("tfc_moe_topk_epl" #EPL "_k" #K)]] \
    kernel void tfc_moe_topk_impl<EPL##u, K##u>(const device float*, const device half*, const device uchar*, const device uchar*, const device uchar*, device uint*, device float*, device float*, constant TfcMoeRt&, uint, uint, uint)

INST_MOE_TOPK(2, 4); INST_MOE_TOPK(2, 8); INST_MOE_TOPK(2, 16);
INST_MOE_TOPK(4, 4); INST_MOE_TOPK(4, 8); INST_MOE_TOPK(4, 16);
INST_MOE_TOPK(8, 4); INST_MOE_TOPK(8, 8); INST_MOE_TOPK(8, 16);
#undef INST_MOE_TOPK

// ============================================================================
// 3. Bucket Sort (1024-thread primary + 512-thread Apple7/8 fallback, BM=8/32/64)
// ============================================================================
template <uint BM, uint TG>
kernel void tfc_moe_sort_impl(
    const device uint* IDX [[buffer(0)]],
    device uint*  SORTED   [[buffer(1)]],
    device uint4* ITEMS    [[buffer(2)]],
    device uint*  NIT      [[buffer(3)]],
    device uint*  CNT      [[buffer(4)]],
    constant TfcMoeRt& rt  [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NSG = TG / 32u;
    const uint E = FC_MOE_E, K = FC_MOE_K, Q = TG / E;
    threadgroup uint s_idx[4096];
    threadgroup uint s_cq[TG];
    threadgroup uint s_t[NSG], s_c[NSG];
    threadgroup uint s_off[256];
    const uint M = rt.M, S = M * K, SW = S >> 2u;
    for (uint i = tid; i < SW; i += TG) {
        const uint4 v = ((const device uint4*)IDX)[i];
        s_idx[i] = v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tid % E, q = tid / E;
    const uint qw = (SW + Q - 1u) / Q, lo = min(SW, q * qw), hi = min(SW, lo + qw);
    const uint pat = e * 0x01010101u;
    uint c = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        c += popcount(~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu));
    }
    s_cq[q * E + e] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0u, ch = 0u;
    if (tid < E) {
        for (uint qq = 0u; qq < Q; ++qq) tot += s_cq[qq * E + tid];
    } else if (tid == E) {
        tot = M;
    }
    if (tid <= E) ch = (tot + BM - 1u) / BM;
    const uint pt = simd_prefix_exclusive_sum(tot), pc = simd_prefix_exclusive_sum(ch);
    if (lane == 31u) { s_t[sg] = pt + tot; s_c[sg] = pc + ch; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint a = (lane < NSG) ? s_t[lane] : 0u, b = (lane < NSG) ? s_c[lane] : 0u;
        const uint ea = simd_prefix_exclusive_sum(a), eb = simd_prefix_exclusive_sum(b);
        if (lane < NSG) { s_t[lane] = ea; s_c[lane] = eb; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off = s_t[sg] + pt, ioff = s_c[sg] + pc;
    if (tid <= E) {
        CNT[tid] = tot;
        CNT[E + 1u + tid] = off;
        for (uint j = 0u; j < ch; ++j) ITEMS[ioff + j] = uint4(tid, off + j * BM, min(BM, tot - j * BM), 0u);
        if (tid < E) s_off[tid] = off;
        else NIT[0] = ioff + ch;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = s_off[e];
    for (uint qq = 0u; qq < q; ++qq) pos += s_cq[qq * E + e];
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        uint z = ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu);
        while (z != 0u) {
            SORTED[pos++] = i * 4u + (ctz(z) >> 3u);
            z &= z - 1u;
        }
    }
    for (uint i = tid; i < M; i += TG) SORTED[S + i] = S + i;
}

template [[host_name("tfc_moe_sort_bm8")]]        kernel void tfc_moe_sort_impl<8u,  1024u>(const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm32")]]       kernel void tfc_moe_sort_impl<32u, 1024u>(const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm8_tg512")]]  kernel void tfc_moe_sort_impl<8u,  512u> (const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm32_tg512")]] kernel void tfc_moe_sort_impl<32u, 512u> (const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);

template <uint TG>
kernel void tfc_moe_sort_bm64_impl(
    const device uint* IDX [[buffer(0)]],
    device uint*  SORTED   [[buffer(1)]],
    device uint4* ITEMS    [[buffer(2)]],
    device uint*  NIT      [[buffer(3)]],
    device uint*  CNT      [[buffer(4)]],
    constant TfcMoeRt& rt  [[buffer(5)]],
    device uint4* ITEMS_S  [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NSG = TG / 32u, BM = 64u, SMALL = 32u;
    const uint E = FC_MOE_E, K = FC_MOE_K, Q = TG / E;
    threadgroup uint s_idx[4096];
    threadgroup uint s_cq[TG];
    threadgroup uint s_t[NSG], s_c[NSG], s_s[NSG];
    threadgroup uint s_off[256];
    const uint M = rt.M, S = M * K, SW = S >> 2u;
    for (uint i = tid; i < SW; i += TG) {
        const uint4 v = ((const device uint4*)IDX)[i];
        s_idx[i] = v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tid % E, q = tid / E;
    const uint qw = (SW + Q - 1u) / Q, lo = min(SW, q * qw), hi = min(SW, lo + qw);
    const uint pat = e * 0x01010101u;
    uint c = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        c += popcount(~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu));
    }
    s_cq[q * E + e] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0u, ch = 0u, chs = 0u;
    if (tid < E) {
        for (uint qq = 0u; qq < Q; ++qq) tot += s_cq[qq * E + tid];
    }
    if (tid <= E) {
        const uint r = tot % BM;
        ch = tot / BM + (r > SMALL ? 1u : 0u);
        chs = (r != 0u && r <= SMALL) ? 1u : 0u;
    }
    const uint pt = simd_prefix_exclusive_sum(tot), pc = simd_prefix_exclusive_sum(ch), ps = simd_prefix_exclusive_sum(chs);
    if (lane == 31u) { s_t[sg] = pt + tot; s_c[sg] = pc + ch; s_s[sg] = ps + chs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint a = (lane < NSG) ? s_t[lane] : 0u, b = (lane < NSG) ? s_c[lane] : 0u;
        const uint ea = simd_prefix_exclusive_sum(a), eb = simd_prefix_exclusive_sum(b);
        if (lane < NSG) { s_t[lane] = ea; s_c[lane] = eb; }
        const uint cs = (lane < NSG) ? s_s[lane] : 0u, ecs = simd_prefix_exclusive_sum(cs);
        if (lane < NSG) s_s[lane] = ecs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off = s_t[sg] + pt, ioff = s_c[sg] + pc;
    if (tid <= E) {
        CNT[tid] = tot;
        CNT[E + 1u + tid] = off;
        for (uint j = 0u; j < ch; ++j) ITEMS[ioff + j] = uint4(tid, off + j * BM, min(BM, tot - j * BM), 0u);
        const uint ioffs = s_s[sg] + ps;
        if (chs != 0u) ITEMS_S[ioffs] = uint4(tid, off + (tot / BM) * BM, tot % BM, 0u);
        if (tid == E) NIT[1] = ioffs + chs;
        if (tid < E) s_off[tid] = off;
        else NIT[0] = ioff + ch;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = s_off[e];
    for (uint qq = 0u; qq < q; ++qq) pos += s_cq[qq * E + e];
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        uint z = ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu);
        while (z != 0u) {
            SORTED[pos++] = i * 4u + (ctz(z) >> 3u);
            z &= z - 1u;
        }
    }
    for (uint i = tid; i < M; i += TG) SORTED[S + i] = S + i;
}

template [[host_name("tfc_moe_sort_bm64")]]       kernel void tfc_moe_sort_bm64_impl<1024u>(const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, device uint4*, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm64_tg512")]] kernel void tfc_moe_sort_bm64_impl<512u> (const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, device uint4*, uint, uint, uint);

// ============================================================================
// 4. Decode Path (GU1 & DN1)
// ============================================================================
kernel void tfc_moe_gu1(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* IDX [[buffer(13)]], device half* MID [[buffer(14)]],
    constant TfcMoeRt& rt [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint R = 2u;
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, KW = D >> 3u, G = D >> 6u;
    const ulong EW = ulong(I) * KW * 4u, ES = ulong(I) * G * 2u;
    const uint slot = tgid.y, S = rt.M * KT;
    const bool sh = slot >= S;
    const uint m = sh ? (slot - S) : (slot / KT), e = sh ? 0u : IDX[slot];
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;

    const uint o0 = (tgid.x * 4u + sg) * R;
    const device half* xr = X + ulong(m) * D;
    float ag[R] = {0.0f, 0.0f}, au[R] = {0.0f, 0.0f};
    for (uint it = 0u; it < KW / 128u; ++it) {
        const uint wi = it * 128u + lane * 4u, g = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(xr + wi * 8u);
        MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 h = xp[j]; xv[j] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        MOE_UNROLL for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            const uint4 qg = moe_ld16(W_G + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
            const uint4 qu = moe_ld16(W_U + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            ag[r] = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag[r]));
            au[r] = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au[r]));
        }
    }
    MOE_UNROLL for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[ulong(slot) * I + o0 + r] = tfc_clamp_h(moe_silu(gv) * uv);
    }
}

template <uint NP_CAP, uint SMID_CAP>
kernel void tfc_moe_dn1_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* IDX [[buffer(7)]], const device float* WT [[buffer(8)]],
    const device float* SGT [[buffer(9)]], device float* Y [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, KW = I >> 3u, G = I >> 6u;
    const uint LPR = I >> 5u, RPP = 32u / LPR, R_EFF = max(2u, RPP), NP = R_EFF / RPP;
    const ulong EW = ulong(D) * KW * 4u, ES = ulong(D) * G * 2u;
    const uint m = tgid.y, S = rt.M * KT;
    threadgroup half smid[SMID_CAP];
    const uint i8 = I >> 3u;
    for (uint i = tid; i < (KT + 1u) * i8; i += 128u) {
        const uint j = i / i8, c = i % i8;
        const uint slot = (j < KT) ? (m * KT + j) : (S + m);
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + ulong(slot) * I + c * 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * 4u + sg) * R_EFF;
    float acc[NP_CAP];
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) acc[p] = 0.0f;
    for (uint j = 0u; j <= KT; ++j) {
        const bool sh = (j == KT);
        const uint e = sh ? 0u : IDX[ulong(m) * KT + j];
        const float wj = sh ? SGT[m] : WT[ulong(m) * KT + j];
        const device uchar* W_D = sh ? WSD : WD + ulong(e) * EW;
        const device uchar* S_D = sh ? SSD : SD + ulong(e) * ES;
        const device uchar* B_D = sh ? BSD : BD + ulong(e) * ES;
        half4 xv[8];
        float xs = 0.0f;
        const threadgroup half4* xp = (const threadgroup half4*)(smid + j * I + hl * 32u);
        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
            const half4 h = xp[t]; xv[t] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
            if (p < NP) {
                const ulong o = ob + p * RPP + sub;
                const uint4 uq = moe_ld16(W_D + (o * KW + hl * 4u) * 4u, FC_MOE_ALIGNED16);
                const float sc = moe_bf(S_D + (o * G + (hl >> 1u)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1u)) * 2u);
                acc[p] = fma(wj, fma(sc, moe_dot32(uq, xv), bi * xs), acc[p]);
            }
        }
    }
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
        if (p < NP) {
            float v = acc[p];
            for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
            if (hl == 0u) Y[ulong(m) * D + ob + p * RPP + sub] = v;
        }
    }
}

template [[host_name("tfc_moe_dn1_np1_s4608")]] kernel void tfc_moe_dn1_impl<1u, 4608u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dn1_np1")]] kernel void tfc_moe_dn1_impl<1u, 12288u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dn1_np2")]] kernel void tfc_moe_dn1_impl<2u, 12288u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, uint2, uint, uint, uint);

// ============================================================================
// 5. Grouped 32-Row Tiled GEMM (GUT & DNT)
// ============================================================================
#define MOE_DEQUANT32(WQ, DST) do { \
    const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
    const uint _ws[4] = {(WQ).x, (WQ).y, (WQ).z, (WQ).w}; \
    MOE_UNROLL for (uint _w = 0u; _w < 4u; ++_w) { \
        const uint _u = _ws[_w]; \
        const half2 _h0 = fma(as_type<half2>(( _u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h1 = fma(as_type<half2>(((_u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h2 = fma(as_type<half2>(((_u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h3 = fma(as_type<half2>(((_u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        (DST)[2u * _w]      = half4(_h0.x, _h1.x, _h2.x, _h3.x); \
        (DST)[2u * _w + 1u] = half4(_h0.y, _h1.y, _h2.y, _h3.y); \
    } \
} while (0)

kernel void tfc_moe_gut(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant TfcMoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BK = 32u, BNW = 64u;
    const uint KD = FC_MOE_D, N = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * BNW;
    const bool sh = e >= E;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const bool is_u = tid >= BNW;
    const device uchar* W_ = is_u ? W_U : W_G;
    const device uchar* S_ = is_u ? S_U : S_G;
    const device uchar* B_ = is_u ? B_U : B_G;
    const ulong wrow = n0 + (tid % BNW);
    const device uchar* wp = W_ + wrow * (KW * 4u);
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = ar < cnt;
    const uint S = rt.M * KT;
    uint arow = 0u;
    if (aok) { const uint sl = SORTED[p0 + ar]; arow = (sl < S) ? (sl / KT) : (sl - S); }
    const device half* ap = X + ulong(arow) * KD + ac;

    threadgroup half sA[BM][BK];
    threadgroup half sB[128][BK];
    const uint nrb = (cnt + 7u) >> 3u;
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 wq = moe_ld16(wp, FC_MOE_ALIGNED16);
    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa = aok ? *(const device uint4*)ap : uint4(0u);
    { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = moe_ld16(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
        xa = aok ? *(const device uint4*)(ap + k1) : uint4(0u);
        MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 bm[4];
            simdgroup_load(bm[0], &sB[sg * 16u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[1], &sB[sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[2], &sB[BNW + sg * 16u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[3], &sB[BNW + sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
            MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                if (rb < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb * 8u][kk], BK);
                    MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            wq = moe_ld16(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
            sc = moe_bf(sp + (k2 >> 6u) * 2u);
            bi = moe_bf(bp + (k2 >> 6u) * 2u);
            xa = aok ? *(const device uint4*)(ap + k2) : uint4(0u);
        }
        MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 bm[4];
            simdgroup_load(bm[0], &sB[sg * 16u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[1], &sB[sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[2], &sB[BNW + sg * 16u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[3], &sB[BNW + sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
            MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                if (rb < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb * 8u][kk], BK);
                    MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                }
            }
        }
        if (nxt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
        const uint r = rb * 8u + fm;
        if (rb < nrb && r < cnt) {
            device half* yr = MID + ulong(p0 + r) * N;
            MOE_UNROLL for (uint c = 0u; c < 2u; ++c) {
                const uint col = n0 + sg * 16u + 8u * c + fn;
                const float g0 = acc[rb][c].thread_elements()[0], g1 = acc[rb][c].thread_elements()[1];
                const float u0 = acc[rb][2u + c].thread_elements()[0], u1 = acc[rb][2u + c].thread_elements()[1];
                *(device half2*)(yr + col) = half2(tfc_clamp_h(moe_silu(g0) * u0), tfc_clamp_h(moe_silu(g1) * u1));
            }
        }
    }
}

kernel void tfc_moe_dnt(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    constexpr uint BM = 32u, BK = 32u, BNW = 128u;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * BNW;
    const bool sh = e >= E;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const ulong wrow = n0 + tid;
    const device uchar* wp = W_ + wrow * (KW * 4u);
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = ar < cnt;
    const device half* ap = MID + ulong(aok ? (p0 + ar) : p0) * KD + ac;

    threadgroup half sA[BM][BK];
    threadgroup half sB[128][BK];
    const uint nrb = (cnt + 7u) >> 3u;
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 wq = moe_ld16(wp, FC_MOE_ALIGNED16);
    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa = aok ? *(const device uint4*)ap : uint4(0u);
    { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = moe_ld16(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
        xa = aok ? *(const device uint4*)(ap + k1) : uint4(0u);
        MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 bm[4];
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg * 32u + 8u * j][kk], BK, ulong2(0, 0), true);
            MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                if (rb < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb * 8u][kk], BK);
                    MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            wq = moe_ld16(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
            sc = moe_bf(sp + (k2 >> 6u) * 2u);
            bi = moe_bf(bp + (k2 >> 6u) * 2u);
            xa = aok ? *(const device uint4*)(ap + k2) : uint4(0u);
        }
        MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 bm[4];
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg * 32u + 8u * j][kk], BK, ulong2(0, 0), true);
            MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                if (rb < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb * 8u][kk], BK);
                    MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                }
            }
        }
        if (nxt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
        const uint r = rb * 8u + fm;
        if (rb < nrb && r < cnt) {
            device half* yr = SO + ulong(SORTED[p0 + r]) * N;
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j)
                *(device half2*)(yr + n0 + sg * 32u + 8u * j + fn) =
                    half2(tfc_clamp_h(acc[rb][j].thread_elements()[0]), tfc_clamp_h(acc[rb][j].thread_elements()[1]));
        }
    }
}
#undef MOE_DEQUANT32

// ============================================================================
// 6. Grouped 64-Row Double-Buffered Tiled GEMM (GUT64 & DNT64)
// ============================================================================
#define MOE_T64_STORE(ST) do { \
    const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
    threadgroup half4* d = (threadgroup half4*)(&sB[(ST)][lr][lc]); \
    MOE_UNROLL for (uint w = 0u; w < 2u; ++w) { \
        const uint u = (w == 0u) ? wq.x : wq.y; \
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x); \
        d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y); \
    } \
    threadgroup uint4* a4 = (threadgroup uint4*)(&sA[(ST)][lr][lc]); \
    a4[0] = xa0; a4[1] = xa1; \
} while (0)

#define MOE_T64_COMPUTE(ST, BROW_EXPR) do { \
    if (nrb == 4u) { \
        MOE_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a[4], bm[4]; \
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[(ST)][(BROW_EXPR)][kk], 32u, ulong2(0, 0), true); \
            MOE_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  &sA[(ST)][sg_m + 8u * i][kk], 32u); \
            MOE_UNROLL for (uint i = 0u; i < 4u; ++i) \
                MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
        } \
    } else if (nrb != 0u) { \
        MOE_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 bm[4]; \
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[(ST)][(BROW_EXPR)][kk], 32u, ulong2(0, 0), true); \
            MOE_UNROLL for (uint i = 0u; i < 4u; ++i) { \
                if (i < nrb) { \
                    simdgroup_half8x8 a; \
                    simdgroup_load(a, &sA[(ST)][sg_m + 8u * i][kk], 32u); \
                    MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a, bm[j], acc[i][j]); \
                } \
            } \
        } \
    } \
} while (0)

kernel void tfc_moe_gut64(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant TfcMoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint KD = FC_MOE_D, N = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const bool is_u = lr >= 32u;
    const device uchar* W_ = is_u ? W_U : W_G;
    const device uchar* S_ = is_u ? S_U : S_G;
    const device uchar* B_ = is_u ? B_U : B_G;
    const ulong wrow = tgid.x * 32u + (lr & 31u);
    const bool aok = lr < cnt;
    const uint S = rt.M * KT;
    uint arow = 0u;
    if (aok) { const uint sl = sh ? (p0 + lr) : SORTED[p0 + lr]; arow = (sl < S) ? (sl / KT) : (sl - S); }
    const device half* ap = X + ulong(arow) * KD + lc;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 16u;
    const device uchar* wp = W_ + wrow * (KW * 4u) + (lc >> 1u);
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
    const uint nrb = (cnt > sg_m) ? min(4u, (cnt - sg_m + 7u) >> 3u) : 0u;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 wq = moe_ld8(wp, FC_MOE_ALIGNED16);
    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
    MOE_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = moe_ld8(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        MOE_T64_COMPUTE(0u, sg_n + (j & 1u) * 8u + (j >> 1u) * 32u);
        MOE_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            wq = moe_ld8(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
            sc = moe_bf(sp + (k2 >> 6u) * 2u);
            bi = moe_bf(bp + (k2 >> 6u) * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        MOE_T64_COMPUTE(1u, sg_n + (j & 1u) * 8u + (j >> 1u) * 32u);
        if (nxt) {
            MOE_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg_m + 8u * i + fm;
        if (i < nrb && r < cnt) {
            device half* yr = MID + ulong(p0 + r) * N;
            MOE_UNROLL for (uint c = 0u; c < 2u; ++c) {
                const uint col = tgid.x * 32u + sg_n + 8u * c + fn;
                const float g0 = acc[i][c].thread_elements()[0], g1 = acc[i][c].thread_elements()[1];
                const float u0 = acc[i][2u + c].thread_elements()[0], u1 = acc[i][2u + c].thread_elements()[1];
                *(device half2*)(yr + col) = half2(tfc_clamp_h(moe_silu(g0) * u0), tfc_clamp_h(moe_silu(g1) * u1));
            }
        }
    }
}

kernel void tfc_moe_dnt64(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const ulong wrow = tgid.x * 64u + lr;
    const bool aok = lr < cnt;
    const device half* ap = MID + ulong(aok ? (p0 + lr) : p0) * KD + lc;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const device uchar* wp = W_ + wrow * (KW * 4u) + (lc >> 1u);
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
    const uint nrb = (cnt > sg_m) ? min(4u, (cnt - sg_m + 7u) >> 3u) : 0u;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 wq = moe_ld8(wp, FC_MOE_ALIGNED16);
    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
    MOE_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = moe_ld8(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        MOE_T64_COMPUTE(0u, sg_n + 8u * j);
        MOE_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            wq = moe_ld8(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
            sc = moe_bf(sp + (k2 >> 6u) * 2u);
            bi = moe_bf(bp + (k2 >> 6u) * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        MOE_T64_COMPUTE(1u, sg_n + 8u * j);
        if (nxt) {
            MOE_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg_m + 8u * i + fm;
        if (i < nrb && r < cnt) {
            device half* yr = SO + ulong(sh ? (p0 + r) : SORTED[p0 + r]) * N + tgid.x * 64u + sg_n;
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j)
                *(device half2*)(yr + 8u * j + fn) =
                    half2(tfc_clamp_h(acc[i][j].thread_elements()[0]), tfc_clamp_h(acc[i][j].thread_elements()[1]));
        }
    }
}
#undef MOE_T64_STORE
#undef MOE_T64_COMPUTE

// ============================================================================
// 7. Grouped GEMV Path (GUV & DNV, 9..96 rows) & Deterministic Reduce
// ============================================================================
kernel void tfc_moe_guv(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant TfcMoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint R = 2u, MR = 8u;
    const uint D = FC_MOE_D, I = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, KW = D >> 3u, G = D >> 6u;
    const ulong EW = ulong(I) * KW * 4u, ES = ulong(I) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, S = rt.M * KT;
    const bool sh = e >= E;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;

    const device half* xr[MR];
    MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
        uint tok = 0u;
        if (m < cnt) { const uint sl = SORTED[p0 + m]; tok = (sl < S) ? (sl / KT) : (sl - S); }
        xr[m] = X + ulong(tok) * D;
    }
    const uint o0 = (tgid.x * 4u + sg) * R;
    float ag[R][MR], au[R][MR];
    MOE_UNROLL for (uint r = 0u; r < R; ++r)
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) { ag[r][m] = 0.0f; au[r][m] = 0.0f; }

    for (uint it = 0u; it < KW / 128u; ++it) {
        const uint wi = it * 128u + lane * 4u, g = wi >> 3u;
        uint4 qg[R], qu[R];
        float scg[R], big[R], scu[R], biu[R];
        MOE_UNROLL for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            qg[r] = moe_ld16(W_G + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
            qu[r] = moe_ld16(W_U + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
            scg[r] = moe_bf(S_G + (o * G + g) * 2u); big[r] = moe_bf(B_G + (o * G + g) * 2u);
            scu[r] = moe_bf(S_U + (o * G + g) * 2u); biu[r] = moe_bf(B_U + (o * G + g) * 2u);
        }
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < cnt) {
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(xr[m] + wi * 8u);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    const half4 h = xp[j]; xv[j] = h;
                    xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                }
                MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                    ag[r][m] = fma(scg[r], moe_dot32(qg[r], xv), fma(big[r], xs, ag[r][m]));
                    au[r][m] = fma(scu[r], moe_dot32(qu[r], xv), fma(biu[r], xs, au[r][m]));
                }
            }
        }
    }
    MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
        if (m < cnt) {
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const float gv = simd_sum(ag[r][m]), uv = simd_sum(au[r][m]);
                if (lane == 0u) MID[ulong(p0 + m) * I + o0 + r] = tfc_clamp_h(moe_silu(gv) * uv);
            }
        }
    }
}

template <uint NP_CAP, uint SMID_CAP>
kernel void tfc_moe_dnv_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    constexpr uint MR = 8u;
    const uint D = FC_MOE_D, I = FC_MOE_I, E = FC_MOE_E, KW = I >> 3u, G = I >> 6u;
    const uint LPR = I >> 5u, RPP = 32u / LPR, R_EFF = max(4u, RPP), NP = R_EFF / RPP;
    const ulong EW = ulong(D) * KW * 4u, ES = ulong(D) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const device uchar* W_D = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_D = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_D = sh ? BSD : BD + ulong(e) * ES;

    threadgroup half smid[SMID_CAP];
    for (uint i = tid; i < cnt * (I >> 3u); i += 128u)
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + ulong(p0) * I + i * 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * 4u + sg) * R_EFF;
    float acc[NP_CAP][MR];
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
        if (p < NP) {
            const ulong o = ob + p * RPP + sub;
            const uint4 uq = moe_ld16(W_D + (o * KW + hl * 4u) * 4u, FC_MOE_ALIGNED16);
            const float sc = moe_bf(S_D + (o * G + (hl >> 1u)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1u)) * 2u);
            MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                acc[p][m] = 0.0f;
                if (m < cnt) {
                    half4 xv[8];
                    float xs = 0.0f;
                    const threadgroup half4* xp = (const threadgroup half4*)(smid + m * I + hl * 32u);
                    MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
                        const half4 h = xp[t]; xv[t] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[p][m] = fma(sc, moe_dot32(uq, xv), bi * xs);
                }
            }
        }
    }
    MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
        if (m < cnt) {
            device half* yr = SO + ulong(SORTED[p0 + m]) * D;
            MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
                if (p < NP) {
                    float v = acc[p][m];
                    for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
                    if (hl == 0u) yr[ob + p * RPP + sub] = tfc_clamp_h(v);
                }
            }
        }
    }
}

template [[host_name("tfc_moe_dnv_np1_s4096")]] kernel void tfc_moe_dnv_impl<1u, 4096u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np2_s4096")]] kernel void tfc_moe_dnv_impl<2u, 4096u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np1")]] kernel void tfc_moe_dnv_impl<1u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np2")]] kernel void tfc_moe_dnv_impl<2u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np4")]] kernel void tfc_moe_dnv_impl<4u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);

kernel void tfc_moe_reduce(
    const device half4* SO  [[buffer(0)]],
    const device float* WT  [[buffer(1)]],
    const device float* SGT [[buffer(2)]],
    device float4*      Y   [[buffer(3)]],
    constant TfcMoeRt&  rt  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D4 = FC_MOE_D >> 2u, KT = FC_MOE_K;
    const uint i = gid.x, m = gid.y;
    if (i >= D4 || m >= rt.M) return;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < KT; ++k) acc = fma(float4(WT[ulong(m) * KT + k]), float4(SO[(ulong(m) * KT + k) * D4 + i]), acc);
    acc = fma(float4(SGT[m]), float4(SO[(ulong(rt.M) * KT + m) * D4 + i]), acc);
    Y[ulong(m) * D4 + i] = acc;
}
