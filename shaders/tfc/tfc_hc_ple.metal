// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 HyperConnections & PLE projections.
// Retires runtime string generation in src/kgen/kgen_hc.cpp and src/kgen/kgen_ple.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"

using namespace metal;

#define HC_UNROLL _Pragma("clang loop unroll(full)")

constant bool FC_HP_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant bool FC_HP_COMBINE   [[function_constant(FC_ADD_RESIDUAL)]];
constant uint FC_HP_DIM_D     [[function_constant(FC_DIM_D)]];
constant uint FC_HP_DIM_N     [[function_constant(FC_DIM_N)]];   // R for HC, N for PLE
constant uint FC_HP_DIM_K     [[function_constant(FC_DIM_K)]];   // K for PLE
constant uint FC_HP_HC        [[function_constant(FC_HC_BRANCHES)]];
constant uint FC_HP_GROUP_SIZE [[function_constant(FC_GROUP_SIZE)]];

struct TfcHpQmmParams { uint M; uint N; uint K; uint add_residual; };

inline uint hc_ld32u(const device uchar* p) { return as_type<uint>(uchar4(*(const device packed_uchar4*)p)); }
inline float hc_bf(const device uchar* p) { return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16u); }
inline float4 hc_bf4(const device uchar* p) {
    const uint a = hc_ld32u(p), b = hc_ld32u(p + 4u);
    return float4(as_type<float>(a << 16u), as_type<float>(a & 0xFFFF0000u), as_type<float>(b << 16u), as_type<float>(b & 0xFFFF0000u));
}
inline float4 hc_bf4_u2(uint2 w) {
#if __METAL_VERSION__ >= 310
    return float4(as_type<bfloat4>(w));
#else
    return float4(as_type<float>(w.x << 16u), as_type<float>(w.x & 0xFFFF0000u),
                  as_type<float>(w.y << 16u), as_type<float>(w.y & 0xFFFF0000u));
#endif
}
inline half4 hc_bf4_h4(uint2 w) { return half4(hc_bf4_u2(w)); }
inline float4 hc_nib_lo(uint w) { return float4(uint4(w, w >> 4u, w >> 8u, w >> 12u) & 15u); }
inline float4 hc_nib_hi(uint w) { return float4(uint4(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & 15u); }
inline void hc_u8h(uint u, thread half4& lo, thread half4& hi) {
    const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    lo = half4(h0.x, h1.x, h2.x, h3.x);
    hi = half4(h0.y, h1.y, h2.y, h3.y);
}
inline float hc_silu(float x) { return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f; }
inline float hc_sigmoid(float x) { if (x <= -80.0f) return 0.0f; if (x >= 80.0f) return 1.0f; return 1.0f / (1.0f + exp(-x)); }

inline uint hc_w4(const device uchar* p, bool al) { return al ? *(const device uint*)p : hc_ld32u(p); }
inline uint2 hc_w8(const device uchar* p, bool al) { return al ? *(const device uint2*)p : uint2(hc_ld32u(p), hc_ld32u(p + 4u)); }
inline uint4 hc_w16(const device uchar* p, bool al) {
    return al ? *(const device uint4*)p : uint4(hc_ld32u(p), hc_ld32u(p + 4u), hc_ld32u(p + 8u), hc_ld32u(p + 12u));
}

// ============================================================================
// 1. PLE Q4_g64 8-Row MMA & 64x64 Tiled Projections (replaces kgen_ple)
// ============================================================================
template <uint TN>
kernel void tfc_ple_gemm_m8_impl(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    constant TfcHpQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint N = FC_HP_DIM_N, K = FC_HP_DIM_K, KW = K >> 3u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    constexpr uint KS = 8u;
    threadgroup float red[KS][TN][64];
    const uint n0 = tgid.x * (8u * TN), m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    float acc0[TN][2];
    HC_UNROLL for (uint t = 0u; t < TN; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }
    const uint gm0 = m0 + fn, gm1 = m0 + fn + 1u;
    const bool ok0 = gm0 < p.M, ok1 = gm1 < p.M;
    const device half* xr0 = X + ulong(ok0 ? gm0 : 0u) * K;
    const device half* xr1 = X + ulong(ok1 ? gm1 : 0u) * K;

    for (uint g = sg; g < G; g += KS) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        HC_UNROLL for (uint t = 0u; t < TN; ++t) {
            const uint n = n0 + 8u * t + fm;
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HP_ALIGNED16);
            sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
            const float bi_raw = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
            bi0[t] = is_g32 ? bi_raw : (bi_raw - 1024.0f * sc0[t]);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = ok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = ok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = ok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = ok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = 0.0f, s1 = 0.0f;
        if (!is_g32) {
            s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
               + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
               + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        }

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        HC_UNROLL for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wq0[t];
            const half2 sc_h = half2(half(sc0[t])), bi_h = half2(half(bi0[t]));
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    const half2 hv = is_g32 ? fma(raw - half2(1024.0h), sc_h, bi_h) : raw;
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            if (is_g32) {
                acc0[t][0] += C.thread_elements()[0];
                acc0[t][1] += C.thread_elements()[1];
            } else {
                acc0[t][0] = fma(sc0[t], C.thread_elements()[0], fma(bi0[t], s0, acc0[t][0]));
                acc0[t][1] = fma(sc0[t], C.thread_elements()[1], fma(bi0[t], s1, acc0[t][1]));
            }
        }
    }
    HC_UNROLL for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f;
            HC_UNROLL for (uint k = 0u; k < KS; ++k) v0 += red[k][t][r * 8u + m];
            Y[ulong(gm) * N + gn] = v0;
        }
    }
}

template [[host_name("tfc_ple_gemm_m8_tn2")]] kernel void tfc_ple_gemm_m8_impl<2u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcHpQmmParams&, uint2, uint, uint);
template [[host_name("tfc_ple_gemm_m8_tn4")]] kernel void tfc_ple_gemm_m8_impl<4u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcHpQmmParams&, uint2, uint, uint);

kernel void tfc_ple_tiled_q4_store(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half*  X [[buffer(3)]],
    device float*       Y [[buffer(4)]],
    constant TfcHpQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint N = FC_HP_DIM_N, K = FC_HP_DIM_K, KG = is_g32 ? (K >> 5u) : (K >> 6u);
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= N) return;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < p.M;
    const device half* ap = X + ulong(aok ? (m0 + lr) : 0u) * K + lc;
    const ulong wrow = ulong(n0 + lr);
    const device uchar* wp = W + wrow * (K >> 1u) + (lc >> 1u);
    const device uchar* sp = S + wrow * KG * 2u;
    const device uchar* bp = B + wrow * KG * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 wq = hc_w8(wp, FC_HP_ALIGNED16);
    float sc = hc_bf(sp), bi = hc_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

#define PLE_T64_STORE(ST) do { \
        const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
        threadgroup half4* d = (threadgroup half4*)(&sB[(ST)][lr][lc]); \
        HC_UNROLL for (uint w = 0u; w < 2u; ++w) { \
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
#define PLE_T64_MMA(ST) do { \
        HC_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a[4], bm[4]; \
            HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[(ST)][sg_n + 8u * j][kk], 32u, ulong2(0, 0), true); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  &sA[(ST)][sg_m + 8u * i][kk], 32u); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) \
                HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
        } \
    } while (0)

    PLE_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (is_g32) {
            sc = hc_bf(sp + (k1 >> 5u) * 2u);
            bi = hc_bf(bp + (k1 >> 5u) * 2u);
        }
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        PLE_T64_MMA(0u);
        PLE_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < K;
        if (nxt) {
            wq = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
            const uint g2 = is_g32 ? (k2 >> 5u) : (k2 >> 6u);
            sc = hc_bf(sp + g2 * 2u);
            bi = hc_bf(bp + g2 * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        PLE_T64_MMA(1u);
        if (nxt) {
            PLE_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#undef PLE_T64_STORE
#undef PLE_T64_MMA
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * N;
            HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
                const uint gn0 = n0 + sg_n + 8u * j + fn;
                *(device float2*)(yr + gn0) = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// ============================================================================
// 2. HyperConnections Tile, Inject & Reduce
// ============================================================================
kernel void tfc_hc_tile(
    const device float4* E [[buffer(0)]],
    device float4*       H [[buffer(1)]],
    constant uint&       M [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint D4 = FC_HP_DIM_D >> 2u, HC = FC_HP_HC;
    const uint m = i / (HC * D4);
    if (m >= M) return;
    H[i] = E[m * D4 + i % D4];
}

kernel void tfc_hc_inject(
    device float4*       H   [[buffer(0)]],
    const device float4* Y   [[buffer(1)]],
    const device float*  INJ [[buffer(2)]],
    constant uint&       M   [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint D4 = FC_HP_DIM_D >> 2u, HC = FC_HP_HC;
    const uint ms = i / D4, m = ms / HC;
    if (m >= M) return;
    H[i] = H[i] + Y[m * D4 + i % D4] * INJ[ms];
}

kernel void tfc_hc_reduce(
    const device float* P   [[buffer(0)]],
    device half*        OUT [[buffer(1)]],
    constant uint2&     msk [[buffer(2)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint n = msk.x * R, ol = tid & 31u, o = tg * 32u + ol, p = tid >> 5u;
    float v = 0.0f;
    if (o < n)
        for (uint z = p; z < msk.y; z += 8u) v += P[ulong(z) * n + o];
    threadgroup float red[8][32];
    red[p][ol] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p == 0u && o < n) {
        float t = 0.0f;
        for (uint q = 0u; q < 8u; ++q) t += red[q][ol];
        OUT[o] = half(hc_silu(t / float(HC)));
    }
}

// ============================================================================
// 3. HyperConnections Small-M Path (DOWNV 1..4 & UPV 1..4)
// ============================================================================
template <uint MR, bool COMBINE>
kernel void tfc_hc_downv_impl(
    const device uchar* W    [[buffer(0)]],
    const device uchar* S    [[buffer(1)]],
    const device uchar* B    [[buffer(2)]],
    const device float* H    [[buffer(3)]],
    const device uchar* WN   [[buffer(4)]],
    device float*       A    [[buffer(5)]],
    device float*       RINV [[buffer(6)]],
    device float*       INJ  [[buffer(7)]],
    constant float&     eps  [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    constexpr uint RB = 4u, SPS = 4u;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (COMBINE ? HC : 0u);
    const uint K = HC * D, KB = K >> 1u, G = is_g32 ? (K >> 5u) : (K >> 6u), SPAN = D / SPS;
    const uint s = sg / SPS, part = sg % SPS, j0 = tg * RB;
    float acc[RB][MR], ss[MR];
    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
        ss[m] = 0.0f;
        HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) acc[jj][m] = 0.0f;
    }

    if (MR == 1u && (SPAN % 1024u) == 0u) {
        const uint IT = SPAN / 1024u;
        for (uint it = 0u; it < IT; ++it) {
            const uint k = s * D + part * SPAN + it * 1024u + lane * 32u;
            float4 x[8];
            float4 s4 = float4(0.0f);
            float ss_loc = 0.0f;
            const device float4* hp = (const device float4*)(H + k);
            HC_UNROLL for (uint t = 0u; t < 8u; ++t) {
                const float4 h = hp[t];
                ss_loc += dot(h, h);
                const float4 hw = h * hc_bf4(WN + 2u * k + t * 8u);
                x[t] = hw;
                s4 += hw;
            }
            ss[0] += ss_loc;
            const float xs = (s4.x + s4.y) + (s4.z + s4.w);
            HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) {
                const uint row = j0 + jj;
                if (row >= N) break;
                const uint4 q = hc_w16(W + ulong(row) * KB + (k >> 1u), FC_HP_ALIGNED16);
                const uint gk = is_g32 ? (k >> 5u) : (k >> 6u);
                const float sc = hc_bf(S + (ulong(row) * G + gk) * 2u);
                const float bi = hc_bf(B + (ulong(row) * G + gk) * 2u);
                const uint ws[4] = {q.x, q.y, q.z, q.w};
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                    half4 lo, hi;
                    hc_u8h(ws[wi], lo, hi);
                    a0 = fma(float4(lo), x[2u * wi], a0);
                    a1 = fma(float4(hi), x[2u * wi + 1u], a1);
                }
                const float4 dp = a0 + a1;
                acc[jj][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs, acc[jj][0]));
            }
        }
    } else {
        const uint IT = SPAN / 512u;
        for (uint it = 0u; it < IT; ++it) {
            const uint k = s * D + part * SPAN + it * 512u + lane * 16u;
            float4 x[MR][4];
            float xs[MR];
            const float4 w0 = hc_bf4(WN + 2u * k), w1 = hc_bf4(WN + 2u * k + 8u),
                         w2 = hc_bf4(WN + 2u * k + 16u), w3 = hc_bf4(WN + 2u * k + 24u);
            HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                const device float4* hp = (const device float4*)(H + m * K + k);
                const float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
                ss[m] += (dot(h0, h0) + dot(h1, h1)) + (dot(h2, h2) + dot(h3, h3));
                const float4 hw0 = h0 * w0, hw1 = h1 * w1, hw2 = h2 * w2, hw3 = h3 * w3;
                x[m][0] = hw0; x[m][1] = hw1; x[m][2] = hw2; x[m][3] = hw3;
                const float4 sm = (hw0 + hw1) + (hw2 + hw3);
                xs[m] = (sm.x + sm.y) + (sm.z + sm.w);
            }
            HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) {
                const uint row = j0 + jj;
                if (row >= N) break;
                const uint2 q = hc_w8(W + ulong(row) * KB + (k >> 1u), FC_HP_ALIGNED16);
                const uint gk = is_g32 ? (k >> 5u) : (k >> 6u);
                const float sc = hc_bf(S + (ulong(row) * G + gk) * 2u);
                const float bi = hc_bf(B + (ulong(row) * G + gk) * 2u);
                half4 q0, q1, q2, q3;
                hc_u8h(q.x, q0, q1); hc_u8h(q.y, q2, q3);
                const float4 f0 = float4(q0), f1 = float4(q1), f2 = float4(q2), f3 = float4(q3);
                HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                    const float4 a0 = fma(f0, x[m][0], f2 * x[m][2]);
                    const float4 a1 = fma(f1, x[m][1], f3 * x[m][3]);
                    const float4 dp = a0 + a1;
                    acc[jj][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs[m], acc[jj][m]));
                }
            }
        }
    }

    threadgroup float P[32][RB][MR];
    threadgroup float SS[32][MR];
    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
        const float v = simd_sum(ss[m]);
        if (lane == 0u) SS[sg][m] = v;
        HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) {
            const float a = simd_sum(acc[jj][m]);
            if (lane == 0u) P[sg][jj][m] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RB * MR) {
        const uint jj = tid / MR, m = tid % MR, row = j0 + jj;
        if (row < N) {
            float tv = 0.0f;
            for (uint s2 = 0u; s2 < HC; ++s2) {
                float sq = 0.0f, pv = 0.0f;
                for (uint p = 0u; p < SPS; ++p) { sq += SS[s2 * SPS + p][m]; pv += P[s2 * SPS + p][jj][m]; }
                tv += rsqrt(sq / float(D) + eps) * pv;
            }
            if (row < R) A[m * R + row] = hc_silu(tv / float(HC));
            else if (COMBINE) INJ[m * HC + row - R] = 2.0f * hc_sigmoid(tv / float(HC));
        }
    }
    if (tg == 0u && tid < HC * MR) {
        const uint m = tid / HC, s2 = tid % HC;
        float sq = 0.0f;
        for (uint p = 0u; p < SPS; ++p) sq += SS[s2 * SPS + p][m];
        RINV[m * HC + s2] = rsqrt(sq / float(D) + eps);
    }
}

#define INST_HC_DOWNV(MR) \
    template [[host_name("tfc_hc_downv_c" #MR)]] kernel void tfc_hc_downv_impl<MR##u, true> (const device uchar*, const device uchar*, const device uchar*, const device float*, const device uchar*, device float*, device float*, device float*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_downv_f" #MR)]] kernel void tfc_hc_downv_impl<MR##u, false>(const device uchar*, const device uchar*, const device uchar*, const device float*, const device uchar*, device float*, device float*, device float*, constant float&, uint, uint, uint, uint)

INST_HC_DOWNV(1);
INST_HC_DOWNV(2);
INST_HC_DOWNV(3);
INST_HC_DOWNV(4);
#undef INST_HC_DOWNV

// Fast zero-barrier UPV (R <= 512, GPR = R / 32)
template <uint MR, uint HC_CAP>
kernel void tfc_hc_upv_gpr32_impl(
    const device uchar* W    [[buffer(0)]],
    const device uchar* S    [[buffer(1)]],
    const device uchar* B    [[buffer(2)]],
    const device float* A    [[buffer(3)]],
    const device float* H    [[buffer(4)]],
    const device uchar* WN   [[buffer(5)]],
    const device float* RINV [[buffer(6)]],
    device half*        X    [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    constexpr uint NSG = 8u;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint GPR = R >> 5u, G = is_g32 ? (R >> 5u) : (R >> 6u), DPS = 32u / GPR, KB = R >> 1u, K = HC * D, R4 = R >> 2u;
    const uint q = lane % GPR, j = lane / GPR, d = (tg * NSG + sg) * DPS + j;
    const uint gq = is_g32 ? q : (q >> 1u);
    float asum[MR];
    float u[HC_CAP][MR];
    if (MR == 1u) {
        float4 av[8];
        float4 a4 = float4(0.0f);
        const device float4* ap = (const device float4*)A + q * 8u;
        HC_UNROLL for (uint i = 0u; i < 8u; ++i) { const float4 v = ap[i]; av[i] = v; a4 += v; }
        asum[0] = (a4.x + a4.y) + (a4.z + a4.w);
        HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
            if (s < HC) {
                const ulong row = ulong(s * D + d);
                const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                const float sc = hc_bf(S + (row * G + gq) * 2u), bi = hc_bf(B + (row * G + gq) * 2u);
                const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                    half4 lo, hi;
                    hc_u8h(ws[wi], lo, hi);
                    a0 = fma(float4(lo), av[2u * wi], a0);
                    a1 = fma(float4(hi), av[2u * wi + 1u], a1);
                }
                const float4 dp = a0 + a1;
                u[s][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[0]);
            }
        }
    } else if (MR <= 3u) {
        half4 av[MR][8];
        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
            const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
            float4 a4 = float4(0.0f);
            HC_UNROLL for (uint i = 0u; i < 8u; ++i) { const float4 v = ap[i]; av[m][i] = half4(v); a4 += v; }
            asum[m] = (a4.x + a4.y) + (a4.z + a4.w);
        }
        HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
            if (s < HC) {
                const ulong row = ulong(s * D + d);
                const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                const float sc = hc_bf(S + (row * G + gq) * 2u), bi = hc_bf(B + (row * G + gq) * 2u);
                const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                float4 a0[MR], a1[MR];
                HC_UNROLL for (uint m = 0u; m < MR; ++m) { a0[m] = float4(0.0f); a1[m] = float4(0.0f); }
                HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                    half4 lo, hi;
                    hc_u8h(ws[wi], lo, hi);
                    const float4 fl = float4(lo), fh = float4(hi);
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                        a0[m] = fma(fl, float4(av[m][2u * wi]), a0[m]);
                        a1[m] = fma(fh, float4(av[m][2u * wi + 1u]), a1[m]);
                    }
                }
                HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                    const float4 dp = a0[m] + a1[m];
                    u[s][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[m]);
                }
            }
        }
    } else {
        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
            const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
            float4 a4 = float4(0.0f);
            HC_UNROLL for (uint i = 0u; i < 8u; ++i) a4 += ap[i];
            asum[m] = (a4.x + a4.y) + (a4.z + a4.w);
        }
        HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
            if (s < HC) {
                const ulong row = ulong(s * D + d);
                const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                const float sc = hc_bf(S + (row * G + gq) * 2u), bi = hc_bf(B + (row * G + gq) * 2u);
                const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                float dp[MR];
                HC_UNROLL for (uint m = 0u; m < MR; ++m) dp[m] = 0.0f;
                HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                    half4 lo, hi;
                    hc_u8h(ws[wi], lo, hi);
                    const float4 fl = float4(lo), fh = float4(hi);
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                        const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
                        dp[m] += dot(fl, ap[2u * wi]) + dot(fh, ap[2u * wi + 1u]);
                    }
                }
                HC_UNROLL for (uint m = 0u; m < MR; ++m) u[s][m] = fma(sc, dp[m], bi * asum[m]);
            }
        }
    }
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s)
        if (s < HC)
            HC_UNROLL for (uint m = 0u; m < MR; ++m)
                for (uint off = 1u; off < GPR; off <<= 1u) u[s][m] += simd_shuffle_xor(u[s][m], off);

    if (MR == 1u) {
        if (q == 0u) {
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
                if (s < HC) {
                    const uint k = s * D + d;
                    acc += hc_sigmoid(u[s][0]) * ((H[k] * RINV[s]) * hc_bf(WN + 2u * k));
                }
            }
            X[d] = half(acc / float(HC));
        }
    } else if (MR <= GPR) {
        if (q < MR) {
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
                if (s < HC) {
                    const uint k = s * D + d;
                    acc += hc_sigmoid(u[s][q]) * ((H[q * K + k] * RINV[q * HC + s]) * hc_bf(WN + 2u * k));
                }
            }
            X[q * D + d] = half(acc / float(HC));
        }
    } else {
        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m % GPR != q) continue;
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
                if (s < HC) {
                    const uint k = s * D + d;
                    acc += hc_sigmoid(u[s][m]) * ((H[m * K + k] * RINV[m * HC + s]) * hc_bf(WN + 2u * k));
                }
            }
            X[m * D + d] = half(acc / float(HC));
        }
    }
}

#define INST_HC_UPV(MR) \
    template [[host_name("tfc_hc_upv_m" #MR "_hc4")]] kernel void tfc_hc_upv_gpr32_impl<MR##u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device float*, const device float*, const device uchar*, const device float*, device half*, uint, uint, uint); \
    template [[host_name("tfc_hc_upv_m" #MR "_hc8")]] kernel void tfc_hc_upv_gpr32_impl<MR##u, 8u>(const device uchar*, const device uchar*, const device uchar*, const device float*, const device float*, const device uchar*, const device float*, device half*, uint, uint, uint)

INST_HC_UPV(1);
INST_HC_UPV(2);
INST_HC_UPV(3);
INST_HC_UPV(4);
#undef INST_HC_UPV

// ============================================================================
// 4. HyperConnections Large-M Norms & M=3..8 Norms
// ============================================================================
template <uint NI, bool COMBINE, uint HC_CAP>
kernel void tfc_hc_norm_impl(
    const device float* H    [[buffer(0)]],
    const device uchar* WN   [[buffer(1)]],
    const device uchar* W    [[buffer(2)]],
    const device uchar* S    [[buffer(3)]],
    const device uchar* B    [[buffer(4)]],
    device half*        NO   [[buffer(5)]],
    device float*       RINV [[buffer(6)]],
    device float*       INJ  [[buffer(7)]],
    constant float&     eps  [[buffer(8)]],
    uint m    [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KB = K >> 1u, G = is_g32 ? (K >> 5u) : (K >> 6u);
    const device float4* h4 = (const device float4*)(H + ulong(m) * K);
    float4 v[NI];
    float ss[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) ss[s] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (K >> 2u)) {
            v[i] = h4[idx];
            ss[(i * 1024u) / D] += dot(v[i], v[i]);
        } else {
            v[i] = float4(0.0f);
        }
    }
    threadgroup float red[HC_CAP][8];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            const float x = simd_sum(ss[s]);
            if (lane == 0u) red[s][sg] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rinv[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            float x = 0.0f;
            for (uint g = 0u; g < 8u; ++g) x += red[s][g];
            rinv[s] = rsqrt(x / float(D) + eps);
            if (t == s) RINV[m * HC + s] = rinv[s];
        } else {
            rinv[s] = 0.0f;
        }
    }
    float ij[HC_CAP];
    HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) ij[j] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint k = i * 1024u + t * 4u;
        if (k < K) {
            const float4 n = (v[i] * rinv[(i * 1024u) / D]) * hc_bf4(WN + 2u * k);
            *(device half4*)(NO + ulong(m) * K + k) = half4(n);
            if (COMBINE) {
                const float nsum = (n.x + n.y) + (n.z + n.w);
                HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
                    if (j < HC) {
                        const ulong row = ulong(R + j);
                        const uint w = uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)(W + row * KB + (k >> 1u)))));
                        const uint gk = is_g32 ? (k >> 5u) : (k >> 6u);
                        const float sc = hc_bf(S + (row * G + gk) * 2u), bi = hc_bf(B + (row * G + gk) * 2u);
                        ij[j] += sc * dot(hc_nib_lo(w), n) + bi * nsum;
                    }
                }
            }
        }
    }
    if (COMBINE) {
        threadgroup float red2[HC_CAP][8];
        HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
            if (j < HC) {
                const float val = simd_sum(ij[j]);
                if (lane == 0u) red2[j][sg] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < HC) {
            float val = 0.0f;
            for (uint g = 0u; g < 8u; ++g) val += red2[t][g];
            INJ[m * HC + t] = 2.0f * hc_sigmoid(val / float(HC));
        }
    }
}

template <uint NI, uint HC_CAP>
kernel void tfc_hc_norm_ci_impl(
    device float*       H    [[buffer(0)]],
    const device uchar* WN   [[buffer(1)]],
    const device uchar* W    [[buffer(2)]],
    const device uchar* S    [[buffer(3)]],
    const device uchar* B    [[buffer(4)]],
    device half*        NO   [[buffer(5)]],
    device float*       RINV [[buffer(6)]],
    device float*       INJ  [[buffer(7)]],
    constant float&     eps  [[buffer(8)]],
    const device float* Y    [[buffer(9)]],
    uint m    [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KB = K >> 1u, G = is_g32 ? (K >> 5u) : (K >> 6u);
    device float4* h4 = (device float4*)(H + ulong(m) * K);
    float ip[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) ip[s] = (s < HC) ? INJ[m * HC + s] : 0.0f;
    float4 v[NI];
    float ss[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) ss[s] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint kk = i * 1024u + t * 4u;
        if (kk < K) {
            const uint st = (i * 1024u) / D;
            v[i] = h4[i * 256u + t] + *(const device float4*)(Y + ulong(m) * D + (kk % D)) * ip[st];
            h4[i * 256u + t] = v[i];
            ss[st] += dot(v[i], v[i]);
        } else {
            v[i] = float4(0.0f);
        }
    }
    threadgroup float red[HC_CAP][8];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            const float x = simd_sum(ss[s]);
            if (lane == 0u) red[s][sg] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rinv[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            float x = 0.0f;
            for (uint g = 0u; g < 8u; ++g) x += red[s][g];
            rinv[s] = rsqrt(x / float(D) + eps);
            if (t == s) RINV[m * HC + s] = rinv[s];
        } else {
            rinv[s] = 0.0f;
        }
    }
    float ij[HC_CAP];
    HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) ij[j] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint k = i * 1024u + t * 4u;
        if (k < K) {
            const float4 n = (v[i] * rinv[(i * 1024u) / D]) * hc_bf4(WN + 2u * k);
            *(device half4*)(NO + ulong(m) * K + k) = half4(n);
            const float nsum = (n.x + n.y) + (n.z + n.w);
            HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
                if (j < HC) {
                    const ulong row = ulong(R + j);
                    const uint w = uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)(W + row * KB + (k >> 1u)))));
                    const uint gk = is_g32 ? (k >> 5u) : (k >> 6u);
                    const float sc = hc_bf(S + (row * G + gk) * 2u), bi = hc_bf(B + (row * G + gk) * 2u);
                    ij[j] += sc * dot(hc_nib_lo(w), n) + bi * nsum;
                }
            }
        }
    }
    threadgroup float red2[HC_CAP][8];
    HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
        if (j < HC) {
            const float val = simd_sum(ij[j]);
            if (lane == 0u) red2[j][sg] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < HC) {
        float val = 0.0f;
        for (uint g = 0u; g < 8u; ++g) val += red2[t][g];
        INJ[m * HC + t] = 2.0f * hc_sigmoid(val / float(HC));
    }
}

#define INST_HC_NORM(NI) \
    template [[host_name("tfc_hc_norm_c_ni" #NI)]]  kernel void tfc_hc_norm_impl<NI##u, true, 8u> (const device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, device float*, device float*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_norm_f_ni" #NI)]]  kernel void tfc_hc_norm_impl<NI##u, false, 8u>(const device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, device float*, device float*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_norm_ci_ni" #NI)]] kernel void tfc_hc_norm_ci_impl<NI##u, 8u>     (device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, device float*, device float*, constant float&, const device float*, uint, uint, uint, uint)

INST_HC_NORM(8);
INST_HC_NORM(16);
INST_HC_NORM(32);
#undef INST_HC_NORM

template <uint NI>
kernel void tfc_hc_norm_m8_impl(
    const device float* H   [[buffer(0)]],
    const device uchar* WN  [[buffer(1)]],
    device half*        NO  [[buffer(2)]],
    constant float&     eps [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC;
    const uint m = tg / HC, st = tg % HC;
    const ulong base = (ulong(m) * HC + st) * D;
    const device float4* h4 = (const device float4*)(H + base);
    float4 v[NI];
    float ss = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) { v[i] = h4[idx]; ss += dot(v[i], v[i]); }
        else v[i] = float4(0.0f);
    }
    threadgroup float red[8];
    const float ssg = simd_sum(ss);
    if (lane == 0u) red[sg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
    const float ri = rsqrt(tot / float(D) + eps);
    device half4* n4 = (device half4*)(NO + base);
    const device uchar* wns = WN + ulong(st) * D * 2u;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) n4[idx] = half4((v[i] * ri) * hc_bf4(wns + idx * 8u));
    }
}

template <uint NI>
kernel void tfc_hc_norm_ci8_impl(
    device float*       H   [[buffer(0)]],
    const device uchar* WN  [[buffer(1)]],
    device half*        NO  [[buffer(2)]],
    constant float&     eps [[buffer(3)]],
    const device float* Y   [[buffer(4)]],
    const device float* INJ [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC;
    const uint m = tg / HC, st = tg % HC;
    const ulong base = (ulong(m) * HC + st) * D;
    device float4* h4 = (device float4*)(H + base);
    const float ip = INJ[ulong(m) * HC + st];
    const device float4* y4 = (const device float4*)(Y + ulong(m) * D);
    float4 v[NI];
    float ss = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) {
            v[i] = h4[idx] + y4[idx] * ip;
            h4[idx] = v[i];
            ss += dot(v[i], v[i]);
        } else {
            v[i] = float4(0.0f);
        }
    }
    threadgroup float red[8];
    const float ssg = simd_sum(ss);
    if (lane == 0u) red[sg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
    const float ri = rsqrt(tot / float(D) + eps);
    device half4* n4 = (device half4*)(NO + base);
    const device uchar* wns = WN + ulong(st) * D * 2u;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) n4[idx] = half4((v[i] * ri) * hc_bf4(wns + idx * 8u));
    }
}

#define INST_HC_NORM8(NI) \
    template [[host_name("tfc_hc_norm_m8_ni" #NI)]]  kernel void tfc_hc_norm_m8_impl<NI##u> (const device float*, const device uchar*, device half*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_norm_ci8_ni" #NI)]] kernel void tfc_hc_norm_ci8_impl<NI##u>(device float*, const device uchar*, device half*, constant float&, const device float*, const device float*, uint, uint, uint, uint)

INST_HC_NORM8(2);
INST_HC_NORM8(4);
INST_HC_NORM8(8);
#undef INST_HC_NORM8

// ============================================================================
// 5. HyperConnections M=3..8 Register-MMA Down & Up
// ============================================================================
kernel void tfc_hc_down_m8(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device half*  NO  [[buffer(3)]],
    device half*        A   [[buffer(4)]],
    device float*       INJ [[buffer(5)]],
    constant uint&      M   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, KW = K >> 3u, KG = K >> 6u, KG_S = is_g32 ? (K >> 5u) : KG;
    constexpr uint KS = 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = NO + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = NO + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = sg; g < KG; g += KS) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        const uint2 wq = hc_w8(W + (ulong(n) * KW + 8u * g + 2u * b) * 4u, FC_HP_ALIGNED16);
        const float sc = hc_bf(S + (ulong(n) * KG_S + gs_idx) * 2u);
        const float bi_raw = hc_bf(B + (ulong(n) * KG_S + gs_idx) * 2u);
        const float bi = is_g32 ? bi_raw : (bi_raw - 1024.0f * sc);
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = 0.0f, s1 = 0.0f;
        if (!is_g32) {
            s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
               + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
               + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        }
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
            const uint wv = (i == 0u) ? wq.x : wq.y;
            HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                simdgroup_half8x8 Am;
                const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                const half2 hv = is_g32 ? half2(fma(float2(raw - half2(1024.0h)), float2(sc), float2(bi))) : raw;
                Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
            }
        }
        if (is_g32) {
            acc0 += C.thread_elements()[0];
            acc1 += C.thread_elements()[1];
        } else {
            acc0 = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0));
            acc1 = fma(sc, C.thread_elements()[1], fma(bi, s1, acc1));
        }
    }
    threadgroup float red[KS][65];
    red[sg][fm * 8u + fn]      = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            HC_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k][r * 8u + m];
            if (gn < R) A[ulong(m) * R + gn] = half(hc_silu(v / float(HC)));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(v / float(HC));
        }
    }
}

template <uint KS, uint HC_CAP>
kernel void tfc_hc_up_m8_impl(
    const device uchar* W  [[buffer(0)]],
    const device uchar* S  [[buffer(1)]],
    const device uchar* B  [[buffer(2)]],
    const device half*  A  [[buffer(3)]],
    const device half*  NO [[buffer(4)]],
    device half*        X  [[buffer(5)]],
    constant uint&      M  [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K_H = HC * D, KW = R >> 3u, KG = R >> 6u, KG_S = is_g32 ? (R >> 5u) : KG;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    float acc[HC_CAP][2];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) { acc[st][0] = 0.0f; acc[st][1] = 0.0f; }
    for (uint g = sg; g < KG; g += KS) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint2 wqs[HC_CAP];
        float scs[HC_CAP], bis[HC_CAP];
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const ulong row = ulong(st) * D + d0 + fm;
                wqs[st] = hc_w8(W + (row * KW + 8u * g + 2u * b) * 4u, FC_HP_ALIGNED16);
                scs[st] = hc_bf(S + (row * KG_S + gs_idx) * 2u);
                const float bi_raw = hc_bf(B + (row * KG_S + gs_idx) * 2u);
                bis[st] = is_g32 ? bi_raw : (bi_raw - 1024.0f * scs[st]);
            }
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = 0.0f, s1 = 0.0f;
        if (!is_g32) {
            s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
               + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
               + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        }
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const uint2 wq = wqs[st];
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 Am;
                        const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        const half2 hv = is_g32 ? half2(fma(float2(raw - half2(1024.0h)), float2(scs[st]), float2(bis[st]))) : raw;
                        Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                    }
                }
                if (is_g32) {
                    acc[st][0] += C.thread_elements()[0];
                    acc[st][1] += C.thread_elements()[1];
                } else {
                    acc[st][0] = fma(scs[st], C.thread_elements()[0], fma(bis[st], s0, acc[st][0]));
                    acc[st][1] = fma(scs[st], C.thread_elements()[1], fma(bis[st], s1, acc[st][1]));
                }
            }
        }
    }
    threadgroup float red[KS][HC_CAP][65];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
        if (st < HC) {
            red[sg][st][fm * 8u + fn]      = acc[st][0];
            red[sg][st][fm * 8u + fn + 1u] = acc[st][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 64u; e += 32u * KS) {
        const uint m = e >> 3u, r = e & 7u;
        if (m < M) {
            const uint d = d0 + r;
            float sum = 0.0f;
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    float u = 0.0f;
                    HC_UNROLL for (uint k = 0u; k < KS; ++k) u += red[k][st][r * 8u + m];
                    sum += hc_sigmoid(u) * float(NO[ulong(m) * K_H + ulong(st) * D + d]);
                }
            }
            X[ulong(m) * D + d] = half(sum / float(HC));
        }
    }
}

#define INST_HC_UP_M8(KS) \
    template [[host_name("tfc_hc_up_m8_ks" #KS "_hc4")]] kernel void tfc_hc_up_m8_impl<KS##u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_up_m8_ks" #KS "_hc8")]] kernel void tfc_hc_up_m8_impl<KS##u, 8u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint, uint)

INST_HC_UP_M8(1);
INST_HC_UP_M8(2);
INST_HC_UP_M8(4);
INST_HC_UP_M8(8);
#undef INST_HC_UP_M8

// Fused Norm + Tile288 Down (M=3..8): eliminates HC_NORM_M8 dispatch & barrier.
// Uses per-token per-group-64 dynamic max scaling before FP16 MMA (zero overflow/underflow for any H magnitude)
// and slab-major Tile288 layout ([ceil(N/32)][K/64][4] * 288 B).
kernel void tfc_hc_down_t288_m8(
    const device uchar* TILES [[buffer(0)]],
    const device float* H     [[buffer(1)]],
    const device uchar* WN    [[buffer(2)]],
    device half*        A     [[buffer(3)]],
    device float*       INJ   [[buffer(4)]],
    device float*       RINV  [[buffer(5)]],
    constant uint&      M     [[buffer(6)]],
    constant float&     eps   [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, KG = K >> 6u, DG = D >> 6u;
    constexpr uint SPS = 4u;
    const uint st = sg / SPS, part = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, slab = tgid >> 2u, tsub = tgid & 3u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    float acc0 = 0.0f, acc1 = 0.0f;
    float ss0 = 0.0f, ss1 = 0.0f;
    if (st < HC) {
        const device float* hr0 = H + ulong(m0ok ? fn : 0u) * K + ulong(st) * D;
        const device float* hr1 = H + ulong(m1ok ? (fn + 1u) : 0u) * K + ulong(st) * D;
        const device uchar* wns = WN + ulong(st) * D * 2u;
        for (uint lg = part; lg < DG; lg += SPS) {
            const uint g = st * DG + lg;
            const device uchar* tp = TILES + ((ulong(slab) * KG + g) * 4ul + tsub) * 288ul;
            const uint2 wq = ((const device uint2*)tp)[lane];
            const ushort2 sb_u = ((const device ushort2*)(tp + 256u))[fm];
            const float sc = tfc_bf16f(sb_u.x);
            const float bi = tfc_bf16f(sb_u.y) - 1024.0f * sc;

            const uint kx = 64u * lg + 16u * sb + 4u * se;
            const float4 wn0 = hc_bf4(wns + kx * 2u);
            const float4 wn1 = hc_bf4(wns + (kx + 8u) * 2u);
            const float4 h0a = m0ok ? *(const device float4*)(hr0 + kx)      : float4(0.0f);
            const float4 h0b = m0ok ? *(const device float4*)(hr0 + kx + 8u) : float4(0.0f);
            const float4 h1a = m1ok ? *(const device float4*)(hr1 + kx)      : float4(0.0f);
            const float4 h1b = m1ok ? *(const device float4*)(hr1 + kx + 8u) : float4(0.0f);
            ss0 += dot(h0a, h0a) + dot(h0b, h0b);
            ss1 += dot(h1a, h1a) + dot(h1b, h1b);

            const float4 x0a = h0a * wn0, x0b = h0b * wn1;
            const float4 x1a = h1a * wn0, x1b = h1b * wn1;
            const float4 m0v = max(abs(x0a), abs(x0b));
            const float4 m1v = max(abs(x1a), abs(x1b));
            float mx0 = max(max(m0v.x, m0v.y), max(m0v.z, m0v.w));
            float mx1 = max(max(m1v.x, m1v.y), max(m1v.z, m1v.w));
            mx0 = max(mx0, simd_shuffle_xor(mx0, 2));  mx1 = max(mx1, simd_shuffle_xor(mx1, 2));
            mx0 = max(mx0, simd_shuffle_xor(mx0, 4));  mx1 = max(mx1, simd_shuffle_xor(mx1, 4));
            mx0 = max(mx0, simd_shuffle_xor(mx0, 16)); mx1 = max(mx1, simd_shuffle_xor(mx1, 16));
            const float gs0 = (mx0 > 1e-12f) ? mx0 : 1.0f;
            const float gs1 = (mx1 > 1e-12f) ? mx1 : 1.0f;
            const float igs0 = (mx0 > 1e-12f) ? (1.0f / mx0) : 0.0f;
            const float igs1 = (mx1 > 1e-12f) ? (1.0f / mx1) : 0.0f;
            const half4 a0 = half4(x0a * igs0), a1 = half4(x0b * igs0);
            const half4 c0 = half4(x1a * igs1), c1 = half4(x1b * igs1);
            // Sum the EXACT rounded FP16 inputs entering MMA so the +1024 nibble bias cancels bit-exactly.
            float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                     + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                     + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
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
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 Am;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                }
            }
            acc0 = fma(sc * gs0, C.thread_elements()[0], fma(bi * gs0, s0, acc0));
            acc1 = fma(sc * gs1, C.thread_elements()[1], fma(bi * gs1, s1, acc1));
        }
    }
    ss0 += simd_shuffle_xor(ss0, 2);  ss1 += simd_shuffle_xor(ss1, 2);
    ss0 += simd_shuffle_xor(ss0, 4);  ss1 += simd_shuffle_xor(ss1, 4);
    ss0 += simd_shuffle_xor(ss0, 16); ss1 += simd_shuffle_xor(ss1, 16);

    threadgroup float red[16][65];
    threadgroup float s_ss[4][SPS][8];
    red[sg][fm * 8u + fn]      = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    if (st < HC && fm == 0u) {
        s_ss[st][part][fn]      = ss0;
        s_ss[st][part][fn + 1u] = ss1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            for (uint s = 0u; s < HC; ++s) {
                const float sq = (s_ss[s][0][m] + s_ss[s][1][m]) + (s_ss[s][2][m] + s_ss[s][3][m]);
                const float ri = rsqrt(sq / float(D) + eps);
                const float pv = (red[s * SPS + 0u][r * 8u + m] + red[s * SPS + 1u][r * 8u + m])
                               + (red[s * SPS + 2u][r * 8u + m] + red[s * SPS + 3u][r * 8u + m]);
                v = fma(ri, pv, v);
                if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
            }
            if (gn < R) A[ulong(m) * R + gn] = half(hc_silu(v / float(HC)));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(v / float(HC));
        }
    }
}

template <uint KS, uint HC_CAP>
kernel void tfc_hc_up_t288_m8_impl(
    const device uchar* TILES [[buffer(0)]],
    const device half*  A     [[buffer(1)]],
    const device float* H     [[buffer(2)]],
    const device uchar* WN    [[buffer(3)]],
    const device float* RINV  [[buffer(4)]],
    device half*        X     [[buffer(5)]],
    constant uint&      M     [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K_H = HC * D, KG = R >> 6u, D_SLABS = D >> 5u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u, d_slab = tgid >> 2u, tsub = tgid & 3u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    float acc[HC_CAP][2];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) { acc[st][0] = 0.0f; acc[st][1] = 0.0f; }
    for (uint g = sg; g < KG; g += KS) {
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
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
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const ulong slab = ulong(st) * D_SLABS + d_slab;
                const device uchar* tp = TILES + ((slab * KG + g) * 4ul + tsub) * 288ul;
                const uint2 wq = ((const device uint2*)tp)[lane];
                const ushort2 sb_u = ((const device ushort2*)(tp + 256u))[fm];
                const float sc = tfc_bf16f(sb_u.x), bi = tfc_bf16f(sb_u.y) - 1024.0f * sc;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 Am;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                    }
                }
                acc[st][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc[st][0]));
                acc[st][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc[st][1]));
            }
        }
    }
    threadgroup float red[KS][HC_CAP][65];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
        if (st < HC) {
            red[sg][st][fm * 8u + fn]      = acc[st][0];
            red[sg][st][fm * 8u + fn + 1u] = acc[st][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 64u; e += 32u * KS) {
        const uint m = e >> 3u, r = e & 7u;
        if (m < M) {
            const uint d = d0 + r;
            float sum = 0.0f;
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    float u = 0.0f;
                    HC_UNROLL for (uint k = 0u; k < KS; ++k) u += red[k][st][r * 8u + m];
                    const float hn = (H[ulong(m) * K_H + ulong(st) * D + d] * RINV[m * HC + st])
                                   * hc_bf(WN + (ulong(st) * D + d) * 2u);
                    sum += hc_sigmoid(u) * hn;
                }
            }
            X[ulong(m) * D + d] = half(sum / float(HC));
        }
    }
}

template [[host_name("tfc_hc_up_t288_m8_ks4_hc4")]] kernel void tfc_hc_up_t288_m8_impl<4u, 4u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("tfc_hc_up_t288_m8_ks4_hc8")]] kernel void tfc_hc_up_t288_m8_impl<4u, 8u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint, uint);

// ============================================================================
// 6. HyperConnections Medium-M (16-row) & Large-M (64x64) Tiled GEMMs
// ============================================================================
kernel void tfc_hc_down_mm_s(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device half*  A   [[buffer(3)]],
    device half*        OUT [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    device float*       P   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 32u, BK = 64u, LDS = BK + 8u, CPR = BK / 8u;
    constexpr uint SGN = 4u, AP = 1u, BP = 2u, FM = 2u, FN = 1u;
    constexpr uint SMEM = (BM + BN) * LDS / 2u;
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint HC = FC_HP_HC, R = FC_HP_DIM_N, K = HC * FC_HP_DIM_D, KB = K >> 1u, G = is_g32 ? (K >> 5u) : (K >> 6u);
    const uint n0 = tgid.x * BN, m0 = tgid.y * BM;
    threadgroup float smem[SMEM];
    threadgroup half*  sA = (threadgroup half*)smem;
    threadgroup half*  sB = sA + BM * LDS;
    threadgroup float* sC = smem;
    const uint sm = (sg / SGN) * (FM * 8u), sn = (sg % SGN) * (FN * 8u);
    const uint kb = tgid.z * (K / n_tg.z), ke = kb + K / n_tg.z;

    simdgroup_float8x8 acc[FM][FN];
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    half4 ra0[AP], ra1[AP];
    uint rq[BP]; float rs[BP], rb[BP];
#define HC_DMS_LOAD(KX) do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u, gm = m0 + r; \
            if (gm < M) { const device half4* src = (const device half4*)(A + ulong(gm) * K + (KX) + cc); ra0[p] = src[0]; ra1[p] = src[1]; } \
            else { ra0[p] = half4(0.0h); ra1[p] = half4(0.0h); } \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            const ulong row = ulong(n0 + r); \
            rq[p] = hc_w4(W + row * KB + ((KX) >> 1u) + w * 4u, FC_HP_ALIGNED16); \
            const uint gk = is_g32 ? (((KX) + w * 8u) >> 5u) : (((KX) + w * 8u) >> 6u); \
            rs[p] = hc_bf(S + (row * G + gk) * 2u); \
            rb[p] = hc_bf(B + (row * G + gk) * 2u); \
        } \
    } while (0)
#define HC_DMS_STORE() do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u; \
            *(threadgroup half4*)(sA + r * LDS + cc)      = ra0[p]; \
            *(threadgroup half4*)(sA + r * LDS + cc + 4u) = ra1[p]; \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(hc_nib_lo(rq[p]), float4(rs[p]), float4(rb[p]))); \
            *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(hc_nib_hi(rq[p]), float4(rs[p]), float4(rb[p]))); \
        } \
    } while (0)

    HC_DMS_LOAD(kb);
    HC_DMS_STORE();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = kb; k0 < ke; k0 += BK) {
        const bool nxt = k0 + BK < ke;
        if (nxt) HC_DMS_LOAD(k0 + BK);
        HC_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[FM], b[FN];
            HC_UNROLL for (uint i = 0u; i < FM; ++i) simdgroup_load(a[i], sA + (sm + 8u * i) * LDS + kk, LDS);
            HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_load(b[j], sB + (sn + 8u * j) * LDS + kk, LDS, ulong2(0, 0), true);
            HC_UNROLL for (uint i = 0u; i < FM; ++i)
                HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt) HC_DMS_STORE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef HC_DMS_LOAD
#undef HC_DMS_STORE
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_store(acc[i][j], sC + (sm + 8u * i) * BN + sn + 8u * j, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_tg.z == 1u) {
        for (uint c = tid; c < BM * BN; c += 128u) {
            const uint gm = m0 + c / BN;
            if (gm < M) OUT[ulong(gm) * R + n0 + c % BN] = half(hc_silu(sC[c] / float(HC)));
        }
    } else {
        for (uint c = tid; c < BM * BN; c += 128u) {
            const uint gm = m0 + c / BN;
            if (gm < M) P[(ulong(tgid.z) * M + gm) * R + n0 + c % BN] = sC[c];
        }
    }
}

template <uint HC_T>
kernel void tfc_hc_up_mm_s_impl(
    const device uchar* W    [[buffer(0)]],
    const device uchar* S    [[buffer(1)]],
    const device uchar* B    [[buffer(2)]],
    const device half*  A    [[buffer(3)]],
    const device float* H    [[buffer(4)]],
    const device uchar* WN   [[buffer(5)]],
    const device float* RINV [[buffer(6)]],
    device half*        X    [[buffer(7)]],
    constant uint&      M    [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BD = 8u, BN = HC_T * BD, BK = 64u, LDS = BK + 8u, CPR = BK / 8u;
    constexpr uint SGN = 4u, AP = 1u, BP = BN / 16u, FM = 2u, FN = BN / 32u;
    constexpr uint SMEM_AB = (BM + BN) * LDS / 2u, SMEM_C = BM * BN, SMEM = SMEM_AB > SMEM_C ? SMEM_AB : SMEM_C;
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N, KH = HC * D, KB = R >> 1u, G = is_g32 ? (R >> 5u) : (R >> 6u);
    const uint d0 = tgid.x * BD, m0 = tgid.y * BM;
    threadgroup float smem[SMEM];
    threadgroup half*  sA = (threadgroup half*)smem;
    threadgroup half*  sB = sA + BM * LDS;
    threadgroup float* sC = smem;
    const uint sm = (sg / SGN) * (FM * 8u), sn = (sg % SGN) * (FN * 8u);

    simdgroup_float8x8 acc[FM][FN];
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    half4 ra0[AP], ra1[AP];
    uint rq[BP]; float rs[BP], rb[BP];
#define HC_UMS_LOAD(KX) do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u, gm = m0 + r; \
            if (gm < M) { const device half4* src = (const device half4*)(A + ulong(gm) * R + (KX) + cc); ra0[p] = src[0]; ra1[p] = src[1]; } \
            else { ra0[p] = half4(0.0h); ra1[p] = half4(0.0h); } \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            const uint hc_r = r / BD; \
            if (hc_r < HC) { \
                const ulong row = ulong(hc_r * D + d0 + (r % BD)); \
                rq[p] = hc_w4(W + row * KB + ((KX) >> 1u) + w * 4u, FC_HP_ALIGNED16); \
                const uint gk = is_g32 ? (((KX) + w * 8u) >> 5u) : (((KX) + w * 8u) >> 6u); \
                rs[p] = hc_bf(S + (row * G + gk) * 2u); \
                rb[p] = hc_bf(B + (row * G + gk) * 2u); \
            } else { \
                rq[p] = 0u; rs[p] = 0.0f; rb[p] = 0.0f; \
            } \
        } \
    } while (0)
#define HC_UMS_STORE() do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u; \
            *(threadgroup half4*)(sA + r * LDS + cc)      = ra0[p]; \
            *(threadgroup half4*)(sA + r * LDS + cc + 4u) = ra1[p]; \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(hc_nib_lo(rq[p]), float4(rs[p]), float4(rb[p]))); \
            *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(hc_nib_hi(rq[p]), float4(rs[p]), float4(rb[p]))); \
        } \
    } while (0)

    HC_UMS_LOAD(0u);
    HC_UMS_STORE();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < R; k0 += BK) {
        const bool nxt = k0 + BK < R;
        if (nxt) HC_UMS_LOAD(k0 + BK);
        HC_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[FM], b[FN];
            HC_UNROLL for (uint i = 0u; i < FM; ++i) simdgroup_load(a[i], sA + (sm + 8u * i) * LDS + kk, LDS);
            HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_load(b[j], sB + (sn + 8u * j) * LDS + kk, LDS, ulong2(0, 0), true);
            HC_UNROLL for (uint i = 0u; i < FM; ++i)
                HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt) HC_UMS_STORE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef HC_UMS_LOAD
#undef HC_UMS_STORE
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_store(acc[i][j], sC + (sm + 8u * i) * BN + sn + 8u * j, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint OPT = (BM * BD + 127u) / 128u;
    float hn[OPT][HC_T];
    HC_UNROLL for (uint i = 0u; i < OPT; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        HC_UNROLL for (uint s = 0u; s < HC_T; ++s) {
            const uint k = s * D + d0 + dd;
            hn[i][s] = (c < BM * BD && gm < M && s < HC) ? ((H[ulong(gm) * KH + k] * RINV[gm * HC + s]) * hc_bf(WN + 2u * k)) : 0.0f;
        }
    }
    HC_UNROLL for (uint i = 0u; i < OPT; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (c >= BM * BD || gm >= M) continue;
        float sum = 0.0f;
        HC_UNROLL for (uint s = 0u; s < HC_T; ++s)
            if (s < HC) sum += hc_sigmoid(sC[r * BN + s * BD + dd]) * hn[i][s];
        X[ulong(gm) * D + d0 + dd] = half(sum / float(HC));
    }
}

template [[host_name("tfc_hc_up_mm_s_hc4")]] kernel void tfc_hc_up_mm_s_impl<4u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint3, uint, uint);
template [[host_name("tfc_hc_up_mm_s_hc8")]] kernel void tfc_hc_up_mm_s_impl<8u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint3, uint, uint);

kernel void tfc_hc_down_t(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device half*  A   [[buffer(3)]],
    device half*        OUT [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    device float*       P   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint HC = FC_HP_HC, R = FC_HP_DIM_N, KA = HC * FC_HP_DIM_D, KG = is_g32 ? (KA >> 5u) : (KA >> 6u);
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    const uint kb = tgid.z * (KA / n_tg.z), ke = kb + KA / n_tg.z;
    threadgroup half smem[4u * 64u * 32u];
    threadgroup half* sA = smem;
    threadgroup half* sB = smem + 2u * 64u * 32u;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < M;
    const device half* ap = A + ulong(aok ? (m0 + lr) : 0u) * KA + kb + lc;
    const ulong wrow = ulong(n0 + lr);
    const device uchar* wp = W + wrow * (KA >> 1u) + ((kb + lc) >> 1u);
    const device uchar* sp = S + wrow * KG * 2u;
    const device uchar* bp = B + wrow * KG * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 wq = hc_w8(wp, FC_HP_ALIGNED16);
    const uint g0 = is_g32 ? (kb >> 5u) : (kb >> 6u);
    float sc = hc_bf(sp + g0 * 2u), bi = hc_bf(bp + g0 * 2u);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

#define HC_T64_STORE(ST) do { \
        const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
        threadgroup half4* d = (threadgroup half4*)(sB + ((ST) * 64u + lr) * 32u + lc); \
        HC_UNROLL for (uint w = 0u; w < 2u; ++w) { \
            const uint u = (w == 0u) ? wq.x : wq.y; \
            const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x); \
            d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y); \
        } \
        threadgroup uint4* a4 = (threadgroup uint4*)(sA + ((ST) * 64u + lr) * 32u + lc); \
        a4[0] = xa0; a4[1] = xa1; \
    } while (0)
#define HC_T64_MMA(ST) do { \
        HC_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a[4], bm[4]; \
            HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], sB + ((ST) * 64u + sg_n + 8u * j) * 32u + kk, 32u, ulong2(0, 0), true); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  sA + ((ST) * 64u + sg_m + 8u * i) * 32u + kk, 32u); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) \
                HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
        } \
    } while (0)

    HC_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint span = ke - kb;
    for (uint k0 = 0u; k0 < span; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (is_g32) {
            sc = hc_bf(sp + ((kb + k1) >> 5u) * 2u);
            bi = hc_bf(bp + ((kb + k1) >> 5u) * 2u);
        }
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        HC_T64_MMA(0u);
        HC_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < span;
        if (nxt) {
            wq = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
            const uint g2 = is_g32 ? ((kb + k2) >> 5u) : ((kb + k2) >> 6u);
            sc = hc_bf(sp + g2 * 2u);
            bi = hc_bf(bp + g2 * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        HC_T64_MMA(1u);
        if (nxt) {
            HC_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = m0 + sg_m + 8u * i + fm;
        if (r >= M) continue;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint col = n0 + sg_n + 8u * j + fn;
            const float v0 = acc[i][j].thread_elements()[0], v1 = acc[i][j].thread_elements()[1];
            if (n_tg.z == 1u) *(device half2*)(OUT + ulong(r) * R + col) = half2(half(hc_silu(v0 / float(HC))), half(hc_silu(v1 / float(HC))));
            else *(device float2*)(P + (ulong(tgid.z) * M + r) * R + col) = float2(v0, v1);
        }
    }
}

kernel void tfc_hc_up_t(
    const device uchar* W  [[buffer(0)]],
    const device uchar* S  [[buffer(1)]],
    const device uchar* B  [[buffer(2)]],
    const device half*  A  [[buffer(3)]],
    const device half*  NO [[buffer(4)]],
    device half*        X  [[buffer(5)]],
    constant uint&      M  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HP_GROUP_SIZE) && (FC_HP_GROUP_SIZE == 32u);
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N, BD = 64u / HC, KH = HC * D, KG = is_g32 ? (R >> 5u) : (R >> 6u);
    const uint d0 = tgid.x * BD, m0 = tgid.y * 64u;
    threadgroup half smem[4u * 64u * 32u];
    threadgroup half* sA = smem;
    threadgroup half* sB = smem + 2u * 64u * 32u;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < M;
    const device half* ap = A + ulong(aok ? (m0 + lr) : 0u) * R + lc;
    const ulong wrow = ulong((lr / BD) * D + d0 + (lr % BD));
    const device uchar* wp = W + wrow * (R >> 1u) + (lc >> 1u);
    const device uchar* sp = S + wrow * KG * 2u;
    const device uchar* bp = B + wrow * KG * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 wq = hc_w8(wp, FC_HP_ALIGNED16);
    float sc = hc_bf(sp), bi = hc_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

    HC_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < R; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (is_g32) {
            sc = hc_bf(sp + (k1 >> 5u) * 2u);
            bi = hc_bf(bp + (k1 >> 5u) * 2u);
        }
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        HC_T64_MMA(0u);
        HC_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < R;
        if (nxt) {
            wq = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
            const uint g2 = is_g32 ? (k2 >> 5u) : (k2 >> 6u);
            sc = hc_bf(sp + g2 * 2u);
            bi = hc_bf(bp + g2 * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        HC_T64_MMA(1u);
        if (nxt) {
            HC_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#undef HC_T64_STORE
#undef HC_T64_MMA
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sC = (threadgroup float*)smem;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[i][j], sC + (sg_m + 8u * i) * 64u + sg_n + 8u * j, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_iters = (64u * BD) / 128u;
    for (uint i = 0u; i < n_iters; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (gm >= M) continue;
        float acc_x = 0.0f;
        for (uint s = 0u; s < HC; ++s) {
            const uint k = s * D + d0 + dd;
            acc_x += hc_sigmoid(sC[r * 64u + s * BD + dd]) * float(NO[ulong(gm) * KH + k]);
        }
        X[ulong(gm) * D + d0 + dd] = half(acc_x / float(HC));
    }
}

// ============================================================================
// 7. Unquantized BF16 HyperConnections (M=1, M=2..8 Register-MMA, M>8 Tiled)
// ============================================================================
kernel void tfc_hc_down_bf16_m1(
    const device uchar* W   [[buffer(0)]],
    const device half*  NO  [[buffer(1)]],
    device half*        A   [[buffer(2)]],
    device float*       INJ [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D;
    const uint r_loc = sg >> 1u, half_sg = sg & 1u;
    const uint r = tgid * 4u + r_loc;
    threadgroup float red[4][2];
    if (r < N) {
        const device uchar* wr = W + ulong(r) * K * 2u;
        float acc = 0.0f;
        for (uint k = (half_sg * 32u + lane) * 8u; k < K; k += 512u) {
            const uint4 wu = hc_w16(wr + k * 2u, a16);
            const uint4 xu = *(const device uint4*)(NO + k);
            acc += dot(hc_bf4_u2(wu.xy), float4(as_type<half4>(xu.xy)))
                 + dot(hc_bf4_u2(wu.zw), float4(as_type<half4>(xu.zw)));
        }
        const float s = simd_sum(acc);
        if (lane == 0u) red[r_loc][half_sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && half_sg == 0u && r < N) {
        const float v = (red[r_loc][0] + red[r_loc][1]) / float(HC);
        if (r < R) A[r] = half(hc_silu(v));
        else if (FC_HP_COMBINE) INJ[r - R] = 2.0f * hc_sigmoid(v);
    }
}

// Fused RMSNorm + BF16 Down for M=1: 2 output rows per TG, SPS=(HC<=4?2:1) SGs per HC stream.
kernel void tfc_hc_downv_bf16_m1(
    const device uchar* W    [[buffer(0)]],
    const device float* H    [[buffer(1)]],
    const device uchar* WN   [[buffer(2)]],
    device half*        A    [[buffer(3)]],
    device float*       RINV [[buffer(4)]],
    device float*       INJ  [[buffer(5)]],
    constant float&     eps  [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D;
    const uint SPS = (HC <= 4u) ? 2u : 1u;
    const uint r0 = tgid * 2u;
    if (r0 >= N) return;
    const uint r1 = min(r0 + 1u, N - 1u);
    const uint st = sg / SPS, hs_i = sg % SPS;
    const device float* hs = H + ulong(st) * D;
    const device uchar* wn = WN + ulong(st) * D * 2u;
    const device uchar* w0 = W + (ulong(r0) * K + ulong(st) * D) * 2u;
    const device uchar* w1 = W + (ulong(r1) * K + ulong(st) * D) * 2u;
    float sq = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (uint c = (hs_i * 32u + lane) * 8u; c < D; c += SPS * 256u) {
        const float4 h0 = *(const device float4*)(hs + c);
        const float4 h1 = *(const device float4*)(hs + c + 4u);
        sq += dot(h0, h0) + dot(h1, h1);
        const uint4 wnu = hc_w16(wn + c * 2u, false);
        const float4 x0 = h0 * hc_bf4_u2(wnu.xy);
        const float4 x1 = h1 * hc_bf4_u2(wnu.zw);
        const uint4 u0 = hc_w16(w0 + c * 2u, a16);
        const uint4 u1 = hc_w16(w1 + c * 2u, a16);
        a0 += dot(hc_bf4_u2(u0.xy), x0) + dot(hc_bf4_u2(u0.zw), x1);
        a1 += dot(hc_bf4_u2(u1.xy), x0) + dot(hc_bf4_u2(u1.zw), x1);
    }
    const float sq_s = simd_sum(sq), a0_s = simd_sum(a0), a1_s = simd_sum(a1);
    threadgroup float rsq[8][2], ra0[8][2], ra1[8][2];
    if (lane == 0u) {
        rsq[st][hs_i] = sq_s;
        ra0[st][hs_i] = a0_s;
        ra1[st][hs_i] = a1_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float q0 = 0.0f, q1 = 0.0f;
        if (lane < HC) {
            const float sq_t = (SPS == 2u) ? (rsq[lane][0] + rsq[lane][1]) : rsq[lane][0];
            const float a0_t = (SPS == 2u) ? (ra0[lane][0] + ra0[lane][1]) : ra0[lane][0];
            const float a1_t = (SPS == 2u) ? (ra1[lane][0] + ra1[lane][1]) : ra1[lane][0];
            const float rinv = rsqrt(sq_t / float(D) + eps);
            if (tgid == 0u) RINV[lane] = rinv;
            q0 = a0_t * rinv;
            q1 = a1_t * rinv;
        }
        const float tot0 = simd_sum(q0);
        const float tot1 = simd_sum(q1);
        if (lane == 0u) {
            const float v0 = tot0 / float(HC);
            if (r0 < R) A[r0] = half(hc_silu(v0));
            else if (FC_HP_COMBINE) INJ[r0 - R] = 2.0f * hc_sigmoid(v0);
            if (r0 + 1u < N) {
                const float v1 = tot1 / float(HC);
                if (r0 + 1u < R) A[r0 + 1u] = half(hc_silu(v1));
                else if (FC_HP_COMBINE) INJ[r0 + 1u - R] = 2.0f * hc_sigmoid(v1);
            }
        }
    }
}

kernel void tfc_hc_up_bf16_m1(
    const device uchar* W  [[buffer(0)]],
    const device half*  A  [[buffer(1)]],
    const device half*  NO [[buffer(2)]],
    device half*        X  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint d = tgid * 8u + sg;
    float sum = 0.0f;
    if (R == 256u) {
        const uint4 au = *(const device uint4*)(A + lane * 8u);
        const float4 a0 = float4(as_type<half4>(au.xy));
        const float4 a1 = float4(as_type<half4>(au.zw));
        if (HC == 4u) {
            const uint4 w0 = hc_w16(W + ((0ul * D + d) * R + lane * 8u) * 2u, a16);
            const uint4 w1 = hc_w16(W + ((1ul * D + d) * R + lane * 8u) * 2u, a16);
            const uint4 w2 = hc_w16(W + ((2ul * D + d) * R + lane * 8u) * 2u, a16);
            const uint4 w3 = hc_w16(W + ((3ul * D + d) * R + lane * 8u) * 2u, a16);
            const float u0 = simd_sum(dot(hc_bf4_u2(w0.xy), a0) + dot(hc_bf4_u2(w0.zw), a1));
            const float u1 = simd_sum(dot(hc_bf4_u2(w1.xy), a0) + dot(hc_bf4_u2(w1.zw), a1));
            const float u2 = simd_sum(dot(hc_bf4_u2(w2.xy), a0) + dot(hc_bf4_u2(w2.zw), a1));
            const float u3 = simd_sum(dot(hc_bf4_u2(w3.xy), a0) + dot(hc_bf4_u2(w3.zw), a1));
            if (lane == 0u) {
                sum = hc_sigmoid(u0) * float(NO[0ul * D + d])
                    + hc_sigmoid(u1) * float(NO[1ul * D + d])
                    + hc_sigmoid(u2) * float(NO[2ul * D + d])
                    + hc_sigmoid(u3) * float(NO[3ul * D + d]);
            }
        } else {
            for (uint st = 0u; st < HC; ++st) {
                const uint4 wu = hc_w16(W + ((ulong(st) * D + d) * R + lane * 8u) * 2u, a16);
                const float u = simd_sum(dot(hc_bf4_u2(wu.xy), a0) + dot(hc_bf4_u2(wu.zw), a1));
                if (lane == 0u) sum += hc_sigmoid(u) * float(NO[ulong(st) * D + d]);
            }
        }
    } else {
        for (uint st = 0u; st < HC; ++st) {
            const device uchar* wr = W + (ulong(st) * D + d) * R * 2u;
            float acc = 0.0f;
            for (uint k = lane * 8u; k < R; k += 256u) {
                const uint4 au = *(const device uint4*)(A + k);
                const uint4 wu = hc_w16(wr + k * 2u, a16);
                acc += dot(hc_bf4_u2(wu.xy), float4(as_type<half4>(au.xy)))
                     + dot(hc_bf4_u2(wu.zw), float4(as_type<half4>(au.zw)));
            }
            const float u = simd_sum(acc);
            if (lane == 0u) sum += hc_sigmoid(u) * float(NO[ulong(st) * D + d]);
        }
    }
    if (lane == 0u) X[d] = half(sum / float(HC));
}

// Fused BF16 Up for M=1: reads H, WN, RINV directly (paired with tfc_hc_downv_bf16_m1, eliminates NO buffer).
kernel void tfc_hc_upv_bf16_m1(
    const device uchar* W    [[buffer(0)]],
    const device half*  A    [[buffer(1)]],
    const device float* H    [[buffer(2)]],
    const device uchar* WN   [[buffer(3)]],
    const device float* RINV [[buffer(4)]],
    device half*        X    [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint d = tgid * 8u + sg;
    float sum = 0.0f;
    if (R == 256u) {
        const uint4 au = *(const device uint4*)(A + lane * 8u);
        const float4 a0 = float4(as_type<half4>(au.xy));
        const float4 a1 = float4(as_type<half4>(au.zw));
        if (HC == 4u) {
            const uint4 w0 = hc_w16(W + ((0ul * D + d) * R + lane * 8u) * 2u, a16);
            const uint4 w1 = hc_w16(W + ((1ul * D + d) * R + lane * 8u) * 2u, a16);
            const uint4 w2 = hc_w16(W + ((2ul * D + d) * R + lane * 8u) * 2u, a16);
            const uint4 w3 = hc_w16(W + ((3ul * D + d) * R + lane * 8u) * 2u, a16);
            const float u0 = simd_sum(dot(hc_bf4_u2(w0.xy), a0) + dot(hc_bf4_u2(w0.zw), a1));
            const float u1 = simd_sum(dot(hc_bf4_u2(w1.xy), a0) + dot(hc_bf4_u2(w1.zw), a1));
            const float u2 = simd_sum(dot(hc_bf4_u2(w2.xy), a0) + dot(hc_bf4_u2(w2.zw), a1));
            const float u3 = simd_sum(dot(hc_bf4_u2(w3.xy), a0) + dot(hc_bf4_u2(w3.zw), a1));
            if (lane == 0u) {
                const float n0 = H[0ul * D + d] * RINV[0] * hc_bf(WN + (0ul * D + d) * 2u);
                const float n1 = H[1ul * D + d] * RINV[1] * hc_bf(WN + (1ul * D + d) * 2u);
                const float n2 = H[2ul * D + d] * RINV[2] * hc_bf(WN + (2ul * D + d) * 2u);
                const float n3 = H[3ul * D + d] * RINV[3] * hc_bf(WN + (3ul * D + d) * 2u);
                sum = hc_sigmoid(u0) * n0 + hc_sigmoid(u1) * n1 + hc_sigmoid(u2) * n2 + hc_sigmoid(u3) * n3;
            }
        } else {
            for (uint st = 0u; st < HC; ++st) {
                const uint4 wu = hc_w16(W + ((ulong(st) * D + d) * R + lane * 8u) * 2u, a16);
                const float u = simd_sum(dot(hc_bf4_u2(wu.xy), a0) + dot(hc_bf4_u2(wu.zw), a1));
                if (lane == 0u) {
                    const float ns = H[ulong(st) * D + d] * RINV[st] * hc_bf(WN + (ulong(st) * D + d) * 2u);
                    sum += hc_sigmoid(u) * ns;
                }
            }
        }
    } else {
        for (uint st = 0u; st < HC; ++st) {
            const device uchar* wr = W + (ulong(st) * D + d) * R * 2u;
            float acc = 0.0f;
            for (uint k = lane * 8u; k < R; k += 256u) {
                const uint4 au = *(const device uint4*)(A + k);
                const uint4 wu = hc_w16(wr + k * 2u, a16);
                acc += dot(hc_bf4_u2(wu.xy), float4(as_type<half4>(au.xy)))
                     + dot(hc_bf4_u2(wu.zw), float4(as_type<half4>(au.zw)));
            }
            const float u = simd_sum(acc);
            if (lane == 0u) {
                const float ns = H[ulong(st) * D + d] * RINV[st] * hc_bf(WN + (ulong(st) * D + d) * 2u);
                sum += hc_sigmoid(u) * ns;
            }
        }
    }
    if (lane == 0u) X[d] = half(sum / float(HC));
}

kernel void tfc_hc_down_bf16_m8(
    const device uchar* W   [[buffer(0)]],
    const device half*  NO  [[buffer(1)]],
    device half*        A   [[buffer(2)]],
    device float*       INJ [[buffer(3)]],
    constant uint&      M   [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, KG = K >> 6u;
    constexpr uint KS = 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = NO + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = NO + ulong(m1ok ? (fn + 1u) : 0u) * K;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < KG; g += KS) {
        const device uchar* wp = W + (ulong(n) * K + 64u * g + 16u * b) * 2u;
        const uint4 wu0 = hc_w16(wp + 0u, a16);
        const uint4 wu1 = hc_w16(wp + 16u, a16);
        const half4 h0 = hc_bf4_h4(wu0.xy), h1 = hc_bf4_h4(wu0.zw);
        const half4 h2 = hc_bf4_h4(wu1.xy), h3 = hc_bf4_h4(wu1.zw);
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        simdgroup_half8x8 Am;
        Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, Am, Bm[0], C);
        Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, Am, Bm[1], C);
        Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, Am, Bm[2], C);
        Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, Am, Bm[3], C);
        Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, Am, Bm[4], C);
        Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, Am, Bm[5], C);
        Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, Am, Bm[6], C);
        Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, Am, Bm[7], C);
    }
    threadgroup float red[KS][65];
    red[sg][fm * 8u + fn]      = C.thread_elements()[0];
    red[sg][fm * 8u + fn + 1u] = C.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            HC_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k][r * 8u + m];
            if (gn < R) A[ulong(m) * R + gn] = half(hc_silu(v / float(HC)));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(v / float(HC));
        }
    }
}

template <uint KS, uint HC_CAP>
kernel void tfc_hc_up_bf16_m8_impl(
    const device uchar* W  [[buffer(0)]],
    const device half*  A  [[buffer(1)]],
    const device half*  NO [[buffer(2)]],
    device half*        X  [[buffer(3)]],
    constant uint&      M  [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K_H = HC * D, KG = R >> 6u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    simdgroup_float8x8 C[HC_CAP];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) C[st] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < KG; g += KS) {
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const ulong row = ulong(st) * D + d0 + fm;
                const device uchar* wp = W + (row * R + 64u * g + 16u * b) * 2u;
                const uint4 wu0 = hc_w16(wp + 0u, a16);
                const uint4 wu1 = hc_w16(wp + 16u, a16);
                const half4 h0 = hc_bf4_h4(wu0.xy), h1 = hc_bf4_h4(wu0.zw);
                const half4 h2 = hc_bf4_h4(wu1.xy), h3 = hc_bf4_h4(wu1.zw);
                simdgroup_half8x8 Am;
                Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C[st], Am, Bm[0], C[st]);
                Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C[st], Am, Bm[1], C[st]);
                Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C[st], Am, Bm[2], C[st]);
                Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C[st], Am, Bm[3], C[st]);
                Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C[st], Am, Bm[4], C[st]);
                Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C[st], Am, Bm[5], C[st]);
                Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C[st], Am, Bm[6], C[st]);
                Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C[st], Am, Bm[7], C[st]);
            }
        }
    }
    threadgroup float red[KS][HC_CAP][65];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
        if (st < HC) {
            red[sg][st][fm * 8u + fn]      = C[st].thread_elements()[0];
            red[sg][st][fm * 8u + fn + 1u] = C[st].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 64u; e += 32u * KS) {
        const uint m = e >> 3u, r = e & 7u;
        if (m < M) {
            const uint d = d0 + r;
            float sum = 0.0f;
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    float u = 0.0f;
                    HC_UNROLL for (uint k = 0u; k < KS; ++k) u += red[k][st][r * 8u + m];
                    sum += hc_sigmoid(u) * float(NO[ulong(m) * K_H + ulong(st) * D + d]);
                }
            }
            X[ulong(m) * D + d] = half(sum / float(HC));
        }
    }
}

#define INST_HC_UP_BF16_M8(KS) \
    template [[host_name("tfc_hc_up_bf16_m8_ks" #KS "_hc4")]] kernel void tfc_hc_up_bf16_m8_impl<KS##u, 4u>(const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_up_bf16_m8_ks" #KS "_hc8")]] kernel void tfc_hc_up_bf16_m8_impl<KS##u, 8u>(const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint, uint)

INST_HC_UP_BF16_M8(1);
INST_HC_UP_BF16_M8(2);
INST_HC_UP_BF16_M8(4);
INST_HC_UP_BF16_M8(8);
#undef INST_HC_UP_BF16_M8

// Zero-threadgroup-memory, zero-barrier BF16 Up for M=2..8: 4 independent SGs per TG (32 output dims/TG).
template <uint HC_CAP>
kernel void tfc_hc_up_bf16_m8_nosmem_impl(
    const device uchar* W  [[buffer(0)]],
    const device half*  A  [[buffer(1)]],
    const device half*  NO [[buffer(2)]],
    device half*        X  [[buffer(3)]],
    constant uint&      M  [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K_H = HC * D, KG = R >> 6u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint d0 = (tgid * 4u + sg) * 8u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    simdgroup_float8x8 C[HC_CAP];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) C[st] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0u; g < KG; ++g) {
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const ulong row = ulong(st) * D + d0 + fm;
                const device uchar* wp = W + (row * R + 64u * g + 16u * b) * 2u;
                const uint4 wu0 = hc_w16(wp + 0u, a16);
                const uint4 wu1 = hc_w16(wp + 16u, a16);
                const half4 h0 = hc_bf4_h4(wu0.xy), h1 = hc_bf4_h4(wu0.zw);
                const half4 h2 = hc_bf4_h4(wu1.xy), h3 = hc_bf4_h4(wu1.zw);
                simdgroup_half8x8 Am;
                Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C[st], Am, Bm[0], C[st]);
                Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C[st], Am, Bm[1], C[st]);
                Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C[st], Am, Bm[2], C[st]);
                Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C[st], Am, Bm[3], C[st]);
                Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C[st], Am, Bm[4], C[st]);
                Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C[st], Am, Bm[5], C[st]);
                Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C[st], Am, Bm[6], C[st]);
                Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C[st], Am, Bm[7], C[st]);
            }
        }
    }
    const uint d = d0 + fm;
    if (m0ok) {
        float s0 = 0.0f;
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) s0 += hc_sigmoid(C[st].thread_elements()[0]) * float(NO[ulong(fn) * K_H + ulong(st) * D + d]);
        }
        X[ulong(fn) * D + d] = half(s0 / float(HC));
    }
    if (m1ok) {
        float s1 = 0.0f;
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) s1 += hc_sigmoid(C[st].thread_elements()[1]) * float(NO[ulong(fn + 1u) * K_H + ulong(st) * D + d]);
        }
        X[ulong(fn + 1u) * D + d] = half(s1 / float(HC));
    }
}

template [[host_name("tfc_hc_up_bf16_m8_nosmem_hc4")]] kernel void tfc_hc_up_bf16_m8_nosmem_impl<4u>(const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint);
template [[host_name("tfc_hc_up_bf16_m8_nosmem_hc8")]] kernel void tfc_hc_up_bf16_m8_nosmem_impl<8u>(const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint);

kernel void tfc_hc_inj_bf16(
    const device uchar* W   [[buffer(0)]],
    const device half*  NO  [[buffer(1)]],
    device float*       INJ [[buffer(2)]],
    constant uint&      M   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint m = tgid.x, st = tgid.y;
    if (m >= M || st >= HC) return;
    const uint K = HC * D;
    const device uchar* wr = W + ulong(R + st) * K * 2u;
    const device half* nr = NO + ulong(m) * K;
    float acc = 0.0f;
    for (uint k = tid * 8u; k < K; k += 2048u) {
        const uint4 wu = hc_w16(wr + k * 2u, a16);
        const uint4 xu = *(const device uint4*)(nr + k);
        acc += dot(hc_bf4_u2(wu.xy), float4(as_type<half4>(xu.xy)))
             + dot(hc_bf4_u2(wu.zw), float4(as_type<half4>(xu.zw)));
    }
    threadgroup float red[8];
    const float s = simd_sum(acc);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
        INJ[ulong(m) * HC + st] = 2.0f * hc_sigmoid(tot / float(HC));
    }
}

#define HC_BF16_T64_LOAD(WP, AP, KOFF, AL) do { \
    const device uchar* _w = (WP) + ulong(KOFF) * 2u; \
    const uint4 _wu0 = hc_w16(_w + 0u, (AL)); \
    const uint4 _wu1 = hc_w16(_w + 16u, (AL)); \
    bw0 = hc_bf4_h4(_wu0.xy); \
    bw1 = hc_bf4_h4(_wu0.zw); \
    bw2 = hc_bf4_h4(_wu1.xy); \
    bw3 = hc_bf4_h4(_wu1.zw); \
    if (aok) { const device uint4* _xp = (const device uint4*)((AP) + (KOFF)); xa0 = _xp[0]; xa1 = _xp[1]; } \
} while (0)

#define HC_BF16_T64_STORE(ST) do { \
    threadgroup half4* _d = (threadgroup half4*)(sB + ((ST) * 64u + lr) * 32u + lc); \
    _d[0] = bw0; _d[1] = bw1; _d[2] = bw2; _d[3] = bw3; \
    threadgroup uint4* _a4 = (threadgroup uint4*)(sA + ((ST) * 64u + lr) * 32u + lc); \
    _a4[0] = xa0; _a4[1] = xa1; \
} while (0)

#define HC_BF16_T64_MMA(ST) do { \
    HC_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
        simdgroup_half8x8 a[4], bm[4]; \
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], sB + ((ST) * 64u + sg_n + 8u * j) * 32u + kk, 32u, ulong2(0, 0), true); \
        HC_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  sA + ((ST) * 64u + sg_m + 8u * i) * 32u + kk, 32u); \
        HC_UNROLL for (uint i = 0u; i < 4u; ++i) \
            HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
    } \
} while (0)

kernel void tfc_hc_down_bf16_t(
    const device uchar* W   [[buffer(0)]],
    const device half*  A   [[buffer(1)]],
    device half*        OUT [[buffer(2)]],
    constant uint&      M   [[buffer(3)]],
    device float*       P   [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint HC = FC_HP_HC, R = FC_HP_DIM_N, KA = HC * FC_HP_DIM_D;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    const uint kb = tgid.z * (KA / n_tg.z), ke = kb + KA / n_tg.z;
    threadgroup half smem[4u * 64u * 32u];
    threadgroup half* sA = smem;
    threadgroup half* sB = smem + 2u * 64u * 32u;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < M;
    const device half* ap = A + ulong(aok ? (m0 + lr) : 0u) * KA + kb + lc;
    const ulong wrow = ulong(n0 + lr);
    const device uchar* wp = W + (wrow * KA + kb + lc) * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    half4 bw0, bw1, bw2, bw3;
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    HC_BF16_T64_LOAD(wp, ap, 0u, a16);
    HC_BF16_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint span = ke - kb;
    for (uint k0 = 0u; k0 < span; k0 += 64u) {
        const uint k1 = k0 + 32u;
        HC_BF16_T64_LOAD(wp, ap, k1, a16);
        HC_BF16_T64_MMA(0u);
        HC_BF16_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < span;
        if (nxt) HC_BF16_T64_LOAD(wp, ap, k2, a16);
        HC_BF16_T64_MMA(1u);
        if (nxt) {
            HC_BF16_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = m0 + sg_m + 8u * i + fm;
        if (r >= M) continue;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint col = n0 + sg_n + 8u * j + fn;
            const float v0 = acc[i][j].thread_elements()[0], v1 = acc[i][j].thread_elements()[1];
            if (n_tg.z == 1u) *(device half2*)(OUT + ulong(r) * R + col) = half2(half(hc_silu(v0 / float(HC))), half(hc_silu(v1 / float(HC))));
            else *(device float2*)(P + (ulong(tgid.z) * M + r) * R + col) = float2(v0, v1);
        }
    }
}

kernel void tfc_hc_up_bf16_t(
    const device uchar* W  [[buffer(0)]],
    const device half*  A  [[buffer(1)]],
    const device half*  NO [[buffer(2)]],
    device half*        X  [[buffer(3)]],
    constant uint&      M  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N, BD = 64u / HC, KH = HC * D;
    const uint d0 = tgid.x * BD, m0 = tgid.y * 64u;
    threadgroup half smem[4u * 64u * 32u];
    threadgroup half* sA = smem;
    threadgroup half* sB = smem + 2u * 64u * 32u;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < M;
    const device half* ap = A + ulong(aok ? (m0 + lr) : 0u) * R + lc;
    const ulong wrow = ulong((lr / BD) * D + d0 + (lr % BD));
    const device uchar* wp = W + (wrow * R + lc) * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    half4 bw0, bw1, bw2, bw3;
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    HC_BF16_T64_LOAD(wp, ap, 0u, a16);
    HC_BF16_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < R; k0 += 64u) {
        const uint k1 = k0 + 32u;
        HC_BF16_T64_LOAD(wp, ap, k1, a16);
        HC_BF16_T64_MMA(0u);
        HC_BF16_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < R;
        if (nxt) HC_BF16_T64_LOAD(wp, ap, k2, a16);
        HC_BF16_T64_MMA(1u);
        if (nxt) {
            HC_BF16_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#undef HC_BF16_T64_LOAD
#undef HC_BF16_T64_STORE
#undef HC_BF16_T64_MMA
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sC = (threadgroup float*)smem;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[i][j], sC + (sg_m + 8u * i) * 64u + sg_n + 8u * j, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_iters = (64u * BD) / 128u;
    for (uint i = 0u; i < n_iters; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (gm >= M) continue;
        float acc_x = 0.0f;
        for (uint s = 0u; s < HC; ++s) {
            const uint k = s * D + d0 + dd;
            acc_x += hc_sigmoid(sC[r * 64u + s * BD + dd]) * float(NO[ulong(gm) * KH + k]);
        }
        X[ulong(gm) * D + d0 + dd] = half(acc_x / float(HC));
    }
}

// ============================================================================
// 7b. Affine Q8_g16 320B-Superblock HyperConnections (M=1 & M=2..8 Up/Reduce; MSL 3.0+)
// ============================================================================
// Q8_HC layout: [N][K/256] * 320 B (64B-aligned 5x64B superblocks: 256B uint8 W + 64B half2 SB).
// Guarantees 100% 64B-aligned cache-line bursts with zero split-line loads and a single DRAM/TLB stream.

// Stream-split fused RMSNorm + Affine Q8_g16 Down for M=1:
// grid = ((N + 3) / 4, HC, 1), threads = ((D >= 2048) ? 4 : 2) * 32 (4 rows/TG, 16 elems/lane -> 1 pass for D=1024/2048).
// Writes APART[st * N_STRIDE + r] = dot(W_st, H_st * WN_st) * rinv[st], and RINV[st].
kernel void tfc_hc_downv_q8_st_m1(
    const device uchar* Q8    [[buffer(0)]],
    const device float* H     [[buffer(1)]],
    const device uchar* WN    [[buffer(2)]],
    device float*       APART [[buffer(3)]],
    device float*       RINV  [[buffer(4)]],
    constant float&     eps   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint N_STRIDE = (N + 3u) & ~3u;
    const uint K = HC * D;
    const ulong row_stride = ulong(K >> 8u) * 320ul;
    const uint SPS = (D >= 2048u) ? 4u : 2u;
    const uint r0 = tgid.x * 4u, st = tgid.y;
    if (r0 >= N || st >= HC) return;
    const device float* hs = H + ulong(st) * D;
    const device uchar* wn = WN + ulong(st) * D * 2u;
    float sq = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = (sg * 32u + lane) * 16u; c < D; c += SPS * 512u) {
        const device float4* hp = (const device float4*)(hs + c);
        const float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
        sq += (dot(h0, h0) + dot(h1, h1)) + (dot(h2, h2) + dot(h3, h3));
        const uint4 wnu0 = hc_w16(wn + c * 2u, a16);
        const uint4 wnu1 = hc_w16(wn + (c + 8u) * 2u, a16);
        const float4 x0 = h0 * hc_bf4_u2(wnu0.xy);
        const float4 x1 = h1 * hc_bf4_u2(wnu0.zw);
        const float4 x2 = h2 * hc_bf4_u2(wnu1.xy);
        const float4 x3 = h3 * hc_bf4_u2(wnu1.zw);
        const float4 xsum4 = (x0 + x1) + (x2 + x3);
        const float xs = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);
        const uint k = st * D + c;
        const ulong sb_off = ulong(k >> 8u) * 320ul;
        const uint q = (k >> 4u) & 15u;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint r = min(r0 + j, N - 1u);
            const device uchar* bp = Q8 + ulong(r) * row_stride + sb_off;
            const uint4 wq = *(const device uint4*)(bp + q * 16u);
            const half2 sb = *(const device half2*)(bp + 256u + q * 4u);
            const float d0 = dot(float4(as_type<uchar4>(wq.x)), x0) + dot(float4(as_type<uchar4>(wq.y)), x1);
            const float d1 = dot(float4(as_type<uchar4>(wq.z)), x2) + dot(float4(as_type<uchar4>(wq.w)), x3);
            acc[j] = fma(float(sb.x), d0 + d1, fma(float(sb.y), xs, acc[j]));
        }
    }
    const float sq_s = simd_sum(sq);
    threadgroup float rsq[4];
    threadgroup float ra[4][4];
    if (lane == 0u) rsq[sg] = sq_s;
    HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const float s = simd_sum(acc[j]);
        if (lane == 0u) ra[j][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float sq_t = 0.0f;
        for (uint p = 0u; p < SPS; ++p) sq_t += rsq[p];
        const float rinv = rsqrt(sq_t / float(D) + eps);
        if (tgid.x == 0u) RINV[st] = rinv;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint r = r0 + j;
            if (r < N) {
                float at = 0.0f;
                for (uint p = 0u; p < SPS; ++p) at += ra[j][p];
                APART[ulong(st) * N_STRIDE + r] = at * rinv;
            }
        }
    }
}

// Zero-barrier, zero-threadgroup-memory fused APART reduction + INJ + Affine Q8_g16 Up for M=1:
// grid = (D / 8, 1, 1), threads = 128 (4 SGs, 2 output dims per SG = 1024 SGs, contiguous 320B bursts).
kernel void tfc_hc_upv_q8_fap_m1(
    const device uchar* Q8    [[buffer(0)]],
    const device float* APART [[buffer(1)]],
    const device float* H     [[buffer(2)]],
    const device uchar* WN    [[buffer(3)]],
    const device float* RINV  [[buffer(4)]],
    device half*        X     [[buffer(5)]],
    device float*       INJ   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint N_STRIDE = (N + 3u) & ~3u;
    const ulong row_stride = ulong(R >> 8u) * 320ul;
    const float inv_hc = 1.0f / float(HC);
    if (FC_HP_COMBINE && tgid == 0u && sg == 0u && lane < HC) {
        float vi = 0.0f;
        for (uint st = 0u; st < HC; ++st) vi += APART[ulong(st) * N_STRIDE + R + lane];
        INJ[lane] = 2.0f * hc_sigmoid(vi * inv_hc);
    }
    const uint q = lane & 15u, j = lane >> 4u;
    const uint d = (tgid * 4u + sg) * 2u + j;
    float sum = 0.0f;
    if (R == 256u) {
        const uint c = q * 16u;
        float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
        if (HC == 4u) {
            s0 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 0u)  + *(const device float4*)(APART + 1ul * N_STRIDE + c + 0u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 0u)  + *(const device float4*)(APART + 3ul * N_STRIDE + c + 0u));
            s1 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 4u)  + *(const device float4*)(APART + 1ul * N_STRIDE + c + 4u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 4u)  + *(const device float4*)(APART + 3ul * N_STRIDE + c + 4u));
            s2 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 8u)  + *(const device float4*)(APART + 1ul * N_STRIDE + c + 8u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 8u)  + *(const device float4*)(APART + 3ul * N_STRIDE + c + 8u));
            s3 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 12u) + *(const device float4*)(APART + 1ul * N_STRIDE + c + 12u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 12u) + *(const device float4*)(APART + 3ul * N_STRIDE + c + 12u));
        } else {
            for (uint st = 0u; st < HC; ++st) {
                const device float4* ap = (const device float4*)(APART + ulong(st) * N_STRIDE + c);
                s0 += ap[0]; s1 += ap[1]; s2 += ap[2]; s3 += ap[3];
            }
        }
        const float4 a0 = float4(hc_silu(s0.x * inv_hc), hc_silu(s0.y * inv_hc), hc_silu(s0.z * inv_hc), hc_silu(s0.w * inv_hc));
        const float4 a1 = float4(hc_silu(s1.x * inv_hc), hc_silu(s1.y * inv_hc), hc_silu(s1.z * inv_hc), hc_silu(s1.w * inv_hc));
        const float4 a2 = float4(hc_silu(s2.x * inv_hc), hc_silu(s2.y * inv_hc), hc_silu(s2.z * inv_hc), hc_silu(s2.w * inv_hc));
        const float4 a3 = float4(hc_silu(s3.x * inv_hc), hc_silu(s3.y * inv_hc), hc_silu(s3.z * inv_hc), hc_silu(s3.w * inv_hc));
        const float4 as4 = (a0 + a1) + (a2 + a3);
        const float asum = (as4.x + as4.y) + (as4.z + as4.w);
        if (HC == 4u) {
            const ulong r0 = 0ul * D + d, r1 = 1ul * D + d, r2 = 2ul * D + d, r3 = 3ul * D + d;
            const device uchar* b0 = Q8 + r0 * 320ul;
            const device uchar* b1 = Q8 + r1 * 320ul;
            const device uchar* b2 = Q8 + r2 * 320ul;
            const device uchar* b3 = Q8 + r3 * 320ul;
            const uint4 w0 = *(const device uint4*)(b0 + c);
            const uint4 w1 = *(const device uint4*)(b1 + c);
            const uint4 w2 = *(const device uint4*)(b2 + c);
            const uint4 w3 = *(const device uint4*)(b3 + c);
            const half2 sb0 = *(const device half2*)(b0 + 256u + q * 4u);
            const half2 sb1 = *(const device half2*)(b1 + 256u + q * 4u);
            const half2 sb2 = *(const device half2*)(b2 + 256u + q * 4u);
            const half2 sb3 = *(const device half2*)(b3 + 256u + q * 4u);
            float u0 = fma(float(sb0.x), (dot(float4(as_type<uchar4>(w0.x)), a0) + dot(float4(as_type<uchar4>(w0.y)), a1)) + (dot(float4(as_type<uchar4>(w0.z)), a2) + dot(float4(as_type<uchar4>(w0.w)), a3)), float(sb0.y) * asum);
            float u1 = fma(float(sb1.x), (dot(float4(as_type<uchar4>(w1.x)), a0) + dot(float4(as_type<uchar4>(w1.y)), a1)) + (dot(float4(as_type<uchar4>(w1.z)), a2) + dot(float4(as_type<uchar4>(w1.w)), a3)), float(sb1.y) * asum);
            float u2 = fma(float(sb2.x), (dot(float4(as_type<uchar4>(w2.x)), a0) + dot(float4(as_type<uchar4>(w2.y)), a1)) + (dot(float4(as_type<uchar4>(w2.z)), a2) + dot(float4(as_type<uchar4>(w2.w)), a3)), float(sb2.y) * asum);
            float u3 = fma(float(sb3.x), (dot(float4(as_type<uchar4>(w3.x)), a0) + dot(float4(as_type<uchar4>(w3.y)), a1)) + (dot(float4(as_type<uchar4>(w3.z)), a2) + dot(float4(as_type<uchar4>(w3.w)), a3)), float(sb3.y) * asum);
            HC_UNROLL for (uint off = 1u; off < 16u; off <<= 1u) {
                u0 += simd_shuffle_xor(u0, off);
                u1 += simd_shuffle_xor(u1, off);
                u2 += simd_shuffle_xor(u2, off);
                u3 += simd_shuffle_xor(u3, off);
            }
            if (q == 0u) {
                const float n0 = H[r0] * RINV[0] * hc_bf(WN + r0 * 2ul);
                const float n1 = H[r1] * RINV[1] * hc_bf(WN + r1 * 2ul);
                const float n2 = H[r2] * RINV[2] * hc_bf(WN + r2 * 2ul);
                const float n3 = H[r3] * RINV[3] * hc_bf(WN + r3 * 2ul);
                sum = hc_sigmoid(u0) * n0 + hc_sigmoid(u1) * n1 + hc_sigmoid(u2) * n2 + hc_sigmoid(u3) * n3;
            }
        } else {
            for (uint st = 0u; st < HC; ++st) {
                const ulong row = ulong(st) * D + d;
                const device uchar* bp = Q8 + row * 320ul;
                const uint4 wq = *(const device uint4*)(bp + c);
                const half2 sb = *(const device half2*)(bp + 256u + q * 4u);
                float u = fma(float(sb.x), (dot(float4(as_type<uchar4>(wq.x)), a0) + dot(float4(as_type<uchar4>(wq.y)), a1)) + (dot(float4(as_type<uchar4>(wq.z)), a2) + dot(float4(as_type<uchar4>(wq.w)), a3)), float(sb.y) * asum);
                HC_UNROLL for (uint off = 1u; off < 16u; off <<= 1u) u += simd_shuffle_xor(u, off);
                if (q == 0u) sum += hc_sigmoid(u) * (H[row] * RINV[st] * hc_bf(WN + row * 2ul));
            }
        }
    } else {
        for (uint st = 0u; st < HC; ++st) {
            const ulong row = ulong(st) * D + d;
            float u = 0.0f;
            for (uint c = q * 16u; c < R; c += 256u) {
                float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
                for (uint s = 0u; s < HC; ++s) {
                    const device float4* ap = (const device float4*)(APART + ulong(s) * N_STRIDE + c);
                    s0 += ap[0]; s1 += ap[1]; s2 += ap[2]; s3 += ap[3];
                }
                const float4 a0 = float4(hc_silu(s0.x * inv_hc), hc_silu(s0.y * inv_hc), hc_silu(s0.z * inv_hc), hc_silu(s0.w * inv_hc));
                const float4 a1 = float4(hc_silu(s1.x * inv_hc), hc_silu(s1.y * inv_hc), hc_silu(s1.z * inv_hc), hc_silu(s1.w * inv_hc));
                const float4 a2 = float4(hc_silu(s2.x * inv_hc), hc_silu(s2.y * inv_hc), hc_silu(s2.z * inv_hc), hc_silu(s2.w * inv_hc));
                const float4 a3 = float4(hc_silu(s3.x * inv_hc), hc_silu(s3.y * inv_hc), hc_silu(s3.z * inv_hc), hc_silu(s3.w * inv_hc));
                const float4 as4 = (a0 + a1) + (a2 + a3);
                const float asum = (as4.x + as4.y) + (as4.z + as4.w);
                const device uchar* bp = Q8 + row * row_stride + ulong(c >> 8u) * 320ul;
                const uint4 wq = *(const device uint4*)(bp + q * 16u);
                const half2 sb = *(const device half2*)(bp + 256u + q * 4u);
                const float dp = (dot(float4(as_type<uchar4>(wq.x)), a0) + dot(float4(as_type<uchar4>(wq.y)), a1))
                               + (dot(float4(as_type<uchar4>(wq.z)), a2) + dot(float4(as_type<uchar4>(wq.w)), a3));
                u = fma(float(sb.x), dp, fma(float(sb.y), asum, u));
            }
            HC_UNROLL for (uint off = 1u; off < 16u; off <<= 1u) u += simd_shuffle_xor(u, off);
            if (q == 0u) sum += hc_sigmoid(u) * (H[row] * RINV[st] * hc_bf(WN + row * 2ul));
        }
    }
    if (q == 0u) X[d] = half(sum * inv_hc);
}

// Fused RMSNorm + Affine Q8_g16 320B-Superblock Native simdgroup_half8x8 Down for M=2..8 (2-dispatch, zero APART; MSL 3.0+):
// Scales unnormalized (H * WN) by 0.125f before FP16 MMA (overflow ceiling ~524k, 10-bit mantissa) and restores *8.0f.
// grid = ((N + 7) / 8, 1, 1), threads = 512 (16 SGs partitioned SPS = 16 / HC per stream; requires HC in {1,2,4,8}).
// Writes half* A[M, R], float* INJ[M, HC] (when FC_HP_COMBINE), and float* RINV[M, HC].
// Paired with tfc_hc_upv_q8_m8.
kernel void tfc_hc_downv_q8_m8(
    const device uchar* Q8   [[buffer(0)]],
    const device float* H    [[buffer(1)]],
    const device uchar* WN   [[buffer(2)]],
    device half*        A    [[buffer(3)]],
    device float*       INJ  [[buffer(4)]],
    device float*       RINV [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    constant float&     eps  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, DG = D >> 6u;
    const ulong row_stride = ulong(K >> 8u) * 320ul;
    const uint SPS = 16u / HC;
    const uint st = sg / SPS, sgi = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb_m = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device float* hr0 = H + ulong(m0ok ? fn : 0u) * K + ulong(st) * D;
    const device float* hr1 = H + ulong(m1ok ? (fn + 1u) : 0u) * K + ulong(st) * D;
    const device uchar* wns = WN + ulong(st) * D * 2u;
    const device uchar* row_p = Q8 + ulong(n) * row_stride;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float ss0 = 0.0f, ss1 = 0.0f;
    for (uint lg = sgi; lg < DG; lg += SPS) {
        const uint g = st * DG + lg;
        const device uchar* bp = row_p + ulong(g >> 2u) * 320ul;
        const uint sub = g & 3u;
        const uint4 wq = *(const device uint4*)(bp + sub * 64u + 16u * b);
        const half2 sb = *(const device half2*)(bp + 256u + (sub * 4u + b) * 4u);
        const half sc_h = sb.x, bi_h = sb.y;
        const half4 h0 = fma(half4(as_type<uchar4>(wq.x)), sc_h, bi_h);
        const half4 h1 = fma(half4(as_type<uchar4>(wq.y)), sc_h, bi_h);
        const half4 h2 = fma(half4(as_type<uchar4>(wq.z)), sc_h, bi_h);
        const half4 h3 = fma(half4(as_type<uchar4>(wq.w)), sc_h, bi_h);
        const uint kx = 64u * lg + 16u * sb_m + 4u * se;
#if __METAL_VERSION__ >= 310
        const float4 wnf0 = a16 ? float4(*(const device bfloat4*)(wns + kx * 2u))        : hc_bf4(wns + kx * 2u);
        const float4 wnf1 = a16 ? float4(*(const device bfloat4*)(wns + (kx + 8u) * 2u)) : hc_bf4(wns + (kx + 8u) * 2u);
#else
        const float4 wnf0 = hc_bf4(wns + kx * 2u);
        const float4 wnf1 = hc_bf4(wns + (kx + 8u) * 2u);
        (void)a16;
#endif
        const float4 x0a = m0ok ? *(const device float4*)(hr0 + kx)      : float4(0.0f);
        const float4 x0b = m0ok ? *(const device float4*)(hr0 + kx + 8u) : float4(0.0f);
        const float4 x1a = m1ok ? *(const device float4*)(hr1 + kx)      : float4(0.0f);
        const float4 x1b = m1ok ? *(const device float4*)(hr1 + kx + 8u) : float4(0.0f);
        ss0 += dot(x0a, x0a) + dot(x0b, x0b);
        ss1 += dot(x1a, x1a) + dot(x1b, x1b);
        const half4 a0 = half4((x0a * wnf0) * 0.125f);
        const half4 a1 = half4((x0b * wnf1) * 0.125f);
        const half4 c0 = half4((x1a * wnf0) * 0.125f);
        const half4 c1 = half4((x1b * wnf1) * 0.125f);
        simdgroup_half8x8 Am, Bm;
        Bm.thread_elements()[0] = a0.x; Bm.thread_elements()[1] = c0.x; Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a0.y; Bm.thread_elements()[1] = c0.y; Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a0.z; Bm.thread_elements()[1] = c0.z; Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a0.w; Bm.thread_elements()[1] = c0.w; Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.x; Bm.thread_elements()[1] = c1.x; Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.y; Bm.thread_elements()[1] = c1.y; Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.z; Bm.thread_elements()[1] = c1.z; Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.w; Bm.thread_elements()[1] = c1.w; Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
    }
    ss0 += simd_shuffle_xor(ss0, 2);  ss1 += simd_shuffle_xor(ss1, 2);
    ss0 += simd_shuffle_xor(ss0, 4);  ss1 += simd_shuffle_xor(ss1, 4);
    ss0 += simd_shuffle_xor(ss0, 16); ss1 += simd_shuffle_xor(ss1, 16);
    threadgroup float red[16][65];
    threadgroup float s_ss[16][8];
    red[sg][fm * 8u + fn]      = C.thread_elements()[0] * 8.0f;
    red[sg][fm * 8u + fn + 1u] = C.thread_elements()[1] * 8.0f;
    if (fm == 0u) { s_ss[sg][fn] = ss0; s_ss[sg][fn + 1u] = ss1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            if (HC == 4u) {
                HC_UNROLL for (uint s = 0u; s < 4u; ++s) {
                    const uint base_sg = s * 4u;
                    const float sq = (s_ss[base_sg + 0u][m] + s_ss[base_sg + 1u][m])
                                   + (s_ss[base_sg + 2u][m] + s_ss[base_sg + 3u][m]);
                    const float ri = rsqrt(sq / float(D) + eps);
                    if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                    const float vs = (red[base_sg + 0u][r * 8u + m] + red[base_sg + 1u][r * 8u + m])
                                   + (red[base_sg + 2u][r * 8u + m] + red[base_sg + 3u][r * 8u + m]);
                    v += vs * ri;
                }
            } else {
                for (uint s = 0u; s < HC; ++s) {
                    const uint base_sg = s * SPS;
                    float sq = 0.0f, vs = 0.0f;
                    for (uint p = 0u; p < SPS; ++p) {
                        sq += s_ss[base_sg + p][m];
                        vs += red[base_sg + p][r * 8u + m];
                    }
                    const float ri = rsqrt(sq / float(D) + eps);
                    if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                    v += vs * ri;
                }
            }
            const float scaled = v / float(HC);
            if (gn < R) A[ulong(m) * R + gn] = tfc_clamp_h(hc_silu(scaled));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(scaled);
        }
    }
}

// Fused 1-stream-per-SG Affine Q8_g16 simdgroup_half8x8 Up for M=2..8 (paired with tfc_hc_downv_q8_m8):
// grid = (D / 8, 1, 1), threads = HC * 32 (1 SG per stream; 320B-superblock contiguous reads).
kernel void tfc_hc_upv_q8_m8(
    const device uchar* Q8   [[buffer(0)]],
    const device half*  A    [[buffer(1)]],
    const device float* H    [[buffer(2)]],
    const device uchar* WN   [[buffer(3)]],
    const device float* RINV [[buffer(4)]],
    device half*        X    [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KG = R >> 6u;
    const ulong row_stride = ulong(R >> 8u) * 320ul;
    const uint st = sg;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb_m = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const ulong row = ulong(st) * D + d0 + fm;
    const device uchar* row_p = Q8 + row * row_stride;
    for (uint g = 0u; g < KG; ++g) {
        const device uchar* bp = row_p + ulong(g >> 2u) * 320ul;
        const uint sub = g & 3u;
        const uint4 wq = *(const device uint4*)(bp + sub * 64u + 16u * b);
        const half2 sb = *(const device half2*)(bp + 256u + (sub * 4u + b) * 4u);
        const half sc_h = sb.x, bi_h = sb.y;
        const half4 h0 = fma(half4(as_type<uchar4>(wq.x)), sc_h, bi_h);
        const half4 h1 = fma(half4(as_type<uchar4>(wq.y)), sc_h, bi_h);
        const half4 h2 = fma(half4(as_type<uchar4>(wq.z)), sc_h, bi_h);
        const half4 h3 = fma(half4(as_type<uchar4>(wq.w)), sc_h, bi_h);
        const uint kx = 64u * g + 16u * sb_m + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        simdgroup_half8x8 Am, Bm;
        Bm.thread_elements()[0] = a0.x; Bm.thread_elements()[1] = c0.x; Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a0.y; Bm.thread_elements()[1] = c0.y; Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a0.z; Bm.thread_elements()[1] = c0.z; Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a0.w; Bm.thread_elements()[1] = c0.w; Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.x; Bm.thread_elements()[1] = c1.x; Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.y; Bm.thread_elements()[1] = c1.y; Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.z; Bm.thread_elements()[1] = c1.z; Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
        Bm.thread_elements()[0] = a1.w; Bm.thread_elements()[1] = c1.w; Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
    }
    const uint d = d0 + fm;
    const float wn_v = hc_bf(WN + (ulong(st) * D + d) * 2u);
    float p0 = 0.0f, p1 = 0.0f;
    if (m0ok) p0 = hc_sigmoid(C.thread_elements()[0]) * (H[ulong(fn) * K + ulong(st) * D + d] * RINV[fn * HC + st] * wn_v);
    if (m1ok) p1 = hc_sigmoid(C.thread_elements()[1]) * (H[ulong(fn + 1u) * K + ulong(st) * D + d] * RINV[(fn + 1u) * HC + st] * wn_v);
    threadgroup float sO[8][65];
    sO[st][fm * 8u + fn]      = p0;
    sO[st][fm * 8u + fn + 1u] = p1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (st == 0u) {
        const float inv_hc = 1.0f / float(HC);
        if (m0ok) {
            const uint idx = fm * 8u + fn;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn) * D + d] = half(sum * inv_hc);
        }
        if (m1ok) {
            const uint idx = fm * 8u + fn + 1u;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn + 1u) * D + d] = half(sum * inv_hc);
        }
    }
}

// Fused RMSNorm + Affine Q8_g16 320B-Superblock Native simdgroup_half8x8 Down for M=9..16 (2x8 row tiles, reads Q8 once):
// grid = ((N + 7) / 8, 1, 1), threads = 512 (16 SGs partitioned SPS = 16 / HC per stream; requires HC in {1,2,4,8}).
kernel void tfc_hc_downv_q8_m16(
    const device uchar* Q8   [[buffer(0)]],
    const device float* H    [[buffer(1)]],
    const device uchar* WN   [[buffer(2)]],
    device half*        A    [[buffer(3)]],
    device float*       INJ  [[buffer(4)]],
    device float*       RINV [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    constant float&     eps  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, DG = D >> 6u;
    const ulong row_stride = ulong(K >> 8u) * 320ul;
    const uint SPS = 16u / HC;
    const uint st = sg / SPS, sgi = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb_m = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0a = fn < M, m1a = (fn + 1u) < M;
    const bool m0b = (8u + fn) < M, m1b = (8u + fn + 1u) < M;
    const device float* hr0a = H + ulong(m0a ? fn : 0u) * K + ulong(st) * D;
    const device float* hr1a = H + ulong(m1a ? (fn + 1u) : 0u) * K + ulong(st) * D;
    const device float* hr0b = H + ulong(m0b ? (8u + fn) : 0u) * K + ulong(st) * D;
    const device float* hr1b = H + ulong(m1b ? (8u + fn + 1u) : 0u) * K + ulong(st) * D;
    const device uchar* wns = WN + ulong(st) * D * 2u;
    const device uchar* row_p = Q8 + ulong(n) * row_stride;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float ss0a = 0.0f, ss1a = 0.0f, ss0b = 0.0f, ss1b = 0.0f;
    for (uint lg = sgi; lg < DG; lg += SPS) {
        const uint g = st * DG + lg;
        const device uchar* bp = row_p + ulong(g >> 2u) * 320ul;
        const uint sub = g & 3u;
        const uint4 wq = *(const device uint4*)(bp + sub * 64u + 16u * b);
        const half2 sb = *(const device half2*)(bp + 256u + (sub * 4u + b) * 4u);
        const half sc_h = sb.x, bi_h = sb.y;
        const half4 h0 = fma(half4(as_type<uchar4>(wq.x)), sc_h, bi_h);
        const half4 h1 = fma(half4(as_type<uchar4>(wq.y)), sc_h, bi_h);
        const half4 h2 = fma(half4(as_type<uchar4>(wq.z)), sc_h, bi_h);
        const half4 h3 = fma(half4(as_type<uchar4>(wq.w)), sc_h, bi_h);
        const uint kx = 64u * lg + 16u * sb_m + 4u * se;
        HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
            const uint kxi = kx + 8u * i;
#if __METAL_VERSION__ >= 310
            const float4 wnf = a16 ? float4(*(const device bfloat4*)(wns + kxi * 2u)) : hc_bf4(wns + kxi * 2u);
#else
            const float4 wnf = hc_bf4(wns + kxi * 2u);
            (void)a16;
#endif
            const float4 x0 = m0a ? *(const device float4*)(hr0a + kxi) : float4(0.0f);
            const float4 x1 = m1a ? *(const device float4*)(hr1a + kxi) : float4(0.0f);
            const float4 y0 = m0b ? *(const device float4*)(hr0b + kxi) : float4(0.0f);
            const float4 y1 = m1b ? *(const device float4*)(hr1b + kxi) : float4(0.0f);
            ss0a += dot(x0, x0); ss1a += dot(x1, x1);
            ss0b += dot(y0, y0); ss1b += dot(y1, y1);
            const half4 a0 = half4((x0 * wnf) * 0.125f), c0 = half4((x1 * wnf) * 0.125f);
            const half4 b0 = half4((y0 * wnf) * 0.125f), d0 = half4((y1 * wnf) * 0.125f);
            const half4 wlo = (i == 0u) ? h0 : h2;
            const half4 whi = (i == 0u) ? h1 : h3;
            simdgroup_half8x8 Am, Bm0, Bm1;
            Am.thread_elements()[0] = wlo.x; Am.thread_elements()[1] = whi.x;
            Bm0.thread_elements()[0] = a0.x; Bm0.thread_elements()[1] = c0.x; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.x; Bm1.thread_elements()[1] = d0.x; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
            Am.thread_elements()[0] = wlo.y; Am.thread_elements()[1] = whi.y;
            Bm0.thread_elements()[0] = a0.y; Bm0.thread_elements()[1] = c0.y; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.y; Bm1.thread_elements()[1] = d0.y; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
            Am.thread_elements()[0] = wlo.z; Am.thread_elements()[1] = whi.z;
            Bm0.thread_elements()[0] = a0.z; Bm0.thread_elements()[1] = c0.z; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.z; Bm1.thread_elements()[1] = d0.z; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
            Am.thread_elements()[0] = wlo.w; Am.thread_elements()[1] = whi.w;
            Bm0.thread_elements()[0] = a0.w; Bm0.thread_elements()[1] = c0.w; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.w; Bm1.thread_elements()[1] = d0.w; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        }
    }
    ss0a += simd_shuffle_xor(ss0a, 2);  ss1a += simd_shuffle_xor(ss1a, 2);
    ss0a += simd_shuffle_xor(ss0a, 4);  ss1a += simd_shuffle_xor(ss1a, 4);
    ss0a += simd_shuffle_xor(ss0a, 16); ss1a += simd_shuffle_xor(ss1a, 16);
    ss0b += simd_shuffle_xor(ss0b, 2);  ss1b += simd_shuffle_xor(ss1b, 2);
    ss0b += simd_shuffle_xor(ss0b, 4);  ss1b += simd_shuffle_xor(ss1b, 4);
    ss0b += simd_shuffle_xor(ss0b, 16); ss1b += simd_shuffle_xor(ss1b, 16);
    threadgroup float red[16][65];
    threadgroup float s_ss[16][16];
    if (fm == 0u) {
        s_ss[sg][fn]           = ss0a;
        s_ss[sg][fn + 1u]      = ss1a;
        s_ss[sg][8u + fn]      = ss0b;
        s_ss[sg][8u + fn + 1u] = ss1b;
    }
    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        red[sg][fm * 8u + fn]      = ((h == 0u) ? C0.thread_elements()[0] : C1.thread_elements()[0]) * 8.0f;
        red[sg][fm * 8u + fn + 1u] = ((h == 0u) ? C0.thread_elements()[1] : C1.thread_elements()[1]) * 8.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint r = tid >> 3u, m = h * 8u + (tid & 7u), gn = n0 + r;
            if (m < M && gn < N) {
                float v = 0.0f;
                if (HC == 4u) {
                    HC_UNROLL for (uint s = 0u; s < 4u; ++s) {
                        const uint base_sg = s * 4u;
                        const float sq = (s_ss[base_sg + 0u][m] + s_ss[base_sg + 1u][m])
                                       + (s_ss[base_sg + 2u][m] + s_ss[base_sg + 3u][m]);
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        const float vs = (red[base_sg + 0u][r * 8u + (tid & 7u)] + red[base_sg + 1u][r * 8u + (tid & 7u)])
                                       + (red[base_sg + 2u][r * 8u + (tid & 7u)] + red[base_sg + 3u][r * 8u + (tid & 7u)]);
                        v += vs * ri;
                    }
                } else {
                    for (uint s = 0u; s < HC; ++s) {
                        const uint base_sg = s * SPS;
                        float sq = 0.0f, vs = 0.0f;
                        for (uint p = 0u; p < SPS; ++p) {
                            sq += s_ss[base_sg + p][m];
                            vs += red[base_sg + p][r * 8u + (tid & 7u)];
                        }
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        v += vs * ri;
                    }
                }
                const float scaled = v / float(HC);
                if (gn < R) A[ulong(m) * R + gn] = tfc_clamp_h(hc_silu(scaled));
                else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(scaled);
            }
        }
    }
}

// Fused 1-stream-per-SG Affine Q8_g16 simdgroup_half8x8 Up for M=9..16 (reads Q8 once for all 16 rows):
// grid = (D / 8, 1, 1), threads = HC * 32.
kernel void tfc_hc_upv_q8_m16(
    const device uchar* Q8   [[buffer(0)]],
    const device half*  A    [[buffer(1)]],
    const device float* H    [[buffer(2)]],
    const device uchar* WN   [[buffer(3)]],
    const device float* RINV [[buffer(4)]],
    device half*        X    [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KG = R >> 6u;
    const ulong row_stride = ulong(R >> 8u) * 320ul;
    const uint st = sg;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb_m = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0a = fn < M, m1a = (fn + 1u) < M;
    const bool m0b = (8u + fn) < M, m1b = (8u + fn + 1u) < M;
    const device half* xr0a = A + ulong(m0a ? fn : 0u) * R;
    const device half* xr1a = A + ulong(m1a ? (fn + 1u) : 0u) * R;
    const device half* xr0b = A + ulong(m0b ? (8u + fn) : 0u) * R;
    const device half* xr1b = A + ulong(m1b ? (8u + fn + 1u) : 0u) * R;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const ulong row = ulong(st) * D + d0 + fm;
    const device uchar* row_p = Q8 + row * row_stride;
    for (uint g = 0u; g < KG; ++g) {
        const device uchar* bp = row_p + ulong(g >> 2u) * 320ul;
        const uint sub = g & 3u;
        const uint4 wq = *(const device uint4*)(bp + sub * 64u + 16u * b);
        const half2 sb = *(const device half2*)(bp + 256u + (sub * 4u + b) * 4u);
        const half sc_h = sb.x, bi_h = sb.y;
        const half4 h0 = fma(half4(as_type<uchar4>(wq.x)), sc_h, bi_h);
        const half4 h1 = fma(half4(as_type<uchar4>(wq.y)), sc_h, bi_h);
        const half4 h2 = fma(half4(as_type<uchar4>(wq.z)), sc_h, bi_h);
        const half4 h3 = fma(half4(as_type<uchar4>(wq.w)), sc_h, bi_h);
        const uint kx = 64u * g + 16u * sb_m + 4u * se;
        const half4 a0  = m0a ? *(const device half4*)(xr0a + kx)      : half4(0.0h);
        const half4 a1  = m0a ? *(const device half4*)(xr0a + kx + 8u) : half4(0.0h);
        const half4 c0  = m1a ? *(const device half4*)(xr1a + kx)      : half4(0.0h);
        const half4 c1  = m1a ? *(const device half4*)(xr1a + kx + 8u) : half4(0.0h);
        const half4 b0  = m0b ? *(const device half4*)(xr0b + kx)      : half4(0.0h);
        const half4 b1  = m0b ? *(const device half4*)(xr0b + kx + 8u) : half4(0.0h);
        const half4 d0v = m1b ? *(const device half4*)(xr1b + kx)      : half4(0.0h);
        const half4 d1v = m1b ? *(const device half4*)(xr1b + kx + 8u) : half4(0.0h);
        simdgroup_half8x8 Am, Bm0, Bm1;
        Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x;
        Bm0.thread_elements()[0] = a0.x; Bm0.thread_elements()[1] = c0.x; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b0.x; Bm1.thread_elements()[1] = d0v.x; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y;
        Bm0.thread_elements()[0] = a0.y; Bm0.thread_elements()[1] = c0.y; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b0.y; Bm1.thread_elements()[1] = d0v.y; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z;
        Bm0.thread_elements()[0] = a0.z; Bm0.thread_elements()[1] = c0.z; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b0.z; Bm1.thread_elements()[1] = d0v.z; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w;
        Bm0.thread_elements()[0] = a0.w; Bm0.thread_elements()[1] = c0.w; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b0.w; Bm1.thread_elements()[1] = d0v.w; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x;
        Bm0.thread_elements()[0] = a1.x; Bm0.thread_elements()[1] = c1.x; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b1.x; Bm1.thread_elements()[1] = d1v.x; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y;
        Bm0.thread_elements()[0] = a1.y; Bm0.thread_elements()[1] = c1.y; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b1.y; Bm1.thread_elements()[1] = d1v.y; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z;
        Bm0.thread_elements()[0] = a1.z; Bm0.thread_elements()[1] = c1.z; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b1.z; Bm1.thread_elements()[1] = d1v.z; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w;
        Bm0.thread_elements()[0] = a1.w; Bm0.thread_elements()[1] = c1.w; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
        Bm1.thread_elements()[0] = b1.w; Bm1.thread_elements()[1] = d1v.w; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    }
    const uint d = d0 + fm;
    const float wn_v = hc_bf(WN + (ulong(st) * D + d) * 2u);
    float p0a = 0.0f, p1a = 0.0f, p0b = 0.0f, p1b = 0.0f;
    if (m0a) p0a = hc_sigmoid(C0.thread_elements()[0]) * (H[ulong(fn) * K + ulong(st) * D + d] * RINV[fn * HC + st] * wn_v);
    if (m1a) p1a = hc_sigmoid(C0.thread_elements()[1]) * (H[ulong(fn + 1u) * K + ulong(st) * D + d] * RINV[(fn + 1u) * HC + st] * wn_v);
    if (m0b) p0b = hc_sigmoid(C1.thread_elements()[0]) * (H[ulong(8u + fn) * K + ulong(st) * D + d] * RINV[(8u + fn) * HC + st] * wn_v);
    if (m1b) p1b = hc_sigmoid(C1.thread_elements()[1]) * (H[ulong(8u + fn + 1u) * K + ulong(st) * D + d] * RINV[(8u + fn + 1u) * HC + st] * wn_v);
    threadgroup float sO[8][129];
    sO[st][fm * 16u + fn]           = p0a;
    sO[st][fm * 16u + fn + 1u]      = p1a;
    sO[st][fm * 16u + 8u + fn]      = p0b;
    sO[st][fm * 16u + 8u + fn + 1u] = p1b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (st == 0u) {
        const float inv_hc = 1.0f / float(HC);
        if (m0a) {
            const uint idx = fm * 16u + fn;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn) * D + d] = half(sum * inv_hc);
        }
        if (m1a) {
            const uint idx = fm * 16u + fn + 1u;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn + 1u) * D + d] = half(sum * inv_hc);
        }
        if (m0b) {
            const uint idx = fm * 16u + 8u + fn;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(8u + fn) * D + d] = half(sum * inv_hc);
        }
        if (m1b) {
            const uint idx = fm * 16u + 8u + fn + 1u;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(8u + fn + 1u) * D + d] = half(sum * inv_hc);
        }
    }
}

// ============================================================================
// 7c. Affine Q6_HC (256B) & Q4_HC (192B) Superblocks (M=1..32) + Q8_HC M=17..32
// ============================================================================
// Superblock layouts (256 weights = 16 groups of 16 weights, OLS-fitted FP16 scale/bias):
//   Q8_HC (320B): [0..255] uint8[256]                 | [256..319] half2[16]
//   Q6_HC (256B): [0..127] lo4 uint2[16] | [128..191] hi2 uint[16] | [192..255] half2[16]
//   Q4_HC (192B): [0..127] lo4 uint2[16]              | [128..191] half2[16]
template <uint BITS>
inline constexpr ulong hc_qhc_sb_bytes() {
    return (BITS == 8u) ? 320ul : ((BITS == 6u) ? 256ul : 192ul);
}

inline void hc_q6_u8h(uint lo, uint hi, thread half4& h0, thread half4& h1) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = as_type<half2>(( lo         & 0x000F000Fu) | ((hi << 4u) & 0x00300030u) | 0x64006400u) - c1024;
    const half2 p1 = as_type<half2>(((lo >> 4u)  & 0x000F000Fu) | ((hi << 2u) & 0x00300030u) | 0x64006400u) - c1024;
    const half2 p2 = as_type<half2>(((lo >> 8u)  & 0x000F000Fu) | ( hi        & 0x00300030u) | 0x64006400u) - c1024;
    const half2 p3 = as_type<half2>(((lo >> 12u) & 0x000F000Fu) | ((hi >> 2u) & 0x00300030u) | 0x64006400u) - c1024;
    h0 = half4(p0.x, p1.x, p2.x, p3.x);
    h1 = half4(p0.y, p1.y, p2.y, p3.y);
}

template <uint BITS>
inline float hc_qhc_dot16(const device uchar* bp, uint q, float4 x0, float4 x1, float4 x2, float4 x3, float xs) {
    if (BITS == 8u) {
        const uint4 wq = *(const device uint4*)(bp + q * 16u);
        const half2 sb = *(const device half2*)(bp + 256u + q * 4u);
        const float d0 = dot(float4(as_type<uchar4>(wq.x)), x0) + dot(float4(as_type<uchar4>(wq.y)), x1);
        const float d1 = dot(float4(as_type<uchar4>(wq.z)), x2) + dot(float4(as_type<uchar4>(wq.w)), x3);
        return fma(float(sb.x), d0 + d1, float(sb.y) * xs);
    } else if (BITS == 6u) {
        // Single 128-bit uint4 load per 16-weight group (lo0, lo1, hi2_paired, half2(sc, bi))
        const uint4 v = *(const device uint4*)(bp + q * 16u);
        const half2 sb = as_type<half2>(v.w);
        half4 h0, h1, h2, h3;
        hc_q6_u8h(v.x, v.z,       h0, h1);
        hc_q6_u8h(v.y, v.z >> 8u, h2, h3);
        const float d0 = dot(float4(h0), x0) + dot(float4(h1), x1);
        const float d1 = dot(float4(h2), x2) + dot(float4(h3), x3);
        return fma(float(sb.x), d0 + d1, float(sb.y) * xs);
    } else {
        const uint2 lo4 = *(const device uint2*)(bp + q * 8u);
        const half2 sb  = *(const device half2*)(bp + 128u + q * 4u);
        half4 h0, h1, h2, h3;
        hc_u8h(lo4.x, h0, h1);
        hc_u8h(lo4.y, h2, h3);
        const float d0 = dot(float4(h0), x0) + dot(float4(h1), x1);
        const float d1 = dot(float4(h2), x2) + dot(float4(h3), x3);
        return fma(float(sb.x), d0 + d1, float(sb.y) * xs);
    }
}

template <uint BITS>
inline void hc_qhc_dequant16(const device uchar* bp, uint q, thread half4& h0, thread half4& h1, thread half4& h2, thread half4& h3) {
    if (BITS == 8u) {
        const uint4 wq = *(const device uint4*)(bp + q * 16u);
        const half2 sb = *(const device half2*)(bp + 256u + q * 4u);
        const half sc_h = sb.x, bi_h = sb.y;
        h0 = fma(half4(as_type<uchar4>(wq.x)), sc_h, bi_h);
        h1 = fma(half4(as_type<uchar4>(wq.y)), sc_h, bi_h);
        h2 = fma(half4(as_type<uchar4>(wq.z)), sc_h, bi_h);
        h3 = fma(half4(as_type<uchar4>(wq.w)), sc_h, bi_h);
    } else if (BITS == 6u) {
        const uint4 v = *(const device uint4*)(bp + q * 16u);
        const half2 sb = as_type<half2>(v.w);
        hc_q6_u8h(v.x, v.z,       h0, h1);
        hc_q6_u8h(v.y, v.z >> 8u, h2, h3);
        h0 = fma(h0, sb.x, sb.y);
        h1 = fma(h1, sb.x, sb.y);
        h2 = fma(h2, sb.x, sb.y);
        h3 = fma(h3, sb.x, sb.y);
    } else {
        const uint2 lo4 = *(const device uint2*)(bp + q * 8u);
        const half2 sb  = *(const device half2*)(bp + 128u + q * 4u);
        hc_u8h(lo4.x, h0, h1);
        hc_u8h(lo4.y, h2, h3);
        h0 = fma(h0, sb.x, sb.y);
        h1 = fma(h1, sb.x, sb.y);
        h2 = fma(h2, sb.x, sb.y);
        h3 = fma(h3, sb.x, sb.y);
    }
}

template <uint BITS>
kernel void tfc_hc_downv_qhc_st_m1_impl(
    const device uchar* QHC   [[buffer(0)]],
    const device float* H     [[buffer(1)]],
    const device uchar* WN    [[buffer(2)]],
    device float*       APART [[buffer(3)]],
    device float*       RINV  [[buffer(4)]],
    constant float&     eps   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint N_STRIDE = (N + 3u) & ~3u;
    const uint K = HC * D;
    constexpr ulong SB = hc_qhc_sb_bytes<BITS>();
    const ulong row_stride = ulong(K >> 8u) * SB;
    const uint SPS = (D >= 2048u) ? 4u : 2u;
    const uint r0 = tgid.x * 4u, st = tgid.y;
    if (r0 >= N || st >= HC) return;
    const device float* hs = H + ulong(st) * D;
    const device uchar* wn = WN + ulong(st) * D * 2u;
    float sq = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = (sg * 32u + lane) * 16u; c < D; c += SPS * 512u) {
        const device float4* hp = (const device float4*)(hs + c);
        const float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
        sq += (dot(h0, h0) + dot(h1, h1)) + (dot(h2, h2) + dot(h3, h3));
        const uint4 wnu0 = hc_w16(wn + c * 2u, a16);
        const uint4 wnu1 = hc_w16(wn + (c + 8u) * 2u, a16);
        const float4 x0 = h0 * hc_bf4_u2(wnu0.xy);
        const float4 x1 = h1 * hc_bf4_u2(wnu0.zw);
        const float4 x2 = h2 * hc_bf4_u2(wnu1.xy);
        const float4 x3 = h3 * hc_bf4_u2(wnu1.zw);
        const float4 xsum4 = (x0 + x1) + (x2 + x3);
        const float xs = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);
        const uint k = st * D + c;
        const ulong sb_off = ulong(k >> 8u) * SB;
        const uint q = (k >> 4u) & 15u;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint r = min(r0 + j, N - 1u);
            const device uchar* bp = QHC + ulong(r) * row_stride + sb_off;
            acc[j] += hc_qhc_dot16<BITS>(bp, q, x0, x1, x2, x3, xs);
        }
    }
    const float sq_s = simd_sum(sq);
    threadgroup float rsq[4];
    threadgroup float ra[4][4];
    if (lane == 0u) rsq[sg] = sq_s;
    HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const float s = simd_sum(acc[j]);
        if (lane == 0u) ra[j][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float sq_t = 0.0f;
        for (uint p = 0u; p < SPS; ++p) sq_t += rsq[p];
        const float rinv = rsqrt(sq_t / float(D) + eps);
        if (tgid.x == 0u) RINV[st] = rinv;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint r = r0 + j;
            if (r < N) {
                float at = 0.0f;
                for (uint p = 0u; p < SPS; ++p) at += ra[j][p];
                APART[ulong(st) * N_STRIDE + r] = at * rinv;
            }
        }
    }
}

template <uint BITS>
kernel void tfc_hc_upv_qhc_fap_m1_impl(
    const device uchar* QHC   [[buffer(0)]],
    const device float* APART [[buffer(1)]],
    const device float* H     [[buffer(2)]],
    const device uchar* WN    [[buffer(3)]],
    const device float* RINV  [[buffer(4)]],
    device half*        X     [[buffer(5)]],
    device float*       INJ   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint N_STRIDE = (N + 3u) & ~3u;
    constexpr ulong SB = hc_qhc_sb_bytes<BITS>();
    const ulong row_stride = ulong(R >> 8u) * SB;
    const float inv_hc = 1.0f / float(HC);
    if (FC_HP_COMBINE && tgid == 0u && sg == 0u && lane < HC) {
        float vi = 0.0f;
        for (uint st = 0u; st < HC; ++st) vi += APART[ulong(st) * N_STRIDE + R + lane];
        INJ[lane] = 2.0f * hc_sigmoid(vi * inv_hc);
    }
    const uint q = lane & 15u, j = lane >> 4u;
    const uint d = (tgid * 4u + sg) * 2u + j;
    float sum = 0.0f;
    if (R == 256u) {
        const uint c = q * 16u;
        float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
        if (HC == 4u) {
            s0 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 0u)  + *(const device float4*)(APART + 1ul * N_STRIDE + c + 0u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 0u)  + *(const device float4*)(APART + 3ul * N_STRIDE + c + 0u));
            s1 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 4u)  + *(const device float4*)(APART + 1ul * N_STRIDE + c + 4u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 4u)  + *(const device float4*)(APART + 3ul * N_STRIDE + c + 4u));
            s2 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 8u)  + *(const device float4*)(APART + 1ul * N_STRIDE + c + 8u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 8u)  + *(const device float4*)(APART + 3ul * N_STRIDE + c + 8u));
            s3 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 12u) + *(const device float4*)(APART + 1ul * N_STRIDE + c + 12u))
               + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 12u) + *(const device float4*)(APART + 3ul * N_STRIDE + c + 12u));
        } else {
            for (uint st = 0u; st < HC; ++st) {
                const device float4* ap = (const device float4*)(APART + ulong(st) * N_STRIDE + c);
                s0 += ap[0]; s1 += ap[1]; s2 += ap[2]; s3 += ap[3];
            }
        }
        const float4 a0 = float4(hc_silu(s0.x * inv_hc), hc_silu(s0.y * inv_hc), hc_silu(s0.z * inv_hc), hc_silu(s0.w * inv_hc));
        const float4 a1 = float4(hc_silu(s1.x * inv_hc), hc_silu(s1.y * inv_hc), hc_silu(s1.z * inv_hc), hc_silu(s1.w * inv_hc));
        const float4 a2 = float4(hc_silu(s2.x * inv_hc), hc_silu(s2.y * inv_hc), hc_silu(s2.z * inv_hc), hc_silu(s2.w * inv_hc));
        const float4 a3 = float4(hc_silu(s3.x * inv_hc), hc_silu(s3.y * inv_hc), hc_silu(s3.z * inv_hc), hc_silu(s3.w * inv_hc));
        const float4 as4 = (a0 + a1) + (a2 + a3);
        const float asum = (as4.x + as4.y) + (as4.z + as4.w);
        for (uint st = 0u; st < HC; ++st) {
            const ulong row = ulong(st) * D + d;
            const device uchar* bp = QHC + row * SB;
            float u = hc_qhc_dot16<BITS>(bp, q, a0, a1, a2, a3, asum);
            HC_UNROLL for (uint off = 1u; off < 16u; off <<= 1u) u += simd_shuffle_xor(u, off);
            if (q == 0u) sum += hc_sigmoid(u) * (H[row] * RINV[st] * hc_bf(WN + row * 2ul));
        }
    } else {
        for (uint st = 0u; st < HC; ++st) {
            const ulong row = ulong(st) * D + d;
            float u = 0.0f;
            for (uint c = q * 16u; c < R; c += 256u) {
                float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
                for (uint s = 0u; s < HC; ++s) {
                    const device float4* ap = (const device float4*)(APART + ulong(s) * N_STRIDE + c);
                    s0 += ap[0]; s1 += ap[1]; s2 += ap[2]; s3 += ap[3];
                }
                const float4 a0 = float4(hc_silu(s0.x * inv_hc), hc_silu(s0.y * inv_hc), hc_silu(s0.z * inv_hc), hc_silu(s0.w * inv_hc));
                const float4 a1 = float4(hc_silu(s1.x * inv_hc), hc_silu(s1.y * inv_hc), hc_silu(s1.z * inv_hc), hc_silu(s1.w * inv_hc));
                const float4 a2 = float4(hc_silu(s2.x * inv_hc), hc_silu(s2.y * inv_hc), hc_silu(s2.z * inv_hc), hc_silu(s2.w * inv_hc));
                const float4 a3 = float4(hc_silu(s3.x * inv_hc), hc_silu(s3.y * inv_hc), hc_silu(s3.z * inv_hc), hc_silu(s3.w * inv_hc));
                const float4 as4 = (a0 + a1) + (a2 + a3);
                const float asum = (as4.x + as4.y) + (as4.z + as4.w);
                const device uchar* bp = QHC + row * row_stride + ulong(c >> 8u) * SB;
                u += hc_qhc_dot16<BITS>(bp, q, a0, a1, a2, a3, asum);
            }
            HC_UNROLL for (uint off = 1u; off < 16u; off <<= 1u) u += simd_shuffle_xor(u, off);
            if (q == 0u) sum += hc_sigmoid(u) * (H[row] * RINV[st] * hc_bf(WN + row * 2ul));
        }
    }
    if (q == 0u) X[d] = half(sum * inv_hc);
}

inline void hc_mma_h8_step(
    thread simdgroup_float8x8& C,
    half4 h0, half4 h1, half4 h2, half4 h3,
    half4 a0, half4 a1, half4 c0, half4 c1
) {
    simdgroup_half8x8 Am, Bm;
    Bm.thread_elements()[0] = a0.x; Bm.thread_elements()[1] = c0.x; Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a0.y; Bm.thread_elements()[1] = c0.y; Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a0.z; Bm.thread_elements()[1] = c0.z; Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a0.w; Bm.thread_elements()[1] = c0.w; Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.x; Bm.thread_elements()[1] = c1.x; Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.y; Bm.thread_elements()[1] = c1.y; Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.z; Bm.thread_elements()[1] = c1.z; Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.w; Bm.thread_elements()[1] = c1.w; Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
}

template <uint BITS, uint N_CHUNKS>
kernel void tfc_hc_downv_qhc_mc_impl(
    const device uchar* QHC  [[buffer(0)]],
    const device float* H    [[buffer(1)]],
    const device uchar* WN   [[buffer(2)]],
    device half*        A    [[buffer(3)]],
    device float*       INJ  [[buffer(4)]],
    device float*       RINV [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    constant float&     eps  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, DG = D >> 6u;
    constexpr ulong SB = hc_qhc_sb_bytes<BITS>();
    const ulong row_stride = ulong(K >> 8u) * SB;
    const uint SPS = 16u / HC;
    const uint st = sg / SPS, sgi = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb_m = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const device uchar* wns = WN + ulong(st) * D * 2u;
    const device uchar* row_p = QHC + ulong(n) * row_stride;

    simdgroup_float8x8 C[N_CHUNKS];
    float ss0[N_CHUNKS], ss1[N_CHUNKS];
    HC_UNROLL for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
        C[ch] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        ss0[ch] = 0.0f;
        ss1[ch] = 0.0f;
    }
    for (uint lg = sgi; lg < DG; lg += SPS) {
        const uint g = st * DG + lg;
        const device uchar* bp = row_p + ulong(g >> 2u) * SB;
        const uint sub = g & 3u;
        half4 h0, h1, h2, h3;
        hc_qhc_dequant16<BITS>(bp, sub * 4u + b, h0, h1, h2, h3);
        const uint kx = 64u * lg + 16u * sb_m + 4u * se;
#if __METAL_VERSION__ >= 310
        const float4 wnf0 = a16 ? float4(*(const device bfloat4*)(wns + kx * 2u))        : hc_bf4(wns + kx * 2u);
        const float4 wnf1 = a16 ? float4(*(const device bfloat4*)(wns + (kx + 8u) * 2u)) : hc_bf4(wns + (kx + 8u) * 2u);
#else
        const float4 wnf0 = hc_bf4(wns + kx * 2u);
        const float4 wnf1 = hc_bf4(wns + (kx + 8u) * 2u);
        (void)a16;
#endif
        HC_UNROLL for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
            const uint m0 = ch * 8u + fn, m1 = m0 + 1u;
            const bool ok0 = m0 < M, ok1 = m1 < M;
            const device float* hr0 = H + ulong(ok0 ? m0 : 0u) * K + ulong(st) * D;
            const device float* hr1 = H + ulong(ok1 ? m1 : 0u) * K + ulong(st) * D;
            const float4 x0a = ok0 ? *(const device float4*)(hr0 + kx)      : float4(0.0f);
            const float4 x0b = ok0 ? *(const device float4*)(hr0 + kx + 8u) : float4(0.0f);
            const float4 x1a = ok1 ? *(const device float4*)(hr1 + kx)      : float4(0.0f);
            const float4 x1b = ok1 ? *(const device float4*)(hr1 + kx + 8u) : float4(0.0f);
            ss0[ch] += dot(x0a, x0a) + dot(x0b, x0b);
            ss1[ch] += dot(x1a, x1a) + dot(x1b, x1b);
            hc_mma_h8_step(C[ch], h0, h1, h2, h3,
                           half4((x0a * wnf0) * 0.125f), half4((x0b * wnf1) * 0.125f),
                           half4((x1a * wnf0) * 0.125f), half4((x1b * wnf1) * 0.125f));
        }
    }
    threadgroup float red[16][65];
    threadgroup float s_ss[16][N_CHUNKS * 8u];
    HC_UNROLL for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
        ss0[ch] += simd_shuffle_xor(ss0[ch], 2);  ss1[ch] += simd_shuffle_xor(ss1[ch], 2);
        ss0[ch] += simd_shuffle_xor(ss0[ch], 4);  ss1[ch] += simd_shuffle_xor(ss1[ch], 4);
        ss0[ch] += simd_shuffle_xor(ss0[ch], 16); ss1[ch] += simd_shuffle_xor(ss1[ch], 16);
        if (fm == 0u) {
            s_ss[sg][ch * 8u + fn]      = ss0[ch];
            s_ss[sg][ch * 8u + fn + 1u] = ss1[ch];
        }
    }
    for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
        if (ch > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        red[sg][fm * 8u + fn]      = C[ch].thread_elements()[0] * 8.0f;
        red[sg][fm * 8u + fn + 1u] = C[ch].thread_elements()[1] * 8.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint r = tid >> 3u, ml = tid & 7u, m = ch * 8u + ml, gn = n0 + r;
            if (m < M && gn < N) {
                float v = 0.0f;
                if (HC == 4u) {
                    HC_UNROLL for (uint s = 0u; s < 4u; ++s) {
                        const uint base_sg = s * 4u;
                        const float sq = (s_ss[base_sg + 0u][m] + s_ss[base_sg + 1u][m])
                                       + (s_ss[base_sg + 2u][m] + s_ss[base_sg + 3u][m]);
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        const float vs = (red[base_sg + 0u][r * 8u + ml] + red[base_sg + 1u][r * 8u + ml])
                                       + (red[base_sg + 2u][r * 8u + ml] + red[base_sg + 3u][r * 8u + ml]);
                        v += vs * ri;
                    }
                } else {
                    for (uint s = 0u; s < HC; ++s) {
                        const uint base_sg = s * SPS;
                        float sq = 0.0f, vs = 0.0f;
                        for (uint p = 0u; p < SPS; ++p) {
                            sq += s_ss[base_sg + p][m];
                            vs += red[base_sg + p][r * 8u + ml];
                        }
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        v += vs * ri;
                    }
                }
                const float scaled = v / float(HC);
                if (gn < R) A[ulong(m) * R + gn] = tfc_clamp_h(hc_silu(scaled));
                else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(scaled);
            }
        }
    }
}

template <uint BITS, uint N_CHUNKS>
kernel void tfc_hc_upv_qhc_mc_impl(
    const device uchar* QHC  [[buffer(0)]],
    const device half*  A    [[buffer(1)]],
    const device float* H    [[buffer(2)]],
    const device uchar* WN   [[buffer(3)]],
    const device float* RINV [[buffer(4)]],
    device half*        X    [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KG = R >> 6u;
    constexpr ulong SB = hc_qhc_sb_bytes<BITS>();
    const ulong row_stride = ulong(R >> 8u) * SB;
    const uint st = sg;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb_m = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    simdgroup_float8x8 C[N_CHUNKS];
    HC_UNROLL for (uint ch = 0u; ch < N_CHUNKS; ++ch) C[ch] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const ulong row = ulong(st) * D + d0 + fm;
    const device uchar* row_p = QHC + row * row_stride;
    for (uint g = 0u; g < KG; ++g) {
        const device uchar* bp = row_p + ulong(g >> 2u) * SB;
        const uint sub = g & 3u;
        half4 h0, h1, h2, h3;
        hc_qhc_dequant16<BITS>(bp, sub * 4u + b, h0, h1, h2, h3);
        const uint kx = 64u * g + 16u * sb_m + 4u * se;
        HC_UNROLL for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
            const uint m0 = ch * 8u + fn, m1 = m0 + 1u;
            const bool ok0 = m0 < M, ok1 = m1 < M;
            const device half* xr0 = A + ulong(ok0 ? m0 : 0u) * R;
            const device half* xr1 = A + ulong(ok1 ? m1 : 0u) * R;
            const half4 a0 = ok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
            const half4 a1 = ok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
            const half4 c0 = ok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
            const half4 c1 = ok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
            hc_mma_h8_step(C[ch], h0, h1, h2, h3, a0, a1, c0, c1);
        }
    }
    const uint d = d0 + fm;
    const float wn_v = hc_bf(WN + (ulong(st) * D + d) * 2u);
    threadgroup float sO[8][65];
    for (uint ch = 0u; ch < N_CHUNKS; ++ch) {
        if (ch > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m0 = ch * 8u + fn, m1 = m0 + 1u;
        const bool ok0 = m0 < M, ok1 = m1 < M;
        float p0 = 0.0f, p1 = 0.0f;
        if (ok0) p0 = hc_sigmoid(C[ch].thread_elements()[0]) * (H[ulong(m0) * K + ulong(st) * D + d] * RINV[m0 * HC + st] * wn_v);
        if (ok1) p1 = hc_sigmoid(C[ch].thread_elements()[1]) * (H[ulong(m1) * K + ulong(st) * D + d] * RINV[m1 * HC + st] * wn_v);
        sO[st][fm * 8u + fn]      = p0;
        sO[st][fm * 8u + fn + 1u] = p1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st == 0u) {
            const float inv_hc = 1.0f / float(HC);
            if (ok0) {
                const uint idx = fm * 8u + fn;
                float sum = 0.0f;
                if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
                else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
                X[ulong(m0) * D + d] = half(sum * inv_hc);
            }
            if (ok1) {
                const uint idx = fm * 8u + fn + 1u;
                float sum = 0.0f;
                if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
                else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
                X[ulong(m1) * D + d] = half(sum * inv_hc);
            }
        }
    }
}

template [[host_name("tfc_hc_downv_q6_st_m1")]] kernel void tfc_hc_downv_qhc_st_m1_impl<6u>(const device uchar*, const device float*, const device uchar*, device float*, device float*, constant float&, uint3, uint, uint);
template [[host_name("tfc_hc_downv_q4_st_m1")]] kernel void tfc_hc_downv_qhc_st_m1_impl<4u>(const device uchar*, const device float*, const device uchar*, device float*, device float*, constant float&, uint3, uint, uint);
template [[host_name("tfc_hc_upv_q6_fap_m1")]]  kernel void tfc_hc_upv_qhc_fap_m1_impl<6u>(const device uchar*, const device float*, const device float*, const device uchar*, const device float*, device half*, device float*, uint, uint, uint);
template [[host_name("tfc_hc_upv_q4_fap_m1")]]  kernel void tfc_hc_upv_qhc_fap_m1_impl<4u>(const device uchar*, const device float*, const device float*, const device uchar*, const device float*, device half*, device float*, uint, uint, uint);

template [[host_name("tfc_hc_downv_q6_m8")]]  kernel void tfc_hc_downv_qhc_mc_impl<6u, 1u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, uint, uint, uint, uint);
template [[host_name("tfc_hc_downv_q4_m8")]]  kernel void tfc_hc_downv_qhc_mc_impl<4u, 1u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, uint, uint, uint, uint);
template [[host_name("tfc_hc_upv_q6_m8")]]    kernel void tfc_hc_upv_qhc_mc_impl<6u, 1u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint);
template [[host_name("tfc_hc_upv_q4_m8")]]    kernel void tfc_hc_upv_qhc_mc_impl<4u, 1u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint);

template [[host_name("tfc_hc_downv_q6_m16")]] kernel void tfc_hc_downv_qhc_mc_impl<6u, 2u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, uint, uint, uint, uint);
template [[host_name("tfc_hc_downv_q4_m16")]] kernel void tfc_hc_downv_qhc_mc_impl<4u, 2u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, uint, uint, uint, uint);
template [[host_name("tfc_hc_upv_q6_m16")]]   kernel void tfc_hc_upv_qhc_mc_impl<6u, 2u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint);
template [[host_name("tfc_hc_upv_q4_m16")]]   kernel void tfc_hc_upv_qhc_mc_impl<4u, 2u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint);

template [[host_name("tfc_hc_downv_q8_m32")]] kernel void tfc_hc_downv_qhc_mc_impl<8u, 4u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, uint, uint, uint, uint);
template [[host_name("tfc_hc_downv_q6_m32")]] kernel void tfc_hc_downv_qhc_mc_impl<6u, 4u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, uint, uint, uint, uint);
template [[host_name("tfc_hc_downv_q4_m32")]] kernel void tfc_hc_downv_qhc_mc_impl<4u, 4u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, uint, uint, uint, uint);
template [[host_name("tfc_hc_upv_q8_m32")]]   kernel void tfc_hc_upv_qhc_mc_impl<8u, 4u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint);
template [[host_name("tfc_hc_upv_q6_m32")]]   kernel void tfc_hc_upv_qhc_mc_impl<6u, 4u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint);
template [[host_name("tfc_hc_upv_q4_m32")]]   kernel void tfc_hc_upv_qhc_mc_impl<4u, 4u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint);
#if __METAL_VERSION__ >= 310
// ============================================================================
// 8. Apple9 Metal 3.1 Native BF16 / simdgroup_bfloat8x8 HyperConnections
// ============================================================================

inline void hc_mma_bf8_step(
    thread simdgroup_float8x8& C,
    bfloat4 h0, bfloat4 h1, bfloat4 h2, bfloat4 h3,
    bfloat4 a0, bfloat4 a1, bfloat4 c0, bfloat4 c1
) {
    simdgroup_bfloat8x8 Am, Bm;
    Bm.thread_elements()[0] = a0.x; Bm.thread_elements()[1] = c0.x; Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a0.y; Bm.thread_elements()[1] = c0.y; Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a0.z; Bm.thread_elements()[1] = c0.z; Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a0.w; Bm.thread_elements()[1] = c0.w; Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.x; Bm.thread_elements()[1] = c1.x; Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.y; Bm.thread_elements()[1] = c1.y; Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.z; Bm.thread_elements()[1] = c1.z; Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, Am, Bm, C);
    Bm.thread_elements()[0] = a1.w; Bm.thread_elements()[1] = c1.w; Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, Am, Bm, C);
}

inline void hc_mma_bf8_step2(
    thread simdgroup_float8x8& C0, thread simdgroup_float8x8& C1,
    bfloat4 h0, bfloat4 h1, bfloat4 h2, bfloat4 h3,
    bfloat4 a0, bfloat4 a1, bfloat4 c0, bfloat4 c1,
    bfloat4 b0, bfloat4 b1, bfloat4 d0, bfloat4 d1
) {
    simdgroup_bfloat8x8 Am, Bm0, Bm1;
    Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x;
    Bm0.thread_elements()[0] = a0.x; Bm0.thread_elements()[1] = c0.x; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b0.x; Bm1.thread_elements()[1] = d0.x; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y;
    Bm0.thread_elements()[0] = a0.y; Bm0.thread_elements()[1] = c0.y; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b0.y; Bm1.thread_elements()[1] = d0.y; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z;
    Bm0.thread_elements()[0] = a0.z; Bm0.thread_elements()[1] = c0.z; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b0.z; Bm1.thread_elements()[1] = d0.z; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w;
    Bm0.thread_elements()[0] = a0.w; Bm0.thread_elements()[1] = c0.w; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b0.w; Bm1.thread_elements()[1] = d0.w; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x;
    Bm0.thread_elements()[0] = a1.x; Bm0.thread_elements()[1] = c1.x; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b1.x; Bm1.thread_elements()[1] = d1.x; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y;
    Bm0.thread_elements()[0] = a1.y; Bm0.thread_elements()[1] = c1.y; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b1.y; Bm1.thread_elements()[1] = d1.y; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z;
    Bm0.thread_elements()[0] = a1.z; Bm0.thread_elements()[1] = c1.z; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b1.z; Bm1.thread_elements()[1] = d1.z; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
    Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w;
    Bm0.thread_elements()[0] = a1.w; Bm0.thread_elements()[1] = c1.w; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
    Bm1.thread_elements()[0] = b1.w; Bm1.thread_elements()[1] = d1.w; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
}

// Stream-split fused RMSNorm + BF16 Down for M=1:
// grid = ((N + 3) / 4, HC, 1), threads = ((D >= 2048) ? 8 : 4) * 32.
// Writes APART[st * N_STRIDE + r] = dot(W_st, H_st * WN_st) * rinv[st], and RINV[st].
// FC_HP_ALIGNED16 is true only when BOTH W and WN are 16B-aligned.
kernel void tfc_hc_downv_bf16_st_m1(
    const device uchar* W     [[buffer(0)]],
    const device float* H     [[buffer(1)]],
    const device uchar* WN    [[buffer(2)]],
    device float*       APART [[buffer(3)]],
    device float*       RINV  [[buffer(4)]],
    constant float&     eps   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint N_STRIDE = (N + 3u) & ~3u;
    const uint K = HC * D;
    const uint SPS = (D >= 2048u) ? 8u : 4u;
    const uint r0 = tgid.x * 4u;
    const uint st = tgid.y;
    if (r0 >= N || st >= HC) return;
    const device float* hs = H + ulong(st) * D;
    const device uchar* wn = WN + ulong(st) * D * 2u;
    float sq = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = (sg * 32u + lane) * 8u; c < D; c += SPS * 256u) {
        const float4 h0 = *(const device float4*)(hs + c);
        const float4 h1 = *(const device float4*)(hs + c + 4u);
        sq += dot(h0, h0) + dot(h1, h1);
        const uint4 wnu = hc_w16(wn + c * 2u, a16);
        const float4 x0 = h0 * float4(as_type<bfloat4>(wnu.xy));
        const float4 x1 = h1 * float4(as_type<bfloat4>(wnu.zw));
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint r = min(r0 + j, N - 1u);
            const uint4 u = hc_w16(W + (ulong(r) * K + ulong(st) * D + c) * 2u, a16);
            acc[j] += dot(float4(as_type<bfloat4>(u.xy)), x0) + dot(float4(as_type<bfloat4>(u.zw)), x1);
        }
    }
    const float sq_s = simd_sum(sq);
    threadgroup float rsq[8];
    threadgroup float ra[4][8];
    if (lane == 0u) rsq[sg] = sq_s;
    HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const float s = simd_sum(acc[j]);
        if (lane == 0u) ra[j][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float sq_t = 0.0f;
        for (uint p = 0u; p < SPS; ++p) sq_t += rsq[p];
        const float rinv = rsqrt(sq_t / float(D) + eps);
        if (tgid.x == 0u) RINV[st] = rinv;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint r = r0 + j;
            if (r < N) {
                float at = 0.0f;
                for (uint p = 0u; p < SPS; ++p) at += ra[j][p];
                APART[ulong(st) * N_STRIDE + r] = at * rinv;
            }
        }
    }
}

// Fused APART reduction + INJ + BF16 Up for M=1 (requires R == 256):
// grid = (D / 4, 1, 1), threads = 128 (4 SGs, 1 output dim per SG).
kernel void tfc_hc_upv_bf16_fap_m1(
    const device uchar* W     [[buffer(0)]],
    const device float* APART [[buffer(1)]],
    const device float* H     [[buffer(2)]],
    const device uchar* WN    [[buffer(3)]],
    const device float* RINV  [[buffer(4)]],
    device half*        X     [[buffer(5)]],
    device float*       INJ   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint N_STRIDE = (N + 3u) & ~3u;
    const float inv_hc = 1.0f / float(HC);
    const uint c = lane * 8u;
    float4 s0 = float4(0.0f), s1 = float4(0.0f);
    if (HC == 4u) {
        s0 = (*(const device float4*)(APART + 0ul * N_STRIDE + c) + *(const device float4*)(APART + 1ul * N_STRIDE + c))
           + (*(const device float4*)(APART + 2ul * N_STRIDE + c) + *(const device float4*)(APART + 3ul * N_STRIDE + c));
        s1 = (*(const device float4*)(APART + 0ul * N_STRIDE + c + 4u) + *(const device float4*)(APART + 1ul * N_STRIDE + c + 4u))
           + (*(const device float4*)(APART + 2ul * N_STRIDE + c + 4u) + *(const device float4*)(APART + 3ul * N_STRIDE + c + 4u));
    } else {
        for (uint st = 0u; st < HC; ++st) {
            s0 += *(const device float4*)(APART + ulong(st) * N_STRIDE + c);
            s1 += *(const device float4*)(APART + ulong(st) * N_STRIDE + c + 4u);
        }
    }
    const float4 a0 = float4(hc_silu(s0.x * inv_hc), hc_silu(s0.y * inv_hc), hc_silu(s0.z * inv_hc), hc_silu(s0.w * inv_hc));
    const float4 a1 = float4(hc_silu(s1.x * inv_hc), hc_silu(s1.y * inv_hc), hc_silu(s1.z * inv_hc), hc_silu(s1.w * inv_hc));
    if (FC_HP_COMBINE && tgid == 0u && sg == 0u && lane < HC) {
        float vi = 0.0f;
        for (uint st = 0u; st < HC; ++st) vi += APART[ulong(st) * N_STRIDE + R + lane];
        INJ[lane] = 2.0f * hc_sigmoid(vi * inv_hc);
    }
    const uint d = tgid * 4u + sg;
    float sum = 0.0f;
    if (HC == 4u) {
        const uint4 w0 = hc_w16(W + ((0ul * D + d) * R + c) * 2u, a16);
        const uint4 w1 = hc_w16(W + ((1ul * D + d) * R + c) * 2u, a16);
        const uint4 w2 = hc_w16(W + ((2ul * D + d) * R + c) * 2u, a16);
        const uint4 w3 = hc_w16(W + ((3ul * D + d) * R + c) * 2u, a16);
        const float u0 = simd_sum(dot(float4(as_type<bfloat4>(w0.xy)), a0) + dot(float4(as_type<bfloat4>(w0.zw)), a1));
        const float u1 = simd_sum(dot(float4(as_type<bfloat4>(w1.xy)), a0) + dot(float4(as_type<bfloat4>(w1.zw)), a1));
        const float u2 = simd_sum(dot(float4(as_type<bfloat4>(w2.xy)), a0) + dot(float4(as_type<bfloat4>(w2.zw)), a1));
        const float u3 = simd_sum(dot(float4(as_type<bfloat4>(w3.xy)), a0) + dot(float4(as_type<bfloat4>(w3.zw)), a1));
        if (lane == 0u) {
            const float n0 = H[0ul * D + d] * RINV[0] * hc_bf(WN + (0ul * D + d) * 2u);
            const float n1 = H[1ul * D + d] * RINV[1] * hc_bf(WN + (1ul * D + d) * 2u);
            const float n2 = H[2ul * D + d] * RINV[2] * hc_bf(WN + (2ul * D + d) * 2u);
            const float n3 = H[3ul * D + d] * RINV[3] * hc_bf(WN + (3ul * D + d) * 2u);
            sum = hc_sigmoid(u0) * n0 + hc_sigmoid(u1) * n1 + hc_sigmoid(u2) * n2 + hc_sigmoid(u3) * n3;
        }
    } else {
        for (uint st = 0u; st < HC; ++st) {
            const uint4 wu = hc_w16(W + ((ulong(st) * D + d) * R + c) * 2u, a16);
            const float u = simd_sum(dot(float4(as_type<bfloat4>(wu.xy)), a0) + dot(float4(as_type<bfloat4>(wu.zw)), a1));
            if (lane == 0u) {
                const float ns = H[ulong(st) * D + d] * RINV[st] * hc_bf(WN + (ulong(st) * D + d) * 2u);
                sum += hc_sigmoid(u) * ns;
            }
        }
    }
    if (lane == 0u) X[d] = half(sum * inv_hc);
}

// Fused RMSNorm + Native simdgroup_bfloat8x8 Down for M=2..8 (eliminates HC_NORM_M8 & NO buffer):
// grid = ((N + 7) / 8, 1, 1), threads = 512 (16 SGs partitioned SPS = 16 / HC per stream; requires HC in {1,2,4,8}).
// Writes bfloat* A[M, R], float* INJ[M, HC] (when FC_HP_COMBINE), and float* RINV[M, HC].
// FC_HP_ALIGNED16 is true only when BOTH W and WN are 16B-aligned.
kernel void tfc_hc_downv_bf16_m8_m31(
    const device uchar* W    [[buffer(0)]],
    const device float* H    [[buffer(1)]],
    const device uchar* WN   [[buffer(2)]],
    device bfloat*      A    [[buffer(3)]],
    device float*       INJ  [[buffer(4)]],
    device float*       RINV [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    constant float&     eps  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, DG = D >> 6u;
    const uint SPS = 16u / HC;
    const uint st = sg / SPS, sgi = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device float* hr0 = H + ulong(m0ok ? fn : 0u) * K + ulong(st) * D;
    const device float* hr1 = H + ulong(m1ok ? (fn + 1u) : 0u) * K + ulong(st) * D;
    const device uchar* wns = WN + ulong(st) * D * 2u;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float ss0 = 0.0f, ss1 = 0.0f;
    for (uint lg = sgi; lg < DG; lg += SPS) {
        const uint g = st * DG + lg;
        const device uchar* wp = W + (ulong(n) * K + 64u * g + 16u * b) * 2u;
        const uint4 wu0 = hc_w16(wp + 0u, a16);
        const uint4 wu1 = hc_w16(wp + 16u, a16);
        const uint kx = 64u * lg + 16u * sb + 4u * se;
        const float4 wnf0 = a16 ? float4(*(const device bfloat4*)(wns + kx * 2u))        : hc_bf4(wns + kx * 2u);
        const float4 wnf1 = a16 ? float4(*(const device bfloat4*)(wns + (kx + 8u) * 2u)) : hc_bf4(wns + (kx + 8u) * 2u);
        const float4 x0a = m0ok ? *(const device float4*)(hr0 + kx)      : float4(0.0f);
        const float4 x0b = m0ok ? *(const device float4*)(hr0 + kx + 8u) : float4(0.0f);
        const float4 x1a = m1ok ? *(const device float4*)(hr1 + kx)      : float4(0.0f);
        const float4 x1b = m1ok ? *(const device float4*)(hr1 + kx + 8u) : float4(0.0f);
        ss0 += dot(x0a, x0a) + dot(x0b, x0b);
        ss1 += dot(x1a, x1a) + dot(x1b, x1b);
        hc_mma_bf8_step(C, as_type<bfloat4>(wu0.xy), as_type<bfloat4>(wu0.zw),
                        as_type<bfloat4>(wu1.xy), as_type<bfloat4>(wu1.zw),
                        bfloat4(x0a * wnf0), bfloat4(x0b * wnf1),
                        bfloat4(x1a * wnf0), bfloat4(x1b * wnf1));
    }
    ss0 += simd_shuffle_xor(ss0, 2);  ss1 += simd_shuffle_xor(ss1, 2);
    ss0 += simd_shuffle_xor(ss0, 4);  ss1 += simd_shuffle_xor(ss1, 4);
    ss0 += simd_shuffle_xor(ss0, 16); ss1 += simd_shuffle_xor(ss1, 16);
    threadgroup float red[16][65];
    threadgroup float s_ss[16][8];
    red[sg][fm * 8u + fn]      = C.thread_elements()[0];
    red[sg][fm * 8u + fn + 1u] = C.thread_elements()[1];
    if (fm == 0u) { s_ss[sg][fn] = ss0; s_ss[sg][fn + 1u] = ss1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            if (HC == 4u) {
                HC_UNROLL for (uint s = 0u; s < 4u; ++s) {
                    const uint base_sg = s * 4u;
                    const float sq = (s_ss[base_sg + 0u][m] + s_ss[base_sg + 1u][m])
                                   + (s_ss[base_sg + 2u][m] + s_ss[base_sg + 3u][m]);
                    const float ri = rsqrt(sq / float(D) + eps);
                    if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                    const float vs = (red[base_sg + 0u][r * 8u + m] + red[base_sg + 1u][r * 8u + m])
                                   + (red[base_sg + 2u][r * 8u + m] + red[base_sg + 3u][r * 8u + m]);
                    v += vs * ri;
                }
            } else {
                for (uint s = 0u; s < HC; ++s) {
                    const uint base_sg = s * SPS;
                    float sq = 0.0f, vs = 0.0f;
                    for (uint p = 0u; p < SPS; ++p) {
                        sq += s_ss[base_sg + p][m];
                        vs += red[base_sg + p][r * 8u + m];
                    }
                    const float ri = rsqrt(sq / float(D) + eps);
                    if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                    v += vs * ri;
                }
            }
            const float scaled = v / float(HC);
            if (gn < R) A[ulong(m) * R + gn] = bfloat(hc_silu(scaled));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(scaled);
        }
    }
}

// Fused 1-stream-per-SG Native simdgroup_bfloat8x8 Up for M=2..8 (paired with tfc_hc_downv_bf16_m8_m31):
// grid = (D / 8, 1, 1), threads = HC * 32 (1 SG per stream -> 256 TGs x 128 th for D=2048, HC=4).
kernel void tfc_hc_upv_bf16_m8_m31(
    const device uchar*  W    [[buffer(0)]],
    const device bfloat* A    [[buffer(1)]],
    const device float*  H    [[buffer(2)]],
    const device uchar*  WN   [[buffer(3)]],
    const device float*  RINV [[buffer(4)]],
    device half*         X    [[buffer(5)]],
    constant uint&       M    [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KG = R >> 6u;
    const uint st = sg;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device bfloat* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device bfloat* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const ulong row = ulong(st) * D + d0 + fm;
    for (uint g = 0u; g < KG; ++g) {
        const device uchar* wp = W + (row * R + 64u * g + 16u * b) * 2u;
        const uint4 wu0 = hc_w16(wp + 0u, a16);
        const uint4 wu1 = hc_w16(wp + 16u, a16);
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const bfloat4 a0 = m0ok ? *(const device bfloat4*)(xr0 + kx)      : bfloat4(0.0bf);
        const bfloat4 a1 = m0ok ? *(const device bfloat4*)(xr0 + kx + 8u) : bfloat4(0.0bf);
        const bfloat4 c0 = m1ok ? *(const device bfloat4*)(xr1 + kx)      : bfloat4(0.0bf);
        const bfloat4 c1 = m1ok ? *(const device bfloat4*)(xr1 + kx + 8u) : bfloat4(0.0bf);
        hc_mma_bf8_step(C, as_type<bfloat4>(wu0.xy), as_type<bfloat4>(wu0.zw),
                        as_type<bfloat4>(wu1.xy), as_type<bfloat4>(wu1.zw),
                        a0, a1, c0, c1);
    }
    const uint d = d0 + fm;
    const float wn_v = hc_bf(WN + (ulong(st) * D + d) * 2u);
    float p0 = 0.0f, p1 = 0.0f;
    if (m0ok) p0 = hc_sigmoid(C.thread_elements()[0]) * (H[ulong(fn) * K + ulong(st) * D + d] * RINV[fn * HC + st] * wn_v);
    if (m1ok) p1 = hc_sigmoid(C.thread_elements()[1]) * (H[ulong(fn + 1u) * K + ulong(st) * D + d] * RINV[(fn + 1u) * HC + st] * wn_v);
    threadgroup float sO[8][65];
    sO[st][fm * 8u + fn]      = p0;
    sO[st][fm * 8u + fn + 1u] = p1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (st == 0u) {
        const float inv_hc = 1.0f / float(HC);
        if (m0ok) {
            const uint idx = fm * 8u + fn;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn) * D + d] = half(sum * inv_hc);
        }
        if (m1ok) {
            const uint idx = fm * 8u + fn + 1u;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn + 1u) * D + d] = half(sum * inv_hc);
        }
    }
}

// Fused RMSNorm + Native simdgroup_bfloat8x8 Down for M=9..16 (zero-NO, reads W and WN ONCE for all 16 rows):
// grid = ((N + 7) / 8, 1, 1), threads = 512 (16 SGs partitioned SPS = 16 / HC per stream; requires HC in {1,2,4,8}).
kernel void tfc_hc_downv_bf16_m16_m31(
    const device uchar* W    [[buffer(0)]],
    const device float* H    [[buffer(1)]],
    const device uchar* WN   [[buffer(2)]],
    device bfloat*      A    [[buffer(3)]],
    device float*       INJ  [[buffer(4)]],
    device float*       RINV [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    constant float&     eps  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, DG = D >> 6u;
    const uint SPS = 16u / HC;
    const uint st = sg / SPS, sgi = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0a = fn < M, m1a = (fn + 1u) < M;
    const bool m0b = (8u + fn) < M, m1b = (8u + fn + 1u) < M;
    const device float* hr0a = H + ulong(m0a ? fn : 0u) * K + ulong(st) * D;
    const device float* hr1a = H + ulong(m1a ? (fn + 1u) : 0u) * K + ulong(st) * D;
    const device float* hr0b = H + ulong(m0b ? (8u + fn) : 0u) * K + ulong(st) * D;
    const device float* hr1b = H + ulong(m1b ? (8u + fn + 1u) : 0u) * K + ulong(st) * D;
    const device uchar* wns = WN + ulong(st) * D * 2u;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float ss0a = 0.0f, ss1a = 0.0f, ss0b = 0.0f, ss1b = 0.0f;
    for (uint lg = sgi; lg < DG; lg += SPS) {
        const uint g = st * DG + lg;
        const device uchar* wp = W + (ulong(n) * K + 64u * g + 16u * b) * 2u;
        const uint kx = 64u * lg + 16u * sb + 4u * se;
        HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
            const uint4 wu = hc_w16(wp + i * 16u, a16);
            const uint kxi = kx + 8u * i;
            const float4 wnf = a16 ? float4(*(const device bfloat4*)(wns + kxi * 2u)) : hc_bf4(wns + kxi * 2u);
            const float4 x0 = m0a ? *(const device float4*)(hr0a + kxi) : float4(0.0f);
            const float4 x1 = m1a ? *(const device float4*)(hr1a + kxi) : float4(0.0f);
            const float4 y0 = m0b ? *(const device float4*)(hr0b + kxi) : float4(0.0f);
            const float4 y1 = m1b ? *(const device float4*)(hr1b + kxi) : float4(0.0f);
            ss0a += dot(x0, x0); ss1a += dot(x1, x1);
            ss0b += dot(y0, y0); ss1b += dot(y1, y1);
            const bfloat4 h0 = as_type<bfloat4>(wu.xy), h1 = as_type<bfloat4>(wu.zw);
            const bfloat4 a0 = bfloat4(x0 * wnf), c0 = bfloat4(x1 * wnf);
            const bfloat4 b0 = bfloat4(y0 * wnf), d0 = bfloat4(y1 * wnf);
            simdgroup_bfloat8x8 Am, Bm0, Bm1;
            Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x;
            Bm0.thread_elements()[0] = a0.x; Bm0.thread_elements()[1] = c0.x; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.x; Bm1.thread_elements()[1] = d0.x; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
            Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y;
            Bm0.thread_elements()[0] = a0.y; Bm0.thread_elements()[1] = c0.y; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.y; Bm1.thread_elements()[1] = d0.y; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
            Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z;
            Bm0.thread_elements()[0] = a0.z; Bm0.thread_elements()[1] = c0.z; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.z; Bm1.thread_elements()[1] = d0.z; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
            Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w;
            Bm0.thread_elements()[0] = a0.w; Bm0.thread_elements()[1] = c0.w; simdgroup_multiply_accumulate(C0, Am, Bm0, C0);
            Bm1.thread_elements()[0] = b0.w; Bm1.thread_elements()[1] = d0.w; simdgroup_multiply_accumulate(C1, Am, Bm1, C1);
        }
    }
    ss0a += simd_shuffle_xor(ss0a, 2);  ss1a += simd_shuffle_xor(ss1a, 2);
    ss0a += simd_shuffle_xor(ss0a, 4);  ss1a += simd_shuffle_xor(ss1a, 4);
    ss0a += simd_shuffle_xor(ss0a, 16); ss1a += simd_shuffle_xor(ss1a, 16);
    ss0b += simd_shuffle_xor(ss0b, 2);  ss1b += simd_shuffle_xor(ss1b, 2);
    ss0b += simd_shuffle_xor(ss0b, 4);  ss1b += simd_shuffle_xor(ss1b, 4);
    ss0b += simd_shuffle_xor(ss0b, 16); ss1b += simd_shuffle_xor(ss1b, 16);
    threadgroup float red[16][65];
    threadgroup float s_ss[16][16];
    if (fm == 0u) {
        s_ss[sg][fn]           = ss0a;
        s_ss[sg][fn + 1u]      = ss1a;
        s_ss[sg][8u + fn]      = ss0b;
        s_ss[sg][8u + fn + 1u] = ss1b;
    }
    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        red[sg][fm * 8u + fn]      = (h == 0u) ? C0.thread_elements()[0] : C1.thread_elements()[0];
        red[sg][fm * 8u + fn + 1u] = (h == 0u) ? C0.thread_elements()[1] : C1.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint r = tid >> 3u, m = h * 8u + (tid & 7u), gn = n0 + r;
            if (m < M && gn < N) {
                float v = 0.0f;
                if (HC == 4u) {
                    HC_UNROLL for (uint s = 0u; s < 4u; ++s) {
                        const uint base_sg = s * 4u;
                        const float sq = (s_ss[base_sg + 0u][m] + s_ss[base_sg + 1u][m])
                                       + (s_ss[base_sg + 2u][m] + s_ss[base_sg + 3u][m]);
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        const float vs = (red[base_sg + 0u][r * 8u + (tid & 7u)] + red[base_sg + 1u][r * 8u + (tid & 7u)])
                                       + (red[base_sg + 2u][r * 8u + (tid & 7u)] + red[base_sg + 3u][r * 8u + (tid & 7u)]);
                        v += vs * ri;
                    }
                } else {
                    for (uint s = 0u; s < HC; ++s) {
                        const uint base_sg = s * SPS;
                        float sq = 0.0f, vs = 0.0f;
                        for (uint p = 0u; p < SPS; ++p) {
                            sq += s_ss[base_sg + p][m];
                            vs += red[base_sg + p][r * 8u + (tid & 7u)];
                        }
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        v += vs * ri;
                    }
                }
                const float scaled = v / float(HC);
                if (gn < R) A[ulong(m) * R + gn] = bfloat(hc_silu(scaled));
                else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(scaled);
            }
        }
    }
}

// Fused 1-stream-per-SG Native simdgroup_bfloat8x8 Up for M=9..16 (reads W and WN ONCE for all 16 rows):
// grid = (D / 8, 1, 1), threads = HC * 32.
kernel void tfc_hc_upv_bf16_m16_m31(
    const device uchar*  W    [[buffer(0)]],
    const device bfloat* A    [[buffer(1)]],
    const device float*  H    [[buffer(2)]],
    const device uchar*  WN   [[buffer(3)]],
    const device float*  RINV [[buffer(4)]],
    device half*         X    [[buffer(5)]],
    constant uint&       M    [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KG = R >> 6u;
    const uint st = sg;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0a = fn < M, m1a = (fn + 1u) < M;
    const bool m0b = (8u + fn) < M, m1b = (8u + fn + 1u) < M;
    const device bfloat* xr0a = A + ulong(m0a ? fn : 0u) * R;
    const device bfloat* xr1a = A + ulong(m1a ? (fn + 1u) : 0u) * R;
    const device bfloat* xr0b = A + ulong(m0b ? (8u + fn) : 0u) * R;
    const device bfloat* xr1b = A + ulong(m1b ? (8u + fn + 1u) : 0u) * R;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const ulong row = ulong(st) * D + d0 + fm;
    for (uint g = 0u; g < KG; ++g) {
        const device uchar* wp = W + (row * R + 64u * g + 16u * b) * 2u;
        const uint4 wu0 = hc_w16(wp + 0u, a16);
        const uint4 wu1 = hc_w16(wp + 16u, a16);
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const bfloat4 a0 = m0a ? *(const device bfloat4*)(xr0a + kx)      : bfloat4(0.0bf);
        const bfloat4 a1 = m0a ? *(const device bfloat4*)(xr0a + kx + 8u) : bfloat4(0.0bf);
        const bfloat4 c0 = m1a ? *(const device bfloat4*)(xr1a + kx)      : bfloat4(0.0bf);
        const bfloat4 c1 = m1a ? *(const device bfloat4*)(xr1a + kx + 8u) : bfloat4(0.0bf);
        const bfloat4 b0 = m0b ? *(const device bfloat4*)(xr0b + kx)      : bfloat4(0.0bf);
        const bfloat4 b1 = m0b ? *(const device bfloat4*)(xr0b + kx + 8u) : bfloat4(0.0bf);
        const bfloat4 d0v = m1b ? *(const device bfloat4*)(xr1b + kx)      : bfloat4(0.0bf);
        const bfloat4 d1v = m1b ? *(const device bfloat4*)(xr1b + kx + 8u) : bfloat4(0.0bf);
        hc_mma_bf8_step2(C0, C1,
                         as_type<bfloat4>(wu0.xy), as_type<bfloat4>(wu0.zw),
                         as_type<bfloat4>(wu1.xy), as_type<bfloat4>(wu1.zw),
                         a0, a1, c0, c1, b0, b1, d0v, d1v);
    }
    const uint d = d0 + fm;
    const float wn_v = hc_bf(WN + (ulong(st) * D + d) * 2u);
    float p0a = 0.0f, p1a = 0.0f, p0b = 0.0f, p1b = 0.0f;
    if (m0a) p0a = hc_sigmoid(C0.thread_elements()[0]) * (H[ulong(fn) * K + ulong(st) * D + d] * RINV[fn * HC + st] * wn_v);
    if (m1a) p1a = hc_sigmoid(C0.thread_elements()[1]) * (H[ulong(fn + 1u) * K + ulong(st) * D + d] * RINV[(fn + 1u) * HC + st] * wn_v);
    if (m0b) p0b = hc_sigmoid(C1.thread_elements()[0]) * (H[ulong(8u + fn) * K + ulong(st) * D + d] * RINV[(8u + fn) * HC + st] * wn_v);
    if (m1b) p1b = hc_sigmoid(C1.thread_elements()[1]) * (H[ulong(8u + fn + 1u) * K + ulong(st) * D + d] * RINV[(8u + fn + 1u) * HC + st] * wn_v);
    threadgroup float sO[8][129];
    sO[st][fm * 16u + fn]           = p0a;
    sO[st][fm * 16u + fn + 1u]      = p1a;
    sO[st][fm * 16u + 8u + fn]      = p0b;
    sO[st][fm * 16u + 8u + fn + 1u] = p1b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (st == 0u) {
        const float inv_hc = 1.0f / float(HC);
        if (m0a) {
            const uint idx = fm * 16u + fn;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn) * D + d] = half(sum * inv_hc);
        }
        if (m1a) {
            const uint idx = fm * 16u + fn + 1u;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(fn + 1u) * D + d] = half(sum * inv_hc);
        }
        if (m0b) {
            const uint idx = fm * 16u + 8u + fn;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(8u + fn) * D + d] = half(sum * inv_hc);
        }
        if (m1b) {
            const uint idx = fm * 16u + 8u + fn + 1u;
            float sum = 0.0f;
            if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
            else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
            X[ulong(8u + fn + 1u) * D + d] = half(sum * inv_hc);
        }
    }
}

// Direct-A Native simdgroup_bfloat8x8 Down for M = 17..32 (reads W & WN ONCE, zero APART overhead):
kernel void tfc_hc_downv_bf16_m32_m31(
    const device uchar* W    [[buffer(0)]],
    const device float* H    [[buffer(1)]],
    const device uchar* WN   [[buffer(2)]],
    device bfloat*      A    [[buffer(3)]],
    device float*       INJ  [[buffer(4)]],
    device float*       RINV [[buffer(5)]],
    constant uint&      M    [[buffer(6)]],
    constant float&     eps  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, DG = D >> 6u;
    const uint SPS = 16u / HC;
    const uint st = sg / SPS, sgi = sg % SPS;
    const uint ntiles = min(4u, (M + 7u) >> 3u);
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const device uchar* wns = WN + ulong(st) * D * 2u;
    simdgroup_float8x8 C[4];
    float ss0[4], ss1[4];
    HC_UNROLL for (uint h = 0u; h < 4u; ++h) {
        C[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        ss0[h] = 0.0f; ss1[h] = 0.0f;
    }
    for (uint lg = sgi; lg < DG; lg += SPS) {
        const uint g = st * DG + lg;
        const device uchar* wp = W + (ulong(n) * K + 64u * g + 16u * b) * 2u;
        const uint kx = 64u * lg + 16u * sb + 4u * se;
        HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
            const uint4 wu = hc_w16(wp + i * 16u, a16);
            const uint kxi = kx + 8u * i;
            const float4 wnf = a16 ? float4(*(const device bfloat4*)(wns + kxi * 2u)) : hc_bf4(wns + kxi * 2u);
            const bfloat4 h0 = as_type<bfloat4>(wu.xy), h1 = as_type<bfloat4>(wu.zw);
            HC_UNROLL for (uint h = 0u; h < 4u; ++h) {
                if (h < ntiles) {
                    const uint gm0 = h * 8u + fn, gm1 = gm0 + 1u;
                    const bool m0ok = gm0 < M, m1ok = gm1 < M;
                    const float4 x0 = m0ok ? *(const device float4*)(H + ulong(gm0) * K + ulong(st) * D + kxi) : float4(0.0f);
                    const float4 x1 = m1ok ? *(const device float4*)(H + ulong(gm1) * K + ulong(st) * D + kxi) : float4(0.0f);
                    ss0[h] += dot(x0, x0); ss1[h] += dot(x1, x1);
                    const bfloat4 a0 = bfloat4(x0 * wnf), c0 = bfloat4(x1 * wnf);
                    simdgroup_bfloat8x8 Am, Bm;
                    Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x;
                    Bm.thread_elements()[0] = a0.x; Bm.thread_elements()[1] = c0.x; simdgroup_multiply_accumulate(C[h], Am, Bm, C[h]);
                    Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y;
                    Bm.thread_elements()[0] = a0.y; Bm.thread_elements()[1] = c0.y; simdgroup_multiply_accumulate(C[h], Am, Bm, C[h]);
                    Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z;
                    Bm.thread_elements()[0] = a0.z; Bm.thread_elements()[1] = c0.z; simdgroup_multiply_accumulate(C[h], Am, Bm, C[h]);
                    Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w;
                    Bm.thread_elements()[0] = a0.w; Bm.thread_elements()[1] = c0.w; simdgroup_multiply_accumulate(C[h], Am, Bm, C[h]);
                }
            }
        }
    }
    threadgroup float red[16][65];
    threadgroup float s_ss[16][32];
    HC_UNROLL for (uint h = 0u; h < 4u; ++h) {
        if (h < ntiles) {
            ss0[h] += simd_shuffle_xor(ss0[h], 2);  ss1[h] += simd_shuffle_xor(ss1[h], 2);
            ss0[h] += simd_shuffle_xor(ss0[h], 4);  ss1[h] += simd_shuffle_xor(ss1[h], 4);
            ss0[h] += simd_shuffle_xor(ss0[h], 16); ss1[h] += simd_shuffle_xor(ss1[h], 16);
            if (fm == 0u) {
                s_ss[sg][h * 8u + fn]      = ss0[h];
                s_ss[sg][h * 8u + fn + 1u] = ss1[h];
            }
        }
    }
    for (uint h = 0u; h < ntiles; ++h) {
        if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        red[sg][fm * 8u + fn]      = C[h].thread_elements()[0];
        red[sg][fm * 8u + fn + 1u] = C[h].thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint r = tid >> 3u, ml = tid & 7u, m = h * 8u + ml, gn = n0 + r;
            if (m < M && gn < N) {
                float v = 0.0f;
                if (HC == 4u) {
                    HC_UNROLL for (uint s = 0u; s < 4u; ++s) {
                        const uint base_sg = s * 4u;
                        const float sq = (s_ss[base_sg + 0u][m] + s_ss[base_sg + 1u][m])
                                       + (s_ss[base_sg + 2u][m] + s_ss[base_sg + 3u][m]);
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        const float vs = (red[base_sg + 0u][r * 8u + ml] + red[base_sg + 1u][r * 8u + ml])
                                       + (red[base_sg + 2u][r * 8u + ml] + red[base_sg + 3u][r * 8u + ml]);
                        v += vs * ri;
                    }
                } else {
                    for (uint s = 0u; s < HC; ++s) {
                        const uint base_sg = s * SPS;
                        float sq = 0.0f, vs = 0.0f;
                        for (uint p = 0u; p < SPS; ++p) { sq += s_ss[base_sg + p][m]; vs += red[base_sg + p][r * 8u + ml]; }
                        const float ri = rsqrt(sq / float(D) + eps);
                        if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
                        v += vs * ri;
                    }
                }
                const float scaled = v / float(HC);
                if (gn < R) A[ulong(m) * R + gn] = bfloat(hc_silu(scaled));
                else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(scaled);
            }
        }
    }
}

// Direct-A Native simdgroup_bfloat8x8 Up for M = 17..32 (reads W & WN ONCE):
kernel void tfc_hc_upv_bf16_m32_m31(
    const device uchar*  W    [[buffer(0)]],
    const device bfloat* A    [[buffer(1)]],
    const device float*  H    [[buffer(2)]],
    const device uchar*  WN   [[buffer(3)]],
    const device float*  RINV [[buffer(4)]],
    device half*         X    [[buffer(5)]],
    constant uint&       M    [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool a16 = is_function_constant_defined(FC_HP_ALIGNED16) ? FC_HP_ALIGNED16 : false;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KG = R >> 6u;
    const uint st = sg;
    const uint ntiles = min(4u, (M + 7u) >> 3u);
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const ulong row = ulong(st) * D + d0 + fm;
    simdgroup_float8x8 C[4];
    HC_UNROLL for (uint h = 0u; h < 4u; ++h) C[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0u; g < KG; ++g) {
        const device uchar* wp = W + (row * R + 64u * g + 16u * b) * 2u;
        const uint4 wu0 = hc_w16(wp + 0u, a16);
        const uint4 wu1 = hc_w16(wp + 16u, a16);
        const bfloat4 w0 = as_type<bfloat4>(wu0.xy), w1 = as_type<bfloat4>(wu0.zw);
        const bfloat4 w2 = as_type<bfloat4>(wu1.xy), w3 = as_type<bfloat4>(wu1.zw);
        const uint kx = 64u * g + 16u * sb + 4u * se;
        HC_UNROLL for (uint h = 0u; h < 4u; ++h) {
            if (h < ntiles) {
                const uint gm0 = h * 8u + fn, gm1 = gm0 + 1u;
                const bool m0ok = gm0 < M, m1ok = gm1 < M;
                const device bfloat* xr0 = A + ulong(m0ok ? gm0 : 0u) * R + kx;
                const device bfloat* xr1 = A + ulong(m1ok ? gm1 : 0u) * R + kx;
                const bfloat4 a0 = m0ok ? *(const device bfloat4*)(xr0)      : bfloat4(0.0bf);
                const bfloat4 a1 = m0ok ? *(const device bfloat4*)(xr0 + 8u) : bfloat4(0.0bf);
                const bfloat4 c0 = m1ok ? *(const device bfloat4*)(xr1)      : bfloat4(0.0bf);
                const bfloat4 c1 = m1ok ? *(const device bfloat4*)(xr1 + 8u) : bfloat4(0.0bf);
                hc_mma_bf8_step(C[h], w0, w1, w2, w3, a0, a1, c0, c1);
            }
        }
    }
    const uint d = d0 + fm;
    const float wn_v = hc_bf(WN + (ulong(st) * D + d) * 2u);
    const float inv_hc = 1.0f / float(HC);
    threadgroup float sO[8][65];
    for (uint h = 0u; h < ntiles; ++h) {
        if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm0 = h * 8u + fn, gm1 = gm0 + 1u;
        const bool m0ok = gm0 < M, m1ok = gm1 < M;
        float p0 = 0.0f, p1 = 0.0f;
        if (m0ok) p0 = hc_sigmoid(C[h].thread_elements()[0]) * (H[ulong(gm0) * K + ulong(st) * D + d] * RINV[gm0 * HC + st] * wn_v);
        if (m1ok) p1 = hc_sigmoid(C[h].thread_elements()[1]) * (H[ulong(gm1) * K + ulong(st) * D + d] * RINV[gm1 * HC + st] * wn_v);
        sO[st][fm * 8u + fn]      = p0;
        sO[st][fm * 8u + fn + 1u] = p1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st == 0u) {
            if (m0ok) {
                const uint idx = fm * 8u + fn;
                float sum = 0.0f;
                if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
                else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
                X[ulong(gm0) * D + d] = half(sum * inv_hc);
            }
            if (m1ok) {
                const uint idx = fm * 8u + fn + 1u;
                float sum = 0.0f;
                if (HC == 4u) sum = (sO[0][idx] + sO[1][idx]) + (sO[2][idx] + sO[3][idx]);
                else for (uint s = 0u; s < HC; ++s) sum += sO[s][idx];
                X[ulong(gm1) * D + d] = half(sum * inv_hc);
            }
        }
    }
}
#endif // __METAL_VERSION__ >= 310
