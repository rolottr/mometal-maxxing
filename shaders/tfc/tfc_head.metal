// Offline Two-Tier Template + Function Constant (TFC) shader library for LM head, BitScreen & GDN a/b projections.
// Retires runtime string generation in src/kgen/kgen_head.cpp and src/kgen/kgen_norm.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../mometal_abi.h"
#include "../core/mometal_load.h"

using namespace metal;

constant bool FC_HEAD_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_HEAD_DIM_D     [[function_constant(FC_DIM_D)]];
constant uint FC_HEAD_DIM_N     [[function_constant(FC_DIM_N)]];
constant uint FC_HEAD_DIM_K      [[function_constant(FC_DIM_K)]];
constant uint FC_HEAD_GROUP_SIZE [[function_constant(FC_GROUP_SIZE)]];

struct TfcHeadQmmParams { uint M; uint N; uint K; uint add_residual; };
struct TfcHeadArgmaxOut { uint idx; float val; };
struct TfcBitScreenParams { uint V; uint B; uint n_extra; uint R; };
struct TfcDFlashLogitCand { float val; uint id; };
struct TfcDFlashBsTopkParams { uint M; uint K; };

// ============================================================================
// 1. GDN Dual a/b Small Projections (replaces kgen_norm::ab_proj8 & ab_proj16)
// ============================================================================
kernel void tfc_ab_proj8(
    const device uchar* WA0 [[buffer(0)]], const device uchar* SA0 [[buffer(1)]], const device uchar* BA0 [[buffer(2)]],
    const device uchar* WA1 [[buffer(3)]], const device uchar* SA1 [[buffer(4)]], const device uchar* BA1 [[buffer(5)]],
    const device half*  X   [[buffer(6)]],
    device float*       YA0 [[buffer(7)]],
    device float*       YA1 [[buffer(8)]],
    constant TfcHeadQmmParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint Np = (N + 7u) & ~7u, KW = K >> 3u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    const uint t_before = Np >> 3u;
    uint tx = tgid.x;
    const device uchar *W0 = WA0, *S0 = SA0, *B0 = BA0;
    device float* Y = YA0;
    if (tgid.x >= t_before) {
        tx = tgid.x - t_before;
        W0 = WA1; S0 = SA1; B0 = BA1; Y = YA1;
    }

    threadgroup float red[4][64];
    const uint n0 = tx * 8u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint g = sg; g < G; g += 4u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        const uint n = min(n0 + fm, N - 1u);
        const uint2 wq = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, false);
        const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
        const float bi_raw = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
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
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        const half2 sc_h = half2(half(sc)), bi_h = half2(half(bi));
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint wv = (i == 0u) ? wq.x : wq.y;
            #pragma clang loop unroll(full)
            for (uint tt = 0u; tt < 4u; ++tt) {
                simdgroup_half8x8 A;
                const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                const half2 hv = is_g32 ? fma(raw - half2(1024.0h), sc_h, bi_h) : raw;
                A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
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

    red[sg][fm * 8u + fn]      = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < 64u; e += 128u) {
        const uint r = (e >> 3u) & 7u, m = e & 7u, gn = n0 + r;
        const float v0 = red[0][r * 8u + m] + red[1][r * 8u + m] + red[2][r * 8u + m] + red[3][r * 8u + m];
        if (m < p.M && gn < N) Y[m * N + gn] = v0;
    }
}

kernel void tfc_ab_proj16(
    const device uchar* WA0 [[buffer(0)]], const device uchar* SA0 [[buffer(1)]], const device uchar* BA0 [[buffer(2)]],
    const device uchar* WA1 [[buffer(3)]], const device uchar* SA1 [[buffer(4)]], const device uchar* BA1 [[buffer(5)]],
    const device half*  X   [[buffer(6)]],
    device float*       YA0 [[buffer(7)]],
    device float*       YA1 [[buffer(8)]],
    constant TfcHeadQmmParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint Np = (N + 7u) & ~7u, KW = K >> 3u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    const uint t_before = Np >> 3u;
    uint tx = tgid.x;
    const device uchar *W0 = WA0, *S0 = SA0, *B0 = BA0;
    device float* Y = YA0;
    if (tgid.x >= t_before) {
        tx = tgid.x - t_before;
        W0 = WA1; S0 = SA1; B0 = BA1; Y = YA1;
    }

    const uint n0 = tx * 8u, m0 = tgid.y * 16u;
    if (m0 >= p.M) return;

    threadgroup float red[4][128];
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    bool mok[2][2];
    const device half* xr[2][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint gm = m0 + 8u * c + fn + r;
            mok[c][r] = gm < p.M;
            xr[c][r] = X + ulong(mok[c][r] ? gm : 0u) * K;
        }
    }

    for (uint g = sg; g < G; g += 4u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        const uint n = min(n0 + fm, N - 1u);
        const uint2 wq = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, false);
        const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
        const float bi_raw = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
        const float bi = is_g32 ? bi_raw : (bi_raw - 1024.0f * sc);

        const uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[2][8];
        float xs[2][2];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            const half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            const half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            const half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            const half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);
            if (!is_g32) {
                float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                         + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
                float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                         + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
                s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
                s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
                s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
                xs[c][0] = s0; xs[c][1] = s1;
            } else {
                xs[c][0] = 0.0f; xs[c][1] = 0.0f;
            }
            Bm[c][0].thread_elements()[0] = a0.x; Bm[c][0].thread_elements()[1] = c0.x;
            Bm[c][1].thread_elements()[0] = a0.y; Bm[c][1].thread_elements()[1] = c0.y;
            Bm[c][2].thread_elements()[0] = a0.z; Bm[c][2].thread_elements()[1] = c0.z;
            Bm[c][3].thread_elements()[0] = a0.w; Bm[c][3].thread_elements()[1] = c0.w;
            Bm[c][4].thread_elements()[0] = a1.x; Bm[c][4].thread_elements()[1] = c1.x;
            Bm[c][5].thread_elements()[0] = a1.y; Bm[c][5].thread_elements()[1] = c1.y;
            Bm[c][6].thread_elements()[0] = a1.z; Bm[c][6].thread_elements()[1] = c1.z;
            Bm[c][7].thread_elements()[0] = a1.w; Bm[c][7].thread_elements()[1] = c1.w;
        }

        const half2 sc_h = half2(half(sc)), bi_h = half2(half(bi));
        simdgroup_float8x8 C[2];
        C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint wv = (i == 0u) ? wq.x : wq.y;
            #pragma clang loop unroll(full)
            for (uint tt = 0u; tt < 4u; ++tt) {
                simdgroup_half8x8 A;
                const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                const half2 hv = is_g32 ? fma(raw - half2(1024.0h), sc_h, bi_h) : raw;
                A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                simdgroup_multiply_accumulate(C[0], A, Bm[0][4u * i + tt], C[0]);
                simdgroup_multiply_accumulate(C[1], A, Bm[1][4u * i + tt], C[1]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            if (is_g32) {
                acc[c][0] += C[c].thread_elements()[0];
                acc[c][1] += C[c].thread_elements()[1];
            } else {
                acc[c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc[c][0]));
                acc[c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc[c][1]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        red[sg][c * 64u + fm * 8u + fn]      = acc[c][0];
        red[sg][c * 64u + fm * 8u + fn + 1u] = acc[c][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < 128u; e += 128u) {
        const uint c_idx = (e >> 6u) & 1u;
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + r;
        if (gm < p.M && gn < N) {
            const uint idx = c_idx * 64u + r * 8u + m;
            Y[ulong(gm) * N + gn] = red[0][idx] + red[1][idx] + red[2][idx] + red[3][idx];
        }
    }
}

// ============================================================================
// 2. LM Head 8-Row Register-MMA + Argmax (replaces kgen_head::head_mma_max)
// ============================================================================
kernel void tfc_head_mma_max(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 3u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint2 wq0[4]; float sc0[4], bi0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = n0 + 8u * t + fm;
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HEAD_ALIGNED16);
            sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
            bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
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
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint2 wq = wq0[t];
            const float sc = sc0[t], bi = is_g32 ? bi0[t] : (bi0[t] - 1024.0f * sc);
            const half2 sc_h = half2(half(sc)), bi_h = half2(half(bi));
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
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
                acc0[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0[t][0]));
                acc0[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc0[t][1]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
        if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            const uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

// LM Head 16-Row Register-MMA + Argmax (M=9..16): reads Q4 weights ONCE for 2x8 row tiles.
kernel void tfc_head_mma16_max(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 3u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0a = fn < p.M, m1a = (fn + 1u) < p.M;
    const bool m0b = (8u + fn) < p.M, m1b = (8u + fn + 1u) < p.M;
    const device half* xr0a = X + ulong(m0a ? fn : 0u) * K;
    const device half* xr1a = X + ulong(m1a ? (fn + 1u) : 0u) * K;
    const device half* xr0b = X + ulong(m0b ? (8u + fn) : 0u) * K;
    const device half* xr1b = X + ulong(m1b ? (8u + fn + 1u) : 0u) * K;
    float acc0[4][2], acc1[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        acc0[t][0] = 0.0f; acc0[t][1] = 0.0f;
        acc1[t][0] = 0.0f; acc1[t][1] = 0.0f;
    }

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint2 wq0[4]; float sc0[4], bi0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = n0 + 8u * t + fm;
            if (n < N) {
                wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HEAD_ALIGNED16);
                sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
                bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
            } else {
                wq0[t] = uint2(0u); sc0[t] = 0.0f; bi0[t] = 0.0f;
            }
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0a ? *(const device half4*)(xr0a + kx)      : half4(0.0h);
        const half4 a1 = m0a ? *(const device half4*)(xr0a + kx + 8u) : half4(0.0h);
        const half4 c0 = m1a ? *(const device half4*)(xr1a + kx)      : half4(0.0h);
        const half4 c1 = m1a ? *(const device half4*)(xr1a + kx + 8u) : half4(0.0h);
        const half4 b0 = m0b ? *(const device half4*)(xr0b + kx)      : half4(0.0h);
        const half4 b1 = m0b ? *(const device half4*)(xr0b + kx + 8u) : half4(0.0h);
        const half4 d0 = m1b ? *(const device half4*)(xr1b + kx)      : half4(0.0h);
        const half4 d1 = m1b ? *(const device half4*)(xr1b + kx + 8u) : half4(0.0h);
        float s0a = 0.0f, s1a = 0.0f, s0b = 0.0f, s1b = 0.0f;
        if (!is_g32) {
            s0a = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            s1a = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0b = (float(b0.x) + float(b0.y)) + (float(b0.z) + float(b0.w))
                + (float(b1.x) + float(b1.y)) + (float(b1.z) + float(b1.w));
            s1b = (float(d0.x) + float(d0.y)) + (float(d0.z) + float(d0.w))
                + (float(d1.x) + float(d1.y)) + (float(d1.z) + float(d1.w));
            s0a += simd_shuffle_xor(s0a, 2);  s1a += simd_shuffle_xor(s1a, 2);
            s0a += simd_shuffle_xor(s0a, 4);  s1a += simd_shuffle_xor(s1a, 4);
            s0a += simd_shuffle_xor(s0a, 16); s1a += simd_shuffle_xor(s1a, 16);
            s0b += simd_shuffle_xor(s0b, 2);  s1b += simd_shuffle_xor(s1b, 2);
            s0b += simd_shuffle_xor(s0b, 4);  s1b += simd_shuffle_xor(s1b, 4);
            s0b += simd_shuffle_xor(s0b, 16); s1b += simd_shuffle_xor(s1b, 16);
        }

        simdgroup_half8x8 Bm0[8], Bm1[8];
        Bm0[0].thread_elements()[0] = a0.x; Bm0[0].thread_elements()[1] = c0.x;
        Bm0[1].thread_elements()[0] = a0.y; Bm0[1].thread_elements()[1] = c0.y;
        Bm0[2].thread_elements()[0] = a0.z; Bm0[2].thread_elements()[1] = c0.z;
        Bm0[3].thread_elements()[0] = a0.w; Bm0[3].thread_elements()[1] = c0.w;
        Bm0[4].thread_elements()[0] = a1.x; Bm0[4].thread_elements()[1] = c1.x;
        Bm0[5].thread_elements()[0] = a1.y; Bm0[5].thread_elements()[1] = c1.y;
        Bm0[6].thread_elements()[0] = a1.z; Bm0[6].thread_elements()[1] = c1.z;
        Bm0[7].thread_elements()[0] = a1.w; Bm0[7].thread_elements()[1] = c1.w;
        Bm1[0].thread_elements()[0] = b0.x; Bm1[0].thread_elements()[1] = d0.x;
        Bm1[1].thread_elements()[0] = b0.y; Bm1[1].thread_elements()[1] = d0.y;
        Bm1[2].thread_elements()[0] = b0.z; Bm1[2].thread_elements()[1] = d0.z;
        Bm1[3].thread_elements()[0] = b0.w; Bm1[3].thread_elements()[1] = d0.w;
        Bm1[4].thread_elements()[0] = b1.x; Bm1[4].thread_elements()[1] = d1.x;
        Bm1[5].thread_elements()[0] = b1.y; Bm1[5].thread_elements()[1] = d1.y;
        Bm1[6].thread_elements()[0] = b1.z; Bm1[6].thread_elements()[1] = d1.z;
        Bm1[7].thread_elements()[0] = b1.w; Bm1[7].thread_elements()[1] = d1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint2 wq = wq0[t];
            const float sc = sc0[t], bi = is_g32 ? bi0[t] : (bi0[t] - 1024.0f * sc);
            const half2 sc_h = half2(half(sc)), bi_h = half2(half(bi));
            simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    const half2 hv = is_g32 ? fma(raw - half2(1024.0h), sc_h, bi_h) : raw;
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C0, A, Bm0[4u * i + tt], C0);
                    simdgroup_multiply_accumulate(C1, A, Bm1[4u * i + tt], C1);
                }
            }
            if (is_g32) {
                acc0[t][0] += C0.thread_elements()[0]; acc0[t][1] += C0.thread_elements()[1];
                acc1[t][0] += C1.thread_elements()[0]; acc1[t][1] += C1.thread_elements()[1];
            } else {
                acc0[t][0] = fma(sc, C0.thread_elements()[0], fma(bi, s0a, acc0[t][0]));
                acc0[t][1] = fma(sc, C0.thread_elements()[1], fma(bi, s1a, acc0[t][1]));
                acc1[t][0] = fma(sc, C1.thread_elements()[0], fma(bi, s0b, acc1[t][0]));
                acc1[t][1] = fma(sc, C1.thread_elements()[1], fma(bi, s1b, acc1[t][1]));
            }
        }
    }

    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            red[sg][t][fm * 8u + fn]      = (h == 0u) ? acc0[t][0] : acc1[t][0];
            red[sg][t][fm * 8u + fn + 1u] = (h == 0u) ? acc0[t][1] : acc1[t][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = h * 8u + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + sg];
            if (p.add_residual == 0u && gn < N) Y[ulong(m) * N + gn] = acc;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (gn < N && tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

// LM Head 32-Row Register-MMA + Argmax (M=17..32, TN=2 -> 16 vocab cols/TG): reads Q4 weights ONCE for 4x8 row tiles.
kernel void tfc_head_mma32_max(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 3u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    const uint ntiles = min(4u, (p.M + 7u) >> 3u);
    threadgroup float red[8][2][65];
    const uint n0 = tgid.x * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    float acc[4][2][2];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h)
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) { acc[h][t][0] = 0.0f; acc[h][t][1] = 0.0f; }

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint2 wq0[2]; float sc0[2], bi0[2];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            const uint n = n0 + 8u * t + fm;
            if (n < N) {
                wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HEAD_ALIGNED16);
                sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
                bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
            } else {
                wq0[t] = uint2(0u); sc0[t] = 0.0f; bi0[t] = 0.0f;
            }
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 4u; ++h) {
            if (h < ntiles) {
                const uint gm0 = h * 8u + fn, gm1 = gm0 + 1u;
                const bool m0ok = gm0 < p.M, m1ok = gm1 < p.M;
                const device half* xr0 = X + ulong(m0ok ? gm0 : 0u) * K + kx;
                const device half* xr1 = X + ulong(m1ok ? gm1 : 0u) * K + kx;
                const half4 a0 = m0ok ? *(const device half4*)(xr0)      : half4(0.0h);
                const half4 a1 = m0ok ? *(const device half4*)(xr0 + 8u) : half4(0.0h);
                const half4 c0 = m1ok ? *(const device half4*)(xr1)      : half4(0.0h);
                const half4 c1 = m1ok ? *(const device half4*)(xr1 + 8u) : half4(0.0h);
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
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < 2u; ++t) {
                    const uint2 wq = wq0[t];
                    const float sc = sc0[t], bi = is_g32 ? bi0[t] : (bi0[t] - 1024.0f * sc);
                    const half2 sc_h = half2(half(sc)), bi_h = half2(half(bi));
                    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint wv = (i == 0u) ? wq.x : wq.y;
                        #pragma clang loop unroll(full)
                        for (uint tt = 0u; tt < 4u; ++tt) {
                            simdgroup_half8x8 A;
                            const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                            const half2 hv = is_g32 ? fma(raw - half2(1024.0h), sc_h, bi_h) : raw;
                            A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                            simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                        }
                    }
                    if (is_g32) {
                        acc[h][t][0] += C.thread_elements()[0];
                        acc[h][t][1] += C.thread_elements()[1];
                    } else {
                        acc[h][t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc[h][t][0]));
                        acc[h][t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc[h][t][1]));
                    }
                }
            }
        }
    }

    for (uint h = 0u; h < ntiles; ++h) {
        if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            red[sg][t][fm * 8u + fn]      = acc[h][t][0];
            red[sg][t][fm * 8u + fn + 1u] = acc[h][t][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = h * 8u + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (lane < 16u && gn < N) {
                float v = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) v += red[k][t][r * 8u + sg];
                if (p.add_residual == 0u) Y[ulong(m) * N + gn] = v;
                if (tfc_is_finite(v)) { best_v = v; best_i = gn; }
            }
            for (ushort off = 8; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

// Slab-major Tile288 LM Head 8-Row Register-MMA + Argmax (M=2..8, KS=8, TN=4 -> 256 threads, N/32 TGs).
kernel void tfc_head_t288_max(
    const device uchar* TILES [[buffer(0)]],
    const device half*  X     [[buffer(1)]],
    device float*       Y     [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint G = K >> 6u;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }

    for (uint g = sg; g < G; g += 8u) {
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
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        const device uchar* gbase = TILES + (ulong(tgid.x) * G + g) * (4ul * 288ul);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const device uchar* tp = gbase + ulong(t) * 288ul;
            const uint2 wq = ((const device uint2*)tp)[lane];
            const ushort2 sb_u = ((const device ushort2*)(tp + 256u))[fm];
            const float sc = tfc_bf16f(sb_u.x), bi = tfc_bf16f(sb_u.y) - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc0[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0[t][0]));
            acc0[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc0[t][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
        if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            const uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

// ============================================================================
// 3. Per-Row Argmax Stage-2 Reducer
// ============================================================================
kernel void tfc_argmax2(
    const device TfcHeadArgmaxOut* parts [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const device TfcHeadArgmaxOut* pr = parts + ulong(tgid.y) * N;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < N; i += tg_size.x) {
        const float v = pr[i].val;
        const uint idx = pr[i].idx;
        if (tfc_is_finite(v) && (v > best_v || (v == best_v && idx < best_i))) { best_v = v; best_i = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = (tg_size.x + 31u) >> 5u;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) out[tgid.y] = best_i;
    }
}

// ============================================================================
// 4. BitScreen Suite (replaces kgen_head::bs_build/quant_x/score/select/rescore)
// ============================================================================
inline float tfc_dot32_q8_f32(uint4 qlo, uint4 qhi, const thread float4* xf) {
    const uint ws[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 8u; ++t) {
        const uint u = ws[t];
        const float4 q = float4(float(u & 0xFFu), float((u >> 8u) & 0xFFu),
                                float((u >> 16u) & 0xFFu), float((u >> 24u) & 0xFFu));
        acc = fma(q, xf[t], acc);
    }
    return (acc.x + acc.y) + (acc.z + acc.w);
}

inline float tfc_dot32_q8_f16(uint4 qlo, uint4 qhi, const thread half4* xv) {
    const uint ws[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 8u; ++t) {
        const uint u = ws[t];
        const float4 q = float4(float(u & 0xFFu), float((u >> 8u) & 0xFFu),
                                float((u >> 16u) & 0xFFu), float((u >> 24u) & 0xFFu));
        acc = fma(q, float4(xv[t]), acc);
    }
    return (acc.x + acc.y) + (acc.z + acc.w);
}

kernel void tfc_bs_build(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    device uint*   W_bits [[buffer(3)]],
    device float2* W_meta [[buffer(4)]],
    constant uint& V [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint D = FC_HEAD_DIM_D, KW = D >> 5u, NSG = (KW + 31u) >> 5u, QW = D >> 3u, QG = is_g32 ? (D >> 5u) : (D >> 6u);
    const uint slot = tgid * 4u + sg;
    if (slot >= V) return;
    const uint R = V >> 11u, s = slot / R, r = slot - s * R, row = r * 2048u + s;
    float abs_sum = 0.0f;
    uint pos_cnt = 0u;
    for (uint k = 0u; k < NSG; ++k) {
        const uint kw = k * 32u + lane;
        if ((KW & 31u) == 0u || kw < KW) {
            const uint g = is_g32 ? kw : (kw >> 1u);
            const uint4 uq = tfc_ld_u32x4(W, ulong(row) * QW + kw * 4u, false);
            const float sc = tfc_bf16f(tfc_ld_u16(S, ulong(row) * QG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B, ulong(row) * QG + g));
            const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            uint mask = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint wv = ws[j];
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 8u; ++tt) {
                    const float val = fma(sc, float((wv >> (4u * tt)) & 0xFu), bi);
                    if (val >= 0.0f) mask |= (1u << (j * 8u + tt));
                    abs_sum += fabs(val);
                }
            }
            W_bits[ulong(slot) * KW + kw] = mask;
            pos_cnt += popcount(mask);
        }
    }
    const float mean_abs = simd_sum(abs_sum) * (1.0f / float(D));
    const int sum_sign = 2 * int(simd_sum(pos_cnt)) - int(D);
    if (lane == 0u) W_meta[slot] = float2(mean_abs, -3.5f * float(sum_sign));
}

kernel void tfc_bs_build_q8(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    device uint*   W_bits [[buffer(3)]],
    device float2* W_meta [[buffer(4)]],
    constant uint& V [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint D = FC_HEAD_DIM_D, KW = D >> 5u, NSG = (KW + 31u) >> 5u, QW = D >> 2u, QG = is_g32 ? (D >> 5u) : (D >> 6u);
    const uint slot = tgid * 4u + sg;
    if (slot >= V) return;
    const uint R = V >> 11u, s = slot / R, r = slot - s * R, row = r * 2048u + s;
    float abs_sum = 0.0f;
    uint pos_cnt = 0u;
    for (uint k = 0u; k < NSG; ++k) {
        const uint kw = k * 32u + lane;
        if ((KW & 31u) == 0u || kw < KW) {
            const uint g = is_g32 ? kw : (kw >> 1u);
            const ulong base_w = ulong(row) * QW + kw * 8u;
            const uint4 qlo = tfc_ld_u32x4(W, base_w, false);
            const uint4 qhi = tfc_ld_u32x4(W, base_w + 4u, false);
            const float sc = tfc_bf16f(tfc_ld_u16(S, ulong(row) * QG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B, ulong(row) * QG + g));
            const uint ws[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
            uint mask = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const uint wv = ws[j];
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    const float val = fma(sc, float((wv >> (8u * tt)) & 0xFFu), bi);
                    if (val >= 0.0f) mask |= (1u << (j * 4u + tt));
                    abs_sum += fabs(val);
                }
            }
            W_bits[ulong(slot) * KW + kw] = mask;
            pos_cnt += popcount(mask);
        }
    }
    const float mean_abs = simd_sum(abs_sum) * (1.0f / float(D));
    const int sum_sign = 2 * int(simd_sum(pos_cnt)) - int(D);
    if (lane == 0u) W_meta[slot] = float2(mean_abs, -3.5f * float(sum_sign));
}

kernel void tfc_bs_quant_x(
    const device half* X [[buffer(0)]],
    device uint*  X_bp [[buffer(1)]],
    device float* X_pc [[buffer(2)]],
    constant uint& B [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (m >= B) return;
    const uint D = FC_HEAD_DIM_D, KW = D >> 5u, NSG = (KW + 31u) >> 5u;
    const bool ok = ((KW & 31u) == 0u) || (tid < KW);
    half4 xv[8] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
    float sq = 0.0f;
    if (ok) {
        const device half4* xp = (const device half4*)(X + ulong(m) * D + tid * 32u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j];
            xv[j] = v;
            const float4 f = float4(v);
            sq = fma(f.x, f.x, fma(f.y, f.y, fma(f.z, f.z, fma(f.w, f.w, sq))));
        }
    }
    threadgroup float smem[32];
    const float sg_sq = simd_sum(sq);
    if (lane == 0u && sg < NSG) smem[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = 0.0f;
    for (uint s = 0u; s < NSG; ++s) tot_sq += smem[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms = sqrt(tot_sq * (1.0f / float(D))) + 1e-6f;
    const float inv_clip = 1.0f / (3.5f * rms);
    uint pc = 0u;
    if (ok) {
        uint bp0 = 0u, bp1 = 0u, bp2 = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float4 f = float4(xv[j]);
            const uint u0 = uint(clamp(rint((f.x * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u1 = uint(clamp(rint((f.y * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u2 = uint(clamp(rint((f.z * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u3 = uint(clamp(rint((f.w * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint sh = j * 4u;
            bp0 |= ((u0 & 1u) << (sh + 0u)) | ((u1 & 1u) << (sh + 1u)) | ((u2 & 1u) << (sh + 2u)) | ((u3 & 1u) << (sh + 3u));
            bp1 |= (((u0 >> 1u) & 1u) << (sh + 0u)) | (((u1 >> 1u) & 1u) << (sh + 1u)) | (((u2 >> 1u) & 1u) << (sh + 2u)) | (((u3 >> 1u) & 1u) << (sh + 3u));
            bp2 |= (((u0 >> 2u) & 1u) << (sh + 0u)) | (((u1 >> 2u) & 1u) << (sh + 1u)) | (((u2 >> 2u) & 1u) << (sh + 2u)) | (((u3 >> 2u) & 1u) << (sh + 3u));
        }
        const ulong base = ulong(m) * (3u * KW);
        X_bp[base + tid] = bp0;
        X_bp[base + KW + tid] = bp1;
        X_bp[base + 2u * KW + tid] = bp2;
        pc = popcount(bp0) + (popcount(bp1) << 1u) + (popcount(bp2) << 2u);
    }
    const float sg_pc = float(simd_sum(pc));
    if (lane == 0u && sg < NSG) smem[sg] = sg_pc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_pc = 0.0f;
        for (uint s = 0u; s < NSG; ++s) tot_pc += smem[s];
        X_pc[m] = tot_pc;
    }
}

// Tier-1 MSL template on <NB, MAX_NSG> fixes array bounds at compile time (zero register spills);
// Tier-2 FC_HEAD_DIM_D lets AIR dead-code-eliminate unused NSG slots and fold KW tail checks.
// For NB >= 2 && KW == 64 (e.g. DFlash P=7, D=2048): keeps X_bp in register uint2s (zero SRAM/barrier),
// uses coalesced 64-bit uint2 loads for W_bits, and distributes top-2 state across lanes 0..NB-1
// (cutting live registers from ~77 -> ~47 and running all NB top-2 updates in parallel).
template <uint NB, uint MAX_NSG>
kernel void tfc_bs_score_impl(
    const device uint*   W_bits [[buffer(0)]],
    const device float2* W_meta [[buffer(1)]],
    const device uint*   X_bp   [[buffer(2)]],
    const device float*  X_pc   [[buffer(3)]],
    device TfcHeadArgmaxOut* top2 [[buffer(4)]],
    constant TfcBitScreenParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint KW = FC_HEAD_DIM_D >> 5u;
    const uint NSG = (KW + 31u) >> 5u;
    const uint s = tgid * 4u + sg;
    if (s >= 2048u) return;

    if (NB >= 2u && KW == 64u) {
        uint2 x0[NB], x1[NB], x2[NB];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            const device uint* xb = X_bp + ulong(b) * 192u;
            x0[b] = *(const device uint2*)(xb + lane * 2u);
            x1[b] = *(const device uint2*)(xb + 64u + lane * 2u);
            x2[b] = *(const device uint2*)(xb + 128u + lane * 2u);
        }
        const float my_xpc = (lane < NB) ? X_pc[lane] : 0.0f;
        float my_v0 = -INFINITY, my_v1 = -INFINITY;
        uint  my_i0 = 0u, my_i1 = 0u;
        const uint slot0 = s * p.R;
        for (uint r = 0u; r < p.R; ++r) {
            const uint slot = slot0 + r;
            const uint2 w2 = *(const device uint2*)(W_bits + ulong(slot) * 64u + lane * 2u);
            const float2 meta = (lane < NB) ? W_meta[slot] : float2(0.0f);
            const uint orig_row = r * 2048u + s;
            uint my_tot = 0u;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < NB; ++b) {
                const uint c0 = popcount(w2.x & x0[b].x) + popcount(w2.y & x0[b].y);
                const uint c1 = popcount(w2.x & x1[b].x) + popcount(w2.y & x1[b].y);
                const uint c2 = popcount(w2.x & x2[b].x) + popcount(w2.y & x2[b].y);
                const uint tot = simd_sum(c0 + (c1 << 1u) + (c2 << 2u));
                if (lane == b) my_tot = tot;
            }
            if (lane < NB) {
                const float sc = (2.0f * float(my_tot) - my_xpc + meta.y) * meta.x;
                if (sc > my_v0) {
                    my_v1 = my_v0; my_i1 = my_i0;
                    my_v0 = sc;    my_i0 = orig_row;
                } else if (sc > my_v1) {
                    my_v1 = sc;    my_i1 = orig_row;
                }
            }
        }
        if (lane < NB) {
            const ulong dst = ulong(lane) * 4096u + ulong(s) * 2u;
            top2[dst + 0u].idx = my_i0; top2[dst + 0u].val = my_v0;
            top2[dst + 1u].idx = my_i1; top2[dst + 1u].val = my_v1;
        }
        return;
    }

    uint x0[NB][MAX_NSG], x1[NB][MAX_NSG], x2[NB][MAX_NSG];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const device uint* xb = X_bp + ulong(b) * (3u * KW);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < MAX_NSG; ++k) {
            if (k < NSG) {
                const uint idx = k * 32u + lane;
                const bool ok = ((KW & 31u) == 0u) || (idx < KW);
                x0[b][k] = ok ? xb[idx] : 0u;
                x1[b][k] = ok ? xb[KW + idx] : 0u;
                x2[b][k] = ok ? xb[2u * KW + idx] : 0u;
            } else {
                x0[b][k] = 0u; x1[b][k] = 0u; x2[b][k] = 0u;
            }
        }
    }

    const float my_xpc = (lane < NB) ? X_pc[lane] : 0.0f;
    float my_v0 = -INFINITY, my_v1 = -INFINITY;
    uint  my_i0 = 0u, my_i1 = 0u;

    const uint slot0 = s * p.R;
    for (uint r = 0u; r < p.R; ++r) {
        const uint slot = slot0 + r;
        const device uint* wp = W_bits + ulong(slot) * KW;
        uint w[MAX_NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < MAX_NSG; ++k) {
            if (k < NSG) {
                const uint idx = k * 32u + lane;
                w[k] = (((KW & 31u) == 0u) || (idx < KW)) ? wp[idx] : 0u;
            } else {
                w[k] = 0u;
            }
        }
        const float2 meta = (lane < NB) ? W_meta[slot] : float2(0.0f);
        const uint orig_row = r * 2048u + s;
        uint my_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            uint c0 = 0u, c1 = 0u, c2 = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < MAX_NSG; ++k) {
                if (k < NSG) {
                    c0 += popcount(w[k] & x0[b][k]);
                    c1 += popcount(w[k] & x1[b][k]);
                    c2 += popcount(w[k] & x2[b][k]);
                }
            }
            const uint tot = simd_sum(c0 + (c1 << 1u) + (c2 << 2u));
            if (lane == b) my_tot = tot;
        }
        if (lane < NB) {
            const float sc = (2.0f * float(my_tot) - my_xpc + meta.y) * meta.x;
            if (sc > my_v0) {
                my_v1 = my_v0; my_i1 = my_i0;
                my_v0 = sc;    my_i0 = orig_row;
            } else if (sc > my_v1) {
                my_v1 = sc;    my_i1 = orig_row;
            }
        }
    }

    if (lane < NB) {
        const ulong dst = ulong(lane) * 4096u + ulong(s) * 2u;
        top2[dst + 0u].idx = my_i0; top2[dst + 0u].val = my_v0;
        top2[dst + 1u].idx = my_i1; top2[dst + 1u].val = my_v1;
    }
}

#define INST_BS_SCORE_NSG(NB, NSG) \
    template [[host_name("tfc_bs_score_p" #NB "_nsg" #NSG)]] \
    kernel void tfc_bs_score_impl<NB##u, NSG##u>( \
        const device uint*, const device float2*, const device uint*, const device float*, \
        device TfcHeadArgmaxOut*, constant TfcBitScreenParams&, uint, uint, uint)

#define INST_BS_SCORE(NB) \
    INST_BS_SCORE_NSG(NB, 2); \
    INST_BS_SCORE_NSG(NB, 4); \
    INST_BS_SCORE_NSG(NB, 8)

INST_BS_SCORE(1);
INST_BS_SCORE(2);
INST_BS_SCORE(3);
INST_BS_SCORE(4);
INST_BS_SCORE(5);
INST_BS_SCORE(6);
INST_BS_SCORE(7);
INST_BS_SCORE(8);

#undef INST_BS_SCORE
#undef INST_BS_SCORE_NSG

kernel void tfc_bs_select(
    const device TfcHeadArgmaxOut* top2 [[buffer(0)]],
    const device uint* extra_ids [[buffer(1)]],
    device uint* cands [[buffer(2)]],
    device uint* cand_cnt [[buffer(3)]],
    constant TfcBitScreenParams& p [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.B) return;
    const device TfcHeadArgmaxOut* tr = top2 + ulong(row) * 4096u;
    device uint* cd_r = cands + ulong(row) * 256u;
    float lv[16];
    uint  li[16];
    float lmax = -INFINITY, lsum = 0.0f;
    uint  lmax_slot = 0u, lcnt = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        const TfcHeadArgmaxOut it = tr[slot_id];
        li[k] = it.idx;
        if (tfc_is_finite(it.val)) {
            lv[k] = it.val;
            if (it.val > lmax || (it.val == lmax && slot_id < lmax_slot)) { lmax = it.val; lmax_slot = slot_id; }
            lsum += it.val;
            lcnt += 1u;
        } else {
            lv[k] = -INFINITY;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(lmax, off);
        const uint  os = simd_shuffle_down(lmax_slot, off);
        if (tfc_is_finite(ov) && (ov > lmax || (ov == lmax && os < lmax_slot))) { lmax = ov; lmax_slot = os; }
    }
    threadgroup float sm_max[8], sm_sum[8];
    threadgroup uint  sm_slot[8], sm_cnt[8];
    const float sg_s = simd_sum(lsum);
    const uint  sg_c = simd_sum(lcnt);
    if (lane == 0u) { sm_max[sg] = lmax; sm_slot[sg] = lmax_slot; sm_sum[sg] = sg_s; sm_cnt[sg] = sg_c; }
    threadgroup atomic_uint hist[64];
    threadgroup atomic_uint out_n;
    if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&out_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_f[5];  // [0]=lo, [1]=hi, [2]=inv, [3]=cut_strict, [4]=cut_edge
    threadgroup uint  s_u[5];  // [0]=best_slot, [1]=gcnt, [2]=need_refine, [3]=refine_above, [4]=refine_top_bin
    if (tid == 0u) {
        float gm = -INFINITY, gs = 0.0f;
        uint bs = 0u, gc = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            const float mv = sm_max[k];
            const uint  ms = sm_slot[k];
            if (tfc_is_finite(mv) && (mv > gm || (mv == gm && ms < bs))) { gm = mv; bs = ms; }
            gs += sm_sum[k];
            gc += sm_cnt[k];
        }
        s_u[1] = gc;
        s_u[0] = bs;
        s_f[1] = gm;
        s_u[2] = 0u;
        s_u[3] = 0u;
        s_u[4] = 0u;
        if (gc > 0u && tfc_is_finite(gm)) {
            cd_r[0] = tr[bs].idx;
            atomic_store_explicit(&out_n, 1u, memory_order_relaxed);
            float lo = gs / float(gc);
            if (!tfc_is_finite(lo) || lo > gm) lo = gm;
            float span = gm - lo;
            if (!tfc_is_finite(span) || span < 1e-3f) span = 1e-3f;
            s_f[0] = lo;
            s_f[2] = 63.0f / span;
        } else {
            s_f[0] = 0.0f;
            s_f[2] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_u[1] == 0u || !tfc_is_finite(s_f[1])) {
        const uint n_ex = min(p.n_extra, 256u);
        if (tid < n_ex) cd_r[tid] = extra_ids[tid];
        if (tid == 0u) cand_cnt[row] = n_ex;
        return;
    }

    const uint  best_slot = s_u[0];
    const float lo = s_f[0], inv = s_f[2];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (tfc_is_finite(v) && v >= lo) {
            const uint b = uint(clamp(int((v - lo) * inv), 0, 63));
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_bs = 256u - min(p.n_extra, 128u);
    const uint target_bs = min(192u, max_bs);
    const uint max_rem = max_bs - 1u;
    const uint target_rem = (target_bs > 1u) ? (target_bs - 1u) : 0u;
    if (tid == 0u) {
        uint above = 0u;
        int chosen = -1;
        uint h_chosen = 0u;
        for (int b = 63; b >= 0; --b) {
            const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (above + h >= target_rem) { chosen = b; h_chosen = h; break; }
            above += h;
        }
        if (chosen >= 0) {
            const float gm = s_f[1];
            const float b_lo = lo + float(chosen) / inv;
            const float b_hi = (chosen == 63) ? gm : min(gm, lo + float(chosen + 1) / inv);
            if (above + h_chosen > max_rem && (b_hi - b_lo) > 1e-6f) {
                s_u[2] = 1u;
                s_u[3] = (chosen == 63) ? 0u : above;
                s_u[4] = (chosen == 63) ? 1u : 0u;
                s_f[0] = b_lo;
                s_f[1] = b_hi;
                s_f[2] = 63.0f / (b_hi - b_lo);
                s_f[3] = b_hi;
                s_f[4] = b_lo;
            } else {
                s_f[3] = (chosen == 63) ? gm : b_hi;
                s_f[4] = b_lo;
            }
        } else {
            s_f[3] = lo;
            s_f[4] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_u[2] != 0u) {
        if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float lo2 = s_f[0], hi2 = s_f[1], inv2 = s_f[2];
        const bool is_top = (s_u[4] != 0u);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint slot_id = k * 256u + tid;
            if (slot_id == best_slot) continue;
            const float v = lv[k];
            if (tfc_is_finite(v) && v >= lo2 && (is_top || v < hi2)) {
                const uint b = uint(clamp(int((v - lo2) * inv2), 0, 63));
                atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint above2 = s_u[3];
            int chosen2 = 0;
            for (int b = 63; b >= 0; --b) {
                const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above2 + h >= target_rem) { chosen2 = b; break; }
                above2 += h;
            }
            s_f[3] = (chosen2 == 63) ? hi2 : min(hi2, lo2 + float(chosen2 + 1) / inv2);
            s_f[4] = lo2 + float(chosen2) / inv2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cut_hi = s_f[3], cut_lo = s_f[4];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (tfc_is_finite(v) && v >= cut_hi) {
            const uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (tfc_is_finite(v) && v >= cut_lo && v < cut_hi) {
            const uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_bs = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_bs);
    const uint n_ex = min(p.n_extra, 256u - n_bs);
    if (tid < n_ex) cd_r[n_bs + tid] = extra_ids[tid];
    if (tid == 0u) cand_cnt[row] = n_bs + n_ex;
}

kernel void tfc_bs_rescore(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half*  X [[buffer(3)]],
    const device uint*  cands    [[buffer(4)]],
    const device uint*  cand_cnt [[buffer(5)]],
    device float*       Y        [[buffer(6)]],
    device TfcHeadArgmaxOut* parts [[buffer(7)]],
    constant TfcHeadQmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint K = FC_HEAD_DIM_K, KW = K >> 3u, KG = is_g32 ? (K >> 5u) : (K >> 6u);
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint o = tgid.x * 4u + sg;
    const uint cnt = cand_cnt[row];
    const device half* xr = X + ulong(row) * K;
    const device uint* cr = cands + ulong(row) * 256u;
    device float* yr = Y + ulong(row) * 256u;
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    if (o < cnt) {
        const uint ro = cr[o];
        float acc = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint k0 = wi << 3u, g = is_g32 ? (wi >> 2u) : (wi >> 3u);
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + k0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j];
                xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            const uint4 uq = tfc_ld_u32x4(W, ulong(ro) * KW + wi, false);
            const float sc = tfc_bf16f(tfc_ld_u16(S, ulong(ro) * KG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B, ulong(ro) * KG + g));
            acc = fma(sc, tfc_dot32_q4_f16(uq, xv), fma(bi, xs, acc));
        }
        const float v = simd_sum(acc);
        if (lane == 0u) {
            yr[o] = v;
            if (tfc_is_finite(v)) { sg_best_v = v; sg_best_i = ro; }
        }
    } else if (lane == 0u) {
        yr[o] = -INFINITY;
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s]; const uint i = si[s];
            if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[ulong(row) * 64u + tgid.x].val = bv;
        parts[ulong(row) * 64u + tgid.x].idx = bi;
    }
}

kernel void tfc_bs_rescore_q8(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half*  X [[buffer(3)]],
    const device uint*  cands    [[buffer(4)]],
    const device uint*  cand_cnt [[buffer(5)]],
    device float*       Y        [[buffer(6)]],
    device TfcHeadArgmaxOut* parts [[buffer(7)]],
    constant TfcHeadQmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const uint K = FC_HEAD_DIM_K, KW = K >> 2u, KG = is_g32 ? (K >> 5u) : (K >> 6u);
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint o = tgid.x * 4u + sg;
    const uint cnt = cand_cnt[row];
    const device half* xr = X + ulong(row) * K;
    const device uint* cr = cands + ulong(row) * 256u;
    device float* yr = Y + ulong(row) * 256u;
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    if (o < cnt) {
        const uint ro = cr[o];
        float acc = 0.0f;
        for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
            const uint wi = k0 >> 2u, g = is_g32 ? (k0 >> 5u) : (k0 >> 6u);
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + k0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j];
                xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            const ulong w_off = ulong(ro) * KW + wi;
            const uint4 qlo = tfc_ld_u32x4(W, w_off, false);
            const uint4 qhi = tfc_ld_u32x4(W, w_off + 4u, false);
            const float sc = tfc_bf16f(tfc_ld_u16(S, ulong(ro) * KG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B, ulong(ro) * KG + g));
            acc = fma(sc, tfc_dot32_q8_f16(qlo, qhi, xv), fma(bi, xs, acc));
        }
        const float v = simd_sum(acc);
        if (lane == 0u) {
            yr[o] = v;
            if (tfc_is_finite(v)) { sg_best_v = v; sg_best_i = ro; }
        }
    } else if (lane == 0u) {
        yr[o] = -INFINITY;
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s]; const uint i = si[s];
            if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[ulong(row) * 64u + tgid.x].val = bv;
        parts[ulong(row) * 64u + tgid.x].idx = bi;
    }
}

// ============================================================================
// 5. DFlash2 BitScreen Exact Top-K (replaces inline df_bs_topk_kernel)
// ============================================================================
inline bool tfc_df_cand_better(float av, uint aid, float bv, uint bid) {
    const bool a_ok = (aid != 0xFFFFFFFFu), b_ok = (bid != 0xFFFFFFFFu);
    if (a_ok != b_ok) return a_ok;
    if (!a_ok) return false;
    return (av > bv) || (av == bv && aid < bid);
}

inline void tfc_df_bitonic_cas(thread float& v, thread uint& id, uint lane, uint stride, bool want_best_at_low) {
    const float pv = simd_shuffle_xor(v, ushort(stride));
    const uint  pid = simd_shuffle_xor(id, ushort(stride));
    const bool is_low = ((lane & stride) == 0u);
    const bool take = (is_low == want_best_at_low) ? tfc_df_cand_better(pv, pid, v, id) : tfc_df_cand_better(v, id, pv, pid);
    if (take) { v = pv; id = pid; }
}

inline void tfc_df_warp_bitonic_sort32(thread float& v, thread uint& id, uint lane, bool descending) {
    tfc_df_bitonic_cas(v, id, lane, 1u, descending ? ((lane & 2u) == 0u) : ((lane & 2u) != 0u));
    const bool dir4 = descending ? ((lane & 4u) == 0u) : ((lane & 4u) != 0u);
    tfc_df_bitonic_cas(v, id, lane, 2u, dir4); tfc_df_bitonic_cas(v, id, lane, 1u, dir4);
    const bool dir8 = descending ? ((lane & 8u) == 0u) : ((lane & 8u) != 0u);
    tfc_df_bitonic_cas(v, id, lane, 4u, dir8); tfc_df_bitonic_cas(v, id, lane, 2u, dir8); tfc_df_bitonic_cas(v, id, lane, 1u, dir8);
    const bool dir16 = descending ? ((lane & 16u) == 0u) : ((lane & 16u) != 0u);
    tfc_df_bitonic_cas(v, id, lane, 8u, dir16); tfc_df_bitonic_cas(v, id, lane, 4u, dir16);
    tfc_df_bitonic_cas(v, id, lane, 2u, dir16); tfc_df_bitonic_cas(v, id, lane, 1u, dir16);
    tfc_df_bitonic_cas(v, id, lane, 16u, descending); tfc_df_bitonic_cas(v, id, lane, 8u, descending);
    tfc_df_bitonic_cas(v, id, lane, 4u, descending); tfc_df_bitonic_cas(v, id, lane, 2u, descending);
    tfc_df_bitonic_cas(v, id, lane, 1u, descending);
}

inline void tfc_df_warp_bitonic_merge32_desc(thread float& v, thread uint& id, uint lane) {
    tfc_df_bitonic_cas(v, id, lane, 16u, true); tfc_df_bitonic_cas(v, id, lane, 8u, true);
    tfc_df_bitonic_cas(v, id, lane, 4u, true);  tfc_df_bitonic_cas(v, id, lane, 2u, true);
    tfc_df_bitonic_cas(v, id, lane, 1u, true);
}

kernel void tfc_df_bs_topk(
    const device float* Y [[buffer(0)]],
    const device uint*  cands [[buffer(1)]],
    const device uint*  cand_cnt [[buffer(2)]],
    device TfcDFlashLogitCand* out_cands [[buffer(3)]],
    constant TfcDFlashBsTopkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint K = min(p.K, 32u);
    const uint cnt = min(cand_cnt[row], 256u);
    float v = -FLT_MAX;
    uint id = 0xFFFFFFFFu;
    if (tid < cnt) {
        const float raw = Y[ulong(row) * 256u + tid];
        if (tfc_is_finite(raw)) {
            v = raw;
            id = cands[ulong(row) * 256u + tid];
        }
    }
    tfc_df_warp_bitonic_sort32(v, id, lane, true);
    threadgroup float sm_v[8][32];
    threadgroup uint  sm_id[8][32];
    if (lane < K) {
        sm_v[sg][lane] = v;
        sm_id[sg][lane] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float run_v = (lane < K) ? sm_v[0][lane] : -FLT_MAX;
        uint  run_id = (lane < K) ? sm_id[0][lane] : 0xFFFFFFFFu;
        const uint rev = 31u - lane;
        for (uint s = 1u; s < 8u; ++s) {
            const float new_v = (rev < K) ? sm_v[s][rev] : -FLT_MAX;
            const uint  new_id = (rev < K) ? sm_id[s][rev] : 0xFFFFFFFFu;
            if (tfc_df_cand_better(new_v, new_id, run_v, run_id)) {
                run_v = new_v;
                run_id = new_id;
            }
            tfc_df_warp_bitonic_merge32_desc(run_v, run_id, lane);
        }
        if (lane < K) {
            out_cands[ulong(row) * K + lane] = TfcDFlashLogitCand{(run_id != 0xFFFFFFFFu) ? run_v : -INFINITY, run_id};
        }
    }
}

// ============================================================================
// 5. Q8_AFFINE (g32 / g64) LM Head GEMV + Argmax (M=1) & 8-Row Register-MMA (M=1..8)
// ============================================================================
template <bool ALIGN2>
kernel void tfc_head_q8_gemv1_argmax_impl(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const bool is_a16 = is_function_constant_defined(FC_HEAD_ALIGNED16) ? FC_HEAD_ALIGNED16 : false;
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 2u, KG = is_g32 ? (K >> 5u) : (K >> 6u);
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
        const uint wi = k0 >> 2u;
        const uint g = is_g32 ? (k0 >> 5u) : (k0 >> 6u);
        float4 xf[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float4 fv = float4(xp[j]);
            xf[j] = fv;
            xs += (fv.x + fv.y) + (fv.z + fv.w);
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = o0 + rr;
            if (o < N) {
                const ulong w_row = ulong(o) * KW;
                const uint4 qlo = is_a16 ? tfc_ld_u32x4(W0, w_row + wi, true)
                                         : (ALIGN2 ? tfc_ld_u32x4_a2(W0, w_row + wi)
                                                   : tfc_ld_u32x4(W0, w_row + wi, false));
                const uint4 qhi = is_a16 ? tfc_ld_u32x4(W0, w_row + wi + 4u, true)
                                         : (ALIGN2 ? tfc_ld_u32x4_a2(W0, w_row + wi + 4u)
                                                   : tfc_ld_u32x4(W0, w_row + wi + 4u, false));
                const float sc = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(S0, ulong(o) * KG + g)
                                                              : tfc_ld_u16(S0, ulong(o) * KG + g));
                const float bi = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(B0, ulong(o) * KG + g)
                                                              : tfc_ld_u16(B0, ulong(o) * KG + g));
                acc0[rr] = fma(sc, tfc_dot32_q8_f32(qlo, qhi, xf), fma(bi, xs, acc0[rr]));
            }
        }
    }
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) {
            const uint o = o0 + rr;
            if (o < N) {
                if (p.add_residual == 0u) Y[o] = v;
                if (tfc_is_finite(v) && (v > sg_best_v || (v == sg_best_v && o < sg_best_i))) {
                    sg_best_v = v;
                    sg_best_i = o;
                }
            }
        }
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s];
            const uint  i = si[s];
            if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[tgid.x].val = bv;
        parts[tgid.x].idx = bi;
    }
}

template [[host_name("tfc_head_q8_gemv1_argmax")]]    kernel void tfc_head_q8_gemv1_argmax_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint, uint);
template [[host_name("tfc_head_q8_gemv1_argmax_a2")]] kernel void tfc_head_q8_gemv1_argmax_impl<true>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint, uint);

template <bool ALIGN2>
kernel void tfc_head_q8_mma_max_impl(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const bool is_a16 = is_function_constant_defined(FC_HEAD_ALIGNED16) ? FC_HEAD_ALIGNED16 : false;
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 2u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;

    simdgroup_float8x8 C[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint4 wq0[4];
        float sc0[4], bi0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            const ulong w_off = ulong(n) * KW + 16u * g + 4u * b;
            wq0[t] = is_a16 ? tfc_ld_u32x4(W0, w_off, true)
                            : (ALIGN2 ? tfc_ld_u32x4_a2(W0, w_off) : tfc_ld_u32x4(W0, w_off, false));
            sc0[t] = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(S0, ulong(n) * KG_S + gs_idx)
                                                  : tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
            bi0[t] = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(B0, ulong(n) * KG_S + gs_idx)
                                                  : tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint4 wq = wq0[t];
            const float2 sc2 = float2(sc0[t]), bi2 = float2(bi0[t]);
            #pragma clang loop unroll(full)
            for (uint tt = 0u; tt < 4u; ++tt) {
                const uint sh = 8u * tt;
                simdgroup_half8x8 A0;
                const half2 hv0 = half2(fma(float2(float((wq.x >> sh) & 0xFFu), float((wq.y >> sh) & 0xFFu)), sc2, bi2));
                A0.thread_elements()[0] = hv0.x; A0.thread_elements()[1] = hv0.y;
                simdgroup_multiply_accumulate(C[t], A0, Bm[tt], C[t]);

                simdgroup_half8x8 A1;
                const half2 hv1 = half2(fma(float2(float((wq.z >> sh) & 0xFFu), float((wq.w >> sh) & 0xFFu)), sc2, bi2));
                A1.thread_elements()[0] = hv1.x; A1.thread_elements()[1] = hv1.y;
                simdgroup_multiply_accumulate(C[t], A1, Bm[4u + tt], C[t]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = C[t].thread_elements()[0];
        red[sg][t][fm * 8u + fn + 1u] = C[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float best_v = -INFINITY;
        uint best_i = 0u;
            if (gn < N) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
                if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
                if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
}

// Q8_AFFINE (g32 / g64) LM Head 16-Row Register-MMA + Argmax (M=9..16):
// Reads Q8 weights ONCE for 2x8 row tiles (C0=rows 0..7, C1=rows 8..15) and reuses 8.1 KiB red SRAM.
template <bool ALIGN2 = false>
kernel void tfc_head_q8_mma16_max_impl(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const bool is_a16 = FC_HEAD_ALIGNED16;
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 2u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint m_base = tgid.y * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0a = (m_base + fn) < p.M, m1a = (m_base + fn + 1u) < p.M;
    const bool m0b = (m_base + 8u + fn) < p.M, m1b = (m_base + 8u + fn + 1u) < p.M;
    const ulong ro0a = ulong(m0a ? (m_base + fn) : 0u) * K;
    const ulong ro1a = ulong(m1a ? (m_base + fn + 1u) : 0u) * K;
    const ulong ro0b = ulong(m0b ? (m_base + 8u + fn) : 0u) * K;
    const ulong ro1b = ulong(m1b ? (m_base + 8u + fn + 1u) : 0u) * K;

    simdgroup_float8x8 C0[4], C1[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        C0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint4 wq0[4];
        half2 sb0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            const ulong w_off = ulong(n) * KW + 16u * g + 4u * b;
            wq0[t] = is_a16 ? tfc_ld_u32x4(W0, w_off, true)
                            : (ALIGN2 ? tfc_ld_u32x4_a2(W0, w_off) : tfc_ld_u32x4(W0, w_off, false));
            const float scf = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(S0, ulong(n) * KG_S + gs_idx)
                                                           : tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
            const float bif = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(B0, ulong(n) * KG_S + gs_idx)
                                                           : tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
            sb0[t] = half2(half(scf), half(bif));
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint kxi = kx + 8u * i;
            const half4 a = m0a ? *(const device half4*)(X + ro0a + kxi) : half4(0.0h);
            const half4 c = m1a ? *(const device half4*)(X + ro1a + kxi) : half4(0.0h);
            const half4 bv = m0b ? *(const device half4*)(X + ro0b + kxi) : half4(0.0h);
            const half4 d = m1b ? *(const device half4*)(X + ro1b + kxi) : half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint w_lo = (i == 0u) ? wq0[t].x : wq0[t].z;
                const uint w_hi = (i == 0u) ? wq0[t].y : wq0[t].w;
                const half sc_h = sb0[t].x, bi_h = sb0[t].y;
                const half4 h0 = fma(half4(as_type<uchar4>(w_lo)), sc_h, bi_h);
                const half4 h1 = fma(half4(as_type<uchar4>(w_hi)), sc_h, bi_h);
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A, B0, B1;
                    A.thread_elements()[0] = h0[tt]; A.thread_elements()[1] = h1[tt];
                    B0.thread_elements()[0] = a[tt]; B0.thread_elements()[1] = c[tt];
                    B1.thread_elements()[0] = bv[tt]; B1.thread_elements()[1] = d[tt];
                    simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                    simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                }
            }
        }
    }

    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            red[sg][t][fm * 8u + fn]      = (h == 0u) ? C0[t].thread_elements()[0] : C1[t].thread_elements()[0];
            red[sg][t][fm * 8u + fn + 1u] = (h == 0u) ? C0[t].thread_elements()[1] : C1[t].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m = m_base + h * 8u + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (gn < N) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + sg];
                if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
                if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

// Q8_AFFINE (g32 / g64) LM Head 32-Row Register-MMA + Argmax (M=17..32, TN=2 -> 16 vocab cols/TG):
// Reads 508 MiB Q8_g32 lm_head ONCE across 4x8 row tiles (same 8-MMA-acc register budget as mma16, 4.16 KiB red SRAM).
template <bool ALIGN2 = false>
kernel void tfc_head_q8_mma32_max_impl(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool is_g32 = is_function_constant_defined(FC_HEAD_GROUP_SIZE) && (FC_HEAD_GROUP_SIZE == 32u);
    const bool is_a16 = FC_HEAD_ALIGNED16;
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 2u, G = K >> 6u, KG_S = is_g32 ? (K >> 5u) : G;
    const uint ntiles = min(4u, (p.M + 7u) >> 3u);
    threadgroup float red[8][2][65];
    const uint n0 = tgid.x * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    simdgroup_float8x8 C[4][2];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h)
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) C[h][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint4 wq0[2];
        float sc0[2], bi0[2];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            const ulong w_off = ulong(n) * KW + 16u * g + 4u * b;
            wq0[t] = is_a16 ? tfc_ld_u32x4(W0, w_off, true)
                            : (ALIGN2 ? tfc_ld_u32x4_a2(W0, w_off) : tfc_ld_u32x4(W0, w_off, false));
            sc0[t] = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(S0, ulong(n) * KG_S + gs_idx)
                                                  : tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx));
            bi0[t] = tfc_bf16f((ALIGN2 || is_a16) ? tfc_ld_u16_a2(B0, ulong(n) * KG_S + gs_idx)
                                                  : tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx));
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint kxi = kx + 8u * i;
            #pragma clang loop unroll(full)
            for (uint tt = 0u; tt < 4u; ++tt) {
                const uint sh = 8u * tt;
                simdgroup_half8x8 A[2];
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < 2u; ++t) {
                    const uint w_lo = (i == 0u) ? wq0[t].x : wq0[t].z;
                    const uint w_hi = (i == 0u) ? wq0[t].y : wq0[t].w;
                    const float2 sc2 = float2(sc0[t]), bi2 = float2(bi0[t]);
                    const half2 hv = half2(fma(float2(float((w_lo >> sh) & 0xFFu), float((w_hi >> sh) & 0xFFu)), sc2, bi2));
                    A[t].thread_elements()[0] = hv.x;
                    A[t].thread_elements()[1] = hv.y;
                }
                #pragma clang loop unroll(full)
                for (uint h = 0u; h < 4u; ++h) {
                    if (h < ntiles) {
                        const uint gm0 = h * 8u + fn, gm1 = gm0 + 1u;
                        const bool m0ok = gm0 < p.M, m1ok = gm1 < p.M;
                        const half a = m0ok ? X[ulong(gm0) * K + kxi + tt] : half(0.0h);
                        const half c = m1ok ? X[ulong(gm1) * K + kxi + tt] : half(0.0h);
                        simdgroup_half8x8 B;
                        B.thread_elements()[0] = a;
                        B.thread_elements()[1] = c;
                        simdgroup_multiply_accumulate(C[h][0], A[0], B, C[h][0]);
                        simdgroup_multiply_accumulate(C[h][1], A[1], B, C[h][1]);
                    }
                }
            }
        }
    }

    for (uint h = 0u; h < ntiles; ++h) {
        if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            red[sg][t][fm * 8u + fn]      = C[h][t].thread_elements()[0];
            red[sg][t][fm * 8u + fn + 1u] = C[h][t].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = h * 8u + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (lane < 16u && gn < N) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + sg];
                if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
                if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            }
            for (ushort off = 8; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

template [[host_name("tfc_head_q8_mma_max")]]      kernel void tfc_head_q8_mma_max_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint3, uint, uint);
template [[host_name("tfc_head_q8_mma_max_a2")]]   kernel void tfc_head_q8_mma_max_impl<true>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint3, uint, uint);
template [[host_name("tfc_head_q8_mma16_max")]]    kernel void tfc_head_q8_mma16_max_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint3, uint, uint);
template [[host_name("tfc_head_q8_mma16_max_a2")]] kernel void tfc_head_q8_mma16_max_impl<true>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint3, uint, uint);
template [[host_name("tfc_head_q8_mma32_max")]]    kernel void tfc_head_q8_mma32_max_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint3, uint, uint);
template [[host_name("tfc_head_q8_mma32_max_a2")]] kernel void tfc_head_q8_mma32_max_impl<true>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device TfcHeadArgmaxOut*, constant TfcHeadQmmParams&, uint3, uint3, uint, uint);

// ============================================================================
// 6. Q6_g32 224B-Superblock LM Head GEMV + Argmax (M=1) & MMA (M=2..16)
// ============================================================================
// Superblock layout per 256 weights = 224 bytes (16B-aligned):
//   bytes   0..127: 8x uint4 lo4 (16B per g32 group g=0..7)
//   bytes 128..191: 8x uint2 hi2 (8B per g32 group, pre-paired for half2)
//   bytes 192..223: 8x half2 (scale, bias)
inline void head_q6_u8h(uint lo, uint hi, thread half4& h0, thread half4& h1) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = as_type<half2>(( lo         & 0x000F000Fu) | ((hi << 4u) & 0x00300030u) | 0x64006400u) - c1024;
    const half2 p1 = as_type<half2>(((lo >> 4u)  & 0x000F000Fu) | ((hi << 2u) & 0x00300030u) | 0x64006400u) - c1024;
    const half2 p2 = as_type<half2>(((lo >> 8u)  & 0x000F000Fu) | ( hi        & 0x00300030u) | 0x64006400u) - c1024;
    const half2 p3 = as_type<half2>(((lo >> 12u) & 0x000F000Fu) | ((hi >> 2u) & 0x00300030u) | 0x64006400u) - c1024;
    h0 = half4(p0.x, p1.x, p2.x, p3.x);
    h1 = half4(p0.y, p1.y, p2.y, p3.y);
}

kernel void tfc_head_q6_gemv1_argmax(
    const device uchar* Q6 [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       Y  [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const ulong row_stride = ulong(K >> 8u) * 224ul;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
        const ulong sb_off = ulong(k0 >> 8u) * 224ul;
        const uint g32 = (k0 >> 5u) & 7u;
        float4 xf[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float4 fv = float4(xp[j]);
            xf[j] = fv;
            xs += (fv.x + fv.y) + (fv.z + fv.w);
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = o0 + rr;
            if (o < N) {
                const device uchar* bp = Q6 + ulong(o) * row_stride + sb_off;
                const uint4 lo4 = *(const device uint4*)(bp + g32 * 16u);
                const uint2 hi2 = *(const device uint2*)(bp + 128u + g32 * 8u);
                const half2 sb  = *(const device half2*)(bp + 192u + g32 * 4u);
                half4 h0, h1, h2, h3, h4, h5, h6, h7;
                head_q6_u8h(lo4.x, hi2.x,        h0, h1);
                head_q6_u8h(lo4.y, hi2.x >> 8u,  h2, h3);
                head_q6_u8h(lo4.z, hi2.y,        h4, h5);
                head_q6_u8h(lo4.w, hi2.y >> 8u,  h6, h7);
                const float d0 = (dot(float4(h0), xf[0]) + dot(float4(h1), xf[1]))
                               + (dot(float4(h2), xf[2]) + dot(float4(h3), xf[3]));
                const float d1 = (dot(float4(h4), xf[4]) + dot(float4(h5), xf[5]))
                               + (dot(float4(h6), xf[6]) + dot(float4(h7), xf[7]));
                acc0[rr] = fma(float(sb.x), d0 + d1, fma(float(sb.y), xs, acc0[rr]));
            }
        }
    }
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) {
            const uint o = o0 + rr;
            if (o < N) {
                if (p.add_residual == 0u) Y[o] = v;
                if (tfc_is_finite(v) && (v > sg_best_v || (v == sg_best_v && o < sg_best_i))) {
                    sg_best_v = v;
                    sg_best_i = o;
                }
            }
        }
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s];
            const uint  i = si[s];
            if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[tgid.x].val = bv;
        parts[tgid.x].idx = bi;
    }
}

kernel void tfc_head_q6_mma_max(
    const device uchar* Q6 [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       Y  [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint G = K >> 6u;
    const ulong row_stride = ulong(K >> 8u) * 224ul;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;

    simdgroup_float8x8 C[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = sg; g < G; g += 8u) {
        const ulong sb_off = ulong(g >> 2u) * 224ul;
        const uint g32 = ((g & 3u) << 1u) + (b >> 1u);
        const uint half_i = b & 1u;
        uint2 lo0[4];
        uint  hi0[4];
        half2 sbs[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            const device uchar* bp = Q6 + ulong(n) * row_stride + sb_off;
            lo0[t] = *(const device uint2*)(bp + g32 * 16u + half_i * 8u);
            hi0[t] = *(const device uint*)(bp + 128u + g32 * 8u + half_i * 4u);
            sbs[t] = *(const device half2*)(bp + 192u + g32 * 4u);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            half4 h0, h1, h2, h3;
            head_q6_u8h(lo0[t].x, hi0[t],       h0, h1);
            head_q6_u8h(lo0[t].y, hi0[t] >> 8u, h2, h3);
            const half sc = sbs[t].x, bi = sbs[t].y;
            h0 = fma(h0, sc, bi); h1 = fma(h1, sc, bi);
            h2 = fma(h2, sc, bi); h3 = fma(h3, sc, bi);
            simdgroup_half8x8 A;
            A.thread_elements()[0] = h0.x; A.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C[t], A, Bm[0], C[t]);
            A.thread_elements()[0] = h0.y; A.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C[t], A, Bm[1], C[t]);
            A.thread_elements()[0] = h0.z; A.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C[t], A, Bm[2], C[t]);
            A.thread_elements()[0] = h0.w; A.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C[t], A, Bm[3], C[t]);
            A.thread_elements()[0] = h2.x; A.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C[t], A, Bm[4], C[t]);
            A.thread_elements()[0] = h2.y; A.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C[t], A, Bm[5], C[t]);
            A.thread_elements()[0] = h2.z; A.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C[t], A, Bm[6], C[t]);
            A.thread_elements()[0] = h2.w; A.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C[t], A, Bm[7], C[t]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = C[t].thread_elements()[0];
        red[sg][t][fm * 8u + fn + 1u] = C[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (gn < N) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
            if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
            if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            const uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

kernel void tfc_head_q6_mma16_max(
    const device uchar* Q6 [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       Y  [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint G = K >> 6u;
    const ulong row_stride = ulong(K >> 8u) * 224ul;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint m_base = tgid.y * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0a = (m_base + fn) < p.M, m1a = (m_base + fn + 1u) < p.M;
    const bool m0b = (m_base + 8u + fn) < p.M, m1b = (m_base + 8u + fn + 1u) < p.M;
    const ulong ro0a = ulong(m0a ? (m_base + fn) : 0u) * K;
    const ulong ro1a = ulong(m1a ? (m_base + fn + 1u) : 0u) * K;
    const ulong ro0b = ulong(m0b ? (m_base + 8u + fn) : 0u) * K;
    const ulong ro1b = ulong(m1b ? (m_base + 8u + fn + 1u) : 0u) * K;

    simdgroup_float8x8 C0[4], C1[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        C0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint g = sg; g < G; g += 8u) {
        const ulong sb_off = ulong(g >> 2u) * 224ul;
        const uint g32 = ((g & 3u) << 1u) + (b >> 1u);
        const uint half_i = b & 1u;
        uint2 lo0[4];
        uint  hi0[4];
        half2 sbs[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            const device uchar* bp = Q6 + ulong(n) * row_stride + sb_off;
            lo0[t] = *(const device uint2*)(bp + g32 * 16u + half_i * 8u);
            hi0[t] = *(const device uint*)(bp + 128u + g32 * 8u + half_i * 4u);
            sbs[t] = *(const device half2*)(bp + 192u + g32 * 4u);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint kxi = kx + 8u * i;
            const half4 a = m0a ? *(const device half4*)(X + ro0a + kxi) : half4(0.0h);
            const half4 c = m1a ? *(const device half4*)(X + ro1a + kxi) : half4(0.0h);
            const half4 bv = m0b ? *(const device half4*)(X + ro0b + kxi) : half4(0.0h);
            const half4 d = m1b ? *(const device half4*)(X + ro1b + kxi) : half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                half4 h0, h1;
                head_q6_u8h((i == 0u) ? lo0[t].x : lo0[t].y, (i == 0u) ? hi0[t] : (hi0[t] >> 8u), h0, h1);
                const half sc = sbs[t].x, bi = sbs[t].y;
                h0 = fma(h0, sc, bi); h1 = fma(h1, sc, bi);
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A, B0, B1;
                    A.thread_elements()[0] = h0[tt]; A.thread_elements()[1] = h1[tt];
                    B0.thread_elements()[0] = a[tt]; B0.thread_elements()[1] = c[tt];
                    B1.thread_elements()[0] = bv[tt]; B1.thread_elements()[1] = d[tt];
                    simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                    simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                }
            }
        }
    }

    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            red[sg][t][fm * 8u + fn]      = (h == 0u) ? C0[t].thread_elements()[0] : C1[t].thread_elements()[0];
            red[sg][t][fm * 8u + fn + 1u] = (h == 0u) ? C0[t].thread_elements()[1] : C1[t].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m = m_base + h * 8u + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (gn < N) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + sg];
                if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
                if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

// ============================================================================
// 7. Q4_g32 160B-Superblock LM Head GEMV + Argmax (M=1) & MMA (M=2..32)
// ============================================================================
// Superblock layout per 256 weights = 160 bytes (16B-aligned, single buffer):
//   bytes   0..127: 8x uint4 lo4 (16B per g32 group g=0..7)
//   bytes 128..159: 8x half2 (scale, bias)
inline void head_q4_u8h(uint lo, thread half4& h0, thread half4& h1) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = as_type<half2>(( lo         & 0x000F000Fu) | 0x64006400u) - c1024;
    const half2 p1 = as_type<half2>(((lo >> 4u)  & 0x000F000Fu) | 0x64006400u) - c1024;
    const half2 p2 = as_type<half2>(((lo >> 8u)  & 0x000F000Fu) | 0x64006400u) - c1024;
    const half2 p3 = as_type<half2>(((lo >> 12u) & 0x000F000Fu) | 0x64006400u) - c1024;
    h0 = half4(p0.x, p1.x, p2.x, p3.x);
    h1 = half4(p0.y, p1.y, p2.y, p3.y);
}

kernel void tfc_head_q4sb_gemv1_argmax(
    const device uchar* Q4 [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       Y  [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const ulong row_stride = ulong(K >> 8u) * 160ul;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
        const ulong sb_off = ulong(k0 >> 8u) * 160ul;
        const uint g32 = (k0 >> 5u) & 7u;
        float4 xf[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float4 fv = float4(xp[j]);
            xf[j] = fv;
            xs += (fv.x + fv.y) + (fv.z + fv.w);
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = o0 + rr;
            if (o < N) {
                const device uchar* bp = Q4 + ulong(o) * row_stride + sb_off;
                const uint4 lo4 = *(const device uint4*)(bp + g32 * 16u);
                const half2 sb  = *(const device half2*)(bp + 128u + g32 * 4u);
                half4 h0, h1, h2, h3, h4, h5, h6, h7;
                head_q4_u8h(lo4.x, h0, h1);
                head_q4_u8h(lo4.y, h2, h3);
                head_q4_u8h(lo4.z, h4, h5);
                head_q4_u8h(lo4.w, h6, h7);
                const float d0 = (dot(float4(h0), xf[0]) + dot(float4(h1), xf[1]))
                               + (dot(float4(h2), xf[2]) + dot(float4(h3), xf[3]));
                const float d1 = (dot(float4(h4), xf[4]) + dot(float4(h5), xf[5]))
                               + (dot(float4(h6), xf[6]) + dot(float4(h7), xf[7]));
                acc0[rr] = fma(float(sb.x), d0 + d1, fma(float(sb.y), xs, acc0[rr]));
            }
        }
    }
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) {
            const uint o = o0 + rr;
            if (o < N) {
                if (p.add_residual == 0u) Y[o] = v;
                if (tfc_is_finite(v) && (v > sg_best_v || (v == sg_best_v && o < sg_best_i))) {
                    sg_best_v = v;
                    sg_best_i = o;
                }
            }
        }
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s];
            const uint  i = si[s];
            if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[tgid.x].val = bv;
        parts[tgid.x].idx = bi;
    }
}

kernel void tfc_head_q4sb_mma_max(
    const device uchar* Q4 [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       Y  [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint G = K >> 6u;
    const ulong row_stride = ulong(K >> 8u) * 160ul;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;

    simdgroup_float8x8 C[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = sg; g < G; g += 8u) {
        const ulong sb_off = ulong(g >> 2u) * 160ul;
        const uint g32 = ((g & 3u) << 1u) + (b >> 1u);
        const uint half_i = b & 1u;
        uint2 lo0[4];
        half2 sbs[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            const device uchar* bp = Q4 + ulong(n) * row_stride + sb_off;
            lo0[t] = *(const device uint2*)(bp + g32 * 16u + half_i * 8u);
            sbs[t] = *(const device half2*)(bp + 128u + g32 * 4u);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            half4 h0, h1, h2, h3;
            head_q4_u8h(lo0[t].x, h0, h1);
            head_q4_u8h(lo0[t].y, h2, h3);
            const half sc = sbs[t].x, bi = sbs[t].y;
            h0 = fma(h0, sc, bi); h1 = fma(h1, sc, bi);
            h2 = fma(h2, sc, bi); h3 = fma(h3, sc, bi);
            simdgroup_half8x8 A;
            A.thread_elements()[0] = h0.x; A.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C[t], A, Bm[0], C[t]);
            A.thread_elements()[0] = h0.y; A.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C[t], A, Bm[1], C[t]);
            A.thread_elements()[0] = h0.z; A.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C[t], A, Bm[2], C[t]);
            A.thread_elements()[0] = h0.w; A.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C[t], A, Bm[3], C[t]);
            A.thread_elements()[0] = h2.x; A.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C[t], A, Bm[4], C[t]);
            A.thread_elements()[0] = h2.y; A.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C[t], A, Bm[5], C[t]);
            A.thread_elements()[0] = h2.z; A.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C[t], A, Bm[6], C[t]);
            A.thread_elements()[0] = h2.w; A.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C[t], A, Bm[7], C[t]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = C[t].thread_elements()[0];
        red[sg][t][fm * 8u + fn + 1u] = C[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (gn < N) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
            if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
            if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            const uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

kernel void tfc_head_q4sb_mma16_max(
    const device uchar* Q4 [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       Y  [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint G = K >> 6u;
    const ulong row_stride = ulong(K >> 8u) * 160ul;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint m_base = tgid.y * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0a = (m_base + fn) < p.M, m1a = (m_base + fn + 1u) < p.M;
    const bool m0b = (m_base + 8u + fn) < p.M, m1b = (m_base + 8u + fn + 1u) < p.M;
    const ulong ro0a = ulong(m0a ? (m_base + fn) : 0u) * K;
    const ulong ro1a = ulong(m1a ? (m_base + fn + 1u) : 0u) * K;
    const ulong ro0b = ulong(m0b ? (m_base + 8u + fn) : 0u) * K;
    const ulong ro1b = ulong(m1b ? (m_base + 8u + fn + 1u) : 0u) * K;

    simdgroup_float8x8 C0[4], C1[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        C0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint g = sg; g < G; g += 8u) {
        const ulong sb_off = ulong(g >> 2u) * 160ul;
        const uint g32 = ((g & 3u) << 1u) + (b >> 1u);
        const uint half_i = b & 1u;
        uint2 lo0[4];
        half2 sbs[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            const device uchar* bp = Q4 + ulong(n) * row_stride + sb_off;
            lo0[t] = *(const device uint2*)(bp + g32 * 16u + half_i * 8u);
            sbs[t] = *(const device half2*)(bp + 128u + g32 * 4u);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint kxi = kx + 8u * i;
            const half4 a  = m0a ? *(const device half4*)(X + ro0a + kxi) : half4(0.0h);
            const half4 c  = m1a ? *(const device half4*)(X + ro1a + kxi) : half4(0.0h);
            const half4 bv = m0b ? *(const device half4*)(X + ro0b + kxi) : half4(0.0h);
            const half4 d  = m1b ? *(const device half4*)(X + ro1b + kxi) : half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                half4 h0, h1;
                head_q4_u8h((i == 0u) ? lo0[t].x : lo0[t].y, h0, h1);
                const half sc = sbs[t].x, bi = sbs[t].y;
                h0 = fma(h0, sc, bi); h1 = fma(h1, sc, bi);
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A, B0, B1;
                    A.thread_elements()[0] = h0[tt]; A.thread_elements()[1] = h1[tt];
                    B0.thread_elements()[0] = a[tt]; B0.thread_elements()[1] = c[tt];
                    B1.thread_elements()[0] = bv[tt]; B1.thread_elements()[1] = d[tt];
                    simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                    simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                }
            }
        }
    }

    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            red[sg][t][fm * 8u + fn]      = (h == 0u) ? C0[t].thread_elements()[0] : C1[t].thread_elements()[0];
            red[sg][t][fm * 8u + fn + 1u] = (h == 0u) ? C0[t].thread_elements()[1] : C1[t].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m_base + h * 8u + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (gn < N) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + sg];
                if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
                if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

// ============================================================================
// 8. Fast Zero-Spill Q4_g32 Raw [W,S,B] MMA (fallback when no superblock tile)
// ============================================================================
kernel void tfc_head_q4_g32_mma16_max(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 3u, G = K >> 6u, KG_S = K >> 5u;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint m_base = tgid.y * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0a = (m_base + fn) < p.M, m1a = (m_base + fn + 1u) < p.M;
    const bool m0b = (m_base + 8u + fn) < p.M, m1b = (m_base + 8u + fn + 1u) < p.M;
    const ulong ro0a = ulong(m0a ? (m_base + fn) : 0u) * K;
    const ulong ro1a = ulong(m1a ? (m_base + fn + 1u) : 0u) * K;
    const ulong ro0b = ulong(m0b ? (m_base + 8u + fn) : 0u) * K;
    const ulong ro1b = ulong(m1b ? (m_base + 8u + fn + 1u) : 0u) * K;

    simdgroup_float8x8 C0[4], C1[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        C0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = (g << 1u) + (b >> 1u);
        uint2 wq0[4];
        half2 sb0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HEAD_ALIGNED16);
            sb0[t] = half2(half(tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx))),
                           half(tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx))));
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint kxi = kx + 8u * i;
            const half4 a  = m0a ? *(const device half4*)(X + ro0a + kxi) : half4(0.0h);
            const half4 c  = m1a ? *(const device half4*)(X + ro1a + kxi) : half4(0.0h);
            const half4 bv = m0b ? *(const device half4*)(X + ro0b + kxi) : half4(0.0h);
            const half4 d  = m1b ? *(const device half4*)(X + ro1b + kxi) : half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint wv = (i == 0u) ? wq0[t].x : wq0[t].y;
                const half2 sc_h = half2(sb0[t].x), bi_h = half2(sb0[t].y);
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    const half2 hv = fma(raw - half2(1024.0h), sc_h, bi_h);
                    simdgroup_half8x8 A, B0, B1;
                    A.thread_elements()[0]  = hv.x;   A.thread_elements()[1]  = hv.y;
                    B0.thread_elements()[0] = a[tt];  B0.thread_elements()[1] = c[tt];
                    B1.thread_elements()[0] = bv[tt]; B1.thread_elements()[1] = d[tt];
                    simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                    simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                }
            }
        }
    }

    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            red[sg][t][fm * 8u + fn]      = (h == 0u) ? C0[t].thread_elements()[0] : C1[t].thread_elements()[0];
            red[sg][t][fm * 8u + fn + 1u] = (h == 0u) ? C0[t].thread_elements()[1] : C1[t].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m_base + h * 8u + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (gn < N) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + sg];
                if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
                if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

// Single-pass 32-Row Q4_g32 LM Head Register-MMA + Argmax (M=17..32):
// N_TILE=16 (t=0..1) x 4 row-tiles (32 rows) = 8 simdgroup_float8x8 -> reads Q4_g32
// weights ONLY ONCE for all 32 rows with zero register spill!
kernel void tfc_head_q4_g32_mma32_max(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 3u, G = K >> 6u, KG_S = K >> 5u;
    threadgroup float red[8][2][65];
    const uint n0 = tgid.x * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    const bool m0a = (0u  + fn) < p.M, m1a = (0u  + fn + 1u) < p.M;
    const bool m0b = (8u  + fn) < p.M, m1b = (8u  + fn + 1u) < p.M;
    const bool m0c = (16u + fn) < p.M, m1c = (16u + fn + 1u) < p.M;
    const bool m0d = (24u + fn) < p.M, m1d = (24u + fn + 1u) < p.M;
    const ulong ro0a = ulong(m0a ? (0u  + fn) : 0u) * K, ro1a = ulong(m1a ? (0u  + fn + 1u) : 0u) * K;
    const ulong ro0b = ulong(m0b ? (8u  + fn) : 0u) * K, ro1b = ulong(m1b ? (8u  + fn + 1u) : 0u) * K;
    const ulong ro0c = ulong(m0c ? (16u + fn) : 0u) * K, ro1c = ulong(m1c ? (16u + fn + 1u) : 0u) * K;
    const ulong ro0d = ulong(m0d ? (24u + fn) : 0u) * K, ro1d = ulong(m1d ? (24u + fn + 1u) : 0u) * K;

    simdgroup_float8x8 C0[2], C1[2], C2[2], C3[2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 2u; ++t) {
        C0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C2[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C3[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint g = sg; g < G; g += 8u) {
        const uint gs_idx = (g << 1u) + (b >> 1u);
        uint2 wq0[2];
        half2 sb0[2];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HEAD_ALIGNED16);
            sb0[t] = half2(half(tfc_bf16f(tfc_ld_u16(S0, ulong(n) * KG_S + gs_idx))),
                           half(tfc_bf16f(tfc_ld_u16(B0, ulong(n) * KG_S + gs_idx))));
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint kxi = kx + 8u * i;
            const half4 a0 = m0a ? *(const device half4*)(X + ro0a + kxi) : half4(0.0h);
            const half4 a1 = m1a ? *(const device half4*)(X + ro1a + kxi) : half4(0.0h);
            const half4 b0 = m0b ? *(const device half4*)(X + ro0b + kxi) : half4(0.0h);
            const half4 b1 = m1b ? *(const device half4*)(X + ro1b + kxi) : half4(0.0h);
            const half4 c0 = m0c ? *(const device half4*)(X + ro0c + kxi) : half4(0.0h);
            const half4 c1 = m1c ? *(const device half4*)(X + ro1c + kxi) : half4(0.0h);
            const half4 d0 = m0d ? *(const device half4*)(X + ro0d + kxi) : half4(0.0h);
            const half4 d1 = m1d ? *(const device half4*)(X + ro1d + kxi) : half4(0.0h);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 2u; ++t) {
                const uint wv = (i == 0u) ? wq0[t].x : wq0[t].y;
                const half2 sc_h = half2(sb0[t].x), bi_h = half2(sb0[t].y);
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    const half2 hv = fma(raw - half2(1024.0h), sc_h, bi_h);
                    simdgroup_half8x8 A, B0, B1, B2, B3;
                    A.thread_elements()[0]  = hv.x;   A.thread_elements()[1]  = hv.y;
                    B0.thread_elements()[0] = a0[tt]; B0.thread_elements()[1] = a1[tt];
                    B1.thread_elements()[0] = b0[tt]; B1.thread_elements()[1] = b1[tt];
                    B2.thread_elements()[0] = c0[tt]; B2.thread_elements()[1] = c1[tt];
                    B3.thread_elements()[0] = d0[tt]; B3.thread_elements()[1] = d1[tt];
                    simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                    simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                    simdgroup_multiply_accumulate(C2[t], A, B2, C2[t]);
                    simdgroup_multiply_accumulate(C3[t], A, B3, C3[t]);
                }
            }
        }
    }

    for (uint h = 0u; h < 4u; ++h) {
        if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            const float v0 = (h == 0u) ? C0[t].thread_elements()[0]
                           : ((h == 1u) ? C1[t].thread_elements()[0]
                           : ((h == 2u) ? C2[t].thread_elements()[0] : C3[t].thread_elements()[0]));
            const float v1 = (h == 0u) ? C0[t].thread_elements()[1]
                           : ((h == 1u) ? C1[t].thread_elements()[1]
                           : ((h == 2u) ? C2[t].thread_elements()[1] : C3[t].thread_elements()[1]));
            red[sg][t][fm * 8u + fn]      = v0;
            red[sg][t][fm * 8u + fn + 1u] = v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = h * 8u + sg;
        if (m < p.M) {
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (lane < 16u) {
                const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
                if (gn < N) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + sg];
                    if (p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
                    if (tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
                }
            }
            for (ushort off = 8; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}
