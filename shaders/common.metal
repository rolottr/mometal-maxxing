#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_math.h"
#include "mometal_abi.h"
#include "mometal_q4.h"
using namespace metal;

// Function constants that specialize the kernels in common.metal (IDs 3..6; 10 = FC_BS_D, 30 = FC_Q4_ALIGNED16).
// IDs 0, 1, 2 and 7 belonged to the generic Q4 GEMM/GEMV kernels, now generated per shape (src/kgen.cpp).
constant bool FC_COMMON_OUT_F16 [[function_constant(3)]]; // false=FP32 output, true=FP16 output
constant bool FC_COMMON_DUAL    [[function_constant(4)]]; // false=single output, true=dual FP32+FP16 output
constant bool FC_COMMON_INDEXED [[function_constant(5)]]; // false=dense rows, true=row_map indexed rows
constant uint FC_BS_NB          [[function_constant(6)]]; // BitScreen batch size: 1, 2, or 3
constant bool FC_HAS_PENALTIES  [[function_constant(38)]]; // mometal_fc.h slot 38: SeenBitset penalty-aware compaction

// Exact 52-bit SplitMix64 draw in [0, 2^52 - 1] for relaxed-math-immune fixed-point CDF sampling.
inline ulong splitmix64_u52(ulong seed) {
    ulong z = seed + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31u);
    return z >> 12u;
}

// Convert normalized probability p in [0, 1] to exact 52-bit unsigned fixed-point weight in [0, 2^52].
inline ulong prob_to_q52(float p) {
    if (!is_finite_f32(p) || p <= 0.0f) return 0ul;
    if (p >= 1.0f) return (1ul << 52u);
    // Split into 24-bit exact float mantissa bits shifted to Q52 via ldexp/integer multiply (no double needed).
    uint bits = as_type<uint>(p);
    int exp2 = int((bits >> 23u) & 0xFFu) - 127;
    if (exp2 < -52) return 0ul;
    ulong mant = ulong((bits & 0x007FFFFFu) | 0x00800000u); // 24-bit significand * 2^(exp2 - 23)
    int sh = exp2 + 29; // (exp2 - 23) + 52
    return (sh >= 0) ? (mant << uint(sh)) : (mant >> uint(-sh));
}

inline uint4 q4_load_u32x4(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    // Four 32-bit loads even when FC_Q4_ALIGNED16 is set: they measured faster for M=1 QMV than one aligned
    // uint4 load.
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    uint w2 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8)));
    uint w3 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12)));
    return uint4(w0, w1, w2, w3);
}

// ============================================================================
// Q4_AFFINE_G64 QMV with FP32 X
// ============================================================================

kernel void qmm_q4_g64_f32(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y;
    if (m0 >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;
    uint tn = min(4u, p.N - o0);

    uint KW = (p.K + 7u) >> 3;
    uint KG = (p.K + 63u) >> 6;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float* xr = X + (ulong)m0 * p.K;

    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        uint k0 = wi << 3;
        uint g  = wi >> 3;

        float4 xv[8];
        float xs = 0.0f;
        const bool full32 = (k0 + 32u <= p.K);
        if (full32 && (p.K & 3u) == 0u) {
            #pragma unroll
            for (uint j = 0; j < 8u; j++) {
                float4 v = *((const device float4*)(xr + k0 + 4u * j));
                xv[j] = v;
                xs += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 8u; j++) {
                uint b = k0 + 4u * j;
                float4 v = float4(
                    (b + 0u < p.K) ? xr[b + 0u] : 0.0f,
                    (b + 1u < p.K) ? xr[b + 1u] : 0.0f,
                    (b + 2u < p.K) ? xr[b + 2u] : 0.0f,
                    (b + 3u < p.K) ? xr[b + 3u] : 0.0f);
                xv[j] = v;
                xs += (v.x + v.y) + (v.z + v.w);
            }
        }

        for (uint rr = 0; rr < tn; rr++) {
            uint o = o0 + rr;
            ulong w_row = (ulong)o * KW;
            uint4 uq = full32 ? q4_load_u32x4(W, w_row + wi)
                              : uint4((wi + 0u < KW) ? q4_load_u32(W, w_row + wi + 0u) : 0u,
                                      (wi + 1u < KW) ? q4_load_u32(W, w_row + wi + 1u) : 0u,
                                      (wi + 2u < KW) ? q4_load_u32(W, w_row + wi + 2u) : 0u,
                                      (wi + 3u < KW) ? q4_load_u32(W, w_row + wi + 3u) : 0u);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)o * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)o * KG + g));
            uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            float d = 0.0f;
            #pragma unroll
            for (uint t = 0; t < 4u; t++) {
                uint u = ws[t];
                float4 a = xv[2u * t];
                float4 c = xv[2u * t + 1u];
                d = fma(float(u & 15u), a.x, d);
                d = fma(float((u >> 4)  & 15u), a.y, d);
                d = fma(float((u >> 8)  & 15u), a.z, d);
                d = fma(float((u >> 12) & 15u), a.w, d);
                d = fma(float((u >> 16) & 15u), c.x, d);
                d = fma(float((u >> 20) & 15u), c.y, d);
                d = fma(float((u >> 24) & 15u), c.z, d);
                d = fma(float((u >> 28) & 15u), c.w, d);
            }
            acc[rr] = fma(sc, d, fma(bi, xs, acc[rr]));
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            ulong idx = (ulong)m0 * p.N + (o0 + rr);
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// FP16-X Q4_AFFINE_G64 GEMV, Split-K and SwiGLU for M = 1..4
//         128-bit weight loads, half4 X loads, and nibble-to-half conversion by bit pattern.
// ============================================================================

inline float q4_dot32_f16x_magic(uint4 uq, const thread half4* xv) {
    // Accumulates sum(q_i * x_i) in FP32: with q up to 15, a product overflows FP16 once |x| > 4367.
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; t++) {
        uint u = ws[t];
        half2 h0 = as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        half2 h1 = as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        half2 h2 = as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        half2 h3 = as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        float4 qlo = float4(h0.x, h1.x, h2.x, h3.x);
        float4 qhi = float4(h0.y, h1.y, h2.y, h3.y);
        acc0 = fma(qlo, float4(xv[2u * t]),      acc0);
        acc1 = fma(qhi, float4(xv[2u * t + 1u]), acc1);
    }
    float4 s = acc0 + acc1;
    return (s.x + s.y) + (s.z + s.w);
}

inline bool q4_is_full32(uint k0, uint K) {
    return (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) || (k0 + 32u <= K);
}

inline float q4_load_x32_f16_tail(const device half* X, uint k0, uint K, thread half4* xv) {
    float xs = 0.0f;
    if ((is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) || (k0 + 32u <= K && (K & 3u) == 0u)) {
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; j++) {
            half4 v = xp[j];
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; j++) {
            uint b = k0 + 4u * j;
            half4 v = half4(
                (b + 0u < K) ? X[b + 0u] : half(0.0h),
                (b + 1u < K) ? X[b + 1u] : half(0.0h),
                (b + 2u < K) ? X[b + 2u] : half(0.0h),
                (b + 3u < K) ? X[b + 3u] : half(0.0h));
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
    }
    return xs;
}

// ============================================================================
// Prefill GEMM on simdgroup_half8x8 (BM=64, BN=64, BK=32, FP32 X)
//     128 threads: 4 simdgroups in a 2x2 layout, each a 32x32 output block of 4x4 matrices.
//     sB[64][36] is row-major and simdgroup_load transposes it.
//     9,216 bytes of threadgroup memory. Results are written from registers.
// ============================================================================

kernel void qmm_q4_g64_tiled(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = (p.K + 7u) >> 3;
    uint KG = (p.K + 63u) >> 6;

    threadgroup half sA[64][36];
    threadgroup half sB[64][36]; // Row-major [n_loc][k_loc]; simdgroup_load transposes it.

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m = (sg >> 1) * 32u;  // 0, 32
    uint sg_n = (sg & 1u) * 32u;  // 0, 32

    uint r_loc  = tid >> 1;       // 0..63
    uint h_idx  = tid & 1u;       // 0 or 1 (2 threads per row, 16 elements each)
    uint c_blk  = h_idx * 16u;    // 0 or 16

    uint gm_ld = m0 + r_loc;
    uint gn_ld = n0 + r_loc;
    bool gm_ok = gm_ld < p.M;
    bool gn_ok = gn_ld < p.N;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);
    const ulong w_row = (ulong)gn_ld * KW;
    const ulong s_row = (ulong)gn_ld * KG;
    const device float*  x_base = X + (ulong)gm_ld * p.K;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint g = k0 >> 6;
        half2 sc_h = half2(0.0h);
        half2 bi_h = half2(0.0h);
        if (gn_ok) {
            sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
            bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row + g))));
        }

        #pragma clang loop unroll(full)
        for (uint hg = 0; hg < 2u; hg++) {
            uint ks = k0 + hg * 32u;
            uint k_cur = ks + c_blk;
            if (gm_ok && k_cur + 16u <= p.K && (p.K & 3u) == 0u) {
                const device float4* xp = (const device float4*)(x_base + k_cur);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; i++) {
                    sa_dst[i] = half4(xp[i]);
                }
            } else if (gm_ok && k_cur < p.K) {
                const device float* xp = x_base + k_cur;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; i++) {
                    uint b0 = k_cur + i * 4u;
                    sa_dst[i] = half4(
                        (b0 + 0u < p.K) ? half(xp[i * 4u + 0u]) : half(0.0h),
                        (b0 + 1u < p.K) ? half(xp[i * 4u + 1u]) : half(0.0h),
                        (b0 + 2u < p.K) ? half(xp[i * 4u + 2u]) : half(0.0h),
                        (b0 + 3u < p.K) ? half(xp[i * 4u + 3u]) : half(0.0h));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; i++) sa_dst[i] = half4(0.0h);
            }

            if (gn_ok && k_cur < p.K) {
                uint wi = (ks >> 3) + h_idx * 2u;
                uint ws[2];
                if (wi + 1u < KW) {
                    uint2 uq = q4_load_u32x2(W, w_row + wi);
                    ws[0] = uq.x; ws[1] = uq.y;
                } else {
                    ws[0] = (wi < KW) ? q4_load_u32(W, w_row + wi) : 0u;
                    ws[1] = 0u;
                }
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half4 v0 = half4(h0.x, h1.x, h2.x, h3.x);
                    half4 v1 = half4(h0.y, h1.y, h2.y, h3.y);
                    if (k_cur + w * 8u + 8u > p.K) {
                        uint kb = k_cur + w * 8u;
                        v0 = half4((kb + 0u < p.K) ? v0.x : half(0.0h), (kb + 1u < p.K) ? v0.y : half(0.0h),
                                   (kb + 2u < p.K) ? v0.z : half(0.0h), (kb + 3u < p.K) ? v0.w : half(0.0h));
                        v1 = half4((kb + 4u < p.K) ? v1.x : half(0.0h), (kb + 5u < p.K) ? v1.y : half(0.0h),
                                   (kb + 6u < p.K) ? v1.z : half(0.0h), (kb + 7u < p.K) ? v1.w : half(0.0h));
                    }
                    sb_dst[w * 2u + 0u] = v0;
                    sb_dst[w * 2u + 1u] = v1;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; i++) sb_dst[i] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint im = 0; im < 4u; im++) simdgroup_load(a[im], &sA[sg_m + 8u * im][kk], 36);
                #pragma clang loop unroll(full)
                for (uint in_ = 0; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[sg_n + 8u * in_][kk], 36, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint im = 0; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++) {
        uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) {
                uint gn0 = n0 + sg_n + 8u * in_ + fn;
                float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < p.N) {
                    device float2* yp = (device float2*)(yr + gn0);
                    *yp = p.add_residual ? (*yp + vv) : vv;
                } else if (gn0 < p.N) {
                    yr[gn0] = p.add_residual ? (yr[gn0] + vv.x) : vv.x;
                }
            }
        }
    }
}
// ============================================================================
// Small-N prefill FP16-X GEMM on simdgroup_half8x8 (BM=32, BN=16, BK=64, 64 threads)
//            Smaller tiles give more threadgroups when N is small: 48 instead of 8 for N=48, M=512.
// ============================================================================

kernel void qmm_q4_g64_smalln_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint KW = (p.K + 7u) >> 3, KG = (p.K + 63u) >> 6;

    threadgroup half sA[32][68];
    threadgroup half sB[16][68];

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 2u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m = sg * 16u;
    uint ar = tid >> 1, ah = tid & 1u;
    uint gm = m0 + ar;
    bool gm_ok = gm < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm : 0u) * p.K;
    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ah * 32u]);

    uint br = tid >> 2, bh = tid & 3u;
    uint gn = n0 + br;
    bool gn_ok = gn < p.N;
    const ulong w_row = (ulong)(gn_ok ? gn : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn : 0u) * KG;
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint k_a = k0 + ah * 32u;
        if (gm_ok && k_a + 32u <= p.K && (p.K & 3u) == 0u) {
            const device half4* xp = (const device half4*)(x_base + k_a);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) sa_dst[i] = xp[i];
        } else if (gm_ok && k_a < p.K) {
            const device half* xp = x_base + k_a;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) {
                uint b0 = k_a + i * 4u;
                sa_dst[i] = half4(
                    (b0 + 0u < p.K) ? xp[i * 4u + 0u] : half(0.0h),
                    (b0 + 1u < p.K) ? xp[i * 4u + 1u] : half(0.0h),
                    (b0 + 2u < p.K) ? xp[i * 4u + 2u] : half(0.0h),
                    (b0 + 3u < p.K) ? xp[i * 4u + 3u] : half(0.0h));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) sa_dst[i] = half4(0.0h);
        }
        uint k_b = k0 + bh * 16u;
        if (gn_ok && k_b < p.K) {
            uint g = k0 >> 6;
            half2 sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
            half2 bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row + g))));
            uint wi = (k0 >> 3) + bh * 2u;
            uint ws[2];
            if (wi + 1u < KW) {
                uint2 uq = q4_load_u32x2(W, w_row + wi);
                ws[0] = uq.x; ws[1] = uq.y;
            } else {
                ws[0] = (wi < KW) ? q4_load_u32(W, w_row + wi) : 0u;
                ws[1] = 0u;
            }
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 2u; w++) {
                uint u = ws[w];
                half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half4 v0 = half4(h0.x, h1.x, h2.x, h3.x);
                half4 v1 = half4(h0.y, h1.y, h2.y, h3.y);
                if (k_b + w * 8u + 8u > p.K) {
                    uint kb = k_b + w * 8u;
                    v0 = half4((kb + 0u < p.K) ? v0.x : half(0.0h), (kb + 1u < p.K) ? v0.y : half(0.0h),
                               (kb + 2u < p.K) ? v0.z : half(0.0h), (kb + 3u < p.K) ? v0.w : half(0.0h));
                    v1 = half4((kb + 4u < p.K) ? v1.x : half(0.0h), (kb + 5u < p.K) ? v1.y : half(0.0h),
                               (kb + 6u < p.K) ? v1.z : half(0.0h), (kb + 7u < p.K) ? v1.w : half(0.0h));
                }
                sb_dst[w * 2u + 0u] = v0;
                sb_dst[w * 2u + 1u] = v1;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; i++) sb_dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m][kk], 68);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 68);
            simdgroup_load(b0, &sB[0][kk], 68, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[8][kk], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; im++) {
        uint om = m0 + sg_m + 8u * im + fm;
        if (om < p.M) {
            device float* yr = Y + (ulong)om * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 2u; in_++) {
                uint on0 = n0 + 8u * in_ + fn;
                float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (on0 + 1u < p.N) {
                    device float2* yp = (device float2*)(yr + on0);
                    *yp = p.add_residual ? (*yp + vv) : vv;
                } else if (on0 < p.N) {
                    yr[on0] = p.add_residual ? (yr[on0] + vv.x) : vv.x;
                }
            }
        }
    }
}

// ============================================================================
// Fused small-N prefill in_proj_a + in_proj_b (BM=16, BN=8)
// ============================================================================

// Held in registers; the host uses it for M > 8. The first ceil_div(N, 8) threadgroups in x compute Ya,
// the rest Yb.
// Grid: (2 * ceil_div(N, 8), ceil_div(M, 16), 1), TG: (128, 1, 1). KS = 4; red[] takes 2,048 bytes.
kernel void qmm_q4_g64_in_proj_ab16_f16x(
    const device uchar*  Wa    [[buffer(0)]],
    const device uchar*  Sa    [[buffer(1)]],
    const device uchar*  Ba    [[buffer(2)]],
    const device uchar*  Wb    [[buffer(3)]],
    const device uchar*  Sb    [[buffer(4)]],
    const device uchar*  Bb    [[buffer(5)]],
    const device half*   X     [[buffer(6)]],
    device float*        Ya    [[buffer(7)]],
    device float*        Yb    [[buffer(8)]],
    constant QmmParams&  p     [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint KS = 4u;
    const uint m0 = tgid.y * 16u;
    if (m0 >= p.M || p.K == 0u) return;
    const uint n_tgs_half = (p.N + 7u) >> 3;
    const bool is_b = (tgid.x >= n_tgs_half);
    const uint n0 = (is_b ? (tgid.x - n_tgs_half) : tgid.x) * 8u;
    if (n0 >= p.N) return;
    const device uchar* W = is_b ? Wb : Wa;
    const device uchar* S = is_b ? Sb : Sa;
    const device uchar* B = is_b ? Bb : Ba;
    device float* Y       = is_b ? Yb : Ya;

    const uint K = p.K, N = p.N, KW = K >> 3, G = K >> 6;
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const uint n = min(n0 + fm, N - 1u);

    float ct[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    bool mok[2][2];
    const device half* xr[2][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c)
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        uint gm = m0 + 8u * c + fn + r;
        mok[c][r] = gm < p.M;
        xr[c][r] = X + (ulong)(mok[c][r] ? gm : 0u) * K;
    }

    for (uint g = sg; g < G; g += KS) {
        uint2 wq = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
        float sc = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
        float bi = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g)) - 1024.0f * sc;
        uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);
            float s0 = (float(a0.x)+float(a0.y))+(float(a0.z)+float(a0.w))+(float(a1.x)+float(a1.y))+(float(a1.z)+float(a1.w));
            float s1 = (float(c0.x)+float(c0.y))+(float(c0.z)+float(c0.w))+(float(c1.x)+float(c1.y))+(float(c1.z)+float(c1.w));
            s0 += simd_shuffle_xor(s0, 2); s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4); s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
            simdgroup_half8x8 Bm[8];
            Bm[0].thread_elements()[0]=a0.x; Bm[0].thread_elements()[1]=c0.x;
            Bm[1].thread_elements()[0]=a0.y; Bm[1].thread_elements()[1]=c0.y;
            Bm[2].thread_elements()[0]=a0.z; Bm[2].thread_elements()[1]=c0.z;
            Bm[3].thread_elements()[0]=a0.w; Bm[3].thread_elements()[1]=c0.w;
            Bm[4].thread_elements()[0]=a1.x; Bm[4].thread_elements()[1]=c1.x;
            Bm[5].thread_elements()[0]=a1.y; Bm[5].thread_elements()[1]=c1.y;
            Bm[6].thread_elements()[0]=a1.z; Bm[6].thread_elements()[1]=c1.z;
            Bm[7].thread_elements()[0]=a1.w; Bm[7].thread_elements()[1]=c1.w;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x; A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[c][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[c][0]));
            ct[c][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[c][1]));
        }
    }
    threadgroup float red[KS][128];
    red[sg][0u + fm * 8u + fn]  = ct[0][0]; red[sg][0u + fm * 8u + fn + 1u]  = ct[0][1];
    red[sg][64u + fm * 8u + fn] = ct[1][0]; red[sg][64u + fm * 8u + fn + 1u] = ct[1][1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint e = lane + 32u * sg;
    uint c_idx = e >> 6, r = (e >> 3) & 7u, m = e & 7u;
    uint gm = m0 + 8u * c_idx + m, gn = n0 + r;
    if (gm < p.M && gn < N) {
        Y[(ulong)gm * N + gn] = red[0][e] + red[1][e] + red[2][e] + red[3][e];
    }
}

kernel void mma_qmm8_sk_reduce(
    const device float*  partY [[buffer(0)]],
    device float*        Y     [[buffer(1)]],
    constant QmmSkParams& p    [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint total = p.M * p.N;
    if (gid >= total) return;
    float s = p.add_residual ? Y[gid] : 0.0f;
    if (p.sk == 8u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; k++) s += partY[(ulong)k * total + gid];
    } else if (p.sk == 4u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; k++) s += partY[(ulong)k * total + gid];
    } else if (p.sk == 2u) {
        s += partY[gid] + partY[(ulong)total + gid];
    } else {
        for (uint k = 0u; k < p.sk; k++) s += partY[(ulong)k * total + gid];
    }
    Y[gid] = s;
}

inline float4 sk_reduce_f32x4(
    const device float4* partY4,
    float4               init_acc,
    ulong                total4,
    ulong                elem4,
    uint                 sk
) {
    float4 acc = init_acc;
    if (sk == 8u) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) acc += partY4[(ulong)s * total4 + elem4];
    } else if (sk == 4u) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) acc += partY4[(ulong)s * total4 + elem4];
    } else if (sk == 2u) {
        acc += partY4[elem4] + partY4[total4 + elem4];
    } else {
        for (uint s = 0u; s < sk; ++s) acc += partY4[(ulong)s * total4 + elem4];
    }
    return acc;
}

// Fused Split-K reduce + residual add + RMSNorm. FC_COMMON_DUAL (4) adds an FP32 output to the FP16 one.
kernel void mma_qmm8_sk_reduce_rmsnorm_f16_unified(
    const device float*       partY   [[buffer(0)]],
    device float*             hid     [[buffer(1)]],
    const device ushort*      norm_w  [[buffer(2)]],
    device half*              out_f16 [[buffer(3)]],
    constant QmmSkNormParams& p       [[buffer(4)]],
    device float*             out_f32 [[buffer(5), function_constant(FC_COMMON_DUAL)]],
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const ulong total = (ulong)p.M * p.N;
    const ulong row_off = (ulong)row * p.N;
    device float* hp  = hid + row_off;
    device half*  y16 = out_f16 + row_off;
    device float* y32 = FC_COMMON_DUAL ? (out_f32 + row_off) : nullptr;

    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    const uint n4 = p.N >> 2;

    if ((p.N & 3u) == 0u && n4 <= tg_size * 2u) {
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* partY4 = (const device float4*)partY;
        device float4* hp4   = (device float4*)hp;
        device half4*  y16_4 = (device half4*)y16;
        device float4* y32_4 = FC_COMMON_DUAL ? (device float4*)y32 : nullptr;

        float4 v0 = float4(0.0f), v1 = float4(0.0f);
        float sq = 0.0f;
        const bool ok0 = tid < n4;
        const uint tid1 = tid + tg_size;
        const bool ok1 = tid1 < n4;

        if (ok0) {
            float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[tid] : float4(0.0f), total4, row_off4 + tid, p.sk);
            hp4[tid] = acc;
            v0 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }
        if (ok1) {
            float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[tid1] : float4(0.0f), total4, row_off4 + tid1, p.sk);
            hp4[tid1] = acc;
            v1 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }

        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        if (ok0) {
            float4 out = v0 * (inv_rms * bf16x4_load_f32(norm_w, tid * 4u));
            if (FC_COMMON_DUAL) y32_4[tid] = out;
            y16_4[tid] = clamp_f16x4(out);
        }
        if (ok1) {
            float4 out = v1 * (inv_rms * bf16x4_load_f32(norm_w, tid1 * 4u));
            if (FC_COMMON_DUAL) y32_4[tid1] = out;
            y16_4[tid1] = clamp_f16x4(out);
        }
    } else if ((p.N & 3u) == 0u && n4 <= tg_size * 5u) {
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* partY4 = (const device float4*)partY;
        device float4* hp4   = (device float4*)hp;
        device half4*  y16_4 = (device half4*)y16;
        device float4* y32_4 = FC_COMMON_DUAL ? (device float4*)y32 : nullptr;

        float4 vals[5] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < n4) {
                float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[idx4] : float4(0.0f), total4, row_off4 + idx4, p.sk);
                hp4[idx4] = acc;
                vals[k] = acc;
                sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < n4) {
                float4 out = vals[k] * (inv_rms * bf16x4_load_f32(norm_w, idx4 * 4u));
                if (FC_COMMON_DUAL) y32_4[idx4] = out;
                y16_4[idx4] = clamp_f16x4(out);
            }
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            float acc = p.add_residual ? hp[idx] : 0.0f;
            for (uint s = 0u; s < p.sk; s++) {
                acc += partY[(ulong)s * total + row_off + idx];
            }
            hp[idx] = acc;
            sq = fma(acc, acc, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            float v = hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]);
            if (FC_COMMON_DUAL) y32[idx] = v;
            y16[idx] = clamp_f16(v);
        }
    }
}

// Pass 1 of the multi-threadgroup Split-K reduce + residual add + RMSNorm: writes the reduced row to hid and one
// partial sum of squares per threadgroup. A row spans several threadgroups (10 for N=5120), not one.
// Grid: (n_tiles, M, 1) with n_tiles = ceil_div(N, tg_size * 4) (ceil_div(N, tg_size) if N % 4 != 0), TG: (128, 1, 1)
// part_sq holds M * n_tiles floats.
kernel void mma_sk_reduce_rmsnorm_mt_p1(
    const device float*       partY   [[buffer(0)]],
    device float*             hid     [[buffer(1)]],
    device float*             part_sq [[buffer(2)]],
    constant QmmSkNormParams& p       [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint2 n_tg                        [[threadgroups_per_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_v                   [[threads_per_threadgroup]]
) {
    const uint tg_size = tg_size_v.x;
    const uint row = tgid.y;
    const uint tile = tgid.x;
    if (row >= p.M) return;

    const ulong total = (ulong)p.M * p.N;
    const ulong row_off = (ulong)row * p.N;
    float sq = 0.0f;

    if ((p.N & 3u) == 0u) {
        const uint n4 = p.N >> 2;
        const uint idx4 = tile * tg_size + tid;
        if (idx4 < n4) {
            const ulong total4 = total >> 2;
            const ulong row_off4 = row_off >> 2;
            const device float4* partY4 = (const device float4*)partY;
            device float4* hp4 = (device float4*)(hid + row_off);
            float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[idx4] : float4(0.0f), total4, row_off4 + idx4, p.sk);
            hp4[idx4] = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, acc.w * acc.w)));
        }
    } else {
        const uint idx = tile * tg_size + tid;
        if (idx < p.N) {
            float acc = p.add_residual ? hid[row_off + idx] : 0.0f;
            for (uint s = 0u; s < p.sk; ++s) acc += partY[(ulong)s * total + row_off + idx];
            hid[row_off + idx] = acc;
            sq = acc * acc;
        }
    }

    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
        if (lane == 0u) part_sq[(ulong)row * n_tg.x + tile] = tot;
    }
}

// Pass 2: sums a row's partial squares and writes the normalized row. Same grid as pass 1.
// FC_COMMON_DUAL (4) adds an FP32 output to the FP16 one.
kernel void mma_sk_reduce_rmsnorm_mt_p2_unified(
    const device float*       hid     [[buffer(0)]],
    const device ushort*      norm_w  [[buffer(1)]],
    const device float*       part_sq [[buffer(2)]],
    device half*              out_f16 [[buffer(3)]],
    constant QmmSkNormParams& p       [[buffer(4)]],
    device float*             out_f32 [[buffer(5), function_constant(FC_COMMON_DUAL)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint2 n_tg                        [[threadgroups_per_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_v                   [[threads_per_threadgroup]]
) {
    const uint tg_size = tg_size_v.x;
    const uint row = tgid.y;
    const uint tile = tgid.x;
    if (row >= p.M) return;

    const device float* sq_row = part_sq + (ulong)row * n_tg.x;
    const uint sg = tid >> 5, lane = tid & 31u;
    threadgroup float s_inv_rms[1];
    if (sg == 0u) {
        float tot = 0.0f;
        for (uint i = lane; i < n_tg.x; i += 32u) tot += sq_row[i];
        tot = simd_sum(tot);
        if (lane == 0u) s_inv_rms[0] = rsqrt(tot / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_inv_rms[0];

    const ulong row_off = (ulong)row * p.N;
    if ((p.N & 3u) == 0u) {
        const uint n4 = p.N >> 2;
        const uint idx4 = tile * tg_size + tid;
        if (idx4 < n4) {
            const float4 v = ((const device float4*)(hid + row_off))[idx4];
            const float4 out = v * (inv_rms * bf16x4_load_f32(norm_w, idx4 * 4u));
            if (FC_COMMON_DUAL) ((device float4*)(out_f32 + row_off))[idx4] = out;
            ((device half4*)(out_f16 + row_off))[idx4] = clamp_f16x4(out);
        }
    } else {
        const uint idx = tile * tg_size + tid;
        if (idx < p.N) {
            float v = hid[row_off + idx] * inv_rms * bf16_to_f32(norm_w[idx]);
            if (FC_COMMON_DUAL) out_f32[row_off + idx] = v;
            out_f16[row_off + idx] = clamp_f16(v);
        }
    }
}

// Fused in_proj_a + in_proj_b for M = 1..8. One dispatch covers both projections, which read the same X.
// Grid: (2 * ceil_div(N, 8), 1, 1), TG: (128, 1, 1).
kernel void mma_qmm8_in_proj_ab_f16x(
    const device uchar*  Wa [[buffer(0)]], const device uchar*  Sa [[buffer(1)]], const device uchar*  Ba [[buffer(2)]],
    const device uchar*  Wb [[buffer(3)]], const device uchar*  Sb [[buffer(4)]], const device uchar*  Bb [[buffer(5)]],
    const device half*   X  [[buffer(6)]],
    device float*        Ya [[buffer(7)]],
    device float*        Yb [[buffer(8)]],
    constant QmmParams&  p  [[buffer(9)]],
    uint  tgid              [[threadgroup_position_in_grid]],
    uint  lane              [[thread_index_in_simdgroup]],
    uint  sg                [[simdgroup_index_in_threadgroup]]
) {
    // The first ceil_div(N, 8) threadgroups compute Ya and the rest Yb, 8 rows each. One K split per simdgroup.
    constexpr uint KS = 4u;
    const uint n_tgs_half = (p.N + 7u) >> 3;
    const bool is_b = (tgid >= n_tgs_half);
    const uint n0 = (is_b ? (tgid - n_tgs_half) : tgid) * 8u;
    if (n0 >= p.N) return;

    const device uchar*  W = is_b ? Wb : Wa;
    const device uchar*  S = is_b ? Sb : Sa;
    const device uchar*  B = is_b ? Bb : Ba;
    device float*        Y = is_b ? Yb : Ya;

    const uint K = p.K, N = p.N, KW = K >> 3, G = K >> 6;
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float c0_acc = 0.0f, c1_acc = 0.0f;
    const uint gm0 = fn, gm1 = fn + 1u;
    const bool m0ok = gm0 < p.M, m1ok = gm1 < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? gm0 : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? gm1 : 0u) * K;
    const uint n = min(n0 + fm, N - 1u);

    for (uint g = sg; g < G; g += KS) {
        uint2 wq = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
        float sc = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
        float bi = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g)) - 1024.0f * sc;

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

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

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2u; i++) {
            uint wv = (i == 0u) ? wq.x : wq.y;
            #pragma clang loop unroll(full)
            for (uint tt = 0; tt < 4u; tt++) {
                simdgroup_half8x8 A;
                half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                A.thread_elements()[0] = h.x; A.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
            }
        }
        c0_acc = fma(sc, C.thread_elements()[0], fma(bi, s0, c0_acc));
        c1_acc = fma(sc, C.thread_elements()[1], fma(bi, s1, c1_acc));
    }

    threadgroup float red[KS][64];
    red[sg][fm * 8u + fn]      = c0_acc;
    red[sg][fm * 8u + fn + 1u] = c1_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e = lane + 32u * sg;
    if (e < 64u) {
        uint r = e >> 3, m = e & 7u;
        uint gn = n0 + r;
        if (m < p.M && gn < N) {
            float acc = red[0][r * 8u + m] + red[1][r * 8u + m] + red[2][r * 8u + m] + red[3][r * 8u + m];
            Y[(ulong)m * N + gn] = acc;
        }
    }
}

// ============================================================================
// Small-batch Q4_AFFINE_G64 GEMM on simdgroup_half8x8 with threadgroup tiles (BM=8, BN=32, BK=128)
// ============================================================================

kernel void qmm_q4_g64_m8(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 8u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = (p.K + 7u) >> 3;
    uint KG = (p.K + 63u) >> 6;

    threadgroup half  sA[8][132];
    threadgroup half  sB[128][36];
    threadgroup float sOut[8][32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_loc = tid >> 2;          // 0..31 (n_loc)
    uint lane4 = tid & 3u;          // 0..3
    uint c_blk = lane4 * 32u;       // 0, 32, 64, 96 (32 nibbles = 16 bytes per thread, 64 bytes per row)
    uint ab    = tid >> 4;          // 0..7 (m_loc)
    uint ak    = (tid & 15u) * 8u;  // 0, 8, ..., 120 (8 floats per thread)

    for (uint k0 = 0; k0 < p.K; k0 += 128u) {
        uint gm = m0 + ab;
        if (gm < p.M) {
            const device float* xp = X + (ulong)gm * p.K + k0 + ak;
            if (k0 + ak + 8u <= p.K && (p.K & 3u) == 0u) {
                float4 v0 = *((const device float4*)(xp + 0u));
                float4 v1 = *((const device float4*)(xp + 4u));
                sA[ab][ak + 0u] = half(v0.x); sA[ab][ak + 1u] = half(v0.y);
                sA[ab][ak + 2u] = half(v0.z); sA[ab][ak + 3u] = half(v0.w);
                sA[ab][ak + 4u] = half(v1.x); sA[ab][ak + 5u] = half(v1.y);
                sA[ab][ak + 6u] = half(v1.z); sA[ab][ak + 7u] = half(v1.w);
            } else {
                #pragma unroll
                for (uint i = 0; i < 8u; i++) sA[ab][ak + i] = (k0 + ak + i < p.K) ? half(xp[i]) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sA[ab][ak + i] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N && (k0 + c_blk) < p.K) {
            uint wi = (k0 >> 3) + lane4 * 4u;
            uint g  = (k0 + c_blk) >> 6;
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)gn * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)gn * KG + g));
            if (k0 + c_blk + 32u <= p.K) {
                uint4 u = q4_load_u32x4(W, (ulong)gn * KW + wi);
                uint words[4] = {u.x, u.y, u.z, u.w};
                #pragma unroll
                for (uint w = 0; w < 4u; w++) {
                    uint q = words[w];
                    uint cb = c_blk + w * 8u;
                    sB[cb + 0u][r_loc] = half(fma(float(q & 15u), sc, bi));
                    sB[cb + 1u][r_loc] = half(fma(float((q >> 4)  & 15u), sc, bi));
                    sB[cb + 2u][r_loc] = half(fma(float((q >> 8)  & 15u), sc, bi));
                    sB[cb + 3u][r_loc] = half(fma(float((q >> 12) & 15u), sc, bi));
                    sB[cb + 4u][r_loc] = half(fma(float((q >> 16) & 15u), sc, bi));
                    sB[cb + 5u][r_loc] = half(fma(float((q >> 20) & 15u), sc, bi));
                    sB[cb + 6u][r_loc] = half(fma(float((q >> 24) & 15u), sc, bi));
                    sB[cb + 7u][r_loc] = half(fma(float((q >> 28) & 15u), sc, bi));
                }
            } else {
                #pragma unroll
                for (uint w = 0; w < 4u; w++) {
                    uint cb = c_blk + w * 8u;
                    if (wi + w < KW && k0 + cb < p.K) {
                        uint q = q4_load_u32(W, (ulong)gn * KW + wi + w);
                        #pragma unroll
                        for (uint j = 0; j < 8u; j++) {
                            sB[cb + j][r_loc] = (k0 + cb + j < p.K)
                                ? half(fma(float((q >> (j * 4u)) & 15u), sc, bi))
                                : half(0.0h);
                        }
                    } else {
                        #pragma unroll
                        for (uint j = 0; j < 8u; j++) sB[cb + j][r_loc] = half(0.0h);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 32u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 128u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 132);
            simdgroup_load(b, &sB[kk][sg * 8u], 36);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[0][sg * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + ab;
    uint out_c = (tid & 15u) * 2u;
    if (gm < p.M) {
        uint gn0 = n0 + out_c;
        if (gn0 < p.N) {
            ulong idx = (ulong)gm * p.N + gn0;
            float v = sOut[ab][out_c];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
        if (gn0 + 1u < p.N) {
            ulong idx = (ulong)gm * p.N + gn0 + 1u;
            float v = sOut[ab][out_c + 1u];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// Q8_AFFINE_G64 QMV and tiled prefill GEMM
// ============================================================================

kernel void qmm_q8_g64_f32(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y;
    if (m0 >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;
    uint tn = min(4u, p.N - o0);

    uint KW = (p.K + 3u) >> 2;
    uint KG = (p.K + 63u) >> 6;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float* xr = X + (ulong)m0 * p.K;

    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        uint k0 = wi << 2;
        uint g  = wi >> 4;

        if (k0 + 16u <= p.K && (p.K & 3u) == 0u) {
            float4 x0 = *((const device float4*)(xr + k0));
            float4 x1 = *((const device float4*)(xr + k0 + 4u));
            float4 x2 = *((const device float4*)(xr + k0 + 8u));
            float4 x3 = *((const device float4*)(xr + k0 + 12u));
            float xs = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                     + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));

            for (uint rr = 0; rr < tn; rr++) {
                uint o = o0 + rr;
                const device uint* wp = W + (ulong)o * KW + wi;
                uint u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3];
                float sc = bf16_to_f32(S[(ulong)o * KG + g]);
                float bi = bf16_to_f32(B[(ulong)o * KG + g]);
                float d = 0.0f;
                d = fma(float(u0 & 255u), x0.x, d);        d = fma(float((u0 >> 8)  & 255u), x0.y, d);
                d = fma(float((u0 >> 16) & 255u), x0.z, d); d = fma(float((u0 >> 24) & 255u), x0.w, d);
                d = fma(float(u1 & 255u), x1.x, d);        d = fma(float((u1 >> 8)  & 255u), x1.y, d);
                d = fma(float((u1 >> 16) & 255u), x1.z, d); d = fma(float((u1 >> 24) & 255u), x1.w, d);
                d = fma(float(u2 & 255u), x2.x, d);        d = fma(float((u2 >> 8)  & 255u), x2.y, d);
                d = fma(float((u2 >> 16) & 255u), x2.z, d); d = fma(float((u2 >> 24) & 255u), x2.w, d);
                d = fma(float(u3 & 255u), x3.x, d);        d = fma(float((u3 >> 8)  & 255u), x3.y, d);
                d = fma(float((u3 >> 16) & 255u), x3.z, d); d = fma(float((u3 >> 24) & 255u), x3.w, d);
                acc[rr] = fma(sc, d, fma(bi, xs, acc[rr]));
            }
        } else {
            uint rem = (k0 < p.K) ? min(16u, p.K - k0) : 0u;
            float xv[16];
            float xs = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16u; i++) {
                float v = (i < rem) ? xr[k0 + i] : 0.0f;
                xv[i] = v;
                xs += v;
            }
            for (uint rr = 0; rr < tn; rr++) {
                uint o = o0 + rr;
                const device uint* wp = W + (ulong)o * KW + wi;
                uint u0 = (wi + 0u < KW) ? wp[0] : 0u;
                uint u1 = (wi + 1u < KW) ? wp[1] : 0u;
                uint u2 = (wi + 2u < KW) ? wp[2] : 0u;
                uint u3 = (wi + 3u < KW) ? wp[3] : 0u;
                float sc = bf16_to_f32(S[(ulong)o * KG + g]);
                float bi = bf16_to_f32(B[(ulong)o * KG + g]);
                float d = 0.0f;
                d = fma(float(u0 & 255u), xv[0], d);         d = fma(float((u0 >> 8)  & 255u), xv[1], d);
                d = fma(float((u0 >> 16) & 255u), xv[2], d); d = fma(float((u0 >> 24) & 255u), xv[3], d);
                d = fma(float(u1 & 255u), xv[4], d);         d = fma(float((u1 >> 8)  & 255u), xv[5], d);
                d = fma(float((u1 >> 16) & 255u), xv[6], d); d = fma(float((u1 >> 24) & 255u), xv[7], d);
                d = fma(float(u2 & 255u), xv[8], d);         d = fma(float((u2 >> 8)  & 255u), xv[9], d);
                d = fma(float((u2 >> 16) & 255u), xv[10], d); d = fma(float((u2 >> 24) & 255u), xv[11], d);
                d = fma(float(u3 & 255u), xv[12], d);         d = fma(float((u3 >> 8)  & 255u), xv[13], d);
                d = fma(float((u3 >> 16) & 255u), xv[14], d); d = fma(float((u3 >> 24) & 255u), xv[15], d);
                acc[rr] = fma(sc, d, fma(bi, xs, acc[rr]));
            }
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            ulong idx = (ulong)m0 * p.N + (o0 + rr);
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

kernel void qmm_q8_g64_tiled(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = (p.K + 3u) >> 2;
    uint KG = (p.K + 63u) >> 6;

    threadgroup half sA[32][36];
    threadgroup half sB[32][36];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    uint r_loc = tid >> 2;
    uint c_blk = (tid & 3u) * 8u;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint gm = m0 + r_loc;
        if (gm < p.M && k0 + c_blk < p.K) {
            const device float* xp = X + (ulong)gm * p.K + k0 + c_blk;
            if (k0 + c_blk + 8u <= p.K) {
                #pragma unroll
                for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = half(xp[i]);
            } else {
                #pragma unroll
                for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = (k0 + c_blk + i < p.K) ? half(xp[i]) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N && k0 + c_blk < p.K) {
            uint wi = (k0 >> 2) + (tid & 3u) * 2u;
            uint g  = k0 >> 6;
            const device uint* wp = W + (ulong)gn * KW + wi;
            float sc = bf16_to_f32(S[(ulong)gn * KG + g]);
            float bi = bf16_to_f32(B[(ulong)gn * KG + g]);
            if (k0 + c_blk + 8u <= p.K) {
                uint u0 = wp[0], u1 = wp[1];
                sB[c_blk + 0u][r_loc] = half(fma(float(u0 & 255u), sc, bi));
                sB[c_blk + 1u][r_loc] = half(fma(float((u0 >> 8)  & 255u), sc, bi));
                sB[c_blk + 2u][r_loc] = half(fma(float((u0 >> 16) & 255u), sc, bi));
                sB[c_blk + 3u][r_loc] = half(fma(float((u0 >> 24) & 255u), sc, bi));
                sB[c_blk + 4u][r_loc] = half(fma(float(u1 & 255u), sc, bi));
                sB[c_blk + 5u][r_loc] = half(fma(float((u1 >> 8)  & 255u), sc, bi));
                sB[c_blk + 6u][r_loc] = half(fma(float((u1 >> 16) & 255u), sc, bi));
                sB[c_blk + 7u][r_loc] = half(fma(float((u1 >> 24) & 255u), sc, bi));
            } else {
                uint u0 = (wi + 0u < KW) ? wp[0] : 0u;
                uint u1 = (wi + 1u < KW) ? wp[1] : 0u;
                sB[c_blk + 0u][r_loc] = (k0 + c_blk + 0u < p.K) ? half(fma(float(u0 & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 1u][r_loc] = (k0 + c_blk + 1u < p.K) ? half(fma(float((u0 >> 8)  & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 2u][r_loc] = (k0 + c_blk + 2u < p.K) ? half(fma(float((u0 >> 16) & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 3u][r_loc] = (k0 + c_blk + 3u < p.K) ? half(fma(float((u0 >> 24) & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 4u][r_loc] = (k0 + c_blk + 4u < p.K) ? half(fma(float(u1 & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 5u][r_loc] = (k0 + c_blk + 5u < p.K) ? half(fma(float((u1 >> 8)  & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 6u][r_loc] = (k0 + c_blk + 6u < p.K) ? half(fma(float((u1 >> 16) & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 7u][r_loc] = (k0 + c_blk + 7u < p.K) ? half(fma(float((u1 >> 24) & 255u), sc, bi)) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &sB[kk][sg_n + 0u], 36);
            simdgroup_load(b1, &sB[kk][sg_n + 8u], 36);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[32][32];
    simdgroup_store(acc[0][0], &sOut[sg_m + 0u][sg_n + 0u], 32);
    simdgroup_store(acc[0][1], &sOut[sg_m + 0u][sg_n + 8u], 32);
    simdgroup_store(acc[1][0], &sOut[sg_m + 8u][sg_n + 0u], 32);
    simdgroup_store(acc[1][1], &sOut[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + r_loc;
    if (gm < p.M) {
        for (uint i = 0; i < 8u; i++) {
            uint gn = n0 + c_blk + i;
            if (gn < p.N) {
                ulong idx = (ulong)gm * p.N + gn;
                float v = sOut[r_loc][c_blk + i];
                Y[idx] = p.add_residual ? (Y[idx] + v) : v;
            }
        }
    }
}

// ============================================================================
// Small-batch Q8_AFFINE_G64 GEMM on simdgroup_half8x8
// ============================================================================

// BM=8, BN=32, BK=64. Each thread loads 16 weight bytes, so 4 threads cover 64 bytes of a row, with one
// scale and bias load per group.
kernel void qmm_q8_g64_m8(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 8u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = (p.K + 3u) >> 2;
    uint KG = (p.K + 63u) >> 6;

    threadgroup half  sA[8][68];
    threadgroup half  sB[64][36];
    threadgroup float sOut[8][32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_loc = tid >> 2;
    uint lane4 = tid & 3u;
    uint c_blk = lane4 * 16u;      // 0, 16, 32, 48 (16 bytes per thread, 64 bytes per row)
    uint ab    = tid >> 4;
    uint ak    = (tid & 15u) * 4u; // 0..60 (4 floats per thread)

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint gm = m0 + ab;
        if (gm < p.M && k0 + ak < p.K) {
            const device float* xp = X + (ulong)gm * p.K + k0 + ak;
            if (k0 + ak + 4u <= p.K && (p.K & 3u) == 0u) {
                float4 v = *((const device float4*)xp);
                sA[ab][ak + 0u] = half(v.x); sA[ab][ak + 1u] = half(v.y);
                sA[ab][ak + 2u] = half(v.z); sA[ab][ak + 3u] = half(v.w);
            } else {
                #pragma unroll
                for (uint i = 0; i < 4u; i++) sA[ab][ak + i] = (k0 + ak + i < p.K) ? half(xp[i]) : half(0.0h);
            }
        } else {
            sA[ab][ak + 0u] = half(0.0h); sA[ab][ak + 1u] = half(0.0h);
            sA[ab][ak + 2u] = half(0.0h); sA[ab][ak + 3u] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N && k0 + c_blk < p.K) {
            uint wi = (k0 >> 2) + lane4 * 4u;
            uint g  = k0 >> 6;
            // Safetensors buffers are 4-byte aligned but not always 16-byte aligned, so load uint, not uint4.
            const device uint* wp = W + (ulong)gn * KW + wi;
            float sc = bf16_to_f32(S[(ulong)gn * KG + g]);
            float bi = bf16_to_f32(B[(ulong)gn * KG + g]);
            if (k0 + c_blk + 16u <= p.K) {
                uint ux = wp[0], uy = wp[1], uz = wp[2], uw = wp[3];
                sB[c_blk + 0u][r_loc]  = half(fma(float(ux & 255u), sc, bi));
                sB[c_blk + 1u][r_loc]  = half(fma(float((ux >> 8)  & 255u), sc, bi));
                sB[c_blk + 2u][r_loc]  = half(fma(float((ux >> 16) & 255u), sc, bi));
                sB[c_blk + 3u][r_loc]  = half(fma(float((ux >> 24) & 255u), sc, bi));
                sB[c_blk + 4u][r_loc]  = half(fma(float(uy & 255u), sc, bi));
                sB[c_blk + 5u][r_loc]  = half(fma(float((uy >> 8)  & 255u), sc, bi));
                sB[c_blk + 6u][r_loc]  = half(fma(float((uy >> 16) & 255u), sc, bi));
                sB[c_blk + 7u][r_loc]  = half(fma(float((uy >> 24) & 255u), sc, bi));
                sB[c_blk + 8u][r_loc]  = half(fma(float(uz & 255u), sc, bi));
                sB[c_blk + 9u][r_loc]  = half(fma(float((uz >> 8)  & 255u), sc, bi));
                sB[c_blk + 10u][r_loc] = half(fma(float((uz >> 16) & 255u), sc, bi));
                sB[c_blk + 11u][r_loc] = half(fma(float((uz >> 24) & 255u), sc, bi));
                sB[c_blk + 12u][r_loc] = half(fma(float(uw & 255u), sc, bi));
                sB[c_blk + 13u][r_loc] = half(fma(float((uw >> 8)  & 255u), sc, bi));
                sB[c_blk + 14u][r_loc] = half(fma(float((uw >> 16) & 255u), sc, bi));
                sB[c_blk + 15u][r_loc] = half(fma(float((uw >> 24) & 255u), sc, bi));
            } else {
                #pragma unroll
                for (uint w = 0; w < 4u; w++) {
                    uint cb = c_blk + w * 4u;
                    if (wi + w < KW && k0 + cb < p.K) {
                        uint q = wp[w];
                        #pragma unroll
                        for (uint b = 0; b < 4u; b++) {
                            sB[cb + b][r_loc] = (k0 + cb + b < p.K)
                                ? half(fma(float((q >> (b * 8u)) & 255u), sc, bi))
                                : half(0.0h);
                        }
                    } else {
                        #pragma unroll
                        for (uint b = 0; b < 4u; b++) sB[cb + b][r_loc] = half(0.0h);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 16u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 68);
            simdgroup_load(b, &sB[kk][sg * 8u], 36);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[0][sg * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + ab;
    uint out_c = (tid & 15u) * 2u;
    if (gm < p.M) {
        uint gn0 = n0 + out_c;
        if (gn0 < p.N) {
            ulong idx = (ulong)gm * p.N + gn0;
            float v = sOut[ab][out_c];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
        if (gn0 + 1u < p.N) {
            ulong idx = (ulong)gm * p.N + gn0 + 1u;
            float v = sOut[ab][out_c + 1u];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// Embedding lookup
// ============================================================================

kernel void embed_q4_g64_f32(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device int*    ids   [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant EmbedParams& p    [[buffer(5)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.D || row >= p.M) return;

    uint tok = uint(ids[row]);
    uint v_lim = (p.V > 0u && p.V < 0x10000000u) ? p.V : 0x10000000u;
    if (tok >= v_lim) tok = 0u;
    uint KW = p.D >> 3;
    uint KG = p.D >> 6;
    uint w_idx = col >> 3;
    uint nib_shift = (col & 7u) * 4u;
    uint g_idx = col >> 6;

    uint word = q4_load_u32(W, (ulong)tok * KW + w_idx);
    float q = float((word >> nib_shift) & 15u);
    float sc = bf16_to_f32(q4_load_u16(S, (ulong)tok * KG + g_idx));
    float bi = bf16_to_f32(q4_load_u16(B, (ulong)tok * KG + g_idx));
    out[(ulong)row * p.D + col] = fma(q, sc, bi);
}

// ============================================================================
// RMSNorm, SwiGLU, Copy
// ============================================================================

// RMSNorm with BF16 weights. FC_COMMON_OUT_F16 (3) selects FP16 output; FC_COMMON_DUAL (4) writes
// FP32 to Y_raw and FP16 to Y_f16.
kernel void rmsnorm_f32_bf16w_unified(
    const device float*  X     [[buffer(0)]],
    const device ushort* W     [[buffer(1)]],
    device uchar*        Y_raw [[buffer(2)]], // FP32 (when !OUT_F16 || DUAL) or FP16 (when OUT_F16 && !DUAL)
    constant NormParams& p     [[buffer(3)]],
    device half*         Y_f16 [[buffer(4), function_constant(FC_COMMON_DUAL)]],
    uint  row                  [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_position_in_threadgroup]],
    uint  tg_size              [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const ulong row_off = (ulong)row * p.D;
    const device float* xr = X + row_off;

    threadgroup float shared_sums[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    const uint d4 = p.D >> 2;

    if ((p.D & 3u) == 0u && d4 <= tg_size * 5u) {
        const device float4* x4 = (const device float4*)xr;
        float4 vals[5] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < d4) {
                float4 v = x4[idx4];
                vals[k] = v;
                sum_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq))));
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float total = simd_sum((lane < nsg) ? shared_sums[lane] : 0.0f);
            if (lane == 0u) shared_sums[0] = rsqrt(total / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_sums[0];

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < d4) {
                float4 out = vals[k] * (inv_rms * bf16x4_load_f32(W, idx4 * 4u));
                if (FC_COMMON_DUAL) {
                    ((device float4*)((device float*)Y_raw + row_off))[idx4] = out;
                    ((device half4*)(Y_f16 + row_off))[idx4] = clamp_f16x4(out);
                } else if (FC_COMMON_OUT_F16) {
                    ((device half4*)((device half*)Y_raw + row_off))[idx4] = clamp_f16x4(out);
                } else {
                    ((device float4*)((device float*)Y_raw + row_off))[idx4] = out;
                }
            }
        }
    } else {
        float sum_sq = 0.0f;
        for (uint i = tid; i < p.D; i += tg_size) {
            float v = xr[i];
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float total = simd_sum((lane < nsg) ? shared_sums[lane] : 0.0f);
            if (lane == 0u) shared_sums[0] = rsqrt(total / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_sums[0];
        for (uint i = tid; i < p.D; i += tg_size) {
            float out = xr[i] * inv_rms * bf16_to_f32(W[i]);
            if (FC_COMMON_DUAL) {
                ((device float*)Y_raw)[row_off + i] = out;
                Y_f16[row_off + i] = clamp_f16(out);
            } else if (FC_COMMON_OUT_F16) {
                ((device half*)Y_raw)[row_off + i] = clamp_f16(out);
            } else {
                ((device float*)Y_raw)[row_off + i] = out;
            }
        }
    }
}

// Elementwise SwiGLU. FC_COMMON_OUT_F16 (3) selects FP16 output.
kernel void swiglu_f32_unified(
    const device float* gate    [[buffer(0)]],
    const device float* up      [[buffer(1)]],
    device uchar*       out_raw [[buffer(2)]],
    constant uint&      N       [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    float v = silu_f32(gate[gid]) * up[gid];
    if (FC_COMMON_OUT_F16) {
        ((device half*)out_raw)[gid] = clamp_f16(v);
    } else {
        ((device float*)out_raw)[gid] = v;
    }
}

kernel void vec_copy_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] = src[gid];
}

// ============================================================================
// Two-stage GPU argmax over logits
// ============================================================================

kernel void argmax_stage1(
    const device float* logits [[buffer(0)]],
    device ArgmaxOut*   parts  [[buffer(1)]],
    constant uint&      V      [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint2 tg_size              [[threads_per_threadgroup]],
    uint2 n_tg                 [[threadgroups_per_grid]]
) {
    uint row = tgid.y;
    const device float* lr = logits + (ulong)row * V;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint stride = tg_size.x * n_tg.x;
    for (uint i = tgid.x * tg_size.x + tid; i < V; i += stride) {
        float v = lr[i];
        if (is_finite_f32(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = (tg_size.x + 31u) >> 5;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            uint slot = row * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

kernel void argmax_stage2(
    const device ArgmaxOut* parts [[buffer(0)]],
    device uint*            out   [[buffer(1)]],
    constant uint&          N     [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint2 tg_size                 [[threads_per_threadgroup]]
) {
    uint row = tgid.y;
    const device ArgmaxOut* pr = parts + (ulong)row * N;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < N; i += tg_size.x) {
        float v = pr[i].val;
        uint  idx = pr[i].idx;
        if (is_finite_f32(v) && (v > best_v || (v == best_v && idx < best_i))) { best_v = v; best_i = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = (tg_size.x + 31u) >> 5;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) out[row] = best_i;
    }
}

// ============================================================================
// Tiled Q4 LM head fused with a per-tile argmax (BM=64, BN=64)
//     One pass writes an ArgmaxOut per row and 64-column tile, and no logits.
//     Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_lmhead_max_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device ArgmaxOut*    parts [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    uint linear_id       = tgid.y * n_tg.x + tgid.x;
    uint tiles_per_strip = n_tg.x * GROUP_M;
    uint strip_id        = linear_id / tiles_per_strip;
    uint first_m         = strip_id * GROUP_M;
    uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    uint rem             = linear_id - strip_id * tiles_per_strip;
    uint n_tile          = rem / cur_gm;
    uint m_tile          = first_m + (rem - n_tile * cur_gm);

    uint m0 = m_tile * 64u;
    uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    uint KW = (p.K + 7u) >> 3;
    uint KG = (p.K + 63u) >> 6;

    // 16,384 bytes of threadgroup memory. The argmax epilogue reuses sA[0].
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0u; in_ < 4u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m  = (sg >> 1) * 32u;
    uint sg_n  = (sg & 1u) * 32u;
    uint r_loc = tid >> 1;
    uint h_idx = tid & 1u;
    uint c_blk = h_idx * 16u;

    uint gm_ld = m0 + r_loc;
    uint gn_ld = n0 + r_loc;
    bool gm_ok = gm_ld < p.M;
    bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    half2 sc_h = half2(0.0h);
    half2 bi_h = half2(0.0h);
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
        if (gm_ok && c_blk < p.K) {
            if (c_blk + 16u <= p.K && (p.K & 3u) == 0u) {
                const device half4* xp = (const device half4*)(x_base + c_blk);
                sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 16u; i++) {
                    sA[0][r_loc][c_blk + i] = (c_blk + i < p.K) ? x_base[c_blk + i] : half(0.0h);
                }
            }
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }
        if (gn_ok) {
            sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row))));
            bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row))));
            if (c_blk < p.K) {
                uint wi = h_idx * 2u;
                uint ws[2] = {0u, 0u};
                if (wi + 1u < KW) {
                    uint2 uq = q4_load_u32x2(W, w_row + wi);
                    ws[0] = uq.x; ws[1] = uq.y;
                } else {
                    ws[0] = (wi < KW) ? q4_load_u32(W, w_row + wi) : 0u;
                }
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
                if (c_blk + 16u > p.K) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; i++) {
                        if (c_blk + i >= p.K) sB[0][r_loc][c_blk + i] = half(0.0h);
                    }
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        } else {
            sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint k1 = k0 + 32u + c_blk;
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok && k1 < p.K) {
            if (k1 + 16u <= p.K && (p.K & 3u) == 0u) {
                const device half4* xp = (const device half4*)(x_base + k1);
                px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
            } else {
                half tv[16];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 16u; i++) tv[i] = (k1 + i < p.K) ? x_base[k1 + i] : half(0.0h);
                px0 = half4(tv[0],  tv[1],  tv[2],  tv[3]);
                px1 = half4(tv[4],  tv[5],  tv[6],  tv[7]);
                px2 = half4(tv[8],  tv[9],  tv[10], tv[11]);
                px3 = half4(tv[12], tv[13], tv[14], tv[15]);
            }
        }
        uint2 puq = uint2(0u);
        if (gn_ok && k1 < p.K) {
            uint wi1 = (k0 >> 3) + 4u + h_idx * 2u;
            if (wi1 + 1u < KW) puq = q4_load_u32x2(W, w_row + wi1);
            else if (wi1 < KW) puq.x = q4_load_u32(W, w_row + wi1);
        }

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[1][r_loc][c_blk]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            if (gn_ok && k1 < p.K) {
                uint ws[2] = {puq.x, puq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
                if (k1 + 16u > p.K) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; i++) {
                        if (k1 + i >= p.K) sB[1][r_loc][c_blk + i] = half(0.0h);
                    }
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < p.K;
        const uint kn = k_nxt + c_blk;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok && kn < p.K) {
                if (kn + 16u <= p.K && (p.K & 3u) == 0u) {
                    const device half4* xp = (const device half4*)(x_base + kn);
                    nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
                } else {
                    half tv[16];
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; i++) tv[i] = (kn + i < p.K) ? x_base[kn + i] : half(0.0h);
                    nx0 = half4(tv[0],  tv[1],  tv[2],  tv[3]);
                    nx1 = half4(tv[4],  tv[5],  tv[6],  tv[7]);
                    nx2 = half4(tv[8],  tv[9],  tv[10], tv[11]);
                    nx3 = half4(tv[12], tv[13], tv[14], tv[15]);
                }
            }
            if (gn_ok) {
                uint g_nxt = k_nxt >> 6;
                ns_raw = q4_load_u16(S, s_row + g_nxt);
                nb_raw = q4_load_u16(B, s_row + g_nxt);
                if (kn < p.K) {
                    uint win = (k_nxt >> 3) + h_idx * 2u;
                    if (win + 1u < KW) nuq = q4_load_u32x2(W, w_row + win);
                    else if (win < KW) nuq.x = q4_load_u32(W, w_row + win);
                }
            }
        }

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            if (gn_ok) {
                sc_h = half2(half(bf16_to_f32(ns_raw)));
                bi_h = half2(half(bf16_to_f32(nb_raw)));
                if (kn < p.K) {
                    uint ws[2] = {nuq.x, nuq.y};
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w < 2u; w++) {
                        uint u = ws[w];
                        half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                        sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                    }
                    if (kn + 16u > p.K) {
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 16u; i++) {
                            if (kn + i >= p.K) sB[0][r_loc][c_blk + i] = half(0.0h);
                        }
                    }
                } else {
                    sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Row argmax over the tile's 64 columns. s_red reuses 1,024 bytes of sA[0], which the GEMM no longer needs.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ArgmaxOut* s_red = (threadgroup ArgmaxOut*)(&sA[0][0][0]);
    const uint qid    = lane >> 2;
    const uint fm     = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn     = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_col = sg & 1u;

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++) {
        float bv = -INFINITY;
        uint  bi = 0u;
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; in_++) {
            uint gn0 = n0 + sg_n + 8u * in_ + fn;
            float v0 = acc[im][in_].thread_elements()[0];
            float v1 = acc[im][in_].thread_elements()[1];
            if (gn0 < p.N && is_finite_f32(v0) && (v0 > bv || (v0 == bv && gn0 < bi))) { bv = v0; bi = gn0; }
            if (gn0 + 1u < p.N && is_finite_f32(v1) && (v1 > bv || (v1 == bv && (gn0 + 1u) < bi))) { bv = v1; bi = gn0 + 1u; }
        }
        // Reduce over the 4 lanes that share row fm. They differ in lane bits 0 and 3, which select fn = 0, 2, 4, 6.
        float ov = simd_shuffle_xor(bv, 1);
        uint  oi = simd_shuffle_xor(bi, 1);
        if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        ov = simd_shuffle_xor(bv, 8);
        oi = simd_shuffle_xor(bi, 8);
        if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        if (fn == 0u) {
            s_red[(sg_m + 8u * im + fm) * 2u + sg_col] = ArgmaxOut{bi, bv};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint gm = m0 + tid;
        if (gm < p.M) {
            ArgmaxOut a = s_red[tid * 2u + 0u];
            ArgmaxOut b = s_red[tid * 2u + 1u];
            bool a_fin = is_finite_f32(a.val);
            bool b_fin = is_finite_f32(b.val);
            ArgmaxOut best = (b_fin && (!a_fin || b.val > a.val || (b.val == a.val && b.idx < a.idx))) ? b : a;
            parts[(ulong)gm * n_tg.x + n_tile] = best;
        }
    }
}

// ============================================================================
// Fused LM head (FP16 X, M = 2..8) with a per-threadgroup row maximum
//     In the epilogue simdgroup sg is row m (0..7) and lane is the column (0..31), so five
//     simd_shuffle_down steps give each row's (best_v, best_i) with no further threadgroup
//     memory or barrier. This takes the place of argmax_stage1.
// ============================================================================

// FC_COMMON_INDEXED (5) selects weight rows through row_map instead of dense rows.
kernel void mma_qmm8_lmhead_max_f16x_unified(
    const device uchar*  W       [[buffer(0)]],
    const device uchar*  S       [[buffer(1)]],
    const device uchar*  B       [[buffer(2)]],
    const device half*   X       [[buffer(3)]],
    device float*        Y       [[buffer(4)]],
    device ArgmaxOut*    parts   [[buffer(5)]],
    constant QmmParams&  p       [[buffer(6)]], // p.add_residual != 0 skips the Y logits write (dense rows only)
    const device uint*   row_map [[buffer(7), function_constant(FC_COMMON_INDEXED)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint2 n_tg                   [[threadgroups_per_grid]],
    uint  lane                   [[thread_index_in_simdgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    if (n0 >= N) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; t++) {
        uint cl = min(n0 + 8u * t + fm, N - 1u);
        orig_n[t] = FC_COMMON_INDEXED ? row_map[cl] : cl;
    }

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; t++) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K;

    for (uint g = sg; g < G; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; t++) {
            uint n = orig_n[t];
            wqs[t] = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
            scs[t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
            bis[t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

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

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; t++) {
            uint2 wq = wqs[t];
            float sc = scs[t];
            float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; i++) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; tt++) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    threadgroup float red[KS][TN][65];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; t++) {
        red[sg][t][fm * 8u + fn]      = ct[t][0];
        red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint m = sg;
    if (m < p.M) {
        uint t  = lane >> 3;
        uint r  = lane & 7u;
        uint gn = n0 + lane;
        float best_v = -INFINITY;
        uint  best_i = 0u;
        if (gn < N) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; k++) acc += red[k][t][r * 8u + m];
            if (FC_COMMON_INDEXED || p.add_residual == 0u) {
                Y[(ulong)m * N + gn] = acc;
            }
            if (is_finite_f32(acc)) {
                best_v = acc;
                best_i = FC_COMMON_INDEXED ? row_map[gn] : gn;
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

// M=1 FP16-X LM head with a per-threadgroup maximum. FC_COMMON_INDEXED (5) selects weight rows through row_map.
kernel void qmv_q4_g64_f16x_max_unified(
    const device uchar*  W       [[buffer(0)]],
    const device uchar*  S       [[buffer(1)]],
    const device uchar*  B       [[buffer(2)]],
    const device half*   X       [[buffer(3)]],
    device float*        Y       [[buffer(4)]],
    device ArgmaxOut*    parts   [[buffer(5)]],
    constant QmmParams&  p       [[buffer(6)]],
    const device uint*   row_map [[buffer(7), function_constant(FC_COMMON_INDEXED)]],
    uint  tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]]
) {
    uint o0 = (tgid * 4u + sg) * 2u;
    uint KW = (p.K + 7u) >> 3;
    uint KG = (p.K + 63u) >> 6;
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;

    if (o0 < p.N) {
        uint tn = min(2u, p.N - o0);
        uint orig[2];
        orig[0] = FC_COMMON_INDEXED ? row_map[o0] : o0;
        orig[1] = FC_COMMON_INDEXED ? row_map[min(o0 + 1u, p.N - 1u)] : min(o0 + 1u, p.N - 1u);

        float acc[2] = {0.0f, 0.0f};
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            uint k0 = wi << 3;
            uint g  = wi >> 3;
            half4 xv[8];
            float xs = q4_load_x32_f16_tail(X, k0, p.K, xv);
            const bool full32 = q4_is_full32(k0, p.K);
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; rr++) {
                if (FC_COMMON_INDEXED || rr < tn) {
                    uint ro = orig[rr];
                    ulong w_row = (ulong)ro * KW;
                    uint4 uq = full32 ? q4_load_u32x4(W, w_row + wi) : q4_load_u32x4_tail(W, w_row, wi, KW);
                    float sc = bf16_to_f32(q4_load_u16(S, (ulong)ro * KG + g));
                    float bi = bf16_to_f32(q4_load_u16(B, (ulong)ro * KG + g));
                    acc[rr] = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, acc[rr]));
                }
            }
        }
        for (uint rr = 0u; rr < tn; rr++) {
            float v = simd_sum(acc[rr]);
            if (lane == 0u) {
                uint o = o0 + rr;
                if (FC_COMMON_INDEXED || p.add_residual == 0u) Y[o] = v;
                uint oid = orig[rr];
                if (is_finite_f32(v) && (v > sg_best_v || (v == sg_best_v && oid < sg_best_i))) { sg_best_v = v; sg_best_i = oid; }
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
            float v = sv[s];
            uint  i = si[s];
            if (is_finite_f32(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[tgid].val = bv;
        parts[tgid].idx = bi;
    }
}

// ============================================================================
// GPU logit threshold compaction and sampled MTP drafting
// ============================================================================

// Stage 2 for sampled verify: reduces the argmax_stage1 partials to row_max[row] and zeroes cand_cnt[row].
kernel void logit_max_stage2(
    const device ArgmaxOut* parts     [[buffer(0)]],
    device float*           row_max   [[buffer(1)]],
    device uint*            cand_cnt  [[buffer(2)]],
    constant VerifyCompactParams& p   [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size                     [[threads_per_threadgroup]]
) {
    uint row = tgid.y;
    const device ArgmaxOut* pr = parts + (ulong)row * p.n_parts;
    float best_v = -INFINITY;
    for (uint i = tid; i < p.n_parts; i += tg_size.x) {
        float v = pr[i].val;
        if (is_finite_f32(v) && v > best_v) best_v = v;
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        if (is_finite_f32(ov) && ov > best_v) best_v = ov;
    }
    threadgroup float s_v[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size.x + 31u) >> 5;
    if (lane == 0u) s_v[sg] = best_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < nsg) ? s_v[lane] : -INFINITY;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(m, off);
            if (is_finite_f32(ov) && ov > m) m = ov;
        }
        if (lane == 0u) {
            row_max[row] = m;
            cand_cnt[row] = 0u;
        }
    }
}

// Compacts all logits in [cut, row_max] into cands[row, max_cands]. cut allows for repeat_penalty lowering the maximum.
// Each threadgroup gathers up to LOCAL_CAP candidates locally and reserves their slots with one atomic add.
kernel void logit_compact_scan(
    const device float*        logits   [[buffer(0)]],
    const device float*        row_max  [[buffer(1)]],
    device LogitCand*          cands    [[buffer(2)]],
    device atomic_uint*        cand_cnt [[buffer(3)]],
    constant VerifyCompactParams& p     [[buffer(4)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 tg_size                       [[threads_per_threadgroup]],
    uint2 n_tg                          [[threadgroups_per_grid]]
) {
    constexpr uint LOCAL_CAP = 256u;
    threadgroup LogitCand   s_cands[LOCAL_CAP];
    threadgroup atomic_uint s_cnt;
    threadgroup uint        s_base[1];

    if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.y;
    const float rm = row_max[row];
    const float rp = p.repeat_penalty;
    float cut;
    if (rp > 1.0f) {
        cut = ((rm > 0.0f) ? (rm / rp) : (rm * rp)) - p.margin;
    } else if (rp > 0.0f && rp < 1.0f) {
        const float t = rm - p.margin;
        cut = (t > 0.0f) ? (t * rp) : (t / rp);
    } else {
        cut = rm - p.margin;
    }

    const device float* lr = logits + (ulong)row * p.V;
    device LogitCand* cr = cands + (ulong)row * p.max_cands;
    const uint stride = tg_size.x * n_tg.x;
    if (is_finite_f32(rm)) {
        for (uint i = tgid.x * tg_size.x + tid; i < p.V; i += stride) {
            float v = lr[i];
            if (is_finite_f32(v) && v >= cut) {
                uint local_slot = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                if (local_slot < LOCAL_CAP) {
                    s_cands[local_slot].val = v;
                    s_cands[local_slot].id  = i;
                } else {
                    uint slot = atomic_fetch_add_explicit(&cand_cnt[row], 1u, memory_order_relaxed);
                    if (slot < p.max_cands) {
                        cr[slot].val = v;
                        cr[slot].id  = i;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), LOCAL_CAP);
    if (n > 0u) {
        if (tid == 0u) {
            s_base[0] = atomic_fetch_add_explicit(&cand_cnt[row], n, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gbase = s_base[0];
        for (uint j = tid; j < n; j += tg_size.x) {
            const uint slot = gbase + j;
            if (slot < p.max_cands) {
                cr[slot] = s_cands[j];
            }
        }
    }
}

// Phase 3C: Penalty-aware logit compaction specialized by FC_HAS_PENALTIES (slot 38).
// - FC_HAS_PENALTIES == false: 1-pass unpenalized fast path (cut = rm - margin).
// - FC_HAS_PENALTIES == true : reads 31 KB packed uint32 SeenBitset, computes exact post-penalty logits,
//   filters strictly against post-penalty cutoff, and accumulates relaxed-math-immune 64-bit unsigned
//   fixed-point Z_global (Q32.32, stored as split lo/hi uint32 words in z_fixed_out[row*2..+1]).
kernel void v2_logit_compact_scan(
    const device float*           logits       [[buffer(0)]],
    const device float*           row_max      [[buffer(1)]],
    device LogitCand*             cands        [[buffer(2)]],
    device atomic_uint*           cand_cnt     [[buffer(3)]],
    constant PenaltyCompactParams& p           [[buffer(4)]],
    const device uint*            seen_bitset  [[buffer(5), function_constant(FC_HAS_PENALTIES)]],
    device atomic_uint*           z_fixed_lo   [[buffer(6), function_constant(FC_HAS_PENALTIES)]],
    device atomic_uint*           z_fixed_hi   [[buffer(7), function_constant(FC_HAS_PENALTIES)]],
    uint2 tgid                                 [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint2 tg_size                              [[threads_per_threadgroup]],
    uint2 n_tg                                 [[threadgroups_per_grid]]
) {
    constexpr uint LOCAL_CAP = 256u;
    threadgroup LogitCand   s_cands[LOCAL_CAP];
    threadgroup atomic_uint s_cnt;
    threadgroup uint        s_base[1];
    threadgroup ulong       s_z_sg[32];

    if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.y;
    const float rm = row_max[row];
    const device float* lr = logits + (ulong)row * p.V;
    device LogitCand* cr = cands + (ulong)row * p.max_cands;
    const uint stride = tg_size.x * n_tg.x;
    const float rp = p.repeat_penalty;
    const float pp = p.presence_penalty;

    float cut = rm - p.margin;
    if (FC_HAS_PENALTIES) {
        if (rp > 1.0f) {
            cut = ((rm > 0.0f) ? (rm / rp) : (rm * rp)) - abs(pp) - p.margin;
        } else if (rp > 0.0f && rp < 1.0f) {
            const float t = rm - abs(pp) - p.margin;
            cut = (t > 0.0f) ? (t * rp) : (t / rp);
        } else {
            cut = rm - abs(pp) - p.margin;
        }
    }

    ulong local_z_q32 = 0ul;
    if (is_finite_f32(rm)) {
        for (uint i = tgid.x * tg_size.x + tid; i < p.V; i += stride) {
            const float raw_v = lr[i];
            if (!is_finite_f32(raw_v)) continue;
            float eff_v = raw_v;
            if (FC_HAS_PENALTIES) {
                const uint widx = i >> 5u;
                const bool seen = (widx < p.seen_words) && (((seen_bitset[widx] >> (i & 31u)) & 1u) != 0u);
                if (seen) {
                    if (pp != 0.0f) eff_v -= pp;
                    if (rp != 1.0f) eff_v = (eff_v > 0.0f) ? (eff_v / rp) : (eff_v * rp);
                }
                if (eff_v >= cut && p.inv_temp > 0.0f) {
                    const float ex = exp(clamp((eff_v - rm) * p.inv_temp, -40.0f, 0.0f));
                    if (is_finite_f32(ex) && ex > 0.0f) {
                        local_z_q32 += ulong(ex * 4294967296.0f);
                    }
                }
            }
            if (eff_v >= cut) {
                const uint local_slot = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                if (local_slot < LOCAL_CAP) {
                    s_cands[local_slot].val = raw_v;
                    s_cands[local_slot].id  = i;
                } else {
                    const uint slot = atomic_fetch_add_explicit(&cand_cnt[row], 1u, memory_order_relaxed);
                    if (slot < p.max_cands) {
                        cr[slot].val = raw_v;
                        cr[slot].id  = i;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (FC_HAS_PENALTIES) {
        // Relaxed-math-immune 64-bit unsigned fixed-point reduction for Z_global (split uint2 for Metal 3.0 simd_shuffle).
        const uint sg = tid >> 5u, lane = tid & 31u, nsg = (tg_size.x + 31u) >> 5u;
        for (ushort off = 16; off > 0; off >>= 1) {
            const uint2 cur2 = uint2(uint(local_z_q32 & 0xFFFFFFFFul), uint(local_z_q32 >> 32u));
            const uint2 sh2 = simd_shuffle_down(cur2, off);
            local_z_q32 += (ulong(sh2.y) << 32u) | ulong(sh2.x);
        }
        if (lane == 0u) s_z_sg[sg] = local_z_q32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            ulong tg_z = 0ul;
            for (uint s = 0u; s < nsg; ++s) tg_z += s_z_sg[s];
            const uint lo = uint(tg_z & 0xFFFFFFFFul);
            const uint hi = uint(tg_z >> 32u);
            const uint prev_lo = atomic_fetch_add_explicit(&z_fixed_lo[row], lo, memory_order_relaxed);
            const uint carry = (prev_lo + lo < prev_lo) ? 1u : 0u;
            if (hi + carry != 0u) {
                atomic_fetch_add_explicit(&z_fixed_hi[row], hi + carry, memory_order_relaxed);
            }
        }
    }

    const uint n = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), LOCAL_CAP);
    if (n > 0u) {
        if (tid == 0u) {
            s_base[0] = atomic_fetch_add_explicit(&cand_cnt[row], n, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gbase = s_base[0];
        for (uint j = tid; j < n; j += tg_size.x) {
            const uint slot = gbase + j;
            if (slot < p.max_cands) {
                cr[slot] = s_cands[j];
            }
        }
    }
}

struct DraftDistGpu {
    uint      count;
    uint      sampled_id;
    float     sampled_q;
    float     q_top1;
    uint      alt_id[3];
    uint      alt_count;
    LogitCand cands[256];
};

// Single-threadgroup sampled MTP drafter: 256-element bitonic sort, top_k and top_p truncation,
// up to 3 backup alternatives, and the top-1 probability q_top1.
kernel void mtp_sample_draft_gpu(
    const device float*       logits   [[buffer(0)]],
    const device ArgmaxOut*   parts    [[buffer(1)]],
    device uint*              tok_out  [[buffer(2)]],
    device DraftDistGpu*      dist_out [[buffer(3)]],
    constant DraftSampleParams& p      [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    threadgroup float c_val[256];
    threadgroup uint  c_id[256];
    threadgroup atomic_uint c_cnt;
    threadgroup atomic_uint h_bins[64];
    threadgroup atomic_uint s_best_emitted;
    threadgroup int   s_chosen_bin[1];
    threadgroup float s_max[1];
    threadgroup uint  s_best[1];
    threadgroup float s_sum[1];
    threadgroup uint  s_keep[1];

    // 1. Global maximum and argmax from the argmax_stage1 partials.
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < p.n_parts; i += tg_size) {
        float pv = parts[i].val;
        uint  pi = parts[i].idx;
        if (is_finite_f32(pv) && (pv > best_v || (pv == best_v && pi < best_i))) { best_v = pv; best_i = pi; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    if (tid == 0u) atomic_store_explicit(&c_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_max[0] = best_v; s_best[0] = best_i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Scan the V logits and compact those within [s_max[0] - margin, s_max[0]] into threadgroup memory.
    float cut = s_max[0] - p.margin;
    if (is_finite_f32(s_max[0])) {
        for (uint i = tid; i < p.V; i += tg_size) {
            float v = logits[i];
            if (is_finite_f32(v) && v >= cut) {
                uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                if (slot < 256u) {
                    c_val[slot] = v;
                    c_id[slot]  = i;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&c_cnt, memory_order_relaxed);
    // 2b. When more than 256 logits clear the margin (flat or high-temperature distributions), keep the highest
    //     256 by 64-bin histogram. The boundary bin fills the remaining slots in no particular order.
    if (is_finite_f32(s_max[0]) && cnt > 256u) {
        float span = s_max[0] - cut;
        bool has_span = is_finite_f32(span) && (span > 0.0f);
        float inv_step = has_span ? (64.0f / span) : 0.0f;
        if (tid < 64u) atomic_store_explicit(&h_bins[tid], 0u, memory_order_relaxed);
        if (tid == 0u) {
            c_val[0] = s_max[0];
            c_id[0]  = s_best[0];
            atomic_store_explicit(&c_cnt, 1u, memory_order_relaxed);
            atomic_store_explicit(&s_best_emitted, 0u, memory_order_relaxed);
            s_chosen_bin[0] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_span) {
            for (uint i = tid; i < p.V; i += tg_size) {
                float v = logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    int b = clamp(int((v - cut) * inv_step), 0, 63);
                    atomic_fetch_add_explicit(&h_bins[b], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint above = 0u;
                int chosen = 0;
                for (int b = 63; b >= 0; --b) {
                    uint hc = atomic_load_explicit(&h_bins[b], memory_order_relaxed);
                    if (above + hc >= 256u) { chosen = b; break; }
                    above += hc;
                }
                s_chosen_bin[0] = chosen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int chosen = s_chosen_bin[0];
            // Pass A: emit every candidate above the boundary bin. The bin choice leaves fewer than 256 of them.
            for (uint i = tid; i < p.V; i += tg_size) {
                float v = logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    int b = clamp(int((v - cut) * inv_step), 0, 63);
                    if (b > chosen) {
                        if (i == s_best[0] && atomic_exchange_explicit(&s_best_emitted, 1u, memory_order_relaxed) == 0u) continue;
                        uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                        if (slot < 256u) { c_val[slot] = v; c_id[slot] = i; }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass B: fill the remaining slots, up to 256, from the boundary bin.
            for (uint i = tid; i < p.V; i += tg_size) {
                if (atomic_load_explicit(&c_cnt, memory_order_relaxed) >= 256u) break;
                float v = logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    int b = clamp(int((v - cut) * inv_step), 0, 63);
                    if (b == chosen) {
                        if (i == s_best[0] && atomic_exchange_explicit(&s_best_emitted, 1u, memory_order_relaxed) == 0u) continue;
                        uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                        if (slot < 256u) { c_val[slot] = v; c_id[slot] = i; }
                    }
                }
            }
        } else {
            for (uint i = tid; i < p.V; i += tg_size) {
                if (atomic_load_explicit(&c_cnt, memory_order_relaxed) >= 256u) break;
                float v = logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    if (i == s_best[0] && atomic_exchange_explicit(&s_best_emitted, 1u, memory_order_relaxed) == 0u) continue;
                    uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                    if (slot < 256u) { c_val[slot] = v; c_id[slot] = i; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cnt = min(atomic_load_explicit(&c_cnt, memory_order_relaxed), 256u);
    }

    if (!is_finite_f32(s_max[0]) || cnt == 0u) {
        // Fall back to the argmax, reported as a point mass (q = 1), which is a valid proposal for rejection sampling.
        if (tid == 0u) {
            uint b = s_best[0];
            tok_out[0] = b;
            dist_out->count = 1u;
            dist_out->sampled_id = b;
            dist_out->sampled_q = 1.0f;
            dist_out->q_top1 = 1.0f;
            dist_out->alt_id[0] = b;
            dist_out->alt_id[1] = b;
            dist_out->alt_id[2] = b;
            dist_out->alt_count = 0u;
            dist_out->cands[0].val = 1.0f;
            dist_out->cands[0].id  = b;
        }
        return;
    }

    // 3. Parallel 256-element descending bitonic sort, which orders the candidates for top_k, top_p and alt_id.
    for (uint idx = tid; idx < 256u; idx += tg_size) {
        if (idx >= cnt) {
            c_val[idx] = -INFINITY;
            c_id[idx]  = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < 256u) {
                uint ixj = tid ^ j;
                if (ixj > tid) {
                    float vi = c_val[tid];
                    float vj = c_val[ixj];
                    uint idi = c_id[tid];
                    uint idj = c_id[ixj];
                    bool desc = ((tid & k) == 0u);
                    bool do_swap = desc ? (vi < vj || (vi == vj && idi > idj))
                                        : (vi > vj || (vi == vj && idi < idj));
                    if (do_swap) {
                        c_val[tid] = vj; c_val[ixj] = vi;
                        c_id[tid] = idj; c_id[ixj] = idi;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint full_cnt = cnt;
    if (p.top_k > 0u && cnt > p.top_k) {
        cnt = p.top_k;
    }

    // 4. Softmax over the cnt <= 256 sorted candidates. Subtracting c_val[0], the maximum, keeps exp from overflowing.
    float max_v = c_val[0];
    float w = (tid < cnt) ? exp((c_val[tid] - max_v) * p.inv_temp) : 0.0f;
    float sg_w = simd_sum(w);
    if (lane == 0u) s_v[sg] = sg_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? s_v[lane] : 0.0f);
        if (lane == 0u) s_sum[0] = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < cnt) {
        c_val[tid] = w * s_sum[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. top_p truncation, renormalization, sampling, and up to 3 alternatives.
    if (tid == 0u) {
        uint keep = max(1u, cnt);
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint i = 0u; i < cnt; ++i) {
                cum += c_val[i];
                if (cum >= p.top_p) {
                    keep = i + 1u;
                    break;
                }
            }
            float inv_c = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
            for (uint i = 0u; i < keep; ++i) {
                c_val[i] *= inv_c;
            }
        }
        s_keep[0] = keep;

        // Exact 52-bit unsigned fixed-point CDF draw (immune to FP32 mantissa truncation on tail probabilities).
        const ulong seed64 = (ulong(p.seed_hi) << 32u) | ulong(p.seed_lo);
        const ulong u52 = splitmix64_u52(seed64);
        ulong total_q52 = 0ul;
        for (uint i = 0u; i < keep; ++i) total_q52 += prob_to_q52(c_val[i]);
        // Scale u52 into [0, total_q52) using 128-bit high-product equivalent via 26-bit split (overflow-free).
        const ulong u_hi = u52 >> 26u, u_lo = u52 & 0x3FFFFFFul;
        const ulong t_hi = total_q52 >> 26u, t_lo = total_q52 & 0x3FFFFFFul;
        const ulong thresh = u_hi * t_hi + ((u_hi * t_lo + u_lo * t_hi + ((u_lo * t_lo) >> 26u)) >> 26u);

        ulong acc_q52 = 0ul;
        uint chosen_id = c_id[keep - 1u];
        float chosen_q = c_val[keep - 1u];
        for (uint i = 0u; i < keep; ++i) {
            const ulong w52 = prob_to_q52(c_val[i]);
            if (w52 == 0ul) continue;
            acc_q52 += w52;
            if (thresh < acc_q52) {
                chosen_id = c_id[i];
                chosen_q  = c_val[i];
                break;
            }
        }
        uint ac = 0u;
        uint alt0 = chosen_id, alt1 = chosen_id, alt2 = chosen_id;
        for (uint i = 0u; i < full_cnt && ac < 3u; ++i) {
            uint cand_id = c_id[i];
            if (cand_id != chosen_id && (ac == 0u || cand_id != alt0) && (ac < 2u || cand_id != alt1)) {
                if (ac == 0u) alt0 = cand_id;
                else if (ac == 1u) alt1 = cand_id;
                else alt2 = cand_id;
                ++ac;
            }
        }
        tok_out[0] = chosen_id;
        dist_out->count = keep;
        dist_out->sampled_id = chosen_id;
        dist_out->sampled_q = chosen_q;
        dist_out->q_top1 = c_val[0];
        dist_out->alt_id[0] = alt0;
        dist_out->alt_id[1] = alt1;
        dist_out->alt_id[2] = alt2;
        dist_out->alt_count = ac;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint keep = s_keep[0];
    if (tid < keep) {
        dist_out->cands[tid].val = c_val[tid];
        dist_out->cands[tid].id  = c_id[tid];
    }
}


// Batched MTP drafter: B = 1..8 rows, one threadgroup per row.
// Either samples q(x) with top_k and top_p or, when p.greedy is set, takes the top 1. Writes the primary child
// and up to 2 alternative children into tok_buf.
kernel void mtp_sample_draft_batch_gpu(
    const device float*       logits    [[buffer(0)]], // [B, V]
    const device ArgmaxOut*   parts     [[buffer(1)]], // [B, n_parts]
    device uint*              tok_buf   [[buffer(2)]], // buf_token_ids_
    device DraftDistGpu*      dist_buf  [[buffer(3)]], // buf_draft_dists_
    constant DraftBatchParams& p        [[buffer(4)]],
    const device uint*        row_map   [[buffer(5)]], // logit index -> vocab id: [V], or [B, 256] when V == 256
    uint row                            [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint tg_size                        [[threads_per_threadgroup]]
) {
    if (row >= p.B || row >= 8u) return;

    const device float*     r_logits = logits + (ulong)row * p.V;
    const device ArgmaxOut* r_parts  = parts  + (ulong)row * p.n_parts;
    const device uint*      r_map    = (p.V == 256u) ? (row_map + (ulong)row * 256u) : row_map;
    device DraftDistGpu*    dist_out = dist_buf + p.out_dist_idx[row];

    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    threadgroup float c_val[256];
    threadgroup uint  c_id[256];
    threadgroup atomic_uint c_cnt;
    threadgroup atomic_uint h_bins[64];
    threadgroup atomic_uint s_best_emitted;
    threadgroup int   s_chosen_bin[1];
    threadgroup float s_max[1];
    threadgroup uint  s_best[1];
    threadgroup float s_sum[1];
    threadgroup uint  s_keep[1];

    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < p.n_parts; i += tg_size) {
        float pv = r_parts[i].val;
        uint  pi = r_parts[i].idx;
        if (is_finite_f32(pv) && (pv > best_v || (pv == best_v && pi < best_i))) { best_v = pv; best_i = pi; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    if (tid == 0u) atomic_store_explicit(&c_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_max[0] = best_v; s_best[0] = best_i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cut = s_max[0] - p.margin;
    if (is_finite_f32(s_max[0])) {
        for (uint i = tid; i < p.V; i += tg_size) {
            float v = r_logits[i];
            if (is_finite_f32(v) && v >= cut) {
                uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                if (slot < 256u) {
                    c_val[slot] = v;
                    c_id[slot]  = r_map[i];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&c_cnt, memory_order_relaxed);
    // When more than 256 logits clear the margin, keep the highest 256 by 64-bin histogram, as in mtp_sample_draft_gpu.
    if (is_finite_f32(s_max[0]) && cnt > 256u) {
        float span = s_max[0] - cut;
        bool has_span = is_finite_f32(span) && (span > 0.0f);
        float inv_step = has_span ? (64.0f / span) : 0.0f;
        if (tid < 64u) atomic_store_explicit(&h_bins[tid], 0u, memory_order_relaxed);
        if (tid == 0u) {
            c_val[0] = s_max[0];
            c_id[0]  = s_best[0];
            atomic_store_explicit(&c_cnt, 1u, memory_order_relaxed);
            atomic_store_explicit(&s_best_emitted, 0u, memory_order_relaxed);
            s_chosen_bin[0] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_span) {
            for (uint i = tid; i < p.V; i += tg_size) {
                float v = r_logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    int b = clamp(int((v - cut) * inv_step), 0, 63);
                    atomic_fetch_add_explicit(&h_bins[b], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint above = 0u;
                int chosen = 0;
                for (int b = 63; b >= 0; --b) {
                    uint hc = atomic_load_explicit(&h_bins[b], memory_order_relaxed);
                    if (above + hc >= 256u) { chosen = b; break; }
                    above += hc;
                }
                s_chosen_bin[0] = chosen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int chosen = s_chosen_bin[0];
            // Pass A: emit every candidate above the boundary bin. The bin choice leaves fewer than 256 of them.
            for (uint i = tid; i < p.V; i += tg_size) {
                float v = r_logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    int b = clamp(int((v - cut) * inv_step), 0, 63);
                    if (b > chosen) {
                        uint tok_id = r_map[i];
                        if (tok_id == s_best[0] && atomic_exchange_explicit(&s_best_emitted, 1u, memory_order_relaxed) == 0u) continue;
                        uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                        if (slot < 256u) { c_val[slot] = v; c_id[slot] = tok_id; }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass B: fill the remaining slots, up to 256, from the boundary bin.
            for (uint i = tid; i < p.V; i += tg_size) {
                if (atomic_load_explicit(&c_cnt, memory_order_relaxed) >= 256u) break;
                float v = r_logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    int b = clamp(int((v - cut) * inv_step), 0, 63);
                    if (b == chosen) {
                        uint tok_id = r_map[i];
                        if (tok_id == s_best[0] && atomic_exchange_explicit(&s_best_emitted, 1u, memory_order_relaxed) == 0u) continue;
                        uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                        if (slot < 256u) { c_val[slot] = v; c_id[slot] = tok_id; }
                    }
                }
            }
        } else {
            for (uint i = tid; i < p.V; i += tg_size) {
                if (atomic_load_explicit(&c_cnt, memory_order_relaxed) >= 256u) break;
                float v = r_logits[i];
                if (is_finite_f32(v) && v >= cut) {
                    uint tok_id = r_map[i];
                    if (tok_id == s_best[0] && atomic_exchange_explicit(&s_best_emitted, 1u, memory_order_relaxed) == 0u) continue;
                    uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                    if (slot < 256u) { c_val[slot] = v; c_id[slot] = tok_id; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cnt = min(atomic_load_explicit(&c_cnt, memory_order_relaxed), 256u);
    }

    if (!is_finite_f32(s_max[0]) || cnt == 0u) {
        if (tid == 0u) {
            uint b = s_best[0];
            tok_buf[p.out_tok_idx[row]] = b;
            if (p.out_alt0_idx[row] >= 0) tok_buf[p.out_alt0_idx[row]] = b;
            if (p.out_alt1_idx[row] >= 0) tok_buf[p.out_alt1_idx[row]] = b;
            dist_out->count = 1u;
            dist_out->sampled_id = b;
            dist_out->sampled_q = 1.0f;
            dist_out->q_top1 = 1.0f;
            dist_out->alt_id[0] = b;
            dist_out->alt_id[1] = b;
            dist_out->alt_id[2] = b;
            dist_out->alt_count = 0u;
            dist_out->cands[0].val = 1.0f;
            dist_out->cands[0].id  = b;
        }
        return;
    }

    for (uint idx = tid; idx < 256u; idx += tg_size) {
        if (idx >= cnt) {
            c_val[idx] = -INFINITY;
            c_id[idx]  = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < 256u) {
                uint ixj = tid ^ j;
                if (ixj > tid) {
                    float vi = c_val[tid];
                    float vj = c_val[ixj];
                    uint idi = c_id[tid];
                    uint idj = c_id[ixj];
                    bool desc = ((tid & k) == 0u);
                    bool do_swap = desc ? (vi < vj || (vi == vj && idi > idj))
                                        : (vi > vj || (vi == vj && idi < idj));
                    if (do_swap) {
                        c_val[tid] = vj; c_val[ixj] = vi;
                        c_id[tid] = idj; c_id[ixj] = idi;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint full_cnt = cnt;
    if (p.top_k > 0u && cnt > p.top_k) {
        cnt = p.top_k;
    }

    float max_v = c_val[0];
    float w = (tid < cnt) ? exp((c_val[tid] - max_v) * p.inv_temp) : 0.0f;
    float sg_w = simd_sum(w);
    if (lane == 0u) s_v[sg] = sg_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? s_v[lane] : 0.0f);
        if (lane == 0u) s_sum[0] = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < cnt) {
        c_val[tid] = w * s_sum[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint keep = max(1u, cnt);
        if (p.greedy == 0u && p.top_p > 0.0f && p.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint i = 0u; i < cnt; ++i) {
                cum += c_val[i];
                if (cum >= p.top_p) {
                    keep = i + 1u;
                    break;
                }
            }
            float inv_c = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
            for (uint i = 0u; i < keep; ++i) {
                c_val[i] *= inv_c;
            }
        }
        s_keep[0] = keep;

        uint chosen_id = c_id[0];
        float chosen_q = c_val[0];
        if (p.greedy == 0u) {
            const ulong seed64 = ((ulong(p.seed_hi) << 32u) | ulong(p.seed_lo)) ^ (ulong(row) * 0x9E3779B97F4A7C15ul);
            const ulong u52 = splitmix64_u52(seed64);
            ulong total_q52 = 0ul;
            for (uint i = 0u; i < keep; ++i) total_q52 += prob_to_q52(c_val[i]);
            const ulong u_hi = u52 >> 26u, u_lo = u52 & 0x3FFFFFFul;
            const ulong t_hi = total_q52 >> 26u, t_lo = total_q52 & 0x3FFFFFFul;
            const ulong thresh = u_hi * t_hi + ((u_hi * t_lo + u_lo * t_hi + ((u_lo * t_lo) >> 26u)) >> 26u);

            ulong acc_q52 = 0ul;
            chosen_id = c_id[keep - 1u];
            chosen_q  = c_val[keep - 1u];
            for (uint i = 0u; i < keep; ++i) {
                const ulong w52 = prob_to_q52(c_val[i]);
                if (w52 == 0ul) continue;
                acc_q52 += w52;
                if (thresh < acc_q52) {
                    chosen_id = c_id[i];
                    chosen_q  = c_val[i];
                    break;
                }
            }
        }

        // Up to 3 distinct alternatives from the full sorted list, which can hold more entries than top_p kept.
        uint ac = 0u;
        uint alt0 = chosen_id, alt1 = chosen_id, alt2 = chosen_id;
        for (uint i = 0u; i < full_cnt && ac < 3u; ++i) {
            uint cand_id = c_id[i];
            if (cand_id != chosen_id && (ac == 0u || cand_id != alt0) && (ac < 2u || cand_id != alt1)) {
                if (ac == 0u) alt0 = cand_id;
                else if (ac == 1u) alt1 = cand_id;
                else alt2 = cand_id;
                ++ac;
            }
        }

        tok_buf[p.out_tok_idx[row]] = chosen_id;
        if (p.out_alt0_idx[row] >= 0) tok_buf[p.out_alt0_idx[row]] = alt0;
        if (p.out_alt1_idx[row] >= 0) tok_buf[p.out_alt1_idx[row]] = alt1;

        dist_out->count = keep;
        dist_out->sampled_id = chosen_id;
        dist_out->sampled_q = chosen_q;
        dist_out->q_top1 = c_val[0];
        dist_out->alt_id[0] = alt0;
        dist_out->alt_id[1] = alt1;
        dist_out->alt_id[2] = alt2;
        dist_out->alt_count = ac;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint keep = s_keep[0];
    if (tid < keep) {
        dist_out->cands[tid].val = c_val[tid];
        dist_out->cands[tid].id  = c_id[tid];
    }
}



// ============================================================================
// BitScreen: popcount pre-filter over 1-bit sign(W) and 3 bitplanes of X,
//    followed by a Q4_g64 rescore of at most 256 candidates per row.
// ============================================================================

// BitScreenParams is defined in mometal_abi.h

// Hidden dimension for BitScreen. Undefined or 0 means 5120. D <= 8192.
constant uint FC_BS_D [[function_constant(10)]];

// Builds 1-bit sign(W) [V, KW] and float2 W_meta [V], once at startup, interleaved with stride 2048.
// Scoring simdgroup s (0..2047) owns orig_row = r * 2048 + s (r = 0..R-1), stored contiguously at slot = s * R + r.
kernel void lmh_build_bitscreen(
    const device uchar*  W      [[buffer(0)]], // Q4_g64 [V, D/8]
    const device uchar*  S      [[buffer(1)]], // bf16 [V, D/64]
    const device uchar*  B      [[buffer(2)]], // bf16 [V, D/64]
    device uint*         W_bits [[buffer(3)]], // [V, D/32]
    device float2*       W_meta [[buffer(4)]], // [V]
    constant uint&       V      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    uint slot = tgid * 4u + sg;
    if (slot >= V) return;
    constexpr uint BS_MAX_NSG = 8u;
    const uint bs_d   = (is_function_constant_defined(FC_BS_D) && FC_BS_D != 0u) ? FC_BS_D : 5120u;
    const uint bs_kw  = bs_d >> 5;
    const uint bs_nsg = min((bs_kw + 31u) >> 5, BS_MAX_NSG);
    const uint q4_w   = bs_d >> 3;
    const uint q4_g   = bs_d >> 6;

    uint R = V >> 11; // V / 2048
    uint s = slot / R;
    uint r = slot - s * R;
    uint row = r * 2048u + s;

    float abs_sum = 0.0f;
    uint  pos_cnt = 0u;
    for (uint k = 0u; k < bs_nsg; ++k) {
        uint kw = k * 32u + lane;
        if (kw < bs_kw) {
            uint g  = kw >> 1; // 64-wide Q4 group
            uint4 uq = q4_load_u32x4(W, (ulong)row * q4_w + kw * 4u);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)row * q4_g + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)row * q4_g + g));
            uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            uint mask = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint wv = ws[j];
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 8u; ++tt) {
                    float val = fma(sc, float((wv >> (4u * tt)) & 0xFu), bi);
                    if (val >= 0.0f) mask |= (1u << (j * 8u + tt));
                    abs_sum += fabs(val);
                }
            }
            W_bits[(ulong)slot * bs_kw + kw] = mask;
            pos_cnt += popcount(mask);
        }
    }
    float mean_abs = simd_sum(abs_sum) * (1.0f / float(bs_d));
    int   sum_sign = 2 * int(simd_sum(pos_cnt)) - int(bs_d);
    if (lane == 0u) {
        W_meta[slot] = float2(mean_abs, -3.5f * float(sum_sign));
    }
}

// Quantizes X [B, D] FP16 to 3 bitplanes X_bp [B, 3, KW] and a weighted popcount X_pc [B].
// Grid: (B, 1, 1), TG: (KW, 1, 1), one thread per 32-element word. Valid for D % 64 == 0, D <= 8192.
kernel void bitscreen_quant_x(
    const device half* X    [[buffer(0)]],
    device uint*       X_bp [[buffer(1)]],
    device float*      X_pc [[buffer(2)]],
    constant uint&     B    [[buffer(3)]],
    uint m                  [[threadgroup_position_in_grid]],
    uint tid                [[thread_position_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]],
    uint sg                 [[simdgroup_index_in_threadgroup]]
) {
    if (m >= B) return;
    constexpr uint BS_MAX_NSG = 8u;
    const uint bs_d   = (is_function_constant_defined(FC_BS_D) && FC_BS_D != 0u) ? FC_BS_D : 5120u;
    const uint bs_kw  = bs_d >> 5;
    const uint bs_nsg = min((bs_kw + 31u) >> 5, BS_MAX_NSG);

    half4 xv[8] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h),
                   half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
    float sq = 0.0f;
    if (tid < bs_kw) {
        const device half4* xp = (const device half4*)(X + (ulong)m * bs_d + tid * 32u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            half4 v = xp[j];
            xv[j] = v;
            float4 f = float4(v);
            sq = fma(f.x, f.x, fma(f.y, f.y, fma(f.z, f.z, fma(f.w, f.w, sq))));
        }
    }
    threadgroup float smem[32];
    float sg_sq = simd_sum(sq);
    if (lane == 0u && sg < bs_nsg) smem[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = 0.0f;
    for (uint s = 0u; s < bs_nsg; ++s) tot_sq += smem[s];
    // Every simdgroup must finish reading smem[] before any of them overwrites it with sg_pc below.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = sqrt(tot_sq * (1.0f / float(bs_d))) + 1e-6f;
    float inv_clip = 1.0f / (3.5f * rms);

    uint pc = 0u;
    if (tid < bs_kw) {
        uint bp0 = 0u, bp1 = 0u, bp2 = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float4 f = float4(xv[j]);
            uint u0 = uint(clamp(rint((f.x * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint u1 = uint(clamp(rint((f.y * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint u2 = uint(clamp(rint((f.z * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint u3 = uint(clamp(rint((f.w * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint sh = j * 4u;
            bp0 |= ((u0 & 1u) << (sh + 0u)) | ((u1 & 1u) << (sh + 1u)) | ((u2 & 1u) << (sh + 2u)) | ((u3 & 1u) << (sh + 3u));
            bp1 |= (((u0 >> 1) & 1u) << (sh + 0u)) | (((u1 >> 1) & 1u) << (sh + 1u)) | (((u2 >> 1) & 1u) << (sh + 2u)) | (((u3 >> 1) & 1u) << (sh + 3u));
            bp2 |= (((u0 >> 2) & 1u) << (sh + 0u)) | (((u1 >> 2) & 1u) << (sh + 1u)) | (((u2 >> 2) & 1u) << (sh + 2u)) | (((u3 >> 2) & 1u) << (sh + 3u));
        }
        ulong base = (ulong)m * (3u * bs_kw);
        X_bp[base + 0u * bs_kw + tid] = bp0;
        X_bp[base + 1u * bs_kw + tid] = bp1;
        X_bp[base + 2u * bs_kw + tid] = bp2;
        pc = popcount(bp0) + (popcount(bp1) << 1) + (popcount(bp2) << 2);
    }

    float sg_pc = float(simd_sum(pc));
    if (lane == 0u && sg < bs_nsg) smem[sg] = sg_pc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_pc = 0.0f;
        for (uint s = 0u; s < bs_nsg; ++s) tot_pc += smem[s];
        X_pc[m] = tot_pc;
    }
}

// BitScreen scoring with X_bp held in registers and a per-simdgroup top 2, for NB = 1, 2 or 3 rows of X.
// Grid: (512, 1, 1), TG: (32, 4, 1), which is 2,048 simdgroups. FC_BS_D sets the hidden dimension (default 5120).
template<uint NB>
inline void bitscreen_score_impl(
    const device uint*       W_bits,
    const device float2*     W_meta,
    const device uint*       X_bp,
    const device float*      X_pc,
    device ArgmaxOut*        top2_out, // [B, 4096]
    constant BitScreenParams& p,
    uint tgid,
    uint lane,
    uint sg
) {
    const uint s = tgid * 4u + sg; // 0..2047
    if (s >= 2048u) return;

    constexpr uint BS_MAX_NSG = 8u;
    const uint bs_d   = (is_function_constant_defined(FC_BS_D) && FC_BS_D != 0u) ? FC_BS_D : 5120u;
    const uint bs_kw  = bs_d >> 5;
    const uint bs_nsg = min((bs_kw + 31u) >> 5, BS_MAX_NSG);

    uint x0[NB][BS_MAX_NSG], x1[NB][BS_MAX_NSG], x2[NB][BS_MAX_NSG];
    float xpc[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const device uint* xb = X_bp + (ulong)b * (3u * bs_kw);
        xpc[b] = X_pc[b];
        for (uint k = 0u; k < bs_nsg; ++k) {
            uint idx = k * 32u + lane;
            bool ok = idx < bs_kw;
            x0[b][k] = ok ? xb[0u * bs_kw + idx] : 0u;
            x1[b][k] = ok ? xb[1u * bs_kw + idx] : 0u;
            x2[b][k] = ok ? xb[2u * bs_kw + idx] : 0u;
        }
    }

    float v0[NB], v1[NB];
    uint  i0[NB], i1[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) { v0[b] = -INFINITY; v1[b] = -INFINITY; i0[b] = 0u; i1[b] = 0u; }

    const uint slot0 = s * p.R;
    for (uint r = 0u; r < p.R; ++r) {
        uint slot = slot0 + r;
        const device uint* wp = W_bits + (ulong)slot * bs_kw;
        uint w[BS_MAX_NSG];
        for (uint k = 0u; k < bs_nsg; ++k) {
            uint idx = k * 32u + lane;
            w[k] = (idx < bs_kw) ? wp[idx] : 0u;
        }
        float2 meta = (lane == 0u) ? W_meta[slot] : float2(0.0f);
        uint orig_row = r * 2048u + s;

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            uint c0 = 0u, c1 = 0u, c2 = 0u;
            for (uint k = 0u; k < bs_nsg; ++k) {
                c0 += popcount(w[k] & x0[b][k]);
                c1 += popcount(w[k] & x1[b][k]);
                c2 += popcount(w[k] & x2[b][k]);
            }
            float tot = float(simd_sum(c0 + (c1 << 1) + (c2 << 2)));
            if (lane == 0u) {
                float sc = (2.0f * tot - xpc[b] + meta.y) * meta.x;
                if (sc > v0[b]) {
                    v1[b] = v0[b]; i1[b] = i0[b];
                    v0[b] = sc;    i0[b] = orig_row;
                } else if (sc > v1[b]) {
                    v1[b] = sc;    i1[b] = orig_row;
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            ulong dst = (ulong)b * 4096u + (ulong)s * 2u;
            top2_out[dst + 0u].idx = i0[b];
            top2_out[dst + 0u].val = v0[b];
            top2_out[dst + 1u].idx = i1[b];
            top2_out[dst + 1u].val = v1[b];
        }
    }
}

// BitScreen scorer. FC_BS_NB (6) selects the batch size B = 1, 2 or 3.
kernel void bitscreen_score_unified(
    const device uint* W_bits [[buffer(0)]], const device float2* W_meta [[buffer(1)]],
    const device uint* X_bp   [[buffer(2)]], const device float*  X_pc   [[buffer(3)]],
    device ArgmaxOut*  top2   [[buffer(4)]], constant BitScreenParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_BS_NB == 1u) {
        bitscreen_score_impl<1u>(W_bits, W_meta, X_bp, X_pc, top2, p, tgid, lane, sg);
    } else if (FC_BS_NB == 2u) {
        bitscreen_score_impl<2u>(W_bits, W_meta, X_bp, X_pc, top2, p, tgid, lane, sg);
    } else {
        bitscreen_score_impl<3u>(W_bits, W_meta, X_bp, X_pc, top2, p, tgid, lane, sg);
    }
}

// 64-bin selector: narrows a row's 4,096 top2 items to at most 256 candidates, with up to 128 slots for extra_ids.
// Grid: (B, 1, 1), TG: (256, 1, 1). Each thread holds 16 items in registers, so top2 is read from device memory once.
kernel void bitscreen_select_cands(
    const device ArgmaxOut*  top2      [[buffer(0)]], // [B, 4096]
    const device uint*       extra_ids [[buffer(1)]], // [n_extra] (special + session IDs >= V)
    device uint*             cands     [[buffer(2)]], // [B, 256]
    device uint*             cand_cnt  [[buffer(3)]], // [B]
    constant BitScreenParams& p        [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.B) return;
    const device ArgmaxOut* tr = top2  + (ulong)row * 4096u;
    device uint*            cd_r = cands + (ulong)row * 256u;

    float lv[16];
    uint  li[16];
    float lmax = -INFINITY, lsum = 0.0f;
    uint  lmax_slot = 0u, lcnt = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        ArgmaxOut it = tr[slot_id];
        li[k] = it.idx;
        if (is_finite_f32(it.val)) {
            lv[k] = it.val;
            if (it.val > lmax || (it.val == lmax && slot_id < lmax_slot)) {
                lmax = it.val;
                lmax_slot = slot_id;
            }
            lsum += it.val;
            lcnt += 1u;
        } else {
            lv[k] = -INFINITY;
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(lmax, off);
        uint  os = simd_shuffle_down(lmax_slot, off);
        if (is_finite_f32(ov) && (ov > lmax || (ov == lmax && os < lmax_slot))) {
            lmax = ov;
            lmax_slot = os;
        }
    }
    threadgroup float sm_max[8], sm_sum[8];
    threadgroup uint  sm_slot[8], sm_cnt[8];
    float sg_s = simd_sum(lsum);
    uint  sg_c = simd_sum(lcnt);
    if (lane == 0u) { sm_max[sg] = lmax; sm_slot[sg] = lmax_slot; sm_sum[sg] = sg_s; sm_cnt[sg] = sg_c; }
    threadgroup atomic_uint hist[64];
    threadgroup atomic_uint out_n;
    if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&out_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_f[5]; // [0]=lo, [1]=hi, [2]=inv, [3]=cut_strict, [4]=cut_edge
    threadgroup uint  s_u[5]; // [0]=best_slot, [1]=gcnt, [2]=need_refine, [3]=refine_above, [4]=refine_top_bin
    if (tid == 0u) {
        float gm = -INFINITY, gs = 0.0f;
        uint  bs = 0u, gc = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            float mv = sm_max[k];
            uint  ms = sm_slot[k];
            if (is_finite_f32(mv) && (mv > gm || (mv == gm && ms < bs))) {
                gm = mv;
                bs = ms;
            }
            gs += sm_sum[k];
            gc += sm_cnt[k];
        }
        s_u[1] = gc;
        s_u[0] = bs;
        s_f[1] = gm;
        s_u[2] = 0u;
        s_u[3] = 0u;
        s_u[4] = 0u;
        if (gc > 0u && is_finite_f32(gm)) {
            // The top-scoring item always goes to cd_r[0], so bin ties or overflow cannot drop it.
            cd_r[0] = tr[bs].idx;
            atomic_store_explicit(&out_n, 1u, memory_order_relaxed);
            float lo = gs / float(gc);
            if (!is_finite_f32(lo) || lo > gm) lo = gm;
            float span = gm - lo;
            if (!is_finite_f32(span) || span < 1e-3f) span = 1e-3f;
            s_f[0] = lo;
            s_f[2] = 63.0f / span;
        } else {
            s_f[0] = 0.0f;
            s_f[2] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_u[1] == 0u || !is_finite_f32(s_f[1])) {
        uint n_ex = min(p.n_extra, 256u);
        if (tid < n_ex) cd_r[tid] = extra_ids[tid];
        if (tid == 0u) cand_cnt[row] = n_ex;
        return;
    }

    const uint best_slot = s_u[0];
    const float lo = s_f[0], inv = s_f[2];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        float v = lv[k];
        if (is_finite_f32(v) && v >= lo) {
            uint b = uint(clamp(int((v - lo) * inv), 0, 63));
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
            uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (above + h >= target_rem) {
                chosen = b;
                h_chosen = h;
                break;
            }
            above += h;
        }
        if (chosen >= 0) {
            const float gm = s_f[1];
            float b_lo = lo + float(chosen) / inv;
            float b_hi = (chosen == 63) ? gm : min(gm, lo + float(chosen + 1) / inv);
            if (above + h_chosen > max_rem && (b_hi - b_lo) > 1e-6f) {
                // The boundary bin overflows max_bs: run a second 64-bin pass over [b_lo, b_hi].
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
            float v = lv[k];
            if (is_finite_f32(v) && v >= lo2 && (is_top || v < hi2)) {
                uint b = uint(clamp(int((v - lo2) * inv2), 0, 63));
                atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint above2 = s_u[3];
            int chosen2 = 0;
            for (int b = 63; b >= 0; --b) {
                uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above2 + h >= target_rem) {
                    chosen2 = b;
                    break;
                }
                above2 += h;
            }
            s_f[3] = (chosen2 == 63) ? hi2 : min(hi2, lo2 + float(chosen2 + 1) / inv2);
            s_f[4] = lo2 + float(chosen2) / inv2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cut_hi = s_f[3];
    const float cut_lo = s_f[4];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        float v = lv[k];
        if (is_finite_f32(v) && v >= cut_hi) {
            uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        float v = lv[k];
        if (is_finite_f32(v) && v >= cut_lo && v < cut_hi) {
            uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_bs = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_bs);
    uint n_ex = min(p.n_extra, 256u - n_bs);
    if (tid < n_ex) {
        cd_r[n_bs + tid] = extra_ids[tid];
    }
    if (tid == 0u) {
        cand_cnt[row] = n_bs + n_ex;
    }
}

// Q4_g64 rescore of the at most 256 candidates per batch row. Writes FP32 logits and ArgmaxOut parts.
// Grid: (64, B, 1), TG: (32, 4, 1). One candidate per simdgroup, 4 per threadgroup, 64 * 4 = 256 slots.
kernel void bitscreen_rescore_q4(
    const device uchar*  W        [[buffer(0)]],
    const device uchar*  S        [[buffer(1)]],
    const device uchar*  B        [[buffer(2)]],
    const device half*   X        [[buffer(3)]], // [M, K]
    const device uint*   cands    [[buffer(4)]], // [M, 256]
    const device uint*   cand_cnt [[buffer(5)]], // [M]
    device float*        Y        [[buffer(6)]], // [M, 256]
    device ArgmaxOut*    parts    [[buffer(7)]], // [M, 64]
    constant QmmParams&  p        [[buffer(8)]], // p.K = hidden dimension, p.M = batch rows
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= p.M) return;
    uint o   = tgid.x * 4u + sg; // 0..255
    uint cnt = cand_cnt[row];
    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;
    const device half* xr = X + (ulong)row * p.K;
    const device uint* cr = cands + (ulong)row * 256u;
    device float*      yr = Y + (ulong)row * 256u;

    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;

    if (o < cnt) {
        uint ro = cr[o];
        float acc = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            uint k0 = wi << 3;
            uint g  = wi >> 3;
            half4 xv[8];
            float xs = q4_load_x32_f16_tail(xr, k0, p.K, xv);
            ulong w_row = (ulong)ro * KW;
            uint4 uq = q4_is_full32(k0, p.K) ? q4_load_u32x4(W, w_row + wi) : q4_load_u32x4_tail(W, w_row, wi, KW);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)ro * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)ro * KG + g));
            acc = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, acc));
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            yr[o] = v;
            if (is_finite_f32(v)) {
                sg_best_v = v;
                sg_best_i = ro;
            }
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
            float v = sv[s];
            uint  i = si[s];
            if (is_finite_f32(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[(ulong)row * 64u + tgid.x].val = bv;
        parts[(ulong)row * 64u + tgid.x].idx = bi;
    }
}

