// Canonical MSL load & Q4_AFFINE_G64 dequantization primitives shared by offline TFC shaders.
#pragma once

#include <metal_stdlib>
using namespace metal;

inline ushort tfc_ld_u16(const device uchar* base, ulong idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (idx << 1))));
}

inline ushort tfc_ld_u16_a2(const device uchar* base, ulong idx) {
    return *(const device ushort*)(base + (idx << 1));
}

inline uint tfc_ld_u32(const device uchar* base, ulong idx) {
    return as_type<uint>(uchar4(*(const device packed_uchar4*)(base + (idx << 2))));
}

inline uint2 tfc_ld_u32x2(const device uchar* base, ulong word_idx, bool aligned16) {
    const device uchar* p = base + (word_idx << 2);
    if (aligned16) {
        return *(const device uint2*)p;
    }
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

inline uint2 tfc_ld_u32x2_a2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    return as_type<uint2>(ushort4(*(const device packed_ushort4*)p));
}

inline uint4 tfc_ld_u32x4(const device uchar* base, ulong word_idx, bool aligned16) {
    const device uchar* p = base + (word_idx << 2);
    if (aligned16) {
        return *(const device uint4*)p;
    }
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline uint4 tfc_ld_u32x4_a2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    const uint2 lo = as_type<uint2>(ushort4(*(const device packed_ushort4*)(p + 0u)));
    const uint2 hi = as_type<uint2>(ushort4(*(const device packed_ushort4*)(p + 8u)));
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

inline float tfc_bf16f(ushort u) {
    return as_type<float>(uint(u) << 16u);
}

inline half tfc_clamp_h(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

inline half2 tfc_clamp_h2(float2 v) {
    return half2(clamp(v, float2(-65504.0f), float2(65504.0f)));
}

inline half4 tfc_clamp_h4(float4 v) {
    return half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
}

inline bool tfc_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline float tfc_sigmoid(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >= 80.0f) return 1.0f;
    return 1.0f / (1.0f + exp(-x));
}

inline float tfc_silu(float x) {
    return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

inline float tfc_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Dot product of 32 packed 4-bit nibbles (uint4 = 4 words x 8 nibbles) with 32 FP16 activations (half4[8]).
inline float tfc_dot32_q4_f16(uint4 uq, thread const half4 (&xv)[8]) {
    const uint w[4] = {uq.x, uq.y, uq.z, uq.w};
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const uint q = w[i];
        const half4 a = xv[2u * i];
        const half4 b = xv[2u * i + 1u];
        const float4 qa = float4(float(q & 0xFu), float((q >> 4u) & 0xFu),
                                 float((q >> 8u) & 0xFu), float((q >> 12u) & 0xFu));
        const float4 qb = float4(float((q >> 16u) & 0xFu), float((q >> 20u) & 0xFu),
                                 float((q >> 24u) & 0xFu), float((q >> 28u) & 0xFu));
        acc += dot(qa, float4(a)) + dot(qb, float4(b));
    }
    return acc;
}

// Fast 1024-trick Q4 nibble dot product over 32 FP16 activations (pointer-based, matches kgen dot32).
inline float tfc_dot32_q4_f16_ptr(uint4 uq, const thread half4* xv) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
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

// Single-unpack 2-row Q4 dot product over 32 FP16 activations.
inline void tfc_dot32_q4_f16_m2(uint4 uq, const thread half4* xv0, const thread half4* xv1,
                                thread float& d0, thread float& d1) {
    float4 a00 = float4(0.0f), a01 = float4(0.0f), a10 = float4(0.0f), a11 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const float4 fl = float4(h0.x, h1.x, h2.x, h3.x);
        const float4 fh = float4(h0.y, h1.y, h2.y, h3.y);
        a00 = fma(fl, float4(xv0[2u * t]), a00);
        a01 = fma(fh, float4(xv0[2u * t + 1u]), a01);
        a10 = fma(fl, float4(xv1[2u * t]), a10);
        a11 = fma(fh, float4(xv1[2u * t + 1u]), a11);
    }
    const float4 s0 = a00 + a01, s1 = a10 + a11;
    d0 = (s0.x + s0.y) + (s0.z + s0.w);
    d1 = (s1.x + s1.y) + (s1.z + s1.w);
}
