// Canonical MSL load & Q4_AFFINE_G64 dequantization primitives shared by offline TFC shaders.
#pragma once

#include <metal_stdlib>
using namespace metal;

inline ushort tfc_ld_u16(const device uchar* base, ulong idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (idx << 1))));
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

inline float tfc_bf16f(ushort u) {
    return as_type<float>(uint(u) << 16u);
}

inline half tfc_clamp_h(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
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
