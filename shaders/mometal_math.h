// BF16 conversion, FP16 clamping, finiteness tests and activation functions shared by the
// shader files, so every kernel clamps and tests values the same way.
#pragma once

#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return ushort(bits >> 16);
}

// Tests the exponent bits, so the result holds under MTLMathModeRelaxed and fast-math.
inline bool is_finite_f32(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline bool is_nan_f32(float x) {
    uint u = as_type<uint>(x) & 0x7FFFFFFFu;
    return u > 0x7F800000u;
}

// Clamps to the finite FP16 range and stays FP32, for quantization scale and minimum math.
inline float clamp_f16_f32(float x) {
    return clamp(x, -65504.0f, 65504.0f);
}

// Clamps before converting to FP16, so an overflow cannot become Inf and then NaN (0 * Inf) in a GEMM.
inline half clamp_f16(float x) {
    return half(clamp(x, -65504.0f, 65504.0f));
}

inline half2 clamp_f16x2(float2 x) {
    return half2(clamp(x, float2(-65504.0f), float2(65504.0f)));
}

inline half4 clamp_f16x4(float4 x) {
    return half4(clamp(x, float4(-65504.0f), float4(65504.0f)));
}

inline half f32_to_f16_clamped(float x) {
    return clamp_f16(x);
}

inline float4 bf16x4_load_f32(const device ushort* w, uint base) {
    const packed_ushort4 wb = *(const device packed_ushort4*)(w + base);
    return float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
}

inline float silu_f32(float x) {
    return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

inline float sigmoid_f32(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >=  80.0f) return 1.0f;
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}
