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
constant uint FC_MOE_HC        [[function_constant(FC_HC_BRANCHES)]];
constant uint FC_MOE_GS        [[function_constant(FC_GROUP_SIZE)]];
constant uint FC_MOE_RGS       [[function_constant(FC_MOE_ROUTED_GS)]];
constant uint FC_MOE_RBITS     [[function_constant(FC_MOE_ROUTED_BITS)]];

inline bool moe_sh_is_g32() { return is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u); }
inline bool moe_r_is_g32() {
    if (is_function_constant_defined(FC_MOE_RGS)) return FC_MOE_RGS == 32u;
    return moe_sh_is_g32();
}
inline uint moe_routed_bits() {
    return is_function_constant_defined(FC_MOE_RBITS) ? FC_MOE_RBITS : 4u;
}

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

inline uint3 moe_ld12(const device uchar* p, bool a16) {
    if (a16) {
        const device uint* q = (const device uint*)p;
        return uint3(q[0], q[1], q[2]);
    }
    return uint3(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u)))
    );
}

inline uint2 moe_ld8(const device uchar* p, bool a16) {
    if (a16) return *(const device uint2*)p;
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

inline uint moe_ld4(const device uchar* p, bool a16) {
    if (a16) return *(const device uint*)p;
    return as_type<uint>(uchar4(*(const device packed_uchar4*)p));
}

inline uint3 moe_ld12_aligned4(const device uchar* p, bool even_blk) {
    // 4B-aligned 12B load: 2 loads (uint2 + uint) instead of 3 scalar uint loads!
    if (even_blk) {
        const uint2 lo = *(const device uint2*)p;
        const uint  hi = *(const device uint*)(p + 8u);
        return uint3(lo.x, lo.y, hi);
    } else {
        const uint  lo = *(const device uint*)p;
        const uint2 hi = *(const device uint2*)(p + 4u);
        return uint3(lo, hi.x, hi.y);
    }
}

template <bool ALIGN2>
inline uint4 moe_ld16_sh_t(const device uchar* p) {
    if (!ALIGN2 && is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16) return *(const device uint4*)p;
    if (ALIGN2) {
        const uint2 lo = as_type<uint2>(ushort4(*(const device packed_ushort4*)(p + 0u)));
        const uint2 hi = as_type<uint2>(ushort4(*(const device packed_ushort4*)(p + 8u)));
        return uint4(lo.x, lo.y, hi.x, hi.y);
    }
    return moe_ld16(p, false);
}

template <bool ALIGN2>
inline uint4 moe_ld16_t(const device uchar* p) {
    if (is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16) return *(const device uint4*)p;
    if (ALIGN2) {
        const uint2 lo = as_type<uint2>(ushort4(*(const device packed_ushort4*)(p + 0u)));
        const uint2 hi = as_type<uint2>(ushort4(*(const device packed_ushort4*)(p + 8u)));
        return uint4(lo.x, lo.y, hi.x, hi.y);
    }
    return moe_ld16(p, false);
}

template <bool ALIGN2>
inline uint3 moe_ld12_t(const device uchar* p) {
    if (is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16) {
        const device uint* q = (const device uint*)p;
        return uint3(q[0], q[1], q[2]);
    }
    if (ALIGN2) {
        const uint2 lo = as_type<uint2>(ushort4(*(const device packed_ushort4*)(p + 0u)));
        const uint  hi = as_type<uint>(ushort2(*(const device packed_ushort2*)(p + 8u)));
        return uint3(lo.x, lo.y, hi);
    }
    return moe_ld12(p, false);
}

template <bool ALIGN2>
inline uint2 moe_ld8_t(const device uchar* p) {
    if (is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16) return *(const device uint2*)p;
    if (ALIGN2) {
        return as_type<uint2>(ushort4(*(const device packed_ushort4*)p));
    }
    return moe_ld8(p, false);
}

template <bool ALIGN2>
inline uint moe_ld4_t(const device uchar* p) {
    if (is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16) return *(const device uint*)p;
    if (ALIGN2) {
        return as_type<uint>(ushort2(*(const device packed_ushort2*)p));
    }
    return moe_ld4(p, false);
}

inline float moe_bf(const device uchar* p) {
    if (is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16) {
        return as_type<float>(uint(*(const device ushort*)p) << 16u);
    }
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

inline float moe_dot32_f4(uint4 uq, const thread float4* xf) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    MOE_UNROLL for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        acc0 = fma(float4(h0.x, h1.x, h2.x, h3.x), xf[2u * t], acc0);
        acc1 = fma(float4(h0.y, h1.y, h2.y, h3.y), xf[2u * t + 1u], acc1);
    }
    const float4 s = acc0 + acc1;
    return (s.x + s.y) + (s.z + s.w);
}

// ============================================================================
// Reusable Zero-Swizzle Contiguous Q3 (3-bit half2-paired) & Q2 (2-bit) Helpers
// ============================================================================
// Q3 32-weight block = uint3 (12 B, zero bitplane merge for 30/32 weights, zero swizzle):
//   w0: pairs (q0,q1)..(q8,q9)   at shifts (0,16),(3,19),(6,22),(9,25),(12,28) + b15=q30[0], b31=q31[0]
//   w1: pairs (q10,q11)..(q18,q19) at same shifts                              + b15=q30[1], b31=q31[1]
//   w2: pairs (q20,q21)..(q28,q29) at same shifts                              + b15=q30[2], b31=q31[2]
// Q2 32-weight block = uint2 (8 B, zero swizzle):
//   w0: pairs (q0,q1)..(q14,q15)  at shifts (0,16),(2,18),..,(14,30)
//   w1: pairs (q16,q17)..(q30,q31) at same shifts
inline float moe_dot32_q3(uint3 uq, const thread half4* xv) {
    const uint w0 = uq.x, w1 = uq.y, w2 = uq.z;
    const half2 c1024 = half2(1024.0h);
    // Stream word-by-word to minimize live VGPR pressure (2 half2s live instead of 16):
    half2 p0 = as_type<half2>(( w0         & 0x00070007u) | 0x64006400u) - c1024;
    half2 p1 = as_type<half2>(((w0 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
    float4 a0 = float4(half4(p0, p1)) * float4(xv[0]);
    p0 = as_type<half2>(((w0 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
    p1 = as_type<half2>(((w0 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
    float4 a1 = float4(half4(p0, p1)) * float4(xv[1]);
    p0 = as_type<half2>(((w0 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
    p1 = as_type<half2>(( w1         & 0x00070007u) | 0x64006400u) - c1024;
    a0 = fma(float4(half4(p0, p1)), float4(xv[2]), a0);
    p0 = as_type<half2>(((w1 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
    p1 = as_type<half2>(((w1 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
    a1 = fma(float4(half4(p0, p1)), float4(xv[3]), a1);
    p0 = as_type<half2>(((w1 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
    p1 = as_type<half2>(((w1 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
    a0 = fma(float4(half4(p0, p1)), float4(xv[4]), a0);
    p0 = as_type<half2>(( w2         & 0x00070007u) | 0x64006400u) - c1024;
    p1 = as_type<half2>(((w2 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
    a1 = fma(float4(half4(p0, p1)), float4(xv[5]), a1);
    p0 = as_type<half2>(((w2 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
    p1 = as_type<half2>(((w2 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
    a0 = fma(float4(half4(p0, p1)), float4(xv[6]), a0);
    p0 = as_type<half2>(((w2 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
    const uint hi30 = ((w0 >> 15u) & 0x00010001u) | ((w1 >> 14u) & 0x00020002u) | ((w2 >> 13u) & 0x00040004u);
    p1 = as_type<half2>(hi30 | 0x64006400u) - c1024;
    a1 = fma(float4(half4(p0, p1)), float4(xv[7]), a1);
    const float4 s = a0 + a1;
    return (s.x + s.y) + (s.z + s.w);
}

inline float moe_dot32_q3_f4(uint3 uq, const thread float4* xf) {
    const uint w0 = uq.x, w1 = uq.y, w2 = uq.z;
    const half2 c1024 = half2(1024.0h);
    const half2 p0  = as_type<half2>(( w0         & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p1  = as_type<half2>(((w0 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p2  = as_type<half2>(((w0 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p3  = as_type<half2>(((w0 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p4  = as_type<half2>(((w0 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p5  = as_type<half2>(( w1         & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p6  = as_type<half2>(((w1 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p7  = as_type<half2>(((w1 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p8  = as_type<half2>(((w1 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p9  = as_type<half2>(((w1 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p10 = as_type<half2>(( w2         & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p11 = as_type<half2>(((w2 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p12 = as_type<half2>(((w2 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p13 = as_type<half2>(((w2 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
    const half2 p14 = as_type<half2>(((w2 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
    const uint hi30 = ((w0 >> 15u) & 0x00010001u) | ((w1 >> 14u) & 0x00020002u) | ((w2 >> 13u) & 0x00040004u);
    const half2 p15 = as_type<half2>(hi30 | 0x64006400u) - c1024;
    float4 a0 = float4(half4(p0,  p1))  * xf[0];
    float4 a1 = float4(half4(p2,  p3))  * xf[1];
    a0 = fma(float4(half4(p4,  p5)),  xf[2], a0);
    a1 = fma(float4(half4(p6,  p7)),  xf[3], a1);
    a0 = fma(float4(half4(p8,  p9)),  xf[4], a0);
    a1 = fma(float4(half4(p10, p11)), xf[5], a1);
    a0 = fma(float4(half4(p12, p13)), xf[6], a0);
    a1 = fma(float4(half4(p14, p15)), xf[7], a1);
    const float4 s = a0 + a1;
    return (s.x + s.y) + (s.z + s.w);
}

inline float moe_dot16_q2(uint lo2, const thread half4* xv) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = as_type<half2>(( lo2         & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p1 = as_type<half2>(((lo2 >> 2u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p2 = as_type<half2>(((lo2 >> 4u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p3 = as_type<half2>(((lo2 >> 6u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p4 = as_type<half2>(((lo2 >> 8u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p5 = as_type<half2>(((lo2 >> 10u) & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p6 = as_type<half2>(((lo2 >> 12u) & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p7 = as_type<half2>(((lo2 >> 14u) & 0x00030003u) | 0x64006400u) - c1024;
    float4 a0 = float4(half4(p0, p1)) * float4(xv[0]);
    float4 a1 = float4(half4(p2, p3)) * float4(xv[1]);
    a0 = fma(float4(half4(p4, p5)), float4(xv[2]), a0);
    a1 = fma(float4(half4(p6, p7)), float4(xv[3]), a1);
    const float4 s = a0 + a1;
    return (s.x + s.y) + (s.z + s.w);
}

inline float moe_dot32_q2(uint2 uq, const thread half4* xv) {
    return moe_dot16_q2(uq.x, xv) + moe_dot16_q2(uq.y, xv + 4);
}

inline float moe_dot16_q2_f4(uint lo2, const thread float4* xf) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = as_type<half2>(( lo2         & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p1 = as_type<half2>(((lo2 >> 2u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p2 = as_type<half2>(((lo2 >> 4u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p3 = as_type<half2>(((lo2 >> 6u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p4 = as_type<half2>(((lo2 >> 8u)  & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p5 = as_type<half2>(((lo2 >> 10u) & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p6 = as_type<half2>(((lo2 >> 12u) & 0x00030003u) | 0x64006400u) - c1024;
    const half2 p7 = as_type<half2>(((lo2 >> 14u) & 0x00030003u) | 0x64006400u) - c1024;
    float4 a0 = float4(half4(p0, p1)) * xf[0];
    float4 a1 = float4(half4(p2, p3)) * xf[1];
    a0 = fma(float4(half4(p4, p5)), xf[2], a0);
    a1 = fma(float4(half4(p6, p7)), xf[3], a1);
    const float4 s = a0 + a1;
    return (s.x + s.y) + (s.z + s.w);
}

inline float moe_dot32_q2_f4(uint2 uq, const thread float4* xf) {
    return moe_dot16_q2_f4(uq.x, xf) + moe_dot16_q2_f4(uq.y, xf + 4);
}

inline void moe_dequant16_q2(uint lo2, half2 sc2, half2 bi2, threadgroup half4* dst) {
    const half2 c1024 = half2(1024.0h);
    const half2 p0 = fma(as_type<half2>(( lo2         & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p1 = fma(as_type<half2>(((lo2 >> 2u)  & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p2 = fma(as_type<half2>(((lo2 >> 4u)  & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p3 = fma(as_type<half2>(((lo2 >> 6u)  & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p4 = fma(as_type<half2>(((lo2 >> 8u)  & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p5 = fma(as_type<half2>(((lo2 >> 10u) & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p6 = fma(as_type<half2>(((lo2 >> 12u) & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p7 = fma(as_type<half2>(((lo2 >> 14u) & 0x00030003u) | 0x64006400u) - c1024, sc2, bi2);
    dst[0] = half4(p0, p1);
    dst[1] = half4(p2, p3);
    dst[2] = half4(p4, p5);
    dst[3] = half4(p6, p7);
}

inline void moe_dequant32_q3(uint3 uq, half sc, half bi, threadgroup half4* dst) {
    const uint w0 = uq.x, w1 = uq.y, w2 = uq.z;
    const half2 c1024 = half2(1024.0h), sc2 = half2(sc), bi2 = half2(bi);
    const half2 p0  = fma(as_type<half2>(( w0         & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p1  = fma(as_type<half2>(((w0 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p2  = fma(as_type<half2>(((w0 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p3  = fma(as_type<half2>(((w0 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p4  = fma(as_type<half2>(((w0 >> 12u) & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p5  = fma(as_type<half2>(( w1         & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p6  = fma(as_type<half2>(((w1 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p7  = fma(as_type<half2>(((w1 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p8  = fma(as_type<half2>(((w1 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p9  = fma(as_type<half2>(((w1 >> 12u) & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p10 = fma(as_type<half2>(( w2         & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p11 = fma(as_type<half2>(((w2 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p12 = fma(as_type<half2>(((w2 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p13 = fma(as_type<half2>(((w2 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const half2 p14 = fma(as_type<half2>(((w2 >> 12u) & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
    const uint hi30 = ((w0 >> 15u) & 0x00010001u) | ((w1 >> 14u) & 0x00020002u) | ((w2 >> 13u) & 0x00040004u);
    const half2 p15 = fma(as_type<half2>(hi30 | 0x64006400u) - c1024, sc2, bi2);
    dst[0] = half4(p0,  p1);
    dst[1] = half4(p2,  p3);
    dst[2] = half4(p4,  p5);
    dst[3] = half4(p6,  p7);
    dst[4] = half4(p8,  p9);
    dst[5] = half4(p10, p11);
    dst[6] = half4(p12, p13);
    dst[7] = half4(p14, p15);
}

inline void moe_dequant32_q2(uint2 uq, half sc, half bi, threadgroup half4* dst) {
    const half2 sc2 = half2(sc), bi2 = half2(bi);
    moe_dequant16_q2(uq.x, sc2, bi2, dst);
    moe_dequant16_q2(uq.y, sc2, bi2, dst + 4);
}

inline void moe_dequant32_q4(uint4 uq, half sc, half bi, threadgroup half4* dst) {
    const half2 sc2 = half2(sc), bi2 = half2(bi);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    MOE_UNROLL for (uint w = 0u; w < 4u; ++w) {
        const uint u = ws[w];
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        dst[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x);
        dst[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

inline void moe_dequant16_q4(uint2 uq, half sc, half bi, threadgroup half4* dst) {
    const half2 sc2 = half2(sc), bi2 = half2(bi);
    MOE_UNROLL for (uint w = 0u; w < 2u; ++w) {
        const uint u = (w == 0u) ? uq.x : uq.y;
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        dst[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x);
        dst[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

// Unified bit-width-dispatched helpers (ebits in {2, 3, 4}; compile-time folded when ebits is constant):
template <bool ALIGN2>
inline float moe_dot32_bits_t(const device uchar* p, uint ebits, const thread half4* xv) {
    if (ebits == 4u) return moe_dot32(moe_ld16_t<ALIGN2>(p), xv);
    if (ebits == 3u) return moe_dot32_q3(moe_ld12_t<ALIGN2>(p), xv);
    return moe_dot32_q2(moe_ld8_t<ALIGN2>(p), xv);
}

template <bool ALIGN2>
inline float moe_dot32_bits_f4_t(const device uchar* p, uint ebits, const thread float4* xf) {
    if (ebits == 4u) return moe_dot32_f4(moe_ld16_t<ALIGN2>(p), xf);
    if (ebits == 3u) return moe_dot32_q3_f4(moe_ld12_t<ALIGN2>(p), xf);
    return moe_dot32_q2_f4(moe_ld8_t<ALIGN2>(p), xf);
}

inline void moe_dequant32_bits(const device uchar* p, uint ebits, bool a16, half sc, half bi, threadgroup half4* dst) {
    if (ebits == 4u)      moe_dequant32_q4(moe_ld16(p, a16), sc, bi, dst);
    else if (ebits == 3u) moe_dequant32_q3(moe_ld12(p, a16), sc, bi, dst);
    else                  moe_dequant32_q2(moe_ld8(p, a16),  sc, bi, dst);
}

inline void moe_dequant16_bits(const device uchar* blk32_p, uint half_idx, uint ebits, bool a16, half sc, half bi, threadgroup half4* dst) {
    if (ebits == 4u) {
        moe_dequant16_q4(moe_ld8(blk32_p + half_idx * 8u, a16), sc, bi, dst);
    } else if (ebits == 3u) {
        const half2 c1024 = half2(1024.0h), sc2 = half2(sc), bi2 = half2(bi);
        if (half_idx == 0u) {
            const uint2 w01 = moe_ld8(blk32_p, a16);
            const uint w0 = w01.x, w1 = w01.y;
            const half2 p0 = fma(as_type<half2>(( w0         & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p1 = fma(as_type<half2>(((w0 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p2 = fma(as_type<half2>(((w0 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p3 = fma(as_type<half2>(((w0 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p4 = fma(as_type<half2>(((w0 >> 12u) & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p5 = fma(as_type<half2>(( w1         & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p6 = fma(as_type<half2>(((w1 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p7 = fma(as_type<half2>(((w1 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            dst[0] = half4(p0, p1); dst[1] = half4(p2, p3);
            dst[2] = half4(p4, p5); dst[3] = half4(p6, p7);
        } else {
            const uint3 uq = moe_ld12(blk32_p, a16);
            const uint w0 = uq.x, w1 = uq.y, w2 = uq.z;
            const half2 p8  = fma(as_type<half2>(((w1 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p9  = fma(as_type<half2>(((w1 >> 12u) & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p10 = fma(as_type<half2>(( w2         & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p11 = fma(as_type<half2>(((w2 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p12 = fma(as_type<half2>(((w2 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p13 = fma(as_type<half2>(((w2 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const half2 p14 = fma(as_type<half2>(((w2 >> 12u) & 0x00070007u) | 0x64006400u) - c1024, sc2, bi2);
            const uint hi30 = ((w0 >> 15u) & 0x00010001u) | ((w1 >> 14u) & 0x00020002u) | ((w2 >> 13u) & 0x00040004u);
            const half2 p15 = fma(as_type<half2>(hi30 | 0x64006400u) - c1024, sc2, bi2);
            dst[0] = half4(p8,  p9);  dst[1] = half4(p10, p11);
            dst[2] = half4(p12, p13); dst[3] = half4(p14, p15);
        }
    } else {
        const uint lo2 = moe_ld4(blk32_p + half_idx * 4u, a16);
        moe_dequant16_q2(lo2, half2(sc), half2(bi), dst);
    }
}

// Fast 64-weight group dot (2x 32w blocks) using 8B/16B vectorized coalesced loads when aligned16:
template <bool ALIGN2>
inline float moe_dot64_bits_t(const device uchar* p, uint ebits, const thread half4* xv) {
    const bool a16 = is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16;
    if (moe_routed_bits() == 4u) {
        return moe_dot32(moe_ld16_t<ALIGN2>(p), xv) + moe_dot32(moe_ld16_t<ALIGN2>(p + 16u), xv + 8);
    }
    if (ebits == 3u) {
        if (a16) {
            // 64 weights = 24 bytes = 3x 64-bit aligned uint2 loads (1.5 loads per 32w)!
            const device uint2* p2 = (const device uint2*)p;
            const uint2 a = p2[0], b = p2[1], c = p2[2];
            return moe_dot32_q3(uint3(a.x, a.y, b.x), xv) + moe_dot32_q3(uint3(b.y, c.x, c.y), xv + 8);
        }
        return moe_dot32_q3(moe_ld12_t<ALIGN2>(p), xv) + moe_dot32_q3(moe_ld12_t<ALIGN2>(p + 12u), xv + 8);
    }
    // Q2: 64 weights = 16 bytes = 1 single 128-bit uint4 load!
    const uint4 q2_64 = moe_ld16_t<ALIGN2>(p);
    return moe_dot32_q2(q2_64.xy, xv) + moe_dot32_q2(q2_64.zw, xv + 8);
}

inline const device uchar* moe_routed_expert_ptr(
    const device uchar* W_base, const device uint* META, uint e, ulong out_dim, uint in_dim, thread uint& ebits
) {
    const uint rb = moe_routed_bits();
    if (rb == 25u) {
        const uint m = META[e];
        ebits = m & 0xFu;
        return W_base + (ulong(m >> 4u) << 4u);
    }
    ebits = rb;
    const ulong ew = out_dim * ulong(in_dim >> 5u) * ulong(rb * 4u);
    return W_base + ulong(e) * ew;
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
    const bool is_g32 = is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u);
    const uint D = FC_MOE_D, E = FC_MOE_E, K = FC_MOE_K, EPL = E >> 5u, G = is_g32 ? (D >> 5u) : (D >> 6u);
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
    if (is_g32) {
        for (uint g = lane; g < G; g += 32u) {
            const uint4 q0 = moe_ld16(SW + g * 16u, FC_MOE_ALIGNED16);
            const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
            const device half4* xp = (const device half4*)(X + ulong(m) * D + g * 32u);
            half4 xv[8];
            float xs = 0.0f;
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j];
                xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            acc += sc * moe_dot32(q0, xv) + bi * xs;
        }
    } else {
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
    const device uint* META_G [[buffer(16)]], const device uint* META_U [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint R = 2u;
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, NBLK = D >> 5u;
    const uint slot = tgid.y, S = rt.M * KT;
    const bool sh = slot >= S;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint G = is_g32 ? (D >> 5u) : (D >> 6u);
    const ulong ES = ulong(I) * G * 2u;
    const uint m = sh ? (slot - S) : (slot / KT), e = sh ? 0u : IDX[slot];
    uint ebits_g = 4u, ebits_u = 4u;
    const device uchar* W_G = sh ? WSG : moe_routed_expert_ptr(WG, META_G, e, ulong(I), D, ebits_g);
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : moe_routed_expert_ptr(WU, META_U, e, ulong(I), D, ebits_u);
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const ulong row_b_g = ulong(NBLK) * ulong(ebits_g * 4u);
    const ulong row_b_u = ulong(NBLK) * ulong(ebits_u * 4u);

    const uint o0 = (tgid.x * 4u + sg) * R;
    const device half* xr = X + ulong(m) * D;
    float ag[R] = {0.0f, 0.0f}, au[R] = {0.0f, 0.0f};
    for (uint blk = lane; blk < NBLK; blk += 32u) {
        const uint g = is_g32 ? blk : (blk >> 1u);
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(xr + blk * 32u);
        MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 h = xp[j]; xv[j] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        MOE_UNROLL for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            const float dg = moe_dot32_bits_t<false>(W_G + o * row_b_g + ulong(blk) * (ebits_g * 4u), ebits_g, xv);
            const float du = moe_dot32_bits_t<false>(W_U + o * row_b_u + ulong(blk) * (ebits_u * 4u), ebits_u, xv);
            ag[r] = fma(scg, dg, fma(big, xs, ag[r]));
            au[r] = fma(scu, du, fma(biu, xs, au[r]));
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
    const device uint* META_D [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool sh_g32 = moe_sh_is_g32(), r_g32 = moe_r_is_g32();
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, NBLK = I >> 5u;
    const uint G_sh = sh_g32 ? (I >> 5u) : (I >> 6u), G_r = r_g32 ? (I >> 5u) : (I >> 6u);
    const uint LPR = I >> 5u, RPP = 32u / LPR, R_EFF = max(2u, RPP), NP = R_EFF / RPP;
    const ulong ES_r = ulong(D) * G_r * 2u;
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
        uint ebits = 4u;
        const device uchar* W_D = sh ? WSD : moe_routed_expert_ptr(WD, META_D, e, ulong(D), I, ebits);
        const device uchar* S_D = sh ? SSD : SD + ulong(e) * ES_r;
        const device uchar* B_D = sh ? BSD : BD + ulong(e) * ES_r;
        const bool g32_e = sh ? sh_g32 : r_g32;
        const uint G_e = sh ? G_sh : G_r;
        const uint gh = g32_e ? hl : (hl >> 1u);
        const ulong row_b = ulong(NBLK) * ulong(ebits * 4u);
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
                const float sc = moe_bf(S_D + (o * G_e + gh) * 2u), bi = moe_bf(B_D + (o * G_e + gh) * 2u);
                const float dp = moe_dot32_bits_t<false>(W_D + o * row_b + ulong(hl) * (ebits * 4u), ebits, xv);
                acc[p] = fma(wj, fma(sc, dp, bi * xs), acc[p]);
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

template [[host_name("tfc_moe_dn1_np1_s4608")]] kernel void tfc_moe_dn1_impl<1u, 4608u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dn1_np1")]] kernel void tfc_moe_dn1_impl<1u, 12288u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dn1_np2")]] kernel void tfc_moe_dn1_impl<2u, 12288u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);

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
    const device uint* META_G [[buffer(18)]], const device uint* META_U [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BK = 32u, BNW = 64u;
    const uint KD = FC_MOE_D, N = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, NBLK = KD >> 5u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * BNW;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint G = is_g32 ? (KD >> 5u) : (KD >> 6u);
    const ulong ES = ulong(N) * G * 2u;
    uint ebits_g = 4u, ebits_u = 4u;
    const device uchar* W_G = sh ? WSG : moe_routed_expert_ptr(WG, META_G, e, ulong(N), KD, ebits_g);
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : moe_routed_expert_ptr(WU, META_U, e, ulong(N), KD, ebits_u);
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const bool is_u = tid >= BNW;
    const uint ebits = is_u ? ebits_u : ebits_g;
    const device uchar* W_ = is_u ? W_U : W_G;
    const device uchar* S_ = is_u ? S_U : S_G;
    const device uchar* B_ = is_u ? B_U : B_G;
    const ulong wrow = n0 + (tid % BNW);
    const ulong blk_b = ulong(ebits * 4u);
    const device uchar* wp = W_ + wrow * (ulong(NBLK) * blk_b);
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

    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa = aok ? *(const device uint4*)ap : uint4(0u);
    { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); moe_dequant32_bits(wp, ebits, FC_MOE_ALIGNED16, half(sc), half(bi), d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        if (is_g32) {
            sc = moe_bf(sp + (k1 >> 5u) * 2u);
            bi = moe_bf(bp + (k1 >> 5u) * 2u);
        }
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
        { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); moe_dequant32_bits(wp + ulong(k1 >> 5u) * blk_b, ebits, FC_MOE_ALIGNED16, half(sc), half(bi), d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            const uint g2 = is_g32 ? (k2 >> 5u) : (k2 >> 6u);
            sc = moe_bf(sp + g2 * 2u);
            bi = moe_bf(bp + g2 * 2u);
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
            { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); moe_dequant32_bits(wp + ulong(k2 >> 5u) * blk_b, ebits, FC_MOE_ALIGNED16, half(sc), half(bi), d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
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
    const device uint* META_D [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    constexpr uint BM = 32u, BK = 32u, BNW = 128u;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, NBLK = KD >> 5u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * BNW;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint G = is_g32 ? (KD >> 5u) : (KD >> 6u);
    const ulong ES = ulong(N) * G * 2u;
    uint ebits = 4u;
    const device uchar* W_ = sh ? WSD : moe_routed_expert_ptr(WD, META_D, e, ulong(N), KD, ebits);
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const ulong wrow = n0 + tid;
    const ulong blk_b = ulong(ebits * 4u);
    const device uchar* wp = W_ + wrow * (ulong(NBLK) * blk_b);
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

    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa = aok ? *(const device uint4*)ap : uint4(0u);
    { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); moe_dequant32_bits(wp, ebits, FC_MOE_ALIGNED16, half(sc), half(bi), d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        if (is_g32) {
            sc = moe_bf(sp + (k1 >> 5u) * 2u);
            bi = moe_bf(bp + (k1 >> 5u) * 2u);
        }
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
        { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); moe_dequant32_bits(wp + ulong(k1 >> 5u) * blk_b, ebits, FC_MOE_ALIGNED16, half(sc), half(bi), d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            const uint g2 = is_g32 ? (k2 >> 5u) : (k2 >> 6u);
            sc = moe_bf(sp + g2 * 2u);
            bi = moe_bf(bp + g2 * 2u);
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
            { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); moe_dequant32_bits(wp + ulong(k2 >> 5u) * blk_b, ebits, FC_MOE_ALIGNED16, half(sc), half(bi), d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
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
#define MOE_T64_STORE_BITS(ST, BLK_IDX) do { \
    threadgroup half4* d = (threadgroup half4*)(&sB[(ST)][lr][lc]); \
    moe_dequant16_bits(wp + ulong(BLK_IDX) * blk_b, half_idx, ebits, FC_MOE_ALIGNED16, half(sc), half(bi), d); \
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
    const device uint* META_G [[buffer(18)]], const device uint* META_U [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint KD = FC_MOE_D, N = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, NBLK = KD >> 5u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint G = is_g32 ? (KD >> 5u) : (KD >> 6u);
    const ulong ES = ulong(N) * G * 2u;
    uint ebits_g = 4u, ebits_u = 4u;
    const device uchar* W_G = sh ? WSG : moe_routed_expert_ptr(WG, META_G, e, ulong(N), KD, ebits_g);
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : moe_routed_expert_ptr(WU, META_U, e, ulong(N), KD, ebits_u);
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const uint lr = tid >> 1u, half_idx = tid & 1u, lc = half_idx * 16u;
    const bool is_u = lr >= 32u;
    const uint ebits = is_u ? ebits_u : ebits_g;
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
    const ulong blk_b = ulong(ebits * 4u);
    const device uchar* wp = W_ + wrow * (ulong(NBLK) * blk_b);
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
    const uint nrb = (cnt > sg_m) ? min(4u, (cnt - sg_m + 7u) >> 3u) : 0u;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
    MOE_T64_STORE_BITS(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        if (is_g32) {
            sc = moe_bf(sp + (k1 >> 5u) * 2u);
            bi = moe_bf(bp + (k1 >> 5u) * 2u);
        }
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        MOE_T64_COMPUTE(0u, sg_n + (j & 1u) * 8u + (j >> 1u) * 32u);
        MOE_T64_STORE_BITS(1u, k1 >> 5u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            const uint g2 = is_g32 ? (k2 >> 5u) : (k2 >> 6u);
            sc = moe_bf(sp + g2 * 2u);
            bi = moe_bf(bp + g2 * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        MOE_T64_COMPUTE(1u, sg_n + (j & 1u) * 8u + (j >> 1u) * 32u);
        if (nxt) {
            MOE_T64_STORE_BITS(0u, k2 >> 5u);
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
    const device uint* META_D [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, NBLK = KD >> 5u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint G = is_g32 ? (KD >> 5u) : (KD >> 6u);
    const ulong ES = ulong(N) * G * 2u;
    uint ebits = 4u;
    const device uchar* W_ = sh ? WSD : moe_routed_expert_ptr(WD, META_D, e, ulong(N), KD, ebits);
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const uint lr = tid >> 1u, half_idx = tid & 1u, lc = half_idx * 16u;
    const ulong wrow = tgid.x * 64u + lr;
    const bool aok = lr < cnt;
    const device half* ap = MID + ulong(aok ? (p0 + lr) : p0) * KD + lc;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const ulong blk_b = ulong(ebits * 4u);
    const device uchar* wp = W_ + wrow * (ulong(NBLK) * blk_b);
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
    const uint nrb = (cnt > sg_m) ? min(4u, (cnt - sg_m + 7u) >> 3u) : 0u;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
    MOE_T64_STORE_BITS(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        if (is_g32) {
            sc = moe_bf(sp + (k1 >> 5u) * 2u);
            bi = moe_bf(bp + (k1 >> 5u) * 2u);
        }
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        MOE_T64_COMPUTE(0u, sg_n + 8u * j);
        MOE_T64_STORE_BITS(1u, k1 >> 5u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            const uint g2 = is_g32 ? (k2 >> 5u) : (k2 >> 6u);
            sc = moe_bf(sp + g2 * 2u);
            bi = moe_bf(bp + g2 * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        MOE_T64_COMPUTE(1u, sg_n + 8u * j);
        if (nxt) {
            MOE_T64_STORE_BITS(0u, k2 >> 5u);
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
#undef MOE_T64_STORE_BITS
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
    const device uint* META_G [[buffer(18)]], const device uint* META_U [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint R = 2u, MR = 8u;
    const uint D = FC_MOE_D, I = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, NBLK = D >> 5u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, S = rt.M * KT;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint G = is_g32 ? (D >> 5u) : (D >> 6u);
    const ulong ES = ulong(I) * G * 2u;
    uint ebits_g = 4u, ebits_u = 4u;
    const device uchar* W_G = sh ? WSG : moe_routed_expert_ptr(WG, META_G, e, ulong(I), D, ebits_g);
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : moe_routed_expert_ptr(WU, META_U, e, ulong(I), D, ebits_u);
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const ulong row_b_g = ulong(NBLK) * ulong(ebits_g * 4u);
    const ulong row_b_u = ulong(NBLK) * ulong(ebits_u * 4u);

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

    for (uint blk = lane; blk < NBLK; blk += 32u) {
        const uint g = is_g32 ? blk : (blk >> 1u);
        uint4 qg[R], qu[R];
        float scg[R], big[R], scu[R], biu[R];
        MOE_UNROLL for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            if (ebits_g == 4u) qg[r] = moe_ld16(W_G + o * row_b_g + ulong(blk) * 16u, FC_MOE_ALIGNED16);
            else if (ebits_g == 3u) { const uint3 t3 = moe_ld12(W_G + o * row_b_g + ulong(blk) * 12u, FC_MOE_ALIGNED16); qg[r] = uint4(t3.x, t3.y, t3.z, 0u); }
            else { const uint2 t2 = moe_ld8(W_G + o * row_b_g + ulong(blk) * 8u, FC_MOE_ALIGNED16); qg[r] = uint4(t2.x, t2.y, 0u, 0u); }
            if (ebits_u == 4u) qu[r] = moe_ld16(W_U + o * row_b_u + ulong(blk) * 16u, FC_MOE_ALIGNED16);
            else if (ebits_u == 3u) { const uint3 t3 = moe_ld12(W_U + o * row_b_u + ulong(blk) * 12u, FC_MOE_ALIGNED16); qu[r] = uint4(t3.x, t3.y, t3.z, 0u); }
            else { const uint2 t2 = moe_ld8(W_U + o * row_b_u + ulong(blk) * 8u, FC_MOE_ALIGNED16); qu[r] = uint4(t2.x, t2.y, 0u, 0u); }
            scg[r] = moe_bf(S_G + (o * G + g) * 2u); big[r] = moe_bf(B_G + (o * G + g) * 2u);
            scu[r] = moe_bf(S_U + (o * G + g) * 2u); biu[r] = moe_bf(B_U + (o * G + g) * 2u);
        }
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < cnt) {
                float4 xf[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(xr[m] + blk * 32u);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    const float4 fv = float4(xp[j]);
                    xf[j] = fv;
                    xs += (fv.x + fv.y) + (fv.z + fv.w);
                }
                MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                    const float dg = (ebits_g == 4u) ? moe_dot32_f4(qg[r], xf)
                                   : ((ebits_g == 3u) ? moe_dot32_q3_f4(qg[r].xyz, xf) : moe_dot32_q2_f4(qg[r].xy, xf));
                    const float du = (ebits_u == 4u) ? moe_dot32_f4(qu[r], xf)
                                   : ((ebits_u == 3u) ? moe_dot32_q3_f4(qu[r].xyz, xf) : moe_dot32_q2_f4(qu[r].xy, xf));
                    ag[r][m] = fma(scg[r], dg, fma(big[r], xs, ag[r][m]));
                    au[r][m] = fma(scu[r], du, fma(biu[r], xs, au[r][m]));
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
    const device uint* META_D [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    constexpr uint MR = 8u;
    const uint D = FC_MOE_D, I = FC_MOE_I, E = FC_MOE_E, NBLK = I >> 5u;
    const uint LPR = I >> 5u, RPP = 32u / LPR, R_EFF = max(4u, RPP), NP = R_EFF / RPP;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint G = is_g32 ? (I >> 5u) : (I >> 6u);
    const ulong ES = ulong(D) * G * 2u;
    uint ebits = 4u;
    const device uchar* W_D = sh ? WSD : moe_routed_expert_ptr(WD, META_D, e, ulong(D), I, ebits);
    const device uchar* S_D = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_D = sh ? BSD : BD + ulong(e) * ES;
    const ulong row_b = ulong(NBLK) * ulong(ebits * 4u);

    threadgroup half smid[SMID_CAP];
    for (uint i = tid; i < cnt * (I >> 3u); i += 128u)
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + ulong(p0) * I + i * 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * 4u + sg) * R_EFF;
    uint4 uq[NP_CAP];
    float sc[NP_CAP], bi[NP_CAP];
    const uint gh = is_g32 ? hl : (hl >> 1u);
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
        if (p < NP) {
            const ulong o = ob + p * RPP + sub;
            if (ebits == 4u) uq[p] = moe_ld16(W_D + o * row_b + ulong(hl) * 16u, FC_MOE_ALIGNED16);
            else if (ebits == 3u) { const uint3 t3 = moe_ld12(W_D + o * row_b + ulong(hl) * 12u, FC_MOE_ALIGNED16); uq[p] = uint4(t3.x, t3.y, t3.z, 0u); }
            else { const uint2 t2 = moe_ld8(W_D + o * row_b + ulong(hl) * 8u, FC_MOE_ALIGNED16); uq[p] = uint4(t2.x, t2.y, 0u, 0u); }
            sc[p] = moe_bf(S_D + (o * G + gh) * 2u);
            bi[p] = moe_bf(B_D + (o * G + gh) * 2u);
        } else {
            uq[p] = uint4(0u); sc[p] = 0.0f; bi[p] = 0.0f;
        }
    }
    float acc[NP_CAP][MR];
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p)
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) acc[p][m] = 0.0f;
    MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
        if (m < cnt) {
            float4 xf[8];
            float xs = 0.0f;
            const threadgroup half4* xp = (const threadgroup half4*)(smid + m * I + hl * 32u);
            MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
                const float4 fv = float4(xp[t]);
                xf[t] = fv;
                xs += (fv.x + fv.y) + (fv.z + fv.w);
            }
            MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
                if (p < NP) {
                    const float dp = (ebits == 4u) ? moe_dot32_f4(uq[p], xf)
                                   : ((ebits == 3u) ? moe_dot32_q3_f4(uq[p].xyz, xf) : moe_dot32_q2_f4(uq[p].xy, xf));
                    acc[p][m] = fma(sc[p], dp, bi[p] * xs);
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

template [[host_name("tfc_moe_dnv_np1_s4096")]] kernel void tfc_moe_dnv_impl<1u, 4096u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np2_s4096")]] kernel void tfc_moe_dnv_impl<2u, 4096u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np1")]] kernel void tfc_moe_dnv_impl<1u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np2")]] kernel void tfc_moe_dnv_impl<2u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np4")]] kernel void tfc_moe_dnv_impl<4u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, const device uint*, uint2, uint, uint, uint);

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

// ============================================================================
// 8. Qwen4 Decode Fused MoE (M = 1..8) with HyperConnections Inject Epilogue
// ============================================================================
inline uint4 moe_ld16u(const device uchar* p) {
    const bool a16 = is_function_constant_defined(FC_MOE_ALIGNED16) ? FC_MOE_ALIGNED16 : false;
    return moe_ld16(p, a16);
}
inline uint2 moe_ld8u(const device uchar* p) {
    const bool a16 = is_function_constant_defined(FC_MOE_ALIGNED16) ? FC_MOE_ALIGNED16 : false;
    return moe_ld8(p, a16);
}
template <bool ALIGN2>
inline float moe_bf_t(const device uchar* p) {
    if (ALIGN2 || (is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16)) {
        return as_type<float>(uint(*(const device ushort*)p) << 16u);
    }
    return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16u);
}

template <bool ALIGN2>
kernel void tfc_q4d_moe_router1_impl(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const bool is_g32 = is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u);
    const uint D = FC_MOE_D, E = FC_MOE_E, G = is_g32 ? (D >> 5u) : (D >> 6u), KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 2u;
    if (tgid > R_TGS) {
        const ulong o = (tgid - R_TGS - 1u) * 4u + sg;
        float ag = 0.0f, au = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = is_g32 ? (wi >> 2u) : (wi >> 3u);
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(X + wi * 8u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            const uint4 qg = moe_ld16_t<ALIGN2>(W_G + (o * KW + wi) * 4u), qu = moe_ld16_t<ALIGN2>(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf_t<ALIGN2>(S_G + (o * G + g) * 2u), big = moe_bf_t<ALIGN2>(B_G + (o * G + g) * 2u);
            const float scu = moe_bf_t<ALIGN2>(S_U + (o * G + g) * 2u), biu = moe_bf_t<ALIGN2>(B_U + (o * G + g) * 2u);
            ag = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag));
            au = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au));
        }
        const float gv = simd_sum(ag), uv = simd_sum(au);
        if (lane == 0u) MID[(ulong)KT * I + o] = tfc_clamp_h(moe_silu(gv) * uv);
        return;
    }
    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc = 0.0f;
        if (is_g32) {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                const device half4* xp = (const device half4*)(X + g * 32u);
                half4 xv[8];
                float xs = 0.0f;
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    const half4 h = xp[j]; xv[j] = h;
                    xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                }
                acc += sc * moe_dot32(q0, xv) + bi * xs;
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 32u), q1 = moe_ld16_t<ALIGN2>(SW + g * 32u + 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                const device half4* xp = (const device half4*)(X + g * 64u);
                half4 xv[16];
                float xs = 0.0f;
                MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                    const half4 h = xp[j]; xv[j] = h;
                    xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                }
                acc += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
            }
        }
        const float z = simd_sum(acc);
        if (lane == 0u) SG[0] = 1.0f / (1.0f + precise::exp(-z));
        return;
    }
    const uint e = tgid * 4u + sg;
    const device uchar* wr = WR + (ulong)e * D * 2u;
    float acc = 0.0f;
    for (uint k = lane * 8u; k < D; k += 256u) {
        const uint4 wv = moe_ld16_t<ALIGN2>(wr + k * 2u);
        const uint4 xu = *(const device uint4*)(X + k);
        acc += moe_dot8bf(wv, xu);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) L[e] = v;
}

template [[host_name("tfc_q4d_moe_router1")]]    kernel void tfc_q4d_moe_router1_impl<false>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router1_a2")]] kernel void tfc_q4d_moe_router1_impl<true >(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);

template <bool ALIGN2>
kernel void tfc_q4d_moe_router_m2_impl(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rt;
    const bool is_g32 = is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u);
    const uint D = FC_MOE_D, E = FC_MOE_E, G = is_g32 ? (D >> 5u) : (D >> 6u), KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 2u;
    if (tgid > R_TGS) {
        const ulong o = (tgid - R_TGS - 1u) * 4u + sg;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = is_g32 ? (wi >> 2u) : (wi >> 3u);
            const uint4 qg = moe_ld16_t<ALIGN2>(W_G + (o * KW + wi) * 4u), qu = moe_ld16_t<ALIGN2>(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf_t<ALIGN2>(S_G + (o * G + g) * 2u), big = moe_bf_t<ALIGN2>(B_G + (o * G + g) * 2u);
            const float scu = moe_bf_t<ALIGN2>(S_U + (o * G + g) * 2u), biu = moe_bf_t<ALIGN2>(B_U + (o * G + g) * 2u);
            half4 xv0[8], xv1[8];
            float xs0 = 0.0f, xs1 = 0.0f;
            const device half4* xp0 = (const device half4*)(X + wi * 8u);
            const device half4* xp1 = (const device half4*)(X + D + wi * 8u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h0 = xp0[j]; xv0[j] = h0; xs0 += (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                const half4 h1 = xp1[j]; xv1[j] = h1; xs1 += (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
            }
            float dg0, dg1, du0, du1;
            tfc_dot32_q4_f16_m2(qg, xv0, xv1, dg0, dg1);
            tfc_dot32_q4_f16_m2(qu, xv0, xv1, du0, du1);
            ag0 = fma(scg, dg0, fma(big, xs0, ag0));
            ag1 = fma(scg, dg1, fma(big, xs1, ag1));
            au0 = fma(scu, du0, fma(biu, xs0, au0));
            au1 = fma(scu, du1, fma(biu, xs1, au1));
        }
        const float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        const float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            MID[(ulong)(2u * KT) * I + o] = tfc_clamp_h(moe_silu(gv0) * uv0);
            MID[(ulong)(2u * KT + 1u) * I + o] = tfc_clamp_h(moe_silu(gv1) * uv1);
        }
        return;
    }
    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (is_g32) {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                half4 xv0[8], xv1[8];
                float xs0 = 0.0f, xs1 = 0.0f;
                const device half4* xp0 = (const device half4*)(X + g * 32u);
                const device half4* xp1 = (const device half4*)(X + D + g * 32u);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    const half4 h0 = xp0[j]; xv0[j] = h0; xs0 += (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                    const half4 h1 = xp1[j]; xv1[j] = h1; xs1 += (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
                }
                float a0, a1;
                tfc_dot32_q4_f16_m2(q0, xv0, xv1, a0, a1);
                acc0 += sc * a0 + bi * xs0;
                acc1 += sc * a1 + bi * xs1;
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 32u), q1 = moe_ld16_t<ALIGN2>(SW + g * 32u + 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                half4 xv0[16], xv1[16];
                float xs0 = 0.0f, xs1 = 0.0f;
                const device half4* xp0 = (const device half4*)(X + g * 64u);
                const device half4* xp1 = (const device half4*)(X + D + g * 64u);
                MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                    const half4 h0 = xp0[j]; xv0[j] = h0; xs0 += (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                    const half4 h1 = xp1[j]; xv1[j] = h1; xs1 += (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
                }
                float a0, a1, b0, b1;
                tfc_dot32_q4_f16_m2(q0, xv0, xv1, a0, a1);
                tfc_dot32_q4_f16_m2(q1, xv0 + 8, xv1 + 8, b0, b1);
                acc0 += sc * (a0 + b0) + bi * xs0;
                acc1 += sc * (a1 + b1) + bi * xs1;
            }
        }
        const float z0 = simd_sum(acc0), z1 = simd_sum(acc1);
        if (lane == 0u) {
            SG[0] = 1.0f / (1.0f + precise::exp(-z0));
            SG[1] = 1.0f / (1.0f + precise::exp(-z1));
        }
        return;
    }
    const uint e = tgid * 4u + sg;
    const device uchar* wr = WR + (ulong)e * D * 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane * 8u; k < D; k += 256u) {
        const uint4 wv = moe_ld16_t<ALIGN2>(wr + k * 2u);
        acc0 += moe_dot8bf(wv, *(const device uint4*)(X + k));
        acc1 += moe_dot8bf(wv, *(const device uint4*)(X + D + k));
    }
    const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
    if (lane == 0u) { L[e] = v0; L[E + e] = v1; }
}

template [[host_name("tfc_q4d_moe_router_m2")]]    kernel void tfc_q4d_moe_router_m2_impl<false>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_m2_a2")]] kernel void tfc_q4d_moe_router_m2_impl<true >(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);

template <uint MR>
kernel void tfc_q4d_moe_router_m_impl(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint RT = 2u;
    const bool is_g32 = is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u);
    const uint D = FC_MOE_D, E = FC_MOE_E, KQ = D >> 2u, G = is_g32 ? (D >> 5u) : (D >> 6u), KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u;
    const uint M = rt.M;
    if (tgid > E / RT) {
        const ulong o = (tgid - E / RT - 1u) * 4u + sg;
        float ag[MR], au[MR];
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = is_g32 ? (wi >> 2u) : (wi >> 3u);
            const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                if (m < M) {
                    half4 xv[8];
                    float xs = 0.0f;
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + wi * 8u);
                    MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    ag[m] = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag[m]));
                    au[m] = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au[m]));
                }
            }
        }
        const ulong sh_base = (ulong)M * KT;
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
                if (lane == 0u) MID[(sh_base + m) * I + o] = tfc_clamp_h(moe_silu(gv) * uv);
            }
        }
        return;
    }
    if (tgid == E / RT) {
        if (sg != 0u) return;
        float acc[MR];
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) acc[m] = 0.0f;
        if (is_g32) {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    if (m < M) {
                        const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 32u);
                        half4 xv[8];
                        float xs = 0.0f;
                        MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                            const half4 h = xp[j]; xv[j] = h;
                            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                        }
                        acc[m] += sc * moe_dot32(q0, xv) + bi * xs;
                    }
                }
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    if (m < M) {
                        const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                        half4 xv[16];
                        float xs = 0.0f;
                        MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                            const half4 h = xp[j]; xv[j] = h;
                            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                        }
                        acc[m] += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
                    }
                }
            }
        }
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float z = simd_sum(acc[m]);
                if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
            }
        }
        return;
    }
    const uint e0 = tgid * RT;
    float acc[RT][MR];
    MOE_UNROLL for (uint r = 0u; r < RT; ++r) { MOE_UNROLL for (uint m = 0u; m < MR; ++m) acc[r][m] = 0.0f; }
    for (uint st = 0u; st < KQ / 256u; ++st) {
        const uint k = sg * KQ + st * 256u + lane * 8u;
        uint4 wv[RT];
        MOE_UNROLL for (uint r = 0u; r < RT; ++r) wv[r] = moe_ld16u(WR + ((ulong)(e0 + r) * D + k) * 2u);
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const uint4 xu = *(const device uint4*)(X + (ulong)m * D + k);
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
        if (m < M) L[(ulong)m * E + e0 + r] = (red[0][r][m] + red[1][r][m]) + (red[2][r][m] + red[3][r][m]);
    }
}

template [[host_name("tfc_q4d_moe_router_m3")]] kernel void tfc_q4d_moe_router_m_impl<3u>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_m4")]] kernel void tfc_q4d_moe_router_m_impl<4u>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_m8")]] kernel void tfc_q4d_moe_router_m_impl<8u>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_m16")]] kernel void tfc_q4d_moe_router_m_impl<16u>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint, uint);

template <bool ALIGN2>
kernel void tfc_q4d_moe_router_nb_impl(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const bool is_g32 = is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u);
    const uint D = FC_MOE_D, E = FC_MOE_E, G = D >> 6u, KG_S = is_g32 ? (D >> 5u) : G, KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 3u;
    constexpr uint KS = 8u;
    const uint M = rt.M;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    threadgroup float red[2u * KS * 64u];

    if (tgid > R_TGS) {
        const uint n0 = (tgid - R_TGS - 1u) * 8u;
        float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
        const bool mok0 = (fn < M), mok1 = (fn + 1u < M);
        const device half* xr0 = X + (ulong)(mok0 ? fn : 0u) * D;
        const device half* xr1 = X + (ulong)(mok1 ? fn + 1u : 0u) * D;
        const uint n = n0 + fm;
        for (uint g = sg; g < G; g += KS) {
            const ulong woff = ((ulong)n * KW + 8u * g + 2u * b) * 4u;
            const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
            const ulong soff = ((ulong)n * KG_S + gs_idx) * 2u;
            const uint2 wq0 = moe_ld8_t<ALIGN2>(W_G + woff);
            const uint2 wq1 = moe_ld8_t<ALIGN2>(W_U + woff);
            const float sc0 = moe_bf_t<ALIGN2>(S_G + soff), bi0 = moe_bf_t<ALIGN2>(B_G + soff);
            const float sc1 = moe_bf_t<ALIGN2>(S_U + soff), bi1 = moe_bf_t<ALIGN2>(B_U + soff);
            const uint kx = 64u * g + 16u * sb + 4u * se;
            const half4 a0 = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
            const half4 a1 = mok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
            const half4 c0 = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
            const half4 c1 = mok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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
            {
                const half2 sc0_h = half2(half(sc0)), bi0_h = half2(half(bi0));
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq0.x : wq0.y;
                    MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        const half2 hv = is_g32 ? fma(raw, sc0_h, bi0_h) : raw;
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                if (is_g32) {
                    acc0[0] += C.thread_elements()[0];
                    acc0[1] += C.thread_elements()[1];
                } else {
                    acc0[0] = fma(sc0, C.thread_elements()[0], fma(bi0, s0, acc0[0]));
                    acc0[1] = fma(sc0, C.thread_elements()[1], fma(bi0, s1, acc0[1]));
                }
            }
            {
                const half2 sc1_h = half2(half(sc1)), bi1_h = half2(half(bi1));
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq1.x : wq1.y;
                    MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        const half2 hv = is_g32 ? fma(raw, sc1_h, bi1_h) : raw;
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                if (is_g32) {
                    acc1[0] += C.thread_elements()[0];
                    acc1[1] += C.thread_elements()[1];
                } else {
                    acc1[0] = fma(sc1, C.thread_elements()[0], fma(bi1, s0, acc1[0]));
                    acc1[1] = fma(sc1, C.thread_elements()[1], fma(bi1, s1, acc1[1]));
                }
            }
        }
        const uint off = fm * 8u + fn;
        red[(0u * KS + sg) * 64u + off + 0u] = acc0[0];
        red[(0u * KS + sg) * 64u + off + 1u] = acc0[1];
        red[(1u * KS + sg) * 64u + off + 0u] = acc1[0];
        red[(1u * KS + sg) * 64u + off + 1u] = acc1[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint e = lane + 32u * sg;
        if (e < 64u) {
            const uint n_l = e >> 3u, m = e & 7u;
            if (m < M) {
                float gv = 0.0f, uv = 0.0f;
                MOE_UNROLL for (uint k = 0u; k < KS; ++k) {
                    gv += red[(0u * KS + k) * 64u + e];
                    uv += red[(1u * KS + k) * 64u + e];
                }
                MID[((ulong)M * KT + m) * I + n0 + n_l] = tfc_clamp_h(moe_silu(gv) * uv);
            }
        }
        return;
    }

    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc[8];
        MOE_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        if (is_g32) {
            for (uint g = lane; g < KG_S; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                for (uint m = 0u; m < M; ++m) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 32u);
                    half4 xv[8];
                    float xs = 0.0f;
                    MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[m] += sc * moe_dot32(q0, xv) + bi * xs;
                }
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 32u), q1 = moe_ld16_t<ALIGN2>(SW + g * 32u + 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                for (uint m = 0u; m < M; ++m) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                    half4 xv[16];
                    float xs = 0.0f;
                    MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[m] += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
                }
            }
        }
        for (uint m = 0u; m < M; ++m) {
            const float z = simd_sum(acc[m]);
            if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
        }
        return;
    }

    const uint e0 = tgid * 8u;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const bool mok0 = (fn < M), mok1 = (fn + 1u < M);
    const device half* xr0 = X + (ulong)(mok0 ? fn : 0u) * D;
    const device half* xr1 = X + (ulong)(mok1 ? fn + 1u : 0u) * D;
    const uint e = e0 + fm;
    for (uint k0 = sg * 32u; k0 < D; k0 += KS * 32u) {
        const uint kx = k0 + 8u * sb;
        const half4 x0a = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 x0b = mok0 ? *(const device half4*)(xr0 + kx + 4u) : half4(0.0h);
        const half4 x1a = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 x1b = mok1 ? *(const device half4*)(xr1 + kx + 4u) : half4(0.0h);
        simdgroup_float8x8 Bm[4];
        Bm[0].thread_elements()[0] = float(se ? x0a.y : x0a.x); Bm[0].thread_elements()[1] = float(se ? x1a.y : x1a.x);
        Bm[1].thread_elements()[0] = float(se ? x0a.w : x0a.z); Bm[1].thread_elements()[1] = float(se ? x1a.w : x1a.z);
        Bm[2].thread_elements()[0] = float(se ? x0b.y : x0b.x); Bm[2].thread_elements()[1] = float(se ? x1b.y : x1b.x);
        Bm[3].thread_elements()[0] = float(se ? x0b.w : x0b.z); Bm[3].thread_elements()[1] = float(se ? x1b.w : x1b.z);
        const uint4 wv = moe_ld16_t<ALIGN2>(WR + ((ulong)e * D + k0 + 8u * b) * 2u);
        const float4 w0 = moe_bf4(wv.xy), w1 = moe_bf4(wv.zw);
        simdgroup_float8x8 A;
        A.thread_elements()[0] = w0.x; A.thread_elements()[1] = w0.y; simdgroup_multiply_accumulate(C, A, Bm[0], C);
        A.thread_elements()[0] = w0.z; A.thread_elements()[1] = w0.w; simdgroup_multiply_accumulate(C, A, Bm[1], C);
        A.thread_elements()[0] = w1.x; A.thread_elements()[1] = w1.y; simdgroup_multiply_accumulate(C, A, Bm[2], C);
        A.thread_elements()[0] = w1.z; A.thread_elements()[1] = w1.w; simdgroup_multiply_accumulate(C, A, Bm[3], C);
    }
    const uint off = fm * 8u + fn;
    red[sg * 64u + off + 0u] = C.thread_elements()[0];
    red[sg * 64u + off + 1u] = C.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint idx = lane + 32u * sg;
    if (idx < 64u) {
        const uint el = idx >> 3u, m = idx & 7u;
        if (m < M) {
            float v = 0.0f;
            MOE_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k * 64u + idx];
            L[(ulong)m * E + e0 + el] = v;
        }
    }
}

template [[host_name("tfc_q4d_moe_router_nb")]]    kernel void tfc_q4d_moe_router_nb_impl<false>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_nb_a2")]] kernel void tfc_q4d_moe_router_nb_impl<true >(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);

// M = 9..16 register-direct MMA fused router + shared gate + shared gate/up:
// Reads router, shared_router, and shared gate/up weights ONCE for all 16 rows.
kernel void tfc_q4d_moe_router_nb_m16(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const bool is_g32 = is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u);
    const uint D = FC_MOE_D, E = FC_MOE_E, G = D >> 6u, KG_S = is_g32 ? (D >> 5u) : G, KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 3u;
    constexpr uint KS = 8u;
    const uint M = rt.M;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    threadgroup float red[2u * KS * 64u];

    if (tgid > R_TGS) {
        const uint n0 = (tgid - R_TGS - 1u) * 8u;
        float acc0a[2] = {0.0f, 0.0f}, acc1a[2] = {0.0f, 0.0f};
        float acc0b[2] = {0.0f, 0.0f}, acc1b[2] = {0.0f, 0.0f};
        const bool m0a = (fn < M), m1a = (fn + 1u < M);
        const bool m0b = (8u + fn < M), m1b = (8u + fn + 1u < M);
        const device half* xr0a = X + (ulong)(m0a ? fn : 0u) * D;
        const device half* xr1a = X + (ulong)(m1a ? fn + 1u : 0u) * D;
        const device half* xr0b = X + (ulong)(m0b ? 8u + fn : 0u) * D;
        const device half* xr1b = X + (ulong)(m1b ? 8u + fn + 1u : 0u) * D;
        const uint n = n0 + fm;
        for (uint g = sg; g < G; g += KS) {
            const ulong woff = ((ulong)n * KW + 8u * g + 2u * b) * 4u;
            const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
            const ulong soff = ((ulong)n * KG_S + gs_idx) * 2u;
            const uint2 wq0 = moe_ld8u(W_G + woff);
            const uint2 wq1 = moe_ld8u(W_U + woff);
            const float sc0 = moe_bf(S_G + soff), bi0 = moe_bf(B_G + soff);
            const float sc1 = moe_bf(S_U + soff), bi1 = moe_bf(B_U + soff);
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
            {
                const half2 sc0_h = half2(half(sc0)), bi0_h = half2(half(bi0));
                simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq0.x : wq0.y;
                    MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        const half2 hv = is_g32 ? fma(raw, sc0_h, bi0_h) : raw;
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C0, A, Bm0[4u * i + tt], C0);
                        simdgroup_multiply_accumulate(C1, A, Bm1[4u * i + tt], C1);
                    }
                }
                if (is_g32) {
                    acc0a[0] += C0.thread_elements()[0]; acc0a[1] += C0.thread_elements()[1];
                    acc0b[0] += C1.thread_elements()[0]; acc0b[1] += C1.thread_elements()[1];
                } else {
                    acc0a[0] = fma(sc0, C0.thread_elements()[0], fma(bi0, s0a, acc0a[0]));
                    acc0a[1] = fma(sc0, C0.thread_elements()[1], fma(bi0, s1a, acc0a[1]));
                    acc0b[0] = fma(sc0, C1.thread_elements()[0], fma(bi0, s0b, acc0b[0]));
                    acc0b[1] = fma(sc0, C1.thread_elements()[1], fma(bi0, s1b, acc0b[1]));
                }
            }
            {
                const half2 sc1_h = half2(half(sc1)), bi1_h = half2(half(bi1));
                simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq1.x : wq1.y;
                    MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        const half2 hv = is_g32 ? fma(raw, sc1_h, bi1_h) : raw;
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C0, A, Bm0[4u * i + tt], C0);
                        simdgroup_multiply_accumulate(C1, A, Bm1[4u * i + tt], C1);
                    }
                }
                if (is_g32) {
                    acc1a[0] += C0.thread_elements()[0]; acc1a[1] += C0.thread_elements()[1];
                    acc1b[0] += C1.thread_elements()[0]; acc1b[1] += C1.thread_elements()[1];
                } else {
                    acc1a[0] = fma(sc1, C0.thread_elements()[0], fma(bi1, s0a, acc1a[0]));
                    acc1a[1] = fma(sc1, C0.thread_elements()[1], fma(bi1, s1a, acc1a[1]));
                    acc1b[0] = fma(sc1, C1.thread_elements()[0], fma(bi1, s0b, acc1b[0]));
                    acc1b[1] = fma(sc1, C1.thread_elements()[1], fma(bi1, s1b, acc1b[1]));
                }
            }
        }
        const uint off = fm * 8u + fn;
        const uint e = lane + 32u * sg;
        for (uint h = 0u; h < 2u; ++h) {
            if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
            red[(0u * KS + sg) * 64u + off + 0u] = (h == 0u) ? acc0a[0] : acc0b[0];
            red[(0u * KS + sg) * 64u + off + 1u] = (h == 0u) ? acc0a[1] : acc0b[1];
            red[(1u * KS + sg) * 64u + off + 0u] = (h == 0u) ? acc1a[0] : acc1b[0];
            red[(1u * KS + sg) * 64u + off + 1u] = (h == 0u) ? acc1a[1] : acc1b[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e < 64u) {
                const uint n_l = e >> 3u, m = h * 8u + (e & 7u);
                if (m < M) {
                    float gv = 0.0f, uv = 0.0f;
                    MOE_UNROLL for (uint k = 0u; k < KS; ++k) {
                        gv += red[(0u * KS + k) * 64u + e];
                        uv += red[(1u * KS + k) * 64u + e];
                    }
                    MID[((ulong)M * KT + m) * I + n0 + n_l] = tfc_clamp_h(moe_silu(gv) * uv);
                }
            }
        }
        return;
    }

    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc[16];
        MOE_UNROLL for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0f;
        if (is_g32) {
            for (uint g = lane; g < KG_S; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                for (uint m = 0u; m < M; ++m) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 32u);
                    half4 xv[8];
                    float xs = 0.0f;
                    MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[m] += sc * moe_dot32(q0, xv) + bi * xs;
                }
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                for (uint m = 0u; m < M; ++m) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                    half4 xv[16];
                    float xs = 0.0f;
                    MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[m] += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
                }
            }
        }
        for (uint m = 0u; m < M; ++m) {
            const float z = simd_sum(acc[m]);
            if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
        }
        return;
    }

    const uint e0 = tgid * 8u;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const bool m0a = (fn < M), m1a = (fn + 1u < M);
    const bool m0b = (8u + fn < M), m1b = (8u + fn + 1u < M);
    const device half* xr0a = X + (ulong)(m0a ? fn : 0u) * D;
    const device half* xr1a = X + (ulong)(m1a ? fn + 1u : 0u) * D;
    const device half* xr0b = X + (ulong)(m0b ? 8u + fn : 0u) * D;
    const device half* xr1b = X + (ulong)(m1b ? 8u + fn + 1u : 0u) * D;
    const uint e = e0 + fm;
    for (uint k0 = sg * 32u; k0 < D; k0 += KS * 32u) {
        const uint kx = k0 + 8u * sb;
        const half4 x0a = m0a ? *(const device half4*)(xr0a + kx)      : half4(0.0h);
        const half4 x0b = m0a ? *(const device half4*)(xr0a + kx + 4u) : half4(0.0h);
        const half4 x1a = m1a ? *(const device half4*)(xr1a + kx)      : half4(0.0h);
        const half4 x1b = m1a ? *(const device half4*)(xr1a + kx + 4u) : half4(0.0h);
        const half4 y0a = m0b ? *(const device half4*)(xr0b + kx)      : half4(0.0h);
        const half4 y0b = m0b ? *(const device half4*)(xr0b + kx + 4u) : half4(0.0h);
        const half4 y1a = m1b ? *(const device half4*)(xr1b + kx)      : half4(0.0h);
        const half4 y1b = m1b ? *(const device half4*)(xr1b + kx + 4u) : half4(0.0h);
        simdgroup_float8x8 Bm0[4], Bm1[4];
        Bm0[0].thread_elements()[0] = float(se ? x0a.y : x0a.x); Bm0[0].thread_elements()[1] = float(se ? x1a.y : x1a.x);
        Bm0[1].thread_elements()[0] = float(se ? x0a.w : x0a.z); Bm0[1].thread_elements()[1] = float(se ? x1a.w : x1a.z);
        Bm0[2].thread_elements()[0] = float(se ? x0b.y : x0b.x); Bm0[2].thread_elements()[1] = float(se ? x1b.y : x1b.x);
        Bm0[3].thread_elements()[0] = float(se ? x0b.w : x0b.z); Bm0[3].thread_elements()[1] = float(se ? x1b.w : x1b.z);
        Bm1[0].thread_elements()[0] = float(se ? y0a.y : y0a.x); Bm1[0].thread_elements()[1] = float(se ? y1a.y : y1a.x);
        Bm1[1].thread_elements()[0] = float(se ? y0a.w : y0a.z); Bm1[1].thread_elements()[1] = float(se ? y1a.w : y1a.z);
        Bm1[2].thread_elements()[0] = float(se ? y0b.y : y0b.x); Bm1[2].thread_elements()[1] = float(se ? y1b.y : y1b.x);
        Bm1[3].thread_elements()[0] = float(se ? y0b.w : y0b.z); Bm1[3].thread_elements()[1] = float(se ? y1b.w : y1b.z);
        const uint4 wv = moe_ld16u(WR + ((ulong)e * D + k0 + 8u * b) * 2u);
        const float4 w0 = moe_bf4(wv.xy), w1 = moe_bf4(wv.zw);
        simdgroup_float8x8 A;
        A.thread_elements()[0] = w0.x; A.thread_elements()[1] = w0.y;
        simdgroup_multiply_accumulate(C0, A, Bm0[0], C0); simdgroup_multiply_accumulate(C1, A, Bm1[0], C1);
        A.thread_elements()[0] = w0.z; A.thread_elements()[1] = w0.w;
        simdgroup_multiply_accumulate(C0, A, Bm0[1], C0); simdgroup_multiply_accumulate(C1, A, Bm1[1], C1);
        A.thread_elements()[0] = w1.x; A.thread_elements()[1] = w1.y;
        simdgroup_multiply_accumulate(C0, A, Bm0[2], C0); simdgroup_multiply_accumulate(C1, A, Bm1[2], C1);
        A.thread_elements()[0] = w1.z; A.thread_elements()[1] = w1.w;
        simdgroup_multiply_accumulate(C0, A, Bm0[3], C0); simdgroup_multiply_accumulate(C1, A, Bm1[3], C1);
    }
    const uint off = fm * 8u + fn;
    const uint idx = lane + 32u * sg;
    for (uint h = 0u; h < 2u; ++h) {
        if (h == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        red[sg * 64u + off + 0u] = (h == 0u) ? C0.thread_elements()[0] : C1.thread_elements()[0];
        red[sg * 64u + off + 1u] = (h == 0u) ? C0.thread_elements()[1] : C1.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (idx < 64u) {
            const uint el = idx >> 3u, m = h * 8u + (idx & 7u);
            if (m < M) {
                float v = 0.0f;
                MOE_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k * 64u + idx];
                L[(ulong)m * E + e0 + el] = v;
            }
        }
    }
}

template <uint EPL_CAP, uint K_CAP>
kernel void tfc_q4d_moe_topk_impl(
    const device float* L [[buffer(0)]], device uint* IDX [[buffer(1)]], device float* WT [[buffer(2)]],
    uint m [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    const uint KT = FC_MOE_K, E = FC_MOE_E, EPL = E >> 5u;
    float v[EPL_CAP];
    MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j) {
        if (j < EPL) {
            const float lv = L[(ulong)m * E + j * 32u + lane];
            v[j] = isfinite(lv) ? lv : -INFINITY;
        } else {
            v[j] = -INFINITY;
        }
    }
    uint sel_i[K_CAP];
    float sel_v[K_CAP];
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < KT) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j) {
                if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi == 0xFFFFFFFFu) { bi = t; bv = 0.0f; }
            sel_i[t] = bi;
            sel_v[t] = bv;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j) {
                if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
            }
        } else {
            sel_i[t] = 0xFFFFFFFFu;
            sel_v[t] = -INFINITY;
        }
    }
    uint my_i = 0u;
    float my_v = 0.0f;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < KT && lane == t) { my_i = sel_i[t]; my_v = sel_v[t]; }
    }
    uint rank = 0u;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < KT) rank += (sel_i[t] < my_i) ? 1u : 0u;
    }
    const float ex = (lane < KT) ? precise::exp(my_v - sel_v[0]) : 0.0f;
    const float tot = simd_sum(ex);
    if (lane < KT) {
        IDX[(ulong)m * KT + rank] = my_i;
        WT[(ulong)m * KT + rank] = ex / tot;
    }
}

template [[host_name("tfc_q4d_moe_topk_epl2_k4")]]  kernel void tfc_q4d_moe_topk_impl<2u, 4u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl2_k8")]]  kernel void tfc_q4d_moe_topk_impl<2u, 8u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl2_k16")]] kernel void tfc_q4d_moe_topk_impl<2u, 16u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl4_k4")]]  kernel void tfc_q4d_moe_topk_impl<4u, 4u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl4_k8")]]  kernel void tfc_q4d_moe_topk_impl<4u, 8u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl4_k16")]] kernel void tfc_q4d_moe_topk_impl<4u, 16u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl8_k4")]]  kernel void tfc_q4d_moe_topk_impl<8u, 4u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl8_k8")]]  kernel void tfc_q4d_moe_topk_impl<8u, 8u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl8_k16")]] kernel void tfc_q4d_moe_topk_impl<8u, 16u>(const device float*, device uint*, device float*, uint, uint);

template <uint R, uint NSG, bool FUSED_TOPK, bool ALIGN2 = false>
kernel void tfc_q4d_moe_gu_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X [[buffer(6)]], const device uchar* IDX_OR_L [[buffer(7)]],
    device half* MID [[buffer(8)]], constant TfcMoeRt& rt [[buffer(9)]],
    device uint* IDX_OUT [[buffer(10)]], device float* WT_OUT [[buffer(11)]],
    const device uint* META_G [[buffer(12)]], const device uint* META_U [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rt;
    const bool is_g32 = moe_r_is_g32();
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, NBLK = D >> 5u, G = is_g32 ? (D >> 5u) : (D >> 6u);
    const ulong ES = (ulong)I * G * 2u;
    const uint slot = tgid.y, m = slot / KT;
    uint e;
    if (FUSED_TOPK) {
        // Zero-array warp top-K (scalar my_i/my_v + simd_shuffle): eliminates standalone f_topk dispatch + barrier at M=1.
        const uint k_slot = slot % KT;
        threadgroup uint s_expert;
        if (sg == 0u) {
            const device float* L = (const device float*)IDX_OR_L;
            const uint E = FC_MOE_E, EPL = E >> 5u;
            float v[8];
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                if (j < EPL) {
                    const float lv = L[(ulong)m * E + j * 32u + lane];
                    v[j] = isfinite(lv) ? lv : -INFINITY;
                } else {
                    v[j] = -INFINITY;
                }
            }
            uint my_i = 0u;
            float my_v = 0.0f;
            for (uint t = 0u; t < KT; ++t) {
                float bv = -INFINITY;
                uint bi = 0xFFFFFFFFu;
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
                }
                for (ushort off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_xor(bv, off);
                    const uint oi = simd_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (bi == 0xFFFFFFFFu) { bi = t; bv = 0.0f; }
                if (lane == t) { my_i = bi; my_v = bv; }
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
                }
            }
            uint rank = 0u;
            for (uint t = 0u; t < KT; ++t) {
                const uint oi = simd_shuffle(my_i, t);
                rank += (oi < my_i) ? 1u : 0u;
            }
            if (lane < KT && rank == k_slot) s_expert = my_i;
            if (tgid.x == 0u && k_slot == 0u) {
                const float max_v = simd_shuffle(my_v, 0);
                const float ex = (lane < KT) ? precise::exp(my_v - max_v) : 0.0f;
                const float tot = simd_sum(ex);
                if (lane < KT) {
                    IDX_OUT[(ulong)m * KT + rank] = my_i;
                    WT_OUT[(ulong)m * KT + rank] = ex / tot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        e = s_expert;
    } else {
        e = ((const device uint*)IDX_OR_L)[slot];
    }
    uint ebits_g = 4u, ebits_u = 4u;
    const device uchar* W_G = moe_routed_expert_ptr(WG, META_G, e, (ulong)I, D, ebits_g);
    const device uchar* S_G = SG + (ulong)e * ES;
    const device uchar* B_G = BG + (ulong)e * ES;
    const device uchar* W_U = moe_routed_expert_ptr(WU, META_U, e, (ulong)I, D, ebits_u);
    const device uchar* S_U = SU + (ulong)e * ES;
    const device uchar* B_U = BU + (ulong)e * ES;
    const ulong row_b_g = (ulong)NBLK * (ulong)(ebits_g * 4u);
    const ulong row_b_u = (ulong)NBLK * (ulong)(ebits_u * 4u);
    const uint o0 = (tgid.x * NSG + sg) * R;
    const device half* xr = X + (ulong)m * D;
    float ag[R], au[R];
    MOE_UNROLL for (uint r = 0u; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    if (!is_g32 && moe_routed_bits() != 4u) {
        // g64 fast path for Q3/Q2/Q2.5: 64 weights per lane per iteration (8B/16B coalesced loads, half scale/bias loads)
        for (uint g = lane; g < G; g += 32u) {
            half4 xv[16];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + g * 64u);
            MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            float scg[R], big[R], scu[R], biu[R], dg[R], du[R];
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const ulong o = o0 + r;
                dg[r]  = moe_dot64_bits_t<ALIGN2>(W_G + o * row_b_g + (ulong)g * (ebits_g * 8u), ebits_g, xv);
                du[r]  = moe_dot64_bits_t<ALIGN2>(W_U + o * row_b_u + (ulong)g * (ebits_u * 8u), ebits_u, xv);
                scg[r] = moe_bf_t<ALIGN2>(S_G + (o * G + g) * 2u);
                big[r] = moe_bf_t<ALIGN2>(B_G + (o * G + g) * 2u);
                scu[r] = moe_bf_t<ALIGN2>(S_U + (o * G + g) * 2u);
                biu[r] = moe_bf_t<ALIGN2>(B_U + (o * G + g) * 2u);
            }
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                ag[r] = fma(scg[r], dg[r], fma(big[r], xs, ag[r]));
                au[r] = fma(scu[r], du[r], fma(biu[r], xs, au[r]));
            }
        }
    } else {
        for (uint blk = lane; blk < NBLK; blk += 32u) {
            const uint g = is_g32 ? blk : (blk >> 1u);
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + blk * 32u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            float scg[R], big[R], scu[R], biu[R], dg[R], du[R];
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const ulong o = o0 + r;
                dg[r]  = moe_dot32_bits_t<ALIGN2>(W_G + o * row_b_g + (ulong)blk * (ebits_g * 4u), ebits_g, xv);
                du[r]  = moe_dot32_bits_t<ALIGN2>(W_U + o * row_b_u + (ulong)blk * (ebits_u * 4u), ebits_u, xv);
                scg[r] = moe_bf_t<ALIGN2>(S_G + (o * G + g) * 2u);
                big[r] = moe_bf_t<ALIGN2>(B_G + (o * G + g) * 2u);
                scu[r] = moe_bf_t<ALIGN2>(S_U + (o * G + g) * 2u);
                biu[r] = moe_bf_t<ALIGN2>(B_U + (o * G + g) * 2u);
            }
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                ag[r] = fma(scg[r], dg[r], fma(big[r], xs, ag[r]));
                au[r] = fma(scu[r], du[r], fma(biu[r], xs, au[r]));
            }
        }
    }
    MOE_UNROLL for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[(ulong)slot * I + o0 + r] = tfc_clamp_h(moe_silu(gv) * uv);
    }
}

template [[host_name("tfc_q4d_moe_gu_r1_nsg4")]]         kernel void tfc_q4d_moe_gu_impl<1u, 4u, false, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_r2_nsg4")]]         kernel void tfc_q4d_moe_gu_impl<2u, 4u, false, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_r2_nsg4_a2")]]      kernel void tfc_q4d_moe_gu_impl<2u, 4u, false, true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_r1_nsg8")]]         kernel void tfc_q4d_moe_gu_impl<1u, 8u, false, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_topk_r1_nsg4")]]    kernel void tfc_q4d_moe_gu_impl<1u, 4u, true,  false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_topk_r2_nsg4")]]    kernel void tfc_q4d_moe_gu_impl<2u, 4u, true,  false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_topk_r2_nsg4_a2")]] kernel void tfc_q4d_moe_gu_impl<2u, 4u, true,  true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_topk_r1_nsg8")]]    kernel void tfc_q4d_moe_gu_impl<1u, 8u, true,  false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_topk_r1_nsg8_a2")]] kernel void tfc_q4d_moe_gu_impl<1u, 8u, true,  true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uchar*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);

// M=1 Fused Routed + Shared Expert Gate/Up (grid.y = K + 1; slot K runs shared expert immediately without Top-K).
template <uint R, uint NSG, bool ALIGN2 = false>
kernel void tfc_q4d_moe_gu_sh1_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device float* L [[buffer(13)]],
    device half* MID [[buffer(14)]], constant TfcMoeRt& rt [[buffer(15)]],
    device uint* IDX_OUT [[buffer(16)]], device float* WT_OUT [[buffer(17)]],
    const device uint* META_G [[buffer(18)]], const device uint* META_U [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rt;
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, NBLK = D >> 5u;
    const uint slot = tgid.y;
    const bool sh = (slot == KT);
    const uint o0 = (tgid.x * NSG + sg) * R;
    float ag[R], au[R];
    MOE_UNROLL for (uint r = 0u; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    if (sh) {
        const bool sh_g32 = moe_sh_is_g32();
        const uint G_sh = sh_g32 ? (D >> 5u) : (D >> 6u);
        const ulong row_b = (ulong)NBLK * 16ul;
        for (uint blk = lane; blk < NBLK; blk += 32u) {
            const uint g = sh_g32 ? blk : (blk >> 1u);
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(X + blk * 32u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const ulong o = o0 + r;
                const float dg = moe_dot32(moe_ld16_sh_t<ALIGN2>(WSG + o * row_b + (ulong)blk * 16ul), xv);
                const float du = moe_dot32(moe_ld16_sh_t<ALIGN2>(WSU + o * row_b + (ulong)blk * 16ul), xv);
                const float scg = moe_bf_t<ALIGN2>(SSG + (o * G_sh + g) * 2u);
                const float big = moe_bf_t<ALIGN2>(BSG + (o * G_sh + g) * 2u);
                const float scu = moe_bf_t<ALIGN2>(SSU + (o * G_sh + g) * 2u);
                const float biu = moe_bf_t<ALIGN2>(BSU + (o * G_sh + g) * 2u);
                ag[r] = fma(scg, dg, fma(big, xs, ag[r]));
                au[r] = fma(scu, du, fma(biu, xs, au[r]));
            }
        }
    } else {
        threadgroup uint s_expert;
        if (sg == 0u) {
            const uint E = FC_MOE_E, EPL = E >> 5u;
            float v[8];
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                if (j < EPL) {
                    const float lv = L[j * 32u + lane];
                    v[j] = isfinite(lv) ? lv : -INFINITY;
                } else {
                    v[j] = -INFINITY;
                }
            }
            uint my_i = 0u;
            float my_v = 0.0f;
            for (uint t = 0u; t < KT; ++t) {
                float bv = -INFINITY;
                uint bi = 0xFFFFFFFFu;
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
                }
                for (ushort off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_xor(bv, off);
                    const uint oi = simd_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (bi == 0xFFFFFFFFu) { bi = t; bv = 0.0f; }
                if (lane == t) { my_i = bi; my_v = bv; }
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
                }
            }
            uint rank = 0u;
            for (uint t = 0u; t < KT; ++t) {
                const uint oi = simd_shuffle(my_i, t);
                rank += (oi < my_i) ? 1u : 0u;
            }
            if (lane < KT && rank == slot) s_expert = my_i;
            if (tgid.x == 0u && slot == 0u) {
                const float max_v = simd_shuffle(my_v, 0);
                const float ex = (lane < KT) ? precise::exp(my_v - max_v) : 0.0f;
                const float tot = simd_sum(ex);
                if (lane < KT) { IDX_OUT[rank] = my_i; WT_OUT[rank] = ex / tot; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint e = s_expert;
        const bool r_g32 = moe_r_is_g32();
        const uint G_r = r_g32 ? (D >> 5u) : (D >> 6u);
        const ulong ES_r = (ulong)I * G_r * 2u;
        uint ebits_g = 4u, ebits_u = 4u;
        const device uchar* W_G = moe_routed_expert_ptr(WG, META_G, e, (ulong)I, D, ebits_g);
        const device uchar* S_G = SG + (ulong)e * ES_r;
        const device uchar* B_G = BG + (ulong)e * ES_r;
        const device uchar* W_U = moe_routed_expert_ptr(WU, META_U, e, (ulong)I, D, ebits_u);
        const device uchar* S_U = SU + (ulong)e * ES_r;
        const device uchar* B_U = BU + (ulong)e * ES_r;
        const ulong row_b_g = (ulong)NBLK * (ulong)(ebits_g * 4u);
        const ulong row_b_u = (ulong)NBLK * (ulong)(ebits_u * 4u);
        if (!r_g32 && moe_routed_bits() != 4u) {
            for (uint g = lane; g < G_r; g += 32u) {
                half4 xv[16];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(X + g * 64u);
                MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                    const half4 h = xp[j]; xv[j] = h;
                    xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                }
                MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                    const ulong o = o0 + r;
                    const float dg  = moe_dot64_bits_t<ALIGN2>(W_G + o * row_b_g + (ulong)g * (ebits_g * 8u), ebits_g, xv);
                    const float du  = moe_dot64_bits_t<ALIGN2>(W_U + o * row_b_u + (ulong)g * (ebits_u * 8u), ebits_u, xv);
                    const float scg = moe_bf_t<ALIGN2>(S_G + (o * G_r + g) * 2u);
                    const float big = moe_bf_t<ALIGN2>(B_G + (o * G_r + g) * 2u);
                    const float scu = moe_bf_t<ALIGN2>(S_U + (o * G_r + g) * 2u);
                    const float biu = moe_bf_t<ALIGN2>(B_U + (o * G_r + g) * 2u);
                    ag[r] = fma(scg, dg, fma(big, xs, ag[r]));
                    au[r] = fma(scu, du, fma(biu, xs, au[r]));
                }
            }
        } else {
            for (uint blk = lane; blk < NBLK; blk += 32u) {
                const uint g = r_g32 ? blk : (blk >> 1u);
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(X + blk * 32u);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                    const half4 h = xp[j]; xv[j] = h;
                    xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                }
                MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                    const ulong o = o0 + r;
                    const float dg  = moe_dot32_bits_t<ALIGN2>(W_G + o * row_b_g + (ulong)blk * (ebits_g * 4u), ebits_g, xv);
                    const float du  = moe_dot32_bits_t<ALIGN2>(W_U + o * row_b_u + (ulong)blk * (ebits_u * 4u), ebits_u, xv);
                    const float scg = moe_bf_t<ALIGN2>(S_G + (o * G_r + g) * 2u);
                    const float big = moe_bf_t<ALIGN2>(B_G + (o * G_r + g) * 2u);
                    const float scu = moe_bf_t<ALIGN2>(S_U + (o * G_r + g) * 2u);
                    const float biu = moe_bf_t<ALIGN2>(B_U + (o * G_r + g) * 2u);
                    ag[r] = fma(scg, dg, fma(big, xs, ag[r]));
                    au[r] = fma(scu, du, fma(biu, xs, au[r]));
                }
            }
        }
    }
    MOE_UNROLL for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[(ulong)slot * I + o0 + r] = tfc_clamp_h(moe_silu(gv) * uv);
    }
}

template [[host_name("tfc_q4d_moe_gu_sh1_r1_nsg4")]]    kernel void tfc_q4d_moe_gu_sh1_impl<1u, 4u, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_sh1_r1_nsg4_a2")]] kernel void tfc_q4d_moe_gu_sh1_impl<1u, 4u, true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, device half*, constant TfcMoeRt&, device uint*, device float*, const device uint*, const device uint*, uint2, uint, uint);

template <uint NP, uint NSG, bool ALIGN2 = false>
kernel void tfc_q4d_moe_dn_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* IDX [[buffer(7)]], const device float* WT [[buffer(8)]],
    const device float* SGT [[buffer(9)]], device float* Y [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    device float* H [[buffer(12)]], const device float* INJ [[buffer(13)]],
    const device uint* META_D [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const bool sh_g32 = moe_sh_is_g32(), r_g32 = moe_r_is_g32();
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, HC = FC_MOE_HC, NBLK = I >> 5u;
    const uint G_sh = sh_g32 ? (I >> 5u) : (I >> 6u), G_r = r_g32 ? (I >> 5u) : (I >> 6u);
    const uint LPR = I >> 5u, RPP = 32u / LPR, R = NP * RPP;
    const ulong ES_r = (ulong)D * G_r * 2u;
    const uint m = tgid.y, S = rt.M * KT;
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * NSG + sg) * R;
    float acc[NP];
    MOE_UNROLL for (uint p = 0u; p < NP; ++p) acc[p] = 0.0f;
    const uint gh_r = r_g32 ? hl : (hl >> 1u);
    const bool r_a16 = is_function_constant_defined(FC_MOE_ALIGNED16) && FC_MOE_ALIGNED16;
    const bool even_hl = ((hl & 1u) == 0u);
    // Routed experts: compile-time constant ebits for Q4/Q3 (zero dead-branch register bloat!)
    for (uint j = 0u; j < KT; ++j) {
        const uint e = IDX[(ulong)m * KT + j];
        const float wj = WT[(ulong)m * KT + j];
        uint ebits = 4u;
        const device uchar* W_D = moe_routed_expert_ptr(WD, META_D, e, (ulong)D, I, ebits);
        const device uchar* S_D = SD + (ulong)e * ES_r;
        const device uchar* B_D = BD + (ulong)e * ES_r;
        const ulong row_b = (ulong)NBLK * (ulong)(ebits * 4u);
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + (ulong)(m * KT + j) * I + hl * 32u);
        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
            const half4 h = xp[t]; xv[t] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        float dpv[NP], scv[NP], biv[NP];
        MOE_UNROLL for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            const device uchar* wp = W_D + o * row_b + (ulong)hl * (ebits * 4u);
            if (moe_routed_bits() == 4u) {
                dpv[p] = moe_dot32(moe_ld16_t<ALIGN2>(wp), xv);
            } else if (ebits == 3u) {
                dpv[p] = moe_dot32_q3(r_a16 ? moe_ld12_aligned4(wp, even_hl) : moe_ld12_t<ALIGN2>(wp), xv);
            } else {
                dpv[p] = moe_dot32_q2(moe_ld8_t<ALIGN2>(wp), xv);
            }
            scv[p] = moe_bf_t<ALIGN2>(S_D + (o * G_r + gh_r) * 2u);
            biv[p] = moe_bf_t<ALIGN2>(B_D + (o * G_r + gh_r) * 2u);
        }
        MOE_UNROLL for (uint p = 0u; p < NP; ++p) {
            acc[p] = fma(wj, fma(scv[p], dpv[p], biv[p] * xs), acc[p]);
        }
    }
    // Shared expert (always Q4; uses moe_ld16_sh_t so mixed routed-A16 + shared-A2 tier is 100% safe!)
    {
        const float wj = SGT[m];
        const uint gh_sh = sh_g32 ? hl : (hl >> 1u);
        const ulong row_b_sh = (ulong)NBLK * 16ul;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + (ulong)(S + m) * I + hl * 32u);
        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
            const half4 h = xp[t]; xv[t] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        MOE_UNROLL for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            const float dp = moe_dot32(moe_ld16_sh_t<ALIGN2>(WSD + o * row_b_sh + (ulong)hl * 16ul), xv);
            const float sc = moe_bf_t<ALIGN2>(SSD + (o * G_sh + gh_sh) * 2u);
            const float bi = moe_bf_t<ALIGN2>(BSD + (o * G_sh + gh_sh) * 2u);
            acc[p] = fma(wj, fma(sc, dp, bi * xs), acc[p]);
        }
    }
    MOE_UNROLL for (uint p = 0u; p < NP; ++p) {
        float v = acc[p];
        for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
        if (hl == 0u) {
            const uint o = ob + p * RPP + sub;
            Y[(ulong)m * D + o] = v;
            for (uint s = 0u; s < HC; ++s) {
                const ulong hi = ((ulong)m * HC + s) * D + o;
                H[hi] = H[hi] + v * INJ[m * HC + s];
            }
        }
    }
}

template [[host_name("tfc_q4d_moe_dn_np1_nsg2")]]    kernel void tfc_q4d_moe_dn_impl<1u, 2u, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np2_nsg2")]]    kernel void tfc_q4d_moe_dn_impl<2u, 2u, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np4_nsg2")]]    kernel void tfc_q4d_moe_dn_impl<4u, 2u, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np1_nsg4")]]    kernel void tfc_q4d_moe_dn_impl<1u, 4u, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np1_nsg4_a2")]] kernel void tfc_q4d_moe_dn_impl<1u, 4u, true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np2_nsg4")]]    kernel void tfc_q4d_moe_dn_impl<2u, 4u, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np2_nsg4_a2")]] kernel void tfc_q4d_moe_dn_impl<2u, 4u, true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np4_nsg4")]]    kernel void tfc_q4d_moe_dn_impl<4u, 4u, false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, const device uint*, uint2, uint, uint);

// ============================================================================
// 9. Expert-Grouped Batched MoE (M = 4..32), sh_down Dedup & Fused HC Inject
// ============================================================================
struct TfcMoeBucketRt {
    uint M;
    uint gu_sm_gx;   // I / 4 (gu_lg uses gu_sm_gx >> 1 = I / 8)
    uint dn_sm_gx;   // D / 32 (dn_lg uses dn_sm_gx << 1 = D / 16)
    uint pad;
};

// Reusable Q4 32-nibble dequant into threadgroup half4[8] (modular hook for Q3/Q2.5 variants).
inline void moe_unpack32_q4(uint4 wq, float sc, float bi, threadgroup half4* dst) {
    const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi));
    const uint ws[4] = {wq.x, wq.y, wq.z, wq.w};
    MOE_UNROLL for (uint w = 0u; w < 4u; ++w) {
        const uint u = ws[w];
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
        dst[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x);
        dst[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

// M = 17..32 register-direct MMA fused router + shared gate + shared gate/up:
// Reads router, shared_router, and shared gate/up weights ONCE for all M <= 32 rows.
template <bool ALIGN2>
kernel void tfc_q4d_moe_router_nb_m32_impl(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const bool is_g32 = is_function_constant_defined(FC_MOE_GS) && (FC_MOE_GS == 32u);
    const uint D = FC_MOE_D, E = FC_MOE_E, G = D >> 6u, KG_S = is_g32 ? (D >> 5u) : G, KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 3u;
    constexpr uint KS = 8u;
    const uint M = rt.M;
    const uint ntiles = (M + 7u) >> 3u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    threadgroup float red[2u * KS * 64u];

    if (tgid > R_TGS) {
        const uint n0 = (tgid - R_TGS - 1u) * 8u;
        float acc0[4][2], acc1[4][2];
        MOE_UNROLL for (uint h = 0u; h < 4u; ++h) {
            acc0[h][0] = 0.0f; acc0[h][1] = 0.0f;
            acc1[h][0] = 0.0f; acc1[h][1] = 0.0f;
        }
        const uint n = n0 + fm;
        for (uint g = sg; g < G; g += KS) {
            const ulong woff = ((ulong)n * KW + 8u * g + 2u * b) * 4u;
            const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
            const ulong soff = ((ulong)n * KG_S + gs_idx) * 2u;
            const uint2 wq0 = moe_ld8_t<ALIGN2>(W_G + woff);
            const uint2 wq1 = moe_ld8_t<ALIGN2>(W_U + woff);
            const float sc0 = moe_bf_t<ALIGN2>(S_G + soff), bi0 = moe_bf_t<ALIGN2>(B_G + soff);
            const float sc1 = moe_bf_t<ALIGN2>(S_U + soff), bi1 = moe_bf_t<ALIGN2>(B_U + soff);
            const half2 sc0_h = half2(half(sc0)), bi0_h = half2(half(bi0));
            const half2 sc1_h = half2(half(sc1)), bi1_h = half2(half(bi1));
            simdgroup_half8x8 Ag[8], Au[8];
            MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wvg = (i == 0u) ? wq0.x : wq0.y;
                const uint wvu = (i == 0u) ? wq1.x : wq1.y;
                MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    const half2 rg = as_type<half2>(((wvg >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    const half2 hg = is_g32 ? fma(rg, sc0_h, bi0_h) : rg;
                    Ag[4u * i + tt].thread_elements()[0] = hg.x;
                    Ag[4u * i + tt].thread_elements()[1] = hg.y;
                    const half2 ru = as_type<half2>(((wvu >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    const half2 hu = is_g32 ? fma(ru, sc1_h, bi1_h) : ru;
                    Au[4u * i + tt].thread_elements()[0] = hu.x;
                    Au[4u * i + tt].thread_elements()[1] = hu.y;
                }
            }
            const uint kx = 64u * g + 16u * sb + 4u * se;
            MOE_UNROLL for (uint h = 0u; h < 4u; ++h) {
                if (h < ntiles) {
                    const uint gm0 = h * 8u + fn, gm1 = gm0 + 1u;
                    const bool m0 = gm0 < M, m1 = gm1 < M;
                    const device half* xr0 = X + (ulong)(m0 ? gm0 : 0u) * D + kx;
                    const device half* xr1 = X + (ulong)(m1 ? gm1 : 0u) * D + kx;
                    const half4 a0 = m0 ? *(const device half4*)(xr0)      : half4(0.0h);
                    const half4 a1 = m0 ? *(const device half4*)(xr0 + 8u) : half4(0.0h);
                    const half4 c0 = m1 ? *(const device half4*)(xr1)      : half4(0.0h);
                    const half4 c1 = m1 ? *(const device half4*)(xr1 + 8u) : half4(0.0h);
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
                    simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    MOE_UNROLL for (uint k = 0u; k < 8u; ++k) {
                        simdgroup_multiply_accumulate(Cg, Ag[k], Bm[k], Cg);
                        simdgroup_multiply_accumulate(Cu, Au[k], Bm[k], Cu);
                    }
                    if (is_g32) {
                        acc0[h][0] += Cg.thread_elements()[0]; acc0[h][1] += Cg.thread_elements()[1];
                        acc1[h][0] += Cu.thread_elements()[0]; acc1[h][1] += Cu.thread_elements()[1];
                    } else {
                        acc0[h][0] = fma(sc0, Cg.thread_elements()[0], fma(bi0, s0, acc0[h][0]));
                        acc0[h][1] = fma(sc0, Cg.thread_elements()[1], fma(bi0, s1, acc0[h][1]));
                        acc1[h][0] = fma(sc1, Cu.thread_elements()[0], fma(bi1, s0, acc1[h][0]));
                        acc1[h][1] = fma(sc1, Cu.thread_elements()[1], fma(bi1, s1, acc1[h][1]));
                    }
                }
            }
        }
        const uint off = fm * 8u + fn;
        const uint e = lane + 32u * sg;
        for (uint h = 0u; h < ntiles; ++h) {
            if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            red[(0u * KS + sg) * 64u + off + 0u] = acc0[h][0];
            red[(0u * KS + sg) * 64u + off + 1u] = acc0[h][1];
            red[(1u * KS + sg) * 64u + off + 0u] = acc1[h][0];
            red[(1u * KS + sg) * 64u + off + 1u] = acc1[h][1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e < 64u) {
                const uint n_l = e >> 3u, m = h * 8u + (e & 7u);
                if (m < M) {
                    float gv = 0.0f, uv = 0.0f;
                    MOE_UNROLL for (uint k = 0u; k < KS; ++k) {
                        gv += red[(0u * KS + k) * 64u + e];
                        uv += red[(1u * KS + k) * 64u + e];
                    }
                    MID[((ulong)M * KT + m) * I + n0 + n_l] = tfc_clamp_h(moe_silu(gv) * uv);
                }
            }
        }
        return;
    }

    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc[32];
        MOE_UNROLL for (uint m = 0u; m < 32u; ++m) acc[m] = 0.0f;
        if (is_g32) {
            for (uint g = lane; g < KG_S; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                for (uint m = 0u; m < M; ++m) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 32u);
                    half4 xv[8];
                    float xs = 0.0f;
                    MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[m] += sc * moe_dot32(q0, xv) + bi * xs;
                }
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16_t<ALIGN2>(SW + g * 32u), q1 = moe_ld16_t<ALIGN2>(SW + g * 32u + 16u);
                const float sc = moe_bf_t<ALIGN2>(SS + g * 2u), bi = moe_bf_t<ALIGN2>(SB + g * 2u);
                for (uint m = 0u; m < M; ++m) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                    half4 xv[16];
                    float xs = 0.0f;
                    MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[m] += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
                }
            }
        }
        for (uint m = 0u; m < M; ++m) {
            const float z = simd_sum(acc[m]);
            if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
        }
        return;
    }

    const uint e0 = tgid * 8u;
    simdgroup_float8x8 C[4];
    MOE_UNROLL for (uint h = 0u; h < 4u; ++h) C[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint e = e0 + fm;
    for (uint k0 = sg * 32u; k0 < D; k0 += KS * 32u) {
        const uint4 wv = moe_ld16_t<ALIGN2>(WR + ((ulong)e * D + k0 + 8u * b) * 2u);
        const float4 w0 = moe_bf4(wv.xy), w1 = moe_bf4(wv.zw);
        simdgroup_float8x8 A0, A1, A2, A3;
        A0.thread_elements()[0] = w0.x; A0.thread_elements()[1] = w0.y;
        A1.thread_elements()[0] = w0.z; A1.thread_elements()[1] = w0.w;
        A2.thread_elements()[0] = w1.x; A2.thread_elements()[1] = w1.y;
        A3.thread_elements()[0] = w1.z; A3.thread_elements()[1] = w1.w;
        const uint kx = k0 + 8u * sb;
        MOE_UNROLL for (uint h = 0u; h < 4u; ++h) {
            if (h < ntiles) {
                const uint gm0 = h * 8u + fn, gm1 = gm0 + 1u;
                const bool m0 = gm0 < M, m1 = gm1 < M;
                const device half* xr0 = X + (ulong)(m0 ? gm0 : 0u) * D + kx;
                const device half* xr1 = X + (ulong)(m1 ? gm1 : 0u) * D + kx;
                const half4 xa = m0 ? *(const device half4*)(xr0)      : half4(0.0h);
                const half4 xb = m0 ? *(const device half4*)(xr0 + 4u) : half4(0.0h);
                const half4 ya = m1 ? *(const device half4*)(xr1)      : half4(0.0h);
                const half4 yb = m1 ? *(const device half4*)(xr1 + 4u) : half4(0.0h);
                simdgroup_float8x8 B;
                B.thread_elements()[0] = float(se ? xa.y : xa.x); B.thread_elements()[1] = float(se ? ya.y : ya.x);
                simdgroup_multiply_accumulate(C[h], A0, B, C[h]);
                B.thread_elements()[0] = float(se ? xa.w : xa.z); B.thread_elements()[1] = float(se ? ya.w : ya.z);
                simdgroup_multiply_accumulate(C[h], A1, B, C[h]);
                B.thread_elements()[0] = float(se ? xb.y : xb.x); B.thread_elements()[1] = float(se ? yb.y : yb.x);
                simdgroup_multiply_accumulate(C[h], A2, B, C[h]);
                B.thread_elements()[0] = float(se ? xb.w : xb.z); B.thread_elements()[1] = float(se ? yb.w : yb.z);
                simdgroup_multiply_accumulate(C[h], A3, B, C[h]);
            }
        }
    }
    const uint off = fm * 8u + fn;
    const uint idx = lane + 32u * sg;
    for (uint h = 0u; h < ntiles; ++h) {
        if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        red[sg * 64u + off + 0u] = C[h].thread_elements()[0];
        red[sg * 64u + off + 1u] = C[h].thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (idx < 64u) {
            const uint el = idx >> 3u, m = h * 8u + (idx & 7u);
            if (m < M) {
                float v = 0.0f;
                MOE_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k * 64u + idx];
                L[(ulong)m * E + e0 + el] = v;
            }
        }
    }
}

template [[host_name("tfc_q4d_moe_router_nb_m32")]]    kernel void tfc_q4d_moe_router_nb_m32_impl<false>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_nb_m32_a2")]] kernel void tfc_q4d_moe_router_nb_m32_impl<true >(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint);

// Single-TG (TG=256, 8 SGs) fused Top-K + Softmax + SWAR Expert Bucket/Compaction + 2-Bucket Indirect Args.
// ITEMS layout: [0..E] small (cnt=1..4, + shared if M<=4); [E+1..2E+1] large (cnt>=5, + shared if M>=5).
// NIT[0..3] = {n_sm, n_lg, dn_sm, dn_lg}; INDIRECT[0..11] = 4x3 indirect dispatch records.
kernel void tfc_q4d_moe_topk_bucket(
    const device float*     L        [[buffer(0)]],
    device uint*            IDX      [[buffer(1)]],
    device float*           WT       [[buffer(2)]],
    device uint*            SORTED   [[buffer(3)]],
    device uint4*           ITEMS    [[buffer(4)]],
    device uint*            NIT      [[buffer(5)]],
    device uint*            INDIRECT [[buffer(6)]],
    constant TfcMoeBucketRt& rt      [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TG = 256u, NSG = 8u;
    const uint E = FC_MOE_E, KT = FC_MOE_K, EPL = E >> 5u;
    const uint M = rt.M, S = M * KT, SW = S >> 2u;

    threadgroup uint s_tok_e[512];
    threadgroup uint s_idx4[128];
    threadgroup uint s_t[NSG], s_s[NSG], s_l[NSG];
    threadgroup uint s_tot[2];

    // 1. Per-token deterministic top-K + softmax.
    for (uint m = sg; m < M; m += NSG) {
        float v[8];
        MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
            if (j < EPL) {
                const float lv = L[(ulong)m * E + j * 32u + lane];
                v[j] = isfinite(lv) ? lv : -INFINITY;
            } else {
                v[j] = -INFINITY;
            }
        }
        uint my_i = 0u;
        float my_v = 0.0f;
        for (uint t = 0u; t < KT; ++t) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi == 0xFFFFFFFFu) { bi = t; bv = 0.0f; }
            if (lane == t) { my_i = bi; my_v = bv; }
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
            }
        }
        uint rank = 0u;
        for (uint t = 0u; t < KT; ++t) {
            const uint oi = simd_shuffle(my_i, t);
            rank += (oi < my_i) ? 1u : 0u;
        }
        const float max_v = simd_shuffle(my_v, 0);
        const float ex = (lane < KT) ? precise::exp(my_v - max_v) : 0.0f;
        const float tot = simd_sum(ex);
        if (lane < KT) {
            const uint sl = m * KT + rank;
            IDX[sl] = my_i;
            WT[sl] = ex / tot;
            s_tok_e[sl] = my_i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Pack selected expert IDs into 4 bytes per uint32 for SWAR histogram & compaction.
    for (uint i = tid; i < SW; i += TG) {
        const uint b0 = s_tok_e[i * 4u + 0u];
        const uint b1 = s_tok_e[i * 4u + 1u];
        const uint b2 = s_tok_e[i * 4u + 2u];
        const uint b3 = s_tok_e[i * 4u + 3u];
        s_idx4[i] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Per-expert count (threads 0..E-1) + single-warp prefix sum for slot offset & 2 compacted lists.
    uint cnt = 0u;
    if (tid < E) {
        const uint pat = tid * 0x01010101u;
        for (uint i = 0u; i < SW; ++i) {
            const uint x = s_idx4[i] ^ pat;
            cnt += popcount(~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu));
        }
    }
    const uint is_sm = (cnt >= 1u && cnt <= 4u) ? 1u : 0u;
    const uint is_lg = (cnt >= 5u) ? 1u : 0u;
    const uint pc = simd_prefix_exclusive_sum(cnt);
    const uint ps = simd_prefix_exclusive_sum(is_sm);
    const uint pl = simd_prefix_exclusive_sum(is_lg);
    if (lane == 31u) { s_t[sg] = pc + cnt; s_s[sg] = ps + is_sm; s_l[sg] = pl + is_lg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint a = (lane < NSG) ? s_t[lane] : 0u;
        const uint b = (lane < NSG) ? s_s[lane] : 0u;
        const uint c = (lane < NSG) ? s_l[lane] : 0u;
        const uint ea = simd_prefix_exclusive_sum(a);
        const uint eb = simd_prefix_exclusive_sum(b);
        const uint ec = simd_prefix_exclusive_sum(c);
        if (lane < NSG) { s_t[lane] = ea; s_s[lane] = eb; s_l[lane] = ec; }
        if (lane == NSG - 1u) { s_tot[0] = eb + b; s_tot[1] = ec + c; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint off = s_t[sg] + pc;
    const uint stride = E + 1u;
    if (tid < E && cnt > 0u) {
        if (cnt <= 4u) ITEMS[s_s[sg] + ps] = uint4(tid, off, cnt, 0u);
        else           ITEMS[stride + s_l[sg] + pl] = uint4(tid, off, cnt, 0u);
        uint pos = off;
        const uint pat = tid * 0x01010101u;
        for (uint i = 0u; i < SW; ++i) {
            const uint x = s_idx4[i] ^ pat;
            uint z = ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu);
            while (z != 0u) {
                SORTED[pos++] = i * 4u + (ctz(z) >> 3u);
                z &= z - 1u;
            }
        }
    }
    if (tid == 0u) {
        const uint n_sm = s_tot[0], n_lg = s_tot[1];
        uint dn_sm = n_sm, dn_lg = n_lg;
        if (M <= 4u) {
            ITEMS[n_sm] = uint4(E, S, M, 0u);
            dn_sm = n_sm + 1u;
        } else {
            ITEMS[stride + n_lg] = uint4(E, S, M, 0u);
            dn_lg = n_lg + 1u;
        }
        NIT[0] = n_sm;  NIT[1] = n_lg;
        NIT[2] = dn_sm; NIT[3] = dn_lg;
        INDIRECT[0]  = rt.gu_sm_gx;       INDIRECT[1]  = n_sm;  INDIRECT[2]  = 1u;
        INDIRECT[3]  = rt.gu_sm_gx >> 1u; INDIRECT[4]  = n_lg;  INDIRECT[5]  = 1u;
        INDIRECT[6]  = rt.dn_sm_gx;       INDIRECT[7]  = dn_sm; INDIRECT[8]  = 1u;
        INDIRECT[9]  = rt.dn_sm_gx << 1u; INDIRECT[10] = dn_lg; INDIRECT[11] = 1u;
    }
    if (tid < M) {
        SORTED[S + tid] = S + tid;
    }
}

// Unpack 16 raw Q3 weights (half_idx in {0,1} of a 32-weight 12B Q3 block) into 8 MMA A-pairs:
// out[0..3] = {(q0,q4),(q1,q5),(q2,q6),(q3,q7)}, out[4..7] = {(q8,q12),(q9,q13),(q10,q14),(q11,q15)}.
template <bool ALIGN2>
inline void moe_q3_unpack16_mma_t(const device uchar* blk32_p, uint half_idx, thread half2 (&out)[8]) {
    const half2 c1024 = half2(1024.0h);
    const uint3 uq = moe_ld12_t<ALIGN2>(blk32_p);
    const uint w0 = uq.x, w1 = uq.y, w2 = uq.z;
    if (half_idx == 0u) {
        const half2 p0 = as_type<half2>(( w0         & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p1 = as_type<half2>(((w0 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p2 = as_type<half2>(((w0 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p3 = as_type<half2>(((w0 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p4 = as_type<half2>(((w0 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p5 = as_type<half2>(( w1         & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p6 = as_type<half2>(((w1 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p7 = as_type<half2>(((w1 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
        out[0] = half2(p0.x, p2.x); out[1] = half2(p0.y, p2.y);
        out[2] = half2(p1.x, p3.x); out[3] = half2(p1.y, p3.y);
        out[4] = half2(p4.x, p6.x); out[5] = half2(p4.y, p6.y);
        out[6] = half2(p5.x, p7.x); out[7] = half2(p5.y, p7.y);
    } else {
        const half2 p8  = as_type<half2>(((w1 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p9  = as_type<half2>(((w1 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p10 = as_type<half2>(( w2         & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p11 = as_type<half2>(((w2 >> 3u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p12 = as_type<half2>(((w2 >> 6u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p13 = as_type<half2>(((w2 >> 9u)  & 0x00070007u) | 0x64006400u) - c1024;
        const half2 p14 = as_type<half2>(((w2 >> 12u) & 0x00070007u) | 0x64006400u) - c1024;
        const uint hi30 = ((w0 >> 15u) & 0x00010001u) | ((w1 >> 14u) & 0x00020002u) | ((w2 >> 13u) & 0x00040004u);
        const half2 p15 = as_type<half2>(hi30 | 0x64006400u) - c1024;
        out[0] = half2(p8.x,  p10.x); out[1] = half2(p8.y,  p10.y);
        out[2] = half2(p9.x,  p11.x); out[3] = half2(p9.y,  p11.y);
        out[4] = half2(p12.x, p14.x); out[5] = half2(p12.y, p14.y);
        out[6] = half2(p13.x, p15.x); out[7] = half2(p13.y, p15.y);
    }
}

// Bucket 0: Routed Gate/Up + SwiGLU SMALL (cnt = 1..4).
// Supports Q4_g32, Q4_g64, and Q3_g64 via FC_MOE_ROUTED_GS / FC_MOE_ROUTED_BITS.
// Grid (I / 4, n_sm, 1), 128 threads (4 SGs x 1 row/SG), 0 B TG SRAM, single xv[8] (zero register spill), ZERO barriers.
template <bool ALIGN2>
kernel void tfc_q4d_moe_gu_sm_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* MID [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const bool is_g32 = moe_r_is_g32();
    const uint rb = moe_routed_bits();
    const uint KD = FC_MOE_D, N = FC_MOE_I, KT = FC_MOE_K, NB = KD >> 5u, G = is_g32 ? NB : (KD >> 6u);
    const ulong b32 = (rb == 3u) ? 12ul : 16ul;
    const ulong row_b = ulong(NB) * b32;
    const ulong EW = ulong(N) * row_b, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const ulong o = ulong(tgid.x * 4u + sg);
    const device uchar* W_G = WG + ulong(e) * EW + o * row_b;
    const device uchar* S_G = SG + ulong(e) * ES + (o * G) * 2u;
    const device uchar* B_G = BG + ulong(e) * ES + (o * G) * 2u;
    const device uchar* W_U = WU + ulong(e) * EW + o * row_b;
    const device uchar* S_U = SU + ulong(e) * ES + (o * G) * 2u;
    const device uchar* B_U = BU + ulong(e) * ES + (o * G) * 2u;

    const device half* x0p = X + ulong(SORTED[p0 + 0u] / KT) * KD;
    if (cnt == 1u) {
        float ag0 = 0.0f, au0 = 0.0f;
        for (uint blk = lane; blk < NB; blk += 32u) {
            const uint g = is_g32 ? blk : (blk >> 1u);
            const float scg = moe_bf_t<ALIGN2>(S_G + g * 2u), big = moe_bf_t<ALIGN2>(B_G + g * 2u);
            const float scu = moe_bf_t<ALIGN2>(S_U + g * 2u), biu = moe_bf_t<ALIGN2>(B_U + g * 2u);
            half4 xv[8]; float xs = 0.0f;
            const device half4* xp = (const device half4*)(x0p + blk * 32u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            if (rb == 4u) {
                const uint4 qg = moe_ld16_t<ALIGN2>(W_G + blk * 16u);
                const uint4 qu = moe_ld16_t<ALIGN2>(W_U + blk * 16u);
                ag0 = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag0));
                au0 = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au0));
            } else {
                const uint3 qg = moe_ld12_t<ALIGN2>(W_G + blk * 12u);
                const uint3 qu = moe_ld12_t<ALIGN2>(W_U + blk * 12u);
                ag0 = fma(scg, moe_dot32_q3(qg, xv), fma(big, xs, ag0));
                au0 = fma(scu, moe_dot32_q3(qu, xv), fma(biu, xs, au0));
            }
        }
        const float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        if (lane == 0u) MID[ulong(p0) * N + o] = tfc_clamp_h(moe_silu(gv0) * uv0);
        return;
    }

    const device half* x1p = X + ulong(SORTED[p0 + 1u] / KT) * KD;
    const device half* x2p = (cnt > 2u) ? (X + ulong(SORTED[p0 + 2u] / KT) * KD) : x0p;
    const device half* x3p = (cnt > 3u) ? (X + ulong(SORTED[p0 + 3u] / KT) * KD) : x0p;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    for (uint blk = lane; blk < NB; blk += 32u) {
        const uint g = is_g32 ? blk : (blk >> 1u);
        const float scg = moe_bf_t<ALIGN2>(S_G + g * 2u), big = moe_bf_t<ALIGN2>(B_G + g * 2u);
        const float scu = moe_bf_t<ALIGN2>(S_U + g * 2u), biu = moe_bf_t<ALIGN2>(B_U + g * 2u);
        const uint xoff = blk * 32u;
        half4 xv[8];
        if (rb == 4u) {
            const uint4 qg = moe_ld16_t<ALIGN2>(W_G + blk * 16u);
            const uint4 qu = moe_ld16_t<ALIGN2>(W_U + blk * 16u);
            {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x0p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag0 = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag0));
                au0 = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au0));
            }
            {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x1p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag1 = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag1));
                au1 = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au1));
            }
            if (cnt > 2u) {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x2p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag2 = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag2));
                au2 = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au2));
            }
            if (cnt > 3u) {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x3p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag3 = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag3));
                au3 = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au3));
            }
        } else {
            const uint3 qg = moe_ld12_t<ALIGN2>(W_G + blk * 12u);
            const uint3 qu = moe_ld12_t<ALIGN2>(W_U + blk * 12u);
            {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x0p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag0 = fma(scg, moe_dot32_q3(qg, xv), fma(big, xs, ag0));
                au0 = fma(scu, moe_dot32_q3(qu, xv), fma(biu, xs, au0));
            }
            {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x1p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag1 = fma(scg, moe_dot32_q3(qg, xv), fma(big, xs, ag1));
                au1 = fma(scu, moe_dot32_q3(qu, xv), fma(biu, xs, au1));
            }
            if (cnt > 2u) {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x2p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag2 = fma(scg, moe_dot32_q3(qg, xv), fma(big, xs, ag2));
                au2 = fma(scu, moe_dot32_q3(qu, xv), fma(biu, xs, au2));
            }
            if (cnt > 3u) {
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(x3p + xoff);
                MOE_UNROLL for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                ag3 = fma(scg, moe_dot32_q3(qg, xv), fma(big, xs, ag3));
                au3 = fma(scu, moe_dot32_q3(qu, xv), fma(biu, xs, au3));
            }
        }
    }
    {
        const float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        const float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            MID[ulong(p0 + 0u) * N + o] = tfc_clamp_h(moe_silu(gv0) * uv0);
            MID[ulong(p0 + 1u) * N + o] = tfc_clamp_h(moe_silu(gv1) * uv1);
        }
    }
    if (cnt > 2u) {
        const float gv2 = simd_sum(ag2), uv2 = simd_sum(au2);
        if (lane == 0u) MID[ulong(p0 + 2u) * N + o] = tfc_clamp_h(moe_silu(gv2) * uv2);
    }
    if (cnt > 3u) {
        const float gv3 = simd_sum(ag3), uv3 = simd_sum(au3);
        if (lane == 0u) MID[ulong(p0 + 3u) * N + o] = tfc_clamp_h(moe_silu(gv3) * uv3);
    }
}

template [[host_name("tfc_q4d_moe_gu_sm")]]    kernel void tfc_q4d_moe_gu_sm_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_sm_a2")]] kernel void tfc_q4d_moe_gu_sm_impl<true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint);

// Bucket 1: Routed Gate/Up + SwiGLU LARGE (cnt = 5..32).
// Grid (I / 8, n_lg, 1), 128 threads (KS=4, TN=1 -> 8 cols/TG), 2080 B TG SRAM, dequantizes W ONCE per 16 tokens!
template <bool ALIGN2>
kernel void tfc_q4d_moe_gu_lg_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* MID [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const bool is_g32 = moe_r_is_g32();
    const uint rb = moe_routed_bits();
    const uint KD = FC_MOE_D, N = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, NB = KD >> 5u, G = is_g32 ? NB : (KD >> 6u);
    const ulong b32 = (rb == 3u) ? 12ul : 16ul;
    const ulong row_b = ulong(NB) * b32;
    const ulong EW = ulong(N) * row_b, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[1]) return;
    const uint4 item = ITEMS[(E + 1u) + tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * 8u;
    const device uchar* W_G = WG + ulong(e) * EW;
    const device uchar* S_G = SG + ulong(e) * ES;
    const device uchar* B_G = BG + ulong(e) * ES;
    const device uchar* W_U = WU + ulong(e) * EW;
    const device uchar* S_U = SU + ulong(e) * ES;
    const device uchar* B_U = BU + ulong(e) * ES;

    const uint G64 = KD >> 6u;
    const uint ntiles = (cnt + 7u) >> 3u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const ulong o = n0 + fm;
    float accg[4][2], accu[4][2];
    MOE_UNROLL for (uint h = 0u; h < 4u; ++h) {
        accg[h][0] = 0.0f; accg[h][1] = 0.0f;
        accu[h][0] = 0.0f; accu[h][1] = 0.0f;
    }
    uint arows0[4], arows1[4];
    MOE_UNROLL for (uint h = 0u; h < 4u; ++h) {
        const uint r0 = h * 8u + fn, r1 = r0 + 1u;
        arows0[h] = (r0 < cnt) ? (SORTED[p0 + r0] / KT) : 0u;
        arows1[h] = (r1 < cnt) ? (SORTED[p0 + r1] / KT) : 0u;
    }
    for (uint g = sg; g < G64; g += 4u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        const ulong soff = (o * G + gs_idx) * 2u;
        const float scg = moe_bf_t<ALIGN2>(S_G + soff), big = moe_bf_t<ALIGN2>(B_G + soff);
        const float scu = moe_bf_t<ALIGN2>(S_U + soff), biu = moe_bf_t<ALIGN2>(B_U + soff);
        const half2 scg_h = half2(half(scg)), big_h = half2(half(big));
        const half2 scu_h = half2(half(scu)), biu_h = half2(half(biu));
        uint2 wqg = uint2(0u), wqu = uint2(0u);
        half2 q3g[8], q3u[8];
        if (rb == 4u) {
            const ulong woff = o * row_b + ulong(g * 4u + b) * 8ul;
            wqg = moe_ld8_t<ALIGN2>(W_G + woff);
            wqu = moe_ld8_t<ALIGN2>(W_U + woff);
        } else {
            const ulong blk_off = o * row_b + ulong(g * 2u + (b >> 1u)) * 12ul;
            moe_q3_unpack16_mma_t<ALIGN2>(W_G + blk_off, b & 1u, q3g);
            moe_q3_unpack16_mma_t<ALIGN2>(W_U + blk_off, b & 1u, q3u);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        MOE_UNROLL for (uint hp = 0u; hp < 2u; ++hp) {
            const uint h0 = hp * 2u, h1 = h0 + 1u;
            if (hp == 0u || ntiles > 2u) {
                const bool has1 = h1 < ntiles;
                const bool m0a = (h0 * 8u + fn) < cnt, m1a = (h0 * 8u + fn + 1u) < cnt;
                const bool m0b = has1 && ((h1 * 8u + fn) < cnt), m1b = has1 && ((h1 * 8u + fn + 1u) < cnt);
                const device half* xr0a = X + ulong(arows0[h0]) * KD + kx;
                const device half* xr1a = X + ulong(arows1[h0]) * KD + kx;
                const half4 a0 = m0a ? *(const device half4*)(xr0a)      : half4(0.0h);
                const half4 a1 = m0a ? *(const device half4*)(xr0a + 8u) : half4(0.0h);
                const half4 c0 = m1a ? *(const device half4*)(xr1a)      : half4(0.0h);
                const half4 c1 = m1a ? *(const device half4*)(xr1a + 8u) : half4(0.0h);
                const device half* xr0b = X + ulong(arows0[h1]) * KD + kx;
                const device half* xr1b = X + ulong(arows1[h1]) * KD + kx;
                const half4 b0 = m0b ? *(const device half4*)(xr0b)      : half4(0.0h);
                const half4 b1 = m0b ? *(const device half4*)(xr0b + 8u) : half4(0.0h);
                const half4 d0 = m1b ? *(const device half4*)(xr1b)      : half4(0.0h);
                const half4 d1 = m1b ? *(const device half4*)(xr1b + 8u) : half4(0.0h);
                float s0a = 0.0f, s1a = 0.0f, s0b = 0.0f, s1b = 0.0f;
                if (!is_g32) {
                    s0a = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                        + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
                    s1a = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                        + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
                    s0a += simd_shuffle_xor(s0a, 2);  s1a += simd_shuffle_xor(s1a, 2);
                    s0a += simd_shuffle_xor(s0a, 4);  s1a += simd_shuffle_xor(s1a, 4);
                    s0a += simd_shuffle_xor(s0a, 16); s1a += simd_shuffle_xor(s1a, 16);
                    if (has1) {
                        s0b = (float(b0.x) + float(b0.y)) + (float(b0.z) + float(b0.w))
                            + (float(b1.x) + float(b1.y)) + (float(b1.z) + float(b1.w));
                        s1b = (float(d0.x) + float(d0.y)) + (float(d0.z) + float(d0.w))
                            + (float(d1.x) + float(d1.y)) + (float(d1.z) + float(d1.w));
                        s0b += simd_shuffle_xor(s0b, 2);  s1b += simd_shuffle_xor(s1b, 2);
                        s0b += simd_shuffle_xor(s0b, 4);  s1b += simd_shuffle_xor(s1b, 4);
                        s0b += simd_shuffle_xor(s0b, 16); s1b += simd_shuffle_xor(s1b, 16);
                    }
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
                if (has1) {
                    Bm1[0].thread_elements()[0] = b0.x; Bm1[0].thread_elements()[1] = d0.x;
                    Bm1[1].thread_elements()[0] = b0.y; Bm1[1].thread_elements()[1] = d0.y;
                    Bm1[2].thread_elements()[0] = b0.z; Bm1[2].thread_elements()[1] = d0.z;
                    Bm1[3].thread_elements()[0] = b0.w; Bm1[3].thread_elements()[1] = d0.w;
                    Bm1[4].thread_elements()[0] = b1.x; Bm1[4].thread_elements()[1] = d1.x;
                    Bm1[5].thread_elements()[0] = b1.y; Bm1[5].thread_elements()[1] = d1.y;
                    Bm1[6].thread_elements()[0] = b1.z; Bm1[6].thread_elements()[1] = d1.z;
                    Bm1[7].thread_elements()[0] = b1.w; Bm1[7].thread_elements()[1] = d1.w;
                }
                simdgroup_float8x8 Cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 Cg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 Cu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 Cu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if (rb == 4u) {
                    MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                        const uint wvg = (i == 0u) ? wqg.x : wqg.y;
                        const uint wvu = (i == 0u) ? wqu.x : wqu.y;
                        MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                            simdgroup_half8x8 Ag, Au;
                            const half2 rg = as_type<half2>(((wvg >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                            const half2 ru = as_type<half2>(((wvu >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                            const half2 hg = is_g32 ? fma(rg, scg_h, big_h) : rg;
                            const half2 hu = is_g32 ? fma(ru, scu_h, biu_h) : ru;
                            Ag.thread_elements()[0] = hg.x; Ag.thread_elements()[1] = hg.y;
                            Au.thread_elements()[0] = hu.x; Au.thread_elements()[1] = hu.y;
                            simdgroup_multiply_accumulate(Cg0, Ag, Bm0[4u * i + tt], Cg0);
                            simdgroup_multiply_accumulate(Cu0, Au, Bm0[4u * i + tt], Cu0);
                            if (has1) {
                                simdgroup_multiply_accumulate(Cg1, Ag, Bm1[4u * i + tt], Cg1);
                                simdgroup_multiply_accumulate(Cu1, Au, Bm1[4u * i + tt], Cu1);
                            }
                        }
                    }
                } else {
                    MOE_UNROLL for (uint k = 0u; k < 8u; ++k) {
                        simdgroup_half8x8 Ag, Au;
                        const half2 hg = is_g32 ? fma(q3g[k], scg_h, big_h) : q3g[k];
                        const half2 hu = is_g32 ? fma(q3u[k], scu_h, biu_h) : q3u[k];
                        Ag.thread_elements()[0] = hg.x; Ag.thread_elements()[1] = hg.y;
                        Au.thread_elements()[0] = hu.x; Au.thread_elements()[1] = hu.y;
                        simdgroup_multiply_accumulate(Cg0, Ag, Bm0[k], Cg0);
                        simdgroup_multiply_accumulate(Cu0, Au, Bm0[k], Cu0);
                        if (has1) {
                            simdgroup_multiply_accumulate(Cg1, Ag, Bm1[k], Cg1);
                            simdgroup_multiply_accumulate(Cu1, Au, Bm1[k], Cu1);
                        }
                    }
                }
                if (is_g32) {
                    accg[h0][0] += Cg0.thread_elements()[0]; accg[h0][1] += Cg0.thread_elements()[1];
                    accu[h0][0] += Cu0.thread_elements()[0]; accu[h0][1] += Cu0.thread_elements()[1];
                    if (has1) {
                        accg[h1][0] += Cg1.thread_elements()[0]; accg[h1][1] += Cg1.thread_elements()[1];
                        accu[h1][0] += Cu1.thread_elements()[0]; accu[h1][1] += Cu1.thread_elements()[1];
                    }
                } else {
                    accg[h0][0] = fma(scg, Cg0.thread_elements()[0], fma(big, s0a, accg[h0][0]));
                    accg[h0][1] = fma(scg, Cg0.thread_elements()[1], fma(big, s1a, accg[h0][1]));
                    accu[h0][0] = fma(scu, Cu0.thread_elements()[0], fma(biu, s0a, accu[h0][0]));
                    accu[h0][1] = fma(scu, Cu0.thread_elements()[1], fma(biu, s1a, accu[h0][1]));
                    if (has1) {
                        accg[h1][0] = fma(scg, Cg1.thread_elements()[0], fma(big, s0b, accg[h1][0]));
                        accg[h1][1] = fma(scg, Cg1.thread_elements()[1], fma(big, s1b, accg[h1][1]));
                        accu[h1][0] = fma(scu, Cu1.thread_elements()[0], fma(biu, s0b, accu[h1][0]));
                        accu[h1][1] = fma(scu, Cu1.thread_elements()[1], fma(biu, s1b, accu[h1][1]));
                    }
                }
            }
        }
    }
    threadgroup float red[2][4][65];
    const uint off = fm * 8u + fn;
    const uint e_id = lane + 32u * sg;
    MOE_UNROLL for (uint h = 0u; h < 4u; ++h) {
        if (h < ntiles) {
            if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            red[0][sg][off + 0u] = accg[h][0];
            red[0][sg][off + 1u] = accg[h][1];
            red[1][sg][off + 0u] = accu[h][0];
            red[1][sg][off + 1u] = accu[h][1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e_id < 64u) {
                const uint nl = e_id >> 3u, r = h * 8u + (e_id & 7u);
                if (r < cnt) {
                    const float gv = (red[0][0][e_id] + red[0][1][e_id]) + (red[0][2][e_id] + red[0][3][e_id]);
                    const float uv = (red[1][0][e_id] + red[1][1][e_id]) + (red[1][2][e_id] + red[1][3][e_id]);
                    MID[ulong(p0 + r) * N + n0 + nl] = tfc_clamp_h(moe_silu(gv) * uv);
                }
            }
        }
    }
}

template [[host_name("tfc_q4d_moe_gu_lg")]]    kernel void tfc_q4d_moe_gu_lg_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_lg_a2")]] kernel void tfc_q4d_moe_gu_lg_impl<true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint);

// Bucket 0: Routed + Shared Down SMALL (cnt = 1..4).
// Grid (D / 32, dn_sm, 1), 128 threads (4 SGs x 8 rows/SG), 0 B TG SRAM, single xv[8] (zero spill), FP32 SO.
template <bool ALIGN2>
kernel void tfc_q4d_moe_dn_sm_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device float* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, NB = KD >> 5u;
    if (tgid.y >= NIT[2]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * 32u;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint ebits = sh ? 4u : moe_routed_bits();
    const uint G = is_g32 ? NB : (KD >> 6u);
    const ulong b32 = (ebits == 3u) ? 12ul : 16ul;
    const ulong row_b = ulong(NB) * b32;
    const ulong EW = ulong(N) * row_b, ES = ulong(N) * G * 2u;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;

    const uint LPR = NB, RPP = 32u / LPR;
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint gh = is_g32 ? hl : (hl >> 1u);
    const uint ob = n0 + sg * 8u;
    const uint n_passes = 8u / RPP;
    const uint slot0 = sh ? p0 : SORTED[p0];
    if (cnt == 1u) {
        half4 xv[8]; float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + ulong(p0) * KD + hl * 32u);
        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
        for (uint p = 0u; p < n_passes; ++p) {
            const ulong o = ob + p * RPP + sub;
            const float sc = moe_bf_t<ALIGN2>(S_ + (o * G + gh) * 2u);
            const float bi = moe_bf_t<ALIGN2>(B_ + (o * G + gh) * 2u);
            float dotv;
            if (ebits == 4u) dotv = moe_dot32(moe_ld16_t<ALIGN2>(W_ + o * row_b + hl * 16u), xv);
            else             dotv = moe_dot32_q3(moe_ld12_t<ALIGN2>(W_ + o * row_b + hl * 12u), xv);
            float v = fma(sc, dotv, bi * xs);
            for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
            if (hl == 0u) SO[ulong(slot0) * N + o] = v;
        }
        return;
    }

    const uint slot1 = sh ? (p0 + 1u) : SORTED[p0 + 1u];
    const uint slot2 = (cnt > 2u) ? (sh ? (p0 + 2u) : SORTED[p0 + 2u]) : slot0;
    const uint slot3 = (cnt > 3u) ? (sh ? (p0 + 3u) : SORTED[p0 + 3u]) : slot0;
    const device half4* xp0 = (const device half4*)(MID + ulong(p0 + 0u) * KD + hl * 32u);
    const device half4* xp1 = (const device half4*)(MID + ulong(p0 + 1u) * KD + hl * 32u);
    const device half4* xp2 = (const device half4*)(MID + ulong((cnt > 2u) ? (p0 + 2u) : p0) * KD + hl * 32u);
    const device half4* xp3 = (const device half4*)(MID + ulong((cnt > 3u) ? (p0 + 3u) : p0) * KD + hl * 32u);
    for (uint p = 0u; p < n_passes; ++p) {
        const ulong o = ob + p * RPP + sub;
        const float sc = moe_bf_t<ALIGN2>(S_ + (o * G + gh) * 2u);
        const float bi = moe_bf_t<ALIGN2>(B_ + (o * G + gh) * 2u);
        half4 xv[8];
        float v0, v1, v2 = 0.0f, v3 = 0.0f;
        if (ebits == 4u) {
            const uint4 uq = moe_ld16_t<ALIGN2>(W_ + o * row_b + hl * 16u);
            {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp0[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v0 = fma(sc, moe_dot32(uq, xv), bi * xs);
            }
            {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp1[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v1 = fma(sc, moe_dot32(uq, xv), bi * xs);
            }
            if (cnt > 2u) {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp2[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v2 = fma(sc, moe_dot32(uq, xv), bi * xs);
            }
            if (cnt > 3u) {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp3[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v3 = fma(sc, moe_dot32(uq, xv), bi * xs);
            }
        } else {
            const uint3 uq = moe_ld12_t<ALIGN2>(W_ + o * row_b + hl * 12u);
            {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp0[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v0 = fma(sc, moe_dot32_q3(uq, xv), bi * xs);
            }
            {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp1[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v1 = fma(sc, moe_dot32_q3(uq, xv), bi * xs);
            }
            if (cnt > 2u) {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp2[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v2 = fma(sc, moe_dot32_q3(uq, xv), bi * xs);
            }
            if (cnt > 3u) {
                float xs = 0.0f;
                MOE_UNROLL for (uint t = 0u; t < 8u; ++t) { const half4 h = xp3[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                v3 = fma(sc, moe_dot32_q3(uq, xv), bi * xs);
            }
        }
        for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) {
            v0 += simd_shuffle_xor(v0, off);
            v1 += simd_shuffle_xor(v1, off);
            if (cnt > 2u) v2 += simd_shuffle_xor(v2, off);
            if (cnt > 3u) v3 += simd_shuffle_xor(v3, off);
        }
        if (hl == 0u) {
            SO[ulong(slot0) * N + o] = v0;
            SO[ulong(slot1) * N + o] = v1;
            if (cnt > 2u) SO[ulong(slot2) * N + o] = v2;
            if (cnt > 3u) SO[ulong(slot3) * N + o] = v3;
        }
    }
}

template [[host_name("tfc_q4d_moe_dn_sm")]]    kernel void tfc_q4d_moe_dn_sm_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device float*, constant TfcMoeRt&, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_sm_a2")]] kernel void tfc_q4d_moe_dn_sm_impl<true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device float*, constant TfcMoeRt&, uint2, uint, uint);

// Bucket 1: Routed + Shared Down LARGE (cnt = 5..32, incl. sh_down for M = 5..32).
// Grid (D / 16, dn_lg, 1), 128 threads (KS=4, TN=2 -> 16 cols/TG), 2080 B TG SRAM, FP32 SO, dequantizes W ONCE per 16 tokens!
template <bool ALIGN2>
kernel void tfc_q4d_moe_dn_lg_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device float* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, NB = KD >> 5u;
    if (tgid.y >= NIT[3]) return;
    const uint4 item = ITEMS[(E + 1u) + tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * 16u;
    const bool sh = e >= E;
    const bool is_g32 = sh ? moe_sh_is_g32() : moe_r_is_g32();
    const uint ebits = sh ? 4u : moe_routed_bits();
    const uint G = is_g32 ? NB : (KD >> 6u);
    const ulong b32 = (ebits == 3u) ? 12ul : 16ul;
    const ulong row_b = ulong(NB) * b32;
    const ulong EW = ulong(N) * row_b, ES = ulong(N) * G * 2u;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;

    const uint G64 = KD >> 6u;
    const uint ntiles = (cnt + 7u) >> 3u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    float acc[4][2][2];
    MOE_UNROLL for (uint h = 0u; h < 4u; ++h)
        MOE_UNROLL for (uint t = 0u; t < 2u; ++t) { acc[h][t][0] = 0.0f; acc[h][t][1] = 0.0f; }

    for (uint g = sg; g < G64; g += 4u) {
        const uint gs_idx = is_g32 ? ((g << 1u) + (b >> 1u)) : g;
        uint2 wq[2];
        half2 q3w[2][8];
        float sc[2], bi[2];
        MOE_UNROLL for (uint t = 0u; t < 2u; ++t) {
            const ulong o = n0 + 8u * t + fm;
            sc[t] = moe_bf_t<ALIGN2>(S_ + (o * G + gs_idx) * 2u);
            bi[t] = moe_bf_t<ALIGN2>(B_ + (o * G + gs_idx) * 2u);
            if (ebits == 4u) {
                wq[t] = moe_ld8_t<ALIGN2>(W_ + o * row_b + ulong(g * 4u + b) * 8ul);
            } else {
                wq[t] = uint2(0u);
                moe_q3_unpack16_mma_t<ALIGN2>(W_ + o * row_b + ulong(g * 2u + (b >> 1u)) * 12ul, b & 1u, q3w[t]);
            }
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        MOE_UNROLL for (uint hp = 0u; hp < 2u; ++hp) {
            const uint h0 = hp * 2u, h1 = h0 + 1u;
            if (hp == 0u || ntiles > 2u) {
                const bool has1 = h1 < ntiles;
                const uint r0a = h0 * 8u + fn, r1a = r0a + 1u;
                const uint r0b = h1 * 8u + fn, r1b = r0b + 1u;
                const bool m0a = r0a < cnt, m1a = r1a < cnt;
                const bool m0b = has1 && (r0b < cnt), m1b = has1 && (r1b < cnt);
                const device half* xr0a = MID + ulong(m0a ? (p0 + r0a) : p0) * KD + kx;
                const device half* xr1a = MID + ulong(m1a ? (p0 + r1a) : p0) * KD + kx;
                const half4 a0 = m0a ? *(const device half4*)(xr0a)      : half4(0.0h);
                const half4 a1 = m0a ? *(const device half4*)(xr0a + 8u) : half4(0.0h);
                const half4 c0 = m1a ? *(const device half4*)(xr1a)      : half4(0.0h);
                const half4 c1 = m1a ? *(const device half4*)(xr1a + 8u) : half4(0.0h);
                const device half* xr0b = MID + ulong(m0b ? (p0 + r0b) : p0) * KD + kx;
                const device half* xr1b = MID + ulong(m1b ? (p0 + r1b) : p0) * KD + kx;
                const half4 b0 = m0b ? *(const device half4*)(xr0b)      : half4(0.0h);
                const half4 b1 = m0b ? *(const device half4*)(xr0b + 8u) : half4(0.0h);
                const half4 d0 = m1b ? *(const device half4*)(xr1b)      : half4(0.0h);
                const half4 d1 = m1b ? *(const device half4*)(xr1b + 8u) : half4(0.0h);
                float s0a = 0.0f, s1a = 0.0f, s0b = 0.0f, s1b = 0.0f;
                if (!is_g32) {
                    s0a = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                        + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
                    s1a = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                        + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
                    s0a += simd_shuffle_xor(s0a, 2);  s1a += simd_shuffle_xor(s1a, 2);
                    s0a += simd_shuffle_xor(s0a, 4);  s1a += simd_shuffle_xor(s1a, 4);
                    s0a += simd_shuffle_xor(s0a, 16); s1a += simd_shuffle_xor(s1a, 16);
                    if (has1) {
                        s0b = (float(b0.x) + float(b0.y)) + (float(b0.z) + float(b0.w))
                            + (float(b1.x) + float(b1.y)) + (float(b1.z) + float(b1.w));
                        s1b = (float(d0.x) + float(d0.y)) + (float(d0.z) + float(d0.w))
                            + (float(d1.x) + float(d1.y)) + (float(d1.z) + float(d1.w));
                        s0b += simd_shuffle_xor(s0b, 2);  s1b += simd_shuffle_xor(s1b, 2);
                        s0b += simd_shuffle_xor(s0b, 4);  s1b += simd_shuffle_xor(s1b, 4);
                        s0b += simd_shuffle_xor(s0b, 16); s1b += simd_shuffle_xor(s1b, 16);
                    }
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
                if (has1) {
                    Bm1[0].thread_elements()[0] = b0.x; Bm1[0].thread_elements()[1] = d0.x;
                    Bm1[1].thread_elements()[0] = b0.y; Bm1[1].thread_elements()[1] = d0.y;
                    Bm1[2].thread_elements()[0] = b0.z; Bm1[2].thread_elements()[1] = d0.z;
                    Bm1[3].thread_elements()[0] = b0.w; Bm1[3].thread_elements()[1] = d0.w;
                    Bm1[4].thread_elements()[0] = b1.x; Bm1[4].thread_elements()[1] = d1.x;
                    Bm1[5].thread_elements()[0] = b1.y; Bm1[5].thread_elements()[1] = d1.y;
                    Bm1[6].thread_elements()[0] = b1.z; Bm1[6].thread_elements()[1] = d1.z;
                    Bm1[7].thread_elements()[0] = b1.w; Bm1[7].thread_elements()[1] = d1.w;
                }
                MOE_UNROLL for (uint t = 0u; t < 2u; ++t) {
                    const half2 sc_h = half2(half(sc[t])), bi_h = half2(half(bi[t]));
                    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    if (ebits == 4u) {
                        MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                            const uint wv = (i == 0u) ? wq[t].x : wq[t].y;
                            MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                                simdgroup_half8x8 A;
                                const half2 raw = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                                const half2 hv = is_g32 ? fma(raw, sc_h, bi_h) : raw;
                                A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                                simdgroup_multiply_accumulate(C0, A, Bm0[4u * i + tt], C0);
                                if (has1) simdgroup_multiply_accumulate(C1, A, Bm1[4u * i + tt], C1);
                            }
                        }
                    } else {
                        MOE_UNROLL for (uint k = 0u; k < 8u; ++k) {
                            simdgroup_half8x8 A;
                            const half2 hv = is_g32 ? fma(q3w[t][k], sc_h, bi_h) : q3w[t][k];
                            A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                            simdgroup_multiply_accumulate(C0, A, Bm0[k], C0);
                            if (has1) simdgroup_multiply_accumulate(C1, A, Bm1[k], C1);
                        }
                    }
                    if (is_g32) {
                        acc[h0][t][0] += C0.thread_elements()[0]; acc[h0][t][1] += C0.thread_elements()[1];
                        if (has1) { acc[h1][t][0] += C1.thread_elements()[0]; acc[h1][t][1] += C1.thread_elements()[1]; }
                    } else {
                        acc[h0][t][0] = fma(sc[t], C0.thread_elements()[0], fma(bi[t], s0a, acc[h0][t][0]));
                        acc[h0][t][1] = fma(sc[t], C0.thread_elements()[1], fma(bi[t], s1a, acc[h0][t][1]));
                        if (has1) {
                            acc[h1][t][0] = fma(sc[t], C1.thread_elements()[0], fma(bi[t], s0b, acc[h1][t][0]));
                            acc[h1][t][1] = fma(sc[t], C1.thread_elements()[1], fma(bi[t], s1b, acc[h1][t][1]));
                        }
                    }
                }
            }
        }
    }
    threadgroup float red[4][2][65];
    const uint off = fm * 8u + fn;
    const uint e0 = lane + 32u * sg;
    MOE_UNROLL for (uint h = 0u; h < 4u; ++h) {
        if (h < ntiles) {
            if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            MOE_UNROLL for (uint t = 0u; t < 2u; ++t) {
                red[sg][t][off + 0u] = acc[h][t][0];
                red[sg][t][off + 1u] = acc[h][t][1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint col = e0 & 15u, rl = e0 >> 4u, r = h * 8u + rl;
            if (r < cnt) {
                const uint t = col >> 3u, nl = col & 7u;
                const uint slot = sh ? (p0 + r) : SORTED[p0 + r];
                const uint ri = nl * 8u + rl;
                const float v = (red[0][t][ri] + red[1][t][ri]) + (red[2][t][ri] + red[3][t][ri]);
                SO[ulong(slot) * N + n0 + col] = v;
            }
        }
    }
}

template [[host_name("tfc_q4d_moe_dn_lg")]]    kernel void tfc_q4d_moe_dn_lg_impl<false>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device float*, constant TfcMoeRt&, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_lg_a2")]] kernel void tfc_q4d_moe_dn_lg_impl<true >(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device float*, constant TfcMoeRt&, uint2, uint, uint);

// Fused deterministic FP32 slot reduction + HyperConn stream inject epilogue (M = 4..32).
kernel void tfc_q4d_moe_reduce_inj(
    const device float4* SO  [[buffer(0)]],
    const device float*  WT  [[buffer(1)]],
    const device float*  SGT [[buffer(2)]],
    device float4*       Y   [[buffer(3)]],
    device float4*       H   [[buffer(4)]],
    const device float*  INJ [[buffer(5)]],
    constant TfcMoeRt&   rt  [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D4 = FC_MOE_D >> 2u, KT = FC_MOE_K, HC = FC_MOE_HC;
    const uint i = gid.x, m = gid.y;
    if (i >= D4 || m >= rt.M) return;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < KT; ++k) {
        acc = fma(float4(WT[ulong(m) * KT + k]), SO[(ulong(m) * KT + k) * D4 + i], acc);
    }
    acc = fma(float4(SGT[m]), SO[(ulong(rt.M) * KT + m) * D4 + i], acc);
    Y[ulong(m) * D4 + i] = acc;
    for (uint s = 0u; s < HC; ++s) {
        const ulong hi = (ulong(m) * HC + s) * D4 + i;
        H[hi] = fma(float4(INJ[m * HC + s]), acc, H[hi]);
    }
}

// Deterministic FP32 slot reduction without HC inject (for non-inject encode() grouped path, M = 4..32).
kernel void tfc_q4d_moe_reduce_f32(
    const device float4* SO  [[buffer(0)]],
    const device float*  WT  [[buffer(1)]],
    const device float*  SGT [[buffer(2)]],
    device float4*       Y   [[buffer(3)]],
    constant TfcMoeRt&   rt  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D4 = FC_MOE_D >> 2u, KT = FC_MOE_K;
    const uint i = gid.x, m = gid.y;
    if (i >= D4 || m >= rt.M) return;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < KT; ++k) {
        acc = fma(float4(WT[ulong(m) * KT + k]), SO[(ulong(m) * KT + k) * D4 + i], acc);
    }
    acc = fma(float4(SGT[m]), SO[(ulong(rt.M) * KT + m) * D4 + i], acc);
    Y[ulong(m) * D4 + i] = acc;
}
