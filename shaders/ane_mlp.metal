#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_math.h"
#include "mometal_abi.h"
using namespace metal;

// ============================================================================
// MLP kernels over the Neural Engine's 4-bit weights (hf4 and lut4)
//    They read the pages of the ANE's compiled model.hwx, mapped into a Metal
//    buffer without a copy: 4 bits per weight, no per-group scale or bias.
//    The <bool IS_LUT4> templates cover hf4 (uniform 4-bit, scale and offset per
//    output channel) and lut4 (a 16-entry FP16 table in bytes 0..31 of the chunk
//    header, expanded into a 1,024-byte byte-pair table in threadgroup memory).
//    G=8 layout: groups of 8 output rows, 16 chunks, 128 rows per slot.
// ============================================================================

// Optional function constants. An undefined one (or a zero one, except FC_ANE_HDR) falls back to AneShareParams.
constant uint FC_ANE_HID   [[function_constant(0)]];
constant uint FC_ANE_INTER [[function_constant(1)]];
constant uint FC_ANE_SUB   [[function_constant(2)]];
constant uint FC_ANE_DK    [[function_constant(3)]];
constant uint FC_ANE_NSB   [[function_constant(4)]];
constant uint FC_ANE_HDR   [[function_constant(5)]];
constant bool FC_ANE_IS_LUT [[function_constant(6)]]; // false = hf4 (uniform), true = lut4 (16-entry table)

inline half2 ane_dq4_f16_xored(uint w_xored, uint sh) {
    uint u = w_xored >> sh;
    return as_type<half2>(ushort2(u & 0xFu, (u >> 4) & 0xFu) | ushort2(0x6400u));
}

template<uint TG_THREADS>
inline void ane_load_lut2(
    const device uint* chunk0,
    threadgroup half2* s_lut2,
    uint tid
) {
    const device half* lv = (const device half*)chunk0;
    if (TG_THREADS >= 256u) {
        s_lut2[tid] = half2(lv[tid & 15u], lv[tid >> 4]);
    } else {
        s_lut2[tid]        = half2(lv[tid & 15u], lv[tid >> 4]);
        s_lut2[tid + 128u] = half2(lv[(tid + 128u) & 15u], lv[(tid + 128u) >> 4]);
    }
}

template<bool IS_LUT4>
inline void ane_qmv_acc8_f1(
    uint w_raw, float xv,
    const threadgroup half2* s_lut2,
    thread float* acc
) {
    if (IS_LUT4) {
        #pragma clang loop unroll(full)
        for (uint cp = 0u; cp < 4u; ++cp) {
            half2 ww = s_lut2[(w_raw >> (8u * cp)) & 0xFFu];
            acc[2u * cp + 0u] = fma(float(ww.x), xv, acc[2u * cp + 0u]);
            acc[2u * cp + 1u] = fma(float(ww.y), xv, acc[2u * cp + 1u]);
        }
    } else {
        uint wx = w_raw ^ 0x88888888u;
        #pragma clang loop unroll(full)
        for (uint cp = 0u; cp < 4u; ++cp) {
            uint u = wx >> (8u * cp);
            half2 ww = half2(ushort2(u & 0xFu, (u >> 4) & 0xFu));
            acc[2u * cp + 0u] = fma(float(ww.x), xv, acc[2u * cp + 0u]);
            acc[2u * cp + 1u] = fma(float(ww.y), xv, acc[2u * cp + 1u]);
        }
    }
}

template<bool IS_LUT4>
inline void ane_store_b8(
    uint w_raw,
    const threadgroup half2* s_lut2,
    const thread half2 sc[4],
    const thread half2 bi[4],
    threadgroup half2* dst
) {
    if (IS_LUT4) {
        dst[0] = s_lut2[(w_raw >>  0u) & 0xFFu] * sc[0];
        dst[1] = s_lut2[(w_raw >>  8u) & 0xFFu] * sc[1];
        dst[2] = s_lut2[(w_raw >> 16u) & 0xFFu] * sc[2];
        dst[3] = s_lut2[(w_raw >> 24u) & 0xFFu] * sc[3];
    } else {
        uint wx = w_raw ^ 0x88888888u;
        dst[0] = fma(ane_dq4_f16_xored(wx,  0u) - half2(1024.0h), sc[0], bi[0]);
        dst[1] = fma(ane_dq4_f16_xored(wx,  8u) - half2(1024.0h), sc[1], bi[1]);
        dst[2] = fma(ane_dq4_f16_xored(wx, 16u) - half2(1024.0h), sc[2], bi[2]);
        dst[3] = fma(ane_dq4_f16_xored(wx, 24u) - half2(1024.0h), sc[3], bi[3]);
    }
}

// ============================================================================
// Kernel implementations (hf4 and lut4)
// ============================================================================

template<uint BM_TILES, bool IS_LUT4>
inline void ane_mma4_bm(
    uint2 w_lo, uint2 w_hi, uint sh,
    const threadgroup half2* s_lut2,
    const thread simdgroup_half8x8 Af[BM_TILES][4],
    thread simdgroup_float8x8* C,
    uint c_stride
) {
    uint w[4] = {w_lo.x, w_lo.y, w_hi.x, w_hi.y};
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        simdgroup_half8x8 B;
        half2 h = IS_LUT4 ? s_lut2[(w[q] >> sh) & 0xFFu] : ane_dq4_f16_xored(w[q], sh);
        B.thread_elements()[0] = h.x;
        B.thread_elements()[1] = h.y;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            simdgroup_multiply_accumulate(C[r * c_stride], Af[r][q], B, C[r * c_stride]);
        }
    }
}

// SwiGLU, weights unpacked straight into simdgroup matrices (BM = 8, 16 or 24). For lut4 the tables first use red_g.
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_swiglu_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup float*          red_g,
    threadgroup float*          red_u,
    threadgroup float*          red_sx,
    uint2 tgid,
    uint  lane,
    uint  sg
) {
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS       = SUB >> 3;
    const uint tgs_sb    = SUB >> 4;
    const uint total_tgs = NSB * tgs_sb;

    const uint m0 = tgid.y * BM;
    if (tgid.x >= total_tgs || m0 >= p.M) return;

    const uint sb    = tgid.x / tgs_sb;
    const uint rem   = tgid.x - sb * tgs_sb;
    const uint slot0 = (rem >> 4) * 2u;
    const uint ch    = rem & 15u;
    const uint G0    = sb * NGS + slot0 * 16u + ch;
    const uint G1    = G0 + 16u;

    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    const device uint* ch_g = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g];
    const device uint* ch_u = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u];

    const uint tid = sg * 32u + lane;
    threadgroup half2* s_lut2_g = IS_LUT4 ? (threadgroup half2*)red_g : nullptr;
    threadgroup half2* s_lut2_u = IS_LUT4 ? (s_lut2_g + 256u) : nullptr;
    if (IS_LUT4) {
        ane_load_lut2<TG_THREADS>(ch_g, s_lut2_g, tid);
        ane_load_lut2<TG_THREADS>(ch_u, s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh  = 4u * fn;

    const device uint* pg0 = ch_g + 16u + (ulong)slot0 * gw_g + hdr_g + 4u * fm;
    const device uint* pg1 = pg0 + gw_g;
    const device uint* pu0 = ch_u + 16u + (ulong)slot0 * gw_u + hdr_u + 4u * fm;
    const device uint* pu1 = pu0 + gw_u;
    const bool even_u4_g = (hdr_g & 2u) == 0u;
    const bool even_u4_u = (hdr_u & 2u) == 0u;

    bool mok[BM_TILES];
    const device half* xr[BM_TILES];
    float sx[BM_TILES];
    simdgroup_float8x8 Cg[BM_TILES][2];
    simdgroup_float8x8 Cu[BM_TILES][2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint gm = m0 + r * 8u + fm;
        mok[r] = gm < p.M;
        xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * HID;
        sx[r]  = 0.0f;
        Cg[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cg[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint ko = sg * 32u; ko < HID; ko += KS * 32u) {
        simdgroup_half8x8 Af[BM_TILES][4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
            half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
            if (!IS_LUT4) {
                sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
            }
            Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
            Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
            Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
            Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
        }

        uint4 w0 = even_u4_g ? *(const device uint4*)(pg0 + ko)
                             : uint4(*(const device uint2*)(pg0 + ko), *(const device uint2*)(pg0 + ko + 2u));
        uint4 w1 = *(const device uint4*)(pg1 + ko);
        if (!IS_LUT4) { w0 ^= uint4(0x88888888u); w1 ^= uint4(0x88888888u); }
        ane_mma4_bm<BM_TILES, IS_LUT4>(w0.xy, w0.zw, sh, s_lut2_g, Af, &Cg[0][0], 2u);

        uint4 w2 = even_u4_u ? *(const device uint4*)(pu0 + ko)
                             : uint4(*(const device uint2*)(pu0 + ko), *(const device uint2*)(pu0 + ko + 2u));
        ane_mma4_bm<BM_TILES, IS_LUT4>(w1.xy, w1.zw, sh, s_lut2_g, Af, &Cg[0][1], 2u);

        uint4 w3 = *(const device uint4*)(pu1 + ko);
        if (!IS_LUT4) { w2 ^= uint4(0x88888888u); w3 ^= uint4(0x88888888u); }
        ane_mma4_bm<BM_TILES, IS_LUT4>(w2.xy, w2.zw, sh, s_lut2_u, Af, &Cu[0][0], 2u);
        ane_mma4_bm<BM_TILES, IS_LUT4>(w3.xy, w3.zw, sh, s_lut2_u, Af, &Cu[0][1], 2u);
    }

    if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint row = r * 8u + fm;
        if (!IS_LUT4) {
            sx[r] += simd_shuffle_xor(sx[r], 1);
            sx[r] += simd_shuffle_xor(sx[r], 8);
            if (fn == 0u) red_sx[sg * BM + row] = sx[r];
        }
        uint base0 = (sg * 2u + 0u) * (BM * 8u) + row * 8u + fn;
        uint base1 = (sg * 2u + 1u) * (BM * 8u) + row * 8u + fn;
        red_g[base0]      = Cg[r][0].thread_elements()[0];
        red_g[base0 + 1u] = Cg[r][0].thread_elements()[1];
        red_g[base1]      = Cg[r][1].thread_elements()[0];
        red_g[base1 + 1u] = Cg[r][1].thread_elements()[1];
        red_u[base0]      = Cu[r][0].thread_elements()[0];
        red_u[base0 + 1u] = Cu[r][0].thread_elements()[1];
        red_u[base1]      = Cu[r][1].thread_elements()[0];
        red_u[base1 + 1u] = Cu[r][1].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 2u * BM * 8u; e += TG_THREADS) {
        uint t  = (e >= BM * 8u) ? 1u : 0u;
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M) {
            float g = 0.0f, u = 0.0f, sx_tot = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                g += red_g[(k * 2u + t) * (BM * 8u) + rc];
                u += red_u[(k * 2u + t) * (BM * 8u) + rc];
                if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
            }
            uint oc = ((t == 0u) ? G0 : G1) * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 so_g = SO[oc];
                float2 so_u = SO[INTER + oc];
                gv = (g - so_g.y * sx_tot) * so_g.x;
                uv = (u - so_u.y * sx_tot) * so_u.x;
            }
            Y[(ulong)gm_out * INTER + oc] = clamp_f16(silu_f32(gv) * uv);
        }
    }
}

// Split-K down_proj, same weight path (BM = 8, 16 or 24, KS = 4). The split count sk is n_tg.z, at most 2 * NSB.
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_down_sk_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup float*          red,
    threadgroup float*          red_sx,
    uint3 tgid,
    uint3 n_tg,
    uint  lane,
    uint  sg
) {
    constexpr uint TN = 4u;
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint total_tgx    = ((slots_per_ch + 3u) >> 2) * 16u;

    const uint m0 = tgid.y * BM;
    const uint sk = min(max(1u, n_tg.z), n_q);
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;
    if (tgid.x >= total_tgx || m0 >= p.M || tgid.z >= sk || q_start >= q_end) return;

    const uint slot0 = (tgid.x >> 4) * TN;
    const uint ch    = tgid.x & 15u;
    const uint tid   = sg * 32u + lane;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh    = 4u * fn;

    const uint s0 = min(slot0 + 0u, slots_per_ch - 1u);
    const uint s1 = min(slot0 + 1u, slots_per_ch - 1u);
    const uint s2 = min(slot0 + 2u, slots_per_ch - 1u);
    const uint s3 = min(slot0 + 3u, slots_per_ch - 1u);

    constexpr uint N_OUT = (TN * BM * 8u + TG_THREADS - 1u) / TG_THREADS;
    float out_acc[N_OUT];
    #pragma clang loop unroll(full)
    for (uint oi = 0u; oi < N_OUT; ++oi) out_acc[oi] = 0.0f;

    threadgroup half2* s_lut2 = IS_LUT4 ? (threadgroup half2*)red : nullptr;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;

        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<TG_THREADS>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* pw_base = chunk_base + 16u + hdr + 4u * fm;
        const device uint* pw0 = pw_base + (ulong)s0 * gw;
        const device uint* pw1 = pw_base + (ulong)s1 * gw;
        const device uint* pw2 = pw_base + (ulong)s2 * gw;
        const device uint* pw3 = pw_base + (ulong)s3 * gw;
        const bool even_u4 = (hdr & 2u) == 0u;
        const bool ok_u4_1 = even_u4 || ((s1 & 1u) == 1u);
        const bool ok_u4_2 = even_u4 || ((s2 & 1u) == 1u);
        const bool ok_u4_3 = even_u4 || ((s3 & 1u) == 1u);

        bool mok[BM_TILES];
        const device half* xr[BM_TILES];
        float sx[BM_TILES];
        simdgroup_float8x8 C[BM_TILES][TN];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint gm = m0 + r * 8u + fm;
            mok[r] = gm < p.M;
            xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * INTER + (ulong)q * DK;
            sx[r]  = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) C[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint ko = sg * 32u; ko < DK; ko += KS * 32u) {
            simdgroup_half8x8 Af[BM_TILES][4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_TILES; ++r) {
                half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
                half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
                if (!IS_LUT4) {
                    sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                           + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
                }
                Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
                Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
                Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
                Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
            }

            const device uint* p0 = pw0 + ko;
            const device uint* p1 = pw1 + ko;
            const device uint* p2 = pw2 + ko;
            const device uint* p3 = pw3 + ko;

            uint4 w0 = even_u4 ? *(const device uint4*)(p0)
                               : uint4(*(const device uint2*)(p0), *(const device uint2*)(p0 + 2u));
            uint4 w1 = ok_u4_1 ? *(const device uint4*)(p1)
                               : uint4(*(const device uint2*)(p1), *(const device uint2*)(p1 + 2u));
            if (!IS_LUT4) { w0 ^= uint4(0x88888888u); w1 ^= uint4(0x88888888u); }
            ane_mma4_bm<BM_TILES, IS_LUT4>(w0.xy, w0.zw, sh, s_lut2, Af, &C[0][0], TN);

            uint4 w2 = ok_u4_2 ? *(const device uint4*)(p2)
                               : uint4(*(const device uint2*)(p2), *(const device uint2*)(p2 + 2u));
            ane_mma4_bm<BM_TILES, IS_LUT4>(w1.xy, w1.zw, sh, s_lut2, Af, &C[0][1], TN);

            uint4 w3 = ok_u4_3 ? *(const device uint4*)(p3)
                               : uint4(*(const device uint2*)(p3), *(const device uint2*)(p3 + 2u));
            if (!IS_LUT4) { w2 ^= uint4(0x88888888u); w3 ^= uint4(0x88888888u); }
            ane_mma4_bm<BM_TILES, IS_LUT4>(w2.xy, w2.zw, sh, s_lut2, Af, &C[0][2], TN);
            ane_mma4_bm<BM_TILES, IS_LUT4>(w3.xy, w3.zw, sh, s_lut2, Af, &C[0][3], TN);
        }

        if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint so_down_base = 2u * INTER + q * HID;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint row = r * 8u + fm;
            if (!IS_LUT4) {
                sx[r] += simd_shuffle_xor(sx[r], 1);
                sx[r] += simd_shuffle_xor(sx[r], 8);
                if (fn == 0u) red_sx[sg * BM + row] = sx[r];
            }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
                red[base]      = C[r][t].thread_elements()[0];
                red[base + 1u] = C[r][t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint oi = 0u;
        for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
            uint t  = e / (BM * 8u);
            uint rc = e - t * (BM * 8u);
            uint m  = rc >> 3;
            uint c  = rc & 7u;
            uint gm_out = m0 + m;
            if (gm_out < p.M && (slot0 + t) < slots_per_ch) {
                float sx_tot = 0.0f;
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < KS; ++k) {
                    if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
                    acc += red[(k * TN + t) * (BM * 8u) + rc];
                }
                uint o = ((slot0 + t) * 16u + ch) * 8u + c;
                float out_v;
                if (IS_LUT4) {
                    out_v = acc * SO[so_down_base + o].x;
                } else {
                    float2 sd = SO[so_down_base + o];
                    out_v = (acc - sd.y * sx_tot) * sd.x;
                }
                out_acc[oi] += out_v;
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong sk_stride = (ulong)p.M * HID;
    uint oi = 0u;
    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M && (slot0 + t) < slots_per_ch) {
            uint o = ((slot0 + t) * 16u + ch) * 8u + c;
            partY[(ulong)tgid.z * sk_stride + (ulong)gm_out * HID + o] = out_acc[oi];
        }
    }
}

// M=1 gate, up and SiLU as a matrix-vector product -> half Y[INTER]
template<bool IS_LUT4>
inline void ane_swiglu_m1_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint tgid,
    uint lane,
    uint sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint total_g      = NSB * NGS;
    if (tgid * 4u >= total_g) return;

    const uint sb_tg = (tgid * 4u) / NGS;
    const uint li_g  = sb_tg * 4u + 0u;
    const uint li_u  = sb_tg * 4u + 1u;
    if (IS_LUT4) {
        const uint tid = sg * 32u + lane;
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gidx = tgid * 4u + sg;
    if (gidx >= total_g) return;

    const uint rem   = gidx - sb_tg * NGS;
    const uint ch    = rem / slots_per_ch;
    const uint slot  = rem - ch * slots_per_ch;
    const uint G0    = sb_tg * NGS + slot * 16u + ch;

    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    const device uint* pg = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                            + 16u + (ulong)slot * gw_g + hdr_g;
    const device uint* pu = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                            + 16u + (ulong)slot * gw_u + hdr_u;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;

    for (uint k = lane * 4u; k < HID; k += 128u) {
        half4 xv = *(const device half4*)(X + k);
        float4 xf = float4(xv);
        if (!IS_LUT4) sx += (xf.x + xf.y) + (xf.z + xf.w);
        uint2 g0 = *(const device uint2*)(pg + k);
        uint2 g1 = *(const device uint2*)(pg + k + 2u);
        uint2 u0 = *(const device uint2*)(pu + k);
        uint2 u1 = *(const device uint2*)(pu + k + 2u);
        uint gw4[4] = {g0.x, g0.y, g1.x, g1.y};
        uint uw4[4] = {u0.x, u0.y, u1.x, u1.y};
        float x4[4] = {xf.x, xf.y, xf.z, xf.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            ane_qmv_acc8_f1<IS_LUT4>(gw4[j], x4[j], s_lut2_g, ag);
            ane_qmv_acc8_f1<IS_LUT4>(uw4[j], x4[j], s_lut2_u, au);
        }
    }

    if (!IS_LUT4) sx = simd_sum(sx);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
        float g = simd_sum(ag[c]);
        float u = simd_sum(au[c]);
        if (lane == 0u) {
            uint oc = G0 * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 sg0 = SO[oc];
                float2 su0 = SO[INTER + oc];
                gv = (g - (sg0.y - 1024.0f) * sx) * sg0.x;
                uv = (u - (su0.y - 1024.0f) * sx) * su0.x;
            }
            Y[oc] = clamp_f16(silu_f32(gv) * uv);
        }
    }
}

// M=1 down_proj as a matrix-vector product. Grid layer tgid.z is input block q of 2 * NSB -> partY[2 * NSB, HID]
template<bool IS_LUT4>
inline void ane_down_m1_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 3u) >> 2;
    if (tgid.x >= 16u * tg_per_ch || tgid.z >= n_q) return;

    const uint ch   = tgid.x / tg_per_ch;
    const uint slot = (tgid.x - ch * tg_per_ch) * 4u + sg;
    const bool slot_ok = (slot < slots_per_ch);
    const uint go   = slot * 16u + ch;
    const uint q    = tgid.z;
    const uint sb   = q >> 1;
    const uint li   = sb * 4u + 2u + (q & 1u);
    const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];

    if (IS_LUT4) {
        ane_load_lut2<128u>(chunk_base, s_lut2, sg * 32u + lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!slot_ok) return;

    const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint gw  = hdr + DK;
    const device uint* pw = chunk_base + 16u + (ulong)slot * gw + hdr;
    const device half* xr = X + (ulong)q * DK;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;

    for (uint k = lane * 4u; k < DK; k += 128u) {
        half4 xv = *(const device half4*)(xr + k);
        float4 xf = float4(xv);
        if (!IS_LUT4) sx += (xf.x + xf.y) + (xf.z + xf.w);
        uint2 u0 = *(const device uint2*)(pw + k);
        uint2 u1 = *(const device uint2*)(pw + k + 2u);
        uint w4[4] = {u0.x, u0.y, u1.x, u1.y};
        float x4[4] = {xf.x, xf.y, xf.z, xf.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            ane_qmv_acc8_f1<IS_LUT4>(w4[j], x4[j], s_lut2, acc);
        }
    }

    if (!IS_LUT4) sx = simd_sum(sx);
    const uint so_down_base = 2u * INTER + q * HID;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
        float v = simd_sum(acc[c]);
        if (lane == 0u) {
            uint o = go * 8u + c;
            float out_v;
            if (IS_LUT4) {
                out_v = v * SO[so_down_base + o].x;
            } else {
                float2 sd = SO[so_down_base + o];
                out_v = (v - (sd.y - 1024.0f) * sx) * sd.x;
            }
            partY[(ulong)q * HID + o] = out_v;
        }
    }
}

// Tiled gate and up for prefill (BM=64, BN=64, BK=32). tgid.z selects gate (0) or up (1).
template<bool IS_LUT4>
inline void ane_tiled_gateup_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               gate_out,
    device float*               up_out,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint tiles_sb     = (NGS + 7u) >> 3;
    const uint total_tiles  = NSB * tiles_sb;
    const uint m0           = tgid.y * 64u;
    if (tgid.x >= total_tiles || m0 >= p.M || tgid.z >= 2u) return;

    const uint sb      = tgid.x / tiles_sb;
    const uint tile    = tgid.x - sb * tiles_sb;
    const uint li      = sb * 4u + tgid.z;
    const uint hdr     = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint gw      = hdr + HID;
    const uint so_base = tgid.z * INTER;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_slot  = tid >> 4;
    const uint w_k     = (tid & 15u) * 2u;
    const uint flat    = tile * 8u + w_slot;
    const bool flat_ok = flat < NGS;
    const uint flat_c  = flat_ok ? flat : 0u;
    const uint ch      = flat_c / slots_per_ch;
    const uint slot    = flat_c - ch * slots_per_ch;
    const uint G_s     = sb * NGS + slot * 16u + ch;
    const device uint* w_ptr = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                               + 16u + (ulong)slot * gw + hdr + w_k;

    half2 sc2[4], bi2[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 s0 = SO[so_base + G_s * 8u + 2u * c + 0u];
        float2 s1 = SO[so_base + G_s * 8u + 2u * c + 1u];
        sc2[c] = flat_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
        bi2[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x))
            : half2(0.0h);
    }

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + c_a);
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
        }

        uint2 u2 = flat_ok ? *(const device uint2*)(w_ptr + k0) : uint2(0u);
        uint ws[2] = {u2.x, u2.y};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            ane_store_b8<IS_LUT4>(ws[j], s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + j][w_slot * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y = (tgid.z == 0u) ? gate_out : up_out;
    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint G_out[4];
    bool G_ok[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint fo = tile * 8u + (sg_n >> 3) + j;
        G_ok[j] = fo < NGS;
        uint foc = G_ok[j] ? fo : 0u;
        uint co = foc / slots_per_ch;
        uint so = foc - co * slots_per_ch;
        G_out[j] = sb * NGS + so * 16u + co;
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (G_ok[j]) {
                    *(device float2*)(yr + G_out[j] * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// Tiled down_proj for prefill (BM=64, BN=64, BK=32). One pass sums all 2 * NSB input blocks and adds them to Y.
template<bool IS_LUT4>
inline void ane_tiled_down_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 7u) >> 3;
    const uint m0           = tgid.y * 64u;
    if (tgid.x >= 16u * tg_per_ch || m0 >= p.M) return;

    const uint ch    = tgid.x / tg_per_ch;
    const uint slot0 = (tgid.x - ch * tg_per_ch) * 8u;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_slot  = tid >> 4;
    const uint w_k     = (tid & 15u) * 2u;
    const uint slot    = slot0 + w_slot;
    const bool slot_ok = slot < slots_per_ch;
    const uint slot_c  = slot_ok ? slot : 0u;
    const uint go_s    = slot_c * 16u + ch;

    for (uint q = 0u; q < n_q; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;
        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* w_ptr = chunk_base + 16u + (ulong)slot_c * gw + hdr + w_k;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID;

        half2 sc2[4], bi2[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 s0 = SO[so_down_base + go_s * 8u + 2u * c + 0u];
            float2 s1 = SO[so_down_base + go_s * 8u + 2u * c + 1u];
            sc2[c] = slot_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
            bi2[c] = (!IS_LUT4 && slot_ok)
                ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x))
                : half2(0.0h);
        }

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k0 + c_a);
                da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
            }

            uint2 u2 = slot_ok ? *(const device uint2*)(w_ptr + k0) : uint2(0u);
            uint ws[2] = {u2.x, u2.y};
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                ane_store_b8<IS_LUT4>(ws[j], s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + j][w_slot * 8u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint sl_out = slot0 + (sg_n >> 3) + j;
                if (sl_out < slots_per_ch) {
                    uint go = sl_out * 16u + ch;
                    device float2* yp = (device float2*)(yr + go * 8u + fn);
                    *yp = *yp + float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// Double-buffered SwiGLU, BM=32, BN=32, BK=32 -> half Y[M, INTER]. Two buffers alternate: one barrier per K block.
template<bool IS_LUT4>
inline void ane_swiglu_tiled32_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sBg)[32][36],
    threadgroup half            (*sBu)[32][36],
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint tiles_sb     = (NGS + 3u) >> 2;
    const uint total_tiles  = NSB * tiles_sb;
    const uint m0           = tgid.y * 32u;
    if (tgid.x >= total_tiles || m0 >= p.M || HID == 0u) return;

    const uint sb    = tgid.x / tiles_sb;
    const uint tile  = tgid.x - sb * tiles_sb;
    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;

    const uint w_slot  = tid >> 5;
    const uint w_k     = tid & 31u;
    const uint flat    = tile * 4u + w_slot;
    const bool flat_ok = flat < NGS;
    const uint flat_c  = flat_ok ? flat : 0u;
    const uint ch      = flat_c / slots_per_ch;
    const uint slot    = flat_c - ch * slots_per_ch;
    const uint G_s     = sb * NGS + slot * 16u + ch;

    const device uint* wg_ptr = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                                + 16u + (ulong)slot * gw_g + hdr_g + w_k;
    const device uint* wu_ptr = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                                + 16u + (ulong)slot * gw_u + hdr_u + w_k;

    half2 sc_g[4], bi_g[4], sc_u[4], bi_u[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 sog0 = SO[G_s * 8u + 2u * c + 0u];
        float2 sog1 = SO[G_s * 8u + 2u * c + 1u];
        float2 sou0 = SO[INTER + G_s * 8u + 2u * c + 0u];
        float2 sou1 = SO[INTER + G_s * 8u + 2u * c + 1u];
        sc_g[c] = flat_ok ? half2(half(sog0.x), half(sog1.x)) : half2(0.0h);
        bi_g[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(sog0.y - 1024.0f) * sog0.x), half(-(sog1.y - 1024.0f) * sog1.x)) : half2(0.0h);
        sc_u[c] = flat_ok ? half2(half(sou0.x), half(sou1.x)) : half2(0.0h);
        bi_u[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(sou0.y - 1024.0f) * sou0.x), half(-(sou1.y - 1024.0f) * sou1.x)) : half2(0.0h);
    }

    // Prologue: load the k0 = 0 block into buffer 0.
    {
        threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + c_a);
            da[0] = xp[0]; da[1] = xp[1];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h);
        }
        uint wg = flat_ok ? wg_ptr[0] : 0u;
        uint wu = flat_ok ? wu_ptr[0] : 0u;
        ane_store_b8<IS_LUT4>(wg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[0][w_k][w_slot * 8u]));
        ane_store_b8<IS_LUT4>(wu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[0][w_k][w_slot * 8u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        const uint cur = (k0 >> 5) & 1u;
        const uint nxt = cur ^ 1u;
        const uint k_nxt = k0 + 32u;
        const bool has_nxt = k_nxt < HID;

        half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
        uint nwg = 0u, nwu = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                nx0 = xp[0]; nx1 = xp[1];
            }
            if (flat_ok) {
                nwg = wg_ptr[k_nxt];
                nwu = wu_ptr[k_nxt];
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], bg[2], bu[2];
            simdgroup_load(a[0],  &sA[cur][sg_m][kk], 36);
            simdgroup_load(a[1],  &sA[cur][sg_m + 8u][kk], 36);
            simdgroup_load(bg[0], &sBg[cur][kk][sg_n], 36);
            simdgroup_load(bg[1], &sBg[cur][kk][sg_n + 8u], 36);
            simdgroup_load(bu[0], &sBu[cur][kk][sg_n], 36);
            simdgroup_load(bu[1], &sBu[cur][kk][sg_n + 8u], 36);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
            }
        }

        if (has_nxt) {
            threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
            da[0] = nx0; da[1] = nx1;
            ane_store_b8<IS_LUT4>(nwg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[nxt][w_k][w_slot * 8u]));
            ane_store_b8<IS_LUT4>(nwu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[nxt][w_k][w_slot * 8u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint G_out[2];
    bool G_ok[2];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        uint fo = tile * 4u + (sg_n >> 3) + j;
        G_ok[j] = fo < NGS;
        uint foc = G_ok[j] ? fo : 0u;
        uint co = foc / slots_per_ch;
        uint so = foc - co * slots_per_ch;
        G_out[j] = sb * NGS + so * 16u + co;
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device half* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                if (G_ok[j]) {
                    float g0 = acc_g[i][j].thread_elements()[0], g1 = acc_g[i][j].thread_elements()[1];
                    float u0 = acc_u[i][j].thread_elements()[0], u1 = acc_u[i][j].thread_elements()[1];
                    *(device half2*)(yr + G_out[j] * 8u + fn) = clamp_f16x2(float2(silu_f32(g0) * u0, silu_f32(g1) * u1));
                }
            }
        }
    }
}

// Double-buffered Split-K down_proj, BM=32, BN=32, BK=32 -> partY[sk, M, HID]
template<bool IS_LUT4>
inline void ane_down_tiled32_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sB)[32][36],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint3 n_tg,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 3u) >> 2;
    const uint m0           = tgid.y * 32u;
    if (tgid.x >= 16u * tg_per_ch || m0 >= p.M || DK == 0u) return;

    const uint ch       = tgid.x / tg_per_ch;
    const uint slot0    = (tgid.x - ch * tg_per_ch) * 4u;
    const uint sk       = min(max(1u, n_tg.z), n_q);
    if (tgid.z >= sk) return;
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;

    const uint w_slot  = tid >> 5;
    const uint w_k     = tid & 31u;
    const uint slot    = slot0 + w_slot;
    const bool slot_ok = slot < slots_per_ch;
    const uint slot_c  = slot_ok ? slot : 0u;
    const uint go_s    = slot_c * 16u + ch;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;
        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* w_ptr = chunk_base + 16u + (ulong)slot_c * gw + hdr + w_k;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID;

        half2 sc8[4], bi8[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 sd0 = SO[so_down_base + go_s * 8u + 2u * c + 0u];
            float2 sd1 = SO[so_down_base + go_s * 8u + 2u * c + 1u];
            sc8[c] = slot_ok ? half2(half(sd0.x), half(sd1.x)) : half2(0.0h);
            bi8[c] = (!IS_LUT4 && slot_ok)
                ? half2(half(-(sd0.y - 1024.0f) * sd0.x), half(-(sd1.y - 1024.0f) * sd1.x)) : half2(0.0h);
        }

        // Prologue for this q: load the k0 = 0 block into buffer 0.
        {
            threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + c_a);
                da[0] = xp[0]; da[1] = xp[1];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h);
            }
            uint w = slot_ok ? w_ptr[0] : 0u;
            ane_store_b8<IS_LUT4>(w, s_lut2, sc8, bi8, (threadgroup half2*)(&sB[0][w_k][w_slot * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            const uint cur = (k0 >> 5) & 1u;
            const uint nxt = cur ^ 1u;
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < DK;

            half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
            uint nw = 0u;
            if (has_nxt) {
                if (gm_ok) {
                    const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                    nx0 = xp[0]; nx1 = xp[1];
                }
                if (slot_ok) nw = w_ptr[k_nxt];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[2], b[2];
                simdgroup_load(a[0], &sA[cur][sg_m][kk], 36);
                simdgroup_load(a[1], &sA[cur][sg_m + 8u][kk], 36);
                simdgroup_load(b[0], &sB[cur][kk][sg_n], 36);
                simdgroup_load(b[1], &sB[cur][kk][sg_n + 8u], 36);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }

            if (has_nxt) {
                threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
                da[0] = nx0; da[1] = nx1;
                ane_store_b8<IS_LUT4>(nw, s_lut2, sc8, bi8, (threadgroup half2*)(&sB[nxt][w_k][w_slot * 8u]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const ulong sk_off = (ulong)tgid.z * ((ulong)p.M * HID);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = partY + sk_off + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint sl_out = slot0 + (sg_n >> 3) + j;
                if (sl_out < slots_per_ch) {
                    uint go = sl_out * 16u + ch;
                    *(device float2*)(yr + go * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// ============================================================================
// Entry points (12 kernels). FC_ANE_IS_LUT (6) selects hf4 or lut4 when the
// pipeline is built. Each branch declares its own threadgroup arrays, so the
// branch that is compiled out adds no threadgroup memory.
// ============================================================================

kernel void ane_mlp_swiglu_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup float red_g[8u * 2u * 64u];
        threadgroup float red_u[8u * 2u * 64u];
        ane_swiglu_bm_impl<8u, 1u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
    } else {
        threadgroup float red_g[8u * 2u * 64u];
        threadgroup float red_u[8u * 2u * 64u];
        threadgroup float red_sx[8u * 8u];
        ane_swiglu_bm_impl<8u, 1u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
    }
}

kernel void ane_mlp_down_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup float red[4u * 4u * 64u];
        ane_down_sk_bm_impl<4u, 1u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
    } else {
        threadgroup float red[4u * 4u * 64u];
        threadgroup float red_sx[4u * 8u];
        ane_down_sk_bm_impl<4u, 1u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
    }
}

kernel void ane_mlp_swiglu_m16_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup float red_g[4u * 2u * 128u];
        threadgroup float red_u[4u * 2u * 128u];
        ane_swiglu_bm_impl<4u, 2u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
    } else {
        threadgroup float red_g[4u * 2u * 128u];
        threadgroup float red_u[4u * 2u * 128u];
        threadgroup float red_sx[4u * 16u];
        ane_swiglu_bm_impl<4u, 2u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
    }
}

kernel void ane_mlp_swiglu_m24_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup float red_g[4u * 2u * 192u];
        threadgroup float red_u[4u * 2u * 192u];
        ane_swiglu_bm_impl<4u, 3u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
    } else {
        threadgroup float red_g[4u * 2u * 192u];
        threadgroup float red_u[4u * 2u * 192u];
        threadgroup float red_sx[4u * 24u];
        ane_swiglu_bm_impl<4u, 3u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
    }
}

kernel void ane_mlp_down_m16_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup float red[4u * 4u * 128u];
        ane_down_sk_bm_impl<4u, 2u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
    } else {
        threadgroup float red[4u * 4u * 128u];
        threadgroup float red_sx[4u * 16u];
        ane_down_sk_bm_impl<4u, 2u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
    }
}

kernel void ane_mlp_down_m24_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup float red[4u * 4u * 192u];
        ane_down_sk_bm_impl<4u, 3u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
    } else {
        threadgroup float red[4u * 4u * 192u];
        threadgroup float red_sx[4u * 24u];
        ane_down_sk_bm_impl<4u, 3u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
    }
}

kernel void ane_mlp_swiglu_m1(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup half2 s_lut2_g[256];
        threadgroup half2 s_lut2_u[256];
        ane_swiglu_m1_impl<true>(W, SO, X, Y, p, s_lut2_g, s_lut2_u, tgid, lane, sg);
    } else {
        ane_swiglu_m1_impl<false>(W, SO, X, Y, p, nullptr, nullptr, tgid, lane, sg);
    }
}

kernel void ane_mlp_down_m1_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup half2 s_lut2[256];
        ane_down_m1_sk_impl<true>(W, SO, X, partY, p, s_lut2, tgid, lane, sg);
    } else {
        ane_down_m1_sk_impl<false>(W, SO, X, partY, p, nullptr, tgid, lane, sg);
    }
}

kernel void ane_mlp_tiled_gateup(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* gate_out [[buffer(3)]], device float* up_out [[buffer(4)]],
    constant AneShareParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup half sA[64][36];
        threadgroup half sB[32][68];
        threadgroup half2 s_lut2[256];
        ane_tiled_gateup_impl<true>(W, SO, X, gate_out, up_out, p, sA, sB, s_lut2, tgid, tid, lane, sg);
    } else {
        threadgroup half sA[64][36];
        threadgroup half sB[32][68];
        ane_tiled_gateup_impl<false>(W, SO, X, gate_out, up_out, p, sA, sB, nullptr, tgid, tid, lane, sg);
    }
}

kernel void ane_mlp_tiled_down(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup half sA[64][36];
        threadgroup half sB[32][68];
        threadgroup half2 s_lut2[256];
        ane_tiled_down_impl<true>(W, SO, X, Y, p, sA, sB, s_lut2, tgid, tid, lane, sg);
    } else {
        threadgroup half sA[64][36];
        threadgroup half sB[32][68];
        ane_tiled_down_impl<false>(W, SO, X, Y, p, sA, sB, nullptr, tgid, tid, lane, sg);
    }
}

kernel void ane_mlp_swiglu_tiled32(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup half sA[2][32][36];
        threadgroup half sBg[2][32][36];
        threadgroup half sBu[2][32][36];
        threadgroup half2 s_lut2_g[256];
        threadgroup half2 s_lut2_u[256];
        ane_swiglu_tiled32_impl<true>(W, SO, X, Y, p, sA, sBg, sBu, s_lut2_g, s_lut2_u, tgid, tid, lane, sg);
    } else {
        threadgroup half sA[2][32][36];
        threadgroup half sBg[2][32][36];
        threadgroup half sBu[2][32][36];
        ane_swiglu_tiled32_impl<false>(W, SO, X, Y, p, sA, sBg, sBu, nullptr, nullptr, tgid, tid, lane, sg);
    }
}

kernel void ane_mlp_down_tiled32_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_LUT) {
        threadgroup half sA[2][32][36];
        threadgroup half sB[2][32][36];
        threadgroup half2 s_lut2[256];
        ane_down_tiled32_sk_impl<true>(W, SO, X, partY, p, sA, sB, s_lut2, tgid, n_tg, tid, lane, sg);
    } else {
        threadgroup half sA[2][32][36];
        threadgroup half sB[2][32][36];
        ane_down_tiled32_sk_impl<false>(W, SO, X, partY, p, sA, sB, nullptr, tgid, n_tg, tid, lane, sg);
    }
}
