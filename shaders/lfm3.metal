// Offline Metal 3.0 shader library for Liquid LFM3 hybrid models (gated short depthwise conv1d,
// sandwich RMSNorm, zero-tail partial RoPE + QK-norm + 32-slab paged KV16/KV8/KV4, per-head scalar
// sigmoid gate, small-N gate_proj GEMV, and Tile288 LM head argmax).
#include <metal_stdlib>
#include "mometal_fc.h"
#include "mometal_abi.h"
#include "mometal_math.h"
#include "core/mometal_load.h"
#include "core/kv_codec.h"

using namespace metal;

constant uint FC_LFM3_KV_BITS [[function_constant(FC_KV_BITS)]];
constant uint FC_LFM3_DIM_N   [[function_constant(FC_DIM_N)]];
constant uint FC_LFM3_DIM_K   [[function_constant(FC_DIM_K)]];

struct Lfm3NormParams {
    uint  M;
    uint  D;
    float eps;
    uint  flags; // bit 0: copy src->h; bit 1: apply post_norm; bit 2: compute next pre_norm
};

struct Lfm3ConvParams {
    uint M;
    uint D;
    uint L;
    uint has_bias;
};

struct Lfm3GateProjParams {
    uint M;
    uint Hq;
    uint D;
    uint pad0;
};

struct Lfm3AttnPrepParams {
    uint  M;
    uint  H;
    uint  Dh;
    uint  rope_angles;
    uint  start_pos;
    uint  pad0;
    float eps;
    float neg_log2_theta;
};

struct Lfm3HeadGateParams {
    uint M;
    uint Hq;
    uint Dh;
    uint pad0;
};

struct Lfm3Tile288 {
    uint2   w[32];
    ushort2 sb[8];
};

inline void lfm3_unpack8_h4(uint u, thread half4& qlo, thread half4& qhi) {
    const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    qlo = half4(h0.x, h1.x, h2.x, h3.x);
    qhi = half4(h0.y, h1.y, h2.y, h3.y);
}

inline float lfm3_dot16_q4_f16_regs(uint2 wq, half4 x0, half4 x1, half4 x2, half4 x3) {
    half4 ql0, qh0, ql1, qh1;
    lfm3_unpack8_h4(wq.x, ql0, qh0);
    lfm3_unpack8_h4(wq.y, ql1, qh1);
    float4 acc = fma(float4(ql0), float4(x0), float4(qh0) * float4(x1));
    acc        = fma(float4(ql1), float4(x2), fma(float4(qh1), float4(x3), acc));
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// ============================================================================
// 1. Copy (optional) + Direct-Weight RMSNorm -> FP16
//    Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void lfm3_embed_norm_f16(
    const device float*     src     [[buffer(0)]],
    device float*           dst_h   [[buffer(1)]],
    const device ushort*    norm_w  [[buffer(2)]],
    device half*            out_f16 [[buffer(3)]],
    constant Lfm3NormParams& p      [[buffer(4)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint D = p.D;
    const ulong off = (ulong)row * D;
    const device float* sp = src + off;
    device float* hp = dst_h + off;
    device half* yp = out_f16 + off;
    const bool do_copy = (p.flags & 1u) != 0u;

    threadgroup float smem[32];
    const uint sg = tid >> 5u, lane = tid & 31u, nsg = (tg_size + 31u) >> 5u;

    if ((D & 3u) == 0u && (D >> 2u) <= tg_size * 2u) {
        const uint n4 = D >> 2u;
        const device float4* sp4 = (const device float4*)sp;
        device float4* hp4 = (device float4*)hp;
        device half4* yp4 = (device half4*)yp;
        const uint tid1 = tid + tg_size;
        const bool ok0 = tid < n4;
        const bool ok1 = tid1 < n4;

        float4 v0 = ok0 ? sp4[tid] : float4(0.0f);
        float4 v1 = ok1 ? sp4[tid1] : float4(0.0f);
        if (do_copy) {
            if (ok0) hp4[tid] = v0;
            if (ok1) hp4[tid1] = v1;
        }
        float sq = dot(v0, v0) + dot(v1, v1);
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        if (ok0) yp4[tid]  = clamp_f16x4(v0 * (inv_rms * bf16x4_load_f32(norm_w, tid * 4u)));
        if (ok1) yp4[tid1] = clamp_f16x4(v1 * (inv_rms * bf16x4_load_f32(norm_w, tid1 * 4u)));
    } else {
        float sq = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float v = sp[i];
            if (do_copy) hp[i] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        for (uint i = tid; i < D; i += tg_size) {
            yp[i] = clamp_f16(sp[i] * inv_rms * bf16_to_f32(norm_w[i]));
        }
    }
}

// ============================================================================
// 2. Fused Sandwich Post-Norm + Residual Add + Next Pre-Norm -> FP16
//    y_n = use_post_norm ? rmsnorm(y, w_post) : y
//    h   = h + y_n
//    if do_next_norm: out_f16 = clamp_f16(rmsnorm(h, w_next))
//    Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void lfm3_sandwich_norm_f16(
    const device float*     branch_y [[buffer(0)]],
    device float*           hid      [[buffer(1)]],
    const device ushort*    w_post   [[buffer(2)]],
    const device ushort*    w_next   [[buffer(3)]],
    device half*            out_f16  [[buffer(4)]],
    constant Lfm3NormParams& p       [[buffer(5)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint D = p.D;
    const ulong off = (ulong)row * D;
    const device float* yp = branch_y + off;
    device float* hp = hid + off;
    device half* outp = out_f16 + off;
    const bool use_post = (p.flags & 2u) != 0u;
    const bool do_next  = (p.flags & 4u) != 0u;

    threadgroup float smem[32];
    const uint sg = tid >> 5u, lane = tid & 31u, nsg = (tg_size + 31u) >> 5u;

    if ((D & 3u) == 0u && (D >> 2u) <= tg_size * 2u) {
        const uint n4 = D >> 2u;
        const device float4* yp4 = (const device float4*)yp;
        device float4* hp4 = (device float4*)hp;
        device half4* out4 = (device half4*)outp;
        const uint tid1 = tid + tg_size;
        const bool ok0 = tid < n4;
        const bool ok1 = tid1 < n4;

        float4 y0 = ok0 ? yp4[tid] : float4(0.0f);
        float4 y1 = ok1 ? yp4[tid1] : float4(0.0f);

        if (use_post) {
            float sq_y = simd_sum(dot(y0, y0) + dot(y1, y1));
            if (lane == 0u) smem[sg] = sq_y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_y = smem[0];
            if (ok0) y0 *= inv_y * bf16x4_load_f32(w_post, tid * 4u);
            if (ok1) y1 *= inv_y * bf16x4_load_f32(w_post, tid1 * 4u);
        }

        float4 h0 = ok0 ? (hp4[tid] + y0) : float4(0.0f);
        float4 h1 = ok1 ? (hp4[tid1] + y1) : float4(0.0f);
        if (ok0) hp4[tid] = h0;
        if (ok1) hp4[tid1] = h1;

        if (do_next) {
            float sq_h = simd_sum(dot(h0, h0) + dot(h1, h1));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) smem[sg] = sq_h;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_h = smem[0];
            if (ok0) out4[tid]  = clamp_f16x4(h0 * (inv_h * bf16x4_load_f32(w_next, tid * 4u)));
            if (ok1) out4[tid1] = clamp_f16x4(h1 * (inv_h * bf16x4_load_f32(w_next, tid1 * 4u)));
        }
    } else {
        float inv_y = 1.0f;
        if (use_post) {
            float sq_y = 0.0f;
            for (uint i = tid; i < D; i += tg_size) {
                float v = yp[i];
                sq_y = fma(v, v, sq_y);
            }
            sq_y = simd_sum(sq_y);
            if (lane == 0u) smem[sg] = sq_y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inv_y = smem[0];
        }

        float sq_h = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float yn = use_post ? (yp[i] * inv_y * bf16_to_f32(w_post[i])) : yp[i];
            float hv = hp[i] + yn;
            hp[i] = hv;
            sq_h = fma(hv, hv, sq_h);
        }

        if (do_next) {
            sq_h = simd_sum(sq_h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) smem[sg] = sq_h;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_h = smem[0];
            for (uint i = tid; i < D; i += tg_size) {
                outp[i] = clamp_f16(hp[i] * inv_h * bf16_to_f32(w_next[i]));
            }
        }
    }
}

// ============================================================================
// 3. Gated Short Depthwise Causal Conv1D (L = 7 fast path + generic L <= 16)
//    bcx layout: [M, 3 * D] = [B (0..D-1), C (D..2D-1), x (2D..3D-1)]
//    conv_w layout: BF16 [D, L] (k = 0 is oldest tap t-(L-1), k = L-1 is current t)
//    conv_state layout: FP32 [L-1, D] (row-major by tap for coalesced channel access)
// ============================================================================
kernel void lfm3_short_conv_seq(
    const device float*      bcx        [[buffer(0)]],
    const device ushort*     conv_w     [[buffer(1)]],
    const device ushort*     conv_bias  [[buffer(2)]],
    device float*            conv_state [[buffer(3)]],
    device half*             out_f16    [[buffer(4)]],
    constant Lfm3ConvParams& p          [[buffer(5)]],
    uint d                              [[thread_position_in_grid]]
) {
    const uint D = p.D;
    if (d >= D || p.M == 0u) return;
    const ulong stride_bcx = (ulong)D * 3ul;
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(conv_bias[d]) : 0.0f;

    if (p.L == 7u) {
        const device ushort* wp = conv_w + (ulong)d * 7ul;
        const float w0 = bf16_to_f32(wp[0]);
        const float w1 = bf16_to_f32(wp[1]);
        const float w2 = bf16_to_f32(wp[2]);
        const float w3 = bf16_to_f32(wp[3]);
        const float w4 = bf16_to_f32(wp[4]);
        const float w5 = bf16_to_f32(wp[5]);
        const float w6 = bf16_to_f32(wp[6]);

        float s0 = conv_state[0ul * D + d];
        float s1 = conv_state[1ul * D + d];
        float s2 = conv_state[2ul * D + d];
        float s3 = conv_state[3ul * D + d];
        float s4 = conv_state[4ul * D + d];
        float s5 = conv_state[5ul * D + d];

        for (uint t = 0u; t < p.M; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row];
            const float cv = bcx[row + D];
            const float xv = bcx[row + 2ul * D];
            const float uv = bv * xv;

            float acc = fma(s0, w0, bias);
            acc = fma(s1, w1, acc);
            acc = fma(s2, w2, acc);
            acc = fma(s3, w3, acc);
            acc = fma(s4, w4, acc);
            acc = fma(s5, w5, acc);
            acc = fma(uv, w6, acc);

            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);

            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = s4;
            s4 = s5;
            s5 = uv;
        }

        conv_state[0ul * D + d] = s0;
        conv_state[1ul * D + d] = s1;
        conv_state[2ul * D + d] = s2;
        conv_state[3ul * D + d] = s3;
        conv_state[4ul * D + d] = s4;
        conv_state[5ul * D + d] = s5;
    } else {
        const uint L = min(p.L, 16u);
        const uint K = L - 1u;
        float w[16];
        float s[16];
        const device ushort* wp = conv_w + (ulong)d * L;
        for (uint k = 0u; k < L; ++k) w[k] = bf16_to_f32(wp[k]);
        for (uint k = 0u; k < K; ++k) s[k] = conv_state[(ulong)k * D + d];

        for (uint t = 0u; t < p.M; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row];
            const float cv = bcx[row + D];
            const float xv = bcx[row + 2ul * D];
            const float uv = bv * xv;

            float acc = bias;
            for (uint k = 0u; k < K; ++k) acc = fma(s[k], w[k], acc);
            acc = fma(uv, w[K], acc);

            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);

            for (uint k = 0u; k + 1u < K; ++k) s[k] = s[k + 1u];
            if (K > 0u) s[K - 1u] = uv;
        }
        for (uint k = 0u; k < K; ++k) conv_state[(ulong)k * D + d] = s[k];
    }
}

// Tiled prefill conv (read-only conv_state, zero race across time tiles).
// Grid: (ceil_div(D, 64), ceil_div(M, 32), 1), TG: (64, 1, 1)
kernel void lfm3_short_conv_prefill(
    const device float*      bcx        [[buffer(0)]],
    const device ushort*     conv_w     [[buffer(1)]],
    const device ushort*     conv_bias  [[buffer(2)]],
    const device float*      conv_state [[buffer(3)]],
    device half*             out_f16    [[buffer(4)]],
    constant Lfm3ConvParams& p          [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    const uint D = p.D;
    const uint d = tgid.x * 64u + tid;
    const uint t0 = tgid.y * 32u;
    if (d >= D || t0 >= p.M) return;
    const uint t_end = min(p.M, t0 + 32u);
    const ulong stride_bcx = (ulong)D * 3ul;
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(conv_bias[d]) : 0.0f;

    if (p.L == 7u) {
        const device ushort* wp = conv_w + (ulong)d * 7ul;
        const float w0 = bf16_to_f32(wp[0]);
        const float w1 = bf16_to_f32(wp[1]);
        const float w2 = bf16_to_f32(wp[2]);
        const float w3 = bf16_to_f32(wp[3]);
        const float w4 = bf16_to_f32(wp[4]);
        const float w5 = bf16_to_f32(wp[5]);
        const float w6 = bf16_to_f32(wp[6]);

        float s[6];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 6u; ++j) {
            const int pos = int(t0) - 6 + int(j);
            if (pos < 0) {
                s[j] = conv_state[(ulong)(pos + 6) * D + d];
            } else {
                const ulong r = (ulong)uint(pos) * stride_bcx + d;
                s[j] = bcx[r] * bcx[r + 2ul * D];
            }
        }
        float s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3], s4 = s[4], s5 = s[5];

        for (uint t = t0; t < t_end; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row];
            const float cv = bcx[row + D];
            const float xv = bcx[row + 2ul * D];
            const float uv = bv * xv;

            float acc = fma(s0, w0, bias);
            acc = fma(s1, w1, acc);
            acc = fma(s2, w2, acc);
            acc = fma(s3, w3, acc);
            acc = fma(s4, w4, acc);
            acc = fma(s5, w5, acc);
            acc = fma(uv, w6, acc);

            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);

            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = s4;
            s4 = s5;
            s5 = uv;
        }
    } else {
        const uint L = min(p.L, 16u);
        const uint K = L - 1u;
        float w[16];
        float s[16];
        const device ushort* wp = conv_w + (ulong)d * L;
        for (uint k = 0u; k < L; ++k) w[k] = bf16_to_f32(wp[k]);
        for (uint j = 0u; j < K; ++j) {
            const int pos = int(t0) - int(K) + int(j);
            if (pos < 0) {
                s[j] = conv_state[(ulong)(pos + int(K)) * D + d];
            } else {
                const ulong r = (ulong)uint(pos) * stride_bcx + d;
                s[j] = bcx[r] * bcx[r + 2ul * D];
            }
        }
        for (uint t = t0; t < t_end; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row];
            const float cv = bcx[row + D];
            const float xv = bcx[row + 2ul * D];
            const float uv = bv * xv;

            float acc = bias;
            for (uint k = 0u; k < K; ++k) acc = fma(s[k], w[k], acc);
            acc = fma(uv, w[K], acc);
            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);

            for (uint k = 0u; k + 1u < K; ++k) s[k] = s[k + 1u];
            if (K > 0u) s[K - 1u] = uv;
        }
    }
}

// Tail state update after lfm3_short_conv_prefill (M >= L - 1).
// Grid: (ceil_div(D, 256), 1, 1), TG: (256, 1, 1)
kernel void lfm3_short_conv_state_tail(
    const device float*      bcx        [[buffer(0)]],
    device float*            conv_state [[buffer(1)]],
    constant Lfm3ConvParams& p          [[buffer(2)]],
    uint d                              [[thread_position_in_grid]]
) {
    const uint D = p.D;
    const uint K = min(p.L, 16u) - 1u;
    if (d >= D || p.M < K) return;
    const ulong stride_bcx = (ulong)D * 3ul;
    const uint base_t = p.M - K;
    for (uint j = 0u; j < K; ++j) {
        const ulong r = (ulong)(base_t + j) * stride_bcx + d;
        conv_state[(ulong)j * D + d] = bcx[r] * bcx[r + 2ul * D];
    }
}

// ============================================================================
// 4. Small-N Q4_g64 Attention Gate Projection (M <= 8, N = Hq = 16, K = D)
//    Grid: (ceil_div(Hq, 4), M, 1), TG: (128, 1, 1)
// ============================================================================
kernel void lfm3_gate_proj_gemv(
    const device uchar*          W [[buffer(0)]],
    const device uchar*          S [[buffer(1)]],
    const device uchar*          B [[buffer(2)]],
    const device half*           X [[buffer(3)]],
    device float*                Y [[buffer(4)]],
    constant Lfm3GateProjParams& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint o = tgid.x * 4u + sg;
    const uint m = tgid.y;
    if (o >= p.Hq || m >= p.M) return;

    const uint K = p.D;
    const uint KW = K >> 3u;
    const uint KG = K >> 6u;
    const device half* xr = X + (ulong)m * K;

    float acc = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u;
        const uint g  = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(xr + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j];
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        const uint4 uq = tfc_ld_u32x4(W, (ulong)o * KW + wi, false);
        const float sc = tfc_bf16f(tfc_ld_u16(S, (ulong)o * KG + g));
        const float bi = tfc_bf16f(tfc_ld_u16(B, (ulong)o * KG + g));
        acc = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc));
    }
    const float v = simd_sum(acc);
    if (lane == 0u) Y[(ulong)m * p.Hq + o] = v;
}

// ============================================================================
// 5. LFM3 Zero-Tail Partial RoPE + Per-Head Direct-Weight QK RMSNorm + Paged KV
//    LFM3 RoPE pairs (j, j + Dh/2) across full Dh:
//      for j < rope_angles:  inv_freq[j] = theta^(-2*j / Dh)
//      for j >= rope_angles: inv_freq[j] = 0 (unrotated identity)
// ============================================================================
inline void lfm3_apply_zero_tail_rope(
    thread float (&v)[8],
    uint  Dh,
    uint  rope_angles,
    float neg_log2_theta,
    uint  pos,
    uint  lane
) {
    const uint half_d = Dh >> 1u;
    const uint half_vecs = half_d >> 5u; // 2 for Dh=128, 4 for Dh=256, 1 for Dh=64
    const float inv_dh_2 = 2.0f / float(Dh);
    for (uint b = 0u; b < half_vecs; ++b) {
        const uint j = b * 32u + lane;
        if (j < rope_angles) {
            const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_dh_2));
            float c;
            const float s = sincos(float(pos) * inv_freq, c);
            const float x0 = v[b];
            const float x1 = v[b + half_vecs];
            v[b]             = fma(x0, c, -x1 * s);
            v[b + half_vecs] = fma(x1, c,  x0 * s);
        }
    }
}

// In-place Q norm + zero-tail RoPE on FP32 Q [M, Hq, Dh].
// Grid: (Hq, M, 1), TG: (32, 1, 1)
kernel void lfm3_q_prep(
    device float*                q_buf  [[buffer(0)]],
    const device ushort*         q_norm [[buffer(1)]],
    constant Lfm3AttnPrepParams& p      [[buffer(2)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.H || t >= p.M) return;

    device float* qptr = q_buf + ((ulong)t * p.H + h) * p.Dh;
    const uint n_vec = min((p.Dh + 31u) >> 5u, 8u);
    float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        const float x = (idx < p.Dh) ? qptr[idx] : 0.0f;
        qv[i] = x;
        sq = fma(x, x, sq);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dh) + p.eps);
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        if (idx < p.Dh) qv[i] = qv[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    lfm3_apply_zero_tail_rope(qv, p.Dh, p.rope_angles, p.neg_log2_theta, p.start_pos + t, lane);

    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        if (idx < p.Dh) qptr[idx] = qv[i];
    }
}

// K norm + zero-tail RoPE + paged 32-slab KV write (KV16 / KV8 / KV4, exact unified_attn layout).
// Grid: (Hkv, M, 1), TG: (32, 1, 1)
kernel void lfm3_kv_prep_paged(
    const device float*          k_in            [[buffer(0)]],
    const device float*          v_in            [[buffer(1)]],
    const device ushort*         k_norm          [[buffer(2)]],
    constant KvSlabTableRW&      slabs           [[buffer(3)]],
    const device uint*           phys_page_table [[buffer(4)]],
    constant Lfm3AttnPrepParams& p               [[buffer(5)]],
    uint2 tgid                                   [[threadgroup_position_in_grid]],
    uint  lane                                   [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.H || t >= p.M) return;

    const device float* ksrc = k_in + ((ulong)t * p.H + h) * p.Dh;
    const device float* vsrc = v_in + ((ulong)t * p.H + h) * p.Dh;

    const uint n_vec = min((p.Dh + 31u) >> 5u, 8u);
    float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        const float x = (idx < p.Dh) ? ksrc[idx] : 0.0f;
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = (idx < p.Dh) ? vsrc[idx] : 0.0f;
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dh) + p.eps);
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        if (idx < p.Dh) kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    const uint log_tok = p.start_pos + t;
    lfm3_apply_zero_tail_rope(kv, p.Dh, p.rope_angles, p.neg_log2_theta, log_tok, lane);

    const uint entry  = phys_page_table[log_tok >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx   = kv_slab_idx(entry);
    const uint pg_s   = kv_slot_idx(entry);
    const uint tok_pg = log_tok & MOMETAL_KV_PAGE_MASK;
    const ulong row   = ((ulong)pg_s * p.H + h) * 32ul + tok_pg;

    const uint kv_bits = is_function_constant_defined(FC_LFM3_KV_BITS) ? FC_LFM3_KV_BITS : 16u;
    const ulong elem_bytes = (kv_bits == 16u) ? ((ulong)p.Dh * 2ul)
                           : ((kv_bits == 8u) ? (ulong)p.Dh : (ulong)(p.Dh >> 1u));
    device uchar* kdst_raw = slabs.k_slab[sidx] + row * elem_bytes;
    device uchar* vdst_raw = slabs.v_slab[sidx] + row * elem_bytes;

    if (kv_bits == 16u) {
        device half* kdst = (device half*)kdst_raw;
        device half* vdst = (device half*)vdst_raw;
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < p.Dh) {
                kdst[idx] = clamp_f16(kv[i]);
                vdst[idx] = clamp_f16(vv[i]);
            }
        }
    } else {
        const uint n_grp = min(p.Dh >> 6u, 4u);
        const float QMAX = (kv_bits == 8u) ? 255.0f : 15.0f;
        device half2* ksbd = slabs.ks_slab[sidx] + row * n_grp;
        device half2* vsbd = slabs.vs_slab[sidx] + row * n_grp;
        for (uint g = 0u; g < n_grp; ++g) {
            const float ka = clamp_f16_f32(kv[2u * g]);
            const float kb = clamp_f16_f32(kv[2u * g + 1u]);
            const float kmn = simd_min(min(ka, kb));
            const float kmx = simd_max(max(ka, kb));
            const half kmn_h = clamp_f16(kmn);
            const float kmn_q = float(kmn_h);
            const float krng = max(0.0f, kmx - kmn_q);
            const half fs_kh = clamp_f16((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
            const float fs_kq = float(fs_kh);
            const float inv_k = (fs_kq > 0.0f && is_finite_f32(fs_kq)) ? (1.0f / fs_kq) : 0.0f;
            if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
            const uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
            const uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
            if (kv_bits == 8u) {
                kdst_raw[(2u * g) * 32u + lane]      = uchar(qk0);
                kdst_raw[(2u * g + 1u) * 32u + lane] = uchar(qk1);
            } else {
                kdst_raw[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
            }

            const float va = clamp_f16_f32(vv[2u * g]);
            const float vb = clamp_f16_f32(vv[2u * g + 1u]);
            const float vmn = simd_min(min(va, vb));
            const float vmx = simd_max(max(va, vb));
            const half vmn_h = clamp_f16(vmn);
            const float vmn_q = float(vmn_h);
            const float vrng = max(0.0f, vmx - vmn_q);
            const half fs_vh = clamp_f16((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
            const float fs_vq = float(fs_vh);
            const float inv_v = (fs_vq > 0.0f && is_finite_f32(fs_vq)) ? (1.0f / fs_vq) : 0.0f;
            if (lane == 0u) vsbd[g] = half2(fs_vh, vmn_h);
            const uint qv0 = uint(clamp(rint((va - vmn_q) * inv_v), 0.0f, QMAX));
            const uint qv1 = uint(clamp(rint((vb - vmn_q) * inv_v), 0.0f, QMAX));
            if (kv_bits == 8u) {
                vdst_raw[(2u * g) * 32u + lane]      = uchar(qv0);
                vdst_raw[(2u * g + 1u) * 32u + lane] = uchar(qv1);
            } else {
                vdst_raw[g * 32u + lane] = uchar(qv0 | (qv1 << 4u));
            }
        }
    }
}

// ============================================================================
// 6. Per-Head Scalar Sigmoid Attention Output Gate (in-place on FP16 attn_out)
//    attn_out[m, h, d] *= sigmoid(gate[m, h])
//    Grid: (Hq, M, 1), TG: (32, 1, 1)
// ============================================================================
kernel void lfm3_apply_head_gate_f16(
    device half*                 attn_out [[buffer(0)]],
    const device float*          gate_f32 [[buffer(1)]],
    constant Lfm3HeadGateParams& p        [[buffer(2)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.Hq || m >= p.M) return;

    const float g = sigmoid_f32(gate_f32[(ulong)m * p.Hq + h]);
    device half* row = attn_out + ((ulong)m * p.Hq + h) * p.Dh;
    if (p.Dh == 128u) {
        device half4* row4 = (device half4*)row;
        row4[lane] = clamp_f16x4(float4(row4[lane]) * g);
    } else {
        for (uint d = lane; d < p.Dh; d += 32u) {
            row[d] = clamp_f16(float(row[d]) * g);
        }
    }
}

// ============================================================================
// 7. 1-Row Tile288 LM Head + Fused Argmax (optional logit store skip)
//    Grid: (ceil_div(N, 32), 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void lfm3_head_t288_gemv1_argmax(
    const device Lfm3Tile288* TILES [[buffer(0)]],
    const device half*        X     [[buffer(1)]],
    device float*             Y     [[buffer(2)]],
    device ArgmaxOut*         parts [[buffer(3)]],
    constant QmmParams&       p     [[buffer(4)]], // p.add_residual != 0 skips writing Y
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint N = (is_function_constant_defined(FC_LFM3_DIM_N) && FC_LFM3_DIM_N > 0u) ? FC_LFM3_DIM_N : p.N;
    const uint K = (is_function_constant_defined(FC_LFM3_DIM_K) && FC_LFM3_DIM_K > 0u) ? FC_LFM3_DIM_K : p.K;
    const uint G = K >> 6u;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device Lfm3Tile288* tg_base = TILES + (ulong)tgid.x * G * TN;

    for (uint g = sg; g < G; g += KS) {
        const device Lfm3Tile288* gp = tg_base + (ulong)g * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 q = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            a[t] = fma(tfc_bf16f(u.x), lfm3_dot16_q4_f16_regs(q, x0, x1, x2, x3), fma(tfc_bf16f(u.y), xs, a[t]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        float v = a[t];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 8);
        if (b == 0u) red[sg][t * 8u + fm] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint o = n0 + lane;
        float v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) v += red[k][lane];
        if (o < N && p.add_residual == 0u) Y[o] = v;
        float best_v = -INFINITY;
        uint  best_i = 0u;
        if (o < N && is_finite_f32(v)) {
            best_v = v;
            best_i = o;
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            parts[tgid.x].idx = best_i;
            parts[tgid.x].val = best_v;
        }
    }
}

// ============================================================================
// 8. 32-Slab Paged KV COW Page Copy & Paged <-> Flat MICACHE3 Transfer
// ============================================================================
kernel void lfm3_kv_copy_page(
    constant KvSlabTableRW&    slabs [[buffer(0)]],
    constant KvCopyPageParams& p     [[buffer(1)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint2 tg_size                    [[threads_per_threadgroup]]
) {
    const uint hkv = tgid.x;
    const uint tok = tgid.y;
    if (hkv >= p.Hkv || tok >= p.num_tokens || tok >= 32u || p.src_entry == p.dst_entry) return;

    const uint src_sidx = kv_slab_idx(p.src_entry);
    const uint src_pg   = kv_slot_idx(p.src_entry);
    const uint dst_sidx = kv_slab_idx(p.dst_entry);
    const uint dst_pg   = kv_slot_idx(p.dst_entry);

    const ulong src_row = ((ulong)src_pg * p.Hkv + hkv) * 32ul + tok;
    const ulong dst_row = ((ulong)dst_pg * p.Hkv + hkv) * 32ul + tok;

    const uint bytes_per_row = (p.kv_bits == 16u) ? (p.D * 2u)
                             : ((p.kv_bits == 8u) ? p.D : (p.D >> 1u));
    const uint n_u4 = bytes_per_row >> 4u;
    const uint tgs  = tg_size.x;
    const device uint4* sk = (const device uint4*)(slabs.k_slab[src_sidx] + src_row * bytes_per_row);
    const device uint4* sv = (const device uint4*)(slabs.v_slab[src_sidx] + src_row * bytes_per_row);
    device uint4*       dk = (device uint4*)(slabs.k_slab[dst_sidx] + dst_row * bytes_per_row);
    device uint4*       dv = (device uint4*)(slabs.v_slab[dst_sidx] + dst_row * bytes_per_row);
    for (uint i = tid; i < n_u4; i += tgs) {
        dk[i] = sk[i];
        dv[i] = sv[i];
    }
    if (p.kv_bits != 16u) {
        const uint n_sb = p.D >> 6u;
        const device half2* sks = slabs.ks_slab[src_sidx] + src_row * n_sb;
        const device half2* svs = slabs.vs_slab[src_sidx] + src_row * n_sb;
        device half2*       dks = slabs.ks_slab[dst_sidx] + dst_row * n_sb;
        device half2*       dvs = slabs.vs_slab[dst_sidx] + dst_row * n_sb;
        for (uint i = tid; i < n_sb; i += tgs) {
            dks[i] = sks[i];
            dvs[i] = svs[i];
        }
    }
}

kernel void lfm3_kv_paged_transfer(
    constant KvSlabTableRW&         slabs           [[buffer(0)]],
    const device uint*              phys_page_table [[buffer(1)]],
    device uchar*                   flat_k          [[buffer(2)]],
    device uchar*                   flat_v          [[buffer(3)]],
    device half2*                   flat_ksb        [[buffer(4)]],
    device half2*                   flat_vsb        [[buffer(5)]],
    constant KvPagedTransferParams& p               [[buffer(6)]],
    uint2 tgid                                      [[threadgroup_position_in_grid]],
    uint  tid                                       [[thread_index_in_threadgroup]],
    uint2 tg_size                                   [[threads_per_threadgroup]]
) {
    const uint hkv = tgid.x;
    const uint t   = tgid.y;
    if (hkv >= p.Hkv || t >= p.num_tokens) return;

    const uint log_tok = p.start_tok + t;
    const uint entry   = phys_page_table[log_tok >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx    = kv_slab_idx(entry);
    const uint pg_s    = kv_slot_idx(entry);
    const uint tok_pg  = log_tok & MOMETAL_KV_PAGE_MASK;

    const ulong p_row  = ((ulong)pg_s * p.Hkv + hkv) * 32ul + tok_pg;
    const ulong f_row  = (ulong)(p.flat_offset + t) * p.Hkv + hkv;

    const uint bytes_per_row = (p.kv_bits == 16u) ? (p.D * 2u)
                             : ((p.kv_bits == 8u) ? p.D : (p.D >> 1u));
    const uint n_u4 = bytes_per_row >> 4u;
    const uint tgs  = tg_size.x;
    device uint4* pk = (device uint4*)(slabs.k_slab[sidx] + p_row * bytes_per_row);
    device uint4* pv = (device uint4*)(slabs.v_slab[sidx] + p_row * bytes_per_row);
    device uint4* fk = (device uint4*)(flat_k + f_row * bytes_per_row);
    device uint4* fv = (device uint4*)(flat_v + f_row * bytes_per_row);

    if (p.dir == 0u) {
        for (uint i = tid; i < n_u4; i += tgs) {
            fk[i] = pk[i];
            fv[i] = pv[i];
        }
        if (p.kv_bits != 16u) {
            const uint n_sb = p.D >> 6u;
            device half2* pks = slabs.ks_slab[sidx] + p_row * n_sb;
            device half2* pvs = slabs.vs_slab[sidx] + p_row * n_sb;
            device half2* fks = flat_ksb + f_row * n_sb;
            device half2* fvs = flat_vsb + f_row * n_sb;
            for (uint i = tid; i < n_sb; i += tgs) {
                fks[i] = pks[i];
                fvs[i] = pvs[i];
            }
        }
    } else {
        for (uint i = tid; i < n_u4; i += tgs) {
            pk[i] = fk[i];
            pv[i] = fv[i];
        }
        if (p.kv_bits != 16u) {
            const uint n_sb = p.D >> 6u;
            device half2* pks = slabs.ks_slab[sidx] + p_row * n_sb;
            device half2* pvs = slabs.vs_slab[sidx] + p_row * n_sb;
            device half2* fks = flat_ksb + f_row * n_sb;
            device half2* fvs = flat_vsb + f_row * n_sb;
            for (uint i = tid; i < n_sb; i += tgs) {
                pks[i] = fks[i];
                pvs[i] = fvs[i];
            }
        }
    }
}
