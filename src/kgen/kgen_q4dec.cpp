// Kernel generator templates, Qwen4 decode kernels. See kgen_q4dec.hpp.
#include "kgen_q4dec.hpp"
#include "kgen_util.hpp"

namespace kgen {
using namespace kgen::util;

std::string moe_helpers() {
    return R"K(struct MoeRt { uint M; };
inline uint4 moe_ld16u(const device uchar* p) {
    return uint4(as_type<uint>(uchar4(*(const device packed_uchar4*)p)), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4))),
                 as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8))), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12))));
}
inline float moe_bf(const device uchar* p) { return bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))); }
inline float4 moe_bf4(uint2 w) {
    return float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xFFFF0000u), as_type<float>(w.y << 16), as_type<float>(w.y & 0xFFFF0000u));
}
inline float moe_dot8bf(uint4 w, uint4 xu) {
    const float4 p = fma(moe_bf4(w.xy), float4(as_type<half4>(xu.xy)), moe_bf4(w.zw) * float4(as_type<half4>(xu.zw)));
    return (p.x + p.y) + (p.z + p.w);
}
)K";
}

std::string q4d_helpers() {
    return R"K(struct UnifiedAttnParams { uint Q_batch; uint kv_len; uint q_start_pos; uint num_splits; float scale_log2; uint window_size;
                           uint sink_tokens; uint ring_capacity; uint mask_mode; uint mask_base_pos; uint min_q_pos; uint max_q_pos;
                           uint use_page_table; uint num_active_pages; uint page_table_stride; uint num_q_heads; uint num_kv_heads;
                           uint head_dim; uint flags; uint pad0; };
inline half2 clamp_h2(float2 x) { return half2(clamp(x, float2(-65504.0f), float2(65504.0f))); }
inline void rope_regs(thread float (&v)[8], uint rotary_dim, float rope_theta, int pos_val, uint lane) {
    const uint rot = min(rotary_dim, 256u) & ~1u;
    const uint half_rot = rot >> 1;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5, 4u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        const float pos_f = float(pos_val);
        float c;
        const float s = sincos(pos_f * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * s);
        v[b + hr_blocks] = fma(x1, c,  x0 * s);
    }
}
struct Q4GdnCoreRt { float eps_qk; float eps_norm; uint Dk; uint Dv; uint M; uint flush_keep; uint flags; uint _pad; };
struct Q4AttnPrepRt {
    uint M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
    float rope_theta, eps;
};
struct Q4KvSlabTableRW { device uchar* k_slab[32]; device uchar* v_slab[32]; device half2* ks_slab[32];
                         device half2* vs_slab[32]; device uchar* bk_slab[32]; };
struct Q4KvSlabTableRO { const device uchar* k_slab[32]; const device uchar* v_slab[32]; const device half2* ks_slab[32];
                         const device half2* vs_slab[32]; const device uchar* bk_slab[32]; };
struct Q4KvCopyPageParams { uint src_entry; uint dst_entry; uint num_tokens; uint copy_bkeys; };
struct Q4KvPagedTransferParams { uint start_tok; uint num_tokens; uint dir; uint has_bkeys; };
)K";
}

// ---------------------------------------------------------------------------------------------------- MoE
std::string q4d_moe_router1(const std::string& name, const MoeShape& s) {
    check(s.D % 256 == 0 && s.E % 4 == 0 && s.SI % 4 == 0, "q4d router1: D % 256 == 0, E % 4 == 0, SI % 4 == 0");
    // Fused M=1: router (E/4 TGs) + shared gate (1 TG) + shared expert gate/up (SI/4 TGs), 128 threads/TG, ~20 regs.
    return F(R"K(kernel void $(const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, G = D / 64u, KT = $u, I = $u, KW = D / 8u, R_TGS = E / 4u;
    if (tgid > R_TGS) {
        const ulong o = (tgid - R_TGS - 1u) * 4u + sg;
        float ag = 0.0f, au = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = wi >> 3;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(X + wi * 8u);
            $
            for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
            const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            ag = fma(scg, dot32(qg, xv), fma(big, xs, ag));
            au = fma(scu, dot32(qu, xv), fma(biu, xs, au));
        }
        const float gv = simd_sum(ag), uv = simd_sum(au);
        if (lane == 0u) MID[(ulong)KT * I + o] = clamp_h(silu(gv) * uv);
        return;
    }
    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc = 0.0f;
        for (uint g = lane; g < G; g += 32u) {
            const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
            const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
            const device half4* xp = (const device half4*)(X + g * 64u);
            half4 xv[16];
            float xs = 0.0f;
            $
            for (uint j = 0u; j < 16u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
            acc += sc * (dot32(q0, xv) + dot32(q1, xv + 8)) + bi * xs;
        }
        const float z = simd_sum(acc);
        if (lane == 0u) SG[0] = 1.0f / (1.0f + precise::exp(-z));
        return;
    }
    const uint e = tgid * 4u + sg;
    const device uchar* wr = WR + (ulong)e * D * 2u;
    float acc = 0.0f;
    for (uint k = lane * 8u; k < D; k += 256u) {
        const uint4 wv = moe_ld16u(wr + k * 2u);
        const uint4 xu = *(const device uint4*)(X + k);
        acc += moe_dot8bf(wv, xu);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) L[e] = v;
})K",
             name, s.D, s.E, s.K, s.SI, U, U);
}

std::string q4d_moe_router_m(const std::string& name, const MoeShape& s, uint32_t MR) {
    check(s.D % 1024 == 0 && s.E % MOE_R1_ROWS == 0 && s.D % 64 == 0 && s.SI % 4 == 0 && MR >= 2 && MR <= MOE_DECODE_MAX_ROWS,
          "q4d router_m: D % 1024 == 0, E % rows == 0, SI % 4 == 0, 2 <= MR <= 8");
    if (MR == 2u) {
        // Exact M == 2: zero-barrier E/4 router (matching router1) + single-unpack dot32_m2 shared gate/up.
        return F(R"K(kernel void $(const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant MoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, G = D / 64u, KT = $u, I = $u, KW = D / 8u, R_TGS = E / 4u;
    if (tgid > R_TGS) {
        const ulong o = (tgid - R_TGS - 1u) * 4u + sg;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = wi >> 3;
            const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            half4 xv0[8], xv1[8];
            float xs0 = 0.0f, xs1 = 0.0f;
            const device half4* xp0 = (const device half4*)(X + wi * 8u);
            const device half4* xp1 = (const device half4*)(X + D + wi * 8u);
            $
            for (uint j = 0u; j < 8u; ++j) {
                const half4 h0 = xp0[j]; xv0[j] = h0; xs0 += (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                const half4 h1 = xp1[j]; xv1[j] = h1; xs1 += (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
            }
            float dg0, dg1, du0, du1;
            dot32_m2(qg, xv0, xv1, dg0, dg1);
            dot32_m2(qu, xv0, xv1, du0, du1);
            ag0 = fma(scg, dg0, fma(big, xs0, ag0));
            ag1 = fma(scg, dg1, fma(big, xs1, ag1));
            au0 = fma(scu, du0, fma(biu, xs0, au0));
            au1 = fma(scu, du1, fma(biu, xs1, au1));
        }
        const float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        const float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            MID[(ulong)(2u * KT) * I + o] = clamp_h(silu(gv0) * uv0);
            MID[(ulong)(2u * KT + 1u) * I + o] = clamp_h(silu(gv1) * uv1);
        }
        return;
    }
    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = lane; g < G; g += 32u) {
            const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
            const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
            half4 xv0[16], xv1[16];
            float xs0 = 0.0f, xs1 = 0.0f;
            const device half4* xp0 = (const device half4*)(X + g * 64u);
            const device half4* xp1 = (const device half4*)(X + D + g * 64u);
            $
            for (uint j = 0u; j < 16u; ++j) {
                const half4 h0 = xp0[j]; xv0[j] = h0; xs0 += (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                const half4 h1 = xp1[j]; xv1[j] = h1; xs1 += (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
            }
            float a0, a1, b0, b1;
            dot32_m2(q0, xv0, xv1, a0, a1);
            dot32_m2(q1, xv0 + 8, xv1 + 8, b0, b1);
            acc0 += sc * (a0 + b0) + bi * xs0;
            acc1 += sc * (a1 + b1) + bi * xs1;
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
        const uint4 wv = moe_ld16u(wr + k * 2u);
        acc0 += moe_dot8bf(wv, *(const device uint4*)(X + k));
        acc1 += moe_dot8bf(wv, *(const device uint4*)(X + D + k));
    }
    const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
    if (lane == 0u) { L[e] = v0; L[E + e] = v1; }
})K",
                 name, s.D, s.E, s.K, s.SI, U, U);
    }
    return F(R"K(kernel void $(const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant MoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, RT = $u, MR = $u, KQ = D / 4u, G = D / 64u, KT = $u, I = $u, KW = D / 8u;
    const uint M = rt.M;
    if (tgid > E / RT) {   // shared expert gate/up + SwiGLU: read W_G/W_U ONCE across all M rows
        const ulong o = (tgid - E / RT - 1u) * 4u + sg;
        float ag[MR], au[MR];
        $
        for (uint m = 0u; m < MR; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = wi >> 3;
            const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            $
            for (uint m = 0u; m < MR; ++m) {
                if (m < M) {
                    half4 xv[8];
                    float xs = 0.0f;
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + wi * 8u);
                    $
                    for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                    ag[m] = fma(scg, dot32(qg, xv), fma(big, xs, ag[m]));
                    au[m] = fma(scu, dot32(qu, xv), fma(biu, xs, au[m]));
                }
            }
        }
        const ulong sh_base = (ulong)M * KT;
        $
        for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
                if (lane == 0u) MID[(sh_base + m) * I + o] = clamp_h(silu(gv) * uv);
            }
        }
        return;
    }
    if (tgid == E / RT) {   // shared-expert gate: read SW once across all M rows
        if (sg != 0u) return;
        float acc[MR];
        $
        for (uint m = 0u; m < MR; ++m) acc[m] = 0.0f;
        for (uint g = lane; g < G; g += 32u) {
            const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
            const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
            $
            for (uint m = 0u; m < MR; ++m) {
                if (m < M) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                    half4 xv[16];
                    float xs = 0.0f;
                    $
                    for (uint j = 0u; j < 16u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                    acc[m] += sc * (dot32(q0, xv) + dot32(q1, xv + 8)) + bi * xs;
                }
            }
        }
        $
        for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float z = simd_sum(acc[m]);
                if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
            }
        }
        return;
    }
    const uint e0 = tgid * RT;
    float acc[RT][MR];
    $
    for (uint r = 0u; r < RT; ++r) {
        $
        for (uint m = 0u; m < MR; ++m) acc[r][m] = 0.0f;
    }
    $
    for (uint st = 0u; st < KQ / 256u; ++st) {
        const uint k = sg * KQ + st * 256u + lane * 8u;
        uint4 wv[RT];
        $
        for (uint r = 0u; r < RT; ++r) wv[r] = moe_ld16u(WR + ((ulong)(e0 + r) * D + k) * 2u);
        $
        for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const uint4 xu = *(const device uint4*)(X + (ulong)m * D + k);
                $
                for (uint r = 0u; r < RT; ++r) acc[r][m] += moe_dot8bf(wv[r], xu);
            }
        }
    }
    threadgroup float red[4][RT][MR];
    $
    for (uint r = 0u; r < RT; ++r) {
        $
        for (uint m = 0u; m < MR; ++m) {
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
})K",
             name, s.D, s.E, MOE_R1_ROWS, MR, s.K, s.SI,
             U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U);
}

std::string q4d_moe_router_nb(const std::string& name, const MoeShape& s) {
    check(s.D % 512 == 0 && s.E % 8 == 0 && s.SI % 8 == 0,
          "q4d router_nb: D % 512 == 0, E % 8 == 0, SI % 8 == 0");
    return F(R"K(kernel void $(const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant MoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, G = D / 64u, KT = $u, I = $u, KW = D / 8u, KS = 8u, R_TGS = E / 8u;
    const uint M = rt.M;
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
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
            const ulong soff = ((ulong)n * G + g) * 2u;
            uint2 wq0, wq1;
            { const device uchar* q = W_G + woff; wq0 = uint2(as_type<uint>(uchar4(*(const device packed_uchar4*)q)), as_type<uint>(uchar4(*(const device packed_uchar4*)(q + 4)))); }
            { const device uchar* q = W_U + woff; wq1 = uint2(as_type<uint>(uchar4(*(const device packed_uchar4*)q)), as_type<uint>(uchar4(*(const device packed_uchar4*)(q + 4)))); }
            const float sc0 = moe_bf(S_G + soff), bi0 = moe_bf(B_G + soff);
            const float sc1 = moe_bf(S_U + soff), bi1 = moe_bf(B_U + soff);
            const uint kx = 64u * g + 16u * sb + 4u * se;
            const half4 a0 = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
            const half4 a1 = mok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
            const half4 c0 = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
            const half4 c1 = mok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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
            {
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq0.x : wq0.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc0[0] = fma(sc0, C.thread_elements()[0], fma(bi0, s0, acc0[0]));
                acc0[1] = fma(sc0, C.thread_elements()[1], fma(bi0, s1, acc0[1]));
            }
            {
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq1.x : wq1.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc1[0] = fma(sc1, C.thread_elements()[0], fma(bi1, s0, acc1[0]));
                acc1[1] = fma(sc1, C.thread_elements()[1], fma(bi1, s1, acc1[1]));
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
            const uint n_l = e >> 3, m = e & 7u;
            if (m < M) {
                float gv = 0.0f, uv = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < KS; ++k) {
                    gv += red[(0u * KS + k) * 64u + e];
                    uv += red[(1u * KS + k) * 64u + e];
                }
                MID[((ulong)M * KT + m) * I + n0 + n_l] = clamp_h(silu(gv) * uv);
            }
        }
        return;
    }

    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc[8];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        for (uint g = lane; g < G; g += 32u) {
            const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
            const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
            for (uint m = 0u; m < M; ++m) {
                const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                half4 xv[16];
                float xs = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                acc[m] += sc * (dot32(q0, xv) + dot32(q1, xv + 8)) + bi * xs;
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
        const uint4 wv = moe_ld16u(WR + ((ulong)e * D + k0 + 8u * b) * 2u);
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
        const uint el = idx >> 3, m = idx & 7u;
        if (m < M) {
            float v = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) v += red[k * 64u + idx];
            L[(ulong)m * E + e0 + el] = v;
        }
    }
})K",
             name, s.D, s.E, s.K, s.SI);
}

std::string q4d_moe_topk(const std::string& name, const MoeShape& s) {
    check(s.E % 32 == 0 && s.K >= 1 && s.K <= 32 && s.K < s.E, "q4d topk: E % 32 == 0, K <= 32");
    return F(R"K(kernel void $(const device float* L [[buffer(0)]], device uint* IDX [[buffer(1)]],
    device float* WT [[buffer(2)]], uint m [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint KT = $u, E = $u, EPL = E / 32u;
    float v[EPL];
    $
    for (uint j = 0u; j < EPL; ++j) {
        const float lv = L[(ulong)m * E + j * 32u + lane];
        v[j] = isfinite(lv) ? lv : -INFINITY;
    }
    uint sel_i[KT];
    float sel_v[KT];
    $
    for (uint t = 0u; t < KT; ++t) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        $
        for (uint j = 0u; j < EPL; ++j) if (v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi == 0xFFFFFFFFu) { bi = t; bv = 0.0f; }
        sel_i[t] = bi;
        sel_v[t] = bv;
        $
        for (uint j = 0u; j < EPL; ++j) if (bi == j * 32u + lane) v[j] = -INFINITY;
    }
    uint my_i = 0u;
    float my_v = 0.0f;
    $
    for (uint t = 0u; t < KT; ++t) if (lane == t) { my_i = sel_i[t]; my_v = sel_v[t]; }
    uint rank = 0u;
    $
    for (uint t = 0u; t < KT; ++t) rank += (sel_i[t] < my_i) ? 1u : 0u;
    const float ex = (lane < KT) ? precise::exp(my_v - sel_v[0]) : 0.0f;
    const float tot = simd_sum(ex);
    if (lane < KT) {
        IDX[(ulong)m * KT + rank] = my_i;
        WT[(ulong)m * KT + rank] = ex / tot;
    }
})K",
             name, s.K, s.E, U, U, U, U, U, U);
}

std::string q4d_moe_gu(const std::string& name, const MoeShape& s, uint32_t R, uint32_t NSG) {
    check(s.D % 1024 == 0 && s.I % (NSG * R) == 0 && s.E % 32 == 0 && s.K >= 1 && s.K <= 32 && s.K < s.E,
          "q4d gu: D % 1024 == 0, I % (NSG * rows) == 0, E % 32 == 0, K <= 32");
    std::string body = F(R"K(kernel void $(const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X [[buffer(6)]], const device uint* IDX [[buffer(7)]],
    device half* MID [[buffer(8)]], constant MoeRt& rt [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, KT = $u, R = $u, NSG = $u, KW = D / 8u, G = D / 64u;
    constexpr ulong EW = (ulong)I * KW * 4u, ES = (ulong)I * G * 2u;
    const uint slot = tgid.y, m = slot / KT;
    const uint e = IDX[slot];
    const device uchar* W_G = WG + (ulong)e * EW;
    const device uchar* S_G = SG + (ulong)e * ES;
    const device uchar* B_G = BG + (ulong)e * ES;
    const device uchar* W_U = WU + (ulong)e * EW;
    const device uchar* S_U = SU + (ulong)e * ES;
    const device uchar* B_U = BU + (ulong)e * ES;
    const uint o0 = (tgid.x * NSG + sg) * R;
    const device half* xr = X + (ulong)m * D;
    float ag[R], au[R];
    $
    for (uint r = 0u; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    $
    for (uint it = 0u; it < KW / 128u; ++it) {
        const uint wi = it * 128u + lane * 4u, g = wi >> 3;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(xr + wi * 8u);
        $
        for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
        $
        for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            ag[r] = fma(scg, dot32(qg, xv), fma(big, xs, ag[r]));
            au[r] = fma(scu, dot32(qu, xv), fma(biu, xs, au[r]));
        }
    }
    $
    for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[(ulong)slot * I + o0 + r] = clamp_h(silu(gv) * uv);
    }
})K",
                         name, s.D, s.I, s.K, R, NSG, U, U, U, U, U);
    return body;
}

std::string q4d_moe_dn(const std::string& name, const MoeShape& s, uint32_t HC, uint32_t R, uint32_t NSG) {
    check(s.I % 32 == 0 && s.I <= 1024 && 32 % (s.I / 32) == 0, "q4d dn: I in {32, 64, ..., 1024}");
    const uint32_t LPR = s.I / 32, RPP = 32 / LPR;
    check(R % RPP == 0 && s.D % (NSG * R) == 0 && HC >= 1, "q4d dn: rows per simdgroup, D");
    return F(R"K(kernel void $(const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* IDX [[buffer(7)]], const device float* WT [[buffer(8)]],
    const device float* SGT [[buffer(9)]], device float* Y [[buffer(10)]], constant MoeRt& rt [[buffer(11)]],
    device float* H [[buffer(12)]], const device float* INJ [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, KT = $u, R = $u, KW = I / 8u, G = I / 64u, LPR = $u, RPP = $u, NP = R / RPP, HC = $u, NSG = $u;
    constexpr ulong EW = (ulong)D * KW * 4u, ES = (ulong)D * G * 2u;
    const uint m = tgid.y, S = rt.M * KT;
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * NSG + sg) * R;
    float acc[NP];
    $
    for (uint p = 0u; p < NP; ++p) acc[p] = 0.0f;
    for (uint j = 0u; j <= KT; ++j) {
        const bool sh = (j == KT);
        const ulong e = sh ? 0ul : (ulong)IDX[(ulong)m * KT + j];
        const float wj = sh ? SGT[m] : WT[(ulong)m * KT + j];
        const device uchar* W_D = sh ? WSD : WD + e * EW;
        const device uchar* S_D = sh ? SSD : SD + e * ES;
        const device uchar* B_D = sh ? BSD : BD + e * ES;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + (ulong)(sh ? S + m : m * KT + j) * I + hl * 32u);
        $
        for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
        $
        for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            const uint4 q = moe_ld16u(W_D + (o * KW + hl * 4u) * 4u);
            const float sc = moe_bf(S_D + (o * G + (hl >> 1)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1)) * 2u);
            acc[p] = fma(wj, fma(sc, dot32(q, xv), bi * xs), acc[p]);
        }
    }
    $
    for (uint p = 0u; p < NP; ++p) {
        float v = acc[p];
        for (ushort off = LPR / 2u; off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
        if (hl == 0u) {
            const uint o = ob + p * RPP + sub;
            Y[(ulong)m * D + o] = v;
            $
            for (uint s = 0u; s < HC; ++s) {
                const ulong hi = ((ulong)m * HC + s) * D + o;
                H[hi] = H[hi] + v * INJ[m * HC + s];
            }
        }
    }
})K",
             name, s.D, s.I, s.K, R, LPR, RPP, HC, NSG, U, U, U, U, U);
}

// ---------------------------------------------------------------------------------------------------- GEMV
std::string q4d_gemv4(const std::string& name, uint32_t N0, uint32_t N1, uint32_t N2, uint32_t N3, uint32_t K, uint32_t R, uint32_t NSG) {
    const uint32_t B = R * NSG;
    check(N0 % B == 0 && N1 % B == 0 && N2 % B == 0 && N3 % B == 0 && K % 32 == 0 && R >= 1 && NSG >= 1,
          "q4d gemv4: segment rows % (R * NSG) == 0, K % 32 == 0");
    return F(R"K(kernel void $(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device uchar* W2 [[buffer(6)]], const device uchar* S2 [[buffer(7)]], const device uchar* B2 [[buffer(8)]],
    const device uchar* W3 [[buffer(9)]], const device uchar* S3 [[buffer(10)]], const device uchar* B3 [[buffer(11)]],
    const device half* X [[buffer(12)]],
    device float* Y0 [[buffer(13)]], device float* Y1 [[buffer(14)]], device float* Y2 [[buffer(15)]], device float* Y3 [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N0 = $u, N1 = $u, N2 = $u, K = $u, KW = K >> 3, KG = K >> 6, R = $u, NSG = $u;
    const uint row = (tgid * NSG + sg) * R;
    const device uchar* W;
    const device uchar* S;
    const device uchar* B;
    device float* Y;
    uint o0;
    if (row < N0) { W = W0; S = S0; B = B0; Y = Y0; o0 = row; }
    else if (row < N0 + N1) { W = W1; S = S1; B = B1; Y = Y1; o0 = row - N0; }
    else if (row < N0 + N1 + N2) { W = W2; S = S2; B = B2; Y = Y2; o0 = row - (N0 + N1); }
    else { W = W3; S = S3; B = B3; Y = Y3; o0 = row - (N0 + N1 + N2); }
    float acc[R];
    $
    for (uint rr = 0u; rr < R; ++rr) acc[rr] = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        $
        for (uint j = 0u; j < 8u; ++j) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
        $
        for (uint rr = 0u; rr < R; ++rr) {
            const uint o = o0 + rr;
            const uint4 uq = ld_u32x4(W, (ulong)o * KW + wi);
            const float sc = bf16f(ld_u16(S, (ulong)o * KG + g)), bi = bf16f(ld_u16(B, (ulong)o * KG + g));
            acc[rr] = fma(sc, dot32(uq, xv), fma(bi, xs, acc[rr]));
        }
    }
    $
    for (uint rr = 0u; rr < R; ++rr) {
        const float v = simd_sum(acc[rr]);
        if (lane == 0u) Y[o0 + rr] = v;
    }
})K",
             name, N0, N1, N2, K, R, NSG, U, U, U, U);
}

std::string q4d_gemv4_m(const std::string& name, uint32_t N0, uint32_t N1, uint32_t N2, uint32_t N3, uint32_t K, uint32_t R, uint32_t NSG, uint32_t MR) {
    const uint32_t B = R * NSG;
    check(N0 % B == 0 && N1 % B == 0 && N2 % B == 0 && N3 % B == 0 && K % 32 == 0 && R >= 1 && NSG >= 1 && MR >= 2 && MR <= 8,
          "q4d gemv4_m: segment rows % (R * NSG) == 0, K % 32 == 0, 2 <= MR <= 8");
    if (MR == 2u) {
        return F(R"K(kernel void $(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device uchar* W2 [[buffer(6)]], const device uchar* S2 [[buffer(7)]], const device uchar* B2 [[buffer(8)]],
    const device uchar* W3 [[buffer(9)]], const device uchar* S3 [[buffer(10)]], const device uchar* B3 [[buffer(11)]],
    const device half* X [[buffer(12)]],
    device float* Y0 [[buffer(13)]], device float* Y1 [[buffer(14)]], device float* Y2 [[buffer(15)]], device float* Y3 [[buffer(16)]],
    constant uint& M [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N0 = $u, N1 = $u, N2 = $u, N3 = $u, K = $u, KW = K >> 3, KG = K >> 6, R = $u, NSG = $u;
    const uint row = (tgid * NSG + sg) * R;
    const device uchar* W;
    const device uchar* S;
    const device uchar* B;
    device float* Y;
    uint Nseg, o0;
    if (row < N0) { W = W0; S = S0; B = B0; Y = Y0; Nseg = N0; o0 = row; }
    else if (row < N0 + N1) { W = W1; S = S1; B = B1; Y = Y1; Nseg = N1; o0 = row - N0; }
    else if (row < N0 + N1 + N2) { W = W2; S = S2; B = B2; Y = Y2; Nseg = N2; o0 = row - (N0 + N1); }
    else { W = W3; S = S3; B = B3; Y = Y3; Nseg = N3; o0 = row - (N0 + N1 + N2); }
    float acc0[R], acc1[R];
    $
    for (uint rr = 0u; rr < R; ++rr) { acc0[rr] = 0.0f; acc1[rr] = 0.0f; }
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        half4 xv0[8], xv1[8];
        float xs0 = 0.0f, xs1 = 0.0f;
        const device half4* xp0 = (const device half4*)(X + k0);
        const device half4* xp1 = (const device half4*)(X + (ulong)K + k0);
        $
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v0 = xp0[j]; xv0[j] = v0; xs0 += (float(v0.x) + float(v0.y)) + (float(v0.z) + float(v0.w));
            const half4 v1 = xp1[j]; xv1[j] = v1; xs1 += (float(v1.x) + float(v1.y)) + (float(v1.z) + float(v1.w));
        }
        $
        for (uint rr = 0u; rr < R; ++rr) {
            const uint o = o0 + rr;
            const uint4 uq = ld_u32x4(W, (ulong)o * KW + wi);
            const float sc = bf16f(ld_u16(S, (ulong)o * KG + g)), bi = bf16f(ld_u16(B, (ulong)o * KG + g));
            float d0, d1;
            dot32_m2(uq, xv0, xv1, d0, d1);
            acc0[rr] = fma(sc, d0, fma(bi, xs0, acc0[rr]));
            acc1[rr] = fma(sc, d1, fma(bi, xs1, acc1[rr]));
        }
    }
    $
    for (uint rr = 0u; rr < R; ++rr) {
        const float v0 = simd_sum(acc0[rr]), v1 = simd_sum(acc1[rr]);
        if (lane == 0u) {
            Y[o0 + rr] = v0;
            if (M > 1u) Y[(ulong)Nseg + o0 + rr] = v1;
        }
    }
})K",
                 name, N0, N1, N2, N3, K, R, NSG, U, U, U, U);
    }
    return F(R"K(kernel void $(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device uchar* W2 [[buffer(6)]], const device uchar* S2 [[buffer(7)]], const device uchar* B2 [[buffer(8)]],
    const device uchar* W3 [[buffer(9)]], const device uchar* S3 [[buffer(10)]], const device uchar* B3 [[buffer(11)]],
    const device half* X [[buffer(12)]],
    device float* Y0 [[buffer(13)]], device float* Y1 [[buffer(14)]], device float* Y2 [[buffer(15)]], device float* Y3 [[buffer(16)]],
    constant uint& M [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N0 = $u, N1 = $u, N2 = $u, N3 = $u, K = $u, KW = K >> 3, KG = K >> 6, NSG = $u, MR = $u;
    const uint row = tgid * NSG + sg;
    const device uchar* W;
    const device uchar* S;
    const device uchar* B;
    device float* Y;
    uint Nseg, o0;
    if (row < N0) { W = W0; S = S0; B = B0; Y = Y0; Nseg = N0; o0 = row; }
    else if (row < N0 + N1) { W = W1; S = S1; B = B1; Y = Y1; Nseg = N1; o0 = row - N0; }
    else if (row < N0 + N1 + N2) { W = W2; S = S2; B = B2; Y = Y2; Nseg = N2; o0 = row - (N0 + N1); }
    else { W = W3; S = S3; B = B3; Y = Y3; Nseg = N3; o0 = row - (N0 + N1 + N2); }
    float acc[MR];
    $
    for (uint m = 0u; m < MR; ++m) acc[m] = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        const uint4 uq = ld_u32x4(W, (ulong)o0 * KW + wi);
        const float sc = bf16f(ld_u16(S, (ulong)o0 * KG + g)), bi = bf16f(ld_u16(B, (ulong)o0 * KG + g));
        $
        for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(X + (ulong)m * K + k0);
                $
                for (uint j = 0u; j < 8u; ++j) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
                acc[m] = fma(sc, dot32(uq, xv), fma(bi, xs, acc[m]));
            }
        }
    }
    $
    for (uint m = 0u; m < MR; ++m) {
        if (m < M) {
            const float v = simd_sum(acc[m]);
            if (lane == 0u) Y[(ulong)m * Nseg + o0] = v;
        }
    }
})K",
             name, N0, N1, N2, N3, K, NSG, MR, U, U, U, U);
}

std::string q4d_attn_dec(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh,
                         uint32_t kv_bits, bool paged) {
    check(Dh == 256 && Hkv > 0 && Hq % Hkv == 0 && (Hq / Hkv) <= 32 &&
          (kv_bits == 16u || kv_bits == 8u || kv_bits == 4u) && (paged || kv_bits == 16u),
          "q4d attn_dec: Dh == 256, 1 <= GQA <= 32, kv_bits in {16, 8, 4}");
    const uint32_t GQA = Hq / Hkv;
    const char* kv_args = paged
        ? "constant Q4KvSlabTableRO& slabs [[buffer(1)]], const device uint* phys_pt [[buffer(2)]],"
        : "const device half* K_cache [[buffer(1)]], const device half* V_cache [[buffer(2)]],";
    std::string tile_load;
    if (!paged) {
        tile_load = R"K(        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong kv_off = ((ulong)(t0 + b) * HKV + kv_h) * D + l * 8u;
                *(threadgroup uint4*)(&sK[b][l * 8u]) = *(const device uint4*)(K_cache + kv_off);
                *(threadgroup uint4*)(&sV[b][l * 8u]) = *(const device uint4*)(V_cache + kv_off);
            }
        })K";
    } else if (kv_bits == 16u) {
        tile_load = R"K(        const uint entry = phys_pt[t0 >> 5];
        const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, toff = t0 & 31u;
        const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
        const device uchar* kslab = slabs.k_slab[sidx];
        const device uchar* vslab = slabs.v_slab[sidx];
        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                *(threadgroup uint4*)(&sK[b][l * 8u]) = *(const device uint4*)(kslab + row * 512ul + l * 16u);
                *(threadgroup uint4*)(&sV[b][l * 8u]) = *(const device uint4*)(vslab + row * 512ul + l * 16u);
            }
        })K";
    } else if (kv_bits == 8u) {
        tile_load = R"K(        const uint entry = phys_pt[t0 >> 5];
        const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, toff = t0 & 31u;
        const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
        const device uchar* kslab = slabs.k_slab[sidx];
        const device uchar* vslab = slabs.v_slab[sidx];
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 256ul + l * 8u);
                const uint2 qv = *(const device uint2*)(vslab + row * 256ul + l * 8u);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4(as_type<uchar4>(qk.x)), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qk.y)), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4(as_type<uchar4>(qv.x)), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qv.y)), hsv, hbv);
            }
        })K";
    } else {
        tile_load = R"K(        const uint entry = phys_pt[t0 >> 5];
        const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, toff = t0 & 31u;
        const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
        const device uchar* kslab = slabs.k_slab[sidx];
        const device uchar* vslab = slabs.v_slab[sidx];
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3, shift = l & 4u, boff = grp * 32u + (l & 3u) * 8u;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 128ul + boff);
                const uint2 qv = *(const device uint2*)(vslab + row * 128ul + boff);
                const uchar4 m = uchar4(0x0Fu);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4((as_type<uchar4>(qk.x) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qk.y) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4((as_type<uchar4>(qv.x) >> shift) & m), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qv.y) >> shift) & m), hsv, hbv);
            }
        })K";
    }
    return F(R"K(kernel void $(
    const device float* Q [[buffer(0)]], $
    const device float* Z_gate [[buffer(3)]], device half* Out_or_PartO [[buffer(4)]], device float* Part_LSE [[buffer(5)]],
    constant UnifiedAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HQ = $u, HKV = $u, GQA = $u, D = 256u, BK = 8u;
    const uint kv_h = tgid.x, sp = tgid.y, qt = tgid.z;
    const uint qh = kv_h * GQA + sg;
    const uint kv_end = p.q_start_pos + qt + 1u;
    const uint S = p.num_splits;
    const uint chunk = ((p.kv_len + S - 1u) / S + 7u) & ~7u;
    const uint t_start = min(kv_end, sp * chunk);
    const uint t_end = min(kv_end, t_start + chunk);
    const uint d0 = lane * 8u;
    const ulong q_off = ((ulong)qt * HQ + qh) * D;
    const float4 q0 = *(const device float4*)(Q + q_off + d0) * p.scale_log2;
    const float4 q1 = *(const device float4*)(Q + q_off + d0 + 4u) * p.scale_log2;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float row_max = -INFINITY, row_sum = 0.0f;
    threadgroup half sK[BK][D];
    threadgroup half sV[BK][D];
    for (uint t0 = t_start; t0 < t_end; t0 += BK) {
        const uint n_valid = min(BK, t_end - t0);
$
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[BK];
        float tmax = -INFINITY;
        $
        for (uint b = 0u; b < BK; ++b) {
            if (b < n_valid) {
                const half4 k0 = *(const threadgroup half4*)(&sK[b][d0]);
                const half4 k1 = *(const threadgroup half4*)(&sK[b][d0 + 4u]);
                const float s = simd_sum(dot(q0, float4(k0)) + dot(q1, float4(k1)));
                sc[b] = s;
                tmax = max(tmax, s);
            } else {
                sc[b] = -INFINITY;
            }
        }
        if (tmax > -INFINITY) {
            if (tmax > row_max) {
                const float alpha = (row_max > -INFINITY) ? exp2(row_max - tmax) : 0.0f;
                o0 *= alpha;
                o1 *= alpha;
                row_sum *= alpha;
                row_max = tmax;
            }
            $
            for (uint b = 0u; b < BK; ++b) {
                if (b < n_valid) {
                    const float pw = exp2(sc[b] - row_max);
                    row_sum += pw;
                    const half4 v0 = *(const threadgroup half4*)(&sV[b][d0]);
                    const half4 v1 = *(const threadgroup half4*)(&sV[b][d0 + 4u]);
                    o0 = fma(float4(pw), float4(v0), o0);
                    o1 = fma(float4(pw), float4(v1), o1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool valid = (row_sum > 0.0f && isfinite(row_max));
    const float inv_l = valid ? (1.0f / row_sum) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;
    if (S == 1u) {
        const float4 z0 = *(const device float4*)(Z_gate + q_off + d0);
        const float4 z1 = *(const device float4*)(Z_gate + q_off + d0 + 4u);
        o0 *= float4(sigmoid(z0.x), sigmoid(z0.y), sigmoid(z0.z), sigmoid(z0.w));
        o1 *= float4(sigmoid(z1.x), sigmoid(z1.y), sigmoid(z1.z), sigmoid(z1.w));
        *(device half2*)(Out_or_PartO + q_off + d0)      = clamp_h2(o0.xy);
        *(device half2*)(Out_or_PartO + q_off + d0 + 2u) = clamp_h2(o0.zw);
        *(device half2*)(Out_or_PartO + q_off + d0 + 4u) = clamp_h2(o1.xy);
        *(device half2*)(Out_or_PartO + q_off + d0 + 6u) = clamp_h2(o1.zw);
    } else {
        const ulong slot = ((ulong)qt * HQ + qh) * S + sp;
        if (lane == 0u) Part_LSE[slot] = valid ? (row_max + log2(row_sum)) : -INFINITY;
        const ulong po = slot * D + d0;
        *(device half2*)(Out_or_PartO + po)      = clamp_h2(o0.xy);
        *(device half2*)(Out_or_PartO + po + 2u) = clamp_h2(o0.zw);
        *(device half2*)(Out_or_PartO + po + 4u) = clamp_h2(o1.xy);
        *(device half2*)(Out_or_PartO + po + 6u) = clamp_h2(o1.zw);
    }
})K",
             name, kv_args, Hq, Hkv, GQA, tile_load, U, U);
}

std::string q4d_attn_dec_m2(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh,
                            uint32_t kv_bits, bool paged) {
    check(Dh == 256 && Hkv > 0 && Hq % Hkv == 0 && (Hq / Hkv) <= 32 &&
          (kv_bits == 16u || kv_bits == 8u || kv_bits == 4u) && (paged || kv_bits == 16u),
          "q4d attn_dec_m2: Dh == 256, 1 <= GQA <= 32, kv_bits in {16, 8, 4}");
    const uint32_t GQA = Hq / Hkv;
    const char* kv_args = paged
        ? "constant Q4KvSlabTableRO& slabs [[buffer(1)]], const device uint* phys_pt [[buffer(2)]],"
        : "const device half* K_cache [[buffer(1)]], const device half* V_cache [[buffer(2)]],";
    std::string tile_load;
    if (!paged) {
        tile_load = R"K(        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong kv_off = ((ulong)(t0 + b) * HKV + kv_h) * D + l * 8u;
                *(threadgroup uint4*)(&sK[b][l * 8u]) = *(const device uint4*)(K_cache + kv_off);
                *(threadgroup uint4*)(&sV[b][l * 8u]) = *(const device uint4*)(V_cache + kv_off);
            }
        })K";
    } else if (kv_bits == 16u) {
        tile_load = R"K(        const uint entry = phys_pt[t0 >> 5];
        const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, toff = t0 & 31u;
        const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
        const device uchar* kslab = slabs.k_slab[sidx];
        const device uchar* vslab = slabs.v_slab[sidx];
        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                *(threadgroup uint4*)(&sK[b][l * 8u]) = *(const device uint4*)(kslab + row * 512ul + l * 16u);
                *(threadgroup uint4*)(&sV[b][l * 8u]) = *(const device uint4*)(vslab + row * 512ul + l * 16u);
            }
        })K";
    } else if (kv_bits == 8u) {
        tile_load = R"K(        const uint entry = phys_pt[t0 >> 5];
        const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, toff = t0 & 31u;
        const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
        const device uchar* kslab = slabs.k_slab[sidx];
        const device uchar* vslab = slabs.v_slab[sidx];
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 256ul + l * 8u);
                const uint2 qv = *(const device uint2*)(vslab + row * 256ul + l * 8u);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4(as_type<uchar4>(qk.x)), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qk.y)), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4(as_type<uchar4>(qv.x)), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qv.y)), hsv, hbv);
            }
        })K";
    } else {
        tile_load = R"K(        const uint entry = phys_pt[t0 >> 5];
        const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, toff = t0 & 31u;
        const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
        const device uchar* kslab = slabs.k_slab[sidx];
        const device uchar* vslab = slabs.v_slab[sidx];
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < BK * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3, shift = l & 4u, boff = grp * 32u + (l & 3u) * 8u;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 128ul + boff);
                const uint2 qv = *(const device uint2*)(vslab + row * 128ul + boff);
                const uchar4 m = uchar4(0x0Fu);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4((as_type<uchar4>(qk.x) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qk.y) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4((as_type<uchar4>(qv.x) >> shift) & m), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qv.y) >> shift) & m), hsv, hbv);
            }
        })K";
    }
    return F(R"K(kernel void $(
    const device float* Q [[buffer(0)]], $
    const device float* Z_gate [[buffer(3)]], device half* Out_or_PartO [[buffer(4)]], device float* Part_LSE [[buffer(5)]],
    constant UnifiedAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HQ = $u, HKV = $u, GQA = $u, D = 256u, BK = 8u;
    const uint kv_h = tgid.x, sp = tgid.y;
    const uint qh = kv_h * GQA + sg;
    const uint kv_end0 = p.q_start_pos + 1u;
    const uint kv_end1 = p.q_start_pos + 2u;
    const uint S = p.num_splits;
    const uint chunk = ((p.kv_len + S - 1u) / S + 7u) & ~7u;
    const uint t_start = min(kv_end1, sp * chunk);
    const uint t_end = min(kv_end1, t_start + chunk);
    const uint d0 = lane * 8u;
    const ulong q_off0 = (ulong)qh * D;
    const ulong q_off1 = ((ulong)HQ + qh) * D;
    const float4 q00 = *(const device float4*)(Q + q_off0 + d0) * p.scale_log2;
    const float4 q01 = *(const device float4*)(Q + q_off0 + d0 + 4u) * p.scale_log2;
    const float4 q10 = *(const device float4*)(Q + q_off1 + d0) * p.scale_log2;
    const float4 q11 = *(const device float4*)(Q + q_off1 + d0 + 4u) * p.scale_log2;
    float4 o00 = float4(0.0f), o01 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f);
    float rmax0 = -INFINITY, rsum0 = 0.0f;
    float rmax1 = -INFINITY, rsum1 = 0.0f;
    threadgroup half sK[BK][D];
    threadgroup half sV[BK][D];
    for (uint t0 = t_start; t0 < t_end; t0 += BK) {
        const uint n_valid = min(BK, t_end - t0);
        const uint n_valid0 = (t0 < kv_end0) ? min(BK, kv_end0 - t0) : 0u;
$
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc0[BK], sc1[BK];
        float tmax0 = -INFINITY, tmax1 = -INFINITY;
        $
        for (uint b = 0u; b < BK; ++b) {
            if (b < n_valid) {
                const float4 fk0 = float4(*(const threadgroup half4*)(&sK[b][d0]));
                const float4 fk1 = float4(*(const threadgroup half4*)(&sK[b][d0 + 4u]));
                const float s1 = simd_sum(dot(q10, fk0) + dot(q11, fk1));
                sc1[b] = s1;
                tmax1 = max(tmax1, s1);
                if (b < n_valid0) {
                    const float s0 = simd_sum(dot(q00, fk0) + dot(q01, fk1));
                    sc0[b] = s0;
                    tmax0 = max(tmax0, s0);
                } else {
                    sc0[b] = -INFINITY;
                }
            } else {
                sc0[b] = -INFINITY;
                sc1[b] = -INFINITY;
            }
        }
        if (tmax0 > rmax0 && tmax0 > -INFINITY) {
            const float a0 = (rmax0 > -INFINITY) ? exp2(rmax0 - tmax0) : 0.0f;
            o00 *= a0; o01 *= a0; rsum0 *= a0; rmax0 = tmax0;
        }
        if (tmax1 > rmax1 && tmax1 > -INFINITY) {
            const float a1 = (rmax1 > -INFINITY) ? exp2(rmax1 - tmax1) : 0.0f;
            o10 *= a1; o11 *= a1; rsum1 *= a1; rmax1 = tmax1;
        }
        if (tmax1 > -INFINITY) {
            $
            for (uint b = 0u; b < BK; ++b) {
                if (b < n_valid) {
                    const float4 fv0 = float4(*(const threadgroup half4*)(&sV[b][d0]));
                    const float4 fv1 = float4(*(const threadgroup half4*)(&sV[b][d0 + 4u]));
                    const float pw1 = exp2(sc1[b] - rmax1);
                    rsum1 += pw1;
                    o10 = fma(float4(pw1), fv0, o10);
                    o11 = fma(float4(pw1), fv1, o11);
                    if (b < n_valid0) {
                        const float pw0 = exp2(sc0[b] - rmax0);
                        rsum0 += pw0;
                        o00 = fma(float4(pw0), fv0, o00);
                        o01 = fma(float4(pw0), fv1, o01);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool valid0 = (rsum0 > 0.0f && isfinite(rmax0));
    const bool valid1 = (rsum1 > 0.0f && isfinite(rmax1));
    const float inv_l0 = valid0 ? (1.0f / rsum0) : 0.0f;
    const float inv_l1 = valid1 ? (1.0f / rsum1) : 0.0f;
    o00 *= inv_l0; o01 *= inv_l0;
    o10 *= inv_l1; o11 *= inv_l1;
    if (S == 1u) {
        const float4 z00 = *(const device float4*)(Z_gate + q_off0 + d0);
        const float4 z01 = *(const device float4*)(Z_gate + q_off0 + d0 + 4u);
        o00 *= float4(sigmoid(z00.x), sigmoid(z00.y), sigmoid(z00.z), sigmoid(z00.w));
        o01 *= float4(sigmoid(z01.x), sigmoid(z01.y), sigmoid(z01.z), sigmoid(z01.w));
        *(device half2*)(Out_or_PartO + q_off0 + d0)      = clamp_h2(o00.xy);
        *(device half2*)(Out_or_PartO + q_off0 + d0 + 2u) = clamp_h2(o00.zw);
        *(device half2*)(Out_or_PartO + q_off0 + d0 + 4u) = clamp_h2(o01.xy);
        *(device half2*)(Out_or_PartO + q_off0 + d0 + 6u) = clamp_h2(o01.zw);
        const float4 z10 = *(const device float4*)(Z_gate + q_off1 + d0);
        const float4 z11 = *(const device float4*)(Z_gate + q_off1 + d0 + 4u);
        o10 *= float4(sigmoid(z10.x), sigmoid(z10.y), sigmoid(z10.z), sigmoid(z10.w));
        o11 *= float4(sigmoid(z11.x), sigmoid(z11.y), sigmoid(z11.z), sigmoid(z11.w));
        *(device half2*)(Out_or_PartO + q_off1 + d0)      = clamp_h2(o10.xy);
        *(device half2*)(Out_or_PartO + q_off1 + d0 + 2u) = clamp_h2(o10.zw);
        *(device half2*)(Out_or_PartO + q_off1 + d0 + 4u) = clamp_h2(o11.xy);
        *(device half2*)(Out_or_PartO + q_off1 + d0 + 6u) = clamp_h2(o11.zw);
    } else {
        const ulong slot0 = (ulong)qh * S + sp;
        const ulong slot1 = ((ulong)HQ + qh) * S + sp;
        if (lane == 0u) {
            Part_LSE[slot0] = valid0 ? (rmax0 + log2(rsum0)) : -INFINITY;
            Part_LSE[slot1] = valid1 ? (rmax1 + log2(rsum1)) : -INFINITY;
        }
        const ulong po0 = slot0 * D + d0, po1 = slot1 * D + d0;
        *(device half2*)(Out_or_PartO + po0)      = clamp_h2(o00.xy);
        *(device half2*)(Out_or_PartO + po0 + 2u) = clamp_h2(o00.zw);
        *(device half2*)(Out_or_PartO + po0 + 4u) = clamp_h2(o01.xy);
        *(device half2*)(Out_or_PartO + po0 + 6u) = clamp_h2(o01.zw);
        *(device half2*)(Out_or_PartO + po1)      = clamp_h2(o10.xy);
        *(device half2*)(Out_or_PartO + po1 + 2u) = clamp_h2(o10.zw);
        *(device half2*)(Out_or_PartO + po1 + 4u) = clamp_h2(o11.xy);
        *(device half2*)(Out_or_PartO + po1 + 6u) = clamp_h2(o11.zw);
    }
})K",
             name, kv_args, Hq, Hkv, GQA, tile_load, U, U);
}

std::string q4d_attn_prep(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh, uint32_t qsa_ih, uint32_t qsa_cr,
                          uint32_t kv_bits, bool paged, bool bkeys_f16) {
    check(Dh == 256 && Hkv > 0 && Hq % Hkv == 0 &&
          (kv_bits == 16u || kv_bits == 8u || kv_bits == 4u) && (paged || kv_bits == 16u),
          "q4d attn_prep: Dh == 256, kv_bits in {16, 8, 4}");
    const char* kv_args = paged
        ? "constant Q4KvSlabTableRW& slabs [[buffer(7)]], const device uint* phys_pt [[buffer(8)]],"
        : "device half* k_cache [[buffer(7)]], device half* v_cache [[buffer(8)]],";
    const char* bk_ty = bkeys_f16 ? "half" : "float";
    const char* bk_cvt = bkeys_f16 ? "clamp_h(v[i])" : "v[i]";
    std::string kv_store;
    if (!paged) {
        kv_store = R"K(        const ulong row = (ulong)tok * HKV + h;
        device half* kh = k_cache + row * D;
        device half* vh = v_cache + row * D;
        for (uint i = 0u; i < 8u; i++) {
            const uint idx = i * 32u + lane;
            kh[idx] = clamp_h(kv[i]);
            vh[idx] = clamp_h(vv[i]);
        })K";
    } else {
        const uint32_t row_bytes = (kv_bits == 16u) ? 512u : ((kv_bits == 8u) ? 256u : 128u);
        kv_store = F(R"K(        const uint entry = phys_pt[tok >> 5];
        const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, tok_pg = tok & 31u;
        const ulong row = ((ulong)pg_s * HKV + h) * 32ul + tok_pg;
        device uchar* kdst = slabs.k_slab[sidx] + row * $ul;
        device uchar* vdst = slabs.v_slab[sidx] + row * $ul;
)K",
                     row_bytes, row_bytes);
        if (kv_bits == 16u) {
            kv_store += R"K(        device half* kh = (device half*)kdst;
        device half* vh = (device half*)vdst;
        for (uint i = 0u; i < 8u; i++) {
            const uint idx = i * 32u + lane;
            kh[idx] = clamp_h(kv[i]);
            vh[idx] = clamp_h(vv[i]);
        })K";
        } else if (kv_bits == 8u) {
            auto q8 = [](const char* a, const char* b, const char* sb, const char* d) {
                return F(R"K(            {
                const float qa = clamp(($), -65504.0f, 65504.0f), qb = clamp(($), -65504.0f, 65504.0f);
                const float mn = simd_min(min(qa, qb)), mx = simd_max(max(qa, qb));
                const half mn_h = clamp_h(mn);
                const float mn_q = float(mn_h);
                const float rng = max(0.0f, mx - mn_q);
                const half fs_h = clamp_h((rng > 1e-12f) ? (rng / 255.0f) : 0.0f);
                const float fs_q = float(fs_h);
                const float inv = (fs_q > 0.0f && is_finite(fs_q)) ? (1.0f / fs_q) : 0.0f;
                if (lane == 0u) $[g] = half2(fs_h, mn_h);
                $[(2u * g) * 32u + lane]      = uchar(uint(clamp(rint((qa - mn_q) * inv), 0.0f, 255.0f)));
                $[(2u * g + 1u) * 32u + lane] = uchar(uint(clamp(rint((qb - mn_q) * inv), 0.0f, 255.0f)));
            })K",
                         a, b, sb, d, d);
            };
            kv_store += F(R"K(        device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
        device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;
        for (uint g = 0u; g < 4u; g++) {
$
$
        })K",
                          q8("kv[2u * g]", "kv[2u * g + 1u]", "ksbd", "kdst"),
                          q8("vv[2u * g]", "vv[2u * g + 1u]", "vsbd", "vdst"));
        } else {
            auto q4 = [](const char* a, const char* b, const char* sb, const char* d) {
                return F(R"K(            {
                const float qa = clamp(($), -65504.0f, 65504.0f), qb = clamp(($), -65504.0f, 65504.0f);
                const float mn = simd_min(min(qa, qb)), mx = simd_max(max(qa, qb));
                const half mn_h = clamp_h(mn);
                const float mn_q = float(mn_h);
                const float rng = max(0.0f, mx - mn_q);
                const half fs_h = clamp_h((rng > 1e-12f) ? (rng / 15.0f) : 0.0f);
                const float fs_q = float(fs_h);
                const float inv = (fs_q > 0.0f && is_finite(fs_q)) ? (1.0f / fs_q) : 0.0f;
                if (lane == 0u) $[g] = half2(fs_h, mn_h);
                const uint q0 = uint(clamp(rint((qa - mn_q) * inv), 0.0f, 15.0f));
                const uint q1 = uint(clamp(rint((qb - mn_q) * inv), 0.0f, 15.0f));
                $[g * 32u + lane] = uchar(q0 | (q1 << 4u));
            })K",
                         a, b, sb, d);
            };
            kv_store += F(R"K(        device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
        device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;
        for (uint g = 0u; g < 4u; g++) {
$
$
        })K",
                          q4("kv[2u * g]", "kv[2u * g + 1u]", "ksbd", "kdst"),
                          q4("vv[2u * g]", "vv[2u * g + 1u]", "vsbd", "vdst"));
        }
    }
    const std::string bk_dst = paged
        ? F(R"K(    const uint bk_entry = phys_pt[tok >> 5];
    const uint bk_sidx = (bk_entry >> 16) & 31u, bk_pg = bk_entry & 0xFFFFu, bk_in_pg = (tok & 31u) >> 2;
    device $* bdst = (device $*)(slabs.bk_slab[bk_sidx]) + ((ulong)bk_pg * 8ul + bk_in_pg) * ID;)K", bk_ty, bk_ty)
        : F("    device $* bdst = qsa_bkeys + (ulong)(tok / CR) * ID;", bk_ty);
    return F(R"K(inline void q4d_qsa_rope(thread float (&v)[4], uint rotary_dim, float rope_theta, uint pos, uint lane) {
    const uint rot = min(rotary_dim, 128u) & ~1u;
    const uint half_rot = rot >> 1;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5, 2u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        float c;
        const float sn = sincos(float(pos) * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * sn);
        v[b + hr_blocks] = fma(x1, c,  x0 * sn);
    }
}
kernel void $(
    const device float* q_proj [[buffer(0)]], const device float* k_proj [[buffer(1)]], const device float* v_proj [[buffer(2)]],
    const device ushort* q_norm [[buffer(3)]], const device ushort* k_norm [[buffer(4)]],
    device float* q_out [[buffer(5)]], device float* gate_out [[buffer(6)]],
    $
    const device float* qsa_proj [[buffer(9)]], const device ushort* qsa_q_ln [[buffer(10)]], const device ushort* qsa_k_ln [[buffer(11)]],
    device $* qsa_q_out [[buffer(12)]], device float* qsa_ring [[buffer(13)]], device $* qsa_bkeys [[buffer(14)]],
    constant Q4AttnPrepRt& p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HQ = $u, HKV = $u, D = 256u, IH = $u, ID = 128u, CR = $u;
    const uint g = tgid.x, t = tgid.y;
    if (t >= p.M) return;
    const uint tok = p.pos + t;
    if (g < HQ) {
        const device float* src = q_proj + ((ulong)t * HQ + g) * (2u * D);
        device float* gdst = gate_out + ((ulong)t * HQ + g) * D;
        float v[8];
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; i++) {
            const uint idx = i * 32u + lane;
            const float x = src[idx];
            v[i] = x;
            sq = fma(x, x, sq);
            gdst[idx] = src[D + idx];
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint i = 0u; i < 8u; i++) v[i] = v[i] * inv_rms * bf16f(q_norm[i * 32u + lane]);
        rope_regs(v, p.rotary_dim, p.rope_theta, int(tok), lane);
        device float* qdst = q_out + ((ulong)t * HQ + g) * D;
        for (uint i = 0u; i < 8u; i++) qdst[i * 32u + lane] = v[i];
        return;
    }
    if (g < HQ + HKV) {
        const uint h = g - HQ;
        const device float* ksrc = k_proj + ((ulong)t * HKV + h) * D;
        const device float* vsrc = v_proj + ((ulong)t * HKV + h) * D;
        float kv[8], vv[8];
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; i++) {
            const uint idx = i * 32u + lane;
            kv[i] = ksrc[idx];
            vv[i] = vsrc[idx];
            sq = fma(kv[i], kv[i], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint i = 0u; i < 8u; i++) kv[i] = kv[i] * inv_rms * bf16f(k_norm[i * 32u + lane]);
        rope_regs(kv, p.rotary_dim, p.rope_theta, int(tok), lane);
$
        return;
    }
    if (IH == 0u || CR == 0u) return;
    const uint qh = g - (HQ + HKV);
    float v[4];
    float sq = 0.0f;
    if (qh < IH) {
        if (p.do_q == 0u) return;
        const device float* src = qsa_proj + (ulong)t * p.proj_stride + qh * ID;
        for (uint i = 0u; i < 4u; i++) { v[i] = src[i * 32u + lane]; sq = fma(v[i], v[i], sq); }
        const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
        for (uint i = 0u; i < 4u; i++) v[i] = v[i] * inv_rms * bf16f(qsa_q_ln[i * 32u + lane]);
        q4d_qsa_rope(v, p.rotary_dim, p.rope_theta, tok, lane);
        device $* dst = qsa_q_out + ((ulong)t * IH + qh) * ID;
        for (uint i = 0u; i < 4u; i++) dst[i * 32u + lane] = $;
        return;
    }
    const device float* ksrc = qsa_proj + (ulong)t * p.proj_stride + p.k_off;
    device float* rdst = qsa_ring + (ulong)(tok & p.ring_mask) * ID;
    for (uint i = 0u; i < 4u; i++) rdst[i * 32u + lane] = ksrc[i * 32u + lane];
    if ((tok % CR) != CR - 1u) return;
    const uint first = tok + 1u - CR;
    for (uint i = 0u; i < 4u; i++) {
        float acc = 0.0f;
        for (uint r = 0u; r < CR; r++) {
            const uint row = first + r;
            const float x = (row >= p.pos) ? qsa_proj[(ulong)(row - p.pos) * p.proj_stride + p.k_off + i * 32u + lane]
                                           : qsa_ring[(ulong)(row & p.ring_mask) * ID + i * 32u + lane];
            acc = (r == 0u) ? x : acc + x;
        }
        v[i] = acc / float(CR);
        sq = fma(v[i], v[i], sq);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
    for (uint i = 0u; i < 4u; i++) v[i] = v[i] * inv_rms * bf16f(qsa_k_ln[i * 32u + lane]);
    q4d_qsa_rope(v, p.rotary_dim, p.rope_theta, first, lane);
$
    for (uint i = 0u; i < 4u; i++) bdst[i * 32u + lane] = $;
})K",
             name, kv_args, bk_ty, bk_ty, Hq, Hkv, qsa_ih, qsa_cr, kv_store, bk_ty, bk_cvt, bk_dst, bk_cvt);
}

std::string q4d_kv_copy_page(const std::string& name, uint32_t Hkv, uint32_t Dh, uint32_t kv_bits, bool bkeys_f16) {
    check(Dh == 256 && Hkv > 0 && (kv_bits == 16u || kv_bits == 8u || kv_bits == 4u), "q4d kv_copy_page");
    const uint32_t row_bytes = (kv_bits == 16u) ? 512u : ((kv_bits == 8u) ? 256u : 128u);
    const uint32_t bk_bytes = bkeys_f16 ? 256u : 512u;
    const std::string sb_copy = (kv_bits < 16u)
        ? R"K(    if (tid < 4u) {
        slabs.ks_slab[dst_sidx][dst_row * 4ul + tid] = slabs.ks_slab[src_sidx][src_row * 4ul + tid];
        slabs.vs_slab[dst_sidx][dst_row * 4ul + tid] = slabs.vs_slab[src_sidx][src_row * 4ul + tid];
    }
)K"
        : "";
    return F(R"K(kernel void $(constant Q4KvSlabTableRW& slabs [[buffer(0)]], constant Q4KvCopyPageParams& p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HKV = $u, RB = $u, NU4 = RB >> 4, BKB = $u, BKU4 = BKB >> 4;
    const uint hkv = tgid.x, tok = tgid.y;
    if (hkv >= HKV || tok >= p.num_tokens || tok >= 32u || p.src_entry == p.dst_entry) return;
    const uint src_sidx = (p.src_entry >> 16) & 31u, src_pg = p.src_entry & 0xFFFFu;
    const uint dst_sidx = (p.dst_entry >> 16) & 31u, dst_pg = p.dst_entry & 0xFFFFu;
    const ulong src_row = ((ulong)src_pg * HKV + hkv) * 32ul + tok;
    const ulong dst_row = ((ulong)dst_pg * HKV + hkv) * 32ul + tok;
    const device uint4* sk = (const device uint4*)(slabs.k_slab[src_sidx] + src_row * RB);
    const device uint4* sv = (const device uint4*)(slabs.v_slab[src_sidx] + src_row * RB);
    device uint4* dk = (device uint4*)(slabs.k_slab[dst_sidx] + dst_row * RB);
    device uint4* dv = (device uint4*)(slabs.v_slab[dst_sidx] + dst_row * RB);
    for (uint i = tid; i < NU4; i += 32u) { dk[i] = sk[i]; dv[i] = sv[i]; }
$    if (hkv == 0u && p.copy_bkeys != 0u && tok < (p.num_tokens >> 2)) {
        const device uint4* sbk = (const device uint4*)(slabs.bk_slab[src_sidx] + ((ulong)src_pg * 8ul + tok) * BKB);
        device uint4* dbk = (device uint4*)(slabs.bk_slab[dst_sidx] + ((ulong)dst_pg * 8ul + tok) * BKB);
        for (uint i = tid; i < BKU4; i += 32u) dbk[i] = sbk[i];
    }
})K",
             name, Hkv, row_bytes, bk_bytes, sb_copy);
}

std::string q4d_kv_paged_transfer(const std::string& name, uint32_t Hkv, uint32_t Dh, uint32_t kv_bits, bool bkeys_f16) {
    check(Dh == 256 && Hkv > 0 && (kv_bits == 16u || kv_bits == 8u || kv_bits == 4u), "q4d kv_paged_transfer");
    const uint32_t row_bytes = (kv_bits == 16u) ? 512u : ((kv_bits == 8u) ? 256u : 128u);
    const uint32_t bk_bytes = bkeys_f16 ? 256u : 512u;
    const std::string sb_save = (kv_bits < 16u)
        ? R"K(        if (tid < 4u) {
            flat_ksb[f_row * 4ul + tid] = slabs.ks_slab[sidx][p_row * 4ul + tid];
            flat_vsb[f_row * 4ul + tid] = slabs.vs_slab[sidx][p_row * 4ul + tid];
        }
)K"
        : "";
    const std::string sb_load = (kv_bits < 16u)
        ? R"K(        if (tid < 4u) {
            slabs.ks_slab[sidx][p_row * 4ul + tid] = flat_ksb[f_row * 4ul + tid];
            slabs.vs_slab[sidx][p_row * 4ul + tid] = flat_vsb[f_row * 4ul + tid];
        }
)K"
        : "";
    return F(R"K(kernel void $(constant Q4KvSlabTableRW& slabs [[buffer(0)]], const device uint* phys_pt [[buffer(1)]],
    device uchar* flat_k [[buffer(2)]], device uchar* flat_v [[buffer(3)]],
    device half2* flat_ksb [[buffer(4)]], device half2* flat_vsb [[buffer(5)]],
    device uchar* flat_bk [[buffer(6)]], constant Q4KvPagedTransferParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HKV = $u, RB = $u, NU4 = RB >> 4, BKB = $u, BKU4 = BKB >> 4;
    const uint hkv = tgid.x, t = tgid.y;
    if (hkv >= HKV || t >= p.num_tokens) return;
    const uint log_tok = p.start_tok + t;
    const uint entry = phys_pt[log_tok >> 5];
    const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, tok_pg = log_tok & 31u;
    const ulong p_row = ((ulong)pg_s * HKV + hkv) * 32ul + tok_pg;
    const ulong f_row = (ulong)t * HKV + hkv;
    device uint4* pk = (device uint4*)(slabs.k_slab[sidx] + p_row * RB);
    device uint4* pv = (device uint4*)(slabs.v_slab[sidx] + p_row * RB);
    device uint4* fk = (device uint4*)(flat_k + f_row * RB);
    device uint4* fv = (device uint4*)(flat_v + f_row * RB);
    if (p.dir == 0u) {
        for (uint i = tid; i < NU4; i += 32u) { fk[i] = pk[i]; fv[i] = pv[i]; }
$        if (hkv == 0u && p.has_bkeys != 0u && (t & 3u) == 3u) {
            const uint blk = t >> 2, bk_in_pg = (log_tok & 31u) >> 2;
            const device uint4* sbk = (const device uint4*)(slabs.bk_slab[sidx] + ((ulong)pg_s * 8ul + bk_in_pg) * BKB);
            device uint4* dbk = (device uint4*)(flat_bk + (ulong)blk * BKB);
            for (uint i = tid; i < BKU4; i += 32u) dbk[i] = sbk[i];
        }
    } else {
        for (uint i = tid; i < NU4; i += 32u) { pk[i] = fk[i]; pv[i] = fv[i]; }
$        if (hkv == 0u && p.has_bkeys != 0u && (t & 3u) == 3u) {
            const uint blk = t >> 2, bk_in_pg = (log_tok & 31u) >> 2;
            const device uint4* sbk = (const device uint4*)(flat_bk + (ulong)blk * BKB);
            device uint4* dbk = (device uint4*)(slabs.bk_slab[sidx] + ((ulong)pg_s * 8ul + bk_in_pg) * BKB);
            for (uint i = tid; i < BKU4; i += 32u) dbk[i] = sbk[i];
        }
    }
})K",
             name, Hkv, row_bytes, bk_bytes, sb_save, sb_load);
}

std::string q4d_gemv_rows_inj(const std::string& name, uint32_t N, uint32_t K, uint32_t MR, uint32_t HC) {
    check(N % 4u == 0 && K % 32 == 0 && MR >= 2 && MR <= 8 && HC >= 1, "q4d gemv_rows_inj");
    if (MR == 2u) {
        return F(R"K(kernel void $(const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], device float* H [[buffer(5)]],
    const device float* INJ [[buffer(6)]], constant QmmParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6, HC = $u;
    const uint M = p.M;
    const uint o = tgid.x * 4u + sg;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        half4 xv0[8], xv1[8];
        float xs0 = 0.0f, xs1 = 0.0f;
        const device half4* xp0 = (const device half4*)(X + k0);
        const device half4* xp1 = (const device half4*)(X + (ulong)K + k0);
        $
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v0 = xp0[j]; xv0[j] = v0; xs0 += (float(v0.x) + float(v0.y)) + (float(v0.z) + float(v0.w));
            const half4 v1 = xp1[j]; xv1[j] = v1; xs1 += (float(v1.x) + float(v1.y)) + (float(v1.z) + float(v1.w));
        }
        const uint4 uq = ld_u32x4(W0, (ulong)o * KW + wi);
        const float sc = bf16f(ld_u16(S0, (ulong)o * KG + g)), bi = bf16f(ld_u16(B0, (ulong)o * KG + g));
        float d0, d1;
        dot32_m2(uq, xv0, xv1, d0, d1);
        acc0 = fma(sc, d0, fma(bi, xs0, acc0));
        acc1 = fma(sc, d1, fma(bi, xs1, acc1));
    }
    const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[o] = v0;
        $
        for (uint s = 0u; s < HC; ++s) {
            const ulong h0 = (ulong)s * N + o;
            H[h0] = H[h0] + v0 * INJ[s];
        }
        if (M > 1u) {
            Y[(ulong)N + o] = v1;
            $
            for (uint s = 0u; s < HC; ++s) {
                const ulong h1 = (ulong)(HC + s) * N + o;
                H[h1] = H[h1] + v1 * INJ[HC + s];
            }
        }
    }
})K",
                 name, N, K, HC, U, U, U);
    }
    return F(R"K(kernel void $(const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], device float* H [[buffer(5)]],
    const device float* INJ [[buffer(6)]], constant QmmParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6, MR = $u, HC = $u;
    const uint M = p.M;
    const uint o = tgid.x * 4u + sg;
    float acc[MR];
    $
    for (uint m = 0u; m < MR; ++m) acc[m] = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        const uint4 uq = ld_u32x4(W0, (ulong)o * KW + wi);
        const float sc = bf16f(ld_u16(S0, (ulong)o * KG + g)), bi = bf16f(ld_u16(B0, (ulong)o * KG + g));
        $
        for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(X + (ulong)m * K + k0);
                $
                for (uint j = 0u; j < 8u; ++j) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
                acc[m] = fma(sc, dot32(uq, xv), fma(bi, xs, acc[m]));
            }
        }
    }
    $
    for (uint m = 0u; m < MR; ++m) {
        if (m < M) {
            const float v = simd_sum(acc[m]);
            if (lane == 0u) {
                Y[(ulong)m * N + o] = v;
                $
                for (uint s = 0u; s < HC; ++s) {
                    const ulong hi = ((ulong)m * HC + s) * N + o;
                    H[hi] = H[hi] + v * INJ[m * HC + s];
                }
            }
        }
    }
})K",
             name, N, K, MR, HC, U, U, U, U, U);
}

std::string q4d_mma_out_inj_m8(const std::string& name, uint32_t N, uint32_t K, uint32_t HC, uint32_t TN) {
    check(N % (8u * TN) == 0 && K % 64u == 0 && HC >= 1u && TN >= 1u && TN <= 4u,
          "q4d mma_out_inj_m8: N % (8 * TN) == 0, K % 64 == 0, HC >= 1, 1 <= TN <= 4");
    return F(R"K(kernel void $(const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], device float* H [[buffer(5)]],
    const device float* INJ [[buffer(6)]], constant QmmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, G = K >> 6, TN = $u, KS = 8u, HC = $u;
    threadgroup float red[KS][TN][64];
    const uint n0 = tgid.x * (8u * TN);
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    float acc[TN][2];
    $
    for (uint t = 0u; t < TN; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
    const bool mok0 = fn < p.M, mok1 = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(mok0 ? fn : 0u) * K;
    const device half* xr1 = X + (ulong)(mok1 ? (fn + 1u) : 0u) * K;
    for (uint g = sg; g < G; g += KS) {
        uint2 wq[TN];
        float sc[TN], bi[TN];
        $
        for (uint t = 0u; t < TN; ++t) {
            const uint n = n0 + 8u * t + fm;
            const device uchar* qp = W0 + ((ulong)n * KW + 8u * g + 2u * b) * 4u;
            wq[t] = uint2(as_type<uint>(uchar4(*(const device packed_uchar4*)qp)),
                          as_type<uint>(uchar4(*(const device packed_uchar4*)(qp + 4))));
            sc[t] = bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(S0 + ((ulong)n * G + g) * 2u))));
            bi[t] = bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(B0 + ((ulong)n * G + g) * 2u))));
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = mok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = mok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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
        $
        for (uint t = 0u; t < TN; ++t) {
            const uint2 q = wq[t];
            const float sv = sc[t], bv = bi[t] - 1024.0f * sv;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            $
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? q.x : q.y;
                $
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc[t][0] = fma(sv, C.thread_elements()[0], fma(bv, s0, acc[t][0]));
            acc[t][1] = fma(sv, C.thread_elements()[1], fma(bv, s1, acc[t][1]));
        }
    }
    $
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6, r = (e >> 3) & 7u, m = e & 7u;
        const uint gn = n0 + 8u * t + r;
        if (m < p.M) {
            float v = 0.0f;
            $
            for (uint k = 0u; k < KS; ++k) v += red[k][t][r * 8u + m];
            Y[(ulong)m * N + gn] = v;
            $
            for (uint s = 0u; s < HC; ++s) {
                const ulong ho = ((ulong)m * HC + s) * N + gn;
                H[ho] = H[ho] + v * INJ[(ulong)m * HC + s];
            }
        }
    }
})K",
             name, N, K, TN, HC, U, U, U, U, U, U, U, U);
}

std::string q4d_gemv(const std::string& name, uint32_t N, uint32_t K, uint32_t R, uint32_t NSG, uint32_t HC) {
    check(N % (R * NSG) == 0 && K % 32 == 0 && R >= 1 && NSG >= 1, "q4d gemv: N % (R * NSG) == 0, K % 32 == 0");
    const bool inj = HC > 0;
    return F(R"K(kernel void $(const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]]$,
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6, R = $u, NSG = $u;
    const uint o0 = (tgid.x * NSG + sg) * R;
    float acc0[R];
    $
    for (uint rr = 0u; rr < R; rr++) acc0[rr] = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; j++) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < R; rr++) {
            const uint o = o0 + rr;
            const ulong w_row = (ulong)o * KW;
            {
                const uint4 uq = ld_u32x4(W0, w_row + wi);
                const float sc = bf16f(ld_u16(S0, (ulong)o * KG + g)), bi = bf16f(ld_u16(B0, (ulong)o * KG + g));
                acc0[rr] = fma(sc, dot32(uq, xv), fma(bi, xs, acc0[rr]));
            }
        }
    }
    for (uint rr = 0u; rr < R; rr++) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) {
            const uint o = o0 + rr;
            Y[o] = v;
            $
        }
    }
})K",
             name, inj ? ", device float* H [[buffer(5)]], const device float* INJ [[buffer(6)]]" : "", N, K, R, NSG, U,
             inj ? F("#pragma clang loop unroll(full)\n            for (uint s = 0u; s < $u; ++s) H[s * N + o] = H[s * N + o] + v * INJ[s];", HC)
                 : std::string());
}

// ---------------------------------------------------------------------------------------------------- GDN core
std::string q4d_gdn_core(const std::string& name, const GdnRestShape& s, bool gate_sigmoid) {
    check(s.Hk > 0 && s.Hv % s.Hk == 0 && s.Dk == 128 && s.Dv == 128 && s.KC == 4 && Q4D_GDN_SG * 32 >= 3 * 128 + 32 &&
              Q4D_GDN_SG * 4 == s.Dv,
          "q4d gdn core: Dk = Dv = 128, Hv % Hk == 0, conv width 4, four value rows per simdgroup");
    return F(R"K(kernel void $(const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]],
    const device float* a_in [[buffer(4)]], const device float* b_in [[buffer(5)]],
    const device ushort* A_log [[buffer(6)]], const device ushort* dt_bias [[buffer(7)]],
    const device float* state [[buffer(8)]], const device float* z_in [[buffer(9)]], const device ushort* weight [[buffer(10)]],
    device half* out [[buffer(11)]], constant Q4GdnCoreRt& p [[buffer(12)]], device float* state_out [[buffer(13)]],
    const device float* qkv_prev [[buffer(14)]], const device float* tape_prev [[buffer(15)]], device float* tape_out [[buffer(16)]],
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = HK * DK, GQ = HV / HK, NV = DV / 32u, CHUNK = 8u;
    constexpr uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    const bool write_tape = (p.flags & 1u) != 0u;
    const bool write_final = (p.flags & 2u) != 0u;
    threadgroup float s_q[CHUNK][DK], s_k[CHUNK][DK], s_v[CHUNK][DV], s_y[CHUNK][DV];
    threadgroup float s_sq[CHUNK][8];
    threadgroup float s_gb[CHUNK][2];
    const uint hk = hv / GQ;
    // Issue this simdgroup's 4 rows of s.ssm DRAM reads FIRST, before conv/norm and even before flush_keep replay,
    // so the 2 MB/layer state load overlaps the entire batched Phase 1 conv + Q/K norm on every verify round.
    const uint base_k = lane * 4u, dv0 = sg * 4u;
    const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
    float4 s0 = *((const device float4*)(state + st_base));
    float4 s1 = *((const device float4*)(state + st_base + DK));
    float4 s2 = *((const device float4*)(state + st_base + 2u * DK));
    float4 s3 = *((const device float4*)(state + st_base + 3u * DK));
    const uint part = tid >> 7, i = tid & 127u;
    const uint c = (part == 0u) ? hk * DK + i : ((part == 1u) ? KEY + hk * DK + i : 2u * KEY + hv * DV + i);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    if (p.flush_keep > 0u) {
        if (tid < 3u * 128u) {
            const int fk = int(p.flush_keep);
            const int i0 = fk - 3, i1 = fk - 2, i2 = fk - 1;
            t0 = (i0 < 0) ? conv_state_in[(uint)(i0 + 3) * C + c] : qkv_prev[(ulong)i0 * C + c];
            t1 = (i1 < 0) ? conv_state_in[(uint)(i1 + 3) * C + c] : qkv_prev[(ulong)i1 * C + c];
            t2 = (i2 < 0) ? conv_state_in[(uint)(i2 + 3) * C + c] : qkv_prev[(ulong)i2 * C + c];
            if (!write_final && (part == 2u || hv % GQ == 0u)) {
                conv_state_out[c] = t0;
                conv_state_out[C + c] = t1;
                conv_state_out[2u * C + c] = t2;
            }
        }
        if (p.M == 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            if (!write_final) {
                *((device float4*)(state_out + st_base))           = s0;
                *((device float4*)(state_out + st_base + DK))      = s1;
                *((device float4*)(state_out + st_base + 2u * DK)) = s2;
                *((device float4*)(state_out + st_base + 3u * DK)) = s3;
            }
            return;
        }
        if (tid < 3u * 128u) {
            const ushort4 cw = ushort4(*(const device packed_ushort4*)(conv_w + c * 4u));
            w0 = bf16f(cw.x); w1 = bf16f(cw.y); w2 = bf16f(cw.z); w3 = bf16f(cw.w);
        }
    } else {
        if (p.M == 0u) return;
        if (tid < 3u * 128u) {
            const ushort4 cw = ushort4(*(const device packed_ushort4*)(conv_w + c * 4u));
            w0 = bf16f(cw.x); w1 = bf16f(cw.y); w2 = bf16f(cw.z); w3 = bf16f(cw.w);
            t0 = conv_state_in[c]; t1 = conv_state_in[C + c]; t2 = conv_state_in[2u * C + c];
        }
    }
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 3u * 128u) {
        neg_ea = -exp(bf16f(A_log[hv]));
        dtb = bf16f(dt_bias[hv]);
    }
    const float inv_scale = rsqrt(float(p.Dk));
    const float qk_scale = (part == 1u) ? inv_scale : (inv_scale * inv_scale);
    for (uint t0_blk = 0u; t0_blk < p.M; t0_blk += CHUNK) {
        const uint mb = min(CHUNK, p.M - t0_blk);
        // Phase 1a (zero barriers): conv1d + SiLU + s_sq + g/beta for all mb <= 8 tokens in this chunk.
        if (tid < 3u * 128u) {
            for (uint lt = 0u; lt < mb; ++lt) {
                const uint t = t0_blk + lt;
                const float x = qkv_in[(ulong)t * C + c];
                const float sv = silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
                t0 = t1; t1 = t2; t2 = x;
                if (part == 0u) {
                    s_q[lt][i] = sv;
                    const float sq = simd_sum(sv * sv);
                    if (lane == 0u) s_sq[lt][sg] = sq;
                } else if (part == 1u) {
                    s_k[lt][i] = sv;
                    const float sq = simd_sum(sv * sv);
                    if (lane == 0u) s_sq[lt][sg] = sq;
                } else {
                    s_v[lt][i] = sv;
                    if (write_tape) tape_out[(ulong)t * TAPE_ROW + KEY + hv * DV + i] = sv;
                }
            }
        } else if (tid == 3u * 128u) {
            for (uint lt = 0u; lt < mb; ++lt) {
                const uint t = t0_blk + lt;
                const float gv = exp(neg_ea * softplus(a_in[t * HV + hv] + dtb));
                const float bv = sigmoid(b_in[t * HV + hv]);
                s_gb[lt][0] = gv;
                s_gb[lt][1] = bv;
                if (write_tape) {
                    tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + hv] = gv;
                    tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + HV + hv] = bv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 1b (zero barriers): Q/K L2 normalization for all mb tokens.
        if (tid < 2u * 128u) {
            const uint b = part * 4u;
            for (uint lt = 0u; lt < mb; ++lt) {
                const float tot = (s_sq[lt][b] + s_sq[lt][b + 1u]) + (s_sq[lt][b + 2u] + s_sq[lt][b + 3u]);
                const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
                if (part == 0u) {
                    s_q[lt][i] = s_q[lt][i] * mul;
                } else {
                    const float qkv_n = s_k[lt][i] * mul;
                    s_k[lt][i] = qkv_n;
                    if (write_tape && (hv % GQ == 0u)) tape_out[(ulong)(t0_blk + lt) * TAPE_ROW + hk * DK + i] = qkv_n;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 2 (zero barriers): deferred flush_keep tape replay (chunk 0) + all mb delta-rule recurrence steps.
        if (t0_blk == 0u && p.flush_keep > 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            if (!write_final) {
                *((device float4*)(state_out + st_base))           = s0;
                *((device float4*)(state_out + st_base + DK))      = s1;
                *((device float4*)(state_out + st_base + 2u * DK)) = s2;
                *((device float4*)(state_out + st_base + 3u * DK)) = s3;
            }
        }
        for (uint lt = 0u; lt < mb; ++lt) {
            const float g = s_gb[lt][0], beta = s_gb[lt][1];
            const float4 kv = *((const threadgroup float4*)(s_k[lt] + base_k));
            const float4 qv = *((const threadgroup float4*)(s_q[lt] + base_k));
            const float4 vv = *((const threadgroup float4*)(s_v[lt] + dv0));
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
            s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            if (p.eps_norm >= 0.0f) {
                const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
                if (lane == 0u) { s_y[lt][dv0] = o0; s_y[lt][dv0 + 1u] = o1; s_y[lt][dv0 + 2u] = o2; s_y[lt][dv0 + 3u] = o3; }
            }
        }
        // Phase 3: mb-way parallel RMSNorm(y) * norm.weight * gate(z) as half (one simdgroup per token).
        if (p.eps_norm >= 0.0f) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < mb) {
                const uint t = t0_blk + sg;
                const ulong off = (ulong)t * HV * DV + (ulong)hv * DV;
                float yv[NV];
                float sq = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < NV; ++j) { yv[j] = s_y[sg][j * 32u + lane]; sq = fma(yv[j], yv[j], sq); }
                const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < NV; ++j) {
                    const uint idx = j * 32u + lane;
                    out[off + idx] = clamp_h(yv[j] * inv_rms * bf16f(weight[idx]) * $(z_in[off + idx]));
                }
            }
        }
        if (t0_blk + mb < p.M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (write_final) {
        *((device float4*)(state_out + st_base))           = s0;
        *((device float4*)(state_out + st_base + DK))      = s1;
        *((device float4*)(state_out + st_base + 2u * DK)) = s2;
        *((device float4*)(state_out + st_base + 3u * DK)) = s3;
        if (tid < 3u * 128u && (part == 2u || hv % GQ == 0u)) {
            conv_state_out[c] = t0;
            conv_state_out[C + c] = t1;
            conv_state_out[2u * C + c] = t2;
        }
    }
})K",
             name, s.Hk, s.Dk, s.Hv, s.Dv, s.C(), gate_sigmoid ? "sigmoid" : "silu");
}

std::string q4d_gdn_core_512(const std::string& name, const GdnRestShape& s, bool gate_sigmoid) {
    check(s.Hk > 0 && s.Hv % s.Hk == 0 && s.Dk == 128 && s.Dv == 128 && s.KC == 4 &&
              Q4D_GDN_SG_FALLBACK * 32 >= 3 * 128 + 32 && Q4D_GDN_SG_FALLBACK * 8 == s.Dv,
          "q4d gdn core 512: Dk = Dv = 128, Hv % Hk == 0, conv width 4, 16 simdgroups x 2 passes");
    return F(R"K(kernel void $(const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]],
    const device float* a_in [[buffer(4)]], const device float* b_in [[buffer(5)]],
    const device ushort* A_log [[buffer(6)]], const device ushort* dt_bias [[buffer(7)]],
    const device float* state [[buffer(8)]], const device float* z_in [[buffer(9)]], const device ushort* weight [[buffer(10)]],
    device half* out [[buffer(11)]], constant Q4GdnCoreRt& p [[buffer(12)]], device float* state_out [[buffer(13)]],
    const device float* qkv_prev [[buffer(14)]], const device float* tape_prev [[buffer(15)]], device float* tape_out [[buffer(16)]],
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = HK * DK, GQ = HV / HK, NV = DV / 32u, MAX_M = 8u;
    constexpr uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    if (p.M > MAX_M) return;
    const bool write_tape = (p.flags & 1u) != 0u;
    const bool write_final = (p.flags & 2u) != 0u;
    threadgroup float s_q[MAX_M][DK], s_k[MAX_M][DK], s_v[MAX_M][DV], s_y[MAX_M][DV];
    threadgroup float s_sq[8];
    threadgroup float s_gb[MAX_M][2];
    const uint hk = hv / GQ;
    const uint part = tid >> 7, i = tid & 127u;
    const uint c = (part == 0u) ? hk * DK + i : ((part == 1u) ? KEY + hk * DK + i : 2u * KEY + hv * DV + i);
    // Phase 1: conv1d + Q/K norm + g/beta for all M <= 8 tokens (frees conv registers before loading state rows).
    {
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        if (p.flush_keep > 0u) {
            if (tid < 3u * 128u) {
                const int fk = int(p.flush_keep);
                const int i0 = fk - 3, i1 = fk - 2, i2 = fk - 1;
                t0 = (i0 < 0) ? conv_state_in[(uint)(i0 + 3) * C + c] : qkv_prev[(ulong)i0 * C + c];
                t1 = (i1 < 0) ? conv_state_in[(uint)(i1 + 3) * C + c] : qkv_prev[(ulong)i1 * C + c];
                t2 = (i2 < 0) ? conv_state_in[(uint)(i2 + 3) * C + c] : qkv_prev[(ulong)i2 * C + c];
                if (!write_final && (part == 2u || hv % GQ == 0u)) {
                    conv_state_out[c] = t0;
                    conv_state_out[C + c] = t1;
                    conv_state_out[2u * C + c] = t2;
                }
                if (p.M > 0u) {
                    w0 = bf16f(conv_w[c * 4u + 0u]); w1 = bf16f(conv_w[c * 4u + 1u]);
                    w2 = bf16f(conv_w[c * 4u + 2u]); w3 = bf16f(conv_w[c * 4u + 3u]);
                }
            }
        } else {
            if (p.M == 0u) return;
            if (tid < 3u * 128u) {
                w0 = bf16f(conv_w[c * 4u + 0u]); w1 = bf16f(conv_w[c * 4u + 1u]);
                w2 = bf16f(conv_w[c * 4u + 2u]); w3 = bf16f(conv_w[c * 4u + 3u]);
                t0 = conv_state_in[c]; t1 = conv_state_in[C + c]; t2 = conv_state_in[2u * C + c];
            }
        }
        if (p.M > 0u) {
            float neg_ea = 0.0f, dtb = 0.0f;
            if (tid == 3u * 128u) {
                neg_ea = -exp(bf16f(A_log[hv]));
                dtb = bf16f(dt_bias[hv]);
            }
            for (uint t = 0u; t < p.M; ++t) {
                float sv = 0.0f;
                if (tid < 3u * 128u) {
                    const float x = qkv_in[(ulong)t * C + c];
                    sv = silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
                    t0 = t1; t1 = t2; t2 = x;
                    if (part < 2u) {
                        const float sq = simd_sum(sv * sv);
                        if (lane == 0u) s_sq[sg] = sq;
                    } else {
                        s_v[t][i] = sv;
                        if (write_tape) tape_out[(ulong)t * TAPE_ROW + KEY + hv * DV + i] = sv;
                    }
                } else if (tid == 3u * 128u) {
                    const float gv = exp(neg_ea * softplus(a_in[t * HV + hv] + dtb));
                    const float bv = sigmoid(b_in[t * HV + hv]);
                    s_gb[t][0] = gv;
                    s_gb[t][1] = bv;
                    if (write_tape) {
                        tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + hv] = gv;
                        tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + HV + hv] = bv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 2u * 128u) {
                    const uint b = part * 4u;
                    const float inv_scale = rsqrt(float(p.Dk));
                    const float qk_scale = (part == 1u) ? inv_scale : (inv_scale * inv_scale);
                    const float tot = (s_sq[b] + s_sq[b + 1u]) + (s_sq[b + 2u] + s_sq[b + 3u]);
                    const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
                    const float qkv_n = sv * mul;
                    if (part == 0u) {
                        s_q[t][i] = qkv_n;
                    } else {
                        s_k[t][i] = qkv_n;
                        if (write_tape && (hv % GQ == 0u)) tape_out[(ulong)t * TAPE_ROW + hk * DK + i] = qkv_n;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (write_final && tid < 3u * 128u && (part == 2u || hv % GQ == 0u)) {
                conv_state_out[c] = t0;
                conv_state_out[C + c] = t1;
                conv_state_out[2u * C + c] = t2;
            }
        }
    }
    // Phase 2: delta-rule state replay + update in two 64-row passes (16 simdgroups x 4 rows per pass).
    const uint base_k = lane * 4u;
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint dv0 = (pass * 16u + sg) * 4u;
        const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
        float4 s0 = *((const device float4*)(state + st_base));
        float4 s1 = *((const device float4*)(state + st_base + DK));
        float4 s2 = *((const device float4*)(state + st_base + 2u * DK));
        float4 s3 = *((const device float4*)(state + st_base + 3u * DK));
        if (p.flush_keep > 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            if (!write_final) {
                *((device float4*)(state_out + st_base))           = s0;
                *((device float4*)(state_out + st_base + DK))      = s1;
                *((device float4*)(state_out + st_base + 2u * DK)) = s2;
                *((device float4*)(state_out + st_base + 3u * DK)) = s3;
            }
        }
        for (uint t = 0u; t < p.M; ++t) {
            const float g = s_gb[t][0], beta = s_gb[t][1];
            const float4 kv = float4(s_k[t][base_k], s_k[t][base_k + 1u], s_k[t][base_k + 2u], s_k[t][base_k + 3u]);
            const float4 qv = float4(s_q[t][base_k], s_q[t][base_k + 1u], s_q[t][base_k + 2u], s_q[t][base_k + 3u]);
            const float4 vv = float4(s_v[t][dv0], s_v[t][dv0 + 1u], s_v[t][dv0 + 2u], s_v[t][dv0 + 3u]);
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
            s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            if (p.eps_norm >= 0.0f) {
                const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
                if (lane == 0u) { s_y[t][dv0] = o0; s_y[t][dv0 + 1u] = o1; s_y[t][dv0 + 2u] = o2; s_y[t][dv0 + 3u] = o3; }
            }
        }
        if (write_final && p.M > 0u) {
            *((device float4*)(state_out + st_base))           = s0;
            *((device float4*)(state_out + st_base + DK))      = s1;
            *((device float4*)(state_out + st_base + 2u * DK)) = s2;
            *((device float4*)(state_out + st_base + 3u * DK)) = s3;
        }
    }
    // Phase 3: RMSNorm(y) * norm.weight * gate(z) as half (one simdgroup per token t < M).
    if (p.M > 0u && p.eps_norm >= 0.0f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < p.M) {
            const uint t = sg;
            const ulong off = (ulong)t * HV * DV + (ulong)hv * DV;
            float yv[NV];
            float sq = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NV; ++j) { yv[j] = s_y[t][j * 32u + lane]; sq = fma(yv[j], yv[j], sq); }
            const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NV; ++j) {
                const uint idx = j * 32u + lane;
                out[off + idx] = clamp_h(yv[j] * inv_rms * bf16f(weight[idx]) * $(z_in[off + idx]));
            }
        }
    }
})K",
             name, s.Hk, s.Dk, s.Hv, s.Dv, s.C(), gate_sigmoid ? "sigmoid" : "silu");
}

std::string q4d_gdn_core_512_p1(const std::string& name, const GdnRestShape& s) {
    check(s.Hk > 0 && s.Hv % s.Hk == 0 && s.Dk == 128 && s.Dv == 128 && s.KC == 4 &&
              Q4D_GDN_SG_FALLBACK * 32 >= 3 * 128 + 32,
          "q4d gdn core 512 p1: Dk = Dv = 128, Hv % Hk == 0, conv width 4");
    return F(R"K(kernel void $(const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]],
    const device float* a_in [[buffer(4)]], const device float* b_in [[buffer(5)]],
    const device ushort* A_log [[buffer(6)]], const device ushort* dt_bias [[buffer(7)]],
    constant Q4GdnCoreRt& p [[buffer(8)]], const device float* qkv_prev [[buffer(9)]],
    device float* tape_out [[buffer(10)]], device float* q_out [[buffer(11)]],
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = HK * DK, GQ = HV / HK;
    constexpr uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    threadgroup float s_sq[8];
    const uint hk = hv / GQ;
    const uint part = tid >> 7, i = tid & 127u;
    const uint c = (part == 0u) ? hk * DK + i : ((part == 1u) ? KEY + hk * DK + i : 2u * KEY + hv * DV + i);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    if (p.flush_keep > 0u) {
        if (tid < 3u * 128u) {
            const int fk = int(p.flush_keep);
            const int i0 = fk - 3, i1 = fk - 2, i2 = fk - 1;
            t0 = (i0 < 0) ? conv_state_in[(uint)(i0 + 3) * C + c] : qkv_prev[(ulong)i0 * C + c];
            t1 = (i1 < 0) ? conv_state_in[(uint)(i1 + 3) * C + c] : qkv_prev[(ulong)i1 * C + c];
            t2 = (i2 < 0) ? conv_state_in[(uint)(i2 + 3) * C + c] : qkv_prev[(ulong)i2 * C + c];
            if (part == 2u || hv % GQ == 0u) {
                conv_state_out[c] = t0;
                conv_state_out[C + c] = t1;
                conv_state_out[2u * C + c] = t2;
            }
            if (p.M > 0u) {
                w0 = bf16f(conv_w[c * 4u + 0u]); w1 = bf16f(conv_w[c * 4u + 1u]);
                w2 = bf16f(conv_w[c * 4u + 2u]); w3 = bf16f(conv_w[c * 4u + 3u]);
            }
        }
    } else {
        if (p.M == 0u) return;
        if (tid < 3u * 128u) {
            w0 = bf16f(conv_w[c * 4u + 0u]); w1 = bf16f(conv_w[c * 4u + 1u]);
            w2 = bf16f(conv_w[c * 4u + 2u]); w3 = bf16f(conv_w[c * 4u + 3u]);
            t0 = conv_state_in[c]; t1 = conv_state_in[C + c]; t2 = conv_state_in[2u * C + c];
        }
    }
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 3u * 128u) {
        neg_ea = -exp(bf16f(A_log[hv]));
        dtb = bf16f(dt_bias[hv]);
    }
    for (uint t = 0u; t < p.M; ++t) {
        float sv = 0.0f;
        if (tid < 3u * 128u) {
            const float x = qkv_in[(ulong)t * C + c];
            sv = silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
            t0 = t1; t1 = t2; t2 = x;
            if (part < 2u) {
                const float sq = simd_sum(sv * sv);
                if (lane == 0u) s_sq[sg] = sq;
            } else {
                tape_out[(ulong)t * TAPE_ROW + KEY + hv * DV + i] = sv;
            }
        } else if (tid == 3u * 128u) {
            const float gv = exp(neg_ea * softplus(a_in[t * HV + hv] + dtb));
            const float bv = sigmoid(b_in[t * HV + hv]);
            tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + hv] = gv;
            tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + HV + hv] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u * 128u && (hv % GQ == 0u)) {
            const uint b = part * 4u;
            const float inv_scale = rsqrt(float(p.Dk));
            const float qk_scale = (part == 1u) ? inv_scale : (inv_scale * inv_scale);
            const float tot = (s_sq[b] + s_sq[b + 1u]) + (s_sq[b + 2u] + s_sq[b + 3u]);
            const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
            const float qkv_n = sv * mul;
            if (part == 0u) q_out[(ulong)t * KEY + hk * DK + i] = qkv_n;
            else            tape_out[(ulong)t * TAPE_ROW + hk * DK + i] = qkv_n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
})K",
             name, s.Hk, s.Dk, s.Hv, s.Dv, s.C());
}

std::string q4d_gdn_core_512_p2(const std::string& name, const GdnRestShape& s, bool gate_sigmoid) {
    check(s.Hk > 0 && s.Hv % s.Hk == 0 && s.Dk == 128 && s.Dv == 128 && s.KC == 4 &&
              Q4D_GDN_SG_FALLBACK * 8 == s.Dv,
          "q4d gdn core 512 p2: Dk = Dv = 128, Hv % Hk == 0, 16 simdgroups x 2 passes");
    return F(R"K(kernel void $(const device float* state [[buffer(0)]], const device float* z_in [[buffer(1)]],
    const device ushort* weight [[buffer(2)]], device half* out [[buffer(3)]], constant Q4GdnCoreRt& p [[buffer(4)]],
    device float* state_out [[buffer(5)]], const device float* tape_prev [[buffer(6)]],
    const device float* tape_cur [[buffer(7)]], const device float* q_in [[buffer(8)]],
    uint hv [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, KEY = HK * DK, GQ = HV / HK, NV = DV / 32u, MAX_M = 32u;
    constexpr uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    if (p.M > MAX_M) return;
    threadgroup float s_y[MAX_M][DV];
    const uint hk = hv / GQ;
    const uint base_k = lane * 4u;
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint dv0 = (pass * 16u + sg) * 4u;
        const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
        float4 s0 = *((const device float4*)(state + st_base));
        float4 s1 = *((const device float4*)(state + st_base + DK));
        float4 s2 = *((const device float4*)(state + st_base + 2u * DK));
        float4 s3 = *((const device float4*)(state + st_base + 3u * DK));
        if (p.flush_keep > 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            *((device float4*)(state_out + st_base))           = s0;
            *((device float4*)(state_out + st_base + DK))      = s1;
            *((device float4*)(state_out + st_base + 2u * DK)) = s2;
            *((device float4*)(state_out + st_base + 3u * DK)) = s3;
        }
        for (uint t = 0u; t < p.M; ++t) {
            const ulong tb = (ulong)t * TAPE_ROW;
            const float4 kv = *((const device float4*)(tape_cur + tb + hk * DK + base_k));
            const float4 qv = *((const device float4*)(q_in + (ulong)t * KEY + hk * DK + base_k));
            const float4 vv = *((const device float4*)(tape_cur + tb + KEY + hv * DV + dv0));
            const float g = tape_cur[tb + KEY + HV * DV + hv];
            const float beta = tape_cur[tb + KEY + HV * DV + HV + hv];
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
            s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            if (p.eps_norm >= 0.0f) {
                const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
                if (lane == 0u) { s_y[t][dv0] = o0; s_y[t][dv0 + 1u] = o1; s_y[t][dv0 + 2u] = o2; s_y[t][dv0 + 3u] = o3; }
            }
        }
    }
    if (p.M > 0u && p.eps_norm >= 0.0f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = sg; t < p.M; t += 16u) {
            const ulong off = (ulong)t * HV * DV + (ulong)hv * DV;
            float yv[NV];
            float sq = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NV; ++j) { yv[j] = s_y[t][j * 32u + lane]; sq = fma(yv[j], yv[j], sq); }
            const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NV; ++j) {
                const uint idx = j * 32u + lane;
                out[off + idx] = clamp_h(yv[j] * inv_rms * bf16f(weight[idx]) * $(z_in[off + idx]));
            }
        }
    }
})K",
             name, s.Hk, s.Dk, s.Hv, s.Dv, gate_sigmoid ? "sigmoid" : "silu");
}

}  // namespace kgen
