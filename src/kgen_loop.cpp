// Kernel generator templates for Qwen4 recurrent-depth loop adapters (see kgen_loop.hpp).
#include "kgen_loop.hpp"
#include "kgen_util.hpp"

#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

std::string loop_helpers() {
    return R"K(struct LoopPrepParams { uint M; float eps; uint mode; uint pad; };
struct LoopProjAParams { uint M; uint K; uint R; uint split_k; };
struct LoopProjBParams { uint M; uint R; uint S; uint pad; };
struct LoopApplyParams { uint M; float eps; uint delta_rms_match; uint pad; };
struct LoopCdParams { uint M; float omega; float eps; uint flags; };

inline float loop_bf16f(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort loop_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return ushort((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
})K";
}

std::string k_entry_prep(const std::string& name, const LoopShape& s) {
    const uint32_t E = s.D / 256u;
    return F(R"K(// Per-(token, stream) grouped RMSNorm of s_prev and anchor -> cat_bf16 [M, 2 * HC * D] + stats [M, HC].
// Grid (HC, M, 1), 256 threads.
kernel void $(const device float* anchor [[buffer(0)]], const device float* s_prev [[buffer(1)]],
    const device float* w_ns [[buffer(2)]], const device float* w_na [[buffer(3)]],
    device ushort* cat_bf16 [[buffer(4)]], device float4* stats [[buffer(5)]],
    constant LoopPrepParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, E = $u;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base = ((ulong)m * HC + st) * D;
    const ulong wbase = (ulong)st * D;
    float af[E], sf[E];
    float sa2 = 0.0f, ss2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const uint col = j * 256u + tid;
        const float a = anchor[base + col], sv = s_prev[base + col];
        af[j] = a; sf[j] = sv;
        sa2 = fma(a, a, sa2);
        ss2 = fma(sv, sv, ss2);
    }
    threadgroup float sm_a[8], sm_s[8];
    const float w_a = simd_sum(sa2), w_s = simd_sum(ss2);
    if (lane == 0u) { sm_a[sg] = w_a; sm_s[sg] = w_s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_a = (sm_a[0] + sm_a[1]) + (sm_a[2] + sm_a[3]) + (sm_a[4] + sm_a[5]) + (sm_a[6] + sm_a[7]);
    const float tot_s = (sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3]) + (sm_s[4] + sm_s[5]) + (sm_s[6] + sm_s[7]);
    const float rms_a = sqrt(tot_a * (1.0f / float(D)) + p.eps);
    const float rms_s = sqrt(tot_s * (1.0f / float(D)) + p.eps);
    const float inv_a = 1.0f / rms_a, inv_s = 1.0f / rms_s;
    const ulong out_ns = ((ulong)m * (2u * HC) + st) * D;
    const ulong out_na = ((ulong)m * (2u * HC) + HC + st) * D;
    float sns2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const uint col = j * 256u + tid;
        const float ns = sf[j] * inv_s * (1.0f + w_ns[wbase + col]);
        const float na = af[j] * inv_a * (1.0f + w_na[wbase + col]);
        sns2 = fma(ns, ns, sns2);
        cat_bf16[out_ns + col] = loop_f32_to_bf16(ns);
        cat_bf16[out_na + col] = loop_f32_to_bf16(na);
    }
    const float w_ns2 = simd_sum(sns2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sm_s[sg] = w_ns2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot_ns = (sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3]) + (sm_s[4] + sm_s[5]) + (sm_s[6] + sm_s[7]);
        const float rms_ns = sqrt(tot_ns * (1.0f / float(D)) + p.eps);
        const float s_hat_scale = (p.mode != 0u) ? rms_a : (rms_a / rms_ns);
        stats[(ulong)m * HC + st] = float4(rms_s, rms_a, s_hat_scale, 0.0f);
    }
})K",
             name, s.D, s.HC, E);
}

std::string k_mixer_prep(const std::string& name, const LoopShape& s) {
    const uint32_t E = s.D / 256u;
    return F(R"K(// Per-(token, stream) grouped RMSNorm of m_src -> u_bf16 [M, HC * D].
// Grid (HC, M, 1), 256 threads.
kernel void $(const device float* m_src [[buffer(0)]], const device float* w_norm [[buffer(1)]],
    device ushort* u_bf16 [[buffer(2)]], constant LoopPrepParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, E = $u;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base = ((ulong)m * HC + st) * D;
    const ulong wbase = (ulong)st * D;
    float mf[E];
    float sm2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const uint col = j * 256u + tid;
        const float v = m_src[base + col];
        mf[j] = v;
        sm2 = fma(v, v, sm2);
    }
    threadgroup float sm[8];
    const float wm = simd_sum(sm2);
    if (lane == 0u) sm[sg] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    const float inv_rms = rsqrt(tot * (1.0f / float(D)) + p.eps);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const uint col = j * 256u + tid;
        u_bf16[base + col] = loop_f32_to_bf16(mf[j] * inv_rms * (1.0f + w_norm[wbase + col]));
    }
})K",
             name, s.D, s.HC, E);
}

std::string k_proj_a(const std::string& name) {
    return F(R"K(// Barrier-free BF16 low-rank down-projection Z [M, R] = X [M, K] @ A_t [K, R] with optional split-K.
// Grid (ceil(R / 128), ceil(M / 8), split_k), 128 threads. Uniform L1 broadcast on X, coalesced A_t loads.
kernel void $(const device ushort* X [[buffer(0)]], const device ushort* A_t [[buffer(1)]],
    device ushort* out_z [[buffer(2)]], device float* part [[buffer(3)]],
    constant LoopProjAParams& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint r = tgid.x * 128u + tid;
    const uint m0 = tgid.y * 8u;
    const uint sk = tgid.z;
    if (r >= p.R || m0 >= p.M || sk >= p.split_k) return;
    const uint tm = min(8u, p.M - m0);
    const uint k_per = (((p.K + p.split_k - 1u) / p.split_k) + 3u) & ~3u;
    const uint k0 = sk * k_per;
    const uint k1 = min(p.K, k0 + k_per);
    const device ushort* a_col = A_t + r;
    if (tm == 1u) {
        const device ushort* x0 = X + (ulong)m0 * p.K;
        float acc = 0.0f;
        uint k = k0;
        for (; k + 3u < k1; k += 4u) {
            const ushort4 xv = *(const device ushort4*)(x0 + k);
            acc = fma(loop_bf16f(xv.x), loop_bf16f(a_col[(ulong)(k + 0u) * p.R]), acc);
            acc = fma(loop_bf16f(xv.y), loop_bf16f(a_col[(ulong)(k + 1u) * p.R]), acc);
            acc = fma(loop_bf16f(xv.z), loop_bf16f(a_col[(ulong)(k + 2u) * p.R]), acc);
            acc = fma(loop_bf16f(xv.w), loop_bf16f(a_col[(ulong)(k + 3u) * p.R]), acc);
        }
        for (; k < k1; ++k) acc = fma(loop_bf16f(x0[k]), loop_bf16f(a_col[(ulong)k * p.R]), acc);
        if (p.split_k == 1u) out_z[(ulong)m0 * p.R + r] = loop_f32_to_bf16(acc);
        else                 part[((ulong)m0 * p.split_k + sk) * p.R + r] = acc;
        return;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const device ushort* xr[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) xr[m] = X + (ulong)(m0 + min(m, tm - 1u)) * p.K;
    uint k = k0;
    for (; k + 3u < k1; k += 4u) {
        const float a0 = loop_bf16f(a_col[(ulong)(k + 0u) * p.R]);
        const float a1 = loop_bf16f(a_col[(ulong)(k + 1u) * p.R]);
        const float a2 = loop_bf16f(a_col[(ulong)(k + 2u) * p.R]);
        const float a3 = loop_bf16f(a_col[(ulong)(k + 3u) * p.R]);
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) {
            const ushort4 xv = *(const device ushort4*)(xr[m] + k);
            acc[m] = fma(loop_bf16f(xv.x), a0, acc[m]);
            acc[m] = fma(loop_bf16f(xv.y), a1, acc[m]);
            acc[m] = fma(loop_bf16f(xv.z), a2, acc[m]);
            acc[m] = fma(loop_bf16f(xv.w), a3, acc[m]);
        }
    }
    for (; k < k1; ++k) {
        const float a0 = loop_bf16f(a_col[(ulong)k * p.R]);
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) acc[m] = fma(loop_bf16f(xr[m][k]), a0, acc[m]);
    }
    if (p.split_k == 1u) {
        for (uint m = 0u; m < tm; ++m) out_z[(ulong)(m0 + m) * p.R + r] = loop_f32_to_bf16(acc[m]);
    } else {
        for (uint m = 0u; m < tm; ++m) part[((ulong)(m0 + m) * p.split_k + sk) * p.R + r] = acc[m];
    }
})K",
             name);
}

std::string k_proj_a_reduce(const std::string& name) {
    return F(R"K(// Reduce split-K FP32 partials [M, split_k, R] -> out_z BF16 [M, R].
// Grid (ceil(R / 128), M, 1), 128 threads.
kernel void $(const device float* part [[buffer(0)]], device ushort* out_z [[buffer(1)]],
    constant LoopProjAParams& p [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint r = tgid.x * 128u + tid, m = tgid.y;
    if (r >= p.R || m >= p.M) return;
    float sum = 0.0f;
    const ulong mbase = (ulong)m * p.split_k * p.R + r;
    for (uint s = 0u; s < p.split_k; ++s) sum += part[mbase + (ulong)s * p.R];
    out_z[(ulong)m * p.R + r] = loop_f32_to_bf16(sum);
})K",
             name);
}

std::string k_proj_b(const std::string& name) {
    return F(R"K(// Barrier-free BF16 low-rank up-projection delta [M, S] = Z [M, R] @ B_t [R, S] (reads B_t once per 8 rows).
// Grid (ceil(S / 128), ceil(M / 8), 1), 128 threads.
kernel void $(const device ushort* Z [[buffer(0)]], const device ushort* B_t [[buffer(1)]],
    device float* delta [[buffer(2)]], constant LoopProjBParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint n = tgid.x * 128u + tid;
    const uint m0 = tgid.y * 8u;
    if (n >= p.S || m0 >= p.M) return;
    const uint tm = min(8u, p.M - m0);
    const device ushort* b_col = B_t + n;
    if (tm == 1u) {
        const device ushort* z0 = Z + (ulong)m0 * p.R;
        float acc = 0.0f;
        uint r = 0u;
        for (; r + 3u < p.R; r += 4u) {
            const ushort4 zv = *(const device ushort4*)(z0 + r);
            acc = fma(loop_bf16f(zv.x), loop_bf16f(b_col[(ulong)(r + 0u) * p.S]), acc);
            acc = fma(loop_bf16f(zv.y), loop_bf16f(b_col[(ulong)(r + 1u) * p.S]), acc);
            acc = fma(loop_bf16f(zv.z), loop_bf16f(b_col[(ulong)(r + 2u) * p.S]), acc);
            acc = fma(loop_bf16f(zv.w), loop_bf16f(b_col[(ulong)(r + 3u) * p.S]), acc);
        }
        for (; r < p.R; ++r) acc = fma(loop_bf16f(z0[r]), loop_bf16f(b_col[(ulong)r * p.S]), acc);
        delta[(ulong)m0 * p.S + n] = acc;
        return;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const device ushort* zr[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) zr[m] = Z + (ulong)(m0 + min(m, tm - 1u)) * p.R;
    uint r = 0u;
    for (; r + 3u < p.R; r += 4u) {
        const float b0 = loop_bf16f(b_col[(ulong)(r + 0u) * p.S]);
        const float b1 = loop_bf16f(b_col[(ulong)(r + 1u) * p.S]);
        const float b2 = loop_bf16f(b_col[(ulong)(r + 2u) * p.S]);
        const float b3 = loop_bf16f(b_col[(ulong)(r + 3u) * p.S]);
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) {
            const ushort4 zv = *(const device ushort4*)(zr[m] + r);
            acc[m] = fma(loop_bf16f(zv.x), b0, acc[m]);
            acc[m] = fma(loop_bf16f(zv.y), b1, acc[m]);
            acc[m] = fma(loop_bf16f(zv.z), b2, acc[m]);
            acc[m] = fma(loop_bf16f(zv.w), b3, acc[m]);
        }
    }
    for (; r < p.R; ++r) {
        const float b0 = loop_bf16f(b_col[(ulong)r * p.S]);
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) acc[m] = fma(loop_bf16f(zr[m][r]), b0, acc[m]);
    }
    for (uint m = 0u; m < tm; ++m) delta[(ulong)(m0 + m) * p.S + n] = acc[m];
})K",
             name);
}

std::string k_entry_apply(const std::string& name, const LoopShape& s) {
    const uint32_t E = s.D / 256u;
    return F(R"K(// WorkspaceEntry residual blend from L2-resident delta [M, HC, D] with optional delta_rms_match.
// Grid (HC, M, 1), 256 threads.
kernel void $(const device float* delta [[buffer(0)]], const device float* anchor [[buffer(1)]],
    const device float* s_prev [[buffer(2)]], const device float* w_ns [[buffer(3)]],
    const device float* gs_tanh [[buffer(4)]], const device float* gm_eff [[buffer(5)]],
    const device float4* stats [[buffer(6)]], device float* h_out [[buffer(7)]],
    constant LoopApplyParams& p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, E = $u;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base = ((ulong)m * HC + st) * D;
    const ulong s_col_base = (ulong)st * D;
    float dv[E];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const float d = delta[base + j * 256u + tid];
        dv[j] = d;
        if (p.delta_rms_match != 0u) sq = fma(d, d, sq);
    }
    const float4 stv = stats[(ulong)m * HC + st];
    const float inv_rms_s = 1.0f / stv.x;
    const float rms_a = stv.y;
    const float s_hat_scale = stv.z;
    float d_scale = 1.0f;
    if (p.delta_rms_match != 0u) {
        threadgroup float sm[8];
        const float wq = simd_sum(sq);
        if (lane == 0u) sm[sg] = wq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        d_scale = rms_a * rsqrt(tot * (1.0f / float(D)) + p.eps);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const uint col = j * 256u + tid;
        const ulong idx = base + col;
        const ulong widx = s_col_base + col;
        const float af = anchor[idx];
        const float ns = s_prev[idx] * inv_rms_s * (1.0f + w_ns[widx]);
        const float s_hat = ns * s_hat_scale;
        h_out[idx] = af + gs_tanh[widx] * (s_hat - af) + gm_eff[widx] * (dv[j] * d_scale);
    }
})K",
             name, s.D, s.HC, E);
}

std::string k_mixer_apply(const std::string& name, const LoopShape& s) {
    const uint32_t E = s.D / 256u;
    return F(R"K(// CrossPassMixer in-place residual update from L2-resident delta [M, HC, D] with optional delta_rms_match.
// Grid (HC, M, 1), 256 threads.
kernel void $(const device float* delta [[buffer(0)]], const device float* one_plus_dk_eff [[buffer(1)]],
    const device float* gamma_eff [[buffer(2)]], device float* h_cur [[buffer(3)]],
    constant LoopApplyParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, E = $u;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base = ((ulong)m * HC + st) * D;
    const ulong s_col_base = (ulong)st * D;
    float dv[E], xv[E];
    float sq_d = 0.0f, sq_x = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const uint col = j * 256u + tid;
        const float d = delta[base + col], x = h_cur[base + col];
        dv[j] = d; xv[j] = x;
        if (p.delta_rms_match != 0u) { sq_d = fma(d, d, sq_d); sq_x = fma(x, x, sq_x); }
    }
    float d_scale = 1.0f;
    if (p.delta_rms_match != 0u) {
        threadgroup float sm_d[8], sm_x[8];
        const float wd = simd_sum(sq_d), wx = simd_sum(sq_x);
        if (lane == 0u) { sm_d[sg] = wd; sm_x[sg] = wx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_d = (sm_d[0] + sm_d[1]) + (sm_d[2] + sm_d[3]) + (sm_d[4] + sm_d[5]) + (sm_d[6] + sm_d[7]);
        const float tot_x = (sm_x[0] + sm_x[1]) + (sm_x[2] + sm_x[3]) + (sm_x[4] + sm_x[5]) + (sm_x[6] + sm_x[7]);
        d_scale = sqrt(tot_x * (1.0f / float(D)) + p.eps) * rsqrt(tot_d * (1.0f / float(D)) + p.eps);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E; ++j) {
        const uint col = j * 256u + tid;
        const ulong widx = s_col_base + col;
        h_cur[base + col] = one_plus_dk_eff[widx] * xv[j] + gamma_eff[widx] * (dv[j] * d_scale);
    }
})K",
             name, s.D, s.HC, E);
}

std::string k_loop_cd(const std::string& name, const LoopShape& s) {
    const uint32_t E = s.D / 256u;
    const uint32_t S = s.HC * s.D;
    return F(R"K(// LoopCD-Hidden extrapolation: ext = s_final + omega * (s_final - s_ref), optionally RMS-matched to s_final.
// flags bit 0: rms_match, bit 1: global (Grid (1, M)) vs per_stream (Grid (HC, M)). 256 threads.
kernel void $(const device float* s_final [[buffer(0)]], const device float* s_ref [[buffer(1)]],
    device float* h_out [[buffer(2)]], constant LoopCdParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, S = $u, E = $u;
    const uint m = tgid.y;
    if (m >= p.M) return;
    const bool rms_match = (p.flags & 1u) != 0u;
    const bool global_mode = (p.flags & 2u) != 0u;
    if (!global_mode) {
        const uint st = tgid.x;
        if (st >= HC) return;
        const ulong base = ((ulong)m * HC + st) * D;
        float ev[E];
        float sq_e = 0.0f, sq_f = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < E; ++j) {
            const uint col = j * 256u + tid;
            const float sf = s_final[base + col], sr = s_ref[base + col];
            const float ex = fma(p.omega, sf - sr, sf);
            ev[j] = ex;
            if (rms_match) { sq_e = fma(ex, ex, sq_e); sq_f = fma(sf, sf, sq_f); }
        }
        float scale = 1.0f;
        if (rms_match) {
            threadgroup float sm_e[8], sm_f[8];
            const float we = simd_sum(sq_e), wf = simd_sum(sq_f);
            if (lane == 0u) { sm_e[sg] = we; sm_f[sg] = wf; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_e = (sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]) + (sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]);
            const float tot_f = (sm_f[0] + sm_f[1]) + (sm_f[2] + sm_f[3]) + (sm_f[4] + sm_f[5]) + (sm_f[6] + sm_f[7]);
            scale = sqrt(tot_f * (1.0f / float(D)) + p.eps) * rsqrt(tot_e * (1.0f / float(D)) + p.eps);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < E; ++j) h_out[base + j * 256u + tid] = ev[j] * scale;
    } else {
        const ulong base = (ulong)m * S;
        float sq_e = 0.0f, sq_f = 0.0f;
        for (uint col = tid; col < S; col += 256u) {
            const float sf = s_final[base + col], sr = s_ref[base + col];
            const float ex = fma(p.omega, sf - sr, sf);
            if (rms_match) { sq_e = fma(ex, ex, sq_e); sq_f = fma(sf, sf, sq_f); }
            else h_out[base + col] = ex;
        }
        if (rms_match) {
            threadgroup float sm_e[8], sm_f[8];
            const float we = simd_sum(sq_e), wf = simd_sum(sq_f);
            if (lane == 0u) { sm_e[sg] = we; sm_f[sg] = wf; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_e = (sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]) + (sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]);
            const float tot_f = (sm_f[0] + sm_f[1]) + (sm_f[2] + sm_f[3]) + (sm_f[4] + sm_f[5]) + (sm_f[6] + sm_f[7]);
            const float scale = sqrt(tot_f * (1.0f / float(S)) + p.eps) * rsqrt(tot_e * (1.0f / float(S)) + p.eps);
            for (uint col = tid; col < S; col += 256u) {
                const float sf = s_final[base + col], sr = s_ref[base + col];
                h_out[base + col] = fma(p.omega, sf - sr, sf) * scale;
            }
        }
    }
})K",
             name, s.D, s.HC, S, E);
}

}  // namespace

std::string loop_name(int role, const LoopShape& s) {
    switch (role) {
        case LOOP_ENTRY_PREP:    return F("q4_loop_entry_prep_d$_hc$", s.D, s.HC);
        case LOOP_MIXER_PREP:    return F("q4_loop_mixer_prep_d$_hc$", s.D, s.HC);
        case LOOP_PROJ_A:        return "q4_loop_proj_a";
        case LOOP_PROJ_A_REDUCE: return "q4_loop_proj_a_reduce";
        case LOOP_PROJ_B:        return "q4_loop_proj_b";
        case LOOP_ENTRY_APPLY:   return F("q4_loop_entry_apply_d$_hc$", s.D, s.HC);
        case LOOP_MIXER_APPLY:   return F("q4_loop_mixer_apply_d$_hc$", s.D, s.HC);
        case LOOP_CD:            return F("q4_loop_cd_d$_hc$", s.D, s.HC);
        default: break;
    }
    throw std::invalid_argument("kgen: unknown loop role");
}

bool loop_supported(const LoopShape& s, std::string* why_not) {
    const char* bad = nullptr;
    if (s.D == 0u || (s.D % 256u) != 0u) bad = "hidden_size must be a positive multiple of 256";
    else if (s.HC == 0u) bad = "hc_count must be positive";
    if (bad != nullptr && why_not != nullptr) *why_not = bad;
    return bad == nullptr;
}

Library loop_library(const LoopShape& s, std::string* why_not) {
    if (!loop_supported(s, why_not)) return {};
    Library out;
    std::vector<std::string> parts = {prelude(), loop_helpers()};
    for (int r = 0; r < LOOP_COUNT; ++r) {
        const std::string n = loop_name(r, s);
        std::string code;
        switch (r) {
            case LOOP_ENTRY_PREP:    code = k_entry_prep(n, s); break;
            case LOOP_MIXER_PREP:    code = k_mixer_prep(n, s); break;
            case LOOP_PROJ_A:        code = k_proj_a(n); break;
            case LOOP_PROJ_A_REDUCE: code = k_proj_a_reduce(n); break;
            case LOOP_PROJ_B:        code = k_proj_b(n); break;
            case LOOP_ENTRY_APPLY:   code = k_entry_apply(n, s); break;
            case LOOP_MIXER_APPLY:   code = k_mixer_apply(n, s); break;
            case LOOP_CD:            code = k_loop_cd(n, s); break;
            default: break;
        }
        parts.push_back(std::move(code));
        out.kernels.push_back(n);
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
