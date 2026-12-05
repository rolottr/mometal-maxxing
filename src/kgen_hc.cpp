// Hyper-connection kernel templates. See kgen_hc.hpp.
#include "kgen_hc.hpp"
#include "kgen_util.hpp"

#include <algorithm>

namespace kgen {
using namespace kgen::util;

namespace {

const char* role_tag(int role) {
    static const char* tags[HC_COUNT] = {"tile", "inject", "downv_c1", "downv_c2", "downv_c3", "downv_c4",
                                         "downv_f1", "downv_f2", "downv_f3", "downv_f4", "upv1", "upv2", "upv3", "upv4",
                                         "norm_c", "norm_f", "down_mm_s", "down_mm_l", "reduce", "up_mm_s", "up_mm_l", "norm_ci",
                                         "down_t", "up_t", "norm_m8", "norm_ci8", "down_c8", "down_f8", "up_m8"};
    return tags[role];
}

std::string helpers(bool aligned) {
    std::string s = R"K(#define HC_UNROLL _Pragma("clang loop unroll(full)")
inline uint hc_ld32u(const device uchar* p) { return as_type<uint>(uchar4(*(const device packed_uchar4*)p)); }
inline float hc_bf(const device uchar* p) { return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16); }
inline float4 hc_bf4(const device uchar* p) {
    const uint a = hc_ld32u(p), b = hc_ld32u(p + 4);
    return float4(as_type<float>(a << 16), as_type<float>(a & 0xFFFF0000u), as_type<float>(b << 16), as_type<float>(b & 0xFFFF0000u));
}
inline float4 hc_nib_lo(uint w) { return float4(uint4(w, w >> 4, w >> 8, w >> 12) & 15u); }
inline float4 hc_nib_hi(uint w) { return float4(uint4(w >> 16, w >> 20, w >> 24, w >> 28) & 15u); }
inline void hc_u8h(uint u, thread half4& lo, thread half4& hi) {
    const half2 h0 = as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1 = as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h2 = as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h3 = as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    lo = half4(h0.x, h1.x, h2.x, h3.x);
    hi = half4(h0.y, h1.y, h2.y, h3.y);
}
inline float hc_dot32h(uint4 q, const thread half4* xv) {
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    const uint ws[4] = {q.x, q.y, q.z, q.w};
    HC_UNROLL for (uint t = 0u; t < 4u; ++t) {
        half4 lo, hi;
        hc_u8h(ws[t], lo, hi);
        a0 = fma(lo, xv[2u * t], a0);
        a1 = fma(hi, xv[2u * t + 1u], a1);
    }
    const float4 s = float4(a0) + float4(a1);
    return (s.x + s.y) + (s.z + s.w);
}
inline float hc_dot16h(uint2 q, const thread half4* xv) {
    half4 q0, q1, q2, q3;
    hc_u8h(q.x, q0, q1);
    hc_u8h(q.y, q2, q3);
    const half4 a0 = fma(q0, xv[0], q2 * xv[2]);
    const half4 a1 = fma(q1, xv[1], q3 * xv[3]);
    const float4 s = float4(a0) + float4(a1);
    return (s.x + s.y) + (s.z + s.w);
}
)K";
    if (aligned)
        s += R"K(inline uint hc_w4(const device uchar* p) { return *(const device uint*)p; }
inline uint2 hc_w8(const device uchar* p) { return *(const device uint2*)p; }
inline uint2 hc_w8t(const device uchar* p) { return *(const device uint2*)p; }
inline uint4 hc_w16(const device uchar* p) { return *(const device uint4*)p; }
)K";
    else
        s += R"K(inline uint hc_w4(const device uchar* p) { return hc_ld32u(p); }
inline uint2 hc_w8(const device uchar* p) { return uint2(hc_ld32u(p), hc_ld32u(p + 4)); }
inline uint2 hc_w8_pre(const device uint2* q, uint o, bool w1, uint bs, uint cs) {
    const uint2 l0 = q[0];
    if (o == 0u) return l0;
    const uint2 l1 = q[1];
    const uint s0 = w1 ? l0.y : l0.x, s1 = w1 ? l1.x : l0.y, s2 = w1 ? l1.y : l1.x;
    if (bs == 0u) return uint2(s0, s1);
    return uint2((s0 >> bs) | (s1 << cs), (s1 >> bs) | (s2 << cs));
}
inline uint4 hc_w16(const device uchar* p) { return uint4(hc_ld32u(p), hc_ld32u(p + 4), hc_ld32u(p + 8), hc_ld32u(p + 12)); }
)K";
    return s;
}

std::string k_tile(const std::string& name, const HcShape& s) {
    return F(R"K(kernel void $(const device float4* E [[buffer(0)]], device float4* H [[buffer(1)]], constant uint& M [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    constexpr uint D4 = $u, HC = $u;
    const uint m = i / (HC * D4);
    if (m >= M) return;
    H[i] = E[m * D4 + i % D4];
})K",
             name, s.D / 4, s.HC);
}

std::string k_inject(const std::string& name, const HcShape& s) {
    return F(R"K(kernel void $(device float4* H [[buffer(0)]], const device float4* Y [[buffer(1)]], const device float* INJ [[buffer(2)]],
    constant uint& M [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    constexpr uint D4 = $u, HC = $u;
    const uint ms = i / D4, m = ms / HC;
    if (m >= M) return;
    H[i] = H[i] + Y[m * D4 + i % D4] * INJ[ms];
})K",
             name, s.D / 4, s.HC);
}

// Small path, down projection with the per-stream RMSNorm folded in. HC * SPS simdgroups; simdgroup sg reads stream
// sg / SPS, part sg % SPS of it. Loads H[m] and WN once per iteration into float4 registers, then streams W_down one
// row at a time (O(1) weight regs), unpacking each weight word once across all MR rows.
std::string k_downv(const std::string& name, const HcShape& s, const HcTune& t, uint32_t MR, bool combine) {
    const uint32_t N = s.R + (combine ? s.HC : 0u);
    const uint32_t span = s.D / t.down_sps;
    const uint32_t cpl = (MR == 1u && span % 1024u == 0u) ? 32u : 16u;
    std::string body;
    if (cpl == 32u) {
        body = R"K(        const uint k = s * D + part * SPAN + it * 1024u + lane * 32u;
        float4 x[8];
        float xs;
        {
            const device float4* hp = (const device float4*)(H + k);
            float4 s4 = float4(0.0f);
            float ss_loc = 0.0f;
            HC_UNROLL for (uint t = 0u; t < 8u; t++) {
                const float4 h = hp[t];
                ss_loc += dot(h, h);
                const float4 hw = h * hc_bf4(WN + 2u * k + t * 8u);
                x[t] = hw;
                s4 += hw;
            }
            ss[0] += ss_loc;
            xs = (s4.x + s4.y) + (s4.z + s4.w);
        }
        HC_UNROLL for (uint jj = 0u; jj < RB; jj++) {
            const uint row = j0 + jj;
            if (N % RB != 0u && row >= N) break;
            const uint4 q = hc_w16(W + (ulong)row * KB + k / 2u);
            const float sc = hc_bf(S + ((ulong)row * G + k / 64u) * 2u), bi = hc_bf(B + ((ulong)row * G + k / 64u) * 2u);
            const uint ws[4] = {q.x, q.y, q.z, q.w};
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            HC_UNROLL for (uint wi = 0u; wi < 4u; wi++) {
                half4 lo, hi;
                hc_u8h(ws[wi], lo, hi);
                a0 = fma(float4(lo), x[2u * wi], a0);
                a1 = fma(float4(hi), x[2u * wi + 1u], a1);
            }
            const float4 dp = a0 + a1;
            acc[jj][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs, acc[jj][0]));
        })K";
    } else if (MR == 1u) {
        body = R"K(        const uint k = s * D + part * SPAN + it * 512u + lane * 16u;
        float4 x[4];
        float xs;
        {
            const float4 w0 = hc_bf4(WN + 2u * k), w1 = hc_bf4(WN + 2u * k + 8u), w2 = hc_bf4(WN + 2u * k + 16u), w3 = hc_bf4(WN + 2u * k + 24u);
            const device float4* hp = (const device float4*)(H + k);
            const float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
            ss[0] += (dot(h0, h0) + dot(h1, h1)) + (dot(h2, h2) + dot(h3, h3));
            const float4 hw0 = h0 * w0, hw1 = h1 * w1, hw2 = h2 * w2, hw3 = h3 * w3;
            x[0] = hw0; x[1] = hw1; x[2] = hw2; x[3] = hw3;
            const float4 sm = (hw0 + hw1) + (hw2 + hw3);
            xs = (sm.x + sm.y) + (sm.z + sm.w);
        }
        HC_UNROLL for (uint jj = 0u; jj < RB; jj++) {
            const uint row = j0 + jj;
            if (N % RB != 0u && row >= N) break;
            const uint2 q = hc_w8(W + (ulong)row * KB + k / 2u);
            const float sc = hc_bf(S + ((ulong)row * G + k / 64u) * 2u), bi = hc_bf(B + ((ulong)row * G + k / 64u) * 2u);
            half4 q0, q1, q2, q3;
            hc_u8h(q.x, q0, q1); hc_u8h(q.y, q2, q3);
            const float4 a0 = fma(float4(q0), x[0], float4(q2) * x[2]);
            const float4 a1 = fma(float4(q1), x[1], float4(q3) * x[3]);
            const float4 dp = a0 + a1;
            acc[jj][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs, acc[jj][0]));
        })K";
    } else {
        body = R"K(        const uint k = s * D + part * SPAN + it * 512u + lane * 16u;
        float4 x[MR][4];
        float xs[MR];
        {
            const float4 w0 = hc_bf4(WN + 2u * k), w1 = hc_bf4(WN + 2u * k + 8u), w2 = hc_bf4(WN + 2u * k + 16u), w3 = hc_bf4(WN + 2u * k + 24u);
            HC_UNROLL for (uint m = 0u; m < MR; m++) {
                const device float4* hp = (const device float4*)(H + m * K + k);
                const float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
                ss[m] += (dot(h0, h0) + dot(h1, h1)) + (dot(h2, h2) + dot(h3, h3));
                const float4 hw0 = h0 * w0, hw1 = h1 * w1, hw2 = h2 * w2, hw3 = h3 * w3;
                x[m][0] = hw0; x[m][1] = hw1; x[m][2] = hw2; x[m][3] = hw3;
                const float4 sm = (hw0 + hw1) + (hw2 + hw3);
                xs[m] = (sm.x + sm.y) + (sm.z + sm.w);
            }
        }
        HC_UNROLL for (uint jj = 0u; jj < RB; jj++) {
            const uint row = j0 + jj;
            if (N % RB != 0u && row >= N) break;
            const uint2 q = hc_w8(W + (ulong)row * KB + k / 2u);
            const float sc = hc_bf(S + ((ulong)row * G + k / 64u) * 2u), bi = hc_bf(B + ((ulong)row * G + k / 64u) * 2u);
            half4 q0, q1, q2, q3;
            hc_u8h(q.x, q0, q1); hc_u8h(q.y, q2, q3);
            const float4 f0 = float4(q0), f1 = float4(q1), f2 = float4(q2), f3 = float4(q3);
            HC_UNROLL for (uint m = 0u; m < MR; m++) {
                const float4 a0 = fma(f0, x[m][0], f2 * x[m][2]);
                const float4 a1 = fma(f1, x[m][1], f3 * x[m][3]);
                const float4 dp = a0 + a1;
                acc[jj][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs[m], acc[jj][m]));
            }
        })K";
    }
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device float* H [[buffer(3)]], const device uchar* WN [[buffer(4)]], device float* A [[buffer(5)]],
    device float* RINV [[buffer(6)]], device float* INJ [[buffer(7)]], constant float& eps [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, N = $u, MR = $u, RB = $u, SPS = $u;
    constexpr uint K = HC * D, KB = K / 2u, G = K / 64u, SPAN = D / SPS, IT = SPAN / $u, NSG = HC * SPS;
    const uint s = sg / SPS, part = sg % SPS, j0 = tg * RB;
    float acc[RB][MR], ss[MR];
    HC_UNROLL for (uint m = 0u; m < MR; m++) {
        ss[m] = 0.0f;
        HC_UNROLL for (uint jj = 0u; jj < RB; jj++) acc[jj][m] = 0.0f;
    }
    for (uint it = 0u; it < IT; it++) {
$
    }
    threadgroup float P[NSG][RB][MR];
    threadgroup float SS[NSG][MR];
    HC_UNROLL for (uint m = 0u; m < MR; m++) {
        const float v = simd_sum(ss[m]);
        if (lane == 0u) SS[sg][m] = v;
        HC_UNROLL for (uint jj = 0u; jj < RB; jj++) {
            const float a = simd_sum(acc[jj][m]);
            if (lane == 0u) P[sg][jj][m] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RB * MR) {
        const uint jj = tid / MR, m = tid % MR, row = j0 + jj;
        if (row < N) {
            float tv = 0.0f;
            for (uint s2 = 0u; s2 < HC; s2++) {
                float sq = 0.0f, pv = 0.0f;
                for (uint p = 0u; p < SPS; p++) { sq += SS[s2 * SPS + p][m]; pv += P[s2 * SPS + p][jj][m]; }
                tv += rsqrt(sq / float(D) + eps) * pv;
            }
            if (row < R) A[m * R + row] = silu(tv / float(HC));
            $
        }
    }
    if (tg == 0u && tid < HC * MR) {
        const uint m = tid / HC, s2 = tid % HC;
        float sq = 0.0f;
        for (uint p = 0u; p < SPS; p++) sq += SS[s2 * SPS + p][m];
        RINV[m * HC + s2] = rsqrt(sq / float(D) + eps);
    }
})K",
             name, s.D, s.HC, s.R, N, MR, t.down_rb, t.down_sps, cpl * 32u, body,
             combine ? "else INJ[m * HC + row - R] = 2.0f * sigmoid(tv / float(HC));" : "");
}

// Small path, up projection and combine.
// At MR == 1 with R <= 512, uses 8 lanes per column (32 cols/lane = one 16-byte hc_w16 per stream), keeping A in
// registers with zero threadgroup memory and zero barriers. At MR >= 2, uses R/64 lanes per column with A cached in TG.
static bool upv1_gpr32(const HcShape& s, const HcTune& t) {
    if (s.R < 64u || s.R > 512u || s.R % 32u != 0u) return false;
    const uint32_t gpr = s.R / 32u;
    if (32u % gpr != 0u) return false;
    const uint32_t dps = 32u / gpr;
    return s.D % (t.up_nsg * dps) == 0u;
}

std::string k_upv(const std::string& name, const HcShape& s, const HcTune& t, uint32_t MR) {
    if (upv1_gpr32(s, t)) {
        if (MR == 1u) {
            return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device float* A [[buffer(3)]], const device float* H [[buffer(4)]], const device uchar* WN [[buffer(5)]],
    const device float* RINV [[buffer(6)]], device half* X [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, NSG = $u;
    constexpr uint GPR = R / 32u, G = R / 64u, DPS = 32u / GPR, KB = R / 2u;
    const uint q = lane % GPR, j = lane / GPR, d = (tg * NSG + sg) * DPS + j;
    float4 av[8];
    float4 a4 = float4(0.0f);
    const device float4* ap = (const device float4*)A + q * 8u;
    HC_UNROLL for (uint i = 0u; i < 8u; i++) { const float4 v = ap[i]; av[i] = v; a4 += v; }
    const float asum = (a4.x + a4.y) + (a4.z + a4.w);
    float u[HC];
    HC_UNROLL for (uint s = 0u; s < HC; s++) {
        const ulong row = (ulong)(s * D + d);
        const uint4 wa = hc_w16(W + row * KB + q * 16u);
        const float sc = hc_bf(S + (row * G + (q >> 1)) * 2u), bi = hc_bf(B + (row * G + (q >> 1)) * 2u);
        const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        HC_UNROLL for (uint wi = 0u; wi < 4u; wi++) {
            half4 lo, hi;
            hc_u8h(ws[wi], lo, hi);
            a0 = fma(float4(lo), av[2u * wi], a0);
            a1 = fma(float4(hi), av[2u * wi + 1u], a1);
        }
        const float4 dp = a0 + a1;
        u[s] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum);
    }
    HC_UNROLL for (uint s = 0u; s < HC; s++)
        HC_UNROLL for (uint off = 1u; off < GPR; off <<= 1u) u[s] += simd_shuffle_xor(u[s], off);
    if (q == 0u) {
        float acc = 0.0f;
        HC_UNROLL for (uint s = 0u; s < HC; s++) {
            const uint k = s * D + d;
            acc += sigmoid(u[s]) * ((H[k] * RINV[s]) * hc_bf(WN + 2u * k));
        }
        X[d] = half(acc / float(HC));
    }
})K",
                     name, s.D, s.HC, s.R, t.up_nsg);
        }
        if (MR <= 3u) {
        // Multi-row (MR = 2..3) zero-barrier GPR8: cache A[MR] in half4 registers, accumulate dot products in float4,
        // read and unpack W_up ONCE per stream across all MR rows, and combine all MR rows in parallel across q < MR.
        return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device float* A [[buffer(3)]], const device float* H [[buffer(4)]], const device uchar* WN [[buffer(5)]],
    const device float* RINV [[buffer(6)]], device half* X [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, MR = $u, NSG = $u;
    constexpr uint GPR = R / 32u, G = R / 64u, DPS = 32u / GPR, KB = R / 2u, K = HC * D, R4 = R / 4u;
    const uint q = lane % GPR, j = lane / GPR, d = (tg * NSG + sg) * DPS + j;
    half4 av[MR][8];
    float asum[MR];
    HC_UNROLL for (uint m = 0u; m < MR; m++) {
        const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
        float4 a4 = float4(0.0f);
        HC_UNROLL for (uint i = 0u; i < 8u; i++) { const float4 v = ap[i]; av[m][i] = half4(v); a4 += v; }
        asum[m] = (a4.x + a4.y) + (a4.z + a4.w);
    }
    float u[HC][MR];
    HC_UNROLL for (uint s = 0u; s < HC; s++) {
        const ulong row = (ulong)(s * D + d);
        const uint4 wa = hc_w16(W + row * KB + q * 16u);
        const float sc = hc_bf(S + (row * G + (q >> 1)) * 2u), bi = hc_bf(B + (row * G + (q >> 1)) * 2u);
        const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
        float4 a0[MR], a1[MR];
        HC_UNROLL for (uint m = 0u; m < MR; m++) { a0[m] = float4(0.0f); a1[m] = float4(0.0f); }
        HC_UNROLL for (uint wi = 0u; wi < 4u; wi++) {
            half4 lo, hi;
            hc_u8h(ws[wi], lo, hi);
            const float4 fl = float4(lo), fh = float4(hi);
            HC_UNROLL for (uint m = 0u; m < MR; m++) {
                a0[m] = fma(fl, float4(av[m][2u * wi]), a0[m]);
                a1[m] = fma(fh, float4(av[m][2u * wi + 1u]), a1[m]);
            }
        }
        HC_UNROLL for (uint m = 0u; m < MR; m++) {
            const float4 dp = a0[m] + a1[m];
            u[s][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[m]);
        }
    }
    HC_UNROLL for (uint s = 0u; s < HC; s++)
        HC_UNROLL for (uint m = 0u; m < MR; m++)
            HC_UNROLL for (uint off = 1u; off < GPR; off <<= 1u) u[s][m] += simd_shuffle_xor(u[s][m], off);
    if (MR <= GPR) {
        if (q < MR) {
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC; s++) {
                const uint k = s * D + d;
                acc += sigmoid(u[s][q]) * ((H[q * K + k] * RINV[q * HC + s]) * hc_bf(WN + 2u * k));
            }
            X[q * D + d] = half(acc / float(HC));
        }
    } else {
        HC_UNROLL for (uint m = 0u; m < MR; m++) {
            if (m % GPR != q) continue;
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC; s++) {
                const uint k = s * D + d;
                acc += sigmoid(u[s][m]) * ((H[m * K + k] * RINV[m * HC + s]) * hc_bf(WN + 2u * k));
            }
            X[m * D + d] = half(acc / float(HC));
        }
    }
})K",
                 name, s.D, s.HC, s.R, MR, t.up_nsg);
        }
        // MR == 4: stream A[m] from L1 cache to keep registers low, unpack W_up once across all MR rows.
        return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device float* A [[buffer(3)]], const device float* H [[buffer(4)]], const device uchar* WN [[buffer(5)]],
    const device float* RINV [[buffer(6)]], device half* X [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, MR = $u, NSG = $u;
    constexpr uint GPR = R / 32u, G = R / 64u, DPS = 32u / GPR, KB = R / 2u, K = HC * D, R4 = R / 4u;
    const uint q = lane % GPR, j = lane / GPR, d = (tg * NSG + sg) * DPS + j;
    float asum[MR];
    HC_UNROLL for (uint m = 0u; m < MR; m++) {
        const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
        float4 a4 = float4(0.0f);
        HC_UNROLL for (uint i = 0u; i < 8u; i++) a4 += ap[i];
        asum[m] = (a4.x + a4.y) + (a4.z + a4.w);
    }
    float u[HC][MR];
    HC_UNROLL for (uint s = 0u; s < HC; s++) {
        const ulong row = (ulong)(s * D + d);
        const uint4 wa = hc_w16(W + row * KB + q * 16u);
        const float sc = hc_bf(S + (row * G + (q >> 1)) * 2u), bi = hc_bf(B + (row * G + (q >> 1)) * 2u);
        const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
        float dp[MR];
        HC_UNROLL for (uint m = 0u; m < MR; m++) dp[m] = 0.0f;
        HC_UNROLL for (uint wi = 0u; wi < 4u; wi++) {
            half4 lo, hi;
            hc_u8h(ws[wi], lo, hi);
            const float4 fl = float4(lo), fh = float4(hi);
            HC_UNROLL for (uint m = 0u; m < MR; m++) {
                const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
                dp[m] += dot(fl, ap[2u * wi]) + dot(fh, ap[2u * wi + 1u]);
            }
        }
        HC_UNROLL for (uint m = 0u; m < MR; m++) u[s][m] = fma(sc, dp[m], bi * asum[m]);
    }
    HC_UNROLL for (uint s = 0u; s < HC; s++)
        HC_UNROLL for (uint m = 0u; m < MR; m++)
            HC_UNROLL for (uint off = 1u; off < GPR; off <<= 1u) u[s][m] += simd_shuffle_xor(u[s][m], off);
    if (MR <= GPR) {
        if (q < MR) {
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC; s++) {
                const uint k = s * D + d;
                acc += sigmoid(u[s][q]) * ((H[q * K + k] * RINV[q * HC + s]) * hc_bf(WN + 2u * k));
            }
            X[q * D + d] = half(acc / float(HC));
        }
    } else {
        HC_UNROLL for (uint m = 0u; m < MR; m++) {
            if (m % GPR != q) continue;
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC; s++) {
                const uint k = s * D + d;
                acc += sigmoid(u[s][m]) * ((H[m * K + k] * RINV[m * HC + s]) * hc_bf(WN + 2u * k));
            }
            X[m * D + d] = half(acc / float(HC));
        }
    }
})K",
                 name, s.D, s.HC, s.R, MR, t.up_nsg);
    }
    const uint32_t nsg_m = std::min(t.up_nsg, 8u);
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device float* A [[buffer(3)]], const device float* H [[buffer(4)]], const device uchar* WN [[buffer(5)]],
    const device float* RINV [[buffer(6)]], device half* X [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, MR = $u, NSG = $u;
    constexpr uint GPR = R / 64u, DPS = 32u / GPR, KB = R / 2u, K = HC * D, R4 = R / 4u;
    threadgroup float4 As[MR * R4];
    for (uint i = tid; i < MR * R4; i += NSG * 32u) As[i] = ((const device float4*)A)[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q = lane % GPR, j = lane / GPR, d = (tg * NSG + sg) * DPS + j;
    float asum[MR];
    HC_UNROLL for (uint m = 0u; m < MR; m++) {
        float4 a4 = float4(0.0f);
        HC_UNROLL for (uint i = 0u; i < 16u; i++) a4 += As[m * R4 + q * 16u + i];
        asum[m] = (a4.x + a4.y) + (a4.z + a4.w);
    }
    float u[HC][MR];
    HC_UNROLL for (uint s = 0u; s < HC; s++) {
        const ulong row = (ulong)(s * D + d);
        const device uchar* wp = W + row * KB + q * 32u;
        const uint4 wa = hc_w16(wp), wb = hc_w16(wp + 16u);
        const float sc = hc_bf(S + (row * GPR + q) * 2u), bi = hc_bf(B + (row * GPR + q) * 2u);
        const uint ws[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        float4 a0[MR], a1[MR];
        HC_UNROLL for (uint m = 0u; m < MR; m++) { a0[m] = float4(0.0f); a1[m] = float4(0.0f); }
        HC_UNROLL for (uint wi = 0u; wi < 8u; wi++) {
            half4 lo, hi;
            hc_u8h(ws[wi], lo, hi);
            const float4 fl = float4(lo), fh = float4(hi);
            HC_UNROLL for (uint m = 0u; m < MR; m++) {
                a0[m] = fma(fl, As[m * R4 + q * 16u + 2u * wi], a0[m]);
                a1[m] = fma(fh, As[m * R4 + q * 16u + 2u * wi + 1u], a1[m]);
            }
        }
        HC_UNROLL for (uint m = 0u; m < MR; m++) {
            const float4 dp = a0[m] + a1[m];
            u[s][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[m]);
        }
    }
    HC_UNROLL for (uint s = 0u; s < HC; s++)
        HC_UNROLL for (uint m = 0u; m < MR; m++)
            HC_UNROLL for (uint off = 1u; off < GPR; off <<= 1u) u[s][m] += simd_shuffle_xor(u[s][m], off);
    HC_UNROLL for (uint m = 0u; m < MR; m++) {
        if (m % GPR != q) continue;
        float acc = 0.0f;
        HC_UNROLL for (uint s = 0u; s < HC; s++) {
            const uint k = s * D + d;
            acc += sigmoid(u[s][m]) * ((H[m * K + k] * RINV[m * HC + s]) * hc_bf(WN + 2u * k));
        }
        X[m * D + d] = half(acc / float(HC));
    }
})K",
             name, s.D, s.HC, s.R, MR, nsg_m);
}

// Large path, RMSNorm per stream: one threadgroup of 256 threads per row.
// inj_in (combine only): first h += INJ * Y, the previous branch's inject (INJ, read before this kernel overwrites it),
// written back to H.
std::string k_norm(const std::string& name, const HcShape& s, bool combine, bool inj_in = false) {
    std::string inj_decl, inj_acc, inj_out;
    if (combine) {
        inj_decl = "    float ij[HC];\n    HC_UNROLL for (uint j = 0u; j < HC; j++) ij[j] = 0.0f;\n";
        inj_acc = R"K(        const float nsum = (n.x + n.y) + (n.z + n.w);
        HC_UNROLL for (uint j = 0u; j < HC; j++) {
            const ulong row = (ulong)(R + j);
            const uint w = uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)(W + row * KB + k / 2u))));
            const float sc = hc_bf(S + (row * G + k / 64u) * 2u), bi = hc_bf(B + (row * G + k / 64u) * 2u);
            ij[j] += sc * dot(hc_nib_lo(w), n) + bi * nsum;
        }
)K";
        inj_out = R"K(    threadgroup float red2[HC][NSG];
    HC_UNROLL for (uint j = 0u; j < HC; j++) {
        const float v = simd_sum(ij[j]);
        if (lane == 0u) red2[j][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < HC) {
        float v = 0.0f;
        for (uint g = 0u; g < NSG; g++) v += red2[t][g];
        INJ[m * HC + t] = 2.0f * sigmoid(v / float(HC));
    }
)K";
    }
    std::string load = "        v[i] = h4[i * 256u + t];\n";
    if (inj_in)
        load = R"K(        const uint kk = i * 1024u + t * 4u;
        v[i] = h4[i * 256u + t] + *(const device float4*)(Y + (ulong)m * D + (kk % D)) * ip[(i * 1024u) / D];
        h4[i * 256u + t] = v[i];
)K";
    return F(R"K(kernel void $($ float* H [[buffer(0)]], const device uchar* WN [[buffer(1)]],
    const device uchar* W [[buffer(2)]], const device uchar* S [[buffer(3)]], const device uchar* B [[buffer(4)]],
    device half* NO [[buffer(5)]], device float* RINV [[buffer(6)]], device float* INJ [[buffer(7)]], constant float& eps [[buffer(8)]],$
    uint m [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, K = HC * D, KB = K / 2u, G = K / 64u, NI = K / 1024u, NSG = 8u;
    $ float4* h4 = ($ float4*)(H + (ulong)m * K);
    float4 v[NI];
    float ss[HC];
    HC_UNROLL for (uint s = 0u; s < HC; s++) ss[s] = 0.0f;
$    HC_UNROLL for (uint i = 0u; i < NI; i++) {
$        ss[(i * 1024u) / D] += dot(v[i], v[i]);
    }
    threadgroup float red[HC][NSG];
    HC_UNROLL for (uint s = 0u; s < HC; s++) {
        const float x = simd_sum(ss[s]);
        if (lane == 0u) red[s][sg] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rinv[HC];
    HC_UNROLL for (uint s = 0u; s < HC; s++) {
        float x = 0.0f;
        for (uint g = 0u; g < NSG; g++) x += red[s][g];
        rinv[s] = rsqrt(x / float(D) + eps);
        if (t == s) RINV[m * HC + s] = rinv[s];
    }
$    HC_UNROLL for (uint i = 0u; i < NI; i++) {
        const uint k = i * 1024u + t * 4u;
        const float4 n = (v[i] * rinv[(i * 1024u) / D]) * hc_bf4(WN + 2u * k);
        *(device half4*)(NO + (ulong)m * K + k) = half4(n);
$    }
$})K",
             name, inj_in ? "device" : "const device", inj_in ? "\n    const device float* Y [[buffer(9)]]," : "", s.D, s.HC, s.R,
             inj_in ? "device" : "const device", inj_in ? "device" : "const device",
             inj_in ? "    float ip[HC];\n    HC_UNROLL for (uint s = 0u; s < HC; s++) ip[s] = INJ[m * HC + s];\n" : "", load,
             inj_decl, inj_acc, inj_out);
}

// Large path GEMM core: BM x BN tile of C = A B^T over K, A half [M, K] (row stride K), B the Q4 rows brow(r) of W.
// 128 threads as 2 x 2 simdgroups (BM >= 32) or 1 x 4 (BM = 16); K steps of BK = 64 (one quantization group per row;
// 128 and 256 measured slower: larger tiles lower occupancy), the next step's global loads issued before the current
// step's multiplies. With split, threadgroup z of n_tg.z covers K / n_tg.z columns. Leaves C in threadgroup float
// sC[BM * BN] for the epilogue.
std::string mm_core(uint32_t BM, uint32_t BN, uint32_t K, const std::string& brow, bool split) {
    constexpr uint32_t BK = 64u;
    const uint32_t SGM = BM >= 32u ? 2u : 1u, SGN = 4u / SGM;
    const uint32_t AP = BM * BK / 8u / 128u, BP = BN * BK / 8u / 128u, FM = BM / (8u * SGM), FN = BN / (8u * SGN);
    const std::string gload = F(R"K(
        HC_UNROLL for (uint p = 0u; p < AP; p++) {
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u, gm = m0 + r;
            if (gm < M) { const device half4* src = (const device half4*)(A + (ulong)gm * K + KX + cc); ra0[p] = src[0]; ra1[p] = src[1]; }
            else { ra0[p] = half4(0.0h); ra1[p] = half4(0.0h); }
        }
        HC_UNROLL for (uint p = 0u; p < BP; p++) {
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR;
            const ulong row = (ulong)($);
            rq[p] = hc_w4(W + row * KB + KX / 2u + w * 4u);
            rs[p] = hc_bf(S + (row * G + (KX + w * 8u) / 64u) * 2u);
            rb[p] = hc_bf(B + (row * G + (KX + w * 8u) / 64u) * 2u);
        })K",
                                brow);
    const std::string sstore = R"K(
        HC_UNROLL for (uint p = 0u; p < AP; p++) {
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u;
            *(threadgroup half4*)(sA + r * LDS + cc) = ra0[p];
            *(threadgroup half4*)(sA + r * LDS + cc + 4u) = ra1[p];
        }
        HC_UNROLL for (uint p = 0u; p < BP; p++) {
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR;
            *(threadgroup half4*)(sB + r * LDS + w * 8u) = half4(fma(hc_nib_lo(rq[p]), float4(rs[p]), float4(rb[p])));
            *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(hc_nib_hi(rq[p]), float4(rs[p]), float4(rb[p])));
        })K";
    auto with_k = [](std::string code, const char* kx) {
        for (size_t p = code.find("KX"); p != std::string::npos; p = code.find("KX", p)) code.replace(p, 2, kx);
        return code;
    };
    return F(R"K(    constexpr uint BM = $u, BN = $u, BK = $u, K = $u, KB = K / 2u, G = K / 64u, LDS = BK + 8u, CPR = BK / 8u;
    constexpr uint SGN = $u, AP = $u, BP = $u, FM = $u, FN = $u;
    constexpr uint SMEM_AB = (BM + BN) * LDS / 2u, SMEM_C = BM * BN, SMEM = SMEM_AB > SMEM_C ? SMEM_AB : SMEM_C;
    threadgroup float smem[SMEM];
    threadgroup half* sA = (threadgroup half*)smem;
    threadgroup half* sB = sA + BM * LDS;
    threadgroup float* sC = smem;
    const uint sm = (sg / SGN) * (FM * 8u), sn = (sg % SGN) * (FN * 8u);
    const uint kb = $, ke = $;
    simdgroup_float8x8 acc[FM][FN];
    HC_UNROLL for (uint i = 0u; i < FM; i++)
        HC_UNROLL for (uint j = 0u; j < FN; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    half4 ra0[AP], ra1[AP];
    uint rq[BP];
    float rs[BP], rb[BP];
    {$
$
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = kb; k0 < ke; k0 += BK) {
        const bool nxt = k0 + BK < ke;
        if (nxt) {$
        }
        HC_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[FM], b[FN];
            HC_UNROLL for (uint i = 0u; i < FM; i++) simdgroup_load(a[i], sA + (sm + 8u * i) * LDS + kk, LDS);
            HC_UNROLL for (uint j = 0u; j < FN; j++) simdgroup_load(b[j], sB + (sn + 8u * j) * LDS + kk, LDS, ulong2(0, 0), true);
            HC_UNROLL for (uint i = 0u; i < FM; i++)
                HC_UNROLL for (uint j = 0u; j < FN; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt) {$
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    HC_UNROLL for (uint i = 0u; i < FM; i++)
        HC_UNROLL for (uint j = 0u; j < FN; j++) simdgroup_store(acc[i][j], sC + (sm + 8u * i) * BN + sn + 8u * j, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
)K",
             BM, BN, BK, K, SGN, AP, BP, FM, FN, split ? "tgid.z * (K / n_tg.z)" : "0u", split ? "kb + K / n_tg.z" : "K",
             with_k(gload, "kb"), sstore, with_k(gload, "(k0 + BK)"), sstore);
}

// a = silu(n W_down[:R]^T / HC) as half; with n_tg.z > 1 splits, float partials P[z, m, :] for REDUCE instead.
std::string k_down_mm(const std::string& name, const HcShape& s, uint32_t BM, uint32_t BN) {
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* A [[buffer(3)]], device half* OUT [[buffer(4)]], constant uint& M [[buffer(5)]], device float* P [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HC = $u, R = $u;
    const uint n0 = tgid.x * $u, m0 = tgid.y * $u;
$    if (n_tg.z == 1u) {
        for (uint c = tid; c < BM * BN; c += 128u) {
            const uint gm = m0 + c / BN;
            if (gm < M) OUT[(ulong)gm * R + n0 + c % BN] = half(silu(sC[c] / float(HC)));
        }
    } else {
        for (uint c = tid; c < BM * BN; c += 128u) {
            const uint gm = m0 + c / BN;
            if (gm < M) P[((ulong)tgid.z * M + gm) * R + n0 + c % BN] = sC[c];
        }
    }
})K",
             name, s.HC, s.R, BN, BM, mm_core(BM, BN, s.HC * s.D, "n0 + r", true));
}

// a = silu(sum of the SK partials / HC) as half. 256 threads per 32 outputs: 8 lanes of partials per output, then
// their sum in a fixed order.
std::string k_reduce(const std::string& name, const HcShape& s) {
    return F(R"K(kernel void $(const device float* P [[buffer(0)]], device half* OUT [[buffer(1)]], constant uint2& msk [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HC = $u, R = $u;
    const uint n = msk.x * R, ol = tid & 31u, o = tg * 32u + ol, p = tid >> 5u;
    float v = 0.0f;
    if (o < n)
        for (uint z = p; z < msk.y; z += 8u) v += P[(ulong)z * n + o];
    threadgroup float red[8][32];
    red[p][ol] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p == 0u && o < n) {
        float t = 0.0f;
        for (uint q = 0u; q < 8u; q++) t += red[q][ol];
        OUT[o] = half(silu(t / float(HC)));
    }
})K",
             name, s.HC, s.R);
}

// Large-M GEMMs on 64 x 64 tiles (the layout of the 64-row MoE kernels): four simdgroups of 32 x 32, double-buffered
// 32-wide K steps with one barrier each, the next step's global loads issued before this step's multiplies; thread t
// loads row t / 2 of the A and B tiles, 16 K values per step. `brow` names the weight row of tile row lr. Leaves the
// tile in acc[4][4] (simdgroup sg: rows sg_m.., columns sg_n..).
std::string t64_core(const std::string& brow, uint32_t KA, bool aligned) {
    auto store = [](const char* b) {
        return F(R"K(        {
            const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi));
            threadgroup half4* d = (threadgroup half4*)(sB + ($ * 64u + lr) * 32u + lc);
            HC_UNROLL for (uint w = 0u; w < 2u; ++w) {
                const uint u = wq[w];
                const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x);
                d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
            threadgroup uint4* a4 = (threadgroup uint4*)(sA + ($ * 64u + lr) * 32u + lc);
            a4[0] = xa0;
            a4[1] = xa1;
        })K",
                 b, b);
    };
    auto compute = [](const char* b) {
        return F(R"K(        HC_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bm[4];
            HC_UNROLL for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bm[j], sB + ($ * 64u + sg_n + 8u * j) * 32u + kk, 32u, ulong2(0, 0), true);
            HC_UNROLL for (uint i = 0u; i < 4u; ++i)
                simdgroup_load(a[i], sA + ($ * 64u + sg_m + 8u * i) * 32u + kk, 32u);
            HC_UNROLL for (uint i = 0u; i < 4u; ++i)
                HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        })K",
                 b, b);
    };
    const std::string ld8_init = aligned
        ? "    const device uint2* wqb = (const device uint2*)wp;\n"
        : "    const ulong wpa = reinterpret_cast<ulong>(wp);\n"
          "    const device uint2* wqb = reinterpret_cast<const device uint2*>(wpa & ~7ul);\n"
          "    const uint wo = uint(wpa) & 7u, wbs = (wo & 3u) * 8u, wcs = 32u - wbs;\n"
          "    const bool ww1 = (wo & 4u) != 0u;\n";
    auto ld8_at = [&](const std::string& off_u2) {
        if (aligned) return F("wqb[$]", off_u2);
        return F("hc_w8_pre(wqb + ($), wo, ww1, wbs, wcs)", off_u2);
    };
    return F(R"K(    constexpr uint KA = $u;
    threadgroup half smem[4u * 64u * 32u];   // sA[2][64][32], sB[2][64][32]; the epilogue may reuse it as float[64][64]
    threadgroup half* sA = smem;
    threadgroup half* sB = smem + 2u * 64u * 32u;
    const uint lr = tid >> 1, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = m0 + lr < M;
    const device half* ap = A + (ulong)(aok ? m0 + lr : 0u) * KA + kb + lc;
    const ulong wrow = $;
    const device uchar* wp = W + wrow * (KA / 2u) + (kb + lc) / 2u;
    const device uchar* sp = S + wrow * (KA / 64u) * 2u;
    const device uchar* bp = B + wrow * (KA / 64u) * 2u;
$    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; i++)
        HC_UNROLL for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint2 wq = $;
    float sc = hc_bf(sp + (kb / 64u) * 2u), bi = hc_bf(bp + (kb / 64u) * 2u);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
$
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint span = ke - kb;
    for (uint k0 = 0u; k0 < span; k0 += 64u) {
        {
            const uint k1 = k0 + 32u;
            wq = $;
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        }
$
$
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < span;
        if (nxt) {
            wq = $;
            sc = hc_bf(sp + ((kb + k2) / 64u) * 2u);
            bi = hc_bf(bp + ((kb + k2) / 64u) * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
$
        if (nxt) {
$
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
)K",
             KA, brow, ld8_init, ld8_at("0u"), store("0u"), ld8_at("k1 >> 4"), compute("0u"), store("1u"),
             ld8_at("k2 >> 4"), compute("1u"), store("0u"));
}

// a = silu(n W_down[:R]^T / HC) as half on 64 x 64 tiles; with n_tg.z > 1 splits of K, float partials P[z, m, :] for
// REDUCE instead.
std::string k_down_t(const std::string& name, const HcShape& s, bool aligned) {
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* A [[buffer(3)]], device half* OUT [[buffer(4)]], constant uint& M [[buffer(5)]], device float* P [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HC = $u, R = $u;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u, kb = tgid.z * ($u / n_tg.z), ke = kb + $u / n_tg.z;
$    HC_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = m0 + sg_m + 8u * i + fm;
        if (r >= M) continue;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint col = n0 + sg_n + 8u * j + fn;
            const float v0 = acc[i][j].thread_elements()[0], v1 = acc[i][j].thread_elements()[1];
            if (n_tg.z == 1u) *(device half2*)(OUT + (ulong)r * R + col) = half2(half(silu(v0 / float(HC))), half(silu(v1 / float(HC))));
            else *(device float2*)(P + ((ulong)tgid.z * M + r) * R + col) = float2(v0, v1);
        }
    }
})K",
             name, s.HC, s.R, s.HC * s.D, s.HC * s.D, t64_core("n0 + lr", s.HC * s.D, aligned));
}

// x = mean over s of sigmoid(a W_up^T)[s] * h_s * rinv_s * w_s as half, on 64 rows x (HC streams x 64 / HC columns)
// tiles: the tile's weight rows are s * D + d0 + c for c < 64 / HC.
std::string k_up_t(const std::string& name, const HcShape& s, bool aligned) {
    const uint32_t BD = 64u / s.HC;
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* A [[buffer(3)]], const device float* H [[buffer(4)]], const device uchar* WN [[buffer(5)]],
    const device float* RINV [[buffer(6)]], device half* X [[buffer(7)]], constant uint& M [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, BD = $u, KH = HC * D;
    const uint d0 = tgid.x * BD, m0 = tgid.y * 64u, kb = 0u, ke = $u;
$    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sC = (threadgroup float*)smem;   // [64][64]: reuse smem after all reads of sA/sB finish
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[i][j], sC + (sg_m + 8u * i) * 64u + sg_n + 8u * j, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    HC_UNROLL for (uint i = 0u; i < 64u * BD / 128u; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (gm >= M) continue;
        float acc_x = 0.0f;
        HC_UNROLL for (uint s = 0u; s < HC; s++) {
            const uint k = s * D + d0 + dd;
            const float hn = (H[(ulong)gm * KH + k] * RINV[gm * HC + s]) * hc_bf(WN + 2u * k);
            acc_x += sigmoid(sC[r * 64u + s * BD + dd]) * hn;
        }
        X[(ulong)gm * D + d0 + dd] = half(acc_x / float(HC));
    }
})K",
             name, s.D, s.HC, BD, s.R, t64_core(F("(lr / $u) * D + d0 + lr % $u", BD, BD), s.R, aligned));
}

std::string k_up_mm(const std::string& name, const HcShape& s, uint32_t BM, uint32_t BD) {
    // The combine's normalized inputs h * rinv * w. Loading them before the GEMM measured slower (registers).
    const std::string hn = R"K(
    constexpr uint OPT = (BM * BD + 127u) / 128u;
    float hn[OPT][HC];
    HC_UNROLL for (uint i = 0u; i < OPT; i++) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        HC_UNROLL for (uint s = 0u; s < HC; s++) {
            const uint k = s * D + d0 + dd;
            hn[i][s] = (c < BM * BD && gm < M) ? (H[(ulong)gm * KH + k] * RINV[gm * HC + s]) * hc_bf(WN + 2u * k) : 0.0f;
        }
    }
)K";
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* A [[buffer(3)]], const device float* H [[buffer(4)]], const device uchar* WN [[buffer(5)]],
    const device float* RINV [[buffer(6)]], device half* X [[buffer(7)]], constant uint& M [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, BD = $u, KH = HC * D;
    const uint d0 = tgid.x * BD, m0 = tgid.y * $u;
$$    HC_UNROLL for (uint i = 0u; i < OPT; i++) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (c >= BM * BD || gm >= M) continue;
        float acc = 0.0f;
        HC_UNROLL for (uint s = 0u; s < HC; s++) acc += sigmoid(sC[r * BN + s * BD + dd]) * hn[i][s];
        X[(ulong)gm * D + d0 + dd] = half(acc / float(HC));
    }
})K",
             name, s.D, s.HC, BD, BM, mm_core(BM, s.HC * BD, s.R, "(r / BD) * D + d0 + r % BD", false), hn);
}

// Fast M = 5..8 path: one 256-thread TG per (row, stream) for RMSNorm (optional fused h += y * inject), writing
// half N [M, HC * D] (no scalar INJ dot product; DOWN_C8 computes A and INJ together in one register-MMA pass).
std::string k_norm_m8(const std::string& name, const HcShape& s, bool inj_in) {
    const std::string extra_args = inj_in ? ", const device float* Y [[buffer(4)]], const device float* INJ [[buffer(5)]]" : "";
    const std::string load_body = inj_in
        ? R"K(    const float ip = INJ[(ulong)m * HC + st];
    const device float4* y4 = (const device float4*)(Y + (ulong)m * D);
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        v[i] = h4[idx] + y4[idx] * ip;
        h4[idx] = v[i];
        ss += dot(v[i], v[i]);
    })K"
        : R"K(    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        v[i] = h4[idx];
        ss += dot(v[i], v[i]);
    })K";
    return F(R"K(kernel void $($ float* H [[buffer(0)]], const device uchar* WN [[buffer(1)]], device half* NO [[buffer(2)]],
    constant float& eps [[buffer(3)]]$,
    uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, NI = D / 1024u;
    const uint m = tg / HC, st = tg % HC;
    const ulong base = ((ulong)m * HC + st) * D;
    $ float4* h4 = ($ float4*)(H + base);
    float4 v[NI];
    float ss = 0.0f;
$
    threadgroup float red[8];
    const float ssg = simd_sum(ss);
    if (lane == 0u) red[sg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
    const float ri = rsqrt(tot / float(D) + eps);
    device half4* n4 = (device half4*)(NO + base);
    const device uchar* wns = WN + (ulong)st * D * 2u;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        n4[idx] = half4((v[i] * ri) * hc_bf4(wns + idx * 8u));
    }
})K",
             name, inj_in ? "device" : "const device", extra_args, s.D, s.HC,
             inj_in ? "device" : "const device", inj_in ? "device" : "const device", load_body);
}

// Fast M = 5..8 down projection: register-only simdgroup_half8x8 MMA, 8 output rows per TG, KS = 16 simdgroups (512
// threads) across K = HC * D with zero split-K and no REDUCE dispatch. Writes A half [M, R] and (combine) INJ f32 [M, HC].
std::string k_down_m8(const std::string& name, const HcShape& s, bool combine) {
    const uint32_t N = s.R + (combine ? s.HC : 0u);
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* NO [[buffer(3)]], device half* A [[buffer(4)]], device float* INJ [[buffer(5)]], constant uint& M [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, N = $u, K = HC * D, KW = K / 8u, KG = K / 64u, KS = 16u;
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = NO + (ulong)(m0ok ? fn : 0u) * K;
    const device half* xr1 = NO + (ulong)(m1ok ? (fn + 1u) : 0u) * K;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = sg; g < KG; g += KS) {
        const uint2 wq = hc_w8(W + ((ulong)n * KW + 8u * g + 2u * b) * 4u);
        const float sc = hc_bf(S + ((ulong)n * KG + g) * 2u);
        const float bi = hc_bf(B + ((ulong)n * KG + g) * 2u) - 1024.0f * sc;
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2); s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4); s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
            const uint wv = (i == 0u) ? wq.x : wq.y;
            HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                simdgroup_half8x8 Am;
                const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
            }
        }
        acc0 = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0));
        acc1 = fma(sc, C.thread_elements()[1], fma(bi, s1, acc1));
    }
    threadgroup float red[KS][65];
    red[sg][fm * 8u + fn] = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            HC_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k][r * 8u + m];
            if (gn < R) A[(ulong)m * R + gn] = half(silu(v / float(HC)));
            $
        }
    }
})K",
             name, s.D, s.HC, s.R, N,
             combine ? "else INJ[(ulong)m * HC + (gn - R)] = 2.0f * sigmoid(v / float(HC));" : "");
}

// Fast M = 5..8 up projection + combine: register-only simdgroup_half8x8 MMA over 8 columns x HC streams per TG,
// reading N directly (instead of re-reading H, WN, RINV). For R = 256 (KG = 4), KS = 4 gives a single unrolled K step.
std::string k_up_m8(const std::string& name, const HcShape& s) {
    const uint32_t ks = std::min<uint32_t>(s.R / 64u, 8u);
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* A [[buffer(3)]], const device half* NO [[buffer(4)]], device half* X [[buffer(5)]], constant uint& M [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, R = $u, K_H = HC * D, KW = R / 8u, KG = R / 64u, KS = $u;
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + (ulong)(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + (ulong)(m1ok ? (fn + 1u) : 0u) * R;
    float acc[HC][2];
    HC_UNROLL for (uint st = 0u; st < HC; ++st) { acc[st][0] = 0.0f; acc[st][1] = 0.0f; }
    for (uint g = sg; g < KG; g += KS) {
        uint2 wqs[HC];
        float scs[HC], bis[HC];
        HC_UNROLL for (uint st = 0u; st < HC; ++st) {
            const ulong row = (ulong)st * D + d0 + fm;
            wqs[st] = hc_w8(W + (row * KW + 8u * g + 2u * b) * 4u);
            scs[st] = hc_bf(S + (row * KG + g) * 2u);
            bis[st] = hc_bf(B + (row * KG + g) * 2u) - 1024.0f * scs[st];
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2); s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4); s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        HC_UNROLL for (uint st = 0u; st < HC; ++st) {
            const uint2 wq = wqs[st];
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 Am;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                }
            }
            acc[st][0] = fma(scs[st], C.thread_elements()[0], fma(bis[st], s0, acc[st][0]));
            acc[st][1] = fma(scs[st], C.thread_elements()[1], fma(bis[st], s1, acc[st][1]));
        }
    }
    threadgroup float red[KS][HC][65];
    HC_UNROLL for (uint st = 0u; st < HC; ++st) {
        red[sg][st][fm * 8u + fn] = acc[st][0];
        red[sg][st][fm * 8u + fn + 1u] = acc[st][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 64u; e += 32u * KS) {
        const uint m = e >> 3, r = e & 7u;
        if (m < M) {
            const uint d = d0 + r;
            float sum = 0.0f;
            HC_UNROLL for (uint st = 0u; st < HC; ++st) {
                float u = 0.0f;
                HC_UNROLL for (uint k = 0u; k < KS; ++k) u += red[k][st][r * 8u + m];
                sum += sigmoid(u) * float(NO[(ulong)m * K_H + (ulong)st * D + d]);
            }
            X[(ulong)m * D + d] = half(sum / float(HC));
        }
    }
})K",
             name, s.D, s.HC, s.R, ks);
}

}  // namespace

std::string hc_name(int role, const HcShape& s, bool aligned) {
    return F("hc_$_d$h$r$$", role_tag(role), s.D, s.HC, s.R, aligned ? "_a" : "_u");
}

bool hc_supported(const HcShape& s, const HcTune& t, std::string* why_not) {
    const char* bad = nullptr;
    auto bm_ok = [](uint32_t bm) { return bm == 16u || bm == 32u || bm == 64u; };
    auto bn_ok = [](uint32_t bn) { return bn == 32u || bn == 64u; };
    if (s.D == 0 || s.HC == 0 || s.R == 0) bad = "zero dimension";
    else if (s.D % 1024u != 0) bad = "D % 1024 != 0 (NORM: 256 threads x float4 per stream step)";
    else if (s.HC * t.down_sps > 32u) bad = "HC * down_sps > 32 (DOWNV threadgroup above 1024 threads)";
    else if (t.down_sps == 0 || s.D % (512u * t.down_sps) != 0) bad = "D % (512 * down_sps) != 0 (DOWNV: 16 columns per lane)";
    else if (t.down_rb == 0 || t.down_rb * HC_MAX_MR > s.HC * t.down_sps * 32u) bad = "down_rb * 4 above the DOWNV threadgroup";
    else if (s.R % 64u != 0 || 32u % (s.R / 64u) != 0) bad = "R must be 64, 128, ..., 2048 (UPV: one 64-group per lane)";
    else if (t.up_nsg == 0 || s.D % (t.up_nsg * (32u / (s.R / 64u))) != 0) bad = "D % (up_nsg * lanes per group row) != 0";
    else if (!bm_ok(t.mm_down_bm) || !bm_ok(t.mm_down_bm_s) || !bn_ok(t.mm_down_bn) || s.R % t.mm_down_bn != 0)
        bad = "DOWN_MM tile: BM 16, 32 or 64, BN 32 or 64 dividing R";
    else if (!bm_ok(t.mm_up_bm) || !bm_ok(t.mm_up_bm_s) || !bn_ok(s.HC * t.mm_up_bd) || !bn_ok(s.HC * t.mm_up_bd_s) ||
             s.D % t.mm_up_bd != 0 || s.D % t.mm_up_bd_s != 0)
        bad = "UP_MM tile: BM 16, 32 or 64, HC * bd 32 or 64, bd dividing D";
    else if (s.R % 64u != 0) bad = "R % 64 != 0 (UP_MM K steps)";
    else if (64u % s.HC != 0 || s.D % (64u / s.HC) != 0) bad = "HC must divide 64 and 64 / HC divide D (UP_T tiles)";
    if (bad == nullptr) return true;
    if (why_not != nullptr) *why_not = F("hc: $ (D=$ HC=$ R=$)", bad, s.D, s.HC, s.R);
    return false;
}

bool hc_mm_small(const HcTune& t, uint32_t M) { return M <= t.mm_small_max; }

uint32_t hc_split_k_t(const HcShape& s, uint32_t M) {
    const uint32_t tiles = (s.R / 64u) * ((M + 63u) / 64u), K = s.HC * s.D;
    uint32_t sk = 1;
    while (tiles * sk * 2u <= 640u && K % (sk * 2u * 64u) == 0u && K / (sk * 2u) >= 512u) sk *= 2u;
    return sk;
}

uint32_t hc_split_k(const HcShape& s, const HcTune& t, uint32_t M) {
    const bool small = hc_mm_small(t, M);
    const uint32_t bm = small ? t.mm_down_bm_s : t.mm_down_bm, bk = 64u, min_cols = 64u * t.mm_min_steps;
    const uint32_t tiles = (s.R / t.mm_down_bn) * ((M + bm - 1u) / bm), K = s.HC * s.D;
    uint32_t sk = 1;
    const uint32_t target = small ? t.mm_target_tgs_s : t.mm_target_tgs;
    while (tiles * sk * 2u <= target && K % (sk * 2u * bk) == 0u && K / (sk * 2u) >= min_cols) sk *= 2u;
    return sk;
}

HcGrid hc_grid(int role, const HcShape& s, const HcTune& t, uint32_t M) {
    HcGrid g;
    const uint32_t elems = M * s.HC * (s.D / 4u);
    switch (role) {
        case HC_TILE:
        case HC_INJECT: g.threads = 256; g.x = (elems + 255u) / 256u; break;
        case HC_DOWNV_C1: case HC_DOWNV_C2: case HC_DOWNV_C3: case HC_DOWNV_C4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + s.HC + t.down_rb - 1u) / t.down_rb; break;
        case HC_DOWNV_F1: case HC_DOWNV_F2: case HC_DOWNV_F3: case HC_DOWNV_F4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + t.down_rb - 1u) / t.down_rb; break;
        case HC_UPV1: case HC_UPV2: case HC_UPV3: case HC_UPV4:
            if (upv1_gpr32(s, t)) {
                g.threads = t.up_nsg * 32u;
                g.x = s.D / (t.up_nsg * (32u / (s.R / 32u)));
            } else {
                const uint32_t nsg_m = std::min(t.up_nsg, 8u);
                g.threads = nsg_m * 32u;
                g.x = s.D / (nsg_m * (32u / (s.R / 64u)));
            }
            break;
        case HC_NORM_C: case HC_NORM_F: case HC_NORM_CI: g.threads = 256; g.x = M; break;
        case HC_DOWN_T: g.threads = 128; g.x = s.R / 64u; g.y = (M + 63u) / 64u; g.z = hc_split_k_t(s, M); break;
        case HC_UP_T: g.threads = 128; g.x = s.D / (64u / s.HC); g.y = (M + 63u) / 64u; break;
        case HC_DOWN_MM_S: case HC_DOWN_MM_L: {
            const uint32_t bm = role == HC_DOWN_MM_S ? t.mm_down_bm_s : t.mm_down_bm;
            g.threads = 128; g.x = s.R / t.mm_down_bn; g.y = (M + bm - 1u) / bm; g.z = hc_split_k(s, t, M);
            break;
        }
        case HC_REDUCE: g.threads = 256; g.x = (M * s.R + 31u) / 32u; break;
        case HC_UP_MM_S: case HC_UP_MM_L: {
            const uint32_t bm = role == HC_UP_MM_S ? t.mm_up_bm_s : t.mm_up_bm;
            g.threads = 128; g.x = s.D / (role == HC_UP_MM_S ? t.mm_up_bd_s : t.mm_up_bd); g.y = (M + bm - 1u) / bm;
            break;
        }
        case HC_NORM_M8: case HC_NORM_CI8: g.threads = 256; g.x = M * s.HC; break;
        case HC_DOWN_C8: g.threads = 512; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWN_F8: g.threads = 512; g.x = (s.R + 7u) / 8u; break;
        case HC_UP_M8: g.threads = 32u * std::min<uint32_t>(s.R / 64u, 8u); g.x = s.D / 8u; break;
        default: break;
    }
    return g;
}

Library hc_library(const HcShape& s, bool aligned, const HcTune& t, std::string* why_not) {
    if (!hc_supported(s, t, why_not)) return {};
    Library out;
    std::vector<std::string> parts = {prelude(), helpers(aligned)};
    for (int role = 0; role < HC_COUNT; ++role) {
        const std::string name = hc_name(role, s, aligned);
        std::string code;
        if (role == HC_TILE) code = k_tile(name, s);
        else if (role == HC_INJECT) code = k_inject(name, s);
        else if (role >= HC_DOWNV_C1 && role <= HC_DOWNV_C4) code = k_downv(name, s, t, uint32_t(role - HC_DOWNV_C1 + 1), true);
        else if (role >= HC_DOWNV_F1 && role <= HC_DOWNV_F4) code = k_downv(name, s, t, uint32_t(role - HC_DOWNV_F1 + 1), false);
        else if (role >= HC_UPV1 && role <= HC_UPV4) code = k_upv(name, s, t, uint32_t(role - HC_UPV1 + 1));
        else if (role == HC_NORM_C) code = k_norm(name, s, true);
        else if (role == HC_NORM_F) code = k_norm(name, s, false);
        else if (role == HC_DOWN_MM_S) code = k_down_mm(name, s, t.mm_down_bm_s, t.mm_down_bn);
        else if (role == HC_DOWN_MM_L) code = k_down_mm(name, s, t.mm_down_bm, t.mm_down_bn);
        else if (role == HC_REDUCE) code = k_reduce(name, s);
        else if (role == HC_UP_MM_S) code = k_up_mm(name, s, t.mm_up_bm_s, t.mm_up_bd_s);
        else if (role == HC_UP_MM_L) code = k_up_mm(name, s, t.mm_up_bm, t.mm_up_bd);
        else if (role == HC_NORM_CI) code = k_norm(name, s, true, true);
        else if (role == HC_DOWN_T) code = k_down_t(name, s, aligned);
        else if (role == HC_UP_T) code = k_up_t(name, s, aligned);
        else if (role == HC_NORM_M8) code = k_norm_m8(name, s, false);
        else if (role == HC_NORM_CI8) code = k_norm_m8(name, s, true);
        else if (role == HC_DOWN_C8) code = k_down_m8(name, s, true);
        else if (role == HC_DOWN_F8) code = k_down_m8(name, s, false);
        else if (role == HC_UP_M8) code = k_up_m8(name, s);
        parts.push_back(code);
        out.kernels.push_back(name);
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
