// Kernel generator templates, sparse MoE block. See kgen_moe.hpp.
#include "kgen_moe.hpp"
#include "kgen_util.hpp"

#include <stdexcept>

namespace kgen {
using namespace kgen::util;

namespace {

const char* ld16(bool a16) { return a16 ? "moe_ld16a" : "moe_ld16u"; }
const char* al(bool a16) { return a16 ? "_a16" : "_u"; }

// q * scale + bias for the 32 4-bit values of one uint4, as half, in K order, into 8 threadgroup half4. One half fma per
// value: exact q, scale and bias (bf16 values in half's normal range, true for this model's scales and biases), one
// rounding.
std::string dequant32(const std::string& src, const std::string& dst) {
    return F(R"K(            const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi));
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                const uint u = $[w];
                const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                $[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x);
                $[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            })K",
             src, dst, dst);
}

// ---------------------------------------------------------------------------------------------------- router
std::string router1(const std::string& name, const MoeShape& s, bool a16) {
    check(s.D % 1024 == 0 && s.E % MOE_R1_ROWS == 0, "moe router1: D % 1024 == 0 and E % rows == 0");
    return F(R"K(kernel void $(const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    constant MoeRt& rt [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, RT = $u, MR = $u, KQ = D / 4u;
    const uint M = rt.M, e0 = tgid * RT;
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
        for (uint r = 0u; r < RT; ++r) wv[r] = $(WR + ((ulong)(e0 + r) * D + k) * 2u);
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
             name, s.D, s.E, MOE_R1_ROWS, MOE_DECODE_MAX_ROWS, U, U, U, U, ld16(a16), U, U, U, U);
}

std::string router_tiled(const std::string& name, const MoeShape& s, bool a16) {
    check(s.D % 32 == 0 && s.E % MOE_RT_BN == 0 && MOE_RT_BM == 32 && MOE_RT_BN == 64, "moe router tiled: E % 64 == 0");
    return F(R"K(kernel void $(const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    constant MoeRt& rt [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, BK = 32u;
    const uint M = rt.M, m0 = tgid.y * 32u, e0 = tgid.x * 64u;
    threadgroup float sA[32][BK];
    threadgroup float sB[64][BK];
    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    $
    for (uint i = 0u; i < 2u; ++i) {
        $
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint ar = tid >> 2, ac = (tid & 3u) * 8u;
    const bool aok = (m0 + ar) < M;
    const device half* xr = X + (ulong)(aok ? m0 + ar : 0u) * D + ac;
    const uint br = tid >> 1, bc = (tid & 1u) * 16u;
    const device uchar* wr = WR + ((ulong)(e0 + br) * D + bc) * 2u;
    for (uint k0 = 0u; k0 < D; k0 += BK) {
        const uint4 xu = aok ? *(const device uint4*)(xr + k0) : uint4(0u);
        *(threadgroup float4*)(&sA[ar][ac]) = float4(as_type<half4>(xu.xy));
        *(threadgroup float4*)(&sA[ar][ac + 4u]) = float4(as_type<half4>(xu.zw));
        const uint4 w0 = $(wr + k0 * 2u), w1 = $(wr + k0 * 2u + 16u);
        *(threadgroup float4*)(&sB[br][bc]) = moe_bf4(w0.xy);
        *(threadgroup float4*)(&sB[br][bc + 4u]) = moe_bf4(w0.zw);
        *(threadgroup float4*)(&sB[br][bc + 8u]) = moe_bf4(w1.xy);
        *(threadgroup float4*)(&sB[br][bc + 12u]) = moe_bf4(w1.zw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        $
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a[2], b[4];
            $
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], BK);
            $
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[sg_n + 8u * j][kk], BK, ulong2(0, 0), true);
            $
            for (uint i = 0u; i < 2u; ++i) {
                $
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    $
    for (uint i = 0u; i < 2u; ++i) {
        const uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < M) {
            $
            for (uint j = 0u; j < 4u; ++j)
                *(device float2*)(L + (ulong)gm * E + e0 + sg_n + 8u * j + fn) =
                    float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
        }
    }
})K",
             name, s.D, s.E, U, U, ld16(a16), ld16(a16), U, U, U, U, U, U, U);
}

// ---------------------------------------------------------------------------------------------------- top-k
std::string topk(const std::string& name, const MoeShape& s, bool a16) {
    check(s.E % 32 == 0 && s.K >= 1 && s.K <= 32 && s.K < s.E && s.D % 64 == 0, "moe topk: E % 32 == 0, 1 <= K <= 32, K < E");
    return F(R"K(kernel void $(const device float* L [[buffer(0)]], const device half* X [[buffer(1)]],
    const device uchar* SW [[buffer(2)]], const device uchar* SS [[buffer(3)]], const device uchar* SB [[buffer(4)]],
    device uint* IDX [[buffer(5)]], device float* WT [[buffer(6)]], device float* SG [[buffer(7)]], constant MoeRt& rt [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, K = $u, EPL = E / 32u, G = D / 64u;
    const uint m = tgid * $u + sg;
    if (m >= rt.M) return;
    float v[EPL];
    $
    for (uint j = 0u; j < EPL; ++j) v[j] = L[(ulong)m * E + j * 32u + lane];
    uint sel_i[K];
    float sel_v[K];
    $
    for (uint t = 0u; t < K; ++t) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        $
        for (uint j = 0u; j < EPL; ++j) if (v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel_i[t] = bi;
        sel_v[t] = bv;
        $
        for (uint j = 0u; j < EPL; ++j) if (bi == j * 32u + lane) v[j] = -INFINITY;
    }
    uint my_i = 0u;
    float my_v = 0.0f;
    $
    for (uint t = 0u; t < K; ++t) if (lane == t) { my_i = sel_i[t]; my_v = sel_v[t]; }
    uint rank = 0u;
    $
    for (uint t = 0u; t < K; ++t) rank += (sel_i[t] < my_i) ? 1u : 0u;
    const float ex = (lane < K) ? precise::exp(my_v - sel_v[0]) : 0.0f;
    const float tot = simd_sum(ex);
    if (lane < K) {
        IDX[(ulong)m * K + rank] = my_i;
        WT[(ulong)m * K + rank] = ex / tot;
    }
    float acc = 0.0f;
    for (uint g = lane; g < G; g += 32u) {
        const uint4 q0 = $(SW + g * 32u), q1 = $(SW + g * 32u + 16u);
        const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
        const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
        half4 xv[16];
        float xs = 0.0f;
        $
        for (uint j = 0u; j < 16u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
        acc += sc * (dot32(q0, xv) + dot32(q1, xv + 8)) + bi * xs;
    }
    const float z = simd_sum(acc);
    if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
})K",
             name, s.D, s.E, s.K, MOE_TOPK_ROWS, U, U, U, U, U, U, ld16(a16), ld16(a16), U);
}

// ---------------------------------------------------------------------------------------------------- bucket sort
// SMALL > 0: an expert's rows past its last full BM-row item go to a second list (ITEMS_S, count NIT[1]) when there are
// at most SMALL of them, else to one more BM-row item; the shared expert gets no items (the caller lists them).
std::string sort(const std::string& name, const MoeShape& s, uint32_t BM, uint32_t SMALL = 0) {
    const uint32_t TG = MOE_SORT_TG;
    check(s.E <= 256 && TG % s.E == 0 && TG > s.E && s.K % 4 == 0, "moe sort: E <= 256 divides 1024, K % 4 == 0");
    check(static_cast<uint64_t>(s.max_rows) * s.K + 4ull * TG + 4ull * s.E + 256 <= 30 * 1024, "moe sort: threadgroup memory (max_rows * K)");
    check(SMALL < BM, "moe sort: SMALL < BM");
    const bool sm = SMALL > 0;
    return F(R"K(kernel void $(const device uint* IDX [[buffer(0)]], device uint* SORTED [[buffer(1)]], device uint4* ITEMS [[buffer(2)]],
    device uint* NIT [[buffer(3)]], device uint* CNT [[buffer(4)]], constant MoeRt& rt [[buffer(5)]],$
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint E = $u, K = $u, TG = $u, Q = TG / E, MAXW = $u, BM = $u, NSG = TG / 32u;
    threadgroup uint s_idx[MAXW];     // 4 slots per word, one byte each
    threadgroup uint s_cq[Q][E];      // matches per expert in each quarter of the slots
    threadgroup uint s_t[NSG], s_c[NSG]$;
    threadgroup uint s_off[E];
    const uint M = rt.M, S = M * K, SW = S / 4u;
    for (uint i = tid; i < SW; i += TG) {
        const uint4 v = ((const device uint4*)IDX)[i];
        s_idx[i] = v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tid % E, q = tid / E;
    const uint qw = (SW + Q - 1u) / Q, lo = min(SW, q * qw), hi = min(SW, lo + qw);
    const uint pat = e * 0x01010101u;
    uint c = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        c += popcount(~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu));   // zero bytes = matching slots
    }
    s_cq[q][e] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0u, ch = 0u$;
    if (tid < E) {
        for (uint qq = 0u; qq < Q; ++qq) tot += s_cq[qq][tid];
    } else if (tid == E) {
        tot = $;   // the shared expert: every token$
    }
$    const uint pt = simd_prefix_exclusive_sum(tot), pc = simd_prefix_exclusive_sum(ch)$;
    if (lane == 31u) { s_t[sg] = pt + tot; s_c[sg] = pc + ch;$ }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint a = (lane < NSG) ? s_t[lane] : 0u, b = (lane < NSG) ? s_c[lane] : 0u;
        const uint ea = simd_prefix_exclusive_sum(a), eb = simd_prefix_exclusive_sum(b);
        if (lane < NSG) { s_t[lane] = ea; s_c[lane] = eb; }
$    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off = s_t[sg] + pt, ioff = s_c[sg] + pc;
    if (tid <= E) {
        CNT[tid] = tot;
        CNT[E + 1u + tid] = off;
        for (uint j = 0u; j < ch; ++j) ITEMS[ioff + j] = uint4(tid, off + j * BM, min(BM, tot - j * BM), 0u);
$        if (tid < E) s_off[tid] = off;
        else NIT[0] = ioff + ch;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = s_off[e];
    for (uint qq = 0u; qq < q; ++qq) pos += s_cq[qq][e];
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        uint z = ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu);
        while (z != 0u) {
            SORTED[pos++] = i * 4u + (ctz(z) >> 3);
            z &= z - 1u;
        }
    }
    for (uint i = tid; i < M; i += TG) SORTED[S + i] = S + i;
})K",
             name, sm ? " device uint4* ITEMS_S [[buffer(6)]]," : "", s.E, s.K, TG, s.max_rows * s.K / 4, BM, sm ? ", s_s[NSG]" : "",
             sm ? ", chs = 0u" : "", sm ? "0u" : "M", sm ? " (its items are the caller's)" : "",
             sm ? F(R"K(    if (tid <= E) {
        const uint r = tot % BM;
        ch = tot / BM + (r > $u ? 1u : 0u);
        chs = (r != 0u && r <= $u) ? 1u : 0u;
    }
)K", SMALL, SMALL)
                : "    if (tid <= E) ch = (tot + BM - 1u) / BM;\n",
             sm ? ", ps = simd_prefix_exclusive_sum(chs)" : "", sm ? " s_s[sg] = ps + chs;" : "",
             sm ? R"K(        const uint cs = (lane < NSG) ? s_s[lane] : 0u, ecs = simd_prefix_exclusive_sum(cs);
        if (lane < NSG) s_s[lane] = ecs;
)K" : "",
             sm ? R"K(        const uint ioffs = s_s[sg] + ps;
        if (chs != 0u) ITEMS_S[ioffs] = uint4(tid, off + (tot / BM) * BM, tot % BM, 0u);
        if (tid == E) NIT[1] = ioffs + chs;
)K" : "");
}

// ---------------------------------------------------------------------------------------------------- decode path
std::string expert_ptrs(const char* w, const char* sw, const std::string& e, const char* sh) {
    // W/S/B of expert e of a stacked tensor, or of the shared expert's tensor when sh
    return F("    const device uchar* W_$ = $ ? WS$ : W$ + (ulong)$ * EW;\n"
             "    const device uchar* S_$ = $ ? SS$ : S$ + (ulong)$ * ES;\n"
             "    const device uchar* B_$ = $ ? BS$ : B$ + (ulong)$ * ES;\n",
             w, sh, sw, w, e, w, sh, sw, w, e, w, sh, sw, w, e);
}

std::string gu1(const std::string& name, const MoeShape& s, bool a16) {
    const uint32_t R = MOE_GU1_R;
    check(s.D % 1024 == 0 && s.I % (4 * R) == 0, "moe gu1: D % 1024 == 0, I % (4 * rows) == 0");
    std::string body = F(R"K(kernel void $(const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* IDX [[buffer(13)]], device half* MID [[buffer(14)]],
    constant MoeRt& rt [[buffer(15)]], uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, KT = $u, R = $u, KW = D / 8u, G = D / 64u;
    constexpr ulong EW = (ulong)I * KW * 4u, ES = (ulong)I * G * 2u;
    const uint slot = tgid.y, S = rt.M * KT;
    const bool sh = slot >= S;
    const uint m = sh ? slot - S : slot / KT, e = sh ? 0u : IDX[slot];
)K",
                         name, s.D, s.I, s.K, R);
    body += expert_ptrs("G", "G", "e", "sh") + expert_ptrs("U", "U", "e", "sh");
    body += F(R"K(    const uint o0 = (tgid.x * 4u + sg) * R;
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
            const uint4 qg = $(W_G + (o * KW + wi) * 4u), qu = $(W_U + (o * KW + wi) * 4u);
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
              U, U, U, U, ld16(a16), ld16(a16), U);
    return body;
}

std::string dn1(const std::string& name, const MoeShape& s, bool a16) {
    const uint32_t R = MOE_DN1_R;
    check(s.I % 32 == 0 && s.I <= 1024 && 32 % (s.I / 32) == 0, "moe dn1: I in {32, 64, ..., 1024}");
    const uint32_t LPR = s.I / 32, RPP = 32 / LPR;
    check(R % RPP == 0 && s.D % (4 * R) == 0 && (s.K + 1) * s.I * 2 <= 24 * 1024, "moe dn1: rows per simdgroup, D, (K + 1) * I");
    std::string body = F(R"K(kernel void $(const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* IDX [[buffer(7)]], const device float* WT [[buffer(8)]],
    const device float* SGT [[buffer(9)]], device float* Y [[buffer(10)]], constant MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, KT = $u, R = $u, KW = I / 8u, G = I / 64u, LPR = $u, RPP = $u, NP = R / RPP;
    constexpr ulong EW = (ulong)D * KW * 4u, ES = (ulong)D * G * 2u;
    const uint m = tgid.y, S = rt.M * KT;
    threadgroup half smid[(KT + 1u) * I];
    for (uint i = tid; i < (KT + 1u) * (I / 8u); i += 128u) {
        const uint j = i / (I / 8u), c = i % (I / 8u);
        const uint slot = (j < KT) ? m * KT + j : S + m;
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + (ulong)slot * I + c * 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * 4u + sg) * R;
    float acc[NP];
    $
    for (uint p = 0u; p < NP; ++p) acc[p] = 0.0f;
    $
    for (uint j = 0u; j <= KT; ++j) {
        const bool sh = (j == KT);
        const uint e = sh ? 0u : IDX[(ulong)m * KT + j];
        const float wj = sh ? SGT[m] : WT[(ulong)m * KT + j];
)K",
                         name, s.D, s.I, s.K, R, LPR, RPP, U, U);
    body += expert_ptrs("D", "D", "e", "sh");
    body += F(R"K(        half4 xv[8];
        float xs = 0.0f;
        const threadgroup half4* xp = (const threadgroup half4*)(smid + j * I + hl * 32u);
        $
        for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
        $
        for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            const uint4 uq = $(W_D + (o * KW + hl * 4u) * 4u);
            const float sc = moe_bf(S_D + (o * G + (hl >> 1)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1)) * 2u);
            acc[p] = fma(wj, fma(sc, dot32(uq, xv), bi * xs), acc[p]);
        }
    }
    $
    for (uint p = 0u; p < NP; ++p) {
        float v = acc[p];
        for (ushort off = LPR / 2u; off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
        if (hl == 0u) Y[(ulong)m * D + ob + p * RPP + sub] = v;
    }
})K",
              U, U, ld16(a16), U);
    return body;
}

// ---------------------------------------------------------------------------------------------------- prefill path
std::string grouped(const std::string& name, const MoeShape& s, bool gu, bool a16) {
    const uint32_t NW = gu ? 2 : 1, BNW = gu ? MOE_GU_BN : MOE_DN_BN, KD = gu ? s.D : s.I, N = gu ? s.I : s.D;
    check(MOE_BM == 32 && NW * BNW == 128 && KD % 64 == 0 && N % BNW == 0, gu ? "moe gate/up tiled: I % 64 == 0" : "moe down tiled: D % 128 == 0");
    std::string o;
    if (gu) {
        o = F(R"K(kernel void $(const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant MoeRt& rt [[buffer(17)]],
)K",
              name);
    } else {
        o = F(R"K(kernel void $(const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant MoeRt& rt [[buffer(11)]],
)K",
              name);
    }
    o += F(R"K(    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint KD = $u, N = $u, E = $u, BM = 32u, BK = 32u, BNW = $u, KW = KD / 8u, G = KD / 64u;$
    constexpr ulong EW = (ulong)N * KW * 4u, ES = (ulong)N * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * BNW;
    const bool sh = e >= E;
)K",
           KD, N, s.E, BNW, gu ? F(" constexpr uint KT = $u;", s.K) : std::string());
    if (gu) {
        o += expert_ptrs("G", "G", "e", "sh") + expert_ptrs("U", "U", "e", "sh");
        o += R"K(    const bool is_u = tid >= BNW;
    const device uchar* W_ = is_u ? W_U : W_G;
    const device uchar* S_ = is_u ? S_U : S_G;
    const device uchar* B_ = is_u ? B_U : B_G;
)K";
    } else {
        o += expert_ptrs("D", "D", "e", "sh");
        o += "    const device uchar* W_ = W_D;\n    const device uchar* S_ = S_D;\n    const device uchar* B_ = B_D;\n";
    }
    o += R"K(    const ulong wrow = n0 + (tid % BNW);
    const device uchar* wp = W_ + wrow * (KW * 4u);
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
    const uint ar = tid >> 2, ac = (tid & 3u) * 8u;
    const bool aok = ar < cnt;
)K";
    if (gu) {
        o += R"K(    const uint S = rt.M * KT;
    uint arow = 0u;
    if (aok) { const uint sl = SORTED[p0 + ar]; arow = (sl < S) ? sl / KT : sl - S; }
    const device half* ap = X + (ulong)arow * KD + ac;
)K";
    } else {
        o += "    const device half* ap = MID + (ulong)(aok ? p0 + ar : p0) * KD + ac;\n";
    }
    auto store = [&]() {
        return F(R"K(        {
            threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]);
$
            *(threadgroup uint4*)(&sA[ar][ac]) = xa;
        })K",
                 dequant32("wq", "d"));
    };
    std::string bload;
    if (gu) {
        bload = R"K(            simdgroup_load(bm[0], &sB[sg * 16u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[1], &sB[sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[2], &sB[BNW + sg * 16u][kk], BK, ulong2(0, 0), true);
            simdgroup_load(bm[3], &sB[BNW + sg * 16u + 8u][kk], BK, ulong2(0, 0), true);)K";
    } else {
        bload = F(R"K(            $
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg * 32u + 8u * j][kk], BK, ulong2(0, 0), true);)K",
                  U);
    }
    const std::string ld16_init = a16
        ? "    const device uint4* wqb = (const device uint4*)wp;\n"
        : "    const ulong wpa = reinterpret_cast<ulong>(wp);\n"
          "    const device uint4* wqb = reinterpret_cast<const device uint4*>(wpa & ~15ul);\n"
          "    const uint wo = uint(wpa) & 15u, wbs = (wo & 3u) * 8u, wcs = 32u - wbs;\n"
          "    const bool ww2 = (wo & 8u) != 0u, ww1 = (wo & 4u) != 0u;\n";
    auto ld16_at = [&](const std::string& off_u4) {
        if (a16) return F("wqb[$]", off_u4);
        return F("moe_ld16_pre(wqb + ($), wo, ww2, ww1, wbs, wcs)", off_u4);
    };
    // Single-buffered tiles (10 KB TG memory -> up to 3 TGs/core instead of 1 TG/core with 20 KB double-buffered),
    // unrolled by 64 K-steps so scale/bias are loaded once per 64-group with hoisted alignment shifts.
    o += F(R"K($    threadgroup half sA[BM][BK];
    threadgroup half sB[128][BK];
    const uint nrb = (cnt + 7u) / 8u;   // 8-row blocks with rows; the rest are skipped (uniform branch)
    simdgroup_float8x8 acc[4][4];
    $
    for (uint i = 0u; i < 4u; ++i) {
        $
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint4 wq = $;
    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa = aok ? *(const device uint4*)ap : uint4(0u);
$
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        {
            const uint k1 = k0 + 32u;
            wq = $;
            xa = aok ? *(const device uint4*)(ap + k1) : uint4(0u);
        }
        $
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 bm[4];
$
            $
            for (uint rb = 0u; rb < 4u; ++rb) {
                if (rb < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb * 8u][kk], BK);
                    $
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
$
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            wq = $;
            sc = moe_bf(sp + (k2 / 64u) * 2u);
            bi = moe_bf(bp + (k2 / 64u) * 2u);
            xa = aok ? *(const device uint4*)(ap + k2) : uint4(0u);
        }
        $
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 bm[4];
$
            $
            for (uint rb = 0u; rb < 4u; ++rb) {
                if (rb < nrb) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, &sA[rb * 8u][kk], BK);
                    $
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                }
            }
        }
        if (nxt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
$
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    $
    for (uint rb = 0u; rb < 4u; ++rb) {
        const uint r = rb * 8u + fm;
        if (rb < nrb && r < cnt) {
)K",
           ld16_init, U, U, ld16_at("0u"), store(), ld16_at("k1 >> 5"), U, bload, U, U, store(),
           ld16_at("k2 >> 5"), U, bload, U, U, store(), U);
    if (gu) {
        o += F(R"K(            device half* yr = MID + (ulong)(p0 + r) * N;
            $
            for (uint c = 0u; c < 2u; ++c) {
                const uint col = n0 + sg * 16u + 8u * c + fn;
                const float g0 = acc[rb][c].thread_elements()[0], g1 = acc[rb][c].thread_elements()[1];
                const float u0 = acc[rb][2u + c].thread_elements()[0], u1 = acc[rb][2u + c].thread_elements()[1];
                *(device half2*)(yr + col) = half2(clamp_h(silu(g0) * u0), clamp_h(silu(g1) * u1));
            }
)K",
               U);
    } else {
        o += F(R"K(            device half* yr = SO + (ulong)SORTED[p0 + r] * N;
            $
            for (uint j = 0u; j < 4u; ++j)
                *(device half2*)(yr + n0 + sg * 32u + 8u * j + fn) =
                    half2(clamp_h(acc[rb][j].thread_elements()[0]), clamp_h(acc[rb][j].thread_elements()[1]));
)K",
               U);
    }
    o += "        }\n    }\n}";
    return o;
}

// Work items of up to MOE_BM64 rows: the dense tiled GEMM's layout (a 64 x 64 tile, four simdgroups of 32 x 32, one
// barrier per double-buffered 32-wide K step) with the A rows gathered through the sorted slot list. Each thread loads
// row tid / 2 of the A and B tiles, 16 K values of each step. gate/up: 32 gate columns and the 32 matching up columns
// per threadgroup (each simdgroup 16 + 16), SwiGLU in registers; down: 64 columns. A simdgroup multiplies only the
// 8-row blocks that hold rows of the item.
std::string tiled64(const std::string& name, const MoeShape& s, bool gu, bool a16) {
    const uint32_t KD = gu ? s.D : s.I, N = gu ? s.I : s.D, TN = gu ? 32u : 64u;
    check(MOE_BM64 == 64 && KD % 64 == 0 && N % TN == 0, gu ? "moe gate/up 64: D % 64 == 0, I % 32 == 0" : "moe down 64: I % 64 == 0, D % 64 == 0");
    std::string o;
    if (gu) {
        o = F(R"K(kernel void $(const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant MoeRt& rt [[buffer(17)]],
)K",
              name);
    } else {
        o = F(R"K(kernel void $(const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant MoeRt& rt [[buffer(11)]],
)K",
              name);
    }
    o += F(R"K(    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint KD = $u, N = $u, E = $u, BK = 32u, KW = KD / 8u, G = KD / 64u;$
    constexpr ulong EW = (ulong)N * KW * 4u, ES = (ulong)N * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
)K",
           KD, N, s.E, gu ? F(" constexpr uint KT = $u;", s.K) : std::string());
    if (gu) {
        o += expert_ptrs("G", "G", "e", "sh") + expert_ptrs("U", "U", "e", "sh");
        o += R"K(    const uint lr = tid >> 1, lc = (tid & 1u) * 16u;
    const bool is_u = lr >= 32u;
    const device uchar* W_ = is_u ? W_U : W_G;
    const device uchar* S_ = is_u ? S_U : S_G;
    const device uchar* B_ = is_u ? B_U : B_G;
    const ulong wrow = tgid.x * 32u + (lr & 31u);
    const bool aok = lr < cnt;
    const uint S = rt.M * KT;
    uint arow = 0u;   // the shared expert's rows are its slots S.. in order (SORTED is not read for them)
    if (aok) { const uint sl = sh ? p0 + lr : SORTED[p0 + lr]; arow = (sl < S) ? sl / KT : sl - S; }
    const device half* ap = X + (ulong)arow * KD + lc;
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 16u;
)K";
    } else {
        o += expert_ptrs("D", "D", "e", "sh");
        o += R"K(    const uint lr = tid >> 1, lc = (tid & 1u) * 16u;
    const device uchar* W_ = W_D;
    const device uchar* S_ = S_D;
    const device uchar* B_ = B_D;
    const ulong wrow = tgid.x * 64u + lr;
    const bool aok = lr < cnt;
    const device half* ap = MID + (ulong)(aok ? p0 + lr : p0) * KD + lc;
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
)K";
    }
    // B fragment j of a simdgroup: gate/up rows sg_n, sg_n + 8 (gate) and 32 + sg_n, 40 + sg_n (up); down sg_n + 8 j.
    const std::string brow = gu ? "sg_n + (j & 1u) * 8u + (j >> 1) * 32u" : "sg_n + 8u * j";
    auto store = [&](const char* b) {
        return F(R"K(        {
            const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi));
            threadgroup half4* d = (threadgroup half4*)(&sB[$][lr][lc]);
            $
            for (uint w = 0u; w < 2u; ++w) {
                const uint u = wq[w];
                const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x);
                d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
            threadgroup uint4* a4 = (threadgroup uint4*)(&sA[$][lr][lc]);
            a4[0] = xa0;
            a4[1] = xa1;
        })K",
                 b, U, b);
    };
    auto compute = [&](const char* b) {
        return F(R"K(        if (nrb == 4u) {
            $
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a[4], bm[4];
                $
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[$][$][kk], BK, ulong2(0, 0), true);
                $
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[$][sg_m + 8u * i][kk], BK);
                $
                for (uint i = 0u; i < 4u; ++i) {
                    $
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
                }
            }
        } else if (nrb != 0u) {
            $
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 bm[4];
                $
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[$][$][kk], BK, ulong2(0, 0), true);
                $
                for (uint i = 0u; i < 4u; ++i) {
                    if (i < nrb) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, &sA[$][sg_m + 8u * i][kk], BK);
                        $
                        for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a, bm[j], acc[i][j]);
                    }
                }
            }
        })K",
                 U, U, b, brow, U, b, U, U, U, U, b, brow, U, b, U);
    };
    const std::string ld8_init = a16
        ? "    const device uint2* wqb = (const device uint2*)wp;\n"
        : "    const ulong wpa = reinterpret_cast<ulong>(wp);\n"
          "    const device uint2* wqb = reinterpret_cast<const device uint2*>(wpa & ~7ul);\n"
          "    const uint wo = uint(wpa) & 7u, wbs = (wo & 3u) * 8u, wcs = 32u - wbs;\n"
          "    const bool ww1 = (wo & 4u) != 0u;\n";
    auto ld8_at = [&](const std::string& off_u2) {
        if (a16) return F("wqb[$]", off_u2);
        return F("moe_ld8_pre(wqb + ($), wo, ww1, wbs, wcs)", off_u2);
    };
    o += F(R"K(    const device uchar* wp = W_ + wrow * (KW * 4u) + lc / 2u;
    const device uchar* sp = S_ + wrow * (G * 2u);
    const device uchar* bp = B_ + wrow * (G * 2u);
$    const uint nrb = (cnt > sg_m) ? min(4u, (cnt - sg_m + 7u) / 8u) : 0u;   // 8-row blocks of this simdgroup that hold rows
    threadgroup half sA[2][64][BK];
    threadgroup half sB[2][64][BK];
    simdgroup_float8x8 acc[4][4];
    $
    for (uint i = 0u; i < 4u; ++i) {
        $
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint2 wq = $;
    float sc = moe_bf(sp), bi = moe_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
$
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        {
            const uint k1 = k0 + 32u;
            wq = $;
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        }
$
$
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < KD;
        if (nxt) {
            wq = $;
            sc = moe_bf(sp + (k2 / 64u) * 2u);
            bi = moe_bf(bp + (k2 / 64u) * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
$
        if (nxt) {
$
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    $
    for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg_m + 8u * i + fm;
        if (i < nrb && r < cnt) {
)K",
           ld8_init, U, U, ld8_at("0u"), store("0"), ld8_at("k1 >> 4"), compute("0"), store("1"),
           ld8_at("k2 >> 4"), compute("1"), store("0"), U);
    if (gu) {
        o += F(R"K(            device half* yr = MID + (ulong)(p0 + r) * N;
            $
            for (uint c = 0u; c < 2u; ++c) {
                const uint col = tgid.x * 32u + sg_n + 8u * c + fn;
                const float g0 = acc[i][c].thread_elements()[0], g1 = acc[i][c].thread_elements()[1];
                const float u0 = acc[i][2u + c].thread_elements()[0], u1 = acc[i][2u + c].thread_elements()[1];
                *(device half2*)(yr + col) = half2(clamp_h(silu(g0) * u0), clamp_h(silu(g1) * u1));
            }
)K",
               U);
    } else {
        o += F(R"K(            device half* yr = SO + (ulong)(sh ? p0 + r : SORTED[p0 + r]) * N + tgid.x * 64u + sg_n;
            $
            for (uint j = 0u; j < 4u; ++j)
                *(device half2*)(yr + 8u * j + fn) =
                    half2(clamp_h(acc[i][j].thread_elements()[0]), clamp_h(acc[i][j].thread_elements()[1]));
)K",
               U);
    }
    o += "        }\n    }\n}";
    return o;
}

// ---------------------------------------------------------------------------------------------------- grouped GEMV path
// Work items of up to MOE_BMV rows of one expert; each simdgroup reads its weight rows once and applies them to every
// row of the item (float accumulation, as the decode GEMVs).
std::string guv(const std::string& name, const MoeShape& s, bool a16) {
    const uint32_t R = MOE_GUV_R, MR = MOE_BMV;
    check(s.D % 1024 == 0 && s.I % (4 * R) == 0, "moe guv: D % 1024 == 0, I % (4 * rows) == 0");
    std::string body = F(R"K(kernel void $(const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant MoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, E = $u, KT = $u, R = $u, MR = $u, KW = D / 8u, G = D / 64u;
    constexpr ulong EW = (ulong)I * KW * 4u, ES = (ulong)I * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, S = rt.M * KT;
    const bool sh = e >= E;
)K",
                         name, s.D, s.I, s.E, s.K, R, MR);
    body += expert_ptrs("G", "G", "e", "sh") + expert_ptrs("U", "U", "e", "sh");
    body += F(R"K(    const device half* xr[MR];
    $
    for (uint m = 0u; m < MR; ++m) {
        uint tok = 0u;
        if (m < cnt) { const uint sl = SORTED[p0 + m]; tok = (sl < S) ? sl / KT : sl - S; }
        xr[m] = X + (ulong)tok * D;
    }
    const uint o0 = (tgid.x * 4u + sg) * R;
    float ag[R][MR], au[R][MR];
    $
    for (uint r = 0u; r < R; ++r) {
        $
        for (uint m = 0u; m < MR; ++m) { ag[r][m] = 0.0f; au[r][m] = 0.0f; }
    }
    $
    for (uint it = 0u; it < KW / 128u; ++it) {
        const uint wi = it * 128u + lane * 4u, g = wi >> 3;
        uint4 qg[R], qu[R];
        float scg[R], big[R], scu[R], biu[R];
        $
        for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            qg[r] = $(W_G + (o * KW + wi) * 4u);
            qu[r] = $(W_U + (o * KW + wi) * 4u);
            scg[r] = moe_bf(S_G + (o * G + g) * 2u); big[r] = moe_bf(B_G + (o * G + g) * 2u);
            scu[r] = moe_bf(S_U + (o * G + g) * 2u); biu[r] = moe_bf(B_U + (o * G + g) * 2u);
        }
        $
        for (uint m = 0u; m < MR; ++m) {
            if (m < cnt) {
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(xr[m] + wi * 8u);
                $
                for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                $
                for (uint r = 0u; r < R; ++r) {
                    ag[r][m] = fma(scg[r], dot32(qg[r], xv), fma(big[r], xs, ag[r][m]));
                    au[r][m] = fma(scu[r], dot32(qu[r], xv), fma(biu[r], xs, au[r][m]));
                }
            }
        }
    }
    $
    for (uint m = 0u; m < MR; ++m) {
        if (m < cnt) {
            $
            for (uint r = 0u; r < R; ++r) {
                const float gv = simd_sum(ag[r][m]), uv = simd_sum(au[r][m]);
                if (lane == 0u) MID[(ulong)(p0 + m) * I + o0 + r] = clamp_h(silu(gv) * uv);
            }
        }
    }
})K",
              U, U, U, U, U, ld16(a16), ld16(a16), U, U, U, U, U);
    return body;
}

std::string dnv(const std::string& name, const MoeShape& s, bool a16) {
    const uint32_t R = MOE_DNV_R, MR = MOE_BMV;
    check(s.I % 32 == 0 && s.I <= 1024 && 32 % (s.I / 32) == 0, "moe dnv: I in {32, 64, ..., 1024}");
    const uint32_t LPR = s.I / 32, RPP = 32 / LPR;
    check(R % RPP == 0 && s.D % (4 * R) == 0 && MR * s.I * 2 <= 16 * 1024, "moe dnv: rows per simdgroup, D, 8 * I");
    std::string body = F(R"K(kernel void $(const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, E = $u, R = $u, MR = $u, KW = I / 8u, G = I / 64u, LPR = $u, RPP = $u, NP = R / RPP;
    constexpr ulong EW = (ulong)D * KW * 4u, ES = (ulong)D * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
)K",
                         name, s.D, s.I, s.E, R, MR, LPR, RPP);
    body += expert_ptrs("D", "D", "e", "sh");
    body += F(R"K(    threadgroup half smid[MR * I];
    for (uint i = tid; i < cnt * (I / 8u); i += 128u)
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + (ulong)p0 * I + i * 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * 4u + sg) * R;
    float acc[NP][MR];
    $
    for (uint p = 0u; p < NP; ++p) {
        const ulong o = ob + p * RPP + sub;
        const uint4 uq = $(W_D + (o * KW + hl * 4u) * 4u);
        const float sc = moe_bf(S_D + (o * G + (hl >> 1)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1)) * 2u);
        $
        for (uint m = 0u; m < MR; ++m) {
            acc[p][m] = 0.0f;
            if (m < cnt) {
                half4 xv[8];
                float xs = 0.0f;
                const threadgroup half4* xp = (const threadgroup half4*)(smid + m * I + hl * 32u);
                $
                for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
                acc[p][m] = fma(sc, dot32(uq, xv), bi * xs);
            }
        }
    }
    $
    for (uint m = 0u; m < MR; ++m) {
        if (m < cnt) {
            device half* yr = SO + (ulong)SORTED[p0 + m] * D;
            $
            for (uint p = 0u; p < NP; ++p) {
                float v = acc[p][m];
                for (ushort off = LPR / 2u; off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
                if (hl == 0u) yr[ob + p * RPP + sub] = clamp_h(v);
            }
        }
    }
})K",
              U, ld16(a16), U, U, U, U);
    return body;
}

std::string reduce(const std::string& name, const MoeShape& s) {
    check(s.D % 4 == 0, "moe reduce: D % 4 == 0");
    return F(R"K(kernel void $(const device half4* SO [[buffer(0)]], const device float* WT [[buffer(1)]], const device float* SGT [[buffer(2)]],
    device float4* Y [[buffer(3)]], constant MoeRt& rt [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constexpr uint D4 = $u, KT = $u;
    const uint i = gid.x, m = gid.y;
    if (i >= D4 || m >= rt.M) return;
    float4 acc = float4(0.0f);
    $
    for (uint k = 0u; k < KT; ++k) acc = fma(float4(WT[(ulong)m * KT + k]), float4(SO[((ulong)m * KT + k) * D4 + i]), acc);
    acc = fma(float4(SGT[m]), float4(SO[((ulong)rt.M * KT + m) * D4 + i]), acc);
    Y[(ulong)m * D4 + i] = acc;
})K",
             name, s.D / 4, s.K, U);
}

}  // namespace

uint32_t moe_max_items(const MoeShape& s, uint32_t M, uint32_t BM) {
    const uint64_t slots = static_cast<uint64_t>(M) * s.K;
    const uint64_t used = slots < s.E ? slots : s.E;
    return static_cast<uint32_t>(slots / BM + used + (M + BM - 1) / BM);
}

std::string moe_helpers() {
    return R"K(struct MoeRt { uint M; };
inline uint4 moe_ld16a(const device uchar* p) { return *(const device uint4*)p; }
inline uint4 moe_ld16u(const device uchar* p) {
    return uint4(as_type<uint>(uchar4(*(const device packed_uchar4*)p)), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4))),
                 as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8))), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12))));
}
inline uint4 moe_ld16_pre(const device uint4* q, uint o, bool w2, bool w1, uint bs, uint cs) {
    const uint4 l0 = q[0];
    if (o == 0u) return l0;
    const uint4 l1 = q[1];
    const uint t0 = w2 ? l0.z : l0.x, t1 = w2 ? l0.w : l0.y, t2 = w2 ? l1.x : l0.z, t3 = w2 ? l1.y : l0.w, t4 = w2 ? l1.z : l1.x,
               t5 = w2 ? l1.w : l1.y;
    const uint s0 = w1 ? t1 : t0, s1 = w1 ? t2 : t1, s2 = w1 ? t3 : t2, s3 = w1 ? t4 : t3, s4 = w1 ? t5 : t4;
    if (bs == 0u) return uint4(s0, s1, s2, s3);
    return uint4((s0 >> bs) | (s1 << cs), (s1 >> bs) | (s2 << cs), (s2 >> bs) | (s3 << cs), (s3 >> bs) | (s4 << cs));
}
inline uint2 moe_ld8a(const device uchar* p) { return *(const device uint2*)p; }
inline uint2 moe_ld8_pre(const device uint2* q, uint o, bool w1, uint bs, uint cs) {
    const uint2 l0 = q[0];
    if (o == 0u) return l0;
    const uint2 l1 = q[1];
    const uint s0 = w1 ? l0.y : l0.x, s1 = w1 ? l1.x : l0.y, s2 = w1 ? l1.y : l1.x;
    if (bs == 0u) return uint2(s0, s1);
    return uint2((s0 >> bs) | (s1 << cs), (s1 >> bs) | (s2 << cs));
}
// 8 bytes at any address: the two aligned 8-byte blocks that hold them, shifted by the address's offset in the first.
inline uint2 moe_ld8s(const device uchar* p) {
    const ulong a = reinterpret_cast<ulong>(p);
    const device uint2* q = reinterpret_cast<const device uint2*>(a & ~7ul);
    const uint o = uint(a) & 7u;
    const uint2 l0 = q[0];
    if (o == 0u) return l0;
    const uint2 l1 = q[1];
    const bool w1 = (o & 4u) != 0u;
    const uint s0 = w1 ? l0.y : l0.x, s1 = w1 ? l1.x : l0.y, s2 = w1 ? l1.y : l1.x;
    const uint bs = (o & 3u) * 8u;
    if (bs == 0u) return uint2(s0, s1);
    const uint cs = 32u - bs;
    return uint2((s0 >> bs) | (s1 << cs), (s1 >> bs) | (s2 << cs));
}
inline float moe_bf(const device uchar* p) { return bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))); }
inline float4 moe_bf4(uint2 w) {
    return float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xFFFF0000u), as_type<float>(w.y << 16), as_type<float>(w.y & 0xFFFF0000u));
}
// 8 bf16 weights (one uint4) times 8 halfs, in float.
inline float moe_dot8bf(uint4 w, uint4 xu) {
    const float4 p = fma(moe_bf4(w.xy), float4(as_type<half4>(xu.xy)), moe_bf4(w.zw) * float4(as_type<half4>(xu.zw)));
    return (p.x + p.y) + (p.z + p.w);
}
)K";
}

std::string moe_name(int role, const MoeShape& s) {
    static const char* tag[MOE_COUNT] = {"r1", "r1", "rt", "rt", "topk", "topk", "sort", "gu1", "gu1", "dn1", "dn1",
                                         "gut", "gut", "dnt", "dnt", "red", "sort8", "guv", "guv", "dnv", "dnv",
                                         "sort64", "gut64", "gut64", "dnt64", "dnt64"};
    static const int layout[MOE_COUNT] = {1, 0, 1, 0, 1, 0, -1, 1, 0, 1, 0, 1, 0, 1, 0, -1, -1, 1, 0, 1, 0,
                                          -1, 1, 0, 1, 0};   // 1 A16, 0 U, -1 none
    return F("moe_$_d$_e$_k$_i$$", tag[role], s.D, s.E, s.K, s.I, layout[role] < 0 ? "" : al(layout[role] == 1));
}

bool moe_supported(const MoeShape& s, std::string* why_not) {
    try {
        (void)moe_library(s);
        return true;
    } catch (const std::invalid_argument& e) {
        if (why_not != nullptr) *why_not = e.what();
        return false;
    }
}

Library moe_library(const MoeShape& s) {
    check(s.SI == s.I, "moe: shared expert intermediate size must equal the routed one");
    check(s.max_rows >= MOE_DECODE_MAX_ROWS, "moe: max_rows >= 8");
    Library out;
    std::vector<std::string> parts = {prelude(), gemv_helpers(), moe_helpers()};
    auto add = [&](int role, std::string code) {
        if (static_cast<int>(out.kernels.size()) != role) throw std::logic_error("kgen moe: role order");
        out.kernels.push_back(moe_name(role, s));
        parts.push_back(std::move(code));
    };
    for (bool a : {true, false}) add(a ? MOE_ROUTER1_A16 : MOE_ROUTER1_U, router1(moe_name(a ? MOE_ROUTER1_A16 : MOE_ROUTER1_U, s), s, a));
    for (bool a : {true, false}) add(a ? MOE_ROUTERT_A16 : MOE_ROUTERT_U, router_tiled(moe_name(a ? MOE_ROUTERT_A16 : MOE_ROUTERT_U, s), s, a));
    for (bool a : {true, false}) add(a ? MOE_TOPK_A16 : MOE_TOPK_U, topk(moe_name(a ? MOE_TOPK_A16 : MOE_TOPK_U, s), s, a));
    add(MOE_SORT, sort(moe_name(MOE_SORT, s), s, MOE_BM));
    for (bool a : {true, false}) add(a ? MOE_GU1_A16 : MOE_GU1_U, gu1(moe_name(a ? MOE_GU1_A16 : MOE_GU1_U, s), s, a));
    for (bool a : {true, false}) add(a ? MOE_DN1_A16 : MOE_DN1_U, dn1(moe_name(a ? MOE_DN1_A16 : MOE_DN1_U, s), s, a));
    for (bool a : {true, false}) add(a ? MOE_GUT_A16 : MOE_GUT_U, grouped(moe_name(a ? MOE_GUT_A16 : MOE_GUT_U, s), s, true, a));
    for (bool a : {true, false}) add(a ? MOE_DNT_A16 : MOE_DNT_U, grouped(moe_name(a ? MOE_DNT_A16 : MOE_DNT_U, s), s, false, a));
    add(MOE_REDUCE, reduce(moe_name(MOE_REDUCE, s), s));
    add(MOE_SORT8, sort(moe_name(MOE_SORT8, s), s, MOE_BMV));
    for (bool a : {true, false}) add(a ? MOE_GUV_A16 : MOE_GUV_U, guv(moe_name(a ? MOE_GUV_A16 : MOE_GUV_U, s), s, a));
    for (bool a : {true, false}) add(a ? MOE_DNV_A16 : MOE_DNV_U, dnv(moe_name(a ? MOE_DNV_A16 : MOE_DNV_U, s), s, a));
    add(MOE_SORT64, sort(moe_name(MOE_SORT64, s), s, MOE_BM64, MOE_BM));
    for (bool a : {true, false}) add(a ? MOE_GUT64_A16 : MOE_GUT64_U, tiled64(moe_name(a ? MOE_GUT64_A16 : MOE_GUT64_U, s), s, true, a));
    for (bool a : {true, false}) add(a ? MOE_DNT64_A16 : MOE_DNT64_U, tiled64(moe_name(a ? MOE_DNT64_A16 : MOE_DNT64_U, s), s, false, a));
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
