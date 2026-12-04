// Kernel generator templates, Qwen4 decode kernels. See kgen_q4dec.hpp.
#include "kgen_q4dec.hpp"
#include "kgen_util.hpp"

namespace kgen {
using namespace kgen::util;

std::string q4d_helpers() {
    return R"K(struct Q4GdnCoreRt { float eps_qk; float eps_norm; uint Dk; uint Dv; uint M; };
)K";
}

// ---------------------------------------------------------------------------------------------------- MoE
std::string q4d_moe_router(const std::string& name, const MoeShape& s) {
    check(s.D % 1024 == 0 && s.E % MOE_R1_ROWS == 0 && s.D % 64 == 0 && s.SI % 4 == 0, "q4d router: D % 1024 == 0, E % rows == 0, SI % 4 == 0");
    std::string o = F(R"K(kernel void $(const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant MoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, E = $u, RT = $u, MR = $u, KQ = D / 4u, G = D / 64u, KT = $u, I = $u, KW = D / 8u;
    const uint M = rt.M;
    if (tgid > E / RT) {   // the shared expert's gate/up + SwiGLU (slot M * K + m), one row per simdgroup
        const uint t = tgid - E / RT - 1u, m = t / (I / 4u), slot = M * KT + m;
        const ulong o = (t % (I / 4u)) * 4u + sg;
        const device half* xr = X + (ulong)m * D;
        float ag = 0.0f, au = 0.0f;
        $
        for (uint it = 0u; it < KW / 128u; ++it) {
            const uint wi = it * 128u + lane * 4u, g = wi >> 3;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + wi * 8u);
            $
            for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; xv[j] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
            const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
            const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
            const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
            ag = fma(scg, dot32(qg, xv), fma(big, xs, ag));
            au = fma(scu, dot32(qu, xv), fma(biu, xs, au));
        }
        const float gv = simd_sum(ag), uv = simd_sum(au);
        if (lane == 0u) MID[(ulong)slot * I + o] = clamp_h(silu(gv) * uv);
        return;
    }
    if (tgid == E / RT) {   // the shared-expert gate, one simdgroup per row
        for (uint m = sg; m < M; m += 4u) {
            float acc = 0.0f;
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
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
             name, s.D, s.E, MOE_R1_ROWS, MOE_DECODE_MAX_ROWS, s.K, s.SI, U, U, U, U, U, U, U, U, U, U, U);
    return o;
}

namespace {
std::string expert_ptrs(const char* w, const char* sw, const std::string& e, const char* sh) {
    return F("    const device uchar* W_$ = $ ? WS$ : W$ + (ulong)$ * EW;\n"
             "    const device uchar* S_$ = $ ? SS$ : S$ + (ulong)$ * ES;\n"
             "    const device uchar* B_$ = $ ? BS$ : B$ + (ulong)$ * ES;\n",
             w, sh, sw, w, e, w, sh, sw, w, e, w, sh, sw, w, e);
}
}  // namespace

std::string q4d_moe_gu(const std::string& name, const MoeShape& s, uint32_t R, uint32_t NSG) {
    check(s.D % 1024 == 0 && s.I % (NSG * R) == 0 && s.E % 32 == 0 && s.K >= 1 && s.K <= 32 && s.K < s.E,
          "q4d gu: D % 1024 == 0, I % (4 * rows) == 0, E % 32 == 0, K <= 32");
    std::string body = F(R"K(kernel void $(const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X [[buffer(6)]], const device float* L [[buffer(7)]], device uint* IDX [[buffer(8)]],
    device float* WT [[buffer(9)]], device half* MID [[buffer(10)]], constant MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, KT = $u, E = $u, R = $u, NSG = $u, KW = D / 8u, G = D / 64u, EPL = E / 32u;
    constexpr ulong EW = (ulong)I * KW * 4u, ES = (ulong)I * G * 2u;
    const uint slot = tgid.y, m = slot / KT;
    threadgroup uint s_e;
    if (sg == 0u) {   // top-K of the token's router logits (ties: lower expert id), ranked by expert id
        float v[EPL];
        $
        for (uint j = 0u; j < EPL; ++j) v[j] = L[(ulong)m * E + j * 32u + lane];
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
        if (lane < KT && rank == slot % KT) s_e = my_i;
        if (tgid.x == 0u && slot % KT == 0u) {   // one threadgroup per token writes the ids and the softmax weights
            const float ex = (lane < KT) ? precise::exp(my_v - sel_v[0]) : 0.0f;
            const float tot = simd_sum(ex);
            if (lane < KT) {
                IDX[(ulong)m * KT + rank] = my_i;
                WT[(ulong)m * KT + rank] = ex / tot;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = s_e;
    const device uchar* W_G = WG + (ulong)e * EW;
    const device uchar* S_G = SG + (ulong)e * ES;
    const device uchar* B_G = BG + (ulong)e * ES;
    const device uchar* W_U = WU + (ulong)e * EW;
    const device uchar* S_U = SU + (ulong)e * ES;
    const device uchar* B_U = BU + (ulong)e * ES;
)K",
                         name, s.D, s.I, s.K, s.E, R, NSG, U, U, U, U, U, U);
    body += F(R"K(    const uint o0 = (tgid.x * NSG + sg) * R;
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
              U, U, U, U, U);
    return body;
}

std::string q4d_moe_dn(const std::string& name, const MoeShape& s, uint32_t HC, uint32_t R, uint32_t NSG) {
    check(s.I % 32 == 0 && s.I <= 1024 && 32 % (s.I / 32) == 0, "q4d dn: I in {32, 64, ..., 1024}");
    const uint32_t LPR = s.I / 32, RPP = 32 / LPR;
    check(R % RPP == 0 && s.D % (NSG * R) == 0 && HC >= 1, "q4d dn: rows per simdgroup, D");
    std::string body = F(R"K(kernel void $(const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* IDX [[buffer(7)]], const device float* WT [[buffer(8)]],
    const device float* SGT [[buffer(9)]], device float* Y [[buffer(10)]], constant MoeRt& rt [[buffer(11)]],
    device float* H [[buffer(12)]], const device float* INJ [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, I = $u, KT = $u, R = $u, KW = I / 8u, G = I / 64u, LPR = $u, RPP = $u, NP = R / RPP, HC = $u, NSG = $u;
    constexpr ulong EW = (ulong)D * KW * 4u, ES = (ulong)D * G * 2u;
    const uint m = tgid.y, S = rt.M * KT;
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * NSG + sg) * R;
    float acc[NP];
    $
    for (uint p = 0u; p < NP; ++p) acc[p] = 0.0f;
    $
    for (uint j = 0u; j <= KT; ++j) {
        const bool sh = (j == KT);
        const uint e = sh ? 0u : IDX[(ulong)m * KT + j];
        const float wj = sh ? SGT[m] : WT[(ulong)m * KT + j];
)K",
                         name, s.D, s.I, s.K, R, LPR, RPP, HC, NSG, U, U);
    body += expert_ptrs("D", "D", "e", "sh");
    body += F(R"K(        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + (ulong)((j < KT) ? m * KT + j : S + m) * I + hl * 32u);
        $
        for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[t]; xv[t] = h; xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w)); }
        $
        for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            const uint4 uq = moe_ld16u(W_D + (o * KW + hl * 4u) * 4u);
            const float sc = moe_bf(S_D + (o * G + (hl >> 1)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1)) * 2u);
            acc[p] = fma(wj, fma(sc, dot32(uq, xv), bi * xs), acc[p]);
        }
    }
    $
    for (uint p = 0u; p < NP; ++p) {
        float v = acc[p];
        for (ushort off = LPR / 2u; off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
        if (hl == 0u) {   // y, and the hyper-connection inject h[m, s, o] += inject[m, s] * y[m, o]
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
              U, U, U, U);
    return body;
}

// ---------------------------------------------------------------------------------------------------- GEMV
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
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = HK * DK, GQ = HV / HK, NV = DV / 32u;
    threadgroup float s_q[DK], s_k[DK], s_v[DV], s_y[DV];
    threadgroup float s_sq[8];
    threadgroup float s_gb[2];
    const uint hk = hv / GQ;
    // This simdgroup's four rows of the delta-rule state, loaded first so the reads overlap the conv and the norms; they
    // stay in registers across the tokens.
    const uint base_k = lane * 4u, dv0 = sg * 4u;
    const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
    float4 s0 = *((const device float4*)(state + st_base));
    float4 s1 = *((const device float4*)(state + st_base + DK));
    float4 s2 = *((const device float4*)(state + st_base + 2u * DK));
    float4 s3 = *((const device float4*)(state + st_base + 3u * DK));
    // conv1d + SiLU of the q and k channels of key head hk and the v channels of value head hv, one channel per thread;
    // the taps shift by one per token, and the last three go to conv_state_out (q and k by the first value head of the
    // group, v by its own).
    const uint part = tid >> 7, i = tid & 127u;
    const uint c = (part == 0u) ? hk * DK + i : ((part == 1u) ? KEY + hk * DK + i : 2u * KEY + hv * DV + i);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    if (tid < 3u * 128u) {
        w0 = bf16f(conv_w[c * 4u + 0u]); w1 = bf16f(conv_w[c * 4u + 1u]); w2 = bf16f(conv_w[c * 4u + 2u]); w3 = bf16f(conv_w[c * 4u + 3u]);
        t0 = conv_state_in[c]; t1 = conv_state_in[C + c]; t2 = conv_state_in[2u * C + c];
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
                s_v[i] = sv;
            }
        } else if (tid == 3u * 128u) {   // g = exp(-exp(A_log) softplus(a + dt_bias)), beta = sigmoid(b)
            const float neg_ea = -exp(bf16f(A_log[hv])), dtb = bf16f(dt_bias[hv]);
            s_gb[0] = exp(neg_ea * softplus(a_in[t * HV + hv] + dtb));
            s_gb[1] = sigmoid(b_in[t * HV + hv]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u * 128u) {   // q times 1/Dk, k times 1/sqrt(Dk), each over its RMS (eps 1e-6 / Dk)
            const uint b = part * 4u;
            const float inv_scale = rsqrt(float(p.Dk));
            const float qk_scale = (part == 1u) ? inv_scale : (inv_scale * inv_scale);
            const float tot = (s_sq[b] + s_sq[b + 1u]) + (s_sq[b + 2u] + s_sq[b + 3u]);
            const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
            if (part == 0u) s_q[i] = sv * mul;
            else s_k[i] = sv * mul;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // S = g S; delta = beta (v - S k); S += k delta^T; y = S q. Four value rows per simdgroup, FP32 state.
            const float g = s_gb[0], beta = s_gb[1];
            const float4 kv = float4(s_k[base_k], s_k[base_k + 1u], s_k[base_k + 2u], s_k[base_k + 3u]);
            const float4 qv = float4(s_q[base_k], s_q[base_k + 1u], s_q[base_k + 2u], s_q[base_k + 3u]);
            const float4 vv = float4(s_v[dv0], s_v[dv0 + 1u], s_v[dv0 + 2u], s_v[dv0 + 3u]);
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
            s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
            if (lane == 0u) { s_y[dv0] = o0; s_y[dv0 + 1u] = o1; s_y[dv0 + 2u] = o2; s_y[dv0 + 3u] = o3; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {   // RMSNorm(y) * norm.weight * gate(z), as half
            const ulong off = (ulong)t * HV * DV + (ulong)hv * DV;
            float yv[NV];
            float sq = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NV; ++j) { yv[j] = s_y[j * 32u + lane]; sq = fma(yv[j], yv[j], sq); }
            const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NV; ++j) {
                const uint idx = j * 32u + lane;
                out[off + idx] = clamp_h(yv[j] * inv_rms * bf16f(weight[idx]) * $(z_in[off + idx]));
            }
        }
    }
    *((device float4*)(state_out + st_base))           = s0;
    *((device float4*)(state_out + st_base + DK))      = s1;
    *((device float4*)(state_out + st_base + 2u * DK)) = s2;
    *((device float4*)(state_out + st_base + 3u * DK)) = s3;
    if (tid < 3u * 128u && (part == 2u || hv % GQ == 0u)) {
        conv_state_out[c] = t0;
        conv_state_out[C + c] = t1;
        conv_state_out[2u * C + c] = t2;
    }
})K",
             name, s.Hk, s.Dk, s.Hv, s.Dv, s.C(), gate_sigmoid ? "sigmoid" : "silu");
}

}  // namespace kgen
