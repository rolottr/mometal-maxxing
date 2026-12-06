// Kernel generator templates for the recurrent (Gated DeltaNet) layer. See kgen_gdn.hpp.
#include "kgen_gdn.hpp"
#include "kgen_util.hpp"

#include <vector>

namespace kgen {
using namespace kgen::util;

std::string gdn_structs() {
    return R"K(struct GdnPrepParams { uint M; uint Hk; uint Dk; uint Hv; uint C; float eps; };
struct GdnNormParams { uint M; uint Hv; uint Dv; float eps; };
struct TreeParams { uint is_tree; uint n_nodes; uint mask_base_pos; uint pad0; uint mask[16]; uint depth[16]; int parent[16];
                    int gdn_load[16]; int gdn_save[16]; };
struct GdnTreeWyParams { uint M; uint Hk; uint Hv; uint Dk; uint Dv; uint v_stride; uint v_offset; uint slot_base; uint out_base;
                         uint pad0; uint pad1; uint pad2; int parent[8]; uint mask[8]; };
)K";
}

// ------------------------------------------------------------------------------------------------ prework
std::string prework_tree(const std::string& name, const GdnShape& d, const std::string& mode) {
    check(d.Dk == 128 && d.Dv == 128, "prework_tree");   // one thread per channel of a head
    if (mode == "linear") return prework_linear(name, d);
    // Conv taps of node t: its parent chain, then the conv state (parent -1 = newest state row, -2, -3 older).
    const char* taps = R"K(            const int p1 = tp.parent[t];
            const int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
            const int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
            const float x3 = (p3 >= 0) ? qkv_in[(uint)p3 * C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
            const float x2 = (p2 >= 0) ? qkv_in[(uint)p2 * C + c] : ((p2 == -2) ? cs1 : cs2);
            const float x1 = (p1 >= 0) ? qkv_in[(uint)p1 * C + c] : cs2;
            const float x0 = qkv_in[t * C + c];)K";
    return F(R"K(// Tree prework: conv taps of node t come from its parent chain (parent -1 = conv state), then SiLU; Q/K get RMSNorm
// and the 1/sqrt(Dk) scales, V heads get the gates g = exp(-exp(A_log) * softplus(a + dt_bias)) and beta = sigmoid(b).
kernel void $(const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]], device float* qkv_conv_out [[buffer(4)]],
    device float* q_out [[buffer(5)]], device float* k_out [[buffer(6)]], const device float* a_in [[buffer(7)]],
    const device float* b_in [[buffer(8)]], const device ushort* A_log [[buffer(9)]], const device ushort* dt_bias [[buffer(10)]],
    device float* g_out [[buffer(11)]], device float* beta_out [[buffer(12)]], constant GdnPrepParams& p [[buffer(13)]],
    constant TreeParams& tp [[buffer(14)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = $u;
    (void)conv_state_out;
    const uint t_end = min(p.M, 16u);
    if (tgid.x < 2u * HK) {
        const bool is_k = (tgid.x >= HK);
        const uint hk = is_k ? (tgid.x - HK) : tgid.x;
        const uint c = (is_k ? KEY : 0u) + hk * DK + tid;
        const float w0 = bf16f(conv_w[c * 4u + 0u]), w1 = bf16f(conv_w[c * 4u + 1u]);
        const float w2 = bf16f(conv_w[c * 4u + 2u]), w3 = bf16f(conv_w[c * 4u + 3u]);
        const float cs0 = conv_state_in[c], cs1 = conv_state_in[C + c], cs2 = conv_state_in[2u * C + c];
        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];
        for (uint t = 0u; t < t_end; ++t) {
$
            const float sv = silu(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
            const float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot = smem[0] + smem[1] + smem[2] + smem[3];
            const float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[(t * HK + hk) * DK + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint hv = tgid.x - 2u * HK;
    const uint c = 2u * KEY + hv * DV + tid;
    const float w0 = bf16f(conv_w[c * 4u + 0u]), w1 = bf16f(conv_w[c * 4u + 1u]);
    const float w2 = bf16f(conv_w[c * 4u + 2u]), w3 = bf16f(conv_w[c * 4u + 3u]);
    const float cs0 = conv_state_in[c], cs1 = conv_state_in[C + c], cs2 = conv_state_in[2u * C + c];
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) { neg_ea = -exp(bf16f(A_log[hv])); dtb = bf16f(dt_bias[hv]); }
    for (uint t = 0u; t < t_end; ++t) {
$
        qkv_conv_out[t * C + c] = silu(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
        if (tid == 0u) {
            const uint gi = t * HV + hv;
            g_out[gi] = exp(neg_ea * softplus(a_in[gi] + dtb));
            beta_out[gi] = sigmoid(b_in[gi]);
        }
    }
})K",
             name, d.Hk, d.Dk, d.Hv, d.Dv, d.C(), d.Hk * d.Dk, taps, taps);
}

// The Q/K norm sums the four simdgroup partials as (a + b) + (c + d), as the engine's decode kernel does.
std::string prework_linear(const std::string& name, const GdnShape& d) {
    check(d.Dk == 128 && d.Dv == 128, "prework_linear");
    return F(R"K(kernel void $(const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]], device float* v_out [[buffer(4)]],
    device float* q_out [[buffer(5)]], device float* k_out [[buffer(6)]], const device float* a_in [[buffer(7)]],
    const device float* b_in [[buffer(8)]], const device ushort* A_log [[buffer(9)]], const device ushort* dt_bias [[buffer(10)]],
    device float* g_out [[buffer(11)]], device float* beta_out [[buffer(12)]], constant GdnPrepParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = $u;
    if (tgid.x < 2u * HK) {
        const bool is_k = (tgid.x >= HK);
        const uint hk = is_k ? (tgid.x - HK) : tgid.x;
        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out = is_k ? k_out : q_out;
        threadgroup float smem[4];
        const uint c = (is_k ? KEY : 0u) + hk * DK + tid;
        const float w0 = bf16f(conv_w[c * 4u + 0u]), w1 = bf16f(conv_w[c * 4u + 1u]), w2 = bf16f(conv_w[c * 4u + 2u]), w3 = bf16f(conv_w[c * 4u + 3u]);
        float s0 = conv_state_in[c], s1 = conv_state_in[C + c], s2 = conv_state_in[2u * C + c];
        for (uint t = 0u; t < p.M; t++) {
            const float x = qkv_in[t * C + c];
            const float sv = silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;
            const float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            const float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out[(t * HK + hk) * DK + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        conv_state_out[c] = s0; conv_state_out[C + c] = s1; conv_state_out[2u * C + c] = s2;
        return;
    }
    const uint hv = tgid.x - 2u * HK;
    if (hv >= HV) return;
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) { neg_ea = -exp(bf16f(A_log[hv])); dtb = bf16f(dt_bias[hv]); }
    const uint d = tid, c = 2u * KEY + hv * DV + d;
    const float w0 = bf16f(conv_w[c * 4u + 0u]), w1 = bf16f(conv_w[c * 4u + 1u]), w2 = bf16f(conv_w[c * 4u + 2u]), w3 = bf16f(conv_w[c * 4u + 3u]);
    float s0 = conv_state_in[c], s1 = conv_state_in[C + c], s2 = conv_state_in[2u * C + c];
    for (uint t = 0u; t < p.M; t++) {
        const float x = qkv_in[t * C + c];
        v_out[t * C + c] = silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
        s0 = s1; s1 = s2; s2 = x;
        if (d == 0u) {
            const uint gi = t * HV + hv;
            g_out[gi] = exp(neg_ea * softplus(a_in[gi] + dtb));
            beta_out[gi] = sigmoid(b_in[gi]);
        }
    }
    conv_state_out[c] = s0; conv_state_out[C + c] = s1; conv_state_out[2u * C + c] = s2;
})K",
             name, d.Hk, d.Dk, d.Hv, d.Dv, d.C(), d.Hk * d.Dk);
}

// ------------------------------------------------------------------------------------------------ decode recurrence
// S = g S; delta = beta (v - S k); S += k delta^T; y = S q. Lane = 4 K values, 4 value rows per simdgroup; the state is
// committed to BF16 by stochastic rounding seeded from the last token. Bit 31 of p.C selects state-only replay (no y).
std::string recurrence_seq(const std::string& name, const GdnShape& d) {
    check(d.Dk == 128 && d.Dv % 4 == 0 && d.Hk > 0, "recurrence_seq");
    return F(R"K(struct GdnRecParams { uint M; uint Hk; uint Hv; uint Dk; uint Dv; uint C; };
inline uint g_hash(uint x) { x ^= x >> 16u; x *= 0x85EBCA6Bu; x ^= x >> 13u; x *= 0xC2B2AE35u; x ^= x >> 16u; return x; }
inline uint g_sr_seed(float g, float beta, float4 kv, float4 vv) {
    const uint kh = as_type<uint>(kv.x) ^ (as_type<uint>(kv.y) * 0x85EBCA6Bu) ^ (as_type<uint>(kv.z) * 0xC2B2AE35u) ^ (as_type<uint>(kv.w) * 0x27D4EB2Du);
    const uint vh = as_type<uint>(vv.x) ^ (as_type<uint>(vv.y) * 0x85EBCA6Bu) ^ (as_type<uint>(vv.z) * 0xC2B2AE35u) ^ (as_type<uint>(vv.w) * 0x27D4EB2Du);
    return as_type<uint>(g) ^ (as_type<uint>(beta) * 0x9E3779B9u) ^ (kh * 0x165667B1u) ^ (vh * 0x9E3779B1u);
}
// Unbiased stochastic rounding to BF16; exact values, zeros and infinities kept, NaN quieted.
inline ushort4 g_bf16x4_sr(float4 v, uint seed) {
    const uint4 u = as_type<uint4>(v), abs_u = u & 0x7FFFFFFFu;
    const bool4 is_nan = abs_u > 0x7F800000u, is_high = abs_u >= 0x7F7F0000u;
    const uint h0 = g_hash(seed), h1 = g_hash(seed ^ 0x9E3779B9u);
    const uint4 r = uint4(h0 & 0xFFFFu, h0 >> 16u, h1 & 0xFFFFu, h1 >> 16u);
    const uint4 sr = u + r;
    const uint4 clamped_hi = select((u & 0x80000000u) | 0x7F7F0000u, u, abs_u >= 0x7F800000u);
    const uint4 nan_bits = (u & 0xFFFF0000u) | 0x00400000u;
    return ushort4(select(sr, select(clamped_hi, nan_bits, is_nan), is_high) >> 16u);
}
inline float4 g_bf16x4(ushort4 b) { return as_type<float4>(uint4(b) << 16u); }
kernel void $(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]], const device float* v_in [[buffer(2)]],
    const device float* g_in [[buffer(3)]], const device float* beta_in [[buffer(4)]], const device ushort* state_in [[buffer(5)]],
    device float* y_out [[buffer(6)]], constant GdnRecParams& p [[buffer(7)]], device ushort* state_out [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u;
    const uint dv0 = gid.y * 4u, hv = gid.z, hk = hv / GQ;
    const bool skip_y = (p.C & 0x80000000u) != 0u;
    const uint C = p.C & 0x7FFFFFFFu;
    const uint v_offset = 2u * HK * DK + hv * DV + dv0, base_k = lane * 4u;
    const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
    float4 s0 = g_bf16x4(*((const device ushort4*)(state_in + st_base)));
    float4 s1 = g_bf16x4(*((const device ushort4*)(state_in + st_base + DK)));
    float4 s2 = g_bf16x4(*((const device ushort4*)(state_in + st_base + 2u * DK)));
    float4 s3 = g_bf16x4(*((const device ushort4*)(state_in + st_base + 3u * DK)));
    uint sr_seed = 0u;
    for (uint t = 0u; t < p.M; t++) {
        const float g = g_in[t * HV + hv], beta = beta_in[t * HV + hv];
        const float4 kv = *((const device float4*)(k_in + (t * HK + hk) * DK + base_k));
        const float4 vv = *((const device float4*)(v_in + (ulong)t * C + v_offset));
        if (t + 1u == p.M) sr_seed = g_sr_seed(g, beta, kv, vv);
        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
        const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
        s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
        if (!skip_y) {
            const float4 qv = *((const device float4*)(q_in + (t * HK + hk) * DK + base_k));
            const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
            if (lane == 0u) *((device float4*)(y_out + (t * HV + hv) * DV + dv0)) = float4(o0, o1, o2, o3);
        }
    }
    const uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
    *((device ushort4*)(state_out + st_base))           = g_bf16x4_sr(s0, row_seed ^ 0u);
    *((device ushort4*)(state_out + st_base + DK))      = g_bf16x4_sr(s1, row_seed ^ 1u);
    *((device ushort4*)(state_out + st_base + 2u * DK)) = g_bf16x4_sr(s2, row_seed ^ 2u);
    *((device ushort4*)(state_out + st_base + 3u * DK)) = g_bf16x4_sr(s3, row_seed ^ 3u);
})K",
             name, d.Hk, d.Hv, d.Dk, d.Dv, d.Hv / d.Hk);
}

// ------------------------------------------------------------------------------------------------ Tree-WY verify
std::string tree_wy_verify(const std::string& name, const GdnShape& d) {
    check(d.Dk == 128 && d.Dv % 32 == 0 && d.Hk > 0 && d.Hv % d.Hk == 0, "tree_wy_verify");
    std::vector<std::string> load_kq;   // K and Q rows of the 8 nodes into threadgroup memory, zero past n_m
    for (uint32_t t = 0; t < 8; ++t)
        load_kq.push_back(F(R"K(    sK[$][dk] = ($u < n_m) ? k_in[(((ulong)(p.slot_base + $u)) * HK + hk) * DK + dk] : 0.0f;
    sQ[$][dk] = ($u < n_m) ? q_in[(((ulong)(p.slot_base + $u)) * HK + hk) * DK + dk] : 0.0f;)K",
                            t, t, t, t, t, t));
    return F(R"K(// Tree-WY verify for up to 8 tree nodes of one value head and 32 value channels per threadgroup. With the ancestor
// masks, the delta rule over a tree becomes: T = (I + strictly-lower(beta * Gamma * K K^T))^-1, W = T diag(beta * decay) K,
// U = V diag(beta) T^T - S0 W^T, Y = S0 Q^T diag(decay) + U (Gamma * Q K^T)^T. The BF16 state S0 is read once.
kernel void $(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
    const device float* v_in [[buffer(2)]], const device float* g_in [[buffer(3)]], const device float* beta_in [[buffer(4)]],
    const device ushort* state_in [[buffer(5)]], device float* y_out [[buffer(6)]], device float* u_out [[buffer(7)]],
    device float2* gamma_out [[buffer(8)]], constant GdnTreeWyParams& p [[buffer(9)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u;
    const uint n_m = min(p.M, 8u);
    const uint hv = tgid.y, hk = hv / GQ;
    if (n_m == 0u) return;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r = tgid.x * 32u + sg * 8u + fm;
    threadgroup float sK[8][128], sQ[8][128], sW[8][128], sT[8][8], sM[8][8];
    threadgroup float sGamma[8], sBeta[8], sDec[8];
    threadgroup uint sEpoch[8], sMask[8];
    const uint dk = tid;
$
    if (tid == 0u) {
        const bool build_mask = (p.mask[0] == 0u);
        for (uint i = 0u; i < 8u; ++i) {
            if (i < n_m) {
                const ulong gi = (ulong)(p.slot_base + i) * HV + hv;
                const float g = g_in[gi];
                sBeta[i] = beta_in[gi];
                const int par = p.parent[i];
                const uint par_ep = (par >= 0 && uint(par) < i) ? sEpoch[uint(par)] : 0u;
                const float par_gm = (par >= 0 && uint(par) < i) ? sGamma[uint(par)] : 0.0f;
                if (g > 1e-30f) { sEpoch[i] = par_ep; sGamma[i] = par_gm + log(g); }
                else { sEpoch[i] = par_ep + 1u; sGamma[i] = 0.0f; }
                sDec[i] = (sEpoch[i] == 0u) ? exp(sGamma[i]) : 0.0f;
                if (build_mask) { const uint pm = (par >= 0 && uint(par) < i) ? sMask[uint(par)] : 0u; sMask[i] = pm | (1u << i); }
                else { sMask[i] = p.mask[i]; }
                if (tgid.x == 0u) gamma_out[(ulong)(p.out_base + i) * HV + hv] = float2(sGamma[i], as_type<float>(sEpoch[i]));
            } else {
                sBeta[i] = 0.0f; sEpoch[i] = 0u; sGamma[i] = 0.0f; sDec[i] = 0.0f; sMask[i] = 1u << i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {          // K K^T
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < DK; k0 += 8u) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, &sK[0][k0], 128u);
            simdgroup_load(y, &sK[0][k0], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, &sT[0][0], 8u);
    } else if (sg == 1u) {   // Q K^T
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < DK; k0 += 8u) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, &sQ[0][k0], 128u);
            simdgroup_load(y, &sK[0][k0], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, &sM[0][0], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {          // mask Q K^T by Gamma; forward-substitute T, one row per step, lane c holds column c
        const uint c = lane & 7u;
        float t_col[8];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            const bool anc = (r < n_m) && (c < n_m) && (((sMask[r] >> c) & 1u) != 0u);
            const float gam = (anc && sEpoch[r] == sEpoch[c]) ? exp(sGamma[r] - sGamma[c]) : 0.0f;
            if (lane < 8u) sM[r][c] = gam * sM[r][c];
            const float lr = (lane < 8u) ? ((c < r) ? (sBeta[r] * gam * sT[r][c]) : ((c == r) ? 1.0f : 0.0f)) : 0.0f;
            if (r == 0u) {
                if (lane < 8u) sT[0][c] = (c == 0u) ? 1.0f : 0.0f;
            } else {
                float sum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < r; ++k) sum = fma(simd_shuffle(lr, k), t_col[k], sum);
                if (lane < r) { const float val = -sum; t_col[r] = val; sT[r][lane] = val; }
                else if (lane < 8u) sT[r][c] = (c == r) ? 1.0f : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {                         // W = T diag(beta * decay) K
        float ksc[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) ksc[j] = (j < n_m) ? (sBeta[j] * sDec[j] * sK[j][dk]) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j <= i; ++j) acc = fma(sT[i][j], ksc[j], acc);
            sW[i][dk] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 SW = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);   // S0 W^T and S0 Q^T, state read once
    simdgroup_float8x8 SQ = SW;
    const ulong st_row = ((ulong)hv * DV + dv_r) * DK;
    for (uint k0 = 0u; k0 < DK; k0 += 8u) {
        const ushort2 b2 = *(const device ushort2*)(state_in + st_row + k0 + fn);
        simdgroup_float8x8 s_tile, w_t, q_t;
        s_tile.thread_elements()[0] = bf16f(b2.x);
        s_tile.thread_elements()[1] = bf16f(b2.y);
        simdgroup_load(w_t, &sW[0][k0], 128u, ulong2(0, 0), true);
        simdgroup_load(q_t, &sQ[0][k0], 128u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(SW, s_tile, w_t, SW);
        simdgroup_multiply_accumulate(SQ, s_tile, q_t, SQ);
    }
    const uint t0 = fn, t1 = fn + 1u;
    const ulong v_ch = (ulong)p.v_offset + (ulong)hv * DV + dv_r;
    simdgroup_float8x8 Vb, U, t_t, m_t;
    Vb.thread_elements()[0] = (t0 < n_m) ? (sBeta[t0] * v_in[(ulong)(p.slot_base + t0) * p.v_stride + v_ch]) : 0.0f;
    Vb.thread_elements()[1] = (t1 < n_m) ? (sBeta[t1] * v_in[(ulong)(p.slot_base + t1) * p.v_stride + v_ch]) : 0.0f;
    U.thread_elements()[0] = -SW.thread_elements()[0];
    U.thread_elements()[1] = -SW.thread_elements()[1];
    simdgroup_load(t_t, &sT[0][0], 8u, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(U, Vb, t_t, U);
    if (t0 < n_m) u_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r] = U.thread_elements()[0];
    if (t1 < n_m) u_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r] = U.thread_elements()[1];
    SQ.thread_elements()[0] *= sDec[t0];
    SQ.thread_elements()[1] *= sDec[t1];
    simdgroup_load(m_t, &sM[0][0], 8u, ulong2(0, 0), true);
    simdgroup_float8x8 Y = SQ;
    simdgroup_multiply_accumulate(Y, U, m_t, Y);
    if (t0 < n_m) y_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r] = Y.thread_elements()[0];
    if (t1 < n_m) y_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r] = Y.thread_elements()[1];
})K",
             name, d.Hk, d.Hv, d.Dk, d.Dv, d.Hv / d.Hk, join(load_kq, "\n"));
}

// ------------------------------------------------------------------------------------------------ gated RMSNorm
std::string gated_norm(const std::string& name, const GdnShape& d) {
    check(d.Dv % 32 == 0 && d.Dv <= 256, "gated_norm");
    return F(R"K(// out = RMSNorm(y) * w * SiLU(z) per (row, value head), as half.
kernel void $(const device float* y_in [[buffer(0)]], const device float* z_in [[buffer(1)]],
    const device ushort* weight [[buffer(2)]], device half* out [[buffer(3)]], constant GdnNormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HV = $u, DV = $u, NV = $u;
    const uint off = (tgid.y * HV + tgid.x) * DV;
    float yv[NV];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NV; ++i) { yv[i] = y_in[off + i * 32u + lane]; sq = fma(yv[i], yv[i], sq); }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NV; ++i) {
        const uint idx = i * 32u + lane;
        out[off + idx] = clamp_h(yv[i] * inv_rms * bf16f(weight[idx]) * silu(z_in[off + idx]));
    }
})K",
             name, d.Hv, d.Dv, d.Dv / 32);
}

// ------------------------------------------------------------------------------------------------ library
uint32_t gdn_out_sk(const GdnShape& d) { return d.Hv * d.Dv >= 12288u ? 4u : 2u; }

Library gdn_library(const GdnShape& d, bool aligned) {
    const std::string sfx = aligned ? "_a16" : "_u";
    const uint32_t H = d.hidden, NO = d.hidden, KO = d.Hv * d.Dv, sk = gdn_out_sk(d);   // out projection: NO x KO
    Library out;
    out.kernels = {"g_gdn_qkvz" + sfx, "g_gdn_ab" + sfx, "g_gdn_prework_tree", "g_gdn_tree_wy_verify8", "g_gdn_gated_norm",
                   F("g_q4mm_part_n$_k$_sk$$", NO, KO, sk, sfx), F("g_add_sumsq_n$_sk$", NO, sk), F("g_rms_apply_n$", NO)};
    const std::vector<std::string>& k = out.kernels;
    GemmQ4 qkvz;   // qkv and z share X: one kernel over both matrices
    qkvz.name = k[GDN_QKVZ]; qkvz.K = H; qkvz.NW = 1; qkvz.TN = 4; qkvz.KS = 8; qkvz.SK = 1; qkvz.epi = "store"; qkvz.aligned = aligned;
    qkvz.segs = {d.C(), d.Hv * d.Dv};
    GemmQ4 ab;     // a and b, Hv outputs each
    ab.name = k[GDN_AB]; ab.K = H; ab.NW = 1; ab.TN = 1; ab.KS = 4; ab.SK = 1; ab.epi = "store"; ab.aligned = aligned;
    ab.segs = {d.Hv, d.Hv}; ab.red_sum = "direct";
    GemmQ4 op;     // output projection, split-K partials for the residual add and the post-attention RMSNorm
    op.name = k[GDN_OUT]; op.N = NO; op.K = KO; op.NW = 1; op.TN = 4; op.KS = 8; op.SK = sk; op.epi = "partial"; op.aligned = aligned;
    out.source = join({prelude(), gdn_structs(), gemm_q4(qkvz), gemm_q4(ab), prework_tree(k[GDN_PREWORK], d), tree_wy_verify(k[GDN_VERIFY], d),
                       gated_norm(k[GDN_NORM], d), gemm_q4(op), reduce_add_sumsq(k[GDN_P1], 8, NO, sk, 128), rms_apply(k[GDN_P2])},
                      "\n\n") +
                 "\n";
    return out;
}

}  // namespace kgen
