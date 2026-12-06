// Kernel generator templates, recurrent layer: prefill and Tree-WY commit kernels. See kgen_gdn_rest.hpp.
#include "kgen_gdn_rest.hpp"
#include "kgen_util.hpp"

#include <utility>
#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

// What every template here assumes: one channel per thread across a 128-thread threadgroup (Dk = 128, Dv <= 128,
// 4 simdgroups), 4 Dk values per lane in the recurrences, 32 value rows per threadgroup in the chunked kernels,
// GQA with Hv a multiple of Hk, and the engine's 3-row conv state.
void check_layer(const GdnRestShape& s, const char* what) {
    check(s.Hk > 0 && s.Hv > 0 && s.Hv % s.Hk == 0 && s.Dk == 128 && s.Dv > 0 && s.Dv <= 128 && s.Dv % 32 == 0 && s.KC == 4, what);
}

std::string tag(const GdnRestShape& s) { return F("k$x$_v$x$", s.Hk, s.Dk, s.Hv, s.Dv); }

// Conv weights and the three state taps of channel c for the 8-row block starting at t0 (taps from the conv state for
// the first block, from the previous rows of qkv_in after it).
std::string conv_taps(const char* ind) {
    return F(R"K($const float w0 = bf16f(conv_w[c * 4u + 0u]), w1 = bf16f(conv_w[c * 4u + 1u]);
$const float w2 = bf16f(conv_w[c * 4u + 2u]), w3 = bf16f(conv_w[c * 4u + 3u]);
$float s0, s1, s2;
$if (t0 == 0u) { s0 = conv_state_in[c]; s1 = conv_state_in[C + c]; s2 = conv_state_in[2u * C + c]; }
$else { s0 = qkv_in[(ulong)(t0 - 3u) * C + c]; s1 = qkv_in[(ulong)(t0 - 2u) * C + c]; s2 = qkv_in[(ulong)(t0 - 1u) * C + c]; })K",
             ind, ind, ind, ind, ind);
}

// 16 floats into a transposed [.][68] tile: dst[i * 68] = element i.
const char* kTr16 = R"K(inline void gr_tr16(threadgroup float* dst, float4 v0, float4 v1, float4 v2, float4 v3) {
    dst[ 0u * 68u] = v0.x; dst[ 1u * 68u] = v0.y; dst[ 2u * 68u] = v0.z; dst[ 3u * 68u] = v0.w;
    dst[ 4u * 68u] = v1.x; dst[ 5u * 68u] = v1.y; dst[ 6u * 68u] = v1.z; dst[ 7u * 68u] = v1.w;
    dst[ 8u * 68u] = v2.x; dst[ 9u * 68u] = v2.y; dst[10u * 68u] = v2.z; dst[11u * 68u] = v2.w;
    dst[12u * 68u] = v3.x; dst[13u * 68u] = v3.y; dst[14u * 68u] = v3.z; dst[15u * 68u] = v3.w;
})K";

// 8 rows (row_off 0 or 8) of 16x16 A times 16x16 B into C, and C = A0 B0 (+ A1 B1); FP32, stride 16.
const char* kWyMm = R"K(__attribute__((always_inline)) inline void gr_wy_mm8x16(const threadgroup float* A, const threadgroup float* B,
    threadgroup float* Cm, uint row_off, bool negate_out) {
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = c0;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; k += 8u) {
        simdgroup_float8x8 a0, b0, b1;
        simdgroup_load(a0, A + row_off * 16u + k, 16u);
        simdgroup_load(b0, B + k * 16u + 0u, 16u);
        simdgroup_load(b1, B + k * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(c0, a0, b0, c0);
        simdgroup_multiply_accumulate(c1, a0, b1, c1);
    }
    if (negate_out) {
        c0.thread_elements()[0] = -c0.thread_elements()[0]; c0.thread_elements()[1] = -c0.thread_elements()[1];
        c1.thread_elements()[0] = -c1.thread_elements()[0]; c1.thread_elements()[1] = -c1.thread_elements()[1];
    }
    simdgroup_store(c0, Cm + row_off * 16u + 0u, 16u);
    simdgroup_store(c1, Cm + row_off * 16u + 8u, 16u);
}
__attribute__((always_inline)) inline void gr_wy_mm16x16(const threadgroup float* A0, const threadgroup float* B0,
    const threadgroup float* A1, const threadgroup float* B1, threadgroup float* Cm, bool has_second, bool negate_out) {
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; k += 8u) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A0 + 0u * 16u + k, 16u);
        simdgroup_load(a1, A0 + 8u * 16u + k, 16u);
        simdgroup_load(b0, B0 + k * 16u + 0u, 16u);
        simdgroup_load(b1, B0 + k * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
    if (has_second) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; k += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A1 + 0u * 16u + k, 16u);
            simdgroup_load(a1, A1 + 8u * 16u + k, 16u);
            simdgroup_load(b0, B1 + k * 16u + 0u, 16u);
            simdgroup_load(b1, B1 + k * 16u + 8u, 16u);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
    }
    if (negate_out) {
        c00.thread_elements()[0] = -c00.thread_elements()[0]; c00.thread_elements()[1] = -c00.thread_elements()[1];
        c01.thread_elements()[0] = -c01.thread_elements()[0]; c01.thread_elements()[1] = -c01.thread_elements()[1];
        c10.thread_elements()[0] = -c10.thread_elements()[0]; c10.thread_elements()[1] = -c10.thread_elements()[1];
        c11.thread_elements()[0] = -c11.thread_elements()[0]; c11.thread_elements()[1] = -c11.thread_elements()[1];
    }
    simdgroup_store(c00, Cm + 0u * 16u + 0u, 16u);
    simdgroup_store(c01, Cm + 0u * 16u + 8u, 16u);
    simdgroup_store(c10, Cm + 8u * 16u + 0u, 16u);
    simdgroup_store(c11, Cm + 8u * 16u + 8u, 16u);
})K";

// In-place inverse of the 64x64 unit lower-triangular (I + A) held as 10 lower 16x16 blocks of sBlk (0:(0,0), 1:(1,0),
// 2:(1,1), 3:(2,0), 4:(2,1), 5:(2,2), 6:(3,0), 7:(3,1), 8:(3,2), 9:(3,3)): forward substitution of the 4 diagonal blocks,
// then 16 -> 32 -> 64 merges. sTmp holds 4 blocks of scratch. 4 simdgroups.
const char* kWyInvert = R"K(__attribute__((always_inline)) inline void gr_wy_invert64(threadgroup float* sBlk, threadgroup float* sTmp, uint sg, uint lane) {
    const uint diag_ids[4] = {0u, 2u, 5u, 9u};
    threadgroup float* diag_blk = sBlk + diag_ids[sg] * 256u;
    const uint c = lane & 15u;
    float t_col[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 1u; r < 16u; ++r) {
        const float lr = (lane < 16u) ? diag_blk[r * 16u + c] : 0.0f;
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < r; ++k) sum = fma(simd_shuffle(lr, k), t_col[k], sum);
        if (lane < r) { const float val = -sum; t_col[r] = val; diag_blk[r * 16u + lane] = val; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) gr_wy_mm8x16(sBlk + 1u * 256u, sBlk + 0u * 256u, sTmp + 0u * 256u, (sg & 1u) * 8u, false);
    else         gr_wy_mm8x16(sBlk + 8u * 256u, sBlk + 5u * 256u, sTmp + 1u * 256u, (sg & 1u) * 8u, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) gr_wy_mm8x16(sBlk + 2u * 256u, sTmp + 0u * 256u, sBlk + 1u * 256u, (sg & 1u) * 8u, true);
    else         gr_wy_mm8x16(sBlk + 9u * 256u, sTmp + 1u * 256u, sBlk + 8u * 256u, (sg & 1u) * 8u, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u)      gr_wy_mm16x16(sBlk + 3u * 256u, sBlk + 0u * 256u, sBlk + 4u * 256u, sBlk + 1u * 256u, sTmp + 0u * 256u, true, false);
    else if (sg == 1u) gr_wy_mm16x16(sBlk + 4u * 256u, sBlk + 2u * 256u, nullptr, nullptr, sTmp + 1u * 256u, false, false);
    else if (sg == 2u) gr_wy_mm16x16(sBlk + 6u * 256u, sBlk + 0u * 256u, sBlk + 7u * 256u, sBlk + 1u * 256u, sTmp + 2u * 256u, true, false);
    else               gr_wy_mm16x16(sBlk + 7u * 256u, sBlk + 2u * 256u, nullptr, nullptr, sTmp + 3u * 256u, false, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u)      gr_wy_mm16x16(sBlk + 5u * 256u, sTmp + 0u * 256u, nullptr, nullptr, sBlk + 3u * 256u, false, true);
    else if (sg == 1u) gr_wy_mm16x16(sBlk + 5u * 256u, sTmp + 1u * 256u, nullptr, nullptr, sBlk + 4u * 256u, false, true);
    else if (sg == 2u) gr_wy_mm16x16(sBlk + 8u * 256u, sTmp + 0u * 256u, sBlk + 9u * 256u, sTmp + 2u * 256u, sBlk + 6u * 256u, true, true);
    else               gr_wy_mm16x16(sBlk + 8u * 256u, sTmp + 1u * 256u, sBlk + 9u * 256u, sTmp + 3u * 256u, sBlk + 7u * 256u, true, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
})K";

const char* kSimdFrag = "const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;";

}  // namespace

std::string gdn_rest_helpers() {
    std::string h = R"K(struct GdnPrepRt { uint M; uint Hk; uint Dk; uint Hv; uint C; float eps; };
struct GdnConvRt { uint M; uint C; };
struct GdnRecRt { uint M; uint Hk; uint Hv; uint Dk; uint Dv; uint C; };
struct GdnNormRt { uint M; uint Hv; uint Dv; float eps; };
struct GdnWyRt { uint M; uint Hk; uint Hv; uint Dk; uint Dv; uint num_chunks; uint sr_salt; uint flags; };
struct GdnCommitRt { uint len; uint Hk; uint Hv; uint Dk; uint Dv; uint k_slot_base; uint u_slot_base; uint sr_salt; ushort path[192]; };
struct GdnReplayRt { uint len; uint pre_pos; uint Hkv; uint D; uint kv_bits; uint flags; uint pad1; uint pad2; uint path[16]; };
inline uint gr_hash(uint x) { x ^= x >> 16u; x *= 0x85EBCA6Bu; x ^= x >> 13u; x *= 0xC2B2AE35u; x ^= x >> 16u; return x; }
inline uint gr_sr_seed(float g, float beta, float4 kv, float4 vv) {
    const uint kh = as_type<uint>(kv.x) ^ (as_type<uint>(kv.y) * 0x85EBCA6Bu) ^ (as_type<uint>(kv.z) * 0xC2B2AE35u) ^ (as_type<uint>(kv.w) * 0x27D4EB2Du);
    const uint vh = as_type<uint>(vv.x) ^ (as_type<uint>(vv.y) * 0x85EBCA6Bu) ^ (as_type<uint>(vv.z) * 0xC2B2AE35u) ^ (as_type<uint>(vv.w) * 0x27D4EB2Du);
    return as_type<uint>(g) ^ (as_type<uint>(beta) * 0x9E3779B9u) ^ (kh * 0x165667B1u) ^ (vh * 0x9E3779B1u);
}
// Unbiased stochastic rounding to BF16, deterministic in seed; exact values, zeros and infinities kept, NaN quieted.
inline ushort4 gr_bf16x4_sr(float4 v, uint seed) {
    const uint4 u = as_type<uint4>(v), abs_u = u & 0x7FFFFFFFu;
    const bool4 is_nan = abs_u > 0x7F800000u, is_high = abs_u >= 0x7F7F0000u;
    const uint h0 = gr_hash(seed), h1 = gr_hash(seed ^ 0x9E3779B9u);
    const uint4 r = uint4(h0 & 0xFFFFu, h0 >> 16u, h1 & 0xFFFFu, h1 >> 16u);
    const uint4 sr = u + r;
    const uint4 clamped_hi = select((u & 0x80000000u) | 0x7F7F0000u, u, abs_u >= 0x7F800000u);
    const uint4 nan_bits = (u & 0xFFFF0000u) | 0x00400000u;
    return ushort4(select(sr, select(clamped_hi, nan_bits, is_nan), is_high) >> 16u);
}
inline float4 gr_bf16x4(ushort4 b) { return as_type<float4>(uint4(b) << 16u); }
)K";
    return join({h, kTr16, kWyMm, kWyInvert}, "\n") + "\n";
}

// ------------------------------------------------------------------------------------------------ prefill
std::string gdn_prework_prefill(const std::string& name, const GdnRestShape& s, bool f16) {
    check_layer(s, "gdn_prework_prefill");
    const std::string ot = f16 ? "half" : "float";
    const std::string qk_store = f16 ? "clamp_h(sv * mul)" : "sv * mul";
    const std::string v_store = f16 ? "v_out[((ulong)t * HV + hv) * DV + d] = clamp_h(sv);" : "v_out[(ulong)t * C + c] = sv;";
    return F(R"K(kernel void $(const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device $* v_out [[buffer(4)]], device $* q_out [[buffer(5)]],
    device $* k_out [[buffer(6)]], const device float* a_in [[buffer(7)]], const device float* b_in [[buffer(8)]],
    const device ushort* A_log [[buffer(9)]], const device ushort* dt_bias [[buffer(10)]], device float* g_out [[buffer(11)]],
    device float* beta_out [[buffer(12)]], constant GdnPrepRt& p [[buffer(13)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = $u, BT = 8u;
    const uint t0 = tgid.y * BT;
    if (t0 >= p.M) return;
    const uint t_end = min(t0 + BT, p.M);
    if (tgid.x < 2u * HK) {   // a Q or K head: conv, SiLU, RMSNorm over the head, times 1/Dk (Q) or 1/sqrt(Dk) (K)
        const bool is_k = (tgid.x >= HK);
        const uint hk = is_k ? (tgid.x - HK) : tgid.x;
        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale = is_k ? inv_scale : (inv_scale * inv_scale);
        device $* out = is_k ? k_out : q_out;
        threadgroup float smem[4];
        const uint c = (is_k ? KEY : 0u) + hk * DK + tid;
$
        for (uint t = t0; t < t_end; t++) {
            const float x = qkv_in[(ulong)t * C + c];
            const float sv = silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;
            const float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            const float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out[((ulong)t * HK + hk) * DK + tid] = $;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint hv = tgid.x - 2u * HK;   // a V head: conv and SiLU per channel; the gates g and beta of the head
    if (hv >= HV) return;
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) { neg_ea = -exp(bf16f(A_log[hv])); dtb = bf16f(dt_bias[hv]); }
    for (uint d = tid; d < DV; d += 128u) {
        const uint c = 2u * KEY + hv * DV + d;
$
        for (uint t = t0; t < t_end; t++) {
            const float x = qkv_in[(ulong)t * C + c];
            const float sv = silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            $
            s0 = s1; s1 = s2; s2 = x;
            if (d == 0u) {
                const ulong gi = (ulong)t * HV + hv;
                g_out[gi] = exp(neg_ea * softplus(a_in[gi] + dtb));
                beta_out[gi] = sigmoid(b_in[gi]);
            }
        }
    }
})K",
             name, ot, ot, ot, s.Hk, s.Dk, s.Hv, s.Dv, s.C(), s.Hk * s.Dk, ot, conv_taps("        "), qk_store, conv_taps("        "),
             v_store);
}

std::string gdn_conv_update(const std::string& name, const GdnRestShape& s) {
    check_layer(s, "gdn_conv_update");
    return F(R"K(kernel void $(const device float* qkv_in [[buffer(0)]], device float* conv_state_out [[buffer(1)]],
    constant GdnConvRt& p [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    constexpr uint C = $u;
    if (c >= C || p.M == 0u) return;
    if (p.M >= 3u) {
        conv_state_out[c] = qkv_in[(ulong)(p.M - 3u) * C + c];
        conv_state_out[C + c] = qkv_in[(ulong)(p.M - 2u) * C + c];
        conv_state_out[2u * C + c] = qkv_in[(ulong)(p.M - 1u) * C + c];
    } else if (p.M == 2u) {
        const float prev2 = conv_state_out[2u * C + c];
        conv_state_out[c] = prev2;
        conv_state_out[C + c] = qkv_in[c];
        conv_state_out[2u * C + c] = qkv_in[C + c];
    } else {
        const float prev1 = conv_state_out[C + c], prev2 = conv_state_out[2u * C + c];
        conv_state_out[c] = prev1;
        conv_state_out[C + c] = prev2;
        conv_state_out[2u * C + c] = qkv_in[c];
    }
})K",
             name, s.C());
}

std::string gdn_recurrence(const std::string& name, const GdnRestShape& s, bool f16, bool state_f32) {
    check_layer(s, "gdn_recurrence");
    if (state_f32) {   // the BF16 form with its state loads and stores swapped for FP32 ones (and no rounding seed)
        std::string code = gdn_recurrence(name, s, f16, false);
        replace_once(code, "const device ushort* state_in [[buffer(5)]]", "const device float* state_in [[buffer(5)]]");
        replace_once(code, "device ushort* state_out [[buffer(8)]]", "device float* state_out [[buffer(8)]]");
        replace_once(code, R"K(    float4 s0 = gr_bf16x4(*((const device ushort4*)(state_in + st_base)));
    float4 s1 = gr_bf16x4(*((const device ushort4*)(state_in + st_base + DK)));
    float4 s2 = gr_bf16x4(*((const device ushort4*)(state_in + st_base + 2u * DK)));
    float4 s3 = gr_bf16x4(*((const device ushort4*)(state_in + st_base + 3u * DK)));
    uint sr_seed = 0u;
)K",
                     R"K(    float4 s0 = *((const device float4*)(state_in + st_base));
    float4 s1 = *((const device float4*)(state_in + st_base + DK));
    float4 s2 = *((const device float4*)(state_in + st_base + 2u * DK));
    float4 s3 = *((const device float4*)(state_in + st_base + 3u * DK));
)K");
        replace_once(code, "        if (t + 1u == p.M) sr_seed = gr_sr_seed(g, beta, kv, vv);\n", "");
        replace_once(code, R"K(    const uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
    *((device ushort4*)(state_out + st_base))           = gr_bf16x4_sr(s0, row_seed ^ 0u);
    *((device ushort4*)(state_out + st_base + DK))      = gr_bf16x4_sr(s1, row_seed ^ 1u);
    *((device ushort4*)(state_out + st_base + 2u * DK)) = gr_bf16x4_sr(s2, row_seed ^ 2u);
    *((device ushort4*)(state_out + st_base + 3u * DK)) = gr_bf16x4_sr(s3, row_seed ^ 3u);
)K",
                     R"K(    *((device float4*)(state_out + st_base))           = s0;
    *((device float4*)(state_out + st_base + DK))      = s1;
    *((device float4*)(state_out + st_base + 2u * DK)) = s2;
    *((device float4*)(state_out + st_base + 3u * DK)) = s3;
)K");
        return code;
    }
    const std::string it = f16 ? "half" : "float";
    // FP16: v is [M, Hv, Dv]. FP32: v is the V part of qkv_conv [M, C], and bit 31 of p.C selects state-only replay.
    const std::string cdim = f16 ? std::string() : F(", C = $u", s.C());
    const std::string pre = f16 ? "" : "\n    const bool skip_y = (p.C & 0x80000000u) != 0u;\n    const uint v_offset = 2u * HK * DK + hv * DV + dv0;";
    const std::string ldk = f16 ? "float4(*((const device half4*)(k_in + ((ulong)t * HK + hk) * DK + base_k)))"
                                : "*((const device float4*)(k_in + ((ulong)t * HK + hk) * DK + base_k))";
    const std::string ldv = f16 ? "float4(*((const device half4*)(v_in + ((ulong)t * HV + hv) * DV + dv0)))"
                                : "*((const device float4*)(v_in + (ulong)t * C + v_offset))";
    const std::string ldq = f16 ? "float4(*((const device half4*)(q_in + ((ulong)t * HK + hk) * DK + base_k)))"
                                : "*((const device float4*)(q_in + ((ulong)t * HK + hk) * DK + base_k))";
    const std::string sty = f16 ? "*((device half4*)(y_out + ((ulong)t * HV + hv) * DV + dv0)) = half4(clamp_h(o0), clamp_h(o1), clamp_h(o2), clamp_h(o3));"
                                : "*((device float4*)(y_out + ((ulong)t * HV + hv) * DV + dv0)) = float4(o0, o1, o2, o3);";
    return F(R"K(kernel void $(const device $* q_in [[buffer(0)]], const device $* k_in [[buffer(1)]], const device $* v_in [[buffer(2)]],
    const device float* g_in [[buffer(3)]], const device float* beta_in [[buffer(4)]], const device ushort* state_in [[buffer(5)]],
    device $* y_out [[buffer(6)]], constant GdnRecRt& p [[buffer(7)]], device ushort* state_out [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u$;
    const uint dv0 = gid.y * 4u, hv = gid.z;
    if (dv0 >= DV || hv >= HV) return;
    const uint hk = hv / GQ, base_k = lane * 4u;$
    const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
    float4 s0 = gr_bf16x4(*((const device ushort4*)(state_in + st_base)));
    float4 s1 = gr_bf16x4(*((const device ushort4*)(state_in + st_base + DK)));
    float4 s2 = gr_bf16x4(*((const device ushort4*)(state_in + st_base + 2u * DK)));
    float4 s3 = gr_bf16x4(*((const device ushort4*)(state_in + st_base + 3u * DK)));
    uint sr_seed = 0u;
    for (uint t = 0u; t < p.M; t++) {   // S = g S; delta = beta (v - S k); S += k delta^T; y = S q
        const float g = g_in[(ulong)t * HV + hv], beta = beta_in[(ulong)t * HV + hv];
        const float4 kv = $;
        const float4 vv = $;
        if (t + 1u == p.M) sr_seed = gr_sr_seed(g, beta, kv, vv);
        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
        const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
        s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
        ${
            const float4 qv = $;
            const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
            if (lane == 0u) $
        }
    }
    const uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
    *((device ushort4*)(state_out + st_base))           = gr_bf16x4_sr(s0, row_seed ^ 0u);
    *((device ushort4*)(state_out + st_base + DK))      = gr_bf16x4_sr(s1, row_seed ^ 1u);
    *((device ushort4*)(state_out + st_base + 2u * DK)) = gr_bf16x4_sr(s2, row_seed ^ 2u);
    *((device ushort4*)(state_out + st_base + 3u * DK)) = gr_bf16x4_sr(s3, row_seed ^ 3u);
})K",
             name, it, it, it, it, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, cdim, pre, ldk, ldv, f16 ? "" : "if (!skip_y) ", ldq, sty);
}

std::string gdn_gated_norm(const std::string& name, const GdnRestShape& s, bool f16_in, const std::string& gate) {
    check_layer(s, "gdn_gated_norm");
    check(gate == "silu" || gate == "sigmoid", "gdn_gated_norm (gate silu or sigmoid)");
    if (gate == "sigmoid") {
        std::string code = gdn_gated_norm(name, s, f16_in, "silu");
        replace_once(code, "* silu(z_in[off + idx])", "* sigmoid(z_in[off + idx])");
        return code;
    }
    return F(R"K(kernel void $(const device $* y_in [[buffer(0)]], const device float* z_in [[buffer(1)]],
    const device ushort* weight [[buffer(2)]], device half* out [[buffer(3)]], constant GdnNormRt& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HV = $u, DV = $u, NV = $u;
    const ulong off = ((ulong)tgid.y * HV + tgid.x) * DV;
    float yv[NV];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NV; ++i) { yv[i] = $; sq = fma(yv[i], yv[i], sq); }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NV; ++i) {
        const uint idx = i * 32u + lane;
        out[off + idx] = clamp_h(yv[i] * inv_rms * bf16f(weight[idx]) * silu(z_in[off + idx]));
    }
})K",
             name, f16_in ? "half" : "float", s.Hv, s.Dv, s.Dv / 32, f16_in ? "float(y_in[off + i * 32u + lane])" : "y_in[off + i * 32u + lane]");
}

// ------------------------------------------------------------------------------------------------ chunkwise WY prefill
std::string gdn_wy_factor(const std::string& name, const GdnRestShape& s, bool f32) {
    check_layer(s, "gdn_wy_factor");
    if (f32) {   // the FP16 form with FP32 operands: q, k and v loads, the K K^T and Q K^T tiles and their multiplies; the
                 // tiles take 16 of Dk per step (instead of 32) so the FP32 staging fits the FP16 form's threadgroup memory
        std::string code = gdn_wy_factor(name, s, false);
        replace_once(code, "kernel void " + name + "(const device half* q_in [[buffer(0)]], const device half* k_in [[buffer(1)]],\n    const device half* v_in [[buffer(2)]]",
                     "kernel void " + name + "(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],\n    const device float* v_in [[buffer(2)]]");
        replace_once(code, "const ulong xoff = ((ulong)(t_base + st_row) * HV + hv) * DV + d0 + st_c0;",
                     F("const ulong xoff = (ulong)(t_base + st_row) * $u + hv * DV + d0 + st_c0;", s.C()));
        replace_once(code, R"K(        threadgroup half* sK = (threadgroup half*)(sBuf);
        threadgroup half* sQ = sK + 64u * 36u;
        for (uint dk0 = 0u; dk0 < DK; dk0 += 32u) {
            threadgroup uint4* sk4 = (threadgroup uint4*)(sK + ld_row * 36u + ld_h16);
            threadgroup uint4* sq4 = (threadgroup uint4*)(sQ + ld_row * 36u + ld_h16);
            if (ld_row < L) {
                const ulong row_off = ((ulong)(t_base + ld_row) * HK + hk) * DK + dk0 + ld_h16;)K",
                     R"K(        threadgroup float* sK = sBuf;
        threadgroup float* sQ = sK + 64u * 20u;
        const uint ld_h8 = (tid & 1u) * 8u;
        for (uint dk0 = 0u; dk0 < DK; dk0 += 16u) {
            threadgroup uint4* sk4 = (threadgroup uint4*)(sK + ld_row * 20u + ld_h8);
            threadgroup uint4* sq4 = (threadgroup uint4*)(sQ + ld_row * 20u + ld_h8);
            if (ld_row < L) {
                const ulong row_off = ((ulong)(t_base + ld_row) * HK + hk) * DK + dk0 + ld_h8;)K");
        replace_once(code, R"K(            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ka0, ka1, qa0, qa1;
                simdgroup_load(ka0, sK + (sg * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(ka1, sK + (sg * 16u + 8u) * 36u + kk, 36u);
                simdgroup_load(qa0, sQ + (sg * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(qa1, sQ + (sg * 16u + 8u) * 36u + kk, 36u);)K",
                     R"K(            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 ka0, ka1, qa0, qa1;
                simdgroup_load(ka0, sK + (sg * 16u + 0u) * 20u + kk, 20u);
                simdgroup_load(ka1, sK + (sg * 16u + 8u) * 20u + kk, 20u);
                simdgroup_load(qa0, sQ + (sg * 16u + 0u) * 20u + kk, 20u);
                simdgroup_load(qa1, sQ + (sg * 16u + 8u) * 20u + kk, 20u);)K");
        replace_once(code, R"K(                        simdgroup_half8x8 kb;
                        simdgroup_load(kb, sK + (c8 * 8u) * 36u + kk, 36u, ulong2(0, 0), true);)K",
                     R"K(                        simdgroup_float8x8 kb;
                        simdgroup_load(kb, sK + (c8 * 8u) * 20u + kk, 20u, ulong2(0, 0), true);)K");
        return code;
    }
    // One 64 x 16 strip of T diag(scale) X per step: X rows scaled into sStrip, times the lower block row of T.
    auto strip = [](const char* out, const char* dim, const char* sc, const char* src) {
        return F(R"K(    device float* $_base = $_out + chunk_hv * (64ul * $);
    for (uint d0 = 0u; d0 < $; d0 += 16u) {
        const float sc = (st_row < L) ? ($) : 0.0f;
        const ulong xoff = ((ulong)(t_base + st_row) * $ + d0 + st_c0;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) sStrip[st_row * 16u + st_c0 + d] = (st_row < L) ? (sc * float($[xoff + d])) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = a00, a10 = a00, a11 = a00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, x0, x1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(x0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(x1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(a00, t0, x0, a00);
                simdgroup_multiply_accumulate(a01, t0, x1, a01);
                simdgroup_multiply_accumulate(a10, t1, x0, a10);
                simdgroup_multiply_accumulate(a11, t1, x1, a11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = r0 + 8u, c0 = d0 + fn, c1 = c0 + 8u;
        *(device float2*)($_base + (ulong)r0 * $ + c0) = float2(a00.thread_elements()[0], a00.thread_elements()[1]);
        *(device float2*)($_base + (ulong)r1 * $ + c0) = float2(a10.thread_elements()[0], a10.thread_elements()[1]);
        *(device float2*)($_base + (ulong)r0 * $ + c1) = float2(a01.thread_elements()[0], a01.thread_elements()[1]);
        *(device float2*)($_base + (ulong)r1 * $ + c1) = float2(a11.thread_elements()[0], a11.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    })K",
                 out, out, dim, dim, sc, std::string(src) == "k_in" ? "HK + hk) * DK" : "HV + hv) * DV", src, out, dim, out, dim, out, dim,
                 out, dim);
    };
    return F(R"K(kernel void $(const device half* q_in [[buffer(0)]], const device half* k_in [[buffer(1)]],
    const device half* v_in [[buffer(2)]], const device float* g_in [[buffer(3)]], const device float* beta_in [[buffer(4)]],
    device float* W_out [[buffer(5)]], device float* U_out [[buffer(6)]], device float* M_out [[buffer(7)]],
    device float* decay_out [[buffer(8)]], constant GdnWyRt& p [[buffer(9)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u, BT = 64u;
    const uint hv = tgid.x, c_idx = tgid.y;
    if (hv >= HV || c_idx >= p.num_chunks) return;
    const uint t_base = c_idx * BT;
    if (t_base >= p.M) return;
    const uint L = min(BT, p.M - t_base), hk = hv / GQ;
    const ulong chunk_hv = (ulong)c_idx * HV + hv;
    threadgroup float sBuf[3584];
    threadgroup float sGamma[64];
    threadgroup float sBeta[64];
    threadgroup float sDecayInit[64];
    threadgroup uint sEpoch[64];
    $
    if (sg == 0u) {   // prefix scan of (epoch, log decay), 2 tokens per lane; g <= 1e-30 starts an epoch, so log(0) is never taken
        const uint i0 = lane * 2u, i1 = i0 + 1u;
        const float g0 = (i0 < L) ? g_in[(ulong)(t_base + i0) * HV + hv] : 1.0f;
        const float g1 = (i1 < L) ? g_in[(ulong)(t_base + i1) * HV + hv] : 1.0f;
        sBeta[i0] = (i0 < L) ? beta_in[(ulong)(t_base + i0) * HV + hv] : 0.0f;
        sBeta[i1] = (i1 < L) ? beta_in[(ulong)(t_base + i1) * HV + hv] : 0.0f;
        const uint e0 = (g0 > 1e-30f) ? 0u : 1u, e1 = (g1 > 1e-30f) ? 0u : 1u;
        const float l0 = (g0 > 1e-30f) ? log(g0) : 0.0f, l1 = (g1 > 1e-30f) ? log(g1) : 0.0f;
        uint scan_e = e0 + e1;
        float scan_l = (e1 != 0u) ? l1 : (l0 + l1);
        #pragma clang loop unroll(full)
        for (uint off = 1u; off < 32u; off <<= 1u) {
            const uint pe = simd_shuffle_up(scan_e, off);
            const float pl = simd_shuffle_up(scan_l, off);
            if (lane >= off) { scan_l = (scan_e != 0u) ? scan_l : (pl + scan_l); scan_e = pe + scan_e; }
        }
        uint prev_e = simd_shuffle_up(scan_e, 1u);
        float prev_l = simd_shuffle_up(scan_l, 1u);
        if (lane == 0u) { prev_e = 0u; prev_l = 0.0f; }
        const uint fe0 = prev_e + e0, fe1 = scan_e;
        const float fl0 = (e0 != 0u) ? l0 : (prev_l + l0), fl1 = scan_l;
        sEpoch[i0] = fe0; sGamma[i0] = fl0;
        sEpoch[i1] = fe1; sGamma[i1] = fl1;
        const float di0 = (i0 < L && fe0 == 0u) ? exp(fl0) : 0.0f;
        const float di1 = (i1 < L && fe1 == 0u) ? exp(fl1) : 0.0f;
        sDecayInit[i0] = di0; sDecayInit[i1] = di1;
        device float* dout = decay_out + chunk_hv * 132ul;
        dout[i0] = di0; dout[i1] = di1;
    }
    const uint ld_row = tid >> 1, ld_h16 = (tid & 1u) * 16u;
    const uint max_c8 = (sg + 1u) * 2u, blk_row_base = (sg * (sg + 1u)) >> 1;
    threadgroup float* sBlk = sBuf;                // 10 lower 16x16 blocks of I + A, then of T
    threadgroup float* sTmp = sBuf + 10u * 256u;   // inversion scratch, then the 64 x 16 strips
    threadgroup float* sStrip = sTmp;
    {   // GK = K K^T and GQK = Q K^T over the lower block triangle (16 rows per simdgroup), FP16 in, FP32 accumulators
        simdgroup_float8x8 GK[2][8], GQK[2][8];
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                GK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                GQK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        threadgroup half* sK = (threadgroup half*)(sBuf);
        threadgroup half* sQ = sK + 64u * 36u;
        for (uint dk0 = 0u; dk0 < DK; dk0 += 32u) {
            threadgroup uint4* sk4 = (threadgroup uint4*)(sK + ld_row * 36u + ld_h16);
            threadgroup uint4* sq4 = (threadgroup uint4*)(sQ + ld_row * 36u + ld_h16);
            if (ld_row < L) {
                const ulong row_off = ((ulong)(t_base + ld_row) * HK + hk) * DK + dk0 + ld_h16;
                const device uint4* k4 = (const device uint4*)(k_in + row_off);
                const device uint4* q4 = (const device uint4*)(q_in + row_off);
                sk4[0] = k4[0]; sk4[1] = k4[1];
                sq4[0] = q4[0]; sq4[1] = q4[1];
            } else {
                sk4[0] = uint4(0u); sk4[1] = uint4(0u);
                sq4[0] = uint4(0u); sq4[1] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ka0, ka1, qa0, qa1;
                simdgroup_load(ka0, sK + (sg * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(ka1, sK + (sg * 16u + 8u) * 36u + kk, 36u);
                simdgroup_load(qa0, sQ + (sg * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(qa1, sQ + (sg * 16u + 8u) * 36u + kk, 36u);
                #pragma clang loop unroll(full)
                for (uint c8 = 0u; c8 < 8u; ++c8) {
                    if (c8 < max_c8) {
                        simdgroup_half8x8 kb;
                        simdgroup_load(kb, sK + (c8 * 8u) * 36u + kk, 36u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(GK[0][c8], ka0, kb, GK[0][c8]);
                        simdgroup_multiply_accumulate(GK[1][c8], ka1, kb, GK[1][c8]);
                        simdgroup_multiply_accumulate(GQK[0][c8], qa0, kb, GQK[0][c8]);
                        simdgroup_multiply_accumulate(GQK[1][c8], qa1, kb, GQK[1][c8]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 64u) {   // decay from each token to the chunk end, and over the whole chunk
            device float* dout = decay_out + chunk_hv * 132ul;
            const uint last_i = L - 1u;
            const uint ep_end = sEpoch[last_i];
            const float gm_end = sGamma[last_i];
            dout[64u + tid] = (tid < L && sEpoch[tid] == ep_end) ? exp(gm_end - sGamma[tid]) : 0.0f;
            if (tid == 0u) dout[128u] = (ep_end == 0u) ? exp(gm_end) : 0.0f;
        }
        device float* m_base = M_out + chunk_hv * 4096ul;   // M = Gamma (*) Q K^T; I + A with A = strictly-lower(beta Gamma (*) K K^T)
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            const uint i = sg * 16u + r8 * 8u + fm;
            const float gi = sGamma[i];
            const uint ei = sEpoch[i];
            const float bi = sBeta[i];
            const bool i_ok = (i < L);
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                const uint j0 = c8 * 8u + fn, j1 = j0 + 1u;
                if (c8 < max_c8) {
                    const float gk0 = GK[r8][c8].thread_elements()[0], gk1 = GK[r8][c8].thread_elements()[1];
                    const float gqk0 = GQK[r8][c8].thread_elements()[0], gqk1 = GQK[r8][c8].thread_elements()[1];
                    const float gam0 = (i_ok && j0 <= i && ei == sEpoch[j0]) ? exp(gi - sGamma[j0]) : 0.0f;
                    const float gam1 = (i_ok && j1 <= i && ei == sEpoch[j1]) ? exp(gi - sGamma[j1]) : 0.0f;
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(gam0 * gqk0, gam1 * gqk1);
                    threadgroup float* dst_b = sBlk + (blk_row_base + (c8 >> 1)) * 256u + (r8 * 8u + fm) * 16u + (c8 & 1u) * 8u + fn;
                    dst_b[0] = (j0 < i) ? (bi * gam0 * gk0) : ((j0 == i) ? 1.0f : 0.0f);
                    dst_b[1] = (j1 < i) ? (bi * gam1 * gk1) : ((j1 == i) ? 1.0f : 0.0f);
                } else {
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(0.0f, 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    gr_wy_invert64(sBlk, sTmp, sg, lane);   // sBlk <- T = (I + A)^-1
    const uint st_row = tid >> 1, st_c0 = (tid & 1u) * 8u;
$
$
})K",
             name, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, kSimdFrag,
             strip("W", "DK", "sBeta[st_row] * sDecayInit[st_row]", "k_in"),   // W = T diag(beta * decay_init) K
             strip("U", "DV", "sBeta[st_row]", "v_in"));                         // Utilde = T diag(beta) V
}

std::string gdn_wy_recurrence(const std::string& name, const GdnRestShape& s, bool f32) {
    check_layer(s, "gdn_wy_recurrence");
    if (f32) {   // the FP16 form with FP32 q, k and y and the FP32 state read and written as is
        std::string code = gdn_wy_recurrence(name, s, false);
        replace_once(code, "kernel void " + name + "(const device half* q_in [[buffer(0)]], const device half* k_in [[buffer(1)]],",
                     "kernel void " + name + "(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],");
        replace_once(code, "const device ushort* state_in [[buffer(6)]], device half* y_out [[buffer(7)]],\n    device ushort* state_out [[buffer(8)]]",
                     "const device float* state_in [[buffer(6)]], device float* y_out [[buffer(7)]],\n    device float* state_out [[buffer(8)]]");
        replace_once(code, R"K(        const ushort2 b2 = *(const device ushort2*)(state_in + st_row + j * 8u + fn);
        S_reg[j].thread_elements()[0] = bf16f(b2.x);
        S_reg[j].thread_elements()[1] = bf16f(b2.y);)K",
                     R"K(        const float2 f2 = *(const device float2*)(state_in + st_row + j * 8u + fn);
        S_reg[j].thread_elements()[0] = f2.x;
        S_reg[j].thread_elements()[1] = f2.y;)K");
        replace_once(code, R"K(                    const device half4* q4 = (const device half4*)(q_in + ((ulong)(t_base + ld_row) * HK + hk) * DK + sl * 32u + ld_c16);
                    gr_tr16(tr_dst, float4(q4[0]), float4(q4[1]), float4(q4[2]), float4(q4[3]));)K",
                     R"K(                    const device float4* q4 = (const device float4*)(q_in + ((ulong)(t_base + ld_row) * HK + hk) * DK + sl * 32u + ld_c16);
                    gr_tr16(tr_dst, q4[0], q4[1], q4[2], q4[3]);)K");
        replace_once(code, R"K(                device half4* yp = (device half4*)(y_out + ((ulong)(t_base + ld_row) * HV + hv) * DV + dv_tg + ld_c16);
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    const float4 fv = sp[q];
                    yp[q] = half4(clamp_h(fv.x), clamp_h(fv.y), clamp_h(fv.z), clamp_h(fv.w));
                })K",
                     R"K(                device float4* yp = (device float4*)(y_out + ((ulong)(t_base + ld_row) * HV + hv) * DV + dv_tg + ld_c16);
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) yp[q] = sp[q];)K");
        replace_once(code, "const device half4* k4 = (const device half4*)(k_in + ((ulong)(t_base + ld_row) * HK + hk) * DK + sl * 32u + ld_c16);",
                     "const device float4* k4 = (const device float4*)(k_in + ((ulong)(t_base + ld_row) * HK + hk) * DK + sl * 32u + ld_c16);");
        const size_t c0 = code.find("    // Commit S to BF16 with stochastic rounding.");
        const size_t c1 = code.rfind("\n}");
        if (c0 == std::string::npos || c1 == std::string::npos || c1 < c0) throw std::logic_error("kgen: gdn_wy_recurrence commit block");
        code.replace(c0, c1 - c0, R"K(    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NJ; ++j)
        *(device float2*)(state_out + st_row + j * 8u + fn) = float2(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1]);)K");
        return code;
    }
    return F(R"K(kernel void $(const device half* q_in [[buffer(0)]], const device half* k_in [[buffer(1)]],
    const device float* W_in [[buffer(2)]], const device float* U_in [[buffer(3)]], const device float* M_in [[buffer(4)]],
    const device float* decay_in [[buffer(5)]], const device ushort* state_in [[buffer(6)]], device half* y_out [[buffer(7)]],
    device ushort* state_out [[buffer(8)]], constant GdnWyRt& p [[buffer(9)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u, BT = 64u, NJ = DK / 8u, NSL = DK / 32u;
    const uint dv_tg = tgid.x * 32u, hv = tgid.y;
    if (dv_tg >= DV || hv >= HV) return;
    const uint hk = hv / GQ;
    $
    const uint dv_r = dv_tg + sg * 8u + fm;
    threadgroup float sBuf[2304];   // operands transposed as [32][68], or [64][36] for the y transpose and step 5
    threadgroup float sDec[132];
    simdgroup_float8x8 S_reg[NJ];   // this simdgroup's 8 x Dk slice of the state, FP32 across all chunks
    const ulong st_row = ((ulong)hv * DV + dv_r) * DK;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NJ; ++j) {
        const ushort2 b2 = *(const device ushort2*)(state_in + st_row + j * 8u + fn);
        S_reg[j].thread_elements()[0] = bf16f(b2.x);
        S_reg[j].thread_elements()[1] = bf16f(b2.y);
    }
    const uint ld_row = tid >> 1, ld_c16 = (tid & 1u) * 16u;
    threadgroup float* tr_dst = sBuf + ld_c16 * 68u + ld_row;
    for (uint c_idx = 0u; c_idx < p.num_chunks; ++c_idx) {
        const uint t_base = c_idx * BT;
        if (t_base >= p.M) break;
        const uint L = min(BT, p.M - t_base);
        const ulong chunk_hv = (ulong)c_idx * HV + hv;
        sDec[tid] = decay_in[chunk_hv * 132ul + tid];
        if (tid == 0u) sDec[128u] = decay_in[chunk_hv * 132ul + 128u];
        // 1. SW = S W^T
        simdgroup_float8x8 U_reg[8];
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) U_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const device float* w_base = W_in + chunk_hv * (64ul * DK);
        // The run-time guard (always true: p.Dk == DK) is the hand-written kernel's. Without it the compiler schedules the
        // unrolled slices together and this kernel runs about 1.3x slower than the hand-written one.
        #pragma clang loop unroll(full)
        for (uint sl = 0u; sl < NSL; ++sl) if (sl * 32u < p.Dk) {
            const device float4* w4 = (const device float4*)(w_base + (ulong)ld_row * DK + sl * 32u + ld_c16);
            gr_tr16(tr_dst, w4[0], w4[1], w4[2], w4[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kb = 0u; kb < 4u; ++kb) {
                #pragma clang loop unroll(full)
                for (uint tb = 0u; tb < 8u; ++tb) {
                    simdgroup_float8x8 w_t;
                    simdgroup_load(w_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(U_reg[tb], S_reg[sl * 4u + kb], w_t, U_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // 2. U^T = Utilde^T - SW
        {
            const device float4* u4 = (const device float4*)(U_in + chunk_hv * (64ul * DV) + (ulong)ld_row * DV + dv_tg + ld_c16);
            gr_tr16(tr_dst, u4[0], u4[1], u4[2], u4[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            simdgroup_float8x8 ut_f;
            simdgroup_load(ut_f, sBuf + (sg * 8u) * 68u + tb * 8u, 68u);
            U_reg[tb].thread_elements()[0] = ut_f.thread_elements()[0] - U_reg[tb].thread_elements()[0];
            U_reg[tb].thread_elements()[1] = ut_f.thread_elements()[1] - U_reg[tb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 3 and 4. Y^T = (S Q^T) diag(decay_init) + U^T M^T
        {
            simdgroup_float8x8 Y_reg[8];
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) Y_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint sl = 0u; sl < NSL; ++sl) {
                if (ld_row < L) {
                    const device half4* q4 = (const device half4*)(q_in + ((ulong)(t_base + ld_row) * HK + hk) * DK + sl * 32u + ld_c16);
                    gr_tr16(tr_dst, float4(q4[0]), float4(q4[1]), float4(q4[2]), float4(q4[3]));
                } else {
                    gr_tr16(tr_dst, float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint kb = 0u; kb < 4u; ++kb) {
                    #pragma clang loop unroll(full)
                    for (uint tb = 0u; tb < 8u; ++tb) {
                        simdgroup_float8x8 q_t;
                        simdgroup_load(q_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                        simdgroup_multiply_accumulate(Y_reg[tb], S_reg[sl * 4u + kb], q_t, Y_reg[tb]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {
                Y_reg[tb].thread_elements()[0] *= sDec[tb * 8u + fn];
                Y_reg[tb].thread_elements()[1] *= sDec[tb * 8u + fn + 1u];
            }
            const device float* m_base = M_in + chunk_hv * 4096ul;
            {
                const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + ld_c16);
                gr_tr16(tr_dst, m4[0], m4[1], m4[2], m4[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 4u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint tb = jb; tb < 8u; ++tb) {
                    simdgroup_float8x8 m_t;
                    simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(Y_reg[tb], U_reg[jb], m_t, Y_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ld_row >= 32u) {
                const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + 32u + ld_c16);
                gr_tr16(tr_dst, m4[0], m4[1], m4[2], m4[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 4u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint tb = 4u + jb; tb < 8u; ++tb) {
                    simdgroup_float8x8 m_t;
                    simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(Y_reg[tb], U_reg[4u + jb], m_t, Y_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {   // transpose Y through sBuf as [64][36], write y as FP16
                sBuf[(tb * 8u + fn) * 36u + sg * 8u + fm] = Y_reg[tb].thread_elements()[0];
                sBuf[(tb * 8u + fn + 1u) * 36u + sg * 8u + fm] = Y_reg[tb].thread_elements()[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ld_row < L) {
                const threadgroup float4* sp = (const threadgroup float4*)(sBuf + ld_row * 36u + ld_c16);
                device half4* yp = (device half4*)(y_out + ((ulong)(t_base + ld_row) * HV + hv) * DV + dv_tg + ld_c16);
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    const float4 fv = sp[q];
                    yp[q] = half4(clamp_h(fv.x), clamp_h(fv.y), clamp_h(fv.z), clamp_h(fv.w));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // 5. S = decay_chunk S + U^T (decay_to_end K), K scaled in sBuf as [64][36]
        const float decay_chunk = sDec[128u];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NJ; ++j) {
            if (decay_chunk == 0.0f) {
                S_reg[j].thread_elements()[0] = 0.0f;
                S_reg[j].thread_elements()[1] = 0.0f;
            } else {
                S_reg[j].thread_elements()[0] *= decay_chunk;
                S_reg[j].thread_elements()[1] *= decay_chunk;
            }
        }
        const float dec_end_row = (ld_row < L) ? sDec[64u + ld_row] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint sl = 0u; sl < NSL; ++sl) {
            threadgroup float4* dp = (threadgroup float4*)(sBuf + ld_row * 36u + ld_c16);
            if (ld_row < L && dec_end_row != 0.0f) {
                const device half4* k4 = (const device half4*)(k_in + ((ulong)(t_base + ld_row) * HK + hk) * DK + sl * 32u + ld_c16);
                const float4 sc4 = float4(dec_end_row);
                dp[0] = float4(k4[0]) * sc4; dp[1] = float4(k4[1]) * sc4; dp[2] = float4(k4[2]) * sc4; dp[3] = float4(k4[3]) * sc4;
            } else {
                dp[0] = float4(0.0f); dp[1] = float4(0.0f); dp[2] = float4(0.0f); dp[3] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 8u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint kb = 0u; kb < 4u; ++kb) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, sBuf + (jb * 8u) * 36u + kb * 8u, 36u);
                    simdgroup_multiply_accumulate(S_reg[sl * 4u + kb], U_reg[jb], k_m, S_reg[sl * 4u + kb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // Commit S to BF16 with stochastic rounding.
    uint sr_seed = p.sr_salt ^ (p.M * 0x9E3779B9u) ^ (hv * 0x85EBCA6Bu);
    if (p.M > 0u) {
        const ulong last_c = (ulong)(p.num_chunks - 1u) * HV + hv;
        sr_seed ^= as_type<uint>(decay_in[last_c * 132ul + 128u]) * 0xC2B2AE35u;
        sr_seed ^= uint(as_type<ushort>(k_in[((ulong)(p.M - 1u) * HK + hk) * DK + lane])) * 0x27D4EB2Du;
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NJ; ++j) {
        const uint dk0 = j * 8u + fn;
        const uint cell_seed = sr_seed ^ (((hv * 131u + dv_r) * 257u + dk0) << 2u);
        const ushort4 b4 = gr_bf16x4_sr(float4(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1], 0.0f, 0.0f), cell_seed);
        *(device ushort2*)(state_out + st_row + dk0) = ushort2(b4.x, b4.y);
    }
})K",
             name, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, kSimdFrag);
}

// ------------------------------------------------------------------------------------------------ Tree-WY commit
std::string gdn_tree_wy_commit(const std::string& name, const GdnRestShape& s) {
    check_layer(s, "gdn_tree_wy_commit");
    return F(R"K(// S_w = decay_w S_0 + sum over the winning path r of exp(gamma_w - gamma_r) u_r k_r^T, then a stochastic-rounding BF16
// commit. L = min(len, 192); L == 0 leaves the state unchanged. state_out may be state_in.
kernel void $(const device float* k_in [[buffer(0)]], const device float* u_in [[buffer(1)]],
    const device float2* gamma_in [[buffer(2)]], const device ushort* state_in [[buffer(3)]], device ushort* state_out [[buffer(4)]],
    constant GdnCommitRt& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u, NJ = DK / 8u;
    const uint dv_tg = tgid.x * 32u, hv = tgid.y;
    if (dv_tg >= DV || hv >= HV) return;
    const uint hk = hv / GQ;
    $
    const uint dv_r = dv_tg + sg * 8u + fm;
    const ulong st_row = ((ulong)hv * DV + dv_r) * DK;
    const uint L = min(p.len, 192u);
    if (L == 0u) {
        if (state_out != state_in) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NJ; ++j) {
                const uint dk0 = j * 8u + fn;
                *(device ushort2*)(state_out + st_row + dk0) = *(const device ushort2*)(state_in + st_row + dk0);
            }
        }
        return;
    }
    threadgroup float sK[8][DK];
    threadgroup float sU[32][8];
    const uint w_node = uint(p.path[L - 1u]);
    const float2 gw = gamma_in[(ulong)(p.u_slot_base + w_node) * HV + hv];
    const float gamma_w = gw.x;
    const uint epoch_w = as_type<uint>(gw.y);
    const float decay_base = (epoch_w == 0u) ? exp(gamma_w) : 0.0f;
    simdgroup_float8x8 S_reg[NJ];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NJ; ++j) {
        float e0 = 0.0f, e1 = 0.0f;
        if (decay_base != 0.0f) {
            const ushort2 b2 = *(const device ushort2*)(state_in + st_row + j * 8u + fn);
            e0 = bf16f(b2.x) * decay_base;
            e1 = bf16f(b2.y) * decay_base;
        }
        S_reg[j].thread_elements()[0] = e0;
        S_reg[j].thread_elements()[1] = e1;
    }
    const uint dk = tid;
    for (uint r0 = 0u; r0 < L; r0 += 8u) {   // the path in rank-8 strips
        const uint nr = min(8u, L - r0);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nr) {
                const uint node = uint(p.path[r0 + r]);
                const float2 gr = gamma_in[(ulong)(p.u_slot_base + node) * HV + hv];
                const float dec_r = (as_type<uint>(gr.y) == epoch_w) ? exp(gamma_w - gr.x) : 0.0f;
                sK[r][dk] = dec_r * k_in[((ulong)(p.k_slot_base + node) * HK + hk) * DK + dk];
            } else {
                sK[r][dk] = 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint dv_l = idx >> 3, r = idx & 7u;
            if (r < nr) {
                const uint node = uint(p.path[r0 + r]);
                sU[dv_l][r] = u_in[((ulong)(p.u_slot_base + node) * HV + hv) * DV + dv_tg + dv_l];
            } else {
                sU[dv_l][r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 u_tile;
        simdgroup_load(u_tile, &sU[sg * 8u][0], 8u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NJ; ++j) {
            simdgroup_float8x8 k_tile;
            simdgroup_load(k_tile, &sK[0][j * 8u], DK);
            simdgroup_multiply_accumulate(S_reg[j], u_tile, k_tile, S_reg[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sr_seed = p.sr_salt ^ (L * 0x9E3779B9u) ^ (w_node * 0x165667B1u) ^ (as_type<uint>(gamma_w) * 0xC2B2AE35u);
    sr_seed ^= as_type<uint>(k_in[((ulong)(p.k_slot_base + w_node) * HK + hk) * DK + lane]) * 0x27D4EB2Du;
    sr_seed ^= as_type<uint>(u_in[((ulong)(p.u_slot_base + w_node) * HV + hv) * DV + dv_r]) * 0x85EBCA6Bu;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NJ; ++j) {
        const uint dk0 = j * 8u + fn;
        const uint cell_seed = sr_seed ^ (((hv * 131u + dv_r) * 257u + dk0) << 2u);
        const ushort4 b4 = gr_bf16x4_sr(float4(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1], 0.0f, 0.0f), cell_seed);
        *(device ushort2*)(state_out + st_row + dk0) = ushort2(b4.x, b4.y);
    }
})K",
             name, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, kSimdFrag);
}

std::string gdn_replay_conv(const std::string& name, const GdnRestShape& s) {
    check_layer(s, "gdn_replay_conv");
    return F(R"K(// The conv state after the first min(p.M, 16) path nodes (pr.path), in place. Same grid and bindings as the engine's replay
// prework; only for GDN_REPLAY_FLAG_CONV_STATE_ONLY (pr.flags is not read).
kernel void $(const device float* qkv_in [[buffer(0)]], const device float* conv_state_in [[buffer(2)]],
    device float* conv_state_out [[buffer(3)]], constant GdnPrepRt& p [[buffer(13)]], constant GdnReplayRt& pr [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = $u;
    uint c = tgid * DK + tid;   // Q heads, then K heads
    if (tgid >= 2u * HK) {
        const uint hv = tgid - 2u * HK;
        if (hv >= HV || tid >= DV) return;
        c = 2u * KEY + hv * DV + tid;
    }
    const uint M_len = min(p.M, 16u);
    float s0 = conv_state_in[c], s1 = conv_state_in[C + c], s2 = conv_state_in[2u * C + c];
    if (M_len >= 3u) {
        s0 = qkv_in[(ulong)pr.path[M_len - 3u] * C + c];
        s1 = qkv_in[(ulong)pr.path[M_len - 2u] * C + c];
        s2 = qkv_in[(ulong)pr.path[M_len - 1u] * C + c];
    } else if (M_len == 2u) {
        s0 = s2;
        s1 = qkv_in[(ulong)pr.path[0] * C + c];
        s2 = qkv_in[(ulong)pr.path[1] * C + c];
    } else if (M_len == 1u) {
        s0 = s1;
        s1 = s2;
        s2 = qkv_in[(ulong)pr.path[0] * C + c];
    }
    conv_state_out[c] = s0;
    conv_state_out[C + c] = s1;
    conv_state_out[2u * C + c] = s2;
})K",
             name, s.Hk, s.Dk, s.Hv, s.Dv, s.C(), s.Hk * s.Dk);
}

// ------------------------------------------------------------------------------------------------ library
std::string gdn_rest_name(int role, const GdnRestShape& s) {
    static const char* base[GR_COUNT] = {"g_gdn_pf_prework_f16", "g_gdn_pf_prework_f32", "g_gdn_conv_update", "g_gdn_rec_f16",
                                          "g_gdn_rec_f32", "g_gdn_gnorm_f16in", "g_gdn_gnorm_f32in", "g_gdn_wy_factor",
                                          "g_gdn_wy_rec", "g_gdn_wy_commit", "g_gdn_replay_conv"};
    check(role >= 0 && role < GR_COUNT, "gdn_rest_name role");
    return std::string(base[role]) + "_" + tag(s);
}

bool gdn_rest_supported(const GdnRestShape& s, std::string* why_not) {
    if (s.Hk > 0 && s.Hv > 0 && s.Hv % s.Hk == 0 && s.Dk == 128 && s.Dv > 0 && s.Dv <= 128 && s.Dv % 32 == 0 && s.KC == 4) return true;
    if (why_not != nullptr)
        *why_not = F("GDN templates need Hv % Hk == 0, Dk == 128, Dv a multiple of 32 up to 128 and conv width 4 (Hk=$ Hv=$ Dk=$ Dv=$ KC=$)",
                     s.Hk, s.Hv, s.Dk, s.Dv, s.KC);
    return false;
}

Library gdn_rest_library(const GdnRestShape& s, bool with_prelude, std::string* why_not) {
    if (!gdn_rest_supported(s, why_not)) return {};
    std::vector<std::pair<int, std::string>> ks;
    auto put = [&](int role, std::string code) { ks.emplace_back(role, std::move(code)); };
    put(GR_PREWORK_F16, gdn_prework_prefill(gdn_rest_name(GR_PREWORK_F16, s), s, true));
    put(GR_PREWORK_F32, gdn_prework_prefill(gdn_rest_name(GR_PREWORK_F32, s), s, false));
    put(GR_CONV_UPDATE, gdn_conv_update(gdn_rest_name(GR_CONV_UPDATE, s), s));
    put(GR_REC_F16, gdn_recurrence(gdn_rest_name(GR_REC_F16, s), s, true));
    put(GR_REC_F32, gdn_recurrence(gdn_rest_name(GR_REC_F32, s), s, false));
    put(GR_NORM_F16, gdn_gated_norm(gdn_rest_name(GR_NORM_F16, s), s, true));
    put(GR_NORM_F32, gdn_gated_norm(gdn_rest_name(GR_NORM_F32, s), s, false));
    put(GR_WY_FACTOR, gdn_wy_factor(gdn_rest_name(GR_WY_FACTOR, s), s));
    put(GR_WY_REC, gdn_wy_recurrence(gdn_rest_name(GR_WY_REC, s), s));
    put(GR_COMMIT, gdn_tree_wy_commit(gdn_rest_name(GR_COMMIT, s), s));
    put(GR_REPLAY_CONV, gdn_replay_conv(gdn_rest_name(GR_REPLAY_CONV, s), s));
    Library out;
    std::vector<std::string> parts;
    if (with_prelude) parts.push_back(prelude());
    parts.push_back(gdn_rest_helpers());
    for (auto& [role, code] : ks) {
        parts.push_back(std::move(code));
        out.kernels.push_back(gdn_rest_name(role, s));
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
