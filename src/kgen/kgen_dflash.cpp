// Kernel generator templates for the DFlash 2 drafter. See kgen_dflash.hpp.
#include "kgen_dflash.hpp"
#include "kgen_util.hpp"

#include <set>

namespace kgen {
using namespace kgen::util;

namespace {

constexpr uint32_t TG = 256;   // every drafter kernel here runs 256-thread threadgroups (8 simdgroups) unless noted

std::string indent(const std::vector<std::string>& lines, const std::string& ind) {
    std::vector<std::string> o;
    for (const auto& l : lines) o.push_back(ind + l);
    return join(o, "\n");
}

// Threadgroup sum of sq, then inv_rms = rsqrt(sum / float(p.D) + p.eps): D and eps stay run-time values.
std::string inv_rms_block() {
    return F(R"K(    sq = simd_sum(sq);
    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < $u) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];)K",
             TG / 32);
}

// One simdgroup per (head, row): RMSNorm of a D-wide head (weight applied directly), then full-dimension rotate-half
// RoPE at rope_pos. Uses lane, p.eps, rope_pos and neg_log2_theta from the enclosing kernel.
std::string norm_rope(uint32_t D, const std::string& src, const std::string& nw, const std::string& dst, const std::string& ind) {
    const uint32_t J = D / 32, HJ = J / 2;
    std::vector<std::string> o;
    for (uint32_t j = 0; j < J; ++j) o.push_back(F("float v$ = $[$u + lane];", j, src, 32 * j));
    std::string sq = F("v$ * v$", J - 1, J - 1);
    for (uint32_t j = J - 1; j-- > 0;) sq = F("fma(v$, v$, $)", j, j, sq);
    o.push_back("float sq = " + sq + ";");
    o.push_back(F("float inv_rms = rsqrt(simd_sum(sq) * (1.0f / $.0f) + p.eps);", D));
    for (uint32_t j = 0; j < J; ++j) o.push_back(F("v$ *= inv_rms * float($[$u + lane]);", j, nw, 32 * j));
    o.push_back("const float fpos = float(rope_pos);");
    for (uint32_t j = 0; j < HJ; ++j) {
        const std::string col = (j == 0) ? std::string("2u * lane") : F("2u * ($u + lane)", 32 * j);
        o.push_back(F("const float freq$ = exp2(neg_log2_theta * (float($) * (1.0f / $.0f)));", j, col, D));
        o.push_back(F("const float ang$ = fpos * freq$;", j, j));
        o.push_back(F("float c$;", j));
        o.push_back(F("const float s$ = sincos(ang$, c$);", j, j, j));
        o.push_back(F("const float r$ = fma(v$, c$, -v$ * s$);", j, j, j, j + HJ, j));
        o.push_back(F("const float r$ = fma(v$, c$,  v$ * s$);", j + HJ, j + HJ, j, j, j));
    }
    for (uint32_t j = 0; j < J; ++j) o.push_back(F("$[$u + lane] = half(r$);", dst, 32 * j, j));
    return indent(o, ind);
}

std::string v_copy(uint32_t D, const std::string& ind) {
    std::vector<std::string> o;
    for (uint32_t j = 0; j < D / 32; ++j) o.push_back(F("vdst[$u + lane] = half(vsrc[$u + lane]);", 32 * j, 32 * j));
    return indent(o, ind);
}

// ---- The drafter's 8-row Q4 tile: TN tiles of 8 weight rows (ids in orig_n[t]) against up to 8 X rows. Lane
// (fm, fn) owns weight row fm and X rows fn, fn + 1; simdgroup sg takes every 8th group of 64 K values. Needs
// constexpr KIN, KW, KG, TN and W, S, B, X, p.M in scope; leaves ct[TN][2].
std::string q4_prologue() {
    return R"K(    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * KIN;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * KIN;)K";
}

std::string q4_kloop(bool aligned, const std::string& ind) {
    const std::string w = aligned ? "*(const device uint2*)(W + ((ulong)n * KW + 8u * g + 2u * b) * 4u)"
                                  : "df_ld_u32x2(W, (ulong)n * KW + 8u * g + 2u * b)";
    const std::string s = aligned ? "((const device ushort*)S)[(ulong)n * KG + g]" : "df_ld_u16(S, (ulong)n * KG + g)";
    const std::string bb = aligned ? "((const device ushort*)B)[(ulong)n * KG + g]" : "df_ld_u16(B, (ulong)n * KG + g)";
    std::vector<std::string> o = {
        "for (uint g = sg; g < KG; g += 8u) {",
        "    uint2 wqs[TN];",
        "    float scs[TN], bis[TN];",
        std::string("    ") + U,
        "    for (uint t = 0u; t < TN; ++t) {",
        "        const uint n = orig_n[t];",
        "        wqs[t] = " + w + ";",
        "        scs[t] = bf16f(" + s + ");",
        "        bis[t] = bf16f(" + bb + ");",
        "    }",
        "    const uint kx = 64u * g + 16u * sb + 4u * se;",
        "    const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);",
        "    const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);",
        "    const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);",
        "    const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);",
        "    float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))",
        "             + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));",
        "    float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))",
        "             + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));",
    };
    for (int d : {2, 4, 16}) o.push_back(F("    s0 += simd_shuffle_xor(s0, $); s1 += simd_shuffle_xor(s1, $);", d, d));
    o.push_back("    simdgroup_half8x8 Bm[8];");
    const char* xyzw[4] = {"x", "y", "z", "w"};
    for (int j = 0; j < 4; ++j) {
        o.push_back(F("    Bm[$].thread_elements()[0] = a0.$; Bm[$].thread_elements()[1] = c0.$;", j, xyzw[j], j, xyzw[j]));
        o.push_back(F("    Bm[$].thread_elements()[0] = a1.$; Bm[$].thread_elements()[1] = c1.$;", j + 4, xyzw[j], j + 4, xyzw[j]));
    }
    for (const char* l : {"    #pragma clang loop unroll(full)",
                          "    for (uint t = 0u; t < TN; ++t) {",
                          "        const uint2 wq = wqs[t];",
                          "        const float sc = scs[t];",
                          "        const float bi = bis[t] - 1024.0f * sc;",
                          "        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);",
                          "        #pragma clang loop unroll(full)",
                          "        for (uint i = 0u; i < 2u; ++i) {",
                          "            const uint wv = (i == 0u) ? wq.x : wq.y;",
                          "            #pragma clang loop unroll(full)",
                          "            for (uint tt = 0u; tt < 4u; ++tt) {",
                          "                simdgroup_half8x8 A;",
                          "                const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);",
                          "                A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;",
                          "                simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);",
                          "            }",
                          "        }",
                          "        ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));",
                          "        ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));",
                          "    }",
                          "}"})
        o.push_back(l);
    return indent(o, ind);
}

std::string q4_args() {
    return "const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]], ";
}

// Q4 constants for an input width K: KIN, KW (32-bit words per row), KG (groups of 64 per row), TN.
std::string q4_consts(uint32_t K, uint32_t TN) { return F("constexpr uint KIN = $u, KW = $u, KG = $u, TN = $u;", K, K / 8, K / 64, TN); }

// The column loop of the conv epilogues: k0/k1 = stage-STAGE base taps + dynamic taps of column c's group.
std::string conv_taps(uint32_t stage, const std::string& row, const std::string& ind) {
    return indent({F("const uint g = c / GS;"),
                   F("const ulong dyn_base = ((ulong)$ * 4ul + $ul) * G;", row, 2 * stage),
                   F("const float k0 = float(base_k[$ + c]) + dyn[dyn_base + g];", F("$ul", 2 * stage) + " * D"),
                   F("const float k1 = float(base_k[$ + D + c]) + dyn[dyn_base + G + g];", F("$ul", 2 * stage) + " * D")},
                  ind);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ helpers
std::string dflash_helpers() {
    return R"K(struct DFlashNormParams { uint M; uint D; float eps; };
struct DFlashConvParams { uint M; uint D; uint group_size; uint stage; };
struct DFlashConvNormParams { uint M; uint D; uint group_size; uint stage; uint norm_row_start; float eps; };
struct DFlashSkNormParams { uint M; uint D; uint sk; float eps; };
struct DFlashSkConvNormParams { uint M; uint D; uint group_size; uint stage; uint norm_row_start; uint sk; float eps; };
struct DFlashKvWriteParams { uint M; uint Hkv; uint D; uint pos_start; uint window; float rope_theta; float eps; int rope_offset; };
struct DFlashQkvPrepParams { uint M; uint Hq; uint Hkv; uint D; uint pos_start; float rope_theta; float eps; int rope_offset; };
struct DFlashTopKParams { uint M; uint V; uint K; uint num_chunks; };
struct DFlashCaptureParams { uint M; uint D; uint num_targets; uint slot_idx; uint src_row_off; uint dst_row_off; };
struct DFlashHiddenProjParams { uint M; uint R; uint D; };
struct DFlashLogitCand { float val; uint id; };
struct DFlashLmHeadTopKParams { uint M; uint N; uint K_in; uint top_k; uint num_tgs; uint use_row_map; uint vocab_size; uint _pad; };
struct DFlashKernelProjConvParams { uint M; uint D; uint group_size; uint G; uint aligned_q4; uint _pad; };
struct DFlashQkvFusedParams { uint M; uint K_in; uint N_q; uint N_k; uint N_v; uint tiles_q; uint tiles_k; uint tiles_v; uint aligned_mask; uint _pad; };
struct DFlashOProjConvParams { uint M; uint D; uint K_in; uint group_size; uint stage; uint num_tiles; uint aligned_q4; uint _pad; };
struct DFlashSkConvAddParams { uint M; uint D; uint group_size; uint stage; uint sk; uint num_tiles; };
struct DFlashSkSqParams { uint M; uint D; uint sk; uint num_tiles; };
struct DFlashRmsNormApplyParams { uint M; uint D; uint num_tiles; uint norm_row_start; float eps; uint _pad; };
inline bool df_is_nan(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u; }
inline uint2 df_ld_u32x2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    return uint2(as_type<uint>(uchar4(*(const device packed_uchar4*)p)), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4))));
}
inline ushort df_ld_u16(const device uchar* base, ulong i) { return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (i << 1)))); }
// Candidate order: valid before invalid (id 0xFFFFFFFF), then higher value, then smaller id.
inline bool df_cand_better(float av, uint aid, float bv, uint bid) {
    const bool a_ok = (aid != 0xFFFFFFFFu), b_ok = (bid != 0xFFFFFFFFu);
    if (a_ok != b_ok) return a_ok;
    if (!a_ok) return false;
    return (av > bv) || (av == bv && aid < bid);
}
inline void df_bitonic_cas(thread float& v, thread uint& id, uint lane, uint stride, bool want_best_at_low) {
    const float pv = simd_shuffle_xor(v, ushort(stride));
    const uint pid = simd_shuffle_xor(id, ushort(stride));
    const bool is_low = ((lane & stride) == 0u);
    const bool take = (is_low == want_best_at_low) ? df_cand_better(pv, pid, v, id) : df_cand_better(v, id, pv, pid);
    if (take) { v = pv; id = pid; }
}
inline void df_warp_bitonic_sort32(thread float& v, thread uint& id, uint lane, bool descending) {
    df_bitonic_cas(v, id, lane, 1u, descending ? ((lane & 2u) == 0u) : ((lane & 2u) != 0u));
    const bool dir4 = descending ? ((lane & 4u) == 0u) : ((lane & 4u) != 0u);
    df_bitonic_cas(v, id, lane, 2u, dir4); df_bitonic_cas(v, id, lane, 1u, dir4);
    const bool dir8 = descending ? ((lane & 8u) == 0u) : ((lane & 8u) != 0u);
    df_bitonic_cas(v, id, lane, 4u, dir8); df_bitonic_cas(v, id, lane, 2u, dir8); df_bitonic_cas(v, id, lane, 1u, dir8);
    const bool dir16 = descending ? ((lane & 16u) == 0u) : ((lane & 16u) != 0u);
    df_bitonic_cas(v, id, lane, 8u, dir16); df_bitonic_cas(v, id, lane, 4u, dir16);
    df_bitonic_cas(v, id, lane, 2u, dir16); df_bitonic_cas(v, id, lane, 1u, dir16);
    df_bitonic_cas(v, id, lane, 16u, descending); df_bitonic_cas(v, id, lane, 8u, descending);
    df_bitonic_cas(v, id, lane, 4u, descending); df_bitonic_cas(v, id, lane, 2u, descending); df_bitonic_cas(v, id, lane, 1u, descending);
}
inline void df_warp_bitonic_merge32_desc(thread float& v, thread uint& id, uint lane) {
    df_bitonic_cas(v, id, lane, 16u, true); df_bitonic_cas(v, id, lane, 8u, true); df_bitonic_cas(v, id, lane, 4u, true);
    df_bitonic_cas(v, id, lane, 2u, true); df_bitonic_cas(v, id, lane, 1u, true);
}
)K";
}

// ------------------------------------------------------------------------------------------------ norms and reducers
std::string df_rmsnorm(const std::string& name, uint32_t D) {
    check(D % 4 == 0 && D / 4 <= 8 * TG, "df_rmsnorm");
    const uint32_t D4 = D / 4, IT = (D4 + TG - 1) / TG;
    const std::string guard = (D4 % TG != 0) ? "if (i < D4) " : "";
    return F(R"K(kernel void $(const device float* X [[buffer(0)]], const device half* W [[buffer(1)]], device half* Y [[buffer(2)]],
    constant DFlashNormParams& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint D = $u, D4 = $u, IT = $u;
    if (row >= p.M) return;
    const device float4* xr4 = (const device float4*)(X + (ulong)row * D);
    float4 xv[IT];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < IT; ++j) {
        const uint i = tid + $u * j;
        ${ const float4 v = xr4[i]; xv[j] = v; sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq)))); }
    }
$
    const device half4* w4 = (const device half4*)W;
    device half4* yr4 = (device half4*)(Y + (ulong)row * D);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < IT; ++j) {
        const uint i = tid + $u * j;
        $yr4[i] = half4(xv[j] * inv_rms * float4(w4[i]));
    }
})K",
             name, D, D4, IT, TG, guard, inv_rms_block(), TG, guard);
}

std::string df_sk_rmsnorm(const std::string& name, uint32_t D, uint32_t SK) {
    check(D % 4 == 0 && D / 4 <= 8 * TG && SK >= 1, "df_sk_rmsnorm");
    const uint32_t D4 = D / 4, IT = (D4 + TG - 1) / TG;
    const std::string guard = (D4 % TG != 0) ? "if (i < D4) " : "";
    return F(R"K(kernel void $(const device float* partY [[buffer(0)]], const device half* W [[buffer(1)]], device half* Y [[buffer(2)]],
    constant DFlashSkNormParams& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint D = $u, D4 = $u, IT = $u, SK = $u;
    if (row >= p.M) return;
    const ulong total4 = ((ulong)p.M * D) >> 2, row_off4 = ((ulong)row * D) >> 2;
    const device float4* p4 = (const device float4*)partY;
    float4 xv[IT];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < IT; ++j) {
        const uint i = tid + $u * j;
        ${
            float4 s = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < SK; ++k) s += p4[(ulong)k * total4 + row_off4 + i];
            xv[j] = s;
            sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
        }
    }
$
    const device half4* w4 = (const device half4*)W;
    device half4* yr4 = (device half4*)(Y + (ulong)row * D);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < IT; ++j) {
        const uint i = tid + $u * j;
        $yr4[i] = half4(xv[j] * inv_rms * float4(w4[i]));
    }
})K",
             name, D, D4, IT, SK, TG, guard, inv_rms_block(), TG, guard);
}

std::string df_rms_apply(const std::string& name, uint32_t D) {
    check(D > 0, "df_rms_apply");
    const uint32_t NT = (D + 31) / 32;
    const std::string guard = (D % TG != 0) ? "if (c < D) " : "";
    return F(R"K(kernel void $(const device float* H [[buffer(0)]], const device float* part_sq [[buffer(1)]], const device half* W [[buffer(2)]],
    device half* Y [[buffer(3)]], constant DFlashRmsNormApplyParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = $u, NT = $u;
    const uint dst_row = tgid.y, src_row = p.norm_row_start + dst_row;
    if (src_row >= p.M) return;
    const device float* psq = part_sq + (ulong)src_row * NT;
    float sq = 0.0f;
    for (uint i = tid; i < NT; i += $u) sq += psq[i];
$
    const uint c = tgid.x * $u + tid;
    $Y[(ulong)dst_row * D + c] = half(H[(ulong)src_row * D + c] * inv_rms * float(W[c]));
})K",
             name, D, NT, TG, inv_rms_block(), TG, guard);
}

std::string df_sk_sq(const std::string& name, uint32_t D, uint32_t SK) {
    check(D > 0 && SK >= 1, "df_sk_sq");
    const uint32_t NT = (D + 31) / 32;
    const std::string guard = (D % 32 != 0) ? "if (c < D) " : "";
    return F(R"K(kernel void $(const device float* partY [[buffer(0)]], device float* tmp_h [[buffer(1)]], device float* part_sq [[buffer(2)]],
    constant DFlashSkSqParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, NT = $u, SK = $u;
    const uint m = tgid.y * 8u + sg;
    if (m >= p.M || tgid.x >= NT) return;
    const ulong total = (ulong)p.M * D;
    const uint c = tgid.x * 32u + lane;
    float sq_lane = 0.0f;
    ${
        const ulong row_c = (ulong)m * D + c;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < SK; ++k) acc += partY[(ulong)k * total + row_c];
        tmp_h[row_c] = acc;
        sq_lane = acc * acc;
    }
    const float tile_sq = simd_sum(sq_lane);
    if (lane == 0u) part_sq[(ulong)m * NT + tgid.x] = tile_sq;
})K",
             name, D, NT, SK, guard);
}

std::string df_sk_conv_add(const std::string& name, uint32_t D, uint32_t gs, uint32_t SK) {
    check(gs > 0 && D % gs == 0 && SK >= 1, "df_sk_conv_add");
    const uint32_t NT = (D + 31) / 32;
    const std::string guard = (D % 32 != 0) ? "if (c < D) " : "";
    return F(R"K(kernel void $(const device float* partY [[buffer(0)]], const device float* dyn [[buffer(1)]], const device half* base_k [[buffer(2)]],
    device float* h [[buffer(3)]], device float* part_sq [[buffer(4)]], constant DFlashSkConvAddParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, G = $u, GS = $u, NT = $u, SK = $u;
    const uint n0 = tgid * 32u;
    if (n0 >= D || p.M == 0u || p.M > 8u) return;
    threadgroup float s_o[8][33];
    const ulong total = (ulong)p.M * D;
    const uint c = n0 + lane;
    if (sg < p.M) {
        float cur = 0.0f;
        ${
            const ulong row_c = (ulong)sg * D + c;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < SK; ++k) cur += partY[(ulong)k * total + row_c];
        }
        s_o[sg][lane] = cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        float sq_lane = 0.0f;
        ${
$
            const float cur = s_o[sg][lane];
            const float prev = (sg > 0u) ? s_o[sg - 1u][lane] : 0.0f;
            const ulong hoff = (ulong)sg * D + c;
            const float hnew = h[hoff] + fma(cur, k0, prev * k1);
            h[hoff] = hnew;
            sq_lane = hnew * hnew;
        }
        const float tile_sq = simd_sum(sq_lane);
        if (lane == 0u) part_sq[(ulong)sg * NT + tgid] = tile_sq;
    }
})K",
             name, D, D / gs, gs, NT, SK, guard, guard, conv_taps(1, "sg", "            "));
}

// ------------------------------------------------------------------------------------------------ conv without projection
std::string df_conv_prep(const std::string& name, uint32_t D, uint32_t gs) {
    check(D % 4 == 0 && gs % 4 == 0 && gs > 0 && D % gs == 0, "df_conv_prep");
    return F(R"K(kernel void $(const device half* x [[buffer(0)]], const device float* dyn [[buffer(1)]], const device half* base_k [[buffer(2)]],
    device half* y [[buffer(3)]], constant DFlashConvParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constexpr uint D = $u, D4 = $u, G = $u, GS4 = $u;
    const uint r = gid.y;
    if (r >= p.M) return;
    const ulong dyn_base = (ulong)r * 4ul * G;
    const uint c4 = gid.x;
    if (c4 >= D4) return;
    const uint g = c4 / GS4;
    const float d0 = dyn[dyn_base + g];
    const float d1 = dyn[dyn_base + G + g];
    const float4 k0 = float4(((const device half4*)base_k)[c4]) + d0;
    const float4 k1 = float4(((const device half4*)(base_k + D))[c4]) + d1;
    const float4 cur = float4(((const device half4*)(x + (ulong)r * D))[c4]);
    const float4 prev = (r > 0u) ? float4(((const device half4*)(x + (ulong)(r - 1u) * D))[c4]) : float4(0.0f);
    ((device half4*)(y + (ulong)r * D))[c4] = half4(fma(cur, k0, prev * k1));
})K",
             name, D, D / 4, D / gs, gs / 4);
}

std::string df_conv_fin_norm(const std::string& name, uint32_t D, uint32_t gs, uint32_t SK) {
    check(D % 4 == 0 && D / 4 <= 8 * TG && gs % 4 == 0 && gs > 0 && D % gs == 0, "df_conv_fin_norm");
    const uint32_t D4 = D / 4, IT = (D4 + TG - 1) / TG;
    const std::string guard = (D4 % TG != 0) ? "if (i < D4) " : "";
    std::string head, prm, src;
    if (SK == 0) {   // dflash_conv_finish_add_rmsnorm_f16: the conv input x is float [M, D]
        head = "const device float* x [[buffer(0)]]";
        prm = "DFlashConvNormParams";
        src = R"K(    const device float4* xr4 = (const device float4*)(x + (ulong)row * D);
    const device float4* xp4 = (const device float4*)((row > 0u) ? (x + (ulong)(row - 1u) * D) : x);)K";
    } else {         // dflash_sk_reduce_conv_fin_norm_f16: the conv input is the sum of SK partials [SK, M, D]
        head = "const device float* partY [[buffer(0)]]";
        prm = "DFlashSkConvNormParams";
        src = R"K(    const ulong total4 = ((ulong)p.M * D) >> 2, row_off4 = ((ulong)row * D) >> 2;
    const ulong prev_off4 = (row > 0u) ? (((ulong)(row - 1u) * D) >> 2) : 0ul;
    const device float4* p4 = (const device float4*)partY;)K";
    }
    const std::string conv_in = (SK == 0) ? std::string(R"K(            const float4 cur = xr4[i];
            const float4 prev = (row > 0u) ? xp4[i] : float4(0.0f);)K")
                                          : F(R"K(            float4 cur = float4(0.0f), prev = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < $u; ++k) {
                const ulong kbase = (ulong)k * total4;
                cur += p4[kbase + row_off4 + i];
                if (row > 0u) prev += p4[kbase + prev_off4 + i];
            })K",
                                              SK);
    return F(R"K(kernel void $($, const device float* dyn [[buffer(1)]], const device half* base_k [[buffer(2)]],
    device float* h [[buffer(3)]], const device half* norm_w [[buffer(4)]], device half* y [[buffer(5)]], constant $& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint D = $u, D4 = $u, IT = $u, G = $u, GS4 = $u;
    if (row >= p.M) return;
    const ulong dyn_base = ((ulong)row * 4ul + 2ul) * G;
$
    const device half4* bk04 = (const device half4*)(base_k + 2ul * D);
    const device half4* bk14 = (const device half4*)(base_k + 3ul * D);
    device float4* hr4 = (device float4*)(h + (ulong)row * D);
    const bool do_norm = (row >= p.norm_row_start);
    float4 hv[IT];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < IT; ++j) {
        const uint i = tid + $u * j;
        ${
            const uint g = i / GS4;
            const float d0 = dyn[dyn_base + g];
            const float d1 = dyn[dyn_base + G + g];
            const float4 k0 = float4(bk04[i]) + d0;
            const float4 k1 = float4(bk14[i]) + d1;
$
            const float4 hnew = hr4[i] + fma(cur, k0, prev * k1);
            hr4[i] = hnew;
            if (do_norm) { hv[j] = hnew; sq = fma(hnew.x, hnew.x, fma(hnew.y, hnew.y, fma(hnew.z, hnew.z, fma(hnew.w, hnew.w, sq)))); }
        }
    }
    if (!do_norm) return;
$
    const device half4* w4 = (const device half4*)norm_w;
    device half4* yr4 = (device half4*)(y + (ulong)(row - p.norm_row_start) * D);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < IT; ++j) {
        const uint i = tid + $u * j;
        $yr4[i] = half4(hv[j] * inv_rms * float4(w4[i]));
    }
})K",
             name, head, prm, D, D4, IT, D / gs, gs / 4, src, TG, guard, conv_in, inv_rms_block(), TG, guard);
}

// ------------------------------------------------------------------------------------------------ attention inputs
std::string df_qkv_prep(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh) {
    check(Dh == 128 && Hq > 0 && Hkv > 0, "df_qkv_prep (head_dim 128)");
    return F(R"K(kernel void $(const device float* q_proj [[buffer(0)]], const device float* k_proj [[buffer(1)]], const device float* v_proj [[buffer(2)]],
    const device half* q_norm [[buffer(3)]], const device half* k_norm [[buffer(4)]], device half* q_out [[buffer(5)]],
    device half* k_noise [[buffer(6)]], device half* v_noise [[buffer(7)]], constant DFlashQkvPrepParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HQ = $u, HKV = $u, D = $u;
    const uint r = tgid.y;
    const float neg_log2_theta = -log2(p.rope_theta);
    if (tgid.x < HQ) {
        const uint h = tgid.x;
        if (r >= 8u) return;
        device half* qdst = q_out + ((ulong)h * 8ul + r) * D;
        if (r >= p.M) {
            for (uint i = lane; i < D; i += 32u) qdst[i] = 0.0h;
            return;
        }
        const device float* qsrc = q_proj + ((ulong)r * HQ + h) * D;
        const int rope_pos = int(p.pos_start + r) + p.rope_offset;
$
    } else {
        const uint hkv = tgid.x - HQ;
        if (hkv >= HKV || r >= p.M) return;
        const ulong src_off = ((ulong)r * HKV + hkv) * D;
        const ulong dst_off = ((ulong)hkv * p.M + r) * D;
        const device float* ksrc = k_proj + src_off;
        const device float* vsrc = v_proj + src_off;
        device half* kdst = k_noise + dst_off;
        device half* vdst = v_noise + dst_off;
        const int rope_pos = int(p.pos_start + r) + p.rope_offset;
$
$
    }
})K",
             name, Hq, Hkv, Dh, norm_rope(Dh, "qsrc", "q_norm", "qdst", "        "), norm_rope(Dh, "ksrc", "k_norm", "kdst", "        "),
             v_copy(Dh, "        "));
}

std::string df_kv_write(const std::string& name, uint32_t Hkv, uint32_t Dh, uint32_t window) {
    check(Dh == 128 && Hkv > 0 && window > 0, "df_kv_write (head_dim 128)");
    const bool pow2 = (window & (window - 1)) == 0;
    return F(R"K(kernel void $(const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]], const device half* k_norm [[buffer(2)]],
    device half* k_ring [[buffer(3)]], device half* v_ring [[buffer(4)]], constant DFlashKvWriteParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HKV = $u, D = $u, WIN = $u;
    const uint hkv = tgid.x, r = tgid.y;
    if (hkv >= HKV || r >= p.M) return;
    const uint pos = p.pos_start + r;
    const uint slot = $;
    const int rope_pos = int(pos) + p.rope_offset;
    const ulong src_off = ((ulong)r * HKV + hkv) * D;
    const ulong dst_off = ((ulong)hkv * WIN + slot) * D;
    const device float* ksrc = k_proj + src_off;
    const device float* vsrc = v_proj + src_off;
    device half* kdst = k_ring + dst_off;
    device half* vdst = v_ring + dst_off;
    const float neg_log2_theta = -log2(p.rope_theta);
$
$
})K",
             name, Hkv, Dh, window, pow2 ? "pos & (WIN - 1u)" : "pos % WIN", norm_rope(Dh, "ksrc", "k_norm", "kdst", "    "),
             v_copy(Dh, "    "));
}

// ------------------------------------------------------------------------------------------------ capture, selector projection
std::string df_capture(const std::string& name, uint32_t D, uint32_t n_targets) {
    check(D % 4 == 0 && n_targets > 0, "df_capture");
    return F(R"K(kernel void $(const device float* src [[buffer(0)]], device half* dst [[buffer(1)]], constant DFlashCaptureParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    constexpr uint D = $u;
    constexpr ulong ROW = $ul;
    const uint r = gid.y, c = gid.x << 2;
    if (c >= D || r >= p.M) return;
    const ulong src_off = (ulong)(p.src_row_off + r) * D + c;
    const ulong dst_off = (ulong)(p.dst_row_off + r) * ROW + (ulong)p.slot_idx * D + c;
    const float4 raw = *(const device float4*)(src + src_off);
    const float4 clamped = clamp(raw, -65504.0f, 65504.0f);
    const float4 v = select(clamped, float4(0.0f), bool4(df_is_nan(raw.x), df_is_nan(raw.y), df_is_nan(raw.z), df_is_nan(raw.w)));
    *(device half4*)(dst + dst_off) = half4(v);
})K",
             name, D, static_cast<uint64_t>(n_targets) * D);
}

std::string df_hidden_proj(const std::string& name, uint32_t R, uint32_t D) {
    check(D % 8 == 0 && R > 0, "df_hidden_proj");
    return F(R"K(kernel void $(const device half* X [[buffer(0)]], const device half* W [[buffer(1)]], device half* Y [[buffer(2)]],
    constant DFlashHiddenProjParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint R = $u, D = $u, D8 = $u;
    const uint r_out = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (r_out >= R || m0 >= p.M) return;
    const uint tm = min(8u, p.M - m0);
    const device half* wr = W + (ulong)r_out * D;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < D8; i += 32u) {
        const uint k = i << 3;
        const float4 fw0 = float4(*(const device half4*)(wr + k)), fw1 = float4(*(const device half4*)(wr + k + 4u));
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) {
            if (m < tm) {
                const device half* xr = X + (ulong)(m0 + m) * D + k;
                const float4 fx0 = float4(*(const device half4*)(xr)), fx1 = float4(*(const device half4*)(xr + 4u));
                acc[m] = fma(fw0.x, fx0.x, fma(fw0.y, fx0.y, fma(fw0.z, fx0.z, fma(fw0.w, fx0.w, acc[m]))));
                acc[m] = fma(fw1.x, fx1.x, fma(fw1.y, fx1.y, fma(fw1.z, fx1.z, fma(fw1.w, fx1.w, acc[m]))));
            }
        }
    }
    for (uint m = 0u; m < tm; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) Y[(ulong)(m0 + m) * R + r_out] = half(sum);
    }
})K",
             name, R, D, D / 8);
}

// ------------------------------------------------------------------------------------------------ top-K merge
std::string df_topk_p2(const std::string& name, uint32_t K) {
    check(K >= 1 && K <= 32, "df_topk_p2 (K <= 32)");
    constexpr uint32_t SLOTS = 16;   // register path: up to SLOTS candidates per thread
    return F(R"K(kernel void $(const device DFlashLogitCand* part_cands [[buffer(0)]], device DFlashLogitCand* out_cands [[buffer(1)]],
    constant DFlashTopKParams& p [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint K = $u, SLOTS = $u;
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint total = p.num_chunks * K;
    const device DFlashLogitCand* src = part_cands + (ulong)row * total;
    threadgroup float sm_v[8][32];
    threadgroup uint sm_id[8][32];
    if (total <= SLOTS * $u) {
        float vals[SLOTS];
        uint ids[SLOTS];
        float my_v = -FLT_MAX;
        uint my_slot = 0u, my_id = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < SLOTS; ++i) {
            const uint pos = i * $u + tid;
            float v = -FLT_MAX;
            uint id = 0xFFFFFFFFu;
            if (pos < total) {
                DFlashLogitCand c = src[pos];
                if (is_finite(c.val) && c.id != 0xFFFFFFFFu) { v = c.val; id = c.id; }
            }
            vals[i] = v;
            ids[i] = id;
            if (id != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || v > my_v || (v == my_v && id < my_id))) { my_v = v; my_slot = i; my_id = id; }
        }
        for (uint k = 0u; k < K; ++k) {
            const bool my_ok = (my_id != 0xFFFFFFFFu);
            const bool any_ok = simd_any(my_ok);
            const float sg_v = any_ok ? simd_max(my_ok ? my_v : -FLT_MAX) : -INFINITY;
            const uint sg_id = any_ok ? simd_min((my_ok && my_v == sg_v) ? my_id : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            const uint sg_lane = any_ok ? simd_min((my_ok && my_v == sg_v && my_id == sg_id) ? lane : 32u) : 32u;
            if (lane == 0u) { sm_v[sg][k] = sg_v; sm_id[sg][k] = sg_id; }
            if (lane == sg_lane && sg_id != 0xFFFFFFFFu) {
                vals[my_slot] = -FLT_MAX;
                ids[my_slot] = 0xFFFFFFFFu;
                my_v = -FLT_MAX; my_slot = 0u; my_id = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < SLOTS; ++i) {
                    const float v = vals[i];
                    const uint id = ids[i];
                    if (id != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || v > my_v || (v == my_v && id < my_id))) { my_v = v; my_slot = i; my_id = id; }
                }
            }
        }
    } else {   // each simdgroup streams its share and keeps a running top 32, sorted descending, one entry per lane
        float run_v = -FLT_MAX;
        uint run_id = 0xFFFFFFFFu;
        for (uint base = sg * 32u; base < total; base += $u) {
            const uint pos = base + lane;
            float new_v = -FLT_MAX;
            uint new_id = 0xFFFFFFFFu;
            if (pos < total) {
                DFlashLogitCand c = src[pos];
                if (is_finite(c.val) && c.id != 0xFFFFFFFFu) { new_v = c.val; new_id = c.id; }
            }
            const bool new_ok = (new_id != 0xFFFFFFFFu);
            const bool any_new = simd_any(new_ok);
            const uint tail_id = simd_broadcast(run_id, ushort(K - 1u));
            const float tail_v = simd_broadcast(run_v, ushort(K - 1u));
            const bool top_full = (tail_id != 0xFFFFFFFFu);
            const float cmax = any_new ? simd_max(new_ok ? new_v : -FLT_MAX) : -FLT_MAX;
            if (any_new && (!top_full || cmax >= tail_v)) {
                df_warp_bitonic_sort32(new_v, new_id, lane, false);
                if (df_cand_better(new_v, new_id, run_v, run_id)) { run_v = new_v; run_id = new_id; }
                df_warp_bitonic_merge32_desc(run_v, run_id, lane);
            }
        }
        if (lane < K) {
            sm_v[sg][lane] = (run_id != 0xFFFFFFFFu) ? run_v : -INFINITY;
            sm_id[sg][lane] = run_id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mv_a[8];
        uint mi_a[8];
        float b_v = -FLT_MAX;
        uint b_s = 0u, b_i = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint pos = i * 32u + lane;
            float v = -FLT_MAX;
            uint id = 0xFFFFFFFFu;
            if (pos < 8u * K) {
                const uint s_idx = pos / K, k_idx = pos - s_idx * K;
                const float sv = sm_v[s_idx][k_idx];
                const uint si = sm_id[s_idx][k_idx];
                if (si != 0xFFFFFFFFu && is_finite(sv)) { v = sv; id = si; }
            }
            mv_a[i] = v;
            mi_a[i] = id;
            if (id != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || v > b_v || (v == b_v && id < b_i))) { b_v = v; b_s = i; b_i = id; }
        }
        device DFlashLogitCand* dst = out_cands + (ulong)row * K;
        for (uint k = 0u; k < K; ++k) {
            const bool b_ok = (b_i != 0xFFFFFFFFu);
            const bool any_ok = simd_any(b_ok);
            const float wv = any_ok ? simd_max(b_ok ? b_v : -FLT_MAX) : -INFINITY;
            const uint wid = any_ok ? simd_min((b_ok && b_v == wv) ? b_i : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            const uint wlane = any_ok ? simd_min((b_ok && b_v == wv && b_i == wid) ? lane : 32u) : 32u;
            if (lane == 0u) dst[k] = DFlashLogitCand{wv, wid};
            if (lane == wlane && wid != 0xFFFFFFFFu) {
                mv_a[b_s] = -FLT_MAX;
                mi_a[b_s] = 0xFFFFFFFFu;
                b_v = -FLT_MAX; b_s = 0u; b_i = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const float v = mv_a[i];
                    const uint id = mi_a[i];
                    if (id != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || v > b_v || (v == b_v && id < b_i))) { b_v = v; b_s = i; b_i = id; }
                }
            }
        }
    }
})K",
             name, K, SLOTS, TG, TG, TG);
}

// ------------------------------------------------------------------------------------------------ fused Q4 GEMMs
std::string df_kp_conv_prep(const std::string& name, uint32_t D, uint32_t gs, bool aligned) {
    check(D % 64 == 0 && gs > 0 && D % gs == 0, "df_kp_conv_prep");
    const uint32_t G = D / gs;
    // Conv prepare over the threadgroup's 2 groups: one simdgroup per row when 2 groups are 32 columns.
    const std::string fast = R"K(        const uint m = sg;
        if (m < p.M) {
            const uint grp_loc = lane >> 4;
            const uint c = c_start + lane;
            const float k0 = float(base_k[c]) + s_dyn[grp_loc][0][m];
            const float k1 = float(base_k[D + c]) + s_dyn[grp_loc][1][m];
            const float cur = float(X[(ulong)m * D + c]);
            const float prev = (m > 0u) ? float(X[(ulong)(m - 1u) * D + c]) : 0.0f;
            Y[(ulong)m * D + c] = half(fma(cur, k0, prev * k1));
        })K";
    const std::string general = R"K(        const uint c_end = min(D, (g0 + 2u) * GS);
        const uint n_ch = c_end - c_start;
        const uint total_el = p.M * n_ch;
        for (uint idx = tid; idx < total_el; idx += 256u) {
            const uint m = idx / n_ch;
            const uint c = c_start + (idx - m * n_ch);
            const uint grp_loc = (c / GS) - g0;
            const float k0 = float(base_k[c]) + s_dyn[grp_loc][0][m];
            const float k1 = float(base_k[D + c]) + s_dyn[grp_loc][1][m];
            const float cur = float(X[(ulong)m * D + c]);
            const float prev = (m > 0u) ? float(X[(ulong)(m - 1u) * D + c]) : 0.0f;
            Y[(ulong)m * D + c] = half(fma(cur, k0, prev * k1));
        })K";
    // D % 64 == 0 makes G even for gs == 16, so every threadgroup's 2 groups are 32 whole columns.
    const std::string epi = "    {\n" + (gs == 16 ? fast : general) + "\n    }";
    return F(R"K(kernel void $($const device half* base_k [[buffer(3)]], const device half* X [[buffer(4)]],
    device float* dyn_out [[buffer(5)]], device half* Y [[buffer(6)]], constant DFlashKernelProjConvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, G = $u, GS = $u;
    $
    const uint g0 = tgid * 2u;
    if (g0 >= G || p.M == 0u || p.M > 8u) return;
$
    const uint fm_grp = g0 + (fm >> 2), fm_st = fm & 3u;
    uint orig_n[TN];
    orig_n[0] = (fm_grp < G) ? (fm_st * G + fm_grp) : 0u;
    float ct[TN][2];
    ct[0][0] = 0.0f; ct[0][1] = 0.0f;
$
    threadgroup float red[8][8][9];
    threadgroup float s_dyn[2][2][8];
    red[sg][fm][fn] = ct[0][0];
    red[sg][fm][fn + 1u] = ct[0][1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint row_slot = tid >> 3, m = tid & 7u, grp_loc = row_slot >> 2, st_tap = row_slot & 3u, grp = g0 + grp_loc;
        if (m < p.M && grp < G) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][row_slot][m];
            dyn_out[(ulong)m * (4ul * G) + (ulong)st_tap * G + grp] = acc;
            if (st_tap < 2u) s_dyn[grp_loc][st_tap][m] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c_start = g0 * GS;
$
})K",
             name, q4_args(), D, G, gs, q4_consts(D, 1), q4_prologue(), q4_kloop(aligned, "    "), epi);
}

std::string df_qkv_fused(const std::string& name, uint32_t Nq, uint32_t Nk, uint32_t Nv, uint32_t K, bool aligned) {
    check(K % 64 == 0 && Nk > 0 && Nv > 0, "df_qkv_fused");
    const uint32_t TQ = (Nq + 31) / 32, TK = (Nk + 31) / 32, TV = (Nv + 31) / 32;
    std::string sel;
    if (Nq > 0) {
        sel = R"K(    if (tgid < TQ) {
        W = Wq; S = Sq; B = Bq; Y = Yq; n0 = tgid * 32u; N_cur = NQ;
    } else if (tgid < TQ + TK) {)K";
    } else {
        sel = "    if (tgid < TK) {";
    }
    sel += R"K(
        W = Wk; S = Sk; B = Bk; Y = Yk; n0 = (tgid - TQ) * 32u; N_cur = NK;
    } else {
        const uint tv = tgid - TQ - TK;
        if (tv >= TV) return;
        W = Wv; S = Sv; B = Bv; Y = Yv; n0 = tv * 32u; N_cur = NV;
    })K";
    return F(R"K(kernel void $(const device uchar* Wq [[buffer(0)]], const device uchar* Sq [[buffer(1)]], const device uchar* Bq [[buffer(2)]],
    const device uchar* Wk [[buffer(3)]], const device uchar* Sk [[buffer(4)]], const device uchar* Bk [[buffer(5)]],
    const device uchar* Wv [[buffer(6)]], const device uchar* Sv [[buffer(7)]], const device uchar* Bv [[buffer(8)]],
    const device half* X [[buffer(9)]], device float* Yq [[buffer(10)]], device float* Yk [[buffer(11)]], device float* Yv [[buffer(12)]],
    constant DFlashQkvFusedParams& p [[buffer(13)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    $
    constexpr uint NQ = $u, NK = $u, NV = $u, TQ = $u, TK = $u, TV = $u;
    if (p.M == 0u || p.M > 8u) return;
    const device uchar* W;
    const device uchar* S;
    const device uchar* B;
    device float* Y;
    uint n0, N_cur;
$
    if (n0 >= N_cur) return;
$
    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { const uint gn = n0 + 8u * t + fm; orig_n[t] = (gn < N_cur) ? gn : 0u; }
    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }
$
    threadgroup float red[8][TN][8][9];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        const uint gn = n0 + lane;
        if (gn < N_cur) {
            const uint t_col = lane >> 3, r_col = lane & 7u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][sg];
            Y[(ulong)sg * N_cur + gn] = acc;
        }
    }
})K",
             name, q4_consts(K, 4), Nq, Nk, Nv, TQ, TK, TV, sel, q4_prologue(), q4_kloop(aligned, "    "));
}

std::string df_oproj_conv_add(const std::string& name, uint32_t D, uint32_t K, uint32_t gs, bool aligned) {
    check(K % 64 == 0 && gs > 0 && D % gs == 0, "df_oproj_conv_add");
    const uint32_t NT = (D + 31) / 32;
    const std::string guard = (D % 32 != 0) ? "if (c < D) " : "";
    return F(R"K(kernel void $($const device half* X [[buffer(3)]], const device float* dyn [[buffer(4)]],
    const device half* base_k [[buffer(5)]], device float* h [[buffer(6)]], device float* part_sq [[buffer(7)]],
    constant DFlashOProjConvParams& p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    $
    constexpr uint D = $u, G = $u, GS = $u, NT = $u;
    const uint n0 = tgid * 32u;
    if (n0 >= D || p.M == 0u || p.M > 8u) return;
$
    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { const uint gn = n0 + 8u * t + fm; orig_n[t] = (gn < D) ? gn : 0u; }
    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }
$
    threadgroup float red[8][TN][8][9];
    threadgroup float s_o[8][33];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = n0 + lane;
    if (sg < p.M) {
        float o_val = 0.0f;
        ${
            const uint t_col = lane >> 3, r_col = lane & 7u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) o_val += red[k][t_col][r_col][sg];
        }
        s_o[sg][lane] = o_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        float sq_lane = 0.0f;
        ${
$
            const float cur = s_o[sg][lane];
            const float prev = (sg > 0u) ? s_o[sg - 1u][lane] : 0.0f;
            const ulong hoff = (ulong)sg * D + c;
            const float hnew = h[hoff] + fma(cur, k0, prev * k1);
            h[hoff] = hnew;
            sq_lane = hnew * hnew;
        }
        const float tile_sq = simd_sum(sq_lane);
        if (lane == 0u) part_sq[(ulong)sg * NT + tgid] = tile_sq;
    }
})K",
             name, q4_args(), q4_consts(K, 4), D, D / gs, gs, NT, q4_prologue(), q4_kloop(aligned, "    "), guard, guard,
             conv_taps(1, "sg", "            "));
}

std::string df_lmhead_topk_p1(const std::string& name, uint32_t K, uint32_t top_k, bool aligned) {
    check(K % 64 == 0 && top_k >= 1 && top_k <= 32, "df_lmhead_topk_p1");
    return F(R"K(kernel void $($const device half* X [[buffer(3)]], const device uint* row_map [[buffer(4)]],
    device DFlashLogitCand* part_cands [[buffer(5)]], constant DFlashLmHeadTopKParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    $
    constexpr uint TOPK = $u;
    if (tgid >= p.num_tgs || p.M == 0u || p.M > 8u) return;
    const uint total_tiles = (p.N + 31u) >> 5;
    const uint G_act = min(p.num_tgs, total_tiles);
    if (tgid >= G_act) {
        if (sg < p.M && lane < TOPK) part_cands[((ulong)sg * p.num_tgs + tgid) * TOPK + lane] = DFlashLogitCand{-INFINITY, 0xFFFFFFFFu};
        return;
    }
    const uint q_t = total_tiles / G_act, r_t = total_tiles - q_t * G_act;
    const uint t0 = tgid * q_t + min(tgid, r_t), t1 = t0 + q_t + ((tgid < r_t) ? 1u : 0u);
$
    threadgroup float red[8][TN][8][9];
    threadgroup float tg_tv[8][32];
    threadgroup uint tg_ti[8][32];
    tg_tv[sg][lane] = -FLT_MAX;
    tg_ti[sg][lane] = 0xFFFFFFFFu;
    for (uint tile = t0; tile < t1; ++tile) {
        const uint n0 = tile * 32u;
        uint orig_n[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint gn_loc = n0 + 8u * t + fm;
            const uint rn = (gn_loc < p.N) ? ((p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc) : 0u;
            orig_n[t] = (gn_loc < p.N && rn < p.vocab_size) ? rn : 0u;
        }
        float ct[TN][2];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }
$
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < p.M) {
            const uint t_col = lane >> 3, r_col = lane & 7u, gn_loc = n0 + lane;
            float new_v = -FLT_MAX;
            uint new_id = 0xFFFFFFFFu;
            if (gn_loc < p.N) {
                const uint real_id = (p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc;
                if (real_id < p.vocab_size) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][sg];
                    if (is_finite(acc)) { new_v = acc; new_id = real_id; }
                }
            }
            const bool new_ok = (new_id != 0xFFFFFFFFu);
            const bool any_valid = simd_any(new_ok);
            const bool top_full = (tg_ti[sg][TOPK - 1u] != 0xFFFFFFFFu);
            const float thresh = tg_tv[sg][TOPK - 1u];
            const float chunk_max = any_valid ? simd_max(new_ok ? new_v : -FLT_MAX) : -FLT_MAX;
            if (any_valid && (!top_full || chunk_max >= thresh)) {
                float cur_v = tg_tv[sg][lane];
                uint cur_id = tg_ti[sg][lane];
                df_warp_bitonic_sort32(new_v, new_id, lane, false);
                if (df_cand_better(new_v, new_id, cur_v, cur_id)) { cur_v = new_v; cur_id = new_id; }
                df_warp_bitonic_merge32_desc(cur_v, cur_id, lane);
                tg_tv[sg][lane] = cur_v;
                tg_ti[sg][lane] = cur_id;
            }
        }
        if (tile + 1u < t1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg < p.M && lane < TOPK) {
        const uint oid = tg_ti[sg][lane];
        const float ov = (oid != 0xFFFFFFFFu) ? tg_tv[sg][lane] : -INFINITY;
        part_cands[((ulong)sg * p.num_tgs + tgid) * TOPK + lane] = DFlashLogitCand{ov, oid};
    }
})K",
             name, q4_args(), q4_consts(K, 4), top_k, q4_prologue(), q4_kloop(aligned, "        "));
}

// ------------------------------------------------------------------------------------------------ library
uint32_t df_fc_sk(const DflashShapes& s) { return (s.n_targets * s.H >= 12288u) ? 8u : 2u; }
uint32_t df_down_sk(const DflashShapes& s) { return (s.I >= 12288u) ? 8u : 2u; }

std::string df_name(int role, const DflashShapes& s) {
    const uint32_t fc = df_fc_sk(s), dn = df_down_sk(s), H = s.H, gs = s.gs, Nq = s.Hq * s.Dh, Nkv = s.Hkv * s.Dh;
    const char* al = (role >= DF_KP_CONV_A16 && (role - DF_KP_CONV_A16) % 2 == 0) ? "_a16" : "_u";
    switch (role) {
        case DF_RMSNORM: return F("g_df_rmsnorm_d$", H);
        case DF_RMS_APPLY: return F("g_df_rms_apply_d$", H);
        case DF_SK_SQ_FC: return F("g_df_sk_sq_d$_sk$", H, fc);
        case DF_SK_SQ_2: return F("g_df_sk_sq_d$_sk2", H);
        case DF_SK_CONV_ADD: return F("g_df_sk_conv_add_d$_g$_sk$", H, gs, dn);
        case DF_SK_RMSNORM_FC: return F("g_df_sk_rmsnorm_d$_sk$", H, fc);
        case DF_SK_RMSNORM_2: return F("g_df_sk_rmsnorm_d$_sk2", H);
        case DF_CONV_PREP: return F("g_df_conv_prep_d$_g$", H, gs);
        case DF_CONV_FIN_NORM: return F("g_df_conv_fin_norm_d$_g$", H, gs);
        case DF_SK_CONV_FIN_NORM: return F("g_df_sk_conv_fin_norm_d$_g$_sk$", H, gs, dn);
        case DF_QKV_PREP: return F("g_df_qkv_prep_q$_kv$_d$", s.Hq, s.Hkv, s.Dh);
        case DF_KV_WRITE: return F("g_df_kv_write_kv$_d$_w$", s.Hkv, s.Dh, s.window);
        case DF_CAPTURE: return F("g_df_capture_d$_t$", H, s.n_targets);
        case DF_HIDDEN_PROJ: return F("g_df_hidden_proj_r$_d$", s.R, H);
        case DF_TOPK_P2: return F("g_df_topk_p2_k$", s.top_k);
        case DF_KP_CONV_A16: case DF_KP_CONV_U: return F("g_df_kp_conv_d$_g$$", H, gs, al);
        case DF_QKV_A16: case DF_QKV_U: return F("g_df_qkv_n$_$_$_k$$", Nq, Nkv, Nkv, H, al);
        case DF_KV_A16: case DF_KV_U: return F("g_df_qkv_n0_$_$_k$$", Nkv, Nkv, H, al);
        case DF_OPROJ_A16: case DF_OPROJ_U: return F("g_df_oproj_conv_n$_k$_g$$", H, Nq, gs, al);
        case DF_LMH_TOPK_A16: case DF_LMH_TOPK_U: return F("g_df_lmh_topk_k$_t$$", H, s.top_k, al);
        default: break;
    }
    throw std::invalid_argument("kgen: unknown DFlash role");
}

bool dflash_supported(const DflashShapes& s, std::string* why_not) {
    const char* bad = nullptr;
    if (s.H == 0 || s.H % 64 != 0) bad = "hidden size must be a positive multiple of 64";
    else if (s.H / 4 > 8 * TG) bad = "hidden size above 8192 (register norms)";
    else if (s.gs == 0 || s.gs % 4 != 0 || s.H % s.gs != 0) bad = "conv group size must divide the hidden size and be a multiple of 4";
    else if (s.Dh != 128) bad = "head_dim must be 128";
    else if (s.Hq == 0 || s.Hkv == 0 || (s.Hq * s.Dh) % 64 != 0) bad = "bad head counts";
    else if (s.window == 0 || s.n_targets == 0 || s.R == 0) bad = "window, target count and selector rank must be positive";
    else if (s.top_k == 0 || s.top_k > 32) bad = "top_k must be 1..32";
    if (bad != nullptr && why_not != nullptr) *why_not = bad;
    return bad == nullptr;
}

Library dflash_library(const DflashShapes& s, std::string* why_not) {
    if (!dflash_supported(s, why_not)) return {};
    const uint32_t fc = df_fc_sk(s), dn = df_down_sk(s), Nq = s.Hq * s.Dh, Nkv = s.Hkv * s.Dh;
    Library out;
    std::vector<std::string> parts = {prelude(), dflash_helpers()};
    std::set<std::string> seen;
    for (int role = 0; role < DF_COUNT; ++role) {
        const std::string n = df_name(role, s);
        if (!seen.insert(n).second) continue;   // fc split-K 2 has the same kernel as the 1-row case
        const bool al = (role >= DF_KP_CONV_A16) && (role - DF_KP_CONV_A16) % 2 == 0;
        std::string code;
        switch (role) {
            case DF_RMSNORM: code = df_rmsnorm(n, s.H); break;
            case DF_RMS_APPLY: code = df_rms_apply(n, s.H); break;
            case DF_SK_SQ_FC: code = df_sk_sq(n, s.H, fc); break;
            case DF_SK_SQ_2: code = df_sk_sq(n, s.H, 2); break;
            case DF_SK_CONV_ADD: code = df_sk_conv_add(n, s.H, s.gs, dn); break;
            case DF_SK_RMSNORM_FC: code = df_sk_rmsnorm(n, s.H, fc); break;
            case DF_SK_RMSNORM_2: code = df_sk_rmsnorm(n, s.H, 2); break;
            case DF_CONV_PREP: code = df_conv_prep(n, s.H, s.gs); break;
            case DF_CONV_FIN_NORM: code = df_conv_fin_norm(n, s.H, s.gs, 0); break;
            case DF_SK_CONV_FIN_NORM: code = df_conv_fin_norm(n, s.H, s.gs, dn); break;
            case DF_QKV_PREP: code = df_qkv_prep(n, s.Hq, s.Hkv, s.Dh); break;
            case DF_KV_WRITE: code = df_kv_write(n, s.Hkv, s.Dh, s.window); break;
            case DF_CAPTURE: code = df_capture(n, s.H, s.n_targets); break;
            case DF_HIDDEN_PROJ: code = df_hidden_proj(n, s.R, s.H); break;
            case DF_TOPK_P2: code = df_topk_p2(n, s.top_k); break;
            case DF_KP_CONV_A16: case DF_KP_CONV_U: code = df_kp_conv_prep(n, s.H, s.gs, al); break;
            case DF_QKV_A16: case DF_QKV_U: code = df_qkv_fused(n, Nq, Nkv, Nkv, s.H, al); break;
            case DF_KV_A16: case DF_KV_U: code = df_qkv_fused(n, 0, Nkv, Nkv, s.H, al); break;
            case DF_OPROJ_A16: case DF_OPROJ_U: code = df_oproj_conv_add(n, s.H, Nq, s.gs, al); break;
            case DF_LMH_TOPK_A16: case DF_LMH_TOPK_U: code = df_lmhead_topk_p1(n, s.H, s.top_k, al); break;
            default: break;
        }
        parts.push_back(code);
        out.kernels.push_back(n);
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
