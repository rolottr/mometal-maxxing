// Kernel generator templates. See kgen.hpp.
#include "kgen.hpp"
#include "kgen_util.hpp"

#include <set>
#include <stdexcept>
#include <type_traits>

namespace kgen {
using namespace kgen::util;

std::string prelude() {
    return R"K(#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
inline float bf16f(ushort b) { return as_type<float>(uint(b) << 16); }
inline half clamp_h(float x) { return half(clamp(x, -65504.0f, 65504.0f)); }
inline half4 clamp_h4(float4 x) { return half4(clamp(x, float4(-65504.0f), float4(65504.0f))); }
inline float silu(float x) { return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f; }
inline float sigmoid(float x) { if (x <= -80.0f) return 0.0f; if (x >= 80.0f) return 1.0f; return 1.0f / (1.0f + exp(-x)); }
inline float softplus(float x) { return (x > 20.0f) ? x : log(1.0f + exp(x)); }
inline bool is_finite(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }
struct ArgmaxOut { uint idx; float val; };
struct QmmParams { uint M; uint N; uint K; uint add_residual; };
struct NormRt { uint N; float eps; };
struct QmmSkParams { uint M; uint N; uint K; uint add_residual; uint sk; };
)K";
}

// ------------------------------------------------------------------------------------------------ 8-row GEMM
std::string gemm_q4(const GemmQ4& g) {
    std::vector<uint32_t> segs = g.segs.empty() ? std::vector<uint32_t>{g.N} : g.segs;
    const uint32_t NW = g.NW, TN = g.TN, KS = g.KS, SK = g.SK, K = g.K, N = g.N;
    bool segs_ok = true;
    for (uint32_t n : segs) segs_ok = segs_ok && (n % (8 * TN) == 0);
    check(g.M == 8 && segs_ok && K % 64 == 0 && (segs.size() == 1 || (NW == 1 && SK == 1)), "gemm_q4");
    const bool multi = segs.size() > 1;
    const uint32_t G = K / 64, KW = K / 8;
    std::vector<std::string> o;
    const std::string yt = (g.epi == "swiglu") ? "half" : "float";
    if (multi) {
        const uint32_t ns = static_cast<uint32_t>(segs.size());
        std::string args;
        for (uint32_t j = 0; j < ns; ++j)
            args += F("const device uchar* WA$ [[buffer($)]], const device uchar* SA$ [[buffer($)]], const device uchar* BA$ [[buffer($)]], ",
                      j, 3 * j, j, 3 * j + 1, j, 3 * j + 2);
        args += F("const device half* X [[buffer($)]], ", 3 * ns);
        for (uint32_t j = 0; j < ns; ++j) args += F("device float* YA$ [[buffer($)]], ", j, 3 * ns + 1 + j);
        o.push_back("kernel void " + g.name + "(" + args);
    } else {
        std::string kp = g.rt_k ? F("constant uint& k_rt [[buffer($)]], ", 3 * NW + 2) : std::string();
        if (g.epi == "argmax")
            kp = F("device ArgmaxOut* parts [[buffer($)]], constant QmmParams& p [[buffer($)]], ", 3 * NW + 2, 3 * NW + 3) +
                 "uint3 n_tg [[threadgroups_per_grid]], ";
        o.push_back(F("kernel void $($const device half* X [[buffer($)]], device $* Y [[buffer($)]], $", g.name, wargs(NW), 3 * NW, yt,
                      3 * NW + 1, kp));
    }
    o.push_back("    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], "
                "uint sg [[simdgroup_index_in_threadgroup]]) {");
    if (g.rt_k) {
        o.push_back(F("    constexpr uint N = $u, TN = $u, KS = $u;", N, TN, KS));
        o.push_back("    const uint K = k_rt, KW = K >> 3, G = K >> 6;");
    } else if (multi) {
        o.push_back(F("    constexpr uint K = $u, KW = $u, G = $u, TN = $u, KS = $u;", K, KW, G, TN, KS));
        o.push_back("    uint tx = tgid.x;");
        o.push_back(F("    const device uchar *W0 = WA0, *S0 = SA0, *B0 = BA0; device float* Y = YA0; uint N = $u;", segs[0]));
        uint32_t before = 0;
        for (size_t j = 1; j < segs.size(); ++j) {
            before += segs[j - 1];
            const uint32_t t_before = before / (8 * TN);
            o.push_back(F("    if (tgid.x >= $u) { tx = tgid.x - $u; W0 = WA$; S0 = SA$; B0 = BA$; Y = YA$; N = $u; }", t_before, t_before, j, j,
                          j, j, segs[j]));
        }
    } else {
        o.push_back(F("    constexpr uint N = $u, K = $u, KW = $u, G = $u, TN = $u, KS = $u;", N, K, KW, G, TN, KS));
    }
    o.push_back(F("    threadgroup float red[$][KS][TN][$];", NW, g.red_pad));
    o.push_back(F("    const uint n0 = $ * (8u * TN);", multi ? "tx" : "tgid.x"));
    o.push_back("    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;");
    o.push_back("    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;");
    o.push_back("    const device half* xr0 = X + fn * K;");
    o.push_back("    const device half* xr1 = X + (fn + 1u) * K;");
    for (uint32_t w = 0; w < NW; ++w) {
        o.push_back(F("    float acc$[TN][2];", w));
        o.push_back(F("    for (uint t = 0u; t < TN; t++) { acc$[t][0] = 0.0f; acc$[t][1] = 0.0f; }", w, w));
    }
    const std::string start = SK > 1 ? "tgid.z * KS + sg" : "sg";
    const std::string stride = SK > 1 ? F("$u * KS", SK) : "KS";
    o.push_back(F("    for (uint g = $; g < G; g += $) {", start, stride));
    for (uint32_t w = 0; w < NW; ++w) o.push_back(F("        uint2 wq$[TN]; float sc$[TN], bi$[TN];", w, w, w));
    o.push_back("        #pragma clang loop unroll(full)");
    o.push_back("        for (uint t = 0u; t < TN; t++) {");
    o.push_back("            const uint n = n0 + 8u * t + fm;");
    for (uint32_t w = 0; w < NW; ++w) {
        const std::string wp = F("W$ + ((ulong)n * KW + 8u * g + 2u * b) * 4u", w);
        if (g.aligned) {
            o.push_back(F("            wq$[t] = *(const device uint2*)($);", w, wp));
        } else {
            o.push_back(F("            { const device uchar* p = $;", wp));
            o.push_back(F("              wq$[t] = uint2(as_type<uint>(uchar4(*(const device packed_uchar4*)p)), "
                          "as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)))); }",
                          w));
        }
        o.push_back(F("            sc$[t] = bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(S$ + ((ulong)n * G + g) * 2u))));", w, w));
        o.push_back(F("            bi$[t] = bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(B$ + ((ulong)n * G + g) * 2u))));", w, w));
    }
    o.push_back("        }");
    o.push_back("        const uint kx = 64u * g + 16u * sb + 4u * se;");
    o.push_back("        half4 a0 = *(const device half4*)(xr0 + kx), a1 = *(const device half4*)(xr0 + kx + 8u);");
    o.push_back("        half4 c0 = *(const device half4*)(xr1 + kx), c1 = *(const device half4*)(xr1 + kx + 8u);");
    const char* sv[2][3] = {{"s0", "a0", "a1"}, {"s1", "c0", "c1"}};
    for (auto& r : sv) {
        o.push_back(F("        float $ = (float($.x) + float($.y)) + (float($.z) + float($.w))", r[0], r[1], r[1], r[1], r[1]));
        o.push_back(F("                 + (float($.x) + float($.y)) + (float($.z) + float($.w));", r[2], r[2], r[2], r[2]));
    }
    for (int d : {2, 4, 16}) o.push_back(F("        s0 += simd_shuffle_xor(s0, $); s1 += simd_shuffle_xor(s1, $);", d, d));
    o.push_back("        simdgroup_half8x8 Bm[8];");
    const char* xyzw[4] = {"x", "y", "z", "w"};
    for (int j = 0; j < 4; ++j) {
        o.push_back(F("        Bm[$].thread_elements()[0] = a0.$; Bm[$].thread_elements()[1] = c0.$;", j, xyzw[j], j, xyzw[j]));
        o.push_back(F("        Bm[$].thread_elements()[0] = a1.$; Bm[$].thread_elements()[1] = c1.$;", j + 4, xyzw[j], j + 4, xyzw[j]));
    }
    o.push_back("        #pragma clang loop unroll(full)");
    o.push_back("        for (uint t = 0u; t < TN; t++) {");
    for (uint32_t w = 0; w < NW; ++w) {
        o.push_back("            {");
        o.push_back(F("                uint2 wq = wq$[t]; float sc = sc$[t]; float bi = bi$[t] - 1024.0f * sc;", w, w, w));
        o.push_back("                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);");
        o.push_back("                #pragma clang loop unroll(full)");
        o.push_back("                for (uint i = 0u; i < 2u; i++) {");
        o.push_back("                    uint wv = (i == 0u) ? wq.x : wq.y;");
        o.push_back("                    #pragma clang loop unroll(full)");
        o.push_back("                    for (uint tt = 0u; tt < 4u; tt++) {");
        o.push_back("                        simdgroup_half8x8 A;");
        o.push_back("                        half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);");
        o.push_back("                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;");
        o.push_back("                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);");
        o.push_back("                    }");
        o.push_back("                }");
        o.push_back(F("                acc$[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc$[t][0]));", w, w));
        o.push_back(F("                acc$[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc$[t][1]));", w, w));
        o.push_back("            }");
    }
    o.push_back("        }");
    o.push_back("    }");
    o.push_back("    for (uint t = 0u; t < TN; t++) {");
    for (uint32_t w = 0; w < NW; ++w)
        o.push_back(F("        red[$][sg][t][fm * 8u + fn] = acc$[t][0]; red[$][sg][t][fm * 8u + fn + 1u] = acc$[t][1];", w, w, w, w));
    o.push_back("    }");
    o.push_back("    threadgroup_barrier(mem_flags::mem_threadgroup);");
    if (g.epi == "argmax") {   // simdgroup sg reduces row m = sg; lane = column n0 + lane
        check(NW == 1 && KS == 8 && TN == 4, "gemm_q4 argmax");
        o.push_back(R"K(    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3, r = lane & 7u, gn = n0 + lane;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; k++) acc += red[0][k][t][r * 8u + m];
        if (p.add_residual == 0u) Y[(ulong)m * N + gn] = acc;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (is_finite(acc)) { best_v = acc; best_i = gn; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint oi = simd_shuffle_down(best_i, off);
            if (is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { const uint slot = m * n_tg.x + tgid.x; parts[slot].idx = best_i; parts[slot].val = best_v; }
    }
})K");
        return join(o, "\n");
    }
    o.push_back("    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {");
    o.push_back("        const uint t = e >> 6, r = (e >> 3) & 7u, m = e & 7u, gn = n0 + 8u * t + r;");
    for (uint32_t w = 0; w < NW; ++w) {
        if (g.red_sum == "direct") {   // red[0] + red[1] + ... with no leading zero (the order of the small a/b kernel)
            std::vector<std::string> terms;
            for (uint32_t k = 0; k < KS; ++k) terms.push_back(F("red[$][$][t][r * 8u + m]", w, k));
            o.push_back(F("        float v$ = ", w) + join(terms, " + ") + ";");
        } else {
            o.push_back(F("        float v$ = 0.0f;", w));
            o.push_back("        #pragma clang loop unroll(full)");
            o.push_back(F("        for (uint k = 0u; k < KS; k++) v$ += red[$][k][t][r * 8u + m];", w, w));
        }
    }
    if (g.epi == "swiglu") o.push_back("        Y[m * N + gn] = clamp_h(silu(v0) * v1);");
    else if (g.epi == "store") o.push_back("        Y[m * N + gn] = v0;");
    else o.push_back("        Y[(ulong)tgid.z * (8u * N) + m * N + gn] = v0;");   // partial sums of a split-K pass
    o.push_back("    }");
    o.push_back("}");
    std::string code = join(o, "\n");
    if (g.row_guard >= 0) {   // never read or write rows at or past QmmParams.M (bound at buffer row_guard)
        replace_once(code, "kernel void " + g.name + "(", F("kernel void $(constant QmmParams& p [[buffer($)]], ", g.name, g.row_guard));
        replace_once(code, "    const device half* xr0 = X + fn * K;",
                     "    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;\n    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K;");
        replace_once(code, "    const device half* xr1 = X + (fn + 1u) * K;", "    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K;");
        replace_once(code, "half4 a0 = *(const device half4*)(xr0 + kx), a1 = *(const device half4*)(xr0 + kx + 8u);",
                     "half4 a0 = m0ok ? *(const device half4*)(xr0 + kx) : half4(0.0h), a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);");
        replace_once(code, "half4 c0 = *(const device half4*)(xr1 + kx), c1 = *(const device half4*)(xr1 + kx + 8u);",
                     "half4 c0 = m1ok ? *(const device half4*)(xr1 + kx) : half4(0.0h), c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);");
        if (g.epi == "swiglu")
            replace_once(code, "        Y[m * N + gn] = clamp_h(silu(v0) * v1);", "        if (m < p.M) Y[m * N + gn] = clamp_h(silu(v0) * v1);");
        else
            replace_once(code, "        Y[m * N + gn] = v0;", "        if (m < p.M) Y[m * N + gn] = v0;");
    }
    const std::string fixed = F("constexpr uint N = $u, K = $u, KW = $u, G = $u, TN = $u, KS = $u;", N, K, KW, G, TN, KS);
    if (g.rt_shape && g.epi == "swiglu") {   // engine-style shapes for gate/up: run-time M, N, K, row guards
        check(NW == 2 && !multi && SK == 1, "gemm_q4 rt_shape swiglu");
        replace_once(code, "kernel void " + g.name + "(", "kernel void " + g.name + "(constant QmmParams& p [[buffer(8)]], ");
        replace_once(code, fixed, F("const uint N = p.N, K = p.K, KW = K >> 3, G = K >> 6; constexpr uint TN = $u, KS = $u;", TN, KS));
        replace_once(code, "const uint n = n0 + 8u * t + fm;", "const uint n = min(n0 + 8u * t + fm, N - 1u);");
        replace_once(code, "const device half* xr0 = X + fn * K;",
                     "const bool ok0 = fn < p.M, ok1 = (fn + 1u) < p.M;\n    const device half* xr0 = X + (ulong)(ok0 ? fn : 0u) * K;");
        replace_once(code, "const device half* xr1 = X + (fn + 1u) * K;", "const device half* xr1 = X + (ulong)(ok1 ? (fn + 1u) : 0u) * K;");
        replace_once(code, "half4 a0 = *(const device half4*)(xr0 + kx), a1 = *(const device half4*)(xr0 + kx + 8u);",
                     "half4 a0 = ok0 ? *(const device half4*)(xr0 + kx) : half4(0.0h), a1 = ok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);");
        replace_once(code, "half4 c0 = *(const device half4*)(xr1 + kx), c1 = *(const device half4*)(xr1 + kx + 8u);",
                     "half4 c0 = ok1 ? *(const device half4*)(xr1 + kx) : half4(0.0h), c1 = ok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);");
        replace_once(code, "Y[m * N + gn] = clamp_h(silu(v0) * v1);", "if (m < p.M) Y[(ulong)m * N + gn] = clamp_h(silu(v0) * v1);");
    } else if (g.rt_shape) {   // engine-style shapes for the split-K partial kernel
        check(g.epi == "partial" && NW == 1 && !multi, "gemm_q4 rt_shape partial");
        replace_once(code, "kernel void " + g.name + "(", "kernel void " + g.name + "(constant QmmSkParams& psk [[buffer(6)]], ");
        replace_once(code, fixed, F("const uint N = psk.N, K = psk.K, KW = K >> 3, G = K >> 6; constexpr uint TN = $u, KS = $u;", TN, KS));
        replace_once(code, "const uint n = n0 + 8u * t + fm;", "const uint n = min(n0 + 8u * t + fm, N - 1u);");
        replace_once(code, "const device half* xr0 = X + fn * K;",
                     "const bool ok0 = fn < psk.M, ok1 = (fn + 1u) < psk.M;\n    const device half* xr0 = X + (ulong)(ok0 ? fn : 0u) * K;");
        replace_once(code, "const device half* xr1 = X + (fn + 1u) * K;", "const device half* xr1 = X + (ulong)(ok1 ? (fn + 1u) : 0u) * K;");
        replace_once(code, "half4 a0 = *(const device half4*)(xr0 + kx), a1 = *(const device half4*)(xr0 + kx + 8u);",
                     "half4 a0 = ok0 ? *(const device half4*)(xr0 + kx) : half4(0.0h), a1 = ok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);");
        replace_once(code, "half4 c0 = *(const device half4*)(xr1 + kx), c1 = *(const device half4*)(xr1 + kx + 8u);",
                     "half4 c0 = ok1 ? *(const device half4*)(xr1 + kx) : half4(0.0h), c1 = ok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);");
        replace_once(code, F("g += $u * KS) {", SK), "g += psk.sk * KS) {");
        replace_once(code, "Y[(ulong)tgid.z * (8u * N) + m * N + gn] = v0;",
                     "if (m < psk.M) Y[(ulong)tgid.z * ((ulong)psk.M * N) + (ulong)m * N + gn] = v0;");
    }
    return code;
}

std::string reduce_add_sumsq(const std::string& name, uint32_t M, uint32_t N, uint32_t SK, uint32_t TG, bool rt_rows) {
    check(N % (4 * TG) == 0 && TG % 32 == 0, "reduce_add_sumsq");
    const uint32_t tiles = N / (4 * TG);
    // Summation order matches the engine: two partials are added to each other first, more are added one by one.
    const std::string add = (SK == 2) ? std::string("acc += part[i4] + part[TOTAL4 + i4];")
                                      : F("#pragma clang loop unroll(full)\n    for (uint s = 0u; s < $u; ++s) acc += part[s * TOTAL4 + i4];", SK);
    const std::string total = rt_rows ? std::string("const uint TOTAL4 = n_tg.y * N4;") : F("constexpr uint TOTAL4 = $u;", M * N / 4);
    return F(R"K(kernel void $(const device float4* part [[buffer(0)]], device float4* h [[buffer(1)]],
    device float* part_sq [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint N4 = $u, TILES = $u, NSG = $u;
    $
    const uint row = tgid.y, i4 = row * N4 + tgid.x * $u + tid;
    float4 acc = h[i4];
    $
    h[i4] = acc;
    float sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, acc.w * acc.w)));
    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < NSG) ? smem[lane] : 0.0f);
        if (lane == 0u) part_sq[row * TILES + tgid.x] = tot;
    }
})K",
             name, N / 4, tiles, TG / 32, total, TG, add);
}

std::string rms_apply(const std::string& name) {
    return F(R"K(kernel void $(const device float* h [[buffer(0)]], const device ushort* nw [[buffer(1)]],
    const device float* part_sq [[buffer(2)]], device half* x [[buffer(3)]], constant NormRt& nr [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 n_tg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x, row = tgid.y, tile = tgid.x;
    const device float* sq_row = part_sq + (ulong)row * n_tg.x;
    const uint sg = tid >> 5, lane = tid & 31u;
    threadgroup float s_inv_rms;
    if (sg == 0u) {
        float tot = 0.0f;
        for (uint i = lane; i < n_tg.x; i += 32u) tot += sq_row[i];
        tot = simd_sum(tot);
        if (lane == 0u) s_inv_rms = rsqrt(tot / float(nr.N) + nr.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_inv_rms;
    const ulong row_off = (ulong)row * nr.N;
    const uint idx4 = tile * tg_size + tid;
    const float4 v = ((const device float4*)(h + row_off))[idx4];
    const packed_ushort4 wb = *(const device packed_ushort4*)(nw + idx4 * 4u);
    const float4 out = v * (inv_rms * float4(bf16f(wb.x), bf16f(wb.y), bf16f(wb.z), bf16f(wb.w)));
    ((device half4*)(x + row_off))[idx4] = clamp_h4(out);
})K",
             name);
}

std::string sk_reduce(const std::string& name, uint32_t N, uint32_t SK) {
    check(SK >= 2, "sk_reduce");
    std::string add;
    if (SK == 2) add = "    s += partY[gid] + partY[(ulong)total + gid];";
    else add = F("    #pragma clang loop unroll(full)\n    for (uint k = 0u; k < $u; k++) s += partY[(ulong)k * total + gid];", SK);
    return F(R"K(kernel void $(const device float* partY [[buffer(0)]], device float* Y [[buffer(1)]], constant QmmSkParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.M * $u;
    if (gid >= total) return;
    float s = p.add_residual ? Y[gid] : 0.0f;
$
    Y[gid] = s;
})K",
             name, N, add);
}

// ------------------------------------------------------------------------------------------------ 1..4-row GEMV
std::string gemv_helpers() {
    return R"K(inline uint4 ld_u32x4(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    return uint4(as_type<uint>(uchar4(*(const device packed_uchar4*)p)), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4))),
                 as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8))), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12))));
}
inline ushort ld_u16(const device uchar* base, ulong i) { return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (i << 1)))); }
// sum(q_i * x_i) over 32 K values, q from the 1024 + q half bit pattern, accumulated in float4.
inline float dot32(uint4 uq, const thread half4* xv) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; t++) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        acc0 = fma(float4(h0.x, h1.x, h2.x, h3.x), float4(xv[2u * t]), acc0);
        acc1 = fma(float4(h0.y, h1.y, h2.y, h3.y), float4(xv[2u * t + 1u]), acc1);
    }
    const float4 s = acc0 + acc1;
    return (s.x + s.y) + (s.z + s.w);
}
inline void unpack8_h4(uint u, thread half4& qlo, thread half4& qhi) {
    const half2 h0 = as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1 = as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h2 = as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h3 = as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    qlo = half4(h0.x, h1.x, h2.x, h3.x);
    qhi = half4(h0.y, h1.y, h2.y, h3.y);
}
inline void dot32_m2(uint4 uq, const thread half4* xv0, const thread half4* xv1, thread float& d0, thread float& d1) {
    float4 a00 = float4(0.0f), a01 = float4(0.0f), a10 = float4(0.0f), a11 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        half4 qlo, qhi;
        unpack8_h4(ws[t], qlo, qhi);
        const float4 fl = float4(qlo), fh = float4(qhi);
        a00 = fma(fl, float4(xv0[2u * t]), a00);
        a01 = fma(fh, float4(xv0[2u * t + 1u]), a01);
        a10 = fma(fl, float4(xv1[2u * t]), a10);
        a11 = fma(fh, float4(xv1[2u * t + 1u]), a11);
    }
    const float4 s0 = a00 + a01, s1 = a10 + a11;
    d0 = (s0.x + s0.y) + (s0.z + s0.w);
    d1 = (s1.x + s1.y) + (s1.z + s1.w);
}
)K";
}

std::string gemv1(const std::string& name, uint32_t N, uint32_t K, uint32_t NW, uint32_t SK, const std::string& epi) {
    check(N % 8 == 0 && K % 32 == 0 &&
          ((NW == 2 && epi == "swiglu") || (NW == 1 && (epi == "partial" || epi == "store" || epi == "residual" || epi == "argmax"))), "gemv1");
    const std::string yt = (epi == "swiglu") ? "half" : "float";
    const std::string start = SK > 1 ? "tgid.z * 128u + lane * 4u" : "lane * 4u";
    const std::string stride = SK > 1 ? F("$u * 128u", SK) : "128u";
    std::string accs, upd;
    for (uint32_t w = 0; w < NW; ++w) accs += F("    float acc$[2] = {0.0f, 0.0f};\n", w);
    for (uint32_t w = 0; w < NW; ++w)
        upd += F(R"K(            {
                const uint4 uq = ld_u32x4(W$, w_row + wi);
                const float sc = bf16f(ld_u16(S$, (ulong)o * KG + g)), bi = bf16f(ld_u16(B$, (ulong)o * KG + g));
                acc$[rr] = fma(sc, dot32(uq, xv), fma(bi, xs, acc$[rr]));
            }
)K",
                 w, w, w, w, w);
    std::string out;
    if (epi == "swiglu") {
        out = R"K(    for (uint rr = 0u; rr < 2u; rr++) {
        const float gv = simd_sum(acc0[rr]), uv = simd_sum(acc1[rr]);
        if (lane == 0u) Y[o0 + rr] = clamp_h(silu(gv) * uv);
    })K";
    } else if (epi == "store") {
        out = R"K(    for (uint rr = 0u; rr < 2u; rr++) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) Y[o0 + rr] = v;
    })K";
    } else if (epi == "residual") {
        out = R"K(    for (uint rr = 0u; rr < 2u; rr++) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) Y[o0 + rr] = Y[o0 + rr] + v;
    })K";
    } else if (epi == "argmax") {   // logits (unless p.add_residual) and the threadgroup's best (value, index) over its 8 rows
        out = R"K(    float sg_best_v = -INFINITY;
    uint sg_best_i = 0u;
    for (uint rr = 0u; rr < 2u; rr++) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) {
            const uint o = o0 + rr;
            if (p.add_residual == 0u) Y[o] = v;
            if (is_finite(v) && (v > sg_best_v || (v == sg_best_v && o < sg_best_i))) { sg_best_v = v; sg_best_i = o; }
        }
    }
    threadgroup float sv[4];
    threadgroup uint si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s]; const uint i = si[s];
            if (is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[tgid.x].val = bv;
        parts[tgid.x].idx = bi;
    })K";
    } else {
        out = R"K(    for (uint rr = 0u; rr < 2u; rr++) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) Y[(ulong)tgid.z * N + o0 + rr] = v;
    })K";
    }
    const std::string extra = (epi == "argmax") ? "device ArgmaxOut* parts [[buffer(5)]], constant QmmParams& p [[buffer(6)]], " : "";
    return F(R"K(kernel void $($const device half* X [[buffer($)]], device $* Y [[buffer($)]], $
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
$    for (uint wi = $; wi < KW; wi += $) {
        const uint k0 = wi << 3, g = wi >> 3;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; j++) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; rr++) {
            const uint o = o0 + rr;
            const ulong w_row = (ulong)o * KW;
$        }
    }
$
})K",
             name, wargs(NW), 3 * NW, yt, 3 * NW + 1, extra, N, K, accs, start, stride, upd, out);
}

std::string gemv_mr(const std::string& name, uint32_t N, uint32_t K, uint32_t MR, uint32_t TN, uint32_t NW, bool f16_inner,
                    uint32_t SK, const std::string& epi, const std::string& outer, bool row_guard) {
    check(N % (4 * TN) == 0 && K % 32 == 0 &&
          ((NW == 2 && epi == "swiglu" && SK == 1) || (NW == 1 && epi == "partial") ||
           (NW == 1 && SK == 1 && (epi == "store" || epi == "residual"))), "gemv_mr");
    const std::string yt = (epi == "swiglu") ? "half" : "float";
    std::vector<std::string> o;
    const std::string rg = row_guard ? F("constant QmmParams& p [[buffer($)]], ", 3 * NW + 2) : std::string();
    o.push_back(F("kernel void $($const device half* X [[buffer($)]], device $* Y [[buffer($)]], $", name, wargs(NW), 3 * NW, yt, 3 * NW + 1, rg));
    o.push_back("    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {");
    o.push_back(F("    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6, MR = $u, TN = $u;", N, K, MR, TN));
    o.push_back("    const uint o0 = (tgid.x * 4u + sg) * TN;");
    for (uint32_t w = 0; w < NW; ++w) {
        o.push_back(F("    float acc$[TN][MR];", w));
        o.push_back(F("    $\n    for (uint rr = 0u; rr < TN; ++rr) {\n        $\n        for (uint m = 0u; m < MR; ++m) acc$[rr][m] = 0.0f;\n    }", U, U, w));
    }
    if (SK > 1) {   // each split covers a contiguous K slice
        o.push_back("    const uint k_chunks = (KW + 127u) >> 7;");
        o.push_back(F("    const uint c_per = (k_chunks + $u - 1u) / $u;", SK, SK));
        o.push_back("    const uint c_lo = min(k_chunks, tgid.z * c_per), c_hi = min(k_chunks, c_lo + c_per);");
        if (!outer.empty()) o.push_back(F("    #pragma clang loop unroll($)", outer));
        o.push_back("    for (uint ci = c_lo; ci < c_hi; ++ci) {");
        o.push_back("        const uint wi = ci * 128u + lane * 4u;");
        o.push_back("        if (wi >= KW) break;");
    } else {
        if (!outer.empty()) o.push_back(F("    #pragma clang loop unroll($)", outer));
        o.push_back("    for (uint wi = lane * 4u; wi < KW; wi += 128u) {");
    }
    o.push_back("        const uint k0 = wi << 3, g = wi >> 3;");
    for (uint32_t w = 0; w < NW; ++w) o.push_back(F("        uint4 uq$[TN]; float sc$[TN], bi$[TN];", w, w, w));
    o.push_back("        #pragma clang loop unroll(full)");
    o.push_back("        for (uint rr = 0u; rr < TN; ++rr) {");
    o.push_back("            const uint o = o0 + rr;");
    for (uint32_t w = 0; w < NW; ++w) {
        o.push_back(F("            uq$[rr] = ld_u32x4(W$, (ulong)o * KW + wi);", w, w));
        o.push_back(F("            sc$[rr] = bf16f(ld_u16(S$, (ulong)o * KG + g)); bi$[rr] = bf16f(ld_u16(B$, (ulong)o * KG + g));", w, w, w, w));
    }
    o.push_back("        }");
    o.push_back("        float xs[MR];");
    for (uint32_t w = 0; w < NW; ++w) o.push_back(F("        float d$[TN][MR];", w));
    o.push_back("        #pragma clang loop unroll(full)");
    std::vector<std::string> zero;
    for (uint32_t w = 0; w < NW; ++w) zero.push_back(F("d$[rr][m] = 0.0f;", w));
    o.push_back(std::string("        for (uint m = 0u; m < MR; ++m) { xs[m] = 0.0f;\n            ") + U +
                "\n            for (uint rr = 0u; rr < TN; ++rr) { " + join(zero, " ") + " } }");
    o.push_back("        #pragma clang loop unroll(full)");
    o.push_back("        for (uint t = 0u; t < 4u; ++t) {");
    for (uint32_t w = 0; w < NW; ++w) o.push_back(F("            half4 ql$[TN], qh$[TN];", w, w));
    o.push_back("            #pragma clang loop unroll(full)");
    o.push_back("            for (uint rr = 0u; rr < TN; ++rr) {");
    for (uint32_t w = 0; w < NW; ++w) {
        o.push_back(F("                const uint u$ = (t == 0u) ? uq$[rr].x : ((t == 1u) ? uq$[rr].y : ((t == 2u) ? uq$[rr].z : uq$[rr].w));", w, w, w, w, w));
        o.push_back(F("                unpack8_h4(u$, ql$[rr], qh$[rr]);", w, w, w));
    }
    o.push_back("            }");
    o.push_back("            #pragma clang loop unroll(full)");
    o.push_back("            for (uint m = 0u; m < MR; ++m) {");
    if (row_guard) o.push_back("              if (m < p.M) {");   // keeps each row's work separate; without it 4 rows spill
    o.push_back("                const uint4 xu = *(const device uint4*)(X + (ulong)m * K + k0 + t * 8u);");
    o.push_back("                const half4 xl = as_type<half4>(xu.xy), xh = as_type<half4>(xu.zw);");
    o.push_back("                xs[m] += ((float(xl.x) + float(xl.y)) + (float(xl.z) + float(xl.w))) + ((float(xh.x) + float(xh.y)) + (float(xh.z) + float(xh.w)));");
    if (!f16_inner) o.push_back("                const float4 fxl = float4(xl), fxh = float4(xh);");
    o.push_back("                #pragma clang loop unroll(full)");
    o.push_back("                for (uint rr = 0u; rr < TN; ++rr) {");
    for (uint32_t w = 0; w < NW; ++w) {
        if (f16_inner) {
            o.push_back(F("                    const half4 p$ = fma(ql$[rr], xl, qh$[rr] * xh);", w, w, w));
            o.push_back(F("                    d$[rr][m] += (float(p$.x) + float(p$.y)) + (float(p$.z) + float(p$.w));", w, w, w, w, w));
        } else {
            o.push_back(F("                    const float4 p$ = fma(float4(ql$[rr]), fxl, float4(qh$[rr]) * fxh);", w, w, w));
            o.push_back(F("                    d$[rr][m] += (p$.x + p$.y) + (p$.z + p$.w);", w, w, w, w, w));
        }
    }
    o.push_back("                }");
    if (row_guard) o.push_back("              }");
    o.push_back("            }");
    o.push_back("        }");
    o.push_back("        #pragma clang loop unroll(full)");
    o.push_back(std::string("        for (uint rr = 0u; rr < TN; ++rr) {\n            ") + U + "\n            for (uint m = 0u; m < MR; ++m) {");
    for (uint32_t w = 0; w < NW; ++w)
        o.push_back(F("            acc$[rr][m] = fma(sc$[rr], d$[rr][m], fma(bi$[rr], xs[m], acc$[rr][m]));", w, w, w, w, w));
    o.push_back("        } }");
    o.push_back("    }");
    o.push_back(std::string("    ") + U);
    o.push_back("    for (uint rr = 0u; rr < TN; ++rr) {");
    o.push_back("        const uint o = o0 + rr;");
    o.push_back("        #pragma clang loop unroll(full)");
    o.push_back("        for (uint m = 0u; m < MR; ++m) {");
    if (epi == "swiglu") {
        o.push_back("            const float gv = simd_sum(acc0[rr][m]), uv = simd_sum(acc1[rr][m]);");
        o.push_back("            if (lane == 0u) Y[(ulong)m * N + o] = clamp_h(silu(gv) * uv);");
    } else if (epi == "partial") {
        o.push_back("            const float v = simd_sum(acc0[rr][m]);");
        o.push_back("            if (lane == 0u) Y[(ulong)tgid.z * (MR * N) + (ulong)m * N + o] = v;");
    } else {   // store or residual add of one weight, all MR rows
        o.push_back("            const float v = simd_sum(acc0[rr][m]);");
        o.push_back("            const ulong idx = (ulong)m * N + o;");
        o.push_back(epi == "residual" ? "            if (lane == 0u) Y[idx] = Y[idx] + v;" : "            if (lane == 0u) Y[idx] = v;");
    }
    o.push_back("        }");
    o.push_back("    }");
    o.push_back("}");
    return join(o, "\n");
}

std::string reduce1_norm(const std::string& name, uint32_t N, uint32_t SK, uint32_t TG) {
    check(N % 4 == 0 && N / 4 <= 2 * TG && TG % 32 == 0, "reduce1_norm");
    const std::string add = (SK == 2) ? std::string("acc += part[i] + part[N4 + i];")
                                      : F("for (uint s = 0u; s < $u; ++s) acc += part[s * N4 + i];", SK);
    return F(R"K(kernel void $(const device float4* part [[buffer(0)]], device float4* h [[buffer(1)]], const device ushort* nw [[buffer(2)]],
    device half4* x [[buffer(3)]], constant NormRt& nr [[buffer(4)]], uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint N4 = $u, TG = $u, NSG = $u;
    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    float4 v0 = float4(0.0f), v1 = float4(0.0f);
    float sq = 0.0f;
    const uint tid1 = tid + TG;
    if (tid < N4) {
        const uint i = tid;
        float4 acc = h[i];
        $
        h[i] = acc; v0 = acc;
        sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
    }
    if (tid1 < N4) {
        const uint i = tid1;
        float4 acc = h[i];
        $
        h[i] = acc; v1 = acc;
        sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < NSG) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = rsqrt(tot / float(nr.N) + nr.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];
    if (tid < N4) { const packed_ushort4 wb = *(const device packed_ushort4*)(nw + tid * 4u);
        x[tid] = clamp_h4(v0 * (inv_rms * float4(bf16f(wb.x), bf16f(wb.y), bf16f(wb.z), bf16f(wb.w)))); }
    if (tid1 < N4) { const packed_ushort4 wb = *(const device packed_ushort4*)(nw + tid1 * 4u);
        x[tid1] = clamp_h4(v1 * (inv_rms * float4(bf16f(wb.x), bf16f(wb.y), bf16f(wb.z), bf16f(wb.w)))); }
})K",
             name, N / 4, TG, TG / 32, add, add);
}

// ------------------------------------------------------------------------------------------------ 64-row tiled GEMM
std::string tiled_helpers() {
    return R"K(inline half2 clamp_h2(float2 x) { return half2(clamp(x, float2(-65504.0f), float2(65504.0f))); }
inline ushort t_ld16(const device uchar* base, ulong i) { return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (i << 1)))); }
)K";
}

std::string tiled_q4(const std::string& name, uint32_t N, uint32_t K, uint32_t BN, uint32_t NW, const std::string& epi, bool aligned) {
    check(K % 64 == 0 && N % BN == 0 &&
          ((NW == 1 && BN == 64 && (epi == "residual" || epi == "store")) || (NW == 2 && BN == 32 && epi == "swiglu")), "tiled_q4");
    const std::string ldw = "ldw_" + name;
    std::vector<std::string> o;
    o.push_back(aligned ? F("inline uint2 $(const device uchar* b, ulong wi) { return *(const device uint2*)(b + (wi << 2)); }", ldw)
                        : F("inline uint2 $(const device uchar* b, ulong wi) { const device uchar* p = b + (wi << 2); "
                            "return uint2(as_type<uint>(uchar4(*(const device packed_uchar4*)p)), as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)))); }",
                            ldw));
    const std::string args =
        (NW == 1) ? "const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]], "
                    "const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], constant QmmParams& p [[buffer(5)]], "
                  : "const device uchar* Wg [[buffer(0)]], const device uchar* Sg [[buffer(1)]], const device uchar* Bg [[buffer(2)]], "
                    "const device uchar* Wu [[buffer(3)]], const device uchar* Su [[buffer(4)]], const device uchar* Bu [[buffer(5)]], "
                    "const device half* X [[buffer(6)]], device half* Y [[buffer(7)]], constant QmmParams& p [[buffer(8)]], ";
    o.push_back("kernel void " + name + "(" + args);
    o.push_back("    uint2 tgid [[threadgroup_position_in_grid]], uint2 n_tg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],");
    o.push_back("    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {");
    o.push_back(F("    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6, GROUP_M = 8u;", N, K));
    o.push_back(R"K(    const uint linear_id = tgid.y * n_tg.x + tgid.x, tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip, first_m = strip_id * GROUP_M, cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip, n_tile = rem / cur_gm, m_tile = first_m + (rem - n_tile * cur_gm);)K");
    o.push_back(F("    const uint m0 = m_tile * 64u, n0 = n_tile * $u;", BN));
    o.push_back("    if (m0 >= p.M) return;");
    o.push_back("    threadgroup half sA[2][64][32];");
    auto sbd = [&](int buf) {
        return NW == 1 ? F("(threadgroup half4*)(&sB[$][br][bc])", buf) : F("(threadgroup half4*)(is_u ? &sBu[$][br][bc] : &sBg[$][br][bc])", buf, buf);
    };
    if (NW == 1) {
        o.push_back("    threadgroup half sB[2][64][32];");
        o.push_back("    simdgroup_float8x8 acc[4][4];");
        o.push_back("    for (uint im = 0u; im < 4u; im++) for (uint in_ = 0u; in_ < 4u; in_++) acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);");
        o.push_back(R"K(    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar, gn_ld = n0 + br;
    const bool gm_ok = gm_ld < p.M;
    const device uchar* Wp = W; const device uchar* Sp = S; const device uchar* Bp = B;)K");
    } else {
        o.push_back("    threadgroup half sBg[2][32][32], sBu[2][32][32];");
        o.push_back("    simdgroup_float8x8 ag[4][2], au[4][2];");
        o.push_back("    for (uint im = 0u; im < 4u; im++) for (uint in_ = 0u; in_ < 2u; in_++) { ag[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); au[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }");
        o.push_back(R"K(    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 16u;
    const uint ar = tid >> 1, ac = (tid & 1u) * 16u;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const bool is_u = (tid >= 64u);
    const uint btid = tid & 63u, br = btid >> 1, bh = btid & 1u, bc = bh * 16u;
    const uint gn_ld = n0 + br;
    const device uchar* Wp = is_u ? Wu : Wg; const device uchar* Sp = is_u ? Su : Sg; const device uchar* Bp = is_u ? Bu : Bg;)K");
    }
    o.push_back(R"K(    const ulong w_row = (ulong)gn_ld * KW, s_row = (ulong)gn_ld * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * K;)K");
    auto dequant_store = [](const std::string& src_ws, const std::string& dst) {
        return F(R"K(            const uint ws[2] = {$};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 2u; w++) {
                const uint u = ws[w];
                const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                $[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                $[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            })K",
                 src_ws, dst, dst);
    };
    o.push_back(F(R"K(    half2 sc_h, bi_h;
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb_dst = $;
        if (gm_ok) { const device half4* xp = (const device half4*)(x_base + ac); sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3]; }
        else { sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h); }
        sc_h = half2(half(bf16f(t_ld16(Sp, s_row))));
        bi_h = half2(half(bf16f(t_ld16(Bp, s_row))));
        {
            const uint2 uq = $(Wp, w_row + bh * 2u);
$
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);)K",
                  sbd(0), ldw, dequant_store("uq.x, uq.y", "sb_dst")));
    auto compute = [&](int buf) {
        if (NW == 1)   // fragments of the next 8-wide K step are loaded while this one multiplies
            return F(R"K(        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[$][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[$][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[$][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[$][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        })K",
                     buf, buf, buf, buf);
        return F(R"K(        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bg[2], bu[2];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[$][sg_m + 8u * im][kk], 32);
            simdgroup_load(bg[0], &sBg[$][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bg[1], &sBg[$][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_load(bu[0], &sBu[$][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bu[1], &sBu[$][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) {
                simdgroup_multiply_accumulate(ag[im][0], a[im], bg[0], ag[im][0]);
                simdgroup_multiply_accumulate(ag[im][1], a[im], bg[1], ag[im][1]);
                simdgroup_multiply_accumulate(au[im][0], a[im], bu[0], au[im][0]);
                simdgroup_multiply_accumulate(au[im][1], a[im], bu[1], au[im][1]);
            }
        })K",
                 buf, buf, buf, buf, buf);
    };
    o.push_back(F(R"K(    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        const uint k_a1 = k0 + 32u + ac;
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) { const device half4* xp = (const device half4*)(x_base + k_a1); px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3]; }
        const uint2 puq = $(Wp, w_row + (k0 >> 3) + 4u + bh * 2u);
$
        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb_dst = $;
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
$
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < K;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok) { const device half4* xp = (const device half4*)(x_base + k_nxt + ac); nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3]; }
            ns_raw = t_ld16(Sp, s_row + (k_nxt >> 6));
            nb_raw = t_ld16(Bp, s_row + (k_nxt >> 6));
            nuq = $(Wp, w_row + (k_nxt >> 3) + bh * 2u);
        }
$
        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb_dst = $;
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            sc_h = half2(half(bf16f(ns_raw)));
            bi_h = half2(half(bf16f(nb_raw)));
$
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {)K",
                  ldw, compute(0), sbd(1), dequant_store("puq.x, puq.y", "sb_dst"), ldw, compute(1), sbd(0),
                  dequant_store("nuq.x, nuq.y", "sb_dst")));
    if (NW == 1) {
        o.push_back(F(R"K(            device float* yr = Y + (ulong)gm * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                device float2* yp = (device float2*)(yr + gn0);
                *yp = $;
            })K",
                      epi == "residual" ? "*yp + vv" : "vv"));
    } else {
        o.push_back(R"K(            device half* yr = Y + (ulong)gm * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 2u; in_++) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float g0 = ag[im][in_].thread_elements()[0], g1 = ag[im][in_].thread_elements()[1];
                const float u0 = au[im][in_].thread_elements()[0], u1 = au[im][in_].thread_elements()[1];
                *(device half2*)(yr + gn0) = clamp_h2(float2(silu(g0) * u0, silu(g1) * u1));
            })K");
    }
    o.push_back(R"K(        }
    }
})K");
    return join(o, "\n");
}

// ------------------------------------------------------------------------------------------------ 8/16/24-row blocks
std::string gemm_q4_nb(const GemmNb& g) {
    const std::vector<uint32_t> segs = g.segs.empty() ? std::vector<uint32_t>{g.N} : g.segs;
    const bool multi = segs.size() > 1;
    const uint32_t NW = g.NW, TN = g.TN, NB = g.NB, KS = g.KS, K = g.K, N = g.N;
    bool segs_ok = true;
    for (uint32_t n : segs) segs_ok = segs_ok && (n % (8 * TN) == 0);
    check(K % 64 == 0 && segs_ok &&
          ((NW == 2 && g.epi == "swiglu") || (NW == 1 && (g.epi == "residual" || g.epi == "store" || g.epi == "partial"))) &&
          (g.SK == 1 || (NW == 1 && NB == 1 && !multi && g.epi == "partial")) && (g.epi != "partial" || g.SK > 1), "gemm_q4_nb");
    const uint32_t G = K / 64, KW = K / 8;
    std::vector<std::string> o;
    const std::string yt = (g.epi == "swiglu") ? "half" : "float";
    if (multi) {   // several matrices sharing X, each with its own output (the a/b projection)
        const uint32_t ns = static_cast<uint32_t>(segs.size());
        std::string args;
        for (uint32_t j = 0; j < ns; ++j)
            args += F("const device uchar* WA$ [[buffer($)]], const device uchar* SA$ [[buffer($)]], const device uchar* BA$ [[buffer($)]], ",
                      j, 3 * j, j, 3 * j + 1, j, 3 * j + 2);
        args += F("const device half* X [[buffer($)]], ", 3 * ns);
        for (uint32_t j = 0; j < ns; ++j) args += F("device float* YA$ [[buffer($)]], ", j, 3 * ns + 1 + j);
        const int pidx = g.pidx >= 0 ? g.pidx : static_cast<int>(3 * ns + 1 + ns);
        o.push_back(F("kernel void $($constant QmmParams& p [[buffer($)]],", g.name, args, pidx));
    } else {
        const bool skp = (g.SK > 1);   // split-K partials take QmmSkParams at buffer 6, as the engine binds them
        const int pidx = g.pidx >= 0 ? g.pidx : (skp ? 6 : (NW == 2 ? 8 : 5));
        o.push_back(F("kernel void $($const device half* X [[buffer($)]], device $* Y [[buffer($)]], constant $& p [[buffer($)]],", g.name,
                      wargs(NW), 3 * NW, yt, 3 * NW + 1, skp ? "QmmSkParams" : "QmmParams", pidx));
    }
    o.push_back(F("    $ tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {",
                  g.SK > 1 ? "uint3" : "uint2"));
    if (multi) {
        o.push_back(F("    constexpr uint K = $u, KW = $u, G = $u, TN = $u, NB = $u, KS = $u, BM = 8u * NB;", K, KW, G, TN, NB, KS));
        o.push_back("    uint tx = tgid.x;");
        o.push_back(F("    const device uchar *W0 = WA0, *S0 = SA0, *B0 = BA0; device float* Y = YA0; uint N = $u;", segs[0]));
        uint32_t before = 0;
        for (size_t j = 1; j < segs.size(); ++j) {
            before += segs[j - 1];
            const uint32_t t_before = before / (8 * TN);
            o.push_back(F("    if (tgid.x >= $u) { tx = tgid.x - $u; W0 = WA$; S0 = SA$; B0 = BA$; Y = YA$; N = $u; }", t_before, t_before, j, j,
                          j, j, segs[j]));
        }
    } else {
        o.push_back(F("    constexpr uint N = $u, K = $u, KW = $u, G = $u, TN = $u, NB = $u, KS = $u, BM = 8u * NB;", N, K, KW, G, TN, NB, KS));
    }
    o.push_back(F("    threadgroup float red[$][KS][TN][NB * 64];", NW));
    o.push_back(F("    const uint n0 = $ * (8u * TN), m0 = tgid.y * BM;", multi ? "tx" : "tgid.x"));
    o.push_back("    if (m0 >= p.M) return;");
    o.push_back("    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;");
    o.push_back("    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;");
    for (uint32_t w = 0; w < NW; ++w) {
        o.push_back(F("    float acc$[TN][NB][2];", w));
        o.push_back(F("    for (uint t = 0u; t < TN; t++) for (uint c = 0u; c < NB; c++) { acc$[t][c][0] = 0.0f; acc$[t][c][1] = 0.0f; }", w, w));
    }
    o.push_back(R"K(    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; c++)
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; r++) {
        const uint gm = m0 + 8u * c + fn + r;
        mok[c][r] = gm < p.M;
        xr[c][r] = X + (ulong)(mok[c][r] ? gm : 0u) * K;
    }
    for (uint g = sg; g < G; g += KS) {)K");
    if (g.SK > 1) replace_once(o.back(), "    for (uint g = sg; g < G; g += KS) {", F("    for (uint g = tgid.z * KS + sg; g < G; g += $u * KS) {", g.SK));
    for (uint32_t w = 0; w < NW; ++w) o.push_back(F("        uint2 wq$[TN]; float sc$[TN], bi$[TN];", w, w, w));
    o.push_back("        #pragma clang loop unroll(full)");
    o.push_back("        for (uint t = 0u; t < TN; t++) {");
    o.push_back("            const uint n = n0 + 8u * t + fm;");
    for (uint32_t w = 0; w < NW; ++w) {
        const std::string wp = F("W$ + ((ulong)n * KW + 8u * g + 2u * b) * 4u", w);
        if (g.aligned) {
            o.push_back(F("            wq$[t] = *(const device uint2*)($);", w, wp));
        } else {
            o.push_back(F("            { const device uchar* q = $; wq$[t] = uint2(as_type<uint>(uchar4(*(const device packed_uchar4*)q)), "
                          "as_type<uint>(uchar4(*(const device packed_uchar4*)(q + 4)))); }",
                          wp, w));
        }
        o.push_back(F("            sc$[t] = bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(S$ + ((ulong)n * G + g) * 2u))));", w, w));
        o.push_back(F("            bi$[t] = bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(B$ + ((ulong)n * G + g) * 2u))));", w, w));
    }
    o.push_back(R"K(        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[NB][8];
        float xs[NB][2];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; c++) {
            const half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            const half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            const half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            const half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);
            float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                     + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                     + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
            xs[c][0] = s0; xs[c][1] = s1;
            Bm[c][0].thread_elements()[0] = a0.x; Bm[c][0].thread_elements()[1] = c0.x;
            Bm[c][1].thread_elements()[0] = a0.y; Bm[c][1].thread_elements()[1] = c0.y;
            Bm[c][2].thread_elements()[0] = a0.z; Bm[c][2].thread_elements()[1] = c0.z;
            Bm[c][3].thread_elements()[0] = a0.w; Bm[c][3].thread_elements()[1] = c0.w;
            Bm[c][4].thread_elements()[0] = a1.x; Bm[c][4].thread_elements()[1] = c1.x;
            Bm[c][5].thread_elements()[0] = a1.y; Bm[c][5].thread_elements()[1] = c1.y;
            Bm[c][6].thread_elements()[0] = a1.z; Bm[c][6].thread_elements()[1] = c1.z;
            Bm[c][7].thread_elements()[0] = a1.w; Bm[c][7].thread_elements()[1] = c1.w;
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; t++) {)K");
    for (uint32_t w = 0; w < NW; ++w)
        o.push_back(F(R"K(            {
                const uint2 wq = wq$[t];
                const float sc = sc$[t], bi = bi$[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; c++) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; i++) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; tt++) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0u; c < NB; c++) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; c++) {
                    acc$[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc$[t][c][0]));
                    acc$[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc$[t][c][1]));
                }
            })K",
                      w, w, w, w, w, w, w));
    o.push_back(R"K(        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; t++)
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; c++) {)K");
    for (uint32_t w = 0; w < NW; ++w)
        o.push_back(F("        red[$][sg][t][c * 64u + fm * 8u + fn] = acc$[t][c][0]; red[$][sg][t][c * 64u + fm * 8u + fn + 1u] = acc$[t][c][1];", w, w, w, w));
    o.push_back(R"K(    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        const uint tile64 = e >> 6;
        const uint c_idx = (NB == 1u) ? 0u : (tile64 % NB), t = (NB == 1u) ? tile64 : (tile64 / NB);
        const uint r = (e >> 3) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {)K");
    for (uint32_t w = 0; w < NW; ++w) {
        if (g.red_sum == "direct") {
            std::vector<std::string> terms;
            for (uint32_t k = 0; k < KS; ++k) terms.push_back(F("red[$][$][t][c_idx * 64u + r * 8u + m]", w, k));
            o.push_back(F("            float v$ = ", w) + join(terms, " + ") + ";");
        } else {
            o.push_back(F("            float v$ = 0.0f;", w));
            o.push_back("            #pragma clang loop unroll(full)");
            o.push_back(F("            for (uint k = 0u; k < KS; k++) v$ += red[$][k][t][c_idx * 64u + r * 8u + m];", w, w));
        }
    }
    if (g.epi == "swiglu") {
        o.push_back("            Y[(ulong)gm * N + gn] = clamp_h(silu(v0) * v1);");
    } else if (g.epi == "store") {
        o.push_back("            Y[(ulong)gm * N + gn] = v0;");
    } else if (g.epi == "partial") {
        o.push_back("            Y[(ulong)tgid.z * ((ulong)p.M * N) + (ulong)gm * N + gn] = v0;");
    } else {
        o.push_back("            const ulong idx = (ulong)gm * N + gn;");
        o.push_back("            Y[idx] = Y[idx] + v0;");
    }
    o.push_back(R"K(        }
    }
})K");
    return join(o, "\n");
}

// ------------------------------------------------------------------------------------------------ libraries
namespace {

struct Named {
    std::string name, code;
};

uint32_t mlp_sk(uint32_t I) { return I >= 12288u ? 4u : 2u; }

std::vector<Named> k_mlp8(uint32_t H, uint32_t I) {
    std::vector<Named> v;
    const std::string sw = F("g_q4mm_swiglu_n$_k$", I, H);
    for (bool al : {true, false}) {
        GemmQ4 g;
        g.name = sw + (al ? "_a16" : "_u");
        g.N = I; g.K = H; g.NW = 2; g.TN = 2; g.KS = 8; g.SK = 1; g.epi = "swiglu"; g.aligned = al;
        v.push_back({g.name, gemm_q4(g)});
    }
    const uint32_t sk = mlp_sk(I);
    const std::string dn = F("g_q4mm_part_n$_k$_sk$", H, I, sk);
    for (bool al : {true, false}) {
        GemmQ4 g;
        g.name = dn + (al ? "_a16" : "_u");
        g.N = H; g.K = I; g.NW = 1; g.TN = 4; g.KS = 8; g.SK = sk; g.epi = "partial"; g.aligned = al;
        v.push_back({g.name, gemm_q4(g)});
    }
    const std::string p1 = F("g_add_sumsq_n$_sk$", H, sk), p2 = F("g_rms_apply_n$", H);
    v.push_back({p1, reduce_add_sumsq(p1, 8, H, sk, 128)});
    v.push_back({p2, rms_apply(p2)});
    return v;
}

std::vector<Named> k_gemv(uint32_t H, uint32_t I) {
    std::vector<Named> v;
    const uint32_t sk = mlp_sk(I);
    auto add = [&](const std::string& n, std::string c) { v.push_back({n, std::move(c)}); };
    std::string n = F("g_gemv1_swiglu_n$_k$", I, H);
    add(n, gemv1(n, I, H, 2, 1, "swiglu"));
    n = F("g_gemv1_part_n$_k$_sk2", H, I);
    add(n, gemv1(n, H, I, 1, 2, "partial"));
    n = F("g_reduce1_norm_n$_sk2", H);
    add(n, reduce1_norm(n, H, 2, 1024));
    for (uint32_t MR : {2u, 3u, 4u}) {
        const uint32_t TN = (MR == 4) ? 2 : 1;
        const bool f16 = (MR == 4);
        n = F("g_gemv$_swiglu_n$_k$", MR, I, H);
        add(n, gemv_mr(n, I, H, MR, TN, 2, f16, 1, "swiglu", "", MR == 4));
        if (MR < 4) {
            n = F("g_gemv$_part_n$_k$_sk$", MR, H, I, sk);
            add(n, gemv_mr(n, H, I, MR, 4, 1, false, sk, "partial", "", false));
            n = F("g_add_sumsq_m$_n$_sk$", MR, H, sk);
            add(n, reduce_add_sumsq(n, MR, H, sk, 128));
        }
    }
    GemmQ4 g;
    g.name = F("g_q4mm_part_n$_k$_sk$_u", H, I, sk);
    g.N = H; g.K = I; g.NW = 1; g.TN = 4; g.KS = 8; g.SK = sk; g.epi = "partial"; g.aligned = false;
    add(g.name, gemm_q4(g));
    n = F("g_add_sumsq_n$_sk$", H, sk);
    add(n, reduce_add_sumsq(n, 8, H, sk, 128));
    n = F("g_rms_apply_n$", H);
    add(n, rms_apply(n));
    return v;
}

std::vector<Named> k_tiled(uint32_t H, uint32_t I) {
    const std::string sw = F("g_tiled_swiglu_n$_k$_u", I, H), dn = F("g_tiled_res_n$_k$_u", H, I);
    return {{sw, tiled_q4(sw, I, H, 32, 2, "swiglu", false)}, {dn, tiled_q4(dn, H, I, 64, 1, "residual", false)}};
}

std::vector<Named> k_nb(uint32_t H, uint32_t I) {
    std::vector<Named> v;
    auto nb = [&](const std::string& name, uint32_t N, uint32_t K, uint32_t NW, uint32_t TN, uint32_t NB, const char* epi) {
        GemmNb g;
        g.name = name; g.N = N; g.K = K; g.NW = NW; g.TN = TN; g.NB = NB; g.epi = epi; g.aligned = false;
        v.push_back({name, gemm_q4_nb(g)});
    };
    nb(F("g_nb2_swiglu_n$_k$_u", I, H), I, H, 2, 1, 2, "swiglu");
    nb(F("g_nb3_swiglu_n$_k$_u", I, H), I, H, 2, 1, 3, "swiglu");
    nb(F("g_nb1_res_n$_k$_u", H, I), H, I, 1, 4, 1, "residual");
    nb(F("g_nb2_res_n$_k$_u", H, I), H, I, 1, 4, 2, "residual");
    nb(F("g_nb3_res_n$_k$_u", H, I), H, I, 1, 2, 3, "residual");
    return v;
}

std::vector<Named> k_swiglu(uint32_t N, uint32_t K) {
    std::vector<Named> v(SW_COUNT);
    auto put = [&](int role, std::string code) { v[role] = {swiglu_name(role, N, K), std::move(code)}; };
    put(SW1, gemv1(swiglu_name(SW1, N, K), N, K, 2, 1, "swiglu"));
    put(SW2, gemv_mr(swiglu_name(SW2, N, K), N, K, 2, 1, 2, false, 1, "swiglu", "", false));
    put(SW3, gemv_mr(swiglu_name(SW3, N, K), N, K, 3, 1, 2, false, 1, "swiglu", "", false));
    put(SW4, gemv_mr(swiglu_name(SW4, N, K), N, K, 4, 2, 2, true, 1, "swiglu", "", true));
    for (bool al : {true, false}) {
        GemmQ4 g;
        g.name = swiglu_name(al ? SW8_A16 : SW8_U, N, K);
        g.N = N; g.K = K; g.NW = 2; g.TN = 2; g.KS = 8; g.SK = 1; g.epi = "swiglu"; g.aligned = al; g.row_guard = 8;
        put(al ? SW8_A16 : SW8_U, gemm_q4(g));
        for (uint32_t NB : {2u, 3u}) {
            const int role = (NB == 2u) ? (al ? SW16_A16 : SW16_U) : (al ? SW24_A16 : SW24_U);
            GemmNb b;
            b.name = swiglu_name(role, N, K);
            b.N = N; b.K = K; b.NW = 2; b.TN = 1; b.NB = NB; b.epi = "swiglu"; b.aligned = al;
            put(role, gemm_q4_nb(b));
        }
        const int role = al ? SWT_A16 : SWT_U;
        put(role, tiled_q4(swiglu_name(role, N, K), N, K, 32, 2, "swiglu", al));
    }
    return v;
}

std::vector<Named> k_linear(uint32_t N, uint32_t K, bool a16, uint32_t roles) {
    std::vector<Named> v(LIN_COUNT);
    const uint32_t sk = linear_sk(K);
    auto name = [&](int r) { return linear_name(r, N, K, a16); };
    auto put = [&](int r, std::string code) { v[r] = {name(r), std::move(code)}; };
    auto want = [&](int r) { return (roles >> r) & 1u; };
    if (want(LIN1_ST)) put(LIN1_ST, gemv1(name(LIN1_ST), N, K, 1, 1, "store"));
    if (want(LIN1_RES)) put(LIN1_RES, gemv1(name(LIN1_RES), N, K, 1, 1, "residual"));
    if (want(LIN1_P)) put(LIN1_P, gemv1(name(LIN1_P), N, K, 1, 2, "partial"));
    for (uint32_t MR : {2u, 3u}) {
        const int base = (MR == 2u) ? LIN2_ST : LIN3_ST;
        if (want(base + 0)) put(base + 0, gemv_mr(name(base + 0), N, K, MR, 4, 1, false, 1, "store"));
        if (want(base + 1)) put(base + 1, gemv_mr(name(base + 1), N, K, MR, 4, 1, false, 1, "residual"));
        if (want(base + 2)) put(base + 2, gemv_mr(name(base + 2), N, K, MR, 4, 1, false, sk, "partial"));
    }
    auto nb = [&](int r, uint32_t NB, uint32_t TN, const char* epi, uint32_t SK) {
        if (!want(r)) return;
        GemmNb g;
        g.name = name(r); g.N = N; g.K = K; g.NW = 1; g.TN = TN; g.NB = NB; g.epi = epi; g.aligned = a16; g.SK = SK;
        put(r, gemm_q4_nb(g));
    };
    nb(LIN8_ST, 1, 4, "store", 1);
    nb(LIN8_RES, 1, 4, "residual", 1);
    nb(LIN8_P, 1, 4, "partial", sk);
    nb(LIN16_ST, 2, 4, "store", 1);
    nb(LIN16_RES, 2, 4, "residual", 1);
    nb(LIN24_ST, 3, 2, "store", 1);
    nb(LIN24_RES, 3, 2, "residual", 1);
    if (want(LINT_ST)) put(LINT_ST, tiled_q4(name(LINT_ST), N, K, 64, 1, "store", a16));
    if (want(LINT_RES)) put(LINT_RES, tiled_q4(name(LINT_RES), N, K, 64, 1, "residual", a16));
    if (want(LIN_RED1)) put(LIN_RED1, sk_reduce(name(LIN_RED1), N, 2));
    if (want(LIN_RED)) put(LIN_RED, sk_reduce(name(LIN_RED), N, sk));
    nb(LIN8_P8, 1, 4, "partial", 8);
    if (want(LIN_RED8)) put(LIN_RED8, sk_reduce(name(LIN_RED8), N, 8));
    return v;
}

std::string lib(std::vector<std::string> head, const std::vector<Named>& ks) {
    for (const auto& k : ks) head.push_back(k.code);
    return join(head, "\n\n") + "\n";
}

}  // namespace

std::string ref_mlp8(uint32_t H, uint32_t I) { return lib({prelude()}, k_mlp8(H, I)); }
std::string ref_gemv(uint32_t H, uint32_t I) { return lib({prelude(), gemv_helpers()}, k_gemv(H, I)); }
std::string ref_tiled(uint32_t H, uint32_t I) { return lib({prelude(), tiled_helpers()}, k_tiled(H, I)); }
std::string ref_nb(uint32_t H, uint32_t I) { return lib({prelude()}, k_nb(H, I)); }

std::string swiglu_name(int role, uint32_t N, uint32_t K) {
    static const char* tag[SW_COUNT] = {"1", "2", "3", "4", "8", "8", "16", "16", "24", "24", "t", "t"};
    const char* al = (role >= SW8_A16) ? ((role - SW8_A16) % 2 == 0 ? "_a16" : "_u") : "";
    return F("g_sw$_n$_k$$", tag[role], N, K, al);
}

std::string linear_name(int role, uint32_t N, uint32_t K, bool a16) {
    static const char* tag[LIN_COUNT] = {"1s", "1r", "1p", "2s", "2r", "2p", "3s", "3r", "3p", "8s", "8r", "8p",
                                         "16s", "16r", "24s", "24r", "ts", "tr", "", "", "8p", ""};
    if (role == LIN_RED1) return F("g_skred_n$_sk2", N);
    if (role == LIN_RED) return F("g_skred_n$_sk$", N, linear_sk(K));
    if (role == LIN_RED8) return F("g_skred_n$_sk8", N);
    if (role == LIN8_P8) return F("g_lin8p_n$_k$_sk8$", N, K, a16 ? "_a16" : "_u");
    const bool split = (role == LIN1_P || role == LIN2_P || role == LIN3_P || role == LIN8_P);
    const bool layout = (role >= LIN8_ST);   // block and tile kernels read weights aligned or byte-wise
    return F("g_lin$_n$_k$$$", tag[role], N, K, split ? F("_sk$", role == LIN1_P ? 2u : linear_sk(K)) : std::string(),
             layout ? (a16 ? "_a16" : "_u") : "");
}

bool linear_supported(uint32_t N, uint32_t K, std::string* why_not) {
    if (N % 64 == 0 && K % 64 == 0 && N > 0 && K > 0) return true;
    if (why_not != nullptr) *why_not = F("linear needs N % 64 == 0 and K % 64 == 0 (N=$ K=$)", N, K);
    return false;
}

bool swiglu_supported(uint32_t N, uint32_t K, std::string* why_not) {
    if (N % 32 == 0 && K % 64 == 0 && N > 0 && K > 0) return true;
    if (why_not != nullptr) *why_not = F("SwiGLU needs N % 32 == 0 and K % 64 == 0 (N=$ K=$)", N, K);
    return false;
}

Library engine_library(const std::vector<std::pair<uint32_t, uint32_t>>& swiglu_shapes, uint32_t H, uint32_t I, bool* mlp_ok,
                       std::string* why_not_mlp) {
    return engine_library(swiglu_shapes, {}, H, I, mlp_ok, why_not_mlp);
}

Library engine_library(const std::vector<std::pair<uint32_t, uint32_t>>& swiglu_shapes, const std::vector<LinearShape>& linear_shapes,
                       uint32_t H, uint32_t I, bool* mlp_ok, std::string* why_not_mlp) {
    Library out;
    std::vector<std::string> parts = {prelude(), gemv_helpers(), tiled_helpers()};
    std::set<std::string> seen;
    auto add = [&](const std::vector<Named>& ks) {
        for (const auto& k : ks) {
            if (k.name.empty() || !seen.insert(k.name).second) continue;   // roles not requested, or already present
            parts.push_back(k.code);
            out.kernels.push_back(k.name);
        }
    };
    for (const auto& [N, K] : swiglu_shapes) {
        std::string why;
        if (!swiglu_supported(N, K, &why)) throw std::invalid_argument("kgen: " + why);
        add(k_swiglu(N, K));
    }
    for (const LinearShape& ls : linear_shapes) {
        std::string why;
        if (!linear_supported(ls.N, ls.K, &why)) throw std::invalid_argument("kgen: " + why);
        add(k_linear(ls.N, ls.K, ls.a16, ls.roles));
    }
    const Library mlp = mlp_library(H, I, why_not_mlp);
    *mlp_ok = !mlp.source.empty();
    if (*mlp_ok) {   // the down projection, reducers and norm; the SwiGLU kernels come from the set above
        std::vector<Named> rest;
        for (const auto& group : {k_mlp8(H, I), k_gemv(H, I), k_tiled(H, I), k_nb(H, I)})
            for (const auto& k : group)
                if (k.name.find("swiglu") == std::string::npos) rest.push_back(k);
        add(rest);
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

Library mlp_library(uint32_t H, uint32_t I, std::string* why_not) {
    // The templates' shape constraints, checked up front so an unsupported model keeps the hand-written path.
    const char* bad = nullptr;
    if (H % 1024 != 0 || I % 1024 != 0) bad = "hidden and intermediate sizes must be multiples of 1024";
    else if (I < 6144) bad = "intermediate size below 6144 (no split-K down projection)";
    else if (H / 4 > 2 * 1024) bad = "hidden size above 8192 (one-row reduce)";
    if (bad != nullptr) {
        if (why_not != nullptr) *why_not = bad;
        return {};
    }
    Library out;
    std::vector<std::string> parts = {prelude(), gemv_helpers(), tiled_helpers()};
    std::set<std::string> seen;
    for (const auto& group : {k_mlp8(H, I), k_gemv(H, I), k_tiled(H, I), k_nb(H, I)}) {
        for (const auto& k : group) {
            if (!seen.insert(k.name).second) continue;   // the same kernel appears in more than one row range
            parts.push_back(k.code);
            out.kernels.push_back(k.name);
        }
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
