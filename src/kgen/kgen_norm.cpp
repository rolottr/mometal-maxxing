// Kernel generator templates: split-K reducers, RMSNorms, SwiGLU and the small projections. See kgen_norm.hpp.
#include "kgen_norm.hpp"
#include "kgen_util.hpp"

#include <utility>
#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

// A row of N4 float4s covered by TG threads: slot k is float4 k * TG + tid, guarded only when it can run past the row.
std::string slot_index(uint32_t k, uint32_t TG) { return k == 0 ? std::string("tid") : F("$u + tid", k * TG); }
bool slot_guarded(uint32_t k, uint32_t TG, uint32_t N4) { return (k + 1) * TG > N4; }
// body (lines indented by 12) runs for slot k with i = its float4 index.
std::string slot(uint32_t k, uint32_t TG, uint32_t N4, const std::string& body) {
    if (slot_guarded(k, TG, N4)) return F("    {\n        const uint i = $;\n        if (i < N4) {\n$        }\n    }", slot_index(k, TG), body);
    std::string b;   // no guard: one level less
    for (size_t p = 0; p < body.size();) {
        const size_t e = body.find('\n', p);
        const std::string line = body.substr(p, e == std::string::npos ? std::string::npos : e + 1 - p);
        b += line.compare(0, 4, "    ") == 0 ? line.substr(4) : line;
        p = (e == std::string::npos) ? body.size() : e + 1;
    }
    return F("    {\n        const uint i = $;\n$    }", slot_index(k, TG), b);
}

// The float4 slot form of the one-row kernels holds the row in registers: at most 5 float4s per thread, as the
// hand-written kernels; wider rows (and rows not a multiple of 4) take the strided scalar form.
bool row_vec4(uint32_t N, uint32_t TG) { return N % 4 == 0 && N / 4 <= 5 * TG; }

// inv_rms = rsqrt(sum of `sum` over the TG threads / len + eps), in the engine's order: simd_sum, one slot of smem per
// simdgroup, simd_sum of the slots in simdgroup 0. Lines indented by 4; needs sg and lane, defines inv_rms.
std::string tg_inv_rms(const char* sum, const char* smem, uint32_t TG, const char* len) {
    return F(R"K(    $ = simd_sum($);
    if (lane == 0u) $[sg] = $;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < $u) ? $[lane] : 0.0f);
        if (lane == 0u) $[0] = rsqrt(tot / float($) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = $[0];
)K",
             sum, sum, smem, sum, TG / 32, smem, smem, len, smem);
}

// out = v * (inv_rms * w) for the BF16 weights of float4 i (the engine's bf16x4_load_f32 order), lines indented by ind.
std::string normed4(const std::string& v, const char* ind) {
    return F("$const packed_ushort4 wb = *(const device packed_ushort4*)(nw + i * 4u);\n"
             "$const float4 out = $ * (inv_rms * float4(bf16f(wb.x), bf16f(wb.y), bf16f(wb.z), bf16f(wb.w)));\n",
             ind, ind, v);
}

// The a/b projection with N outputs per matrix not a multiple of 8: the template runs on N rounded up to 8 (Np, which
// gives the engine's ceil(N / 8) threadgroups per matrix); weight rows past N - 1 read row N - 1 and stores past N are
// dropped, as in the hand-written kernels.
void ab_tail(std::string& code, uint32_t N, uint32_t Np, const std::string& store_old, const std::string& store_new) {
    replace_once(code, F("device float* Y = YA0; uint N = $u;", Np), F("device float* Y = YA0; uint N = $u;", N));
    replace_once(code, F("Y = YA1; N = $u; }", Np), F("Y = YA1; N = $u; }", N));
    replace_once(code, "const uint n = n0 + 8u * t + fm;", "const uint n = min(n0 + 8u * t + fm, N - 1u);");
    replace_once(code, store_old, store_new);
}

}  // namespace

std::string norm_helpers() {
    return R"K(struct RowNormRt { uint M; uint D; float eps; };
)K";
}

// ------------------------------------------------------------------------------------------------ RMSNorm
std::string rmsnorm_rows(const std::string& name, uint32_t D, uint32_t TG, const std::string& out) {
    check(D > 0 && TG >= 32 && TG % 32 == 0 && TG <= 1024 && (out == "f32" || out == "f16" || out == "dual"), "rmsnorm_rows");
    const bool f16 = (out == "f16"), dual = (out == "dual");
    const std::string head = F(R"K(kernel void $(const device float* X [[buffer(0)]], const device ushort* nw [[buffer(1)]], device $* Y [[buffer(2)]],
    constant RowNormRt& p [[buffer(3)]], $uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    if (row >= p.M) return;
    threadgroup float shared_sums[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    float sum_sq = 0.0f;
)K",
                               name, f16 ? "half" : "float", dual ? "device half* Y16 [[buffer(4)]], " : "");
    const std::string reduce = tg_inv_rms("sum_sq", "shared_sums", TG, "p.D");
    if (!row_vec4(D, TG)) {   // the engine's strided scalar form
        std::string store;
        if (dual) store = "Y[r + i] = out; Y16[r + i] = clamp_h(out);";
        else if (f16) store = "Y[r + i] = clamp_h(out);";
        else store = "Y[r + i] = out;";
        return head + F(R"K(    constexpr uint D = $u;
    const ulong r = (ulong)row * D;
    for (uint i = tid; i < D; i += $u) { const float v = X[r + i]; sum_sq = fma(v, v, sum_sq); }
$    for (uint i = tid; i < D; i += $u) {
        const float out = X[r + i] * inv_rms * bf16f(nw[i]);
        $
    }
})K",
                        D, TG, reduce, TG, store);
    }
    const uint32_t D4 = D / 4, S = (D4 + TG - 1) / TG;
    std::vector<std::string> vs, pass1, pass2;
    std::string store;
    if (dual) store = "            ((device float4*)Y)[r4 + i] = out;\n            ((device half4*)Y16)[r4 + i] = clamp_h4(out);\n";
    else if (f16) store = "            ((device half4*)Y)[r4 + i] = clamp_h4(out);\n";
    else store = "            ((device float4*)Y)[r4 + i] = out;\n";
    for (uint32_t k = 0; k < S; ++k) {
        vs.push_back(F("v$ = float4(0.0f)", k));
        pass1.push_back(slot(k, TG, D4, F(R"K(            const float4 v = ((const device float4*)X)[r4 + i];
            v$ = v;
            sum_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq))));
)K",
                                          k)));
        pass2.push_back(slot(k, TG, D4, normed4(F("v$", k), "            ") + store));
    }
    return head + F(R"K(    constexpr uint N4 = $u;
    const ulong r4 = (ulong)row * N4;
    float4 $;
$
$$
})K",
                    D4, join(vs, ", "), join(pass1, "\n"), reduce, join(pass2, "\n"));
}

// ------------------------------------------------------------------------------------------------ small projections
std::string ab_proj8(const std::string& name, uint32_t N, uint32_t K) {
    check(N > 0 && K > 0 && K % 64 == 0, "ab_proj8");
    const uint32_t Np = (N + 7) / 8 * 8;
    GemmQ4 g;   // rows 1..8 (QmmParams.M at buffer 9): rows at or past M are neither read nor written
    g.name = name; g.M = 8; g.K = K; g.NW = 1; g.TN = 1; g.KS = 4; g.SK = 1; g.epi = "store"; g.aligned = false;
    g.segs = {Np, Np}; g.red_sum = "direct"; g.row_guard = 9;
    std::string code = gemm_q4(g);
    if (Np != N) ab_tail(code, N, Np, "if (m < p.M) Y[m * N + gn] = v0;", "if (m < p.M && gn < N) Y[m * N + gn] = v0;");
    return code;
}

std::string ab_proj16(const std::string& name, uint32_t N, uint32_t K) {
    check(N > 0 && K > 0 && K % 64 == 0, "ab_proj16");
    const uint32_t Np = (N + 7) / 8 * 8;
    GemmNb g;   // 16-row blocks over grid.y, QmmParams at buffer 9
    g.name = name; g.K = K; g.NW = 1; g.TN = 1; g.NB = 2; g.epi = "store"; g.aligned = false; g.KS = 4;
    g.segs = {Np, Np}; g.red_sum = "direct"; g.pidx = 9;
    std::string code = gemm_q4_nb(g);
    if (Np != N) ab_tail(code, N, Np, "        if (gm < p.M) {", "        if (gm < p.M && gn < N) {");
    return code;
}

}  // namespace kgen
