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
    return R"K(struct QmmSkNormRt { uint M; uint N; uint K; uint add_residual; uint sk; float eps; };
struct RowNormRt { uint M; uint D; float eps; };
// acc + the sk split-K partials of float4 e4 (stride total4), in the engine's order: two partials are added to each
// other first, more are added one by one.
inline float4 nr_sk_sum4(const device float4* part, float4 acc, ulong total4, ulong e4, uint sk) {
    if (sk == 8u) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) acc += part[(ulong)s * total4 + e4];
    } else if (sk == 4u) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) acc += part[(ulong)s * total4 + e4];
    } else if (sk == 2u) {
        acc += part[e4] + part[total4 + e4];
    } else {
        for (uint s = 0u; s < sk; ++s) acc += part[(ulong)s * total4 + e4];
    }
    return acc;
}
)K";
}

// ------------------------------------------------------------------------------------------------ split-K reducers
std::string sk_reduce_rt(const std::string& name, uint32_t N) {
    check(N > 0, "sk_reduce_rt");
    return F(R"K(kernel void $(const device float* partY [[buffer(0)]], device float* Y [[buffer(1)]], constant QmmSkParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.M * $u;
    if (gid >= total) return;
    float s = p.add_residual ? Y[gid] : 0.0f;
    if (p.sk == 8u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; k++) s += partY[(ulong)k * total + gid];
    } else if (p.sk == 4u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; k++) s += partY[(ulong)k * total + gid];
    } else if (p.sk == 2u) {
        s += partY[gid] + partY[(ulong)total + gid];
    } else {
        for (uint k = 0u; k < p.sk; k++) s += partY[(ulong)k * total + gid];
    }
    Y[gid] = s;
})K",
             name, N);
}

std::string sk_reduce_norm1(const std::string& name, uint32_t N, uint32_t TG, bool dual) {
    check(N > 0 && TG >= 32 && TG % 32 == 0 && TG <= 1024, "sk_reduce_norm1");
    if (!row_vec4(N, TG)) {   // the hand-written scalar form: every partial added one by one, out = h * inv_rms * w
        return F(R"K(kernel void $(const device float* part [[buffer(0)]], device float* h [[buffer(1)]], const device ushort* nw [[buffer(2)]],
    device half* x [[buffer(3)]], constant QmmSkNormRt& p [[buffer(4)]], $uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint N = $u;
    if (row >= p.M) return;
    const ulong total = (ulong)p.M * N, r = (ulong)row * N;
    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    float sq = 0.0f;
    for (uint i = tid; i < N; i += $u) {
        float acc = p.add_residual ? h[r + i] : 0.0f;
        for (uint s = 0u; s < p.sk; s++) acc += part[(ulong)s * total + r + i];
        h[r + i] = acc;
        sq = fma(acc, acc, sq);
    }
$    for (uint i = tid; i < N; i += $u) {
        const float v = h[r + i] * inv_rms * bf16f(nw[i]);
$        x[r + i] = clamp_h(v);
    }
})K",
                 name, dual ? "device float* y32 [[buffer(5)]], " : "", N, TG, tg_inv_rms("sq", "smem", TG, "p.N"), TG,
                 dual ? "        y32[r + i] = v;\n" : "");
    }
    const uint32_t N4 = N / 4, S = (N4 + TG - 1) / TG;
    std::vector<std::string> vs, pass1, pass2;
    for (uint32_t k = 0; k < S; ++k) {
        vs.push_back(F("v$ = float4(0.0f)", k));
        pass1.push_back(slot(k, TG, N4, F(R"K(            const float4 acc = nr_sk_sum4(part, p.add_residual ? h[r4 + i] : float4(0.0f), total4, r4 + i, p.sk);
            h[r4 + i] = acc;
            v$ = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
)K",
                                          k)));
        pass2.push_back(slot(k, TG, N4, normed4(F("v$", k), "            ") + (dual ? "            y32[r4 + i] = out;\n" : "") +
                                            "            x[r4 + i] = clamp_h4(out);\n"));
    }
    return F(R"K(kernel void $(const device float4* part [[buffer(0)]], device float4* h [[buffer(1)]], const device ushort* nw [[buffer(2)]],
    device half4* x [[buffer(3)]], constant QmmSkNormRt& p [[buffer(4)]], $uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint N4 = $u;
    if (row >= p.M) return;
    const ulong total4 = (ulong)p.M * N4, r4 = (ulong)row * N4;
    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    float4 $;
    float sq = 0.0f;
$
$$
})K",
             name, dual ? "device float4* y32 [[buffer(5)]], " : "", N4, join(vs, ", "), join(pass1, "\n"),
             tg_inv_rms("sq", "smem", TG, "p.N"), join(pass2, "\n"));
}

std::string sk_reduce_sumsq(const std::string& name, uint32_t N, uint32_t TG) {
    check(N > 0 && TG >= 32 && TG % 32 == 0 && TG <= 1024, "sk_reduce_sumsq");
    const bool vec = N % 4 == 0;   // else the hand-written scalar form, one float per thread
    const uint32_t L = vec ? N / 4 : N, TILES = (L + TG - 1) / TG;
    const std::string body = vec ? R"K(        const ulong e4 = (ulong)row * N4 + i;
        const float4 acc = nr_sk_sum4(part, p.add_residual ? h[e4] : float4(0.0f), (ulong)p.M * N4, e4, p.sk);
        h[e4] = acc;
        sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, acc.w * acc.w)));
)K"
                                 : R"K(        const ulong total = (ulong)p.M * N, e = (ulong)row * N + i;
        float acc = p.add_residual ? h[e] : 0.0f;
        for (uint s = 0u; s < p.sk; ++s) acc += part[(ulong)s * total + e];
        h[e] = acc;
        sq = acc * acc;
)K";
    const char* t = vec ? "float4" : "float";
    const char* nm = vec ? "N4" : "N";
    return F(R"K(kernel void $(const device $* part [[buffer(0)]], device $* h [[buffer(1)]], device float* part_sq [[buffer(2)]],
    constant QmmSkNormRt& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint $ = $u, TILES = $u, NSG = $u;
    const uint row = tgid.y, tile = tgid.x;
    if (row >= p.M) return;
    const uint i = tile * $u + tid;
    float sq = 0.0f;
    $
$    }
    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < NSG) ? smem[lane] : 0.0f);
        if (lane == 0u) part_sq[(ulong)row * TILES + tile] = tot;
    }
})K",
             name, t, t, nm, L, TILES, TG / 32, TG, (L % TG) != 0 ? F("if (i < $) {", nm) : std::string("{"), body);
}

std::string sk_norm_apply(const std::string& name, uint32_t N, uint32_t TG, bool dual) {
    check(N > 0 && TG >= 32 && TG % 32 == 0 && TG <= 1024, "sk_norm_apply");
    const bool vec = N % 4 == 0;   // else the hand-written scalar form, one float per thread
    const uint32_t L = vec ? N / 4 : N, TILES = (L + TG - 1) / TG;
    const std::string body = vec ? normed4("h[e4]", "        ") + (dual ? "        y32[e4] = out;\n" : "") + "        x[e4] = clamp_h4(out);\n"
                                 : std::string("        const float v = h[e] * inv_rms * bf16f(nw[i]);\n") +
                                       (dual ? "        y32[e] = v;\n" : "") + "        x[e] = clamp_h(v);\n";
    const char* t = vec ? "float4" : "float";
    const char* nm = vec ? "N4" : "N";
    return F(R"K(kernel void $(const device $* h [[buffer(0)]], const device ushort* nw [[buffer(1)]], const device float* part_sq [[buffer(2)]],
    device $* x [[buffer(3)]], constant QmmSkNormRt& p [[buffer(4)]], $uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint $ = $u, TILES = $u;
    const uint row = tgid.y, tile = tgid.x;
    if (row >= p.M) return;
    const device float* sq_row = part_sq + (ulong)row * TILES;
    const uint sg = tid >> 5, lane = tid & 31u;
    threadgroup float s_inv_rms;
    if (sg == 0u) {
        float tot = 0.0f;
        for (uint t = lane; t < TILES; t += 32u) tot += sq_row[t];
        tot = simd_sum(tot);
        if (lane == 0u) s_inv_rms = rsqrt(tot / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_inv_rms;
    const uint i = tile * $u + tid;
    $
        const ulong $ = (ulong)row * $ + i;
$    }
})K",
             name, t, vec ? "half4" : "half", dual ? F("device $* y32 [[buffer(5)]], ", t) : std::string(), nm, L, TILES, TG,
             (L % TG) != 0 ? F("if (i < $) {", nm) : std::string("{"), vec ? "e4" : "e", nm, body);
}

// ------------------------------------------------------------------------------------------------ RMSNorm, SwiGLU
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

std::string swiglu_f16(const std::string& name) {
    return F(R"K(kernel void $(const device float* gate [[buffer(0)]], const device float* up [[buffer(1)]], device half* out [[buffer(2)]],
    constant uint& N [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= N) return;
    out[gid] = clamp_h(silu(gate[gid]) * up[gid]);
})K",
             name);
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

std::string smalln_q4(const std::string& name, uint32_t N, uint32_t K) {
    check(N > 0 && K > 0 && K % 64 == 0, "smalln_q4");
    const bool tail = (N % 16) != 0;   // the last 16-column tile is partial
    const std::string store = tail ? R"K(                if (on0 + 1u < N) {
                    device float2* yp = (device float2*)(yr + on0);
                    *yp = p.add_residual ? (*yp + vv) : vv;
                } else if (on0 < N) {
                    yr[on0] = p.add_residual ? (yr[on0] + vv.x) : vv.x;
                })K"
                                   : R"K(                device float2* yp = (device float2*)(yr + on0);
                *yp = p.add_residual ? (*yp + vv) : vv;)K";
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6;
    const uint m0 = tgid.y * 32u, n0 = tgid.x * 16u;
    if (m0 >= p.M) return;
    threadgroup half sA[32][68];
    threadgroup half sB[16][68];
    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 2u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0u; in_ < 2u; in_++) acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_m = sg * 16u;
    const uint ar = tid >> 1, ah = tid & 1u, gm = m0 + ar;
    const bool gm_ok = gm < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm : 0u) * K;
    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ah * 32u]);
    const uint br = tid >> 2, bh = tid & 3u, gn = n0 + br;
    const bool gn_ok = $;
    const ulong w_row = (ulong)(gn_ok ? gn : 0u) * KW, s_row = (ulong)(gn_ok ? gn : 0u) * KG;
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);
    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + ah * 32u);
            $
            for (uint i = 0u; i < 8u; i++) sa_dst[i] = xp[i];
        } else {
            $
            for (uint i = 0u; i < 8u; i++) sa_dst[i] = half4(0.0h);
        }
        if (gn_ok) {
            const uint g = k0 >> 6;
            const half2 sc_h = half2(half(bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(S + ((s_row + g) << 1)))))));
            const half2 bi_h = half2(half(bf16f(as_type<ushort>(uchar2(*(const device packed_uchar2*)(B + ((s_row + g) << 1)))))));
            const device uchar* wp = W + ((w_row + (k0 >> 3) + bh * 2u) << 2);
            const uint ws[2] = {as_type<uint>(uchar4(*(const device packed_uchar4*)wp)), as_type<uint>(uchar4(*(const device packed_uchar4*)(wp + 4)))};
            $
            for (uint w = 0u; w < 2u; w++) {
                const uint u = ws[w];
                const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
        } else {
            $
            for (uint i = 0u; i < 4u; i++) sb_dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        $
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m][kk], 68);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 68);
            simdgroup_load(b0, &sB[0][kk], 68, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[8][kk], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    $
    for (uint im = 0u; im < 2u; im++) {
        const uint om = m0 + sg_m + 8u * im + fm;
        if (om < p.M) {
            device float* yr = Y + (ulong)om * N;
            $
            for (uint in_ = 0u; in_ < 2u; in_++) {
                const uint on0 = n0 + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
$
            }
        }
    }
})K",
             name, N, K, tail ? "gn < N" : "true", U, U, U, U, U, U, U, store);
}

// ------------------------------------------------------------------------------------------------ library
std::string norm_name(int role, const NormShape& s) {
    check(role >= 0 && role < NR_COUNT, "norm_name role");
    switch (role) {
    case NR_SK_REDUCE: return F("g_nr_skred_n$", s.H);
    case NR_SKN1: return F("g_nr_skn1_n$_t$", s.H, s.tg_wide);
    case NR_SKN1_DUAL: return F("g_nr_skn1_dual_n$_t$", s.H, s.tg_wide);
    case NR_MT_P1: return F("g_nr_mt_sumsq_n$_t$", s.H, NORM_TG_MT);
    case NR_MT_P2: return F("g_nr_mt_apply_n$_t$", s.H, NORM_TG_MT);
    case NR_MT_P2_DUAL: return F("g_nr_mt_apply_dual_n$_t$", s.H, NORM_TG_MT);
    case NR_RMS_F32: return F("g_nr_rms_f32_d$_t$", s.H, NORM_TG_ROW);
    case NR_RMS_F16: return F("g_nr_rms_f16_d$_t$", s.H, NORM_TG_ROW);
    case NR_RMS_DUAL: return F("g_nr_rms_dual_d$_t$", s.H, s.tg_wide);
    case NR_SWIGLU_F16: return "g_nr_swiglu_f16";
    case NR_AB8: return F("g_nr_ab8_n$_k$_u", s.Hv, s.H);
    case NR_AB16: return F("g_nr_ab16_n$_k$_u", s.Hv, s.H);
    default: return F("g_nr_smalln_n$_k$", s.Hv, s.H);
    }
}

bool norm_supported(const NormShape& s, std::string* why_not) {
    const char* bad = nullptr;
    if (s.H == 0) bad = "hidden size must be positive";
    else if (s.tg_wide < 32 || s.tg_wide > 1024 || s.tg_wide % 32 != 0) bad = "tg_wide must be a multiple of 32 in 32..1024";
    else if (s.Hv > 0 && s.H % 64 != 0) bad = "a/b projections need the hidden size a multiple of 64 (Q4 g64)";
    if (bad == nullptr) return true;
    if (why_not != nullptr) *why_not = F("$ (H=$ Hv=$ tg_wide=$)", bad, s.H, s.Hv, s.tg_wide);
    return false;
}

Library norm_library(const NormShape& s, bool with_prelude, std::string* why_not) {
    if (!norm_supported(s, why_not)) return {};
    std::vector<std::pair<int, std::string>> ks;
    auto put = [&](int role, std::string code) { ks.emplace_back(role, std::move(code)); };
    put(NR_SK_REDUCE, sk_reduce_rt(norm_name(NR_SK_REDUCE, s), s.H));
    put(NR_SKN1, sk_reduce_norm1(norm_name(NR_SKN1, s), s.H, s.tg_wide, false));
    put(NR_SKN1_DUAL, sk_reduce_norm1(norm_name(NR_SKN1_DUAL, s), s.H, s.tg_wide, true));
    put(NR_MT_P1, sk_reduce_sumsq(norm_name(NR_MT_P1, s), s.H, NORM_TG_MT));
    put(NR_MT_P2, sk_norm_apply(norm_name(NR_MT_P2, s), s.H, NORM_TG_MT, false));
    put(NR_MT_P2_DUAL, sk_norm_apply(norm_name(NR_MT_P2_DUAL, s), s.H, NORM_TG_MT, true));
    put(NR_RMS_F32, rmsnorm_rows(norm_name(NR_RMS_F32, s), s.H, NORM_TG_ROW, "f32"));
    put(NR_RMS_F16, rmsnorm_rows(norm_name(NR_RMS_F16, s), s.H, NORM_TG_ROW, "f16"));
    put(NR_RMS_DUAL, rmsnorm_rows(norm_name(NR_RMS_DUAL, s), s.H, s.tg_wide, "dual"));
    put(NR_SWIGLU_F16, swiglu_f16(norm_name(NR_SWIGLU_F16, s)));
    if (s.Hv > 0) {
        put(NR_AB8, ab_proj8(norm_name(NR_AB8, s), s.Hv, s.H));
        put(NR_AB16, ab_proj16(norm_name(NR_AB16, s), s.Hv, s.H));
        put(NR_SMALLN, smalln_q4(norm_name(NR_SMALLN, s), s.Hv, s.H));
    }
    Library out;
    std::vector<std::string> parts;
    if (with_prelude) parts.push_back(prelude());
    parts.push_back(norm_helpers());
    for (auto& [role, code] : ks) {
        parts.push_back(std::move(code));
        out.kernels.push_back(norm_name(role, s));
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
