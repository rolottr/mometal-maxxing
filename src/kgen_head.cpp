// Kernel generator templates, vocabulary head and BitScreen. See kgen_head.hpp.
#include "kgen_head.hpp"
#include "kgen_util.hpp"

#include <utility>
#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

constexpr uint32_t kTG = 256;   // threads per threadgroup the engine dispatches the logit-compaction kernels with

// Cuts s at the unique occurrence of marker and puts tail in place of everything from there on.
void replace_tail(std::string& s, const std::string& marker, const std::string& tail) {
    const size_t p = s.find(marker);
    if (p == std::string::npos || s.find(marker, p + 1) != std::string::npos) throw std::logic_error("kgen: tail marker not unique: " + marker);
    s.replace(p, std::string::npos, tail);
}

// The argmax epilogue of a 2..8-row gemm_q4 with the X rows at or past QmmParams.M (buffer 6) never read; the rows that
// are not read multiply as zeros, as in the hand-written kernel.
std::string mma_argmax_guarded(const std::string& name, uint32_t N, uint32_t K, bool aligned) {
    GemmQ4 g;
    g.name = name; g.M = 8; g.N = N; g.K = K; g.NW = 1; g.TN = 4; g.KS = 8; g.SK = 1; g.epi = "argmax"; g.aligned = aligned;
    g.red_pad = 65;
    std::string code = gemm_q4(g);
    replace_once(code, "    const device half* xr0 = X + fn * K;",
                 "    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;\n    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K;");
    replace_once(code, "    const device half* xr1 = X + (fn + 1u) * K;", "    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K;");
    replace_once(code, "half4 a0 = *(const device half4*)(xr0 + kx), a1 = *(const device half4*)(xr0 + kx + 8u);",
                 "half4 a0 = m0ok ? *(const device half4*)(xr0 + kx) : half4(0.0h), a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);");
    replace_once(code, "half4 c0 = *(const device half4*)(xr1 + kx), c1 = *(const device half4*)(xr1 + kx + 8u);",
                 "half4 c0 = m1ok ? *(const device half4*)(xr1 + kx) : half4(0.0h), c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);");
    return code;
}

}  // namespace

std::string head_helpers() {
    return R"K(struct LogitCand { float val; uint id; };
struct VerifyCompactParams { uint V; uint n_parts; uint max_cands; float margin; float repeat_penalty; };
struct BitScreenParams { uint V; uint B; uint n_extra; uint R; };
)K";
}

// ------------------------------------------------------------------------------------------------ LM head with maxima
std::string head_qmv_max_indexed(const std::string& name, uint32_t K) {
    check(K % 32 == 0 && K > 0, "head_qmv_max_indexed");
    return F(R"K(kernel void $(const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], device ArgmaxOut* parts [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]], const device uint* row_map [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint K = $u, KW = K >> 3, KG = K >> 6;
    const uint N = p.N, o0 = (tgid.x * 4u + sg) * 2u;
    float sg_best_v = -INFINITY;
    uint sg_best_i = 0u;
    if (o0 < N) {
        const uint tn = min(2u, N - o0);
        uint orig[2];
        orig[0] = row_map[o0];
        orig[1] = row_map[min(o0 + 1u, N - 1u)];
        float acc[2] = {0.0f, 0.0f};
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint k0 = wi << 3, g = wi >> 3;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(X + k0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; j++) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; rr++) {   // both rows, also past N (row_map[N - 1] again): no divergence
                const uint ro = orig[rr];
                const uint4 uq = ld_u32x4(W0, (ulong)ro * KW + wi);
                const float sc = bf16f(ld_u16(S0, (ulong)ro * KG + g)), bi = bf16f(ld_u16(B0, (ulong)ro * KG + g));
                acc[rr] = fma(sc, dot32(uq, xv), fma(bi, xs, acc[rr]));
            }
        }
        for (uint rr = 0u; rr < tn; rr++) {
            const float v = simd_sum(acc[rr]);
            if (lane == 0u) {
                Y[o0 + rr] = v;
                const uint oid = orig[rr];
                if (is_finite(v) && (v > sg_best_v || (v == sg_best_v && oid < sg_best_i))) { sg_best_v = v; sg_best_i = oid; }
            }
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
    }
})K",
             name, K);
}

std::string head_mma_max(const std::string& name, uint32_t N, uint32_t K, bool aligned) {
    check(N % 32 == 0 && N > 0 && K % 64 == 0 && K > 0, "head_mma_max");
    return mma_argmax_guarded(name, N, K, aligned);
}

std::string head_mma_max_indexed(const std::string& name, uint32_t K) {
    check(K % 64 == 0 && K > 0, "head_mma_max_indexed");
    constexpr uint32_t TN = 4, KS = 8;
    std::string code = mma_argmax_guarded(name, 8 * TN, K, false);   // N is replaced by the run-time QmmParams.N below
    replace_once(code, "constant QmmParams& p [[buffer(6)]], ", "constant QmmParams& p [[buffer(6)]], const device uint* row_map [[buffer(7)]], ");
    replace_once(code, F("    constexpr uint N = $u, K = $u, KW = $u, G = $u, TN = $u, KS = $u;", 8 * TN, K, K / 8, K / 64, TN, KS),
                 F("    const uint N = p.N;\n    constexpr uint K = $u, KW = $u, G = $u, TN = $u, KS = $u;", K, K / 8, K / 64, TN, KS));
    replace_once(code, "    const uint n0 = tgid.x * (8u * TN);\n", "    const uint n0 = tgid.x * (8u * TN);\n    if (n0 >= N) return;\n");
    replace_once(code, "    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;\n",
                 "    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;\n    uint orig_n[TN];\n    #pragma clang loop unroll(full)\n"
                 "    for (uint t = 0u; t < TN; t++) orig_n[t] = row_map[min(n0 + 8u * t + fm, N - 1u)];\n");
    replace_once(code, "            const uint n = n0 + 8u * t + fm;", "            const uint n = orig_n[t];");
    replace_once(code, R"K(        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; k++) acc += red[0][k][t][r * 8u + m];
        if (p.add_residual == 0u) Y[(ulong)m * N + gn] = acc;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (is_finite(acc)) { best_v = acc; best_i = gn; }
)K",
                 R"K(        float best_v = -INFINITY;
        uint best_i = 0u;
        if (gn < N) {   // the logits are always written; maxima carry the original row ids
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; k++) acc += red[0][k][t][r * 8u + m];
            Y[(ulong)m * N + gn] = acc;
            if (is_finite(acc)) { best_v = acc; best_i = row_map[gn]; }
        }
)K");
    return code;
}

std::string head_tiled_max(const std::string& name, uint32_t N, uint32_t K, bool aligned) {
    check(N % 64 == 0 && N > 0 && K % 64 == 0 && K > 0, "head_tiled_max");
    std::string code = tiled_q4(name, N, K, 64, 1, "store", aligned);
    replace_once(code, "device float* Y [[buffer(4)]]", "device ArgmaxOut* parts [[buffer(4)]]");
    // Row maxima over the tile's 64 columns in place of the logits store. s_red reuses 1,024 bytes of sA[0].
    replace_tail(code, "    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;\n",
                 R"K(    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ArgmaxOut* s_red = (threadgroup ArgmaxOut*)(&sA[0][0][0]);
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_col = sg & 1u;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++) {
        float bv = -INFINITY;
        uint bi = 0u;
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; in_++) {
            const uint gn0 = n0 + sg_n + 8u * in_ + fn;
            const float v0 = acc[im][in_].thread_elements()[0], v1 = acc[im][in_].thread_elements()[1];
            if (is_finite(v0) && (v0 > bv || (v0 == bv && gn0 < bi))) { bv = v0; bi = gn0; }
            if (is_finite(v1) && (v1 > bv || (v1 == bv && (gn0 + 1u) < bi))) { bv = v1; bi = gn0 + 1u; }
        }
        // The 4 lanes of row fm differ in lane bits 0 and 3 (fn = 0, 2, 4, 6).
        float ov = simd_shuffle_xor(bv, 1);
        uint oi = simd_shuffle_xor(bi, 1);
        if (is_finite(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        ov = simd_shuffle_xor(bv, 8);
        oi = simd_shuffle_xor(bi, 8);
        if (is_finite(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        if (fn == 0u) s_red[(sg_m + 8u * im + fm) * 2u + sg_col] = ArgmaxOut{bi, bv};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint gm = m0 + tid;
        if (gm < p.M) {
            const ArgmaxOut ra = s_red[tid * 2u + 0u], rb = s_red[tid * 2u + 1u];
            const bool a_fin = is_finite(ra.val), b_fin = is_finite(rb.val);
            parts[(ulong)gm * n_tg.x + n_tile] = (b_fin && (!a_fin || rb.val > ra.val || (rb.val == ra.val && rb.idx < ra.idx))) ? rb : ra;
        }
    }
})K");
    return code;
}

// ------------------------------------------------------------------------------------------------ logit compaction
std::string head_logit_max2(const std::string& name, uint32_t TG) {
    check(TG % 32 == 0 && TG >= 32 && TG <= 1024, "head_logit_max2");
    return F(R"K(kernel void $(const device ArgmaxOut* parts [[buffer(0)]], device float* row_max [[buffer(1)]], device uint* cand_cnt [[buffer(2)]],
    constant VerifyCompactParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TG = $u, NSG = $u;
    const uint row = tgid.y;
    const device ArgmaxOut* pr = parts + (ulong)row * p.n_parts;
    float best_v = -INFINITY;
    for (uint i = tid; i < p.n_parts; i += TG) {
        const float v = pr[i].val;
        if (is_finite(v) && v > best_v) best_v = v;
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        if (is_finite(ov) && ov > best_v) best_v = ov;
    }
    threadgroup float s_v[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) s_v[sg] = best_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < NSG) ? s_v[lane] : -INFINITY;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(m, off);
            if (is_finite(ov) && ov > m) m = ov;
        }
        if (lane == 0u) { row_max[row] = m; cand_cnt[row] = 0u; }
    }
})K",
             name, TG, TG / 32);
}

std::string head_logit_compact(const std::string& name, uint32_t V, uint32_t TG) {
    check(V > 0 && TG % 32 == 0 && TG >= 32 && TG <= 1024, "head_logit_compact");
    return F(R"K(kernel void $(const device float* logits [[buffer(0)]], const device float* row_max [[buffer(1)]], device LogitCand* cands [[buffer(2)]],
    device atomic_uint* cand_cnt [[buffer(3)]], constant VerifyCompactParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 n_tg [[threadgroups_per_grid]]) {
    constexpr uint V = $u, TG = $u, LOCAL_CAP = 256u;
    threadgroup LogitCand s_cands[LOCAL_CAP];
    threadgroup atomic_uint s_cnt;
    threadgroup uint s_base;
    if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tgid.y;
    const float rm = row_max[row], rp = p.repeat_penalty;
    float cut;   // allows for repeat_penalty lowering the maximum
    if (rp > 1.0f) {
        cut = ((rm > 0.0f) ? (rm / rp) : (rm * rp)) - p.margin;
    } else if (rp > 0.0f && rp < 1.0f) {
        const float t = rm - p.margin;
        cut = (t > 0.0f) ? (t * rp) : (t / rp);
    } else {
        cut = rm - p.margin;
    }
    const device float* lr = logits + (ulong)row * V;
    device LogitCand* cr = cands + (ulong)row * p.max_cands;
    const uint stride = TG * n_tg.x;
    if (is_finite(rm)) {
        for (uint i = tgid.x * TG + tid; i < V; i += stride) {
            const float v = lr[i];
            if (is_finite(v) && v >= cut) {
                const uint local_slot = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                if (local_slot < LOCAL_CAP) {
                    s_cands[local_slot].val = v;
                    s_cands[local_slot].id = i;
                } else {
                    const uint slot = atomic_fetch_add_explicit(&cand_cnt[row], 1u, memory_order_relaxed);
                    if (slot < p.max_cands) { cr[slot].val = v; cr[slot].id = i; }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), LOCAL_CAP);
    if (n > 0u) {
        if (tid == 0u) s_base = atomic_fetch_add_explicit(&cand_cnt[row], n, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gbase = s_base;
        for (uint j = tid; j < n; j += TG) {
            const uint slot = gbase + j;
            if (slot < p.max_cands) cr[slot] = s_cands[j];
        }
    }
})K",
             name, V, TG);
}

// ------------------------------------------------------------------------------------------------ BitScreen
namespace {
void check_bs(uint32_t D, const char* what) { check(D % 64 == 0 && D > 0 && D <= 8192, what); }
}  // namespace

std::string bs_build(const std::string& name, uint32_t D) {
    check_bs(D, "bs_build");
    const uint32_t KW = D / 32, NSG = (KW + 31) / 32;
    // Lanes past KW only when KW is not a multiple of 32.
    const std::string open = (KW % 32 == 0) ? "{" : "if (kw < KW) {";
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    device uint* W_bits [[buffer(3)]], device float2* W_meta [[buffer(4)]], constant uint& V [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, KW = $u, NSG = $u, QW = $u, QG = $u;
    const uint slot = tgid * 4u + sg;
    if (slot >= V) return;
    const uint R = V >> 11, s = slot / R, r = slot - s * R, row = r * 2048u + s;   // slot = s * R + r owns row r * 2048 + s
    float abs_sum = 0.0f;
    uint pos_cnt = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < NSG; ++k) {
        const uint kw = k * 32u + lane;
        $
            const uint g = kw >> 1;
            const uint4 uq = ld_u32x4(W, (ulong)row * QW + kw * 4u);
            const float sc = bf16f(ld_u16(S, (ulong)row * QG + g)), bi = bf16f(ld_u16(B, (ulong)row * QG + g));
            const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            uint mask = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint wv = ws[j];
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 8u; ++tt) {
                    const float val = fma(sc, float((wv >> (4u * tt)) & 0xFu), bi);
                    if (val >= 0.0f) mask |= (1u << (j * 8u + tt));
                    abs_sum += fabs(val);
                }
            }
            W_bits[(ulong)slot * KW + kw] = mask;
            pos_cnt += popcount(mask);
        }
    }
    const float mean_abs = simd_sum(abs_sum) * (1.0f / float(D));
    const int sum_sign = 2 * int(simd_sum(pos_cnt)) - int(D);
    if (lane == 0u) W_meta[slot] = float2(mean_abs, -3.5f * float(sum_sign));
})K",
             name, D, KW, NSG, D / 8, D / 64, open);
}

std::string bs_quant_x(const std::string& name, uint32_t D) {
    check_bs(D, "bs_quant_x");
    const uint32_t KW = D / 32, NSG = (KW + 31) / 32;
    // The engine dispatches ceil32(KW) threads: threads past KW only when KW is not a multiple of 32.
    const std::string ok = (KW % 32 == 0) ? "true" : "tid < KW";
    return F(R"K(kernel void $(const device half* X [[buffer(0)]], device uint* X_bp [[buffer(1)]], device float* X_pc [[buffer(2)]],
    constant uint& B [[buffer(3)]], uint m [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (m >= B) return;
    constexpr uint D = $u, KW = $u, NSG = $u;
    const bool ok = $;
    half4 xv[8] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
    float sq = 0.0f;
    if (ok) {
        const device half4* xp = (const device half4*)(X + (ulong)m * D + tid * 32u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j];
            xv[j] = v;
            const float4 f = float4(v);
            sq = fma(f.x, f.x, fma(f.y, f.y, fma(f.z, f.z, fma(f.w, f.w, sq))));
        }
    }
    threadgroup float smem[32];
    const float sg_sq = simd_sum(sq);
    if (lane == 0u && sg < NSG) smem[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NSG; ++s) tot_sq += smem[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);   // every simdgroup has read smem[] before it is reused below
    const float rms = sqrt(tot_sq * (1.0f / float(D))) + 1e-6f;
    const float inv_clip = 1.0f / (3.5f * rms);
    uint pc = 0u;
    if (ok) {
        uint bp0 = 0u, bp1 = 0u, bp2 = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float4 f = float4(xv[j]);
            const uint u0 = uint(clamp(rint((f.x * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u1 = uint(clamp(rint((f.y * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u2 = uint(clamp(rint((f.z * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u3 = uint(clamp(rint((f.w * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint sh = j * 4u;
            bp0 |= ((u0 & 1u) << (sh + 0u)) | ((u1 & 1u) << (sh + 1u)) | ((u2 & 1u) << (sh + 2u)) | ((u3 & 1u) << (sh + 3u));
            bp1 |= (((u0 >> 1) & 1u) << (sh + 0u)) | (((u1 >> 1) & 1u) << (sh + 1u)) | (((u2 >> 1) & 1u) << (sh + 2u)) | (((u3 >> 1) & 1u) << (sh + 3u));
            bp2 |= (((u0 >> 2) & 1u) << (sh + 0u)) | (((u1 >> 2) & 1u) << (sh + 1u)) | (((u2 >> 2) & 1u) << (sh + 2u)) | (((u3 >> 2) & 1u) << (sh + 3u));
        }
        const ulong base = (ulong)m * (3u * KW);
        X_bp[base + tid] = bp0;
        X_bp[base + KW + tid] = bp1;
        X_bp[base + 2u * KW + tid] = bp2;
        pc = popcount(bp0) + (popcount(bp1) << 1) + (popcount(bp2) << 2);
    }
    const float sg_pc = float(simd_sum(pc));
    if (lane == 0u && sg < NSG) smem[sg] = sg_pc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_pc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) tot_pc += smem[s];
        X_pc[m] = tot_pc;
    }
})K",
             name, D, KW, NSG, ok);
}

std::string bs_score(const std::string& name, uint32_t D, uint32_t NB) {
    check_bs(D, "bs_score");
    check(NB >= 1 && NB <= 8, "bs_score NB");
    const uint32_t KW = D / 32, NSG = (KW + 31) / 32;
    const bool tail = (KW % 32 != 0);   // lanes past KW read 0
    const std::string ldx = tail ? "const bool ok = idx < KW;\n            x0[b][k] = ok ? xb[idx] : 0u; x1[b][k] = ok ? xb[KW + idx] : 0u; x2[b][k] = ok ? xb[2u * KW + idx] : 0u;"
                                 : "x0[b][k] = xb[idx]; x1[b][k] = xb[KW + idx]; x2[b][k] = xb[2u * KW + idx];";
    const std::string ldw = tail ? "w[k] = (idx < KW) ? wp[idx] : 0u;" : "w[k] = wp[idx];";
    return F(R"K(kernel void $(const device uint* W_bits [[buffer(0)]], const device float2* W_meta [[buffer(1)]], const device uint* X_bp [[buffer(2)]],
    const device float* X_pc [[buffer(3)]], device ArgmaxOut* top2 [[buffer(4)]], constant BitScreenParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint KW = $u, NSG = $u, NB = $u;
    const uint s = tgid * 4u + sg;   // 0..2047
    if (s >= 2048u) return;
    uint x0[NB][NSG], x1[NB][NSG], x2[NB][NSG];
    float xpc[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const device uint* xb = X_bp + (ulong)b * (3u * KW);
        xpc[b] = X_pc[b];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            const uint idx = k * 32u + lane;
            $
        }
    }
    float v0[NB], v1[NB];
    uint i0[NB], i1[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) { v0[b] = -INFINITY; v1[b] = -INFINITY; i0[b] = 0u; i1[b] = 0u; }
    const uint slot0 = s * p.R;
    for (uint r = 0u; r < p.R; ++r) {
        const uint slot = slot0 + r;
        const device uint* wp = W_bits + (ulong)slot * KW;
        uint w[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) { const uint idx = k * 32u + lane; $ }
        const float2 meta = (lane == 0u) ? W_meta[slot] : float2(0.0f);
        const uint orig_row = r * 2048u + s;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            uint c0 = 0u, c1 = 0u, c2 = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < NSG; ++k) {
                c0 += popcount(w[k] & x0[b][k]);
                c1 += popcount(w[k] & x1[b][k]);
                c2 += popcount(w[k] & x2[b][k]);
            }
            const float tot = float(simd_sum(c0 + (c1 << 1) + (c2 << 2)));
            if (lane == 0u) {
                const float sc = (2.0f * tot - xpc[b] + meta.y) * meta.x;
                if (sc > v0[b]) {
                    v1[b] = v0[b]; i1[b] = i0[b];
                    v0[b] = sc;    i0[b] = orig_row;
                } else if (sc > v1[b]) {
                    v1[b] = sc;    i1[b] = orig_row;
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            const ulong dst = (ulong)b * 4096u + (ulong)s * 2u;
            top2[dst + 0u].idx = i0[b]; top2[dst + 0u].val = v0[b];
            top2[dst + 1u].idx = i1[b]; top2[dst + 1u].val = v1[b];
        }
    }
})K",
             name, KW, NSG, NB, ldx, ldw);
}

std::string bs_select(const std::string& name) {
    return F(R"K(kernel void $(const device ArgmaxOut* top2 [[buffer(0)]], const device uint* extra_ids [[buffer(1)]], device uint* cands [[buffer(2)]],
    device uint* cand_cnt [[buffer(3)]], constant BitScreenParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.B) return;
    const device ArgmaxOut* tr = top2 + (ulong)row * 4096u;
    device uint* cd_r = cands + (ulong)row * 256u;
    float lv[16];
    uint li[16];
    float lmax = -INFINITY, lsum = 0.0f;
    uint lmax_slot = 0u, lcnt = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        const ArgmaxOut it = tr[slot_id];
        li[k] = it.idx;
        if (is_finite(it.val)) {
            lv[k] = it.val;
            if (it.val > lmax || (it.val == lmax && slot_id < lmax_slot)) { lmax = it.val; lmax_slot = slot_id; }
            lsum += it.val;
            lcnt += 1u;
        } else {
            lv[k] = -INFINITY;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(lmax, off);
        const uint os = simd_shuffle_down(lmax_slot, off);
        if (is_finite(ov) && (ov > lmax || (ov == lmax && os < lmax_slot))) { lmax = ov; lmax_slot = os; }
    }
    threadgroup float sm_max[8], sm_sum[8];
    threadgroup uint sm_slot[8], sm_cnt[8];
    const float sg_s = simd_sum(lsum);
    const uint sg_c = simd_sum(lcnt);
    if (lane == 0u) { sm_max[sg] = lmax; sm_slot[sg] = lmax_slot; sm_sum[sg] = sg_s; sm_cnt[sg] = sg_c; }
    threadgroup atomic_uint hist[64];
    threadgroup atomic_uint out_n;
    if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&out_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_lo, s_hi, s_inv, s_cut_strict, s_cut_edge;
    threadgroup uint s_best_slot, s_gcnt, s_need_refine, s_refine_above, s_refine_top_bin;
    if (tid == 0u) {
        float gm = -INFINITY, gs = 0.0f;
        uint bs = 0u, gc = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            const float mv = sm_max[k];
            const uint ms = sm_slot[k];
            if (is_finite(mv) && (mv > gm || (mv == gm && ms < bs))) { gm = mv; bs = ms; }
            gs += sm_sum[k];
            gc += sm_cnt[k];
        }
        s_gcnt = gc;
        s_best_slot = bs;
        s_hi = gm;
        s_need_refine = 0u;
        s_refine_above = 0u;
        s_refine_top_bin = 0u;
        if (gc > 0u && is_finite(gm)) {
            cd_r[0] = tr[bs].idx;   // the top item always goes first, so bin ties or overflow cannot drop it
            atomic_store_explicit(&out_n, 1u, memory_order_relaxed);
            float lo = gs / float(gc);
            if (!is_finite(lo) || lo > gm) lo = gm;
            float span = gm - lo;
            if (!is_finite(span) || span < 1e-3f) span = 1e-3f;
            s_lo = lo;
            s_inv = 63.0f / span;
        } else {
            s_lo = 0.0f;
            s_inv = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_gcnt == 0u || !is_finite(s_hi)) {
        const uint n_ex = min(p.n_extra, 256u);
        if (tid < n_ex) cd_r[tid] = extra_ids[tid];
        if (tid == 0u) cand_cnt[row] = n_ex;
        return;
    }

    const uint best_slot = s_best_slot;
    const float lo = s_lo, inv = s_inv;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (is_finite(v) && v >= lo) {
            const uint b = uint(clamp(int((v - lo) * inv), 0, 63));
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_bs = 256u - min(p.n_extra, 128u);
    const uint target_bs = min(192u, max_bs);
    const uint max_rem = max_bs - 1u;
    const uint target_rem = (target_bs > 1u) ? (target_bs - 1u) : 0u;
    if (tid == 0u) {
        uint above = 0u;
        int chosen = -1;
        uint h_chosen = 0u;
        for (int b = 63; b >= 0; --b) {
            const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (above + h >= target_rem) { chosen = b; h_chosen = h; break; }
            above += h;
        }
        if (chosen >= 0) {
            const float gm = s_hi;
            const float b_lo = lo + float(chosen) / inv;
            const float b_hi = (chosen == 63) ? gm : min(gm, lo + float(chosen + 1) / inv);
            if (above + h_chosen > max_rem && (b_hi - b_lo) > 1e-6f) {
                // The boundary bin overflows max_bs: a second 64-bin pass over [b_lo, b_hi].
                s_need_refine = 1u;
                s_refine_above = (chosen == 63) ? 0u : above;
                s_refine_top_bin = (chosen == 63) ? 1u : 0u;
                s_lo = b_lo;
                s_hi = b_hi;
                s_inv = 63.0f / (b_hi - b_lo);
                s_cut_strict = b_hi;
                s_cut_edge = b_lo;
            } else {
                s_cut_strict = (chosen == 63) ? gm : b_hi;
                s_cut_edge = b_lo;
            }
        } else {
            s_cut_strict = lo;
            s_cut_edge = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_need_refine != 0u) {
        if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float lo2 = s_lo, hi2 = s_hi, inv2 = s_inv;
        const bool is_top = (s_refine_top_bin != 0u);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint slot_id = k * 256u + tid;
            if (slot_id == best_slot) continue;
            const float v = lv[k];
            if (is_finite(v) && v >= lo2 && (is_top || v < hi2)) {
                const uint b = uint(clamp(int((v - lo2) * inv2), 0, 63));
                atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint above2 = s_refine_above;
            int chosen2 = 0;
            for (int b = 63; b >= 0; --b) {
                const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above2 + h >= target_rem) { chosen2 = b; break; }
                above2 += h;
            }
            s_cut_strict = (chosen2 == 63) ? hi2 : min(hi2, lo2 + float(chosen2 + 1) / inv2);
            s_cut_edge = lo2 + float(chosen2) / inv2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cut_hi = s_cut_strict, cut_lo = s_cut_edge;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (is_finite(v) && v >= cut_hi) {
            const uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (is_finite(v) && v >= cut_lo && v < cut_hi) {
            const uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_bs = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_bs);
    const uint n_ex = min(p.n_extra, 256u - n_bs);
    if (tid < n_ex) cd_r[n_bs + tid] = extra_ids[tid];
    if (tid == 0u) cand_cnt[row] = n_bs + n_ex;
})K",
             name);
}

std::string bs_rescore(const std::string& name, uint32_t K) {
    check(K % 32 == 0 && K > 0, "bs_rescore");
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* X [[buffer(3)]], const device uint* cands [[buffer(4)]], const device uint* cand_cnt [[buffer(5)]],
    device float* Y [[buffer(6)]], device ArgmaxOut* parts [[buffer(7)]], constant QmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint K = $u, KW = K >> 3, KG = K >> 6;
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint o = tgid.x * 4u + sg;   // 0..255
    const uint cnt = cand_cnt[row];
    const device half* xr = X + (ulong)row * K;
    const device uint* cr = cands + (ulong)row * 256u;
    device float* yr = Y + (ulong)row * 256u;
    float sg_best_v = -INFINITY;
    uint sg_best_i = 0u;
    if (o < cnt) {
        const uint ro = cr[o];
        float acc = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint k0 = wi << 3, g = wi >> 3;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + k0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; j++) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
            const uint4 uq = ld_u32x4(W, (ulong)ro * KW + wi);
            const float sc = bf16f(ld_u16(S, (ulong)ro * KG + g)), bi = bf16f(ld_u16(B, (ulong)ro * KG + g));
            acc = fma(sc, dot32(uq, xv), fma(bi, xs, acc));
        }
        const float v = simd_sum(acc);
        if (lane == 0u) {
            yr[o] = v;
            if (is_finite(v)) { sg_best_v = v; sg_best_i = ro; }
        }
    } else if (lane == 0u) {
        yr[o] = -INFINITY;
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
        parts[(ulong)row * 64u + tgid.x].val = bv;
        parts[(ulong)row * 64u + tgid.x].idx = bi;
    }
})K",
             name, K);
}

// ------------------------------------------------------------------------------------------------ library
std::string head_name(int role, const HeadShape& s) {
    check(role >= 0 && role < HD_COUNT, "head_name role");
    switch (role) {
        case HD_QMV_MAX: return F("g_hd_qmv_max_n$_k$", s.V, s.H);
        case HD_QMV_MAX_IDX: return F("g_hd_qmv_max_idx_k$", s.H);
        case HD_MMA_MAX_A16: return F("g_hd_mma_max_n$_k$_a16", s.V, s.H);
        case HD_MMA_MAX_U: return F("g_hd_mma_max_n$_k$_u", s.V, s.H);
        case HD_MMA_MAX_IDX: return F("g_hd_mma_max_idx_k$_u", s.H);
        case HD_TILED_MAX_A16: return F("g_hd_tiled_max_n$_k$_a16", s.V, s.H);
        case HD_TILED_MAX_U: return F("g_hd_tiled_max_n$_k$_u", s.V, s.H);
        case HD_LOGIT_MAX2: return F("g_hd_logit_max2_tg$", kTG);
        case HD_LOGIT_COMPACT: return F("g_hd_logit_compact_v$_tg$", s.V, kTG);
        case HD_BS_BUILD: return F("g_hd_bs_build_d$", s.H);
        case HD_BS_QUANT_X: return F("g_hd_bs_quant_x_d$", s.H);
        case HD_BS_SCORE1: case HD_BS_SCORE2: case HD_BS_SCORE3: return F("g_hd_bs_score_b$_d$", role - HD_BS_SCORE1 + 1, s.H);
        case HD_BS_SELECT: return "g_hd_bs_select";
        default: return F("g_hd_bs_rescore_k$", s.H);
    }
}

bool head_supported(const HeadShape& s, std::string* why_not) {
    // H: K of the 64-wide Q4 groups and of the 8x8 GEMM steps, and BitScreen's D (FC_BS_D range). V: 64-column tiles.
    if (s.H > 0 && s.H % 64 == 0 && s.H <= 8192 && s.V > 0 && s.V % 64 == 0) return true;
    if (why_not != nullptr)
        *why_not = F("head templates need hidden % 64 == 0 and <= 8192, vocabulary % 64 == 0 (hidden=$ vocabulary=$)", s.H, s.V);
    return false;
}

Library head_library(const HeadShape& s, bool with_prelude, std::string* why_not) {
    if (!head_supported(s, why_not)) return {};
    std::vector<std::pair<int, std::string>> ks;
    auto put = [&](int role, std::string code) { ks.emplace_back(role, std::move(code)); };
    auto nm = [&](int role) { return head_name(role, s); };
    put(HD_QMV_MAX, gemv1(nm(HD_QMV_MAX), s.V, s.H, 1, 1, "argmax"));
    put(HD_QMV_MAX_IDX, head_qmv_max_indexed(nm(HD_QMV_MAX_IDX), s.H));
    put(HD_MMA_MAX_A16, head_mma_max(nm(HD_MMA_MAX_A16), s.V, s.H, true));
    put(HD_MMA_MAX_U, head_mma_max(nm(HD_MMA_MAX_U), s.V, s.H, false));
    put(HD_MMA_MAX_IDX, head_mma_max_indexed(nm(HD_MMA_MAX_IDX), s.H));
    put(HD_TILED_MAX_A16, head_tiled_max(nm(HD_TILED_MAX_A16), s.V, s.H, true));
    put(HD_TILED_MAX_U, head_tiled_max(nm(HD_TILED_MAX_U), s.V, s.H, false));
    put(HD_LOGIT_MAX2, head_logit_max2(nm(HD_LOGIT_MAX2), kTG));
    put(HD_LOGIT_COMPACT, head_logit_compact(nm(HD_LOGIT_COMPACT), s.V, kTG));
    put(HD_BS_BUILD, bs_build(nm(HD_BS_BUILD), s.H));
    put(HD_BS_QUANT_X, bs_quant_x(nm(HD_BS_QUANT_X), s.H));
    for (uint32_t nb = 1; nb <= 3; ++nb) put(HD_BS_SCORE1 + static_cast<int>(nb) - 1, bs_score(nm(HD_BS_SCORE1 + static_cast<int>(nb) - 1), s.H, nb));
    put(HD_BS_SELECT, bs_select(nm(HD_BS_SELECT)));
    put(HD_BS_RESCORE, bs_rescore(nm(HD_BS_RESCORE), s.H));
    Library out;
    std::vector<std::string> parts;
    if (with_prelude) parts = {prelude(), gemv_helpers(), tiled_helpers()};
    parts.push_back(head_helpers());
    for (auto& [role, code] : ks) {
        parts.push_back(std::move(code));
        out.kernels.push_back(nm(role));
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
