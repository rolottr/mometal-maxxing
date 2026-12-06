// Kernel generator templates, vocabulary head and BitScreen. See kgen_head.hpp.
#include "kgen_head.hpp"
#include "kgen_util.hpp"

#include <utility>
#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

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
    return R"K(struct BitScreenParams { uint V; uint B; uint n_extra; uint R; };
)K";
}

// ------------------------------------------------------------------------------------------------ LM head with maxima
std::string head_mma_max(const std::string& name, uint32_t N, uint32_t K, bool aligned) {
    check(N % 32 == 0 && N > 0 && K % 64 == 0 && K > 0, "head_mma_max");
    return mma_argmax_guarded(name, N, K, aligned);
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

}  // namespace kgen
