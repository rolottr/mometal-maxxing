// Kernel generator templates, attention layers. See kgen_attn.hpp.
#include "kgen_attn.hpp"
#include "kgen_util.hpp"

#include <vector>

namespace kgen {
using namespace kgen::util;

// ------------------------------------------------------------------------------------------------ projections and head
std::string argmax2(const std::string& name) {
    return F(R"K(// Per-row argmax over the per-threadgroup maxima; NaN and infinity never win, ties go to the lower index.
kernel void $(const device ArgmaxOut* parts [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& N [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 tg_size [[threads_per_threadgroup]]) {
    const device ArgmaxOut* pr = parts + (ulong)tgid.y * N;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < N; i += tg_size.x) {
        const float v = pr[i].val; const uint idx = pr[i].idx;
        if (is_finite(v) && (v > best_v || (v == best_v && idx < best_i))) { best_v = v; best_i = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off); const uint oi = simd_shuffle_down(best_i, off);
        if (is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint s_i[32];
    const uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = (tg_size.x + 31u) >> 5;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off); const uint oi = simd_shuffle_down(best_i, off);
            if (is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) out[tgid.y] = best_i;
    }
})K",
             name);
}

Library attn_library(const AttnShapes& s, bool aligned, std::string* why_not) {
    const uint32_t H = s.hidden, NQ = 2 * s.Hq * s.D, NKV = s.Hkv * s.D, NL = s.vocab;
    // gemm_q4 with TN = 4: every segment a multiple of 32 rows, K a multiple of 64.
    const char* bad = nullptr;
    if (H == 0 || NQ == 0 || NKV == 0 || NL == 0) bad = "zero shape";
    else if (H % 64 != 0) bad = "hidden size must be a multiple of 64";
    else if (NQ % 32 != 0 || NKV % 32 != 0 || NL % 32 != 0) bad = "q, k, v and vocabulary rows must be multiples of 32";
    if (bad != nullptr) {
        if (why_not != nullptr) *why_not = bad;
        return {};
    }
    const std::string sfx = aligned ? "_a16" : "_u";
    GemmQ4 qkv;
    qkv.name = "g_fa_qkv" + sfx;
    qkv.M = 8; qkv.K = H; qkv.NW = 1; qkv.TN = 4; qkv.KS = 8; qkv.SK = 1; qkv.epi = "store"; qkv.aligned = aligned;
    qkv.segs = {NQ, NKV, NKV};
    GemmQ4 lmh;
    lmh.name = F("g_lmhead_max_n$_k$$", NL, H, sfx);
    lmh.M = 8; lmh.N = NL; lmh.K = H; lmh.NW = 1; lmh.TN = 4; lmh.KS = 8; lmh.SK = 1; lmh.epi = "argmax"; lmh.aligned = aligned;
    lmh.red_pad = 65;
    const std::string am2 = "g_argmax2";
    Library out;
    out.source = join({prelude(), gemm_q4(qkv), gemm_q4(lmh), argmax2(am2)}, "\n\n") + "\n";
    out.kernels = {qkv.name, lmh.name, am2};
    return out;
}

// ------------------------------------------------------------------------------------------------ attention core
std::string attn_structs() {
    return R"K(struct FullAttnParams { uint M; uint Hq; uint Hkv; uint D; uint rotary_dim; uint pos; uint kv_len; float rope_theta; float eps;
                        float scale; uint num_splits; int rope_offset; uint win_sink; uint win_recent; };
struct UnifiedAttnParams { uint Q_batch; uint kv_len; uint q_start_pos; uint num_splits; float scale_log2; uint window_size;
                           uint sink_tokens; uint ring_capacity; uint mask_mode; uint mask_base_pos; uint min_q_pos; uint max_q_pos;
                           uint use_page_table; uint num_active_pages; uint page_table_stride; uint num_q_heads; uint num_kv_heads;
                           uint head_dim; uint flags; uint pad0; };
struct TreeParams { uint is_tree; uint n_nodes; uint mask_base_pos; uint pad0; uint mask[16]; uint depth[16]; int parent[16];
                    int gdn_load[16]; int gdn_save[16]; };
struct KvSlabTableRW { device uchar* k_slab[32]; device uchar* v_slab[32]; device half2* ks_slab[32]; device half2* vs_slab[32]; };
struct KvSlabTableRO { const device uchar* k_slab[32]; const device uchar* v_slab[32]; const device half2* ks_slab[32];
                       const device half2* vs_slab[32]; };
inline half2 clamp_h2(float2 x) { return half2(clamp(x, float2(-65504.0f), float2(65504.0f))); }
// NeoX RoPE on v[0..7] (32 lanes x 8 = 256 dims) when rotary_dim is a multiple of 64.
inline void rope_regs(thread float (&v)[8], uint rotary_dim, float rope_theta, int pos_val, uint lane) {
    const uint rot = min(rotary_dim, 256u) & ~1u;
    const uint half_rot = rot >> 1;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5, 4u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        const float pos_f = float(pos_val);
        float c;
        const float s = sincos(pos_f * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * s);
        v[b + hr_blocks] = fma(x1, c,  x0 * s);
    }
}
)K";
}

namespace {

// RoPE position of query token t: sequential from p.pos, or the tree node's depth past mask_base_pos.
const char* rope_pos(bool tree) { return tree ? "int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset" : "int(p.pos + t) + p.rope_offset"; }

}  // namespace

std::string attn_q_prep(const std::string& name, uint32_t D, bool tree) {
    check(D == 256, "attn_q_prep (head_dim 256)");
    const char* tp = tree ? ", constant TreeParams& tp [[buffer(6)]]" : "";
    const char* guard = tree ? " || t >= 16u" : "";
    return F(R"K(kernel void $(const device float* q_proj [[buffer(0)]], const device ushort* q_norm [[buffer(1)]],
    device float* q_out [[buffer(2)]], device float* gate_out [[buffer(3)]], constant FullAttnParams& p [[buffer(4)]]$,
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = $u;
    const uint h = tgid.x, t = tgid.y;
    if (h >= p.Hq || t >= p.M$) return;
    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * D);
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * D;
    float v[8];
    float sq = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
        const uint idx = i * 32u + lane;
        const float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[D + idx];
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    for (uint i = 0u; i < 8u; i++) v[i] = v[i] * inv_rms * bf16f(q_norm[i * 32u + lane]);
    rope_regs(v, p.rotary_dim, p.rope_theta, $, lane);
    device float* qdst = q_out + ((ulong)t * p.Hq + h) * D;
    for (uint i = 0u; i < 8u; i++) qdst[i * 32u + lane] = v[i];
})K",
             name, tp, D, guard, rope_pos(tree));
}

std::string attn_kv_prep(const std::string& name, uint32_t D, bool tree) {
    check(D == 256, "attn_kv_prep (head_dim 256)");
    const char* tp = tree ? ", constant TreeParams& tp [[buffer(11)]]" : "";
    const char* guard = tree ? " || t >= 16u" : "";
    // One 64-element group of K or V: lane holds elements a and b; scale and minimum stored as half2 per group.
    auto quant = [](const char* a, const char* b, const char* sb, const char* dst) {
        return F(R"K(        {
            const float qa = clamp(($), -65504.0f, 65504.0f), qb = clamp(($), -65504.0f, 65504.0f);
            const float mn = simd_min(min(qa, qb)), mx = simd_max(max(qa, qb));
            const half mn_h = clamp_h(mn);
            const float mn_q = float(mn_h);
            const float rng = max(0.0f, mx - mn_q);
            const half fs_h = clamp_h((rng > 1e-12f) ? (rng / QMAX) : 0.0f);
            const float fs_q = float(fs_h);
            const float inv = (fs_q > 0.0f && is_finite(fs_q)) ? (1.0f / fs_q) : 0.0f;
            if (lane == 0u) $[g] = half2(fs_h, mn_h);
            $[(2u * g) * 32u + lane]      = uchar(uint(clamp(rint((qa - mn_q) * inv), 0.0f, QMAX)));
            $[(2u * g + 1u) * 32u + lane] = uchar(uint(clamp(rint((qb - mn_q) * inv), 0.0f, QMAX)));
        })K",
                 a, b, sb, dst, dst);
    };
    return F(R"K(kernel void $(const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant FullAttnParams& p [[buffer(3)]], constant KvSlabTableRW& slabs [[buffer(8)]],
    const device uint* phys_page_table [[buffer(9)]]$, uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = $u;
    constexpr float QMAX = 255.0f;
    const uint h = tgid.x, t = tgid.y;
    if (h >= p.Hkv || t >= p.M$) return;
    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * D;
    float kv[8], vv[8];
    float sq = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
        const uint idx = i * 32u + lane;
        const float x = ksrc[idx];
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = vsrc[idx];
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    for (uint i = 0u; i < 8u; i++) kv[i] = kv[i] * inv_rms * bf16f(k_norm[i * 32u + lane]);
    rope_regs(kv, p.rotary_dim, p.rope_theta, $, lane);
    const uint log_tok = p.pos + t;
    const uint entry = phys_page_table[log_tok >> 5];
    const uint sidx = (entry >> 16) & 15u, pg_s = entry & 0xFFFFu, tok_pg = log_tok & 31u;
    const ulong row = ((ulong)pg_s * p.Hkv + h) * 32ul + tok_pg;
    device uchar* kdst = slabs.k_slab[sidx] + row * D;
    device uchar* vdst = slabs.v_slab[sidx] + row * D;
    device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
    device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;
    for (uint g = 0u; g < 4u; g++) {
$
$
    }
})K",
             name, tp, D, guard, rope_pos(tree), quant("kv[2u * g]", "kv[2u * g + 1u]", "ksbd", "kdst"),
             quant("vv[2u * g]", "vv[2u * g + 1u]", "vsbd", "vdst"));
}

std::string attn_bq(const std::string& name, uint32_t D, uint32_t GQA, uint32_t NQ8) {
    // 128 threads: four simdgroups of 64 dims; the empty-split path covers the tile's rows with one thread each.
    check(D == 256 && GQA >= 1 && NQ8 >= 1 && 8 * NQ8 <= 128, "attn_bq (head_dim 256, 1 <= NQ8 <= 16)");
    // One tile of 16 KV tokens, shared by the interior loop (no mask) and the tail loop (mask, partial tiles).
    auto scores = [](bool masked) {
        auto load = [masked](const char* c) {   // c: k or v
            return masked ? F(R"K(            if (ki * 8u + fm < tile_valid_k) unpack_kv8($_slab, $s_slab, row_base + ki * 8u + fm, g, b, $f);
            else { for (uint d = 0u; d < 8u; ++d) $f[d] = half2(0.0h); })K",
                              c, c, c, c)
                          : F("            unpack_kv8($_slab, $s_slab, row_base + ki * 8u + fm, g, b, $f);", c, c, c);
        };
        const char* soft = masked ? R"K(            const uint q_row = q_row_base + r;
            const bool vis = (q_row < total_q_rows) && (sm_k < tile_valid_k) && mask_ok(q_row / GQA, kv_base_tok + sm_k, p, dag_masks);
            const float sc = vis ? ((float(sRed0[idx]) + float(sRed1[idx])) + (float(sRed2[idx]) + float(sRed3[idx]))) : -INFINITY;
            float rmax = sc;
            rmax = max(rmax, simd_shuffle_xor(rmax, 1u)); rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 4u)); rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
            float al = 1.0f, pv = 0.0f;
            if (rmax > -INFINITY) {
                const float mp = m_ref[sr];
                if (mp == -INFINITY)       { m_ref[sr] = rmax; al = 0.0f; }
                else if (rmax > mp + 4.0f) { m_ref[sr] = rmax; al = exp2(mp - m_ref[sr]); }
                pv = vis ? exp2(sc - m_ref[sr]) : 0.0f;
                float tl = pv;
                tl += simd_shuffle_xor(tl, 1u); tl += simd_shuffle_xor(tl, 2u);
                tl += simd_shuffle_xor(tl, 4u); tl += simd_shuffle_xor(tl, 8u);
                row_sum[sr] = fma(row_sum[sr], al, tl);
            })K"
                                  : R"K(            const float sc = (float(sRed0[idx]) + float(sRed1[idx])) + (float(sRed2[idx]) + float(sRed3[idx]));
            float rmax = sc;
            rmax = max(rmax, simd_shuffle_xor(rmax, 1u)); rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 4u)); rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
            const float mp = m_ref[sr];
            float al = 1.0f;
            if (mp == -INFINITY)       { m_ref[sr] = rmax; al = 0.0f; }
            else if (rmax > mp + 4.0f) { m_ref[sr] = rmax; al = exp2(mp - m_ref[sr]); }
            const float pv = exp2(sc - m_ref[sr]);
            float tl = pv;
            tl += simd_shuffle_xor(tl, 1u); tl += simd_shuffle_xor(tl, 2u);
            tl += simd_shuffle_xor(tl, 4u); tl += simd_shuffle_xor(tl, 8u);
            row_sum[sr] = fma(row_sum[sr], al, tl);)K";
        return F(R"K(        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < 2u; ++ki) {
            half2 kf[8];
$
            simdgroup_half8x8 S_T[NQ8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < NQ8; ++qi) S_T[qi] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 K_mat;
                K_mat.thread_elements()[0] = kf[di].x; K_mat.thread_elements()[1] = kf[di].y;
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_multiply_accumulate(S_T[qi], K_mat, Q_perm[qi][di], S_T[qi]);
            }
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < NQ8; ++qi) {
                const uint r0 = qi * 8u + fn;
                my_sRed[(r0 + 0u) * 16u + ki * 8u + fm] = S_T[qi].thread_elements()[0];
                my_sRed[(r0 + 1u) * 16u + ki * 8u + fm] = S_T[qi].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint sr = 0u; sr < NQ8; ++sr) {
            const uint r = (sg * NQ8 + sr) * 2u + sm_half;
            const uint idx = r * 16u + sm_k;
$
            sP[idx] = half(pv);
            if (sm_k == 0u) sAlpha[r] = al;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < NQ8; ++qi) {
            const float al = sAlpha[qi * 8u + fm];
            if (simd_any(al != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    O_f[qi][di].thread_elements()[0] = (al == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[0] * al);
                    O_f[qi][di].thread_elements()[1] = (al == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[1] * al);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < 2u; ++ki) {
            half2 vf[8];
$
            simdgroup_half8x8 P_mat[NQ8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_load(P_mat[qi], sP + (qi * 8u) * 16u + ki * 8u, 16);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 V_mat;
                V_mat.thread_elements()[0] = vf[di].x; V_mat.thread_elements()[1] = vf[di].y;
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_multiply_accumulate(O_f[qi][di], P_mat[qi], V_mat, O_f[qi][di]);
            }
        })K",
                 load("k"), soft, load("v"));
    };
    const char* tile_addr = R"K(        const uint entry = phys_pt[kv_base_tok >> 5];
        const uint paged_sidx = (entry >> 16) & 15u, paged_pg = entry & 0xFFFFu, paged_toff = kv_base_tok & 31u;
        const ulong row_base = ((ulong)paged_pg * p.num_kv_heads + kv_h) * 32ul + paged_toff;
        const device uchar* k_slab = slabs->k_slab[paged_sidx];
        const device half2* ks_slab = slabs->ks_slab[paged_sidx];
        const device uchar* v_slab = slabs->v_slab[paged_sidx];
        const device half2* vs_slab = slabs->vs_slab[paged_sidx];)K";
    return F(R"K(// Tree or causal visibility of KV position kp for query token qt (mask_mode 1 or 0, no window).
inline bool mask_ok(uint qt, uint kp, constant UnifiedAttnParams& p, const device uint* dag_masks) {
    if (p.mask_mode == 1u) {
        if (kp > dag_masks[qt * 8u + 0u]) return false;
        if (kp >= p.mask_base_pos) {
            const uint rel = kp - p.mask_base_pos;
            if (rel >= 192u) return false;
            if (((dag_masks[qt * 8u + 2u + (rel >> 5)] >> (rel & 31u)) & 1u) == 0u) return false;
        }
        return true;
    }
    return kp <= p.q_start_pos + qt;
}
// 16 values of one 8-bit KV row: g = 64-element group, b = 16-element block within it.
inline void unpack_kv8(const device uchar* slab, const device half2* slab_sb, ulong row, uint g, uint b, thread half2 (&out)[8]) {
    const half2 sb = slab_sb[row * 4ul + g];
    const half2 hs = half2(sb.x), hb = half2(sb.y);
    const uint4 u = *(const device uint4*)(slab + row * 256ul + g * 64u + b * 16u);
    const uchar4 c0 = as_type<uchar4>(u.x), c1 = as_type<uchar4>(u.y), c2 = as_type<uchar4>(u.z), c3 = as_type<uchar4>(u.w);
    out[0] = fma(half2(c0.x, c0.y), hs, hb); out[1] = fma(half2(c0.z, c0.w), hs, hb);
    out[2] = fma(half2(c1.x, c1.y), hs, hb); out[3] = fma(half2(c1.z, c1.w), hs, hb);
    out[4] = fma(half2(c2.x, c2.y), hs, hb); out[5] = fma(half2(c2.z, c2.w), hs, hb);
    out[6] = fma(half2(c3.x, c3.y), hs, hb); out[7] = fma(half2(c3.z, c3.w), hs, hb);
}
// Attention pass for one KV head, a tile of 8 * NQ8 query rows (token x query head) and one KV split, 16 KV tokens per step.
// Grid: (ceil(Q_batch * GQA / BQ), Hkv, splits), 128 threads: simdgroup g owns head dims g*64 .. g*64+63.
kernel void $(const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]], const device uchar* V_cache [[buffer(2)]],
    const device float* Z_gate [[buffer(5)]], device void* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant UnifiedAttnParams& p [[buffer(8)]], const device uint* dag_masks [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, BK = 16u, NQ8 = $u, BQ = 8u * NQ8, GQA = $u;
    threadgroup half sRed[4 * BQ * 16], sP[BQ * 16];
    threadgroup float sAlpha[BQ];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
    const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint eff_kv_len = min(p.kv_len, max_kv_for_qtile + 1u);
    const uint total_v_tiles = (eff_kv_len + BK - 1u) / BK;
    const uint q_div = total_v_tiles / p.num_splits, r_rem = total_v_tiles % p.num_splits;
    const uint v_start = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end = v_start + q_div + (split_idx < r_rem ? 1u : 0u);
    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            if (tid < BQ) {
                const uint q_row = q_row_base + tid;
                if (q_row < total_q_rows)
                    Part_LSE[((ulong)(q_row / GQA) * p.num_q_heads + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] = -INFINITY;
            }
        } else {
            for (uint r = 0u; r < BQ; ++r) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const ulong row_off = ((ulong)(q_row / GQA) * p.num_q_heads + kv_h * GQA + (q_row % GQA)) * D;
                    *(device half2*)((device half*)Out_or_PartO + row_off + tid * 2u) = half2(0.0h);
                }
            }
        }
        return;
    }
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, g = sg;
    simdgroup_half8x8 Q_perm[NQ8][8];
    const uint q_dim_base = g * 64u + 16u * (fm >> 1) + (fm & 1u);
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        const uint qr0 = q_row_base + qi * 8u + fn, qr1 = qr0 + 1u;
        const bool ok0 = (qr0 < total_q_rows), ok1 = (qr1 < total_q_rows);
        const uint qt0 = ok0 ? (qr0 / GQA) : 0u, qh0 = ok0 ? (kv_h * GQA + (qr0 % GQA)) : 0u;
        const uint qt1 = ok1 ? (qr1 / GQA) : 0u, qh1 = ok1 ? (kv_h * GQA + (qr1 % GQA)) : 0u;
        const ulong off0 = ((ulong)qt0 * p.num_q_heads + qh0) * D, off1 = ((ulong)qt1 * p.num_q_heads + qh1) * D;
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < 8u; ++di) {
            const uint dim = q_dim_base + di * 2u;
            const float q0 = ok0 ? Q[off0 + dim] : 0.0f, q1 = ok1 ? Q[off1 + dim] : 0.0f;
            Q_perm[qi][di].thread_elements()[0] = half(q0 * p.scale_log2);
            Q_perm[qi][di].thread_elements()[1] = half(q1 * p.scale_log2);
        }
    }
    simdgroup_float8x8 O_f[NQ8][8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) O_f[qi][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const device KvSlabTableRO* slabs = (const device KvSlabTableRO*)K_cache;
    const device uint* phys_pt = (const device uint*)V_cache;
    const uint sm_half = lane >> 4, sm_k = lane & 15u;
    float m_ref[NQ8], row_sum[NQ8];
    #pragma clang loop unroll(full)
    for (uint sr = 0u; sr < NQ8; ++sr) { m_ref[sr] = -INFINITY; row_sum[sr] = 0.0f; }
    threadgroup half* my_sRed = sRed + g * (BQ * 16u);
    threadgroup half *sRed0 = sRed, *sRed1 = sRed + BQ * 16u, *sRed2 = sRed + 2u * BQ * 16u, *sRed3 = sRed + 3u * BQ * 16u;
    const uint unmasked_end = (p.mask_mode == 0u) ? min(eff_kv_len, p.q_start_pos + qt_min + 1u) : min(eff_kv_len, p.mask_base_pos);
    const uint interior_end = min(v_end, unmasked_end / BK);
    const uint vt_tail_start = max(v_start, interior_end);
    for (uint vt = v_start; vt < interior_end; ++vt) {     // KV tiles that no query row masks
        const uint kv_base_tok = vt * BK;
$
$
    }
    for (uint vt = vt_tail_start; vt < v_end; ++vt) {       // masked and partial tiles
        const uint kv_base_tok = vt * BK;
        const uint tile_valid_k = (kv_base_tok < eff_kv_len) ? min(BK, eff_kv_len - kv_base_tok) : 0u;
        if (tile_valid_k == 0u) continue;
$
$
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_k == 0u) {
        #pragma clang loop unroll(full)
        for (uint sr = 0u; sr < NQ8; ++sr) {
            const uint r = (sg * NQ8 + sr) * 2u + sm_half;
            const uint q_row = q_row_base + r;
            const bool valid = (row_sum[sr] > 0.0f && m_ref[sr] > -INFINITY);
            sAlpha[r] = valid ? (1.0f / row_sum[sr]) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows)
                Part_LSE[((ulong)(q_row / GQA) * p.num_q_heads + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] =
                    valid ? (m_ref[sr] + log2(row_sum[sr])) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        const uint r = qi * 8u + fm, q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt = q_row / GQA, qh = kv_h * GQA + (q_row % GQA);
            const float inv_l = sAlpha[r];
            if (p.num_splits == 1u) {
                const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    const uint col = g * 64u + b * 16u + di * 2u;
                    float v0 = O_f[qi][di].thread_elements()[0] * inv_l;
                    float v1 = O_f[qi][di].thread_elements()[1] * inv_l;
                    const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                    v0 *= sigmoid(zv.x);
                    v1 *= sigmoid(zv.y);
                    *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_h2(float2(v0, v1));
                }
            } else {
                device half* po_dst = (device half*)Out_or_PartO + ((((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    const uint col = g * 64u + b * 16u + di * 2u;
                    *(device half2*)(po_dst + col) = clamp_h2(float2(O_f[qi][di].thread_elements()[0] * inv_l, O_f[qi][di].thread_elements()[1] * inv_l));
                }
            }
        }
    }
})K",
             name, D, NQ8, GQA, tile_addr, scores(false), tile_addr, scores(true));
}

std::string attn_combine(const std::string& name, uint32_t D) {
    check(D == 256, "attn_combine (head_dim 256: 128 threads x 2 dims)");
    return F(R"K(// Combine up to 128 KV splits by their log-sum-exp, gate with sigmoid(z), write half. Grid: (Hq, Q_batch), 128 threads.
kernel void $(const device half* Part_O [[buffer(0)]], const device float* Part_LSE [[buffer(1)]],
    const device float* Z_gate [[buffer(2)]], device half* Out [[buffer(3)]], constant UnifiedAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint qh = tgid.x, qt = tgid.y;
    if (qh >= p.num_q_heads || qt >= p.Q_batch) return;
    const ulong slot_base = ((ulong)qt * p.num_q_heads + qh) * p.num_splits;
    const ulong out_base = ((ulong)qt * p.num_q_heads + qh) * $u;
    threadgroup float sRed4[4], sW[128];
    const float raw_lse = (tid < p.num_splits) ? Part_LSE[slot_base + tid] : -INFINITY;
    const float lse = isfinite(raw_lse) ? raw_lse : -INFINITY;
    const float sg_max = simd_max(lse);
    if (lane == 0u) sRed4[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_max = max(max(sRed4[0], sRed4[1]), max(sRed4[2], sRed4[3]));
    const float w = (tid < p.num_splits && isfinite(g_max) && isfinite(lse)) ? exp2(lse - g_max) : 0.0f;
    const float sg_sum = simd_sum(w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sRed4[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_sum = (sRed4[0] + sRed4[1]) + (sRed4[2] + sRed4[3]);
    const float inv_s = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    if (tid < p.num_splits) sW[tid] = w * inv_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d2 = tid * 2u;
    float2 acc = float2(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float ws = sW[s];
        if (ws == 0.0f) continue;
        const half2 pv = *(const device half2*)(Part_O + (slot_base + s) * $ul + d2);
        acc = fma(float2(pv), float2(ws), acc);
    }
    const float2 zv = *(const device float2*)(Z_gate + out_base + d2);
    acc.x *= sigmoid(zv.x);
    acc.y *= sigmoid(zv.y);
    *(device half2*)(Out + out_base + d2) = clamp_h2(acc);
})K",
             name, D, D);
}

Library attn_core_library(const AttnShapes& s, uint32_t NQ8, std::string* why_not) {
    // The templates' shape constraints, checked up front so an unsupported model keeps the hand-written path.
    const char* bad = nullptr;
    if (s.D != 256) bad = "attention core needs head_dim 256";
    else if (s.Hkv == 0 || s.Hq == 0 || s.Hq % s.Hkv != 0) bad = "query heads must be a nonzero multiple of KV heads";
    else if (NQ8 == 0 || 8 * NQ8 > 128) bad = "query tile must be 8 to 128 rows";
    if (bad != nullptr) {
        if (why_not != nullptr) *why_not = bad;
        return {};
    }
    const std::string bq = F("g_fa_attn_bq$", 8 * NQ8);
    Library out;
    out.kernels = {"g_fa_q_prep_seq", "g_fa_q_prep_tree", "g_fa_kv_prep_seq", "g_fa_kv_prep_tree", bq, "g_fa_attn_combine"};
    const std::vector<std::string> src = {prelude(),
                                          attn_structs(),
                                          attn_q_prep(out.kernels[0], s.D, false),
                                          attn_q_prep(out.kernels[1], s.D, true),
                                          attn_kv_prep(out.kernels[2], s.D, false),
                                          attn_kv_prep(out.kernels[3], s.D, true),
                                          attn_bq(bq, s.D, s.Hq / s.Hkv, NQ8),
                                          attn_combine(out.kernels[5], s.D)};
    out.source = join(src, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
