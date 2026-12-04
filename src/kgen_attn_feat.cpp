// Attention kernel templates for Quest, M-RoPE and the MTP head. See kgen_attn_feat.hpp.
#include "kgen_attn_feat.hpp"
#include "kgen_attn.hpp"
#include "kgen_attn_rest.hpp"
#include "kgen_util.hpp"

#include <vector>

namespace kgen {
using namespace kgen::util;

std::string attn_feat_helpers(const AttnFeatShape& s) {
    check(s.D == 256 && s.Hkv > 0, "attn_feat_helpers (head_dim 256)");
    return F(R"K(struct QuestParams { uint kv_len; uint Hq; uint Hkv; uint M; uint start_page; uint end_page; uint total_pages; uint sink_pages;
                     uint recent_start_page; uint budget_pages; uint max_active_pages; uint score_stride; };
struct TreeParams { uint is_tree; uint n_nodes; uint mask_base_pos; uint pad0; uint mask[16]; uint depth[16]; int parent[16];
                    int gdn_load[16]; int gdn_save[16]; };
struct KvSlabTableRW { device uchar* k_slab[16]; device uchar* v_slab[16]; device half2* ks_slab[16]; device half2* vs_slab[16]; };
// NeoX RoPE on v[0..7] (32 lanes x 8 = 256 dims) with M-RoPE positions: rotated pair j takes pos3d_row[j % 3].
// rotary_dim a multiple of 64.
inline void af_mrope_regs(thread float (&v)[8], uint rotary_dim, float rope_theta, const device int* pos3d_row, uint lane) {
    const uint rot = min(rotary_dim, 256u) & ~1u;
    const uint half_rot = rot >> 1;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5, 4u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        const float pos_f = float(pos3d_row[j % 3u]);
        float c;
        const float s = sincos(pos_f * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * s);
        v[b + hr_blocks] = fma(x1, c,  x0 * s);
    }
}
// Causal or tree visibility of KV position kp for query token qt (mask_mode 0 or 1) under the sliding window: with
// window_size > 0, positions at or past sink_tokens that are older than the query's window are hidden.
inline bool af_mask_win(uint qt, uint kp, constant UnifiedAttnParams& p, const device uint* dag_masks) {
    if (p.mask_mode == 1u) {
        if (kp > dag_masks[qt * 8u + 0u]) return false;
        if (p.window_size > 0u && kp >= p.sink_tokens) {
            const uint qp_seq = dag_masks[qt * 8u + 1u];
            const uint q_min = (qp_seq + 1u > p.window_size) ? (qp_seq + 1u - p.window_size) : 0u;
            if (kp < q_min) return false;
        }
        if (kp >= p.mask_base_pos) {
            const uint rel = kp - p.mask_base_pos;
            if (rel >= 192u) return false;
            if (((dag_masks[qt * 8u + 2u + (rel >> 5)] >> (rel & 31u)) & 1u) == 0u) return false;
        }
        return true;
    }
    const uint qp = p.q_start_pos + qt;
    if (kp > qp) return false;
    if (p.window_size > 0u && kp >= p.sink_tokens) {
        const uint q_min = (qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
        if (kp < q_min) return false;
    }
    return true;
}
// A 16-token tile of the flat 4-bit KV cache [pos, Hkv, 128 bytes] (half2 scale and minimum [pos, Hkv, 4]) into sKV rows
// of STR halves; rows >= tile_valid_k zeroed. Byte i of a 64-element group holds element i (low nibble) and i + 32.
// 128 threads, 32 values each.
template <uint STR>
inline void af_ld_kv4_tile(const device uchar* kv, const device half2* kv_sb, threadgroup half* sKV, uint kv_base_tok,
    uint tile_valid_k, uint kv_h, uint tid) {
    const uint kr = tid >> 3, sub32 = tid & 7u, grp64 = sub32 >> 1, half16 = tid & 1u;
    if (kr < tile_valid_k) {
        const ulong head_idx = (ulong)(kv_base_tok + kr) * $u + kv_h;
        const half2 sb = kv_sb[head_idx * 4ul + grp64];
        const half4 hs = half4(sb.x), hb = half4(sb.y);
        const uint4 u = ((const device uint4*)(kv + head_idx * 128ul + grp64 * 32u))[half16];
        const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
        const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
        threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * STR + grp64 * 64u + half16 * 16u);
        threadgroup half4* dst_hi = dst_lo + 8u;
        dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
        dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
        dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
        dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
        dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
        dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
        dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
        dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
    } else {
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * STR + sub32 * 32u);
        dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
    }
}
// A 16-token tile of an 8-bit paged slab into sKV rows of STR halves (ar_ld_kv8_tile with a row stride); rows >=
// tile_valid_k zeroed. 128 threads, 32 values each.
template <uint STR>
inline void af_ld_kv8_tile(const device uchar* slab_data, const device half2* slab_sb, threadgroup half* sKV, uint pg_in_slab,
    uint tok_in_pg_base, uint tile_valid_k, uint kv_h, uint tid) {
    const ulong row_base = ((ulong)pg_in_slab * $u + kv_h) * 32ul + tok_in_pg_base;
    const uint kr = tid >> 3, sub32 = tid & 7u, grp64 = sub32 >> 1;
    if (kr < tile_valid_k) {
        const ulong row = row_base + kr;
        const half2 sb = slab_sb[row * 4ul + grp64];
        const half4 hs = half4(sb.x), hb = half4(sb.y);
        const device uint4* qp = (const device uint4*)(slab_data + row * 256ul + sub32 * 32u);
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * STR + sub32 * 32u);
        const uint4 u0 = qp[0];
        const uint4 u1 = qp[1];
        dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
        dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
        dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
        dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
        dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
        dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
        dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
        dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
    } else {
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * STR + sub32 * 32u);
        dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
    }
}
// Radix key of a Quest page score: ascending keys are descending scores; +/-0 -> 0x7FFFFFFF; non-finite -> 0xFFFFFFFF.
inline uint af_desc_key(float x) {
    if (!is_finite(x)) return 0xFFFFFFFFu;
    const uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) == 0u) return 0x7FFFFFFFu;
    return ((u & 0x80000000u) != 0u) ? u : (u ^ 0x7FFFFFFFu);
}
)K",
             s.Hkv, s.Hkv);
}

// ------------------------------------------------------------------------------------------------ Q and KV prep
std::string af_q_prep_mrope(const std::string& name, const AttnFeatShape& s, bool hier) {
    check(s.D == 256 && s.Hq > 0 && s.rotary_dim % 64 == 0 && s.rotary_dim <= s.D, "af_q_prep_mrope");
    // attn_q_prep / fa_q_prep_hier with the M-RoPE row of pos3d in place of the sequential position.
    std::string code = hier ? fa_q_prep_hier(name, s.Hq, s.D, s.rotary_dim) : attn_q_prep(name, s.D, false);
    replace_once(code, "constant FullAttnParams& p [[buffer(4)]],",
                 "constant FullAttnParams& p [[buffer(4)]], const device int* pos3d [[buffer(5)]],");
    replace_once(code, F("$rope_regs(v, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset, lane);", hier ? "ar_" : ""),
                 "af_mrope_regs(v, p.rotary_dim, p.rope_theta, pos3d + (ulong)t * 3ul, lane);");
    return code;
}

std::string af_kv_prep(const std::string& name, const AttnFeatShape& s, uint32_t bits, bool paged, uint32_t pos_mode) {
    check(s.D == 256 && s.Hkv > 0 && (bits == 8 || bits == 4) && pos_mode <= 2 && s.rotary_dim % 64 == 0 && s.rotary_dim <= s.D,
          "af_kv_prep (head_dim 256, 8 or 4 bits, positions 0..2)");
    std::string args = paged ? "constant KvSlabTableRW& slabs [[buffer(8)]], const device uint* phys_page_table [[buffer(9)]],"
                             : "device uchar* k_cache [[buffer(4)]], device uchar* v_cache [[buffer(5)]], device half2* k_sb [[buffer(6)]],\n"
                               "    device half2* v_sb [[buffer(7)]],";
    if (pos_mode == 1) args += " const device int* pos3d [[buffer(10)]],";
    if (pos_mode == 2) args += " constant TreeParams& tp [[buffer(11)]],";
    const char* rope = pos_mode == 1 ? "af_mrope_regs(kv, p.rotary_dim, p.rope_theta, pos3d + (ulong)t * 3ul, lane);"
                     : pos_mode == 2 ? "ar_rope_regs(kv, p.rotary_dim, p.rope_theta, int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset, lane);"
                                     : "ar_rope_regs(kv, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset, lane);";
    const uint32_t eb = bits == 8 ? s.D : s.D / 2;   // bytes per KV row
    const std::string dst = paged ? F(R"K(    const uint log_tok = p.pos + t;
    const uint entry = phys_page_table[log_tok >> 5];
    const uint sidx = (entry >> 16) & 15u, pg_s = entry & 0xFFFFu, tok_pg = log_tok & 31u;
    const ulong row = ((ulong)pg_s * HKV + h) * 32ul + tok_pg;
    device uchar* kdst = slabs.k_slab[sidx] + row * $ul;
    device uchar* vdst = slabs.v_slab[sidx] + row * $ul;
    device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
    device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;)K",
                                      eb, eb)
                                  : F(R"K(    const ulong row = (ulong)(p.pos + t) * HKV + h;
    device uchar* kdst = k_cache + row * $ul;
    device uchar* vdst = v_cache + row * $ul;
    device half2* ksbd = k_sb + row * 4ul;
    device half2* vsbd = v_sb + row * 4ul;)K",
                                      eb, eb);
    // One 64-element group of K or V: lane holds elements 32 * (2g) + lane and 32 * (2g + 1) + lane.
    auto quant = [bits](const char* a, const char* b, const char* sb, const char* d) {
        const std::string store = bits == 8 ? F(R"K(            $[(2u * g) * 32u + lane]      = uchar(q0);
            $[(2u * g + 1u) * 32u + lane] = uchar(q1);)K",
                                                d, d)
                                            : F("            $[g * 32u + lane] = uchar(q0 | (q1 << 4u));", d);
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
            const uint q0 = uint(clamp(rint((qa - mn_q) * inv), 0.0f, QMAX));
            const uint q1 = uint(clamp(rint((qb - mn_q) * inv), 0.0f, QMAX));
$
        })K",
                 a, b, sb, store);
    };
    return F(R"K(// K RMSNorm and RoPE ($), then K and V quantized to $ bits per 64-element group into the $.
// Grid (Hkv, M), 32 threads.
kernel void $(const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant FullAttnParams& p [[buffer(3)]],
    $
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = $u, HKV = $u;
    constexpr float QMAX = $;
    const uint h = tgid.x, t = tgid.y;
    if (h >= HKV || t >= p.M$) return;
    const device float* ksrc = k_proj + ((ulong)t * HKV + h) * D;
    const device float* vsrc = v_proj + ((ulong)t * HKV + h) * D;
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
    $
$
    for (uint g = 0u; g < 4u; g++) {
$
$
    }
})K",
             pos_mode == 1 ? "M-RoPE positions" : (pos_mode == 2 ? "tree positions" : "sequential positions"), bits,
             paged ? "paged slabs" : "flat cache [pos, Hkv, D * bits / 8]", name, args, s.D, s.Hkv, bits == 8 ? "255.0f" : "15.0f",
             pos_mode == 2 ? " || t >= 16u" : "", rope, dst, quant("kv[2u * g]", "kv[2u * g + 1u]", "ksbd", "kdst"),
             quant("vv[2u * g]", "vv[2u * g + 1u]", "vsbd", "vdst"));
}

// ------------------------------------------------------------------------------------------------ attention passes
namespace {

// The KV-source-specific parts of the 8/24/48-row passes.
struct Src {
    std::string args;       // kernel arguments past the common ones
    std::string prologue;   // v_start0, v_end0, has_any_tiles (and eff_kv_len, or the Quest slot state)
    std::string state;      // after tile_max_kv: window bounds, or the slab table
    std::string open;       // opens the tile loop: kv_base_tok, tile_valid_k, the skips, the barrier between tiles
    std::string close;
    std::string interior;   // what besides a full, unmasked tile makes a tile interior
    std::string qb_ok;      // a query row's tile check
    std::string mask;       // visibility function
    std::string load(const char* kv, const char* stride) const {   // kv: K or V
        const std::string lc = kv[0] == 'K' ? "k" : "v";
        return flat ? F("af_ld_kv4_tile<$>($_cache, $_sb, sKV, kv_base_tok, tile_valid_k, kv_h, tid);", stride, kv, kv)
                    : F("af_ld_kv8_tile<$>(slabs->$_slab[paged_sidx], slabs->$s_slab[paged_sidx], sKV, paged_pg, paged_toff, tile_valid_k, kv_h, tid);",
                        stride, lc, lc);
    }
    bool flat = true;
};

Src make_src(AfKv kv) {
    Src s;
    s.flat = (kv == AF_KV_FLAT4);
    if (s.flat) {
        s.args = "const device half2* K_sb [[buffer(3)]], const device half2* V_sb [[buffer(4)]], ";
        s.prologue = R"K(    const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint eff_kv_len = min(p.kv_len, max_kv_for_qtile + 1u);
    const uint total_v_tiles = (eff_kv_len + BK - 1u) / BK;
    uint tile_lo = 0u;
    if (p.mask_mode == 0u && p.window_size > 0u && p.sink_tokens == 0u) {   // causal window without sink: skip the tiles below it
        const uint min_qp_tile = p.q_start_pos + qt_min;
        const uint win_lo_t = (min_qp_tile + 1u > p.window_size) ? (min_qp_tile + 1u - p.window_size) : 0u;
        tile_lo = min(total_v_tiles, win_lo_t / BK);
    }
    const uint active_tiles = total_v_tiles - tile_lo;
    const uint q_div = active_tiles / p.num_splits, r_rem = active_tiles % p.num_splits;
    const uint v_start0 = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint v_end0 = v_start0 + q_div + (split_idx < r_rem ? 1u : 0u);
    const bool has_any_tiles = (v_start0 < v_end0);
)K";
        s.state = R"K(    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint win_lo_min = (p.window_size > 0u && tile_min_qp + 1u > p.window_size) ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size) ? (tile_max_kv + 1u - p.window_size) : 0u;
)K";
        s.open = R"K(    for (uint vt = v_start0; vt < v_end0; ++vt) {
        const uint kv_base_tok = vt * BK;
        const uint tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
        if (tile_valid_k == 0u) continue;
        if (kv_base_tok > tile_max_kv) break;
        if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) continue;   // below every row's window
        if (have_prev_tile) threadgroup_barrier(mem_flags::mem_threadgroup);
        have_prev_tile = true;
)K";
        s.close = "    }\n";
        s.interior = "(tile_valid_k == BK) && mask_free && (p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max))";
        s.qb_ok = "q_ok";
        s.mask = "af_mask_win";
    } else {
        s.args = "const device uint* page_table [[buffer(10)]], const device uint* page_counts [[buffer(11)]],\n    ";
        s.prologue = R"K(    const bool per_qb = (p.flags & 32u) != 0u;   // UATTN_FLAG_QUEST_PER_QBLOCK: one page list per block of 8 query tokens
    const uint qb_min = per_qb ? (qt_min >> 3) : 0u, qb_max = per_qb ? (qt_max >> 3) : 0u;
    const bool straddle_qb = (qb_min < qb_max);
    const uint quest_slot0 = per_qb ? (qb_min * HKV + kv_h) : kv_h;
    const uint n_pages = ((p.flags & 8u) != 0u) ? page_counts[quest_slot0] : p.num_active_pages;   // UATTN_FLAG_PAGE_COUNTS
    const uint total_v_tiles = n_pages * 2u;   // two 16-token tiles per 32-token page
    const uint q_div = total_v_tiles / p.num_splits, r_rem = total_v_tiles % p.num_splits;
    const uint v_start0 = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end0 = v_start0 + q_div + (split_idx < r_rem ? 1u : 0u);
    bool has_any_tiles = (v_start0 < v_end0);
    if (straddle_qb && !has_any_tiles) {   // a tile across two query blocks: tiles of this split in the later blocks' lists
        for (uint qb = qb_min + 1u; qb <= qb_max; ++qb) {
            const uint np = ((p.flags & 8u) != 0u) ? page_counts[qb * HKV + kv_h] : p.num_active_pages;
            const uint tvt = np * 2u, qd = tvt / p.num_splits, rr = tvt % p.num_splits;
            const uint vs = split_idx * qd + min(split_idx, rr), ve = vs + qd + (split_idx < rr ? 1u : 0u);
            if (vs < ve) { has_any_tiles = true; break; }
        }
    }
)K";
        s.state = R"K(    const device KvSlabTableRO* slabs = (const device KvSlabTableRO*)K_cache;
    const device uint* phys_pt = (const device uint*)V_cache;
)K";
        s.open = R"K(    for (uint qb = qb_min; qb <= qb_max; ++qb) {
    const uint quest_slot = per_qb ? (qb * HKV + kv_h) : kv_h;
    uint v_start = v_start0, v_end = v_end0;
    if (straddle_qb) {
        const uint np = ((p.flags & 8u) != 0u) ? page_counts[quest_slot] : p.num_active_pages;
        const uint tvt = np * 2u, qd = tvt / p.num_splits, rr = tvt % p.num_splits;
        v_start = split_idx * qd + min(split_idx, rr);
        v_end = v_start + qd + (split_idx < rr ? 1u : 0u);
    }
    for (uint vt = v_start; vt < v_end; ++vt) {
        const uint pg = page_table[quest_slot * p.page_table_stride + (vt >> 1)];
        const uint kv_base_tok = pg * 32u + ((vt & 1u) * 16u);
        const uint tile_valid_k = min(BK, (p.kv_len > kv_base_tok) ? (p.kv_len - kv_base_tok) : 0u);
        if (tile_valid_k == 0u) continue;
        if (kv_base_tok > tile_max_kv) continue;
        const uint entry = phys_pt[kv_base_tok >> 5];
        const uint paged_sidx = (entry >> 16) & 15u, paged_pg = entry & 0xFFFFu, paged_toff = kv_base_tok & 31u;
        if (have_prev_tile) threadgroup_barrier(mem_flags::mem_threadgroup);
        have_prev_tile = true;
)K";
        s.close = "    }\n    }\n";
        s.interior = "!straddle_qb && (tile_valid_k == BK) && mask_free";
        s.qb_ok = "q_ok && (!straddle_qb || ((qt >> 3) == qb))";
        s.mask = "ar_mask_ok";
    }
    return s;
}

// Kernel signature shared by the passes (the engine binds buffers 0..13; each kernel declares what it reads).
std::string pass_head(const std::string& name, const Src& src) {
    return F(R"K(kernel void $(const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]], const device uchar* V_cache [[buffer(2)]],
    $const device float* Z_gate [[buffer(5)]], device void* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant UnifiedAttnParams& p [[buffer(8)]], const device uint* dag_masks [[buffer(9)]],
    $uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {)K",
             name, src.flat ? src.args : "", src.flat ? "" : src.args);
}

// Index of query row q_row's head row in Q / Out / Part_LSE: (token * HQ + query head).
constexpr const char* QROW = "((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA))";

// Empty split: -inf LSE for the tile's rows, or a zero output with one split.
std::string empty_split() {
    return F(R"K(    if (!has_any_tiles) {   // empty split: -inf LSE, or a zero output with one split
        if (p.num_splits > 1u) {
            for (uint r = tid; r < BQ; r += NTHR) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) Part_LSE[$ * p.num_splits + split_idx] = -INFINITY;
            }
        } else {
            for (uint idx = tid; idx < BQ * (D / 4u); idx += NTHR) {
                const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r;
                if (q_row < total_q_rows) *(device half4*)((device half*)Out_or_PartO + $ * D + c4) = half4(0.0h);
            }
        }
        return;
    }
)K",
             QROW, QROW);
}

// Gated half output (one split) or the split's normalized partial output, for the rows' (di, col) values.
std::string epilogue_store(const char* acc, const char* col, const char* indent) {
    return F(R"K($if (p.num_splits == 1u) {
$    const ulong row_off = ((ulong)qt * HQ + qh) * D;
$    #pragma clang loop unroll(full)
$    for (uint di = 0u; di < N_D8; ++di) {
$        const uint col = $;
$        float v0 = $.thread_elements()[0] * inv_l;
$        float v1 = $.thread_elements()[1] * inv_l;
$        const float2 zv = *(const device float2*)(Z_gate + row_off + col);
$        v0 *= sigmoid(zv.x);
$        v1 *= sigmoid(zv.y);
$        *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_h2(float2(v0, v1));
$    }
$} else {
$    device half* po_dst = (device half*)Out_or_PartO + (((ulong)qt * HQ + qh) * p.num_splits + split_idx) * D;
$    #pragma clang loop unroll(full)
$    for (uint di = 0u; di < N_D8; ++di) {
$        const uint col = $;
$        const float v0 = $.thread_elements()[0] * inv_l;
$        const float v1 = $.thread_elements()[1] * inv_l;
$        *(device half2*)(po_dst + col) = clamp_h2(float2(v0, v1));
$    }
$})K",
             indent, indent, indent, indent, indent, col, indent, acc, indent, acc, indent, indent, indent, indent, indent, indent, indent,
             indent, indent, indent, col, indent, acc, indent, acc, indent, indent, indent);
}

// Masked visibility of one score pair: ok<a><b> for column c of the tile.
std::string oks(const Src& src, const char* indent) {
    std::string o;
    for (int c = 0; c < 4; ++c) {
        const char* col = c == 0 ? "fn + 0u" : c == 1 ? "fn + 1u" : c == 2 ? "8u + fn + 0u" : "8u + fn + 1u";
        o += F("$const bool ok$$ = qb_ok && ($ < tile_valid_k) && $(qt, kv_base_tok + $, p, dag_masks);\n", indent, c / 2, c % 2, col,
               src.mask, col);
    }
    return o;
}

}  // namespace

std::string af_attn_m1(const std::string& name, const AttnFeatShape& s, AfKv kv) {
    check(s.D == 256 && s.Hkv > 0 && s.Hq % s.Hkv == 0 && kv == AF_KV_FLAT4, "af_attn_m1 (head_dim 256, flat 4-bit KV)");
    const Src src = make_src(kv);
    const uint32_t gqa = s.Hq / s.Hkv;
    std::string o = "// Attention pass 1 for 8 query rows (token x query head) of one KV head and one KV split: 4 simdgroups, one per\n"
                    "// 64-dim quarter, 16 KV tokens per step, simdgroup 0 runs the online softmax (reference maximum raised by > 4).\n"
                    "// Grid (ceil(Q_batch * GQA / 8), Hkv, splits), 128 threads.\n";
    o += pass_head(name, src) + "\n";
    o += F(R"K(    constexpr uint D = $u, BQ = 8u, BK = 16u, NTHR = 128u, N_K8 = 2u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint D_SUB = D / 4u, N_D8 = D_SUB / 8u, GQA = $u, HQ = $u, HKV = $u;
    threadgroup uint4 sArena[598];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
)K",
           s.D, gqa, s.Hq, s.Hkv);
    o += src.prologue + empty_split();
    o += F(R"K(    simdgroup_half8x8 Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {   // Q through the arena, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < BQ * (D / 4u); idx += NTHR) {
            const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r;
            half4 qv = half4(0.0h);
            if (q_row < total_q_rows) {
                const float4 qf = *(const device float4*)(Q + $ * D + c4);
                qv = half4(qf * v_scale_log2);
            }
            *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            simdgroup_load(Q_reg[di], sQ_init + sg * D_SUB + di * 8u, KV_STRIDE);
            O_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr uint SKV_U4 = (BK * KV_STRIDE * 2u) / 16u, SRED_U4 = (3u * BQ * BK * 2u) / 16u, SP_U4 = (BQ * P_STRIDE * 2u) / 16u;
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup half*  sRed0  = (threadgroup half*)(sArena + SKV_U4);
    threadgroup half*  sRed1  = sRed0 + (BQ * BK);
    threadgroup half*  sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    float m_ref = -INFINITY;
    float row_sum = 0.0f;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
)K",
           QROW);
    o += src.state + "    bool have_prev_tile = false;\n" + src.open;
    o += F(R"K(        $
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 S0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        simdgroup_half8x8 S1 = S0;
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            simdgroup_half8x8 k0, k1;
            simdgroup_load(k0, sKV + 0u * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
            simdgroup_load(k1, sKV + 8u * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Q_reg[di], k0, S0);
            simdgroup_multiply_accumulate(S1, Q_reg[di], k1, S1);
        }
        if (sg > 0u) {   // FP16 partial scores of dim quarters 1..3
            threadgroup half* my_red = sRed0 + (sg - 1u) * (BQ * BK);
            *(threadgroup half2*)(my_red + fm * BK + 0u + fn) = half2(S0.thread_elements()[0], S0.thread_elements()[1]);
            *(threadgroup half2*)(my_red + fm * BK + 8u + fn) = half2(S1.thread_elements()[0], S1.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        $
        if (sg == 0u) {
            const bool mask_free = (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qt_min + 1u) ||
                                   (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
            const bool interior = $;
            const uint i0 = fm * BK + 0u + fn, i1 = fm * BK + 8u + fn;
            const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
            const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
            const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
            const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
            const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
            const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
            const float raw00 = (float(S0.thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
            const float raw01 = (float(S0.thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
            const float raw10 = (float(S1.thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
            const float raw11 = (float(S1.thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));
            if (interior) {
                float rmax = max(max(raw00, raw01), max(raw10, raw11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                const float mp = m_ref;
                float al = 1.0f;
                if (mp == -INFINITY)       { m_ref = rmax; al = 0.0f; }
                else if (rmax > mp + 4.0f) { m_ref = rmax; al = exp2(mp - m_ref); }
                const float p00 = exp2(raw00 - m_ref), p01 = exp2(raw01 - m_ref);
                const float p10 = exp2(raw10 - m_ref), p11 = exp2(raw11 - m_ref);
                float tl = (p00 + p01) + (p10 + p11);
                tl += simd_shuffle_xor(tl, 1u);
                tl += simd_shuffle_xor(tl, 8u);
                row_sum = fma(row_sum, al, tl);
                *(threadgroup half2*)(sP + fm * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                *(threadgroup half2*)(sP + fm * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                if (fn == 0u) sAlpha[fm] = al;
            } else {
                const uint q_row = q_row_base + fm;
                const bool q_ok  = (q_row < total_q_rows);
                const uint qt    = q_ok ? (q_row / GQA) : 0u;
                const bool qb_ok = $;
$                const float sc00 = ok00 ? raw00 : -INFINITY;
                const float sc01 = ok01 ? raw01 : -INFINITY;
                const float sc10 = ok10 ? raw10 : -INFINITY;
                const float sc11 = ok11 ? raw11 : -INFINITY;
                float rmax = max(max(sc00, sc01), max(sc10, sc11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                const float mp = m_ref;
                float al = 1.0f;
                if (rmax > -INFINITY) {
                    if (mp == -INFINITY)       { m_ref = rmax; al = 0.0f; }
                    else if (rmax > mp + 4.0f) { m_ref = rmax; al = exp2(mp - m_ref); }
                    const float p00 = (sc00 > -INFINITY) ? exp2(sc00 - m_ref) : 0.0f;
                    const float p01 = (sc01 > -INFINITY) ? exp2(sc01 - m_ref) : 0.0f;
                    const float p10 = (sc10 > -INFINITY) ? exp2(sc10 - m_ref) : 0.0f;
                    const float p11 = (sc11 > -INFINITY) ? exp2(sc11 - m_ref) : 0.0f;
                    float tl = (p00 + p01) + (p10 + p11);
                    tl += simd_shuffle_xor(tl, 1u);
                    tl += simd_shuffle_xor(tl, 8u);
                    row_sum = fma(row_sum, al, tl);
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                } else {
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 0u + fn) = half2(0.0h);
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 8u + fn) = half2(0.0h);
                }
                if (fn == 0u) sAlpha[fm] = al;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float al = sAlpha[fm];
        if (simd_any(al != 1.0f)) {   // rescale the FP32 output where alpha != 1, zero it where alpha == 0
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                O_acc[di].thread_elements()[0] = (al == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[0] * al);
                O_acc[di].thread_elements()[1] = (al == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[1] * al);
            }
        }
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < N_K8; ++ki) {
            simdgroup_half8x8 pf;
            simdgroup_load(pf, sP + ki * 8u, P_STRIDE);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_half8x8 vf;
                simdgroup_load(vf, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(O_acc[di], pf, vf, O_acc[di]);
            }
        }
)K",
           src.load("K", "KV_STRIDE"), src.load("V", "KV_STRIDE"), src.interior, src.qb_ok, oks(src, "                "));
    o += src.close;
    o += F(R"K(    threadgroup float* sInvL = (threadgroup float*)sRed0;   // 1/l through sRed0, free by now
    if (sg == 0u && fn == 0u) {
        const uint q_row = q_row_base + fm;
        const bool valid_l = (row_sum > 0.0f && m_ref > -INFINITY);
        sInvL[fm] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && q_row < total_q_rows)
            Part_LSE[$ * p.num_splits + split_idx] = valid_l ? (m_ref + log2(row_sum)) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q_row = q_row_base + fm;
    if (q_row < total_q_rows) {
        const uint qt = q_row / GQA, qh = kv_h * GQA + (q_row % GQA);
        const float inv_l = sInvL[fm];
$
    }
})K",
           QROW, epilogue_store("O_acc[di]", "sg * D_SUB + di * 8u + fn", "        "));
    return o;
}

std::string af_attn_2d(const std::string& name, const AttnFeatShape& s, AfKv kv) {
    check(s.D == 256 && s.Hkv > 0 && s.Hq % s.Hkv == 0, "af_attn_2d (head_dim 256)");
    const Src src = make_src(kv);
    const uint32_t gqa = s.Hq / s.Hkv;
    std::string o = "// Attention pass 1 for 24 query rows (token x query head) of one KV head and one KV split: 6 simdgroups as 3 query\n"
                    "// groups x 2 dim halves, 16 KV tokens per step, FP32 scores and output.\n"
                    "// Grid (ceil(Q_batch * GQA / 24), Hkv, splits), 192 threads.\n";
    o += pass_head(name, src) + "\n";
    o += F(R"K(    constexpr uint D = $u, BQ = 24u, BK = 16u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint NTHR = 192u, N_K8 = 2u, D_SUB = 128u, N_D8 = 16u, GQA = $u, HQ = $u, HKV = $u;
    threadgroup uint4 sArena[690];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
)K",
           s.D, gqa, s.Hq, s.Hkv);
    o += src.prologue + empty_split();
    o += F(R"K(    const uint sg_q = sg >> 1;   // 3 query groups of 8 rows
    const uint sg_d = sg & 1u;   // 2 dim halves of 128
    simdgroup_half8x8  Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {   // Q through the arena in batches of up to 16 rows, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        #pragma clang loop unroll(full)
        for (uint r0 = 0u; r0 < BQ; r0 += 16u) {
            const uint n_r = min(16u, BQ - r0);
            for (uint idx = tid; idx < n_r * (D / 4u); idx += NTHR) {
                const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r0 + r;
                half4 qv = half4(0.0h);
                if (q_row < total_q_rows) {
                    const float4 qf = *(const device float4*)(Q + $ * D + c4);
                    qv = half4(qf * v_scale_log2);
                }
                *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint row_in_bq = sg_q * 8u;
            if (row_in_bq >= r0 && row_in_bq < r0 + n_r) {
                const uint rl = row_in_bq - r0;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) simdgroup_load(Q_reg[di], sQ_init + rl * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) O_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    constexpr uint SKV_U4 = (BK * KV_STRIDE * 2u) / 16u, SRED_U4 = (BQ * BK * 4u) / 16u, SP_U4 = (BQ * P_STRIDE * 2u) / 16u;
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup float* sRed   = (threadgroup float*)(sArena + SKV_U4);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint qg_row_base = q_row_base + sg_q * 8u;
    const bool qg_active   = (qg_row_base < total_q_rows);
    const uint qg_qt_min   = qg_active ? (qg_row_base / GQA) : 0u;
    float row_max = -INFINITY;
    float row_sum = 0.0f;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
)K",
           QROW);
    o += src.state + "    bool have_prev_tile = false;\n" + src.open;
    o += F(R"K(        if (tid < 128u) $
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S_part[N_K8];
        if (qg_active) {   // QK^T over one dim half; the sg_d == 1 half goes to sRed
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) S_part[ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    simdgroup_half8x8 K_frag;
                    simdgroup_load(K_frag, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S_part[ki], Q_reg[di], K_frag, S_part[ki]);
                }
            }
            if (sg_d == 1u) {
                const uint r = sg_q * 8u + fm;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    sRed[r * BK + c + 0u] = S_part[ki].thread_elements()[0];
                    sRed[r * BK + c + 1u] = S_part[ki].thread_elements()[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) $
        if (sg_d == 0u && qg_active) {   // online softmax while V loads
            const uint r = sg_q * 8u + fm;
            const bool mask_free = (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qg_qt_min + 1u) ||
                                   (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
            const bool interior = $;
            if (interior) {
                float sc0[N_K8], sc1[N_K8];
                float rmax = -INFINITY;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    const uint idx0 = r * BK + c;
                    sc0[ki] = S_part[ki].thread_elements()[0] + sRed[idx0];
                    sc1[ki] = S_part[ki].thread_elements()[1] + sRed[idx0 + 1u];
                    rmax = max(rmax, max(sc0[ki], sc1[ki]));
                }
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                const float m_prev = row_max;
                const float m_new  = max(m_prev, rmax);
                const float alpha  = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                float tile_l = 0.0f;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    const float p0 = exp2(sc0[ki] - m_new);
                    const float p1 = exp2(sc1[ki] - m_new);
                    tile_l += p0 + p1;
                    *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                }
                tile_l += simd_shuffle_xor(tile_l, 1u);
                tile_l += simd_shuffle_xor(tile_l, 8u);
                row_max = m_new;
                row_sum = fma(row_sum, alpha, tile_l);
                if (fn == 0u) sAlpha[r] = alpha;
            } else {
                const uint q_row = q_row_base + r;
                const bool q_ok  = (q_row < total_q_rows);
                const uint qt    = q_ok ? (q_row / GQA) : 0u;
                const bool qb_ok = $;
                float sc0[N_K8], sc1[N_K8];
                float rmax = -INFINITY;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c    = ki * 8u + fn;
                    const uint idx0 = r * BK + c;
                    const bool ok0  = qb_ok && (c + 0u < tile_valid_k) && $(qt, kv_base_tok + c + 0u, p, dag_masks);
                    const bool ok1  = qb_ok && (c + 1u < tile_valid_k) && $(qt, kv_base_tok + c + 1u, p, dag_masks);
                    sc0[ki] = ok0 ? (S_part[ki].thread_elements()[0] + sRed[idx0]) : -INFINITY;
                    sc1[ki] = ok1 ? (S_part[ki].thread_elements()[1] + sRed[idx0 + 1u]) : -INFINITY;
                    rmax = max(rmax, max(sc0[ki], sc1[ki]));
                }
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                const float m_prev = row_max;
                float alpha = 1.0f;
                if (rmax > -INFINITY) {
                    const float m_new = max(m_prev, rmax);
                    alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                    float tile_l = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                        const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                        tile_l += p0 + p1;
                        *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                    }
                    tile_l += simd_shuffle_xor(tile_l, 1u);
                    tile_l += simd_shuffle_xor(tile_l, 8u);
                    row_max = m_new;
                    row_sum = fma(row_sum, alpha, tile_l);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) *(threadgroup half2*)(sP + r * P_STRIDE + ki * 8u + fn) = half2(0.0h);
                }
                if (fn == 0u) sAlpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qg_active) {   // rescale the FP32 output by alpha and accumulate P @ V
            const float alpha = sAlpha[sg_q * 8u + fm];
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[di].thread_elements()[0] *= alpha;
                    O_acc[di].thread_elements()[1] *= alpha;
                }
            }
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 P_frag;
                simdgroup_load(P_frag, sP + (sg_q * 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 V_frag;
                    simdgroup_load(V_frag, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[di], P_frag, V_frag, O_acc[di]);
                }
            }
        }
)K",
           src.load("K", "KV_STRIDE"), src.load("V", "KV_STRIDE"), src.interior, src.qb_ok, src.mask, src.mask);
    o += src.close;
    o += F(R"K(    if (sg_d == 0u && fn == 0u && qg_active) {   // 1/l through sRed[0..23], free by now
        const uint r = sg_q * 8u + fm, q_row = q_row_base + r;
        const bool valid_l = (row_sum > 0.0f && row_max > -INFINITY);
        sRed[r] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && q_row < total_q_rows)
            Part_LSE[$ * p.num_splits + split_idx] = valid_l ? (row_max + log2(row_sum)) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qg_active) {
        const uint r = sg_q * 8u + fm, q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt = q_row / GQA, qh = kv_h * GQA + (q_row % GQA);
            const float inv_l = sRed[r];
$
        }
    }
})K",
           QROW, epilogue_store("O_acc[di]", "sg_d * D_SUB + di * 8u + fn", "            "));
    return o;
}

std::string af_attn_bq48(const std::string& name, const AttnFeatShape& s, AfKv kv) {
    check(s.D == 256 && s.Hkv > 0 && s.Hq % s.Hkv == 0, "af_attn_bq48 (head_dim 256)");
    const Src src = make_src(kv);
    const uint32_t gqa = s.Hq / s.Hkv;
    // FP32 flush of the FP16 chunk output: sFlush = exp2(m_flushed - m_now), O_f = O_f * sFlush + O_h.
    auto flush = [](const char* after) {
        return F(R"K(            if (sg_d == 0u && fn == 0u && qg_active) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = sg_q * 16u + qi * 8u + fm;
                    const float mc = m_ref[qi];
                    const float mf = m_fl[qi];
                    if (mc == -INFINITY) {
                        sFlush[r] = 1.0f;
                    } else if (mf == -INFINITY) {
                        sFlush[r] = 0.0f;
                        m_fl[qi]  = mc;
                    } else {
                        sFlush[r] = exp2(mf - mc);
                        m_fl[qi]  = mc;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qg_active) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const float fl = sFlush[sg_q * 16u + qi * 8u + fm];
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        const float p0 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[0] * fl);
                        const float p1 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[1] * fl);
                        O_f[qi][di].thread_elements()[0] = p0 + float(O_h[qi][di].thread_elements()[0]);
                        O_f[qi][di].thread_elements()[1] = p1 + float(O_h[qi][di].thread_elements()[1]);
$                    }
                }
            }
)K",
                 after);
    };
    const std::string red_loads = R"K(                    const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                    const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                    const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                    const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                    const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                    const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
)K";
    std::string o = "// Attention pass 1 for 48 query rows (token x query head) of one KV head and one KV split: 12 simdgroups as 3 query\n"
                    "// groups x 4 dim quarters, 16 KV tokens per step, FP16 P @ V flushed into FP32 every 512 tokens.\n"
                    "// Grid (ceil(Q_batch * GQA / 48), Hkv, splits), 384 threads.\n";
    o += pass_head(name, src) + "\n";
    o += F(R"K(    constexpr uint D = $u, BQ = 48u, BK = 16u, NTHR = 384u, N_Q8 = 2u, N_K8 = 2u, KV_STRIDE = D, P_STRIDE = 16u;
    constexpr uint D_SUB = D / 4u, N_D8 = D_SUB / 8u, GQA = $u, HQ = $u, HKV = $u;
    threadgroup uint4 sArena[908];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
)K",
           s.D, gqa, s.Hq, s.Hkv);
    o += src.prologue + empty_split();
    o += F(R"K(    // Simdgroups 0..8 take dim quarters 1..3; simdgroups 9..11 take quarter 0 and run the softmax.
    const uint sg_d = (sg < 9u) ? (1u + (sg % 3u)) : 0u;
    const uint sg_q = (sg < 9u) ? (sg / 3u) : (sg - 9u);
    const uint qg_row_base = q_row_base + sg_q * 16u;
    const bool qg_active   = (qg_row_base < total_q_rows);
    const uint qg_qt_min   = qg_active ? (qg_row_base / GQA) : 0u;
    simdgroup_half8x8  Q_reg[N_Q8][N_D8];
    simdgroup_half8x8  O_h[N_Q8][N_D8];
    simdgroup_float8x8 O_f[N_Q8][N_D8];
    {   // Q once, through the arena, in 16-row batches, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        #pragma clang loop unroll(full)
        for (uint r0 = 0u; r0 < BQ; r0 += 16u) {
            if (q_row_base + r0 < total_q_rows) {
                for (uint idx = tid; idx < 16u * (D / 4u); idx += NTHR) {
                    const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r0 + r;
                    half4 qv = half4(0.0h);
                    if (q_row < total_q_rows) {
                        const float4 qf = *(const device float4*)(Q + $ * D + c4);
                        qv = half4(qf * v_scale_log2);
                    }
                    *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_q * 16u == r0) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        #pragma clang loop unroll(full)
                        for (uint di = 0u; di < N_D8; ++di)
                            simdgroup_load(Q_reg[qi][di], sQ_init + (qi * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                O_h[qi][di] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                O_f[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
    }
    constexpr uint SKV_U4 = (BK * KV_STRIDE * 2u) / 16u, SRED_U4 = (3u * BQ * BK * 2u) / 16u, SP_U4 = (BQ * P_STRIDE * 2u) / 16u;
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup half*  sRed0  = (threadgroup half*)(sArena + SKV_U4);
    threadgroup half*  sRed1  = sRed0 + (BQ * BK);
    threadgroup half*  sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);
    threadgroup float* sFlush = (threadgroup float*)sRed0;
    threadgroup float* sInvL  = (threadgroup float*)sRed1;
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    float m_ref[N_Q8]   = {-INFINITY, -INFINITY};
    float m_fl[N_Q8]    = {-INFINITY, -INFINITY};
    float row_sum[N_Q8] = {0.0f, 0.0f};
    uint  tiles_in_chunk = 0u;
    constexpr uint CHUNK_TILES = 32u;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
)K",
           QROW);
    std::string okm;
    for (int c = 0; c < 4; ++c) {
        const char* col = c == 0 ? "fn + 0u" : c == 1 ? "fn + 1u" : c == 2 ? "8u + fn + 0u" : "8u + fn + 1u";
        okm += F("                    const bool ok$$ = qb_ok && ($ < tile_valid_k) && $(qt, kv_base_tok + $, p, dag_masks);\n", c / 2, c % 2, col,
                 src.mask, col);
    }
    o += src.state + "    bool have_prev_tile = false;\n" + src.open;
    o += F(R"K(        if (tid < 128u) $
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 S_part[N_Q8][N_K8];
        if (qg_active) {   // QK^T over 3 query groups x 4 dim quarters; quarters 1..3 go to sRed as FP16
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                S_part[qi][0] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                S_part[qi][1] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            }
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_half8x8 k0, k1;
                simdgroup_load(k0, sKV + 0u * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_load(k1, sKV + 8u * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    simdgroup_multiply_accumulate(S_part[qi][0], Q_reg[qi][di], k0, S_part[qi][0]);
                    simdgroup_multiply_accumulate(S_part[qi][1], Q_reg[qi][di], k1, S_part[qi][1]);
                }
            }
            if (sg_d > 0u) {
                threadgroup half* my_red = sRed0 + (sg_d - 1u) * (BQ * BK);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = sg_q * 16u + qi * 8u + fm;
                    *(threadgroup half2*)(my_red + r * BK + 0u + fn) = half2(S_part[qi][0].thread_elements()[0], S_part[qi][0].thread_elements()[1]);
                    *(threadgroup half2*)(my_red + r * BK + 8u + fn) = half2(S_part[qi][1].thread_elements()[0], S_part[qi][1].thread_elements()[1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            $
        } else if (sg_d == 0u && qg_active) {   // online softmax while V loads
            const bool mask_free = (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qg_qt_min + 1u) ||
                                   (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
            const bool interior = $;
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = sg_q * 16u + qi * 8u + fm;
                    const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
$                    const float sc00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
                    const float sc01 = (float(S_part[qi][0].thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
                    const float sc10 = (float(S_part[qi][1].thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
                    const float sc11 = (float(S_part[qi][1].thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));
                    float rmax = max(max(sc00, sc01), max(sc10, sc11));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float mp = m_ref[qi];
                    float al = 1.0f;
                    if (mp == -INFINITY)  { m_ref[qi] = rmax; al = 0.0f; }
                    else if (rmax > mp)   { m_ref[qi] = rmax; al = exp2(mp - m_ref[qi]); }
                    const float mr = m_ref[qi];
                    const float p00 = exp2(sc00 - mr), p01 = exp2(sc01 - mr);
                    const float p10 = exp2(sc10 - mr), p11 = exp2(sc11 - mr);
                    float tl = (p00 + p01) + (p10 + p11);
                    tl += simd_shuffle_xor(tl, 1u);
                    tl += simd_shuffle_xor(tl, 8u);
                    row_sum[qi] = fma(row_sum[qi], al, tl);
                    *(threadgroup half2*)(sP + r * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                    *(threadgroup half2*)(sP + r * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                    if (fn == 0u) sAlpha[r] = al;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r     = sg_q * 16u + qi * 8u + fm;
                    const uint q_row = q_row_base + r;
                    const bool q_ok  = (q_row < total_q_rows);
                    const uint qt    = q_ok ? (q_row / GQA) : 0u;
                    const bool qb_ok = $;
                    const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
$$                    const float raw00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
                    const float raw01 = (float(S_part[qi][0].thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
                    const float raw10 = (float(S_part[qi][1].thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
                    const float raw11 = (float(S_part[qi][1].thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));
                    const float sc00 = ok00 ? raw00 : -INFINITY;
                    const float sc01 = ok01 ? raw01 : -INFINITY;
                    const float sc10 = ok10 ? raw10 : -INFINITY;
                    const float sc11 = ok11 ? raw11 : -INFINITY;
                    float rmax = max(max(sc00, sc01), max(sc10, sc11));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float mp = m_ref[qi];
                    float al = 1.0f;
                    if (rmax > -INFINITY) {
                        if (mp == -INFINITY)  { m_ref[qi] = rmax; al = 0.0f; }
                        else if (rmax > mp)   { m_ref[qi] = rmax; al = exp2(mp - m_ref[qi]); }
                        const float mr = m_ref[qi];
                        const float p00 = (sc00 > -INFINITY) ? exp2(sc00 - mr) : 0.0f;
                        const float p01 = (sc01 > -INFINITY) ? exp2(sc01 - mr) : 0.0f;
                        const float p10 = (sc10 > -INFINITY) ? exp2(sc10 - mr) : 0.0f;
                        const float p11 = (sc11 > -INFINITY) ? exp2(sc11 - mr) : 0.0f;
                        float tl = (p00 + p01) + (p10 + p11);
                        tl += simd_shuffle_xor(tl, 1u);
                        tl += simd_shuffle_xor(tl, 8u);
                        row_sum[qi] = fma(row_sum[qi], al, tl);
                        *(threadgroup half2*)(sP + r * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                        *(threadgroup half2*)(sP + r * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                    } else {
                        *(threadgroup half2*)(sP + r * P_STRIDE + 0u + fn) = half2(0.0h);
                        *(threadgroup half2*)(sP + r * P_STRIDE + 8u + fn) = half2(0.0h);
                    }
                    if (fn == 0u) sAlpha[r] = al;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qg_active) {   // rescale the FP16 output by alpha (zero where alpha == 0), then P @ V in FP16
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const float al = sAlpha[sg_q * 16u + qi * 8u + fm];
                if (simd_any(al != 1.0f)) {
                    const half hs = half(al);
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        O_h[qi][di].thread_elements()[0] = (hs == 0.0h) ? 0.0h : (O_h[qi][di].thread_elements()[0] * hs);
                        O_h[qi][di].thread_elements()[1] = (hs == 0.0h) ? 0.0h : (O_h[qi][di].thread_elements()[1] * hs);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 p0, p1;
                simdgroup_load(p0, sP + (sg_q * 16u + 0u) * P_STRIDE + ki * 8u, P_STRIDE);
                simdgroup_load(p1, sP + (sg_q * 16u + 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 vf;
                    simdgroup_load(vf, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_h[0][di], p0, vf, O_h[0][di]);
                    simdgroup_multiply_accumulate(O_h[1][di], p1, vf, O_h[1][di]);
                }
            }
        }
        ++tiles_in_chunk;
        if (tiles_in_chunk == CHUNK_TILES) {
$            tiles_in_chunk = 0u;
        }
)K",
           src.load("K", "KV_STRIDE"), src.load("V", "KV_STRIDE"), src.interior, red_loads, src.qb_ok, red_loads, okm,
           flush("                        O_h[qi][di] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);\n"));
    o += src.close;
    o += "    if (tiles_in_chunk > 0u) {   // what remains in O_h into O_f\n" + flush("") + "    }\n";
    o += F(R"K(    if (sg_d == 0u && fn == 0u && qg_active) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r = sg_q * 16u + qi * 8u + fm, q_row = q_row_base + r;
            const bool valid_l = (row_sum[qi] > 0.0f && m_ref[qi] > -INFINITY);
            sInvL[r] = valid_l ? (1.0f / row_sum[qi]) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows)
                Part_LSE[$ * p.num_splits + split_idx] = valid_l ? (m_ref[qi] + log2(row_sum[qi])) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qg_active) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r = sg_q * 16u + qi * 8u + fm, q_row = q_row_base + r;
            if (q_row < total_q_rows) {
                const uint qt = q_row / GQA, qh = kv_h * GQA + (q_row % GQA);
                const float inv_l = sInvL[r];
$
            }
        }
    }
})K",
           QROW, epilogue_store("O_f[qi][di]", "sg_d * D_SUB + di * 8u + fn", "                "));
    return o;
}

std::string af_attn_p1(const std::string& name, const AttnFeatShape& s, AfKv kv) {
    check(s.D == 256 && s.Hkv > 0 && s.Hq % s.Hkv == 0, "af_attn_p1 (head_dim 256)");
    const Src src = make_src(kv);
    const uint32_t gqa = s.Hq / s.Hkv;
    // Parameters past the common ones, as the inline passes take them and as the kernel passes them on.
    const char* fargs = src.flat ? "const device half2* K_sb, const device half2* V_sb, " : "";
    const char* fargs2 = src.flat ? "" : "const device uint* page_table, const device uint* page_counts, ";
    const char* cargs = src.flat ? "K_sb, V_sb, " : "";
    const char* cargs2 = src.flat ? "" : "page_table, page_counts, ";
    // The pass for tiles of bq query rows (8 or 24): 4 simdgroups, one per 64-dim quarter, FP32 scores reduced through
    // the arena into simdgroup 0, which runs the online softmax while V loads.
    auto pass = [&](uint32_t bq) {
        std::string o = F(R"K(inline void $_bq$(const device float* Q, const device uchar* K_cache, const device uchar* V_cache,
    $const device float* Z_gate, device void* Out_or_PartO, device float* Part_LSE, constant UnifiedAttnParams& p,
    const device uint* dag_masks, $uint3 tgid, uint tid, uint lane, uint sg, threadgroup uint4* sArena) {
    constexpr uint D = $u, BQ = $u, BK = 16u, NTHR = 128u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint N_Q8 = BQ / 8u, N_K8 = 2u, D_SUB = D / 4u, N_D8 = D_SUB / 8u, GQA = $u, HQ = $u, HKV = $u;
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
)K",
                          name, bq, fargs, fargs2, s.D, bq, gqa, s.Hq, s.Hkv);
        o += src.prologue + empty_split();
        o += F(R"K(    simdgroup_half8x8  Q_reg[N_Q8][N_D8];
    simdgroup_float8x8 O_acc[N_Q8][N_D8];
    {   // Q through the arena, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < BQ * (D / 4u); idx += NTHR) {
            const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r;
            half4 qv = half4(0.0h);
            if (q_row < total_q_rows) {
                const float4 qf = *(const device float4*)(Q + $ * D + c4);
                qv = half4(qf * v_scale_log2);
            }
            *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_load(Q_reg[qi][di], sQ_init + (qi * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE);
                O_acc[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr uint SKV_U4 = (BK * KV_STRIDE * 2u) / 16u, SRED_U4 = (3u * BQ * BK * 4u) / 16u, SP_U4 = (BQ * P_STRIDE * 2u) / 16u;
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup float* sRed0  = (threadgroup float*)(sArena + SKV_U4);   // FP32 partial scores of dim quarters 1..3
    threadgroup float* sRed1  = sRed0 + (BQ * BK);
    threadgroup float* sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    float row_max[N_Q8], row_sum[N_Q8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        row_max[qi] = -INFINITY;
        row_sum[qi] = 0.0f;
    }
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
)K",
               QROW);
        o += src.state + "    bool have_prev_tile = false;\n" + src.open;
        o += F(R"K(        $
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S_part[N_Q8][N_K8];   // QK^T over this simdgroup's dim quarter; each K fragment serves every Q block
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) S_part[qi][ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 K_frag;
                simdgroup_load(K_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_multiply_accumulate(S_part[qi][ki], Q_reg[qi][di], K_frag, S_part[qi][ki]);
            }
        }
        if (sg > 0u) {
            threadgroup float* my_red = sRed0 + (sg - 1u) * (BQ * BK);
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const uint r = qi * 8u + fm;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    my_red[r * BK + c + 0u] = S_part[qi][ki].thread_elements()[0];
                    my_red[r * BK + c + 1u] = S_part[qi][ki].thread_elements()[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        $
        if (sg == 0u) {   // online softmax while V loads; scores summed as ((quarter 0 + 1) + 2) + 3
            const bool mask_free = (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qt_min + 1u) ||
                                   (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
            const bool interior = $;
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const uint idx0 = r * BK + c, idx1 = idx0 + 1u;
                        sc0[ki] = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        sc1[ki] = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max[qi];
                    const float m_new  = max(m_prev, rmax);
                    const float alpha  = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                    float tile_l = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const float p0 = exp2(sc0[ki] - m_new);
                        const float p1 = exp2(sc1[ki] - m_new);
                        tile_l += p0 + p1;
                        *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                    }
                    tile_l += simd_shuffle_xor(tile_l, 1u);
                    tile_l += simd_shuffle_xor(tile_l, 8u);
                    row_max[qi] = m_new;
                    row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r     = qi * 8u + fm;
                    const uint q_row = q_row_base + r;
                    const bool q_ok  = (q_row < total_q_rows);
                    const uint qt    = q_ok ? (q_row / GQA) : 0u;
                    const bool qb_ok = $;
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const uint idx0 = r * BK + c, idx1 = idx0 + 1u;
                        const bool ok0 = qb_ok && (c + 0u < tile_valid_k) && $(qt, kv_base_tok + c + 0u, p, dag_masks);
                        const bool ok1 = qb_ok && (c + 1u < tile_valid_k) && $(qt, kv_base_tok + c + 1u, p, dag_masks);
                        const float raw0 = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        const float raw1 = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        sc0[ki] = ok0 ? raw0 : -INFINITY;
                        sc1[ki] = ok1 ? raw1 : -INFINITY;
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max[qi];
                    float alpha = 1.0f;
                    if (rmax > -INFINITY) {
                        const float m_new = max(m_prev, rmax);
                        alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                        float tile_l = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const uint c = ki * 8u + fn;
                            const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                            const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                            tile_l += p0 + p1;
                            *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                        }
                        tile_l += simd_shuffle_xor(tile_l, 1u);
                        tile_l += simd_shuffle_xor(tile_l, 8u);
                        row_max[qi] = m_new;
                        row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) *(threadgroup half2*)(sP + r * P_STRIDE + ki * 8u + fn) = half2(0.0h);
                    }
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {   // rescale the FP32 output by alpha
            const float alpha = sAlpha[qi * 8u + fm];
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[qi][di].thread_elements()[0] *= alpha;
                    O_acc[qi][di].thread_elements()[1] *= alpha;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < N_K8; ++ki) {   // P @ V; each V fragment serves every Q block
            simdgroup_half8x8 P_frag[N_Q8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_load(P_frag[qi], sP + (qi * 8u) * P_STRIDE + ki * 8u, P_STRIDE);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_half8x8 V_frag;
                simdgroup_load(V_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_multiply_accumulate(O_acc[qi][di], P_frag[qi], V_frag, O_acc[qi][di]);
            }
        }
)K",
               src.load("K", "KV_STRIDE"), src.load("V", "KV_STRIDE"), src.interior, src.qb_ok, src.mask, src.mask);
        o += src.close;
        o += F(R"K(    if (sg == 0u && fn == 0u) {   // 1/l through sRed0[0..BQ-1], free by now
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r = qi * 8u + fm, q_row = q_row_base + r;
            const bool valid_l = (row_sum[qi] > 0.0f && row_max[qi] > -INFINITY);
            sRed0[r] = valid_l ? (1.0f / row_sum[qi]) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows)
                Part_LSE[$ * p.num_splits + split_idx] = valid_l ? (row_max[qi] + log2(row_sum[qi])) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        const uint r = qi * 8u + fm, q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt = q_row / GQA, qh = kv_h * GQA + (q_row % GQA);
            const float inv_l = sRed0[r];
$
        }
    }
})K",
               QROW, epilogue_store("O_acc[qi][di]", "sg * D_SUB + di * 8u + fn", "            "));
        return o;
    };
    // Tiles of 8 rows while Q_batch * GQA <= 8, else of 24 (the hand kernel's choice at head_dim 256); the 8-row pass
    // is left out when GQA > 8, where it is never taken. Arena: the larger pass's Q staging and tile buffers.
    const bool with8 = gqa <= 8;
    auto arena_u4 = [](uint32_t bq) {
        const uint32_t q = bq * 264 * 2, tile = 16 * 264 * 2 + 3 * bq * 16 * 4 + bq * 20 * 2 + bq * 4;
        return ((q > tile ? q : tile) + 15) / 16;
    };
    auto call = [&](uint32_t bq) {
        return F("$_bq$(Q, K_cache, V_cache, $Z_gate, Out_or_PartO, Part_LSE, p, dag_masks, $tgid, tid, lane, sg, sArena);", name, bq, cargs,
                 cargs2);
    };
    std::string o = F("// Attention pass 1 ($) for tiles of 8 or 24 query rows (token x query head) of one KV head and one KV\n"
                      "// split, 16 KV tokens per step (mometal_unified_attn_p1 at head_dim 256).\n",
                      src.flat ? "flat 4-bit KV, causal or tree mask, sliding window at run time" : "Quest pages of the 8-bit paged KV");
    if (with8) o += pass(8) + "\n";
    o += pass(24) + "\n";
    o += "// Grid (ceil(Q_batch * GQA / 24), Hkv, splits), 128 threads.\n" + pass_head(name, src) + "\n";
    o += F("    threadgroup uint4 sArena[$];\n", arena_u4(24));
    if (with8) o += F("    if (p.Q_batch * $u <= 8u) $\n    else $\n}", gqa, call(8), call(24));
    else o += F("    $\n}", call(24));
    return o;
}

std::string af_attn_quest_rq(const std::string& name, const AttnFeatShape& s, uint32_t nq8) {
    check(s.D == 256 && s.Hkv > 0 && s.Hq % s.Hkv == 0 && nq8 >= 1 && nq8 <= 3, "af_attn_quest_rq (head_dim 256, 1 <= nq8 <= 3)");
    const uint32_t gqa = s.Hq / s.Hkv;
    return F(R"K(// Attention pass 1 over the Quest pages of the 8-bit paged KV cache for 8 * NQ8 query rows (token x query head) of one
// KV head and one KV split: 16 KV tokens per step, K and V unpacked straight into registers, FP32 output accumulators.
// Grid (ceil(Q_batch * GQA / BQ), Hkv, splits), 128 threads: simdgroup g owns head dims g*64 .. g*64+63.
kernel void $(const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]], const device uchar* V_cache [[buffer(2)]],
    const device float* Z_gate [[buffer(5)]], device void* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant UnifiedAttnParams& p [[buffer(8)]], const device uint* dag_masks [[buffer(9)]],
    const device uint* page_table [[buffer(10)]], const device uint* page_counts [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, BK = 16u, NQ8 = $u, BQ = 8u * NQ8, GQA = $u, HQ = $u, HKV = $u;
    threadgroup half sRed[4 * BQ * 16], sP[BQ * 16];
    threadgroup float sAlpha[BQ];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint n_pages = ((p.flags & 8u) != 0u) ? page_counts[kv_h] : p.num_active_pages;   // UATTN_FLAG_PAGE_COUNTS
    const uint total_v_tiles = n_pages * 2u;   // two 16-token tiles per 32-token page
    const uint q_div = total_v_tiles / p.num_splits, r_rem = total_v_tiles % p.num_splits;
    const uint v_start = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end = v_start + q_div + (split_idx < r_rem ? 1u : 0u);
    if (v_start >= v_end) {   // empty split: -inf LSE, or a zero output with one split
        if (p.num_splits > 1u) {
            if (tid < BQ) {
                const uint q_row = q_row_base + tid;
                if (q_row < total_q_rows) Part_LSE[$ * p.num_splits + split_idx] = -INFINITY;
            }
        } else {
            for (uint r = 0u; r < BQ; ++r) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) *(device half2*)((device half*)Out_or_PartO + $ * D + tid * 2u) = half2(0.0h);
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
        const ulong off0 = ((ulong)qt0 * HQ + qh0) * D, off1 = ((ulong)qt1 * HQ + qh1) * D;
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
    for (uint vt = v_start; vt < v_end; ++vt) {   // every tile masked: the pages are anywhere in the context
        const uint page_id = page_table[(ulong)kv_h * p.page_table_stride + (vt >> 1)];
        const uint paged_toff = (vt & 1u) * BK;
        const uint kv_base_tok = page_id * 32u + paged_toff;
        const uint tile_valid_k = (kv_base_tok < p.kv_len) ? min(BK, p.kv_len - kv_base_tok) : 0u;
        if (tile_valid_k == 0u) continue;
        const uint entry = phys_pt[page_id];
        const uint paged_sidx = (entry >> 16) & 15u, paged_pg = entry & 0xFFFFu;
        const ulong row_base = ((ulong)paged_pg * HKV + kv_h) * 32ul + paged_toff;
        const device uchar* k_slab = slabs->k_slab[paged_sidx];
        const device half2* ks_slab = slabs->ks_slab[paged_sidx];
        const device uchar* v_slab = slabs->v_slab[paged_sidx];
        const device half2* vs_slab = slabs->vs_slab[paged_sidx];
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < 2u; ++ki) {
            half2 kf[8];
            if (ki * 8u + fm < tile_valid_k) ar_unpack_kv8(k_slab, ks_slab, row_base + ki * 8u + fm, g, b, kf);
            else { for (uint d = 0u; d < 8u; ++d) kf[d] = half2(0.0h); }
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
            const uint q_row = q_row_base + r;
            const uint idx = r * 16u + sm_k;
            const bool vis = (q_row < total_q_rows) && (sm_k < tile_valid_k) && ar_mask_ok(q_row / GQA, kv_base_tok + sm_k, p, dag_masks);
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
            }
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
            if (ki * 8u + fm < tile_valid_k) ar_unpack_kv8(v_slab, vs_slab, row_base + ki * 8u + fm, g, b, vf);
            else { for (uint d = 0u; d < 8u; ++d) vf[d] = half2(0.0h); }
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
        }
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
                Part_LSE[$ * p.num_splits + split_idx] = valid ? (m_ref[sr] + log2(row_sum[sr])) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint N_D8 = 8u;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        const uint r = qi * 8u + fm, q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt = q_row / GQA, qh = kv_h * GQA + (q_row % GQA);
            const float inv_l = sAlpha[r];
$
        }
    }
})K",
             name, s.D, nq8, gqa, s.Hq, s.Hkv, QROW, QROW, QROW, epilogue_store("O_f[qi][di]", "g * 64u + b * 16u + di * 2u", "            "));
}

// ------------------------------------------------------------------------------------------------ Quest page selection
std::string af_quest_bounds(const std::string& name, const AttnFeatShape& s) {
    check(s.D == 256 && s.Hkv > 0, "af_quest_bounds (head_dim 256: one thread per dim)");
    return F(R"K(// Per-dimension (min, max) of K over each 32-token page [start_page, end_page) of the 8-bit paged cache, as half2;
// pages at or past kv_len get (0, 0). Grid (Hkv, end_page - start_page), 256 threads (one per dim).
kernel void $(device half2* k_bounds [[buffer(0)]], constant QuestParams& p [[buffer(1)]],
    constant KvSlabTableRO& slabs [[buffer(4)]], const device uint* phys_page_table [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HKV = $u;
    const uint hkv = tgid.x, pg = p.start_page + tgid.y;
    if (hkv >= HKV || pg >= p.end_page) return;
    const uint d = tid;
    const uint kb = pg * 32u;
    const uint k_lim = (p.kv_len > 0u) ? ((kb < p.kv_len) ? min(32u, p.kv_len - kb) : 0u) : 32u;
    if (k_lim == 0u) {
        k_bounds[((ulong)pg * HKV + hkv) * 256ul + d] = half2(0.0h, 0.0h);
        return;
    }
    const uint entry = phys_page_table[pg];
    const uint sidx = (entry >> 16) & 15u, pg_s = entry & 0xFFFFu;
    const device uchar* kc = slabs.k_slab[sidx];
    const device half2* ksb = slabs.ks_slab[sidx];
    const ulong row_base = ((ulong)pg_s * HKV + hkv) * 32ul;
    float mn = INFINITY, mx = -INFINITY;
    #pragma clang loop unroll_count(4)
    for (uint k = 0u; k < k_lim; k++) {
        const ulong row = row_base + (ulong)k;
        const float2 sb = float2(ksb[row * 4ul + (d >> 6)]);
        const float v = fma(float(kc[row * 256ul + d]), sb.x, sb.y);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    k_bounds[((ulong)pg * HKV + hkv) * 256ul + d] = half2(clamp_h(mn), clamp_h(mx));
})K",
             name, s.Hkv);
}

std::string af_quest_score(const std::string& name, const AttnFeatShape& s, bool mb8) {
    check(s.D == 256 && s.Hkv > 0 && s.Hq % s.Hkv == 0, "af_quest_score (head_dim 256: one thread per dim)");
    const uint32_t gqa = s.Hq / s.Hkv, gq6 = gqa < 6 ? gqa : 6;
    const std::string range = mb8 ? R"K(    const uint num_qb = (p.M + 7u) >> 3;
    const uint nz = max(1u, n_tg.z);
    const uint qb_stride = (num_qb + nz - 1u) / nz;
    const uint qb_begin = tgid.z * qb_stride;
    const uint qb_end = min(num_qb, qb_begin + qb_stride);
    if (hkv >= HKV || qb_begin >= qb_end) return;
)K"
                                  : R"K(    const uint qb_begin = 0u, qb_end = 1u;
    if (hkv >= HKV) return;
)K";
    return F(R"K(// Quest upper-bound score of every middle page (sink_pages .. recent_start_page) for each of the first GQ6 query heads
// of a KV head: sum over dims of max(q_hi * k_max, q_hi * k_min, q_lo * k_max, q_lo * k_min), with q_lo / q_hi the
// min / max of Q over the $. Grid (Hkv, 16, $), 256 threads (one per dim).
kernel void $(const device float* q_in [[buffer(0)]], const device half2* k_bounds [[buffer(1)]], device float* page_scores [[buffer(2)]],
    constant QuestParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HQ = $u, HKV = $u, GQA = $u, GQ6 = $u, N_SLOTS = $u;
    threadgroup half2 sQ[N_SLOTS][GQ6][256];
    const uint hkv = tgid.x;
$    const uint n_mid = (p.recent_start_page > p.sink_pages) ? (p.recent_start_page - p.sink_pages) : 0u;
    const uint y_stride = max(1u, n_tg.y) * 8u;
    for (uint qb0 = qb_begin; qb0 < qb_end; qb0 += N_SLOTS) {
        const uint n_lq = $;
        for (uint lq = 0u; lq < n_lq; ++lq) {
            const uint t_start = $, t_end = $;
            for (uint hl = 0u; hl < GQ6; ++hl) {
                float lo = (t_start < t_end) ? INFINITY : 0.0f;
                float hi = (t_start < t_end) ? -INFINITY : 0.0f;
                for (uint t = t_start; t < t_end; ++t) {
                    const float qv = q_in[((ulong)t * HQ + (hkv * GQA + hl)) * 256ul + tid];
                    lo = min(lo, qv);
                    hi = max(hi, qv);
                }
                sQ[lq][hl][tid] = half2(clamp_h(lo), clamp_h(hi));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tgid.y * 8u + sg; idx < n_mid; idx += y_stride) {   // one page per simdgroup, 8 dims per lane
            const uint pg = p.sink_pages + idx;
            const device uint4* kb_u4 = (const device uint4*)(k_bounds + ((ulong)pg * HKV + hkv) * 256ul + lane * 8u);
            const uint4 u0 = kb_u4[0];
            const uint4 u1 = kb_u4[1];
            const half2 b0 = as_type<half2>(u0.x), b1 = as_type<half2>(u0.y);
            const half2 b2 = as_type<half2>(u0.z), b3 = as_type<half2>(u0.w);
            const half2 b4 = as_type<half2>(u1.x), b5 = as_type<half2>(u1.y);
            const half2 b6 = as_type<half2>(u1.z), b7 = as_type<half2>(u1.w);
            const float4 kmn0 = float4(b0.x, b1.x, b2.x, b3.x);
            const float4 kmx0 = float4(b0.y, b1.y, b2.y, b3.y);
            const float4 kmn1 = float4(b4.x, b5.x, b6.x, b7.x);
            const float4 kmx1 = float4(b4.y, b5.y, b6.y, b7.y);
            for (uint lq = 0u; lq < n_lq; ++lq) {
                const uint slot = $;
                for (uint hl = 0u; hl < GQ6; ++hl) {
                    const threadgroup uint4* qp = (const threadgroup uint4*)(&sQ[lq][hl][lane * 8u]);
                    const uint4 q0 = qp[0], q1 = qp[1];
                    const half2 qa0 = as_type<half2>(q0.x), qa1 = as_type<half2>(q0.y);
                    const half2 qa2 = as_type<half2>(q0.z), qa3 = as_type<half2>(q0.w);
                    const half2 qa4 = as_type<half2>(q1.x), qa5 = as_type<half2>(q1.y);
                    const half2 qa6 = as_type<half2>(q1.z), qa7 = as_type<half2>(q1.w);
                    const float4 ql0 = float4(qa0.x, qa1.x, qa2.x, qa3.x);
                    const float4 qh0 = float4(qa0.y, qa1.y, qa2.y, qa3.y);
                    const float4 ql1 = float4(qa4.x, qa5.x, qa6.x, qa7.x);
                    const float4 qh1 = float4(qa4.y, qa5.y, qa6.y, qa7.y);
                    const float4 m0  = max(max(qh0 * kmx0, qh0 * kmn0), max(ql0 * kmx0, ql0 * kmn0));
                    const float4 m1  = max(max(qh1 * kmx1, qh1 * kmn1), max(ql1 * kmx1, ql1 * kmn1));
                    const float4 sum4 = m0 + m1;
                    const float acc = (sum4.x + sum4.y) + (sum4.z + sum4.w);
                    const float s_hl = simd_sum(acc);
                    if (lane == 0u && pg < p.score_stride) page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg] = s_hl;
                }
            }
        }
$    }
})K",
             mb8 ? "block of 8 query rows (one slot per block, 2 blocks per pass)" : "M query rows", mb8 ? "ceil(ceil(M / 8) / 4)" : "1",
             name, s.Hq, s.Hkv, gqa, gq6, mb8 ? 2 : 1, range, mb8 ? "min(N_SLOTS, qb_end - qb0)" : "1u", mb8 ? "(qb0 + lq) * 8u" : "0u",
             mb8 ? "min(p.M, t_start + 8u)" : "p.M", mb8 ? "(qb0 + lq) * HKV + hkv" : "hkv",
             mb8 ? "        if (qb0 + N_SLOTS < qb_end) threadgroup_barrier(mem_flags::mem_threadgroup);\n" : "");
}

std::string af_quest_topk(const std::string& name, const AttnFeatShape& s, bool mb8) {
    check(s.Hkv > 0 && s.Hq % s.Hkv == 0, "af_quest_topk");
    const uint32_t gqa = s.Hq / s.Hkv, gq6 = gqa < 6 ? gqa : 6;
    std::vector<std::string> ninf(gq6, "-INFINITY");
    const std::string slot = mb8 ? R"K(    const uint qb = tgid.y;
    if (qb * 8u >= p.M) return;
    const uint slot = qb * HKV + hkv;
)K"
                                 : "    const uint slot = hkv;\n";
    return F(R"K(// Quest page selection for one slot ($): the sink pages, the recent pages and the K_mid middle pages with the best
// max over heads of (score_h - max_h), found by a 256-bin radix select on the scores' keys (1 to 4 passes of 8 bits),
// written as an ascending page list and a count. Grid (Hkv, $), 256 threads.
kernel void $(device float* page_scores [[buffer(0)]], device uint* active_pages [[buffer(1)]], device uint* active_counts [[buffer(2)]],
    constant QuestParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HKV = $u, GQ6 = $u;
    const uint hkv = tgid.x;
    if (hkv >= HKV) return;
$    threadgroup float       sMaxH[GQ6];
    threadgroup float       sRedF[GQ6][8];
    threadgroup uint        sRedU[8];
    threadgroup uint        sCut[3];
    threadgroup atomic_uint sBits[256];
    threadgroup atomic_uint sTaken;
    const uint pg_lo = p.sink_pages;
    const uint pg_hi = min(p.recent_start_page, min(p.total_pages, min(p.score_stride, 8192u)));
    const uint n_rec = (p.total_pages > p.recent_start_page) ? (p.total_pages - p.recent_start_page) : 0u;
    uint K_mid = (p.budget_pages > p.sink_pages + n_rec) ? (p.budget_pages - p.sink_pages - n_rec) : 0u;
    const uint n_mid = (pg_hi > pg_lo) ? (pg_hi - pg_lo) : 0u;
    if (K_mid > n_mid) K_mid = n_mid;
    // 1. Per-head max of the finite scores over the middle pages.
    float mx[GQ6] = {$};
    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
        for (uint hl = 0u; hl < GQ6; hl++) {
            const float sc = page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg];
            if (is_finite(sc)) mx[hl] = max(mx[hl], sc);
        }
    }
    for (uint hl = 0u; hl < GQ6; hl++) {
        const float m = simd_max(mx[hl]);
        if (lane == 0u) sRedF[hl][sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint hl = 0u; hl < GQ6; hl++) {
            const float v = simd_max((lane < 8u) ? sRedF[hl][lane] : -INFINITY);
            if (lane == 0u) sMaxH[hl] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 2. Combined score as a key; up to 4096 keys stay in registers, more go to score row 6.
    const bool use_reg = (n_mid <= 4096u);
    uint k_reg[16];
    uint n_own = 0u;
    device uint* comb_u = (device uint*)(page_scores + ((ulong)slot * 7u + 6u) * p.score_stride);
    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
        float c = -INFINITY;
        for (uint hl = 0u; hl < GQ6; hl++) {
            const float sc = page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg];
            const float mh = sMaxH[hl];
            if (is_finite(sc) && is_finite(mh)) c = max(c, sc - mh);
        }
        if (use_reg) k_reg[n_own++] = af_desc_key(c);
        else comb_u[pg] = af_desc_key(c);
    }
    // 3. Radix select of the K_mid-th key, from the most significant byte.
    uint strict_lt = 0u;
    uint tie_hi = 0xFFFFFFFFu;
    bool exact_no_tie = false;
    if (K_mid > 0u && K_mid < n_mid) {
        uint prefix = 0u, match_mask = 0u, rem_k = K_mid;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    const uint kv = k_reg[j];
                    if ((kv & match_mask) == prefix) atomic_fetch_add_explicit(&sBits[(kv >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    const uint kv = comb_u[pg];
                    if ((kv & match_mask) == prefix) atomic_fetch_add_explicit(&sBits[(kv >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint h = atomic_load_explicit(&sBits[tid], memory_order_relaxed);   // prefix sum over the 256 bins
            const uint ex = simd_prefix_exclusive_sum(h);
            const uint st = simd_sum(h);
            if (lane == 0u) sRedU[sg] = st;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) sg_off += sRedU[s];
            const uint excl = sg_off + ex, incl = excl + h;
            if (excl < rem_k && incl >= rem_k) {
                sCut[0] = prefix | (tid << shift);
                sCut[1] = rem_k - excl;
                sCut[2] = (incl == rem_k) ? 2u : ((pass == 3u) ? 1u : 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint next_prefix = sCut[0], next_rem = sCut[1], done_mode = sCut[2];
            if (done_mode == 2u) {   // the cutoff is a bin boundary: count(kv <= tie_hi) == K_mid
                const uint low_mask = (shift == 0u) ? 0u : ((1u << shift) - 1u);
                strict_lt = next_prefix;
                tie_hi = next_prefix | low_mask;
                exact_no_tie = true;
                break;
            } else if (done_mode == 1u) {   // a full 32-bit cutoff key with ties
                strict_lt = next_prefix;
                tie_hi = next_prefix;
                exact_no_tie = false;
                break;
            } else {
                prefix = next_prefix;
                rem_k = next_rem;
                match_mask |= (0xFFu << shift);
            }
        }
    }
    // 4. Mark the sink, recent and selected middle pages in an 8192-bit mask.
    atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sTaken, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sink_lim = min(p.sink_pages, 8192u);
    for (uint pg = tid; pg < sink_lim; pg += 256u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
    const uint rec_lim = min(p.total_pages, 8192u);
    for (uint pg = p.recent_start_page + tid; pg < rec_lim; pg += 256u)
        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
    if (K_mid > 0u) {
        if (K_mid == n_mid) {
            for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                if (pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
            }
        } else if (exact_no_tie) {
            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    if (k_reg[j] <= tie_hi) {
                        const uint pg = pg_lo + tid + j * 256u;
                        if (pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    if (comb_u[pg] <= tie_hi && pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                }
            }
        } else {
            // Keys better than the cutoff (fewer than K_mid, all kept), then the ties until K_mid are taken.
            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    if (k_reg[j] < strict_lt) {
                        const uint pg = pg_lo + tid + j * 256u;
                        const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                        if (taken_slot < K_mid && pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    if (comb_u[pg] < strict_lt) {
                        const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                        if (taken_slot < K_mid && pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(&sTaken, memory_order_relaxed) < K_mid) {
                if (use_reg) {
                    for (uint j = 0u; j < n_own; ++j) {
                        if (k_reg[j] == strict_lt) {
                            if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                            const uint pg = pg_lo + tid + j * 256u;
                            const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                            if (taken_slot < K_mid && pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                        }
                    }
                } else {
                    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                        if (comb_u[pg] == strict_lt) {
                            if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                            const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                            if (taken_slot < K_mid && pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 5. The mask as an ascending page list (prefix sum of the per-thread popcounts).
    const uint w = atomic_load_explicit(&sBits[tid], memory_order_relaxed);
    const uint c = popcount(w);
    const uint sg_ex = simd_prefix_exclusive_sum(c);
    const uint sg_tot = simd_sum(c);
    if (lane == 0u) sRedU[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint k = 0u; k < sg; k++) sg_off += sRedU[k];
    uint out_pos = sg_off + sg_ex;
    const ulong out_base = (ulong)slot * p.max_active_pages;
    uint cur_w = w;
    while (cur_w != 0u) {
        const uint b = ctz(cur_w);
        if (out_pos < p.max_active_pages) active_pages[out_base + out_pos] = tid * 32u + b;
        out_pos++;
        cur_w &= (cur_w - 1u);
    }
    if (tid == 255u) active_counts[slot] = min(out_pos, p.max_active_pages);
})K",
             mb8 ? "one block of 8 query rows" : "one KV head", mb8 ? "ceil(M / 8)" : "1", name, s.Hkv, gq6, slot, join(ninf, ", "));
}

// ------------------------------------------------------------------------------------------------ library
std::string attn_feat_name(int role, const AttnFeatShape& s) {
    static const char* tag[AF_COUNT] = {"q_prep_mrope",   "q_prep_hier_mrope", "kv8_prep_mrope", "mtp_kv4_prep_seq", "mtp_kv4_prep_mrope",
                                        "mtp_kv4_prep_tree", "mtp_attn_m1",    "mtp_attn_2d",    "mtp_attn_bq48",    "mtp_attn_p1",
                                        "quest_bounds",   "quest_score",       "quest_score_mb8", "quest_topk",      "quest_topk_mb8",
                                        "quest_rq8",      "quest_rq16",        "quest_rq24",     "quest_2d",         "quest_bq48",
                                        "quest_p1",       "attn_combine"};
    return F("g_af_$_q$_kv$_d$", tag[role], s.Hq, s.Hkv, s.D);
}

bool attn_feat_supported(const AttnFeatShape& s, std::string* why_not, uint32_t roles) {
    const char* bad = nullptr;
    if (s.D != 256) bad = "head_dim must be 256";
    else if (s.Hkv == 0 || s.Hq == 0 || s.Hq % s.Hkv != 0) bad = "query heads must be a nonzero multiple of KV heads";
    else if ((roles & AF_ROPE) != 0u && (s.rotary_dim % 64 != 0 || s.rotary_dim > s.D))   // only the Q / KV prep roles rotate
        bad = "rotary_dim must be a multiple of 64 and at most head_dim (Q / KV prep roles)";
    if (bad != nullptr && why_not != nullptr) *why_not = bad;
    return bad == nullptr;
}

Library attn_feat_library(const AttnFeatShape& s, uint32_t roles, std::string* why_not) {
    if (!attn_feat_supported(s, why_not, roles)) return {};
    Library out;
    std::vector<std::string> parts = {prelude(), tiled_helpers(), attn_rest_helpers(), attn_feat_helpers(s)};
    auto add = [&](int role, auto&& gen) {
        if (((roles >> role) & 1u) == 0u) return;
        const std::string name = attn_feat_name(role, s);
        parts.push_back(gen(name));
        out.kernels.push_back(name);
    };
    add(AF_Q_PREP_MROPE, [&](const std::string& n) { return af_q_prep_mrope(n, s, false); });
    add(AF_Q_PREP_HIER_MROPE, [&](const std::string& n) { return af_q_prep_mrope(n, s, true); });
    add(AF_KV_PREP_MROPE, [&](const std::string& n) { return af_kv_prep(n, s, 8, true, 1); });
    add(AF_MTP_KV_PREP_SEQ, [&](const std::string& n) { return af_kv_prep(n, s, 4, false, 0); });
    add(AF_MTP_KV_PREP_MROPE, [&](const std::string& n) { return af_kv_prep(n, s, 4, false, 1); });
    add(AF_MTP_KV_PREP_TREE, [&](const std::string& n) { return af_kv_prep(n, s, 4, false, 2); });
    add(AF_MTP_ATTN_M1, [&](const std::string& n) { return af_attn_m1(n, s, AF_KV_FLAT4); });
    add(AF_MTP_ATTN_2D, [&](const std::string& n) { return af_attn_2d(n, s, AF_KV_FLAT4); });
    add(AF_MTP_ATTN_BQ48, [&](const std::string& n) { return af_attn_bq48(n, s, AF_KV_FLAT4); });
    add(AF_MTP_ATTN_P1, [&](const std::string& n) { return af_attn_p1(n, s, AF_KV_FLAT4); });
    add(AF_QUEST_BOUNDS, [&](const std::string& n) { return af_quest_bounds(n, s); });
    add(AF_QUEST_SCORE, [&](const std::string& n) { return af_quest_score(n, s, false); });
    add(AF_QUEST_SCORE_MB8, [&](const std::string& n) { return af_quest_score(n, s, true); });
    add(AF_QUEST_TOPK, [&](const std::string& n) { return af_quest_topk(n, s, false); });
    add(AF_QUEST_TOPK_MB8, [&](const std::string& n) { return af_quest_topk(n, s, true); });
    add(AF_QUEST_RQ8, [&](const std::string& n) { return af_attn_quest_rq(n, s, 1); });
    add(AF_QUEST_RQ16, [&](const std::string& n) { return af_attn_quest_rq(n, s, 2); });
    add(AF_QUEST_RQ24, [&](const std::string& n) { return af_attn_quest_rq(n, s, 3); });
    add(AF_QUEST_2D, [&](const std::string& n) { return af_attn_2d(n, s, AF_KV_QUEST8); });
    add(AF_QUEST_BQ48, [&](const std::string& n) { return af_attn_bq48(n, s, AF_KV_QUEST8); });
    add(AF_QUEST_P1, [&](const std::string& n) { return af_attn_p1(n, s, AF_KV_QUEST8); });
    add(AF_COMBINE, [&](const std::string& n) { return attn_combine(n, s.D); });
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
