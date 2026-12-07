// Attention kernel templates for 16-bit and 4-bit KV caches. See kgen_attn_kv.hpp.
#include "kgen_attn_kv.hpp"
#include "kgen_attn_rest.hpp"
#include "kgen_util.hpp"

#include <stdexcept>
#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

// Replaces every occurrence of a in s (at least one).
void replace_all(std::string& s, const std::string& a, const std::string& b) {
    size_t n = 0;
    for (size_t p = s.find(a); p != std::string::npos; p = s.find(a, p + b.size())) {
        s.replace(p, a.size(), b);
        ++n;
    }
    if (n == 0) throw std::logic_error("kgen: replace target missing: " + a);
}

// The dequantized 4-bit values of one uint4 (b0..b3: 16 bytes) into dst_lo (low nibbles) and dst_hi (high nibbles).
const char* kv4_store_nibbles = R"K(        const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
        const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
        dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
        dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
        dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
        dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
        dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
        dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
        dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
        dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
)K";

// One 16-token tile row kr of a 128-thread loader: thread (kr, sub32) fills sKV[kr][sub32 * 32 .. + 31] from row `row`
// of a 16-bit, 8-bit or 4-bit cache (data at dat, scales at sbp).
std::string tile_row_load(uint32_t bits, const char* dat, const char* sbp) {
    if (bits == 16)
        return F(R"K(        const device uint4* hp = (const device uint4*)($ + row * 512ul + sub32 * 64u);
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * STR + sub32 * 32u);
        dst_u4[0] = hp[0]; dst_u4[1] = hp[1]; dst_u4[2] = hp[2]; dst_u4[3] = hp[3];
)K",
                 dat);
    if (bits == 8)
        return F(R"K(        const half2 sb = $[row * 4ul + (sub32 >> 1)];
        const half4 hs = half4(sb.x), hb = half4(sb.y);
        const device uint4* qp = (const device uint4*)($ + row * 256ul + sub32 * 32u);
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * STR + sub32 * 32u);
        const uint4 u0 = qp[0], u1 = qp[1];
        dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
        dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
        dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
        dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
        dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
        dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
        dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
        dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
)K",
                 sbp, dat);
    return F(R"K(        const half2 sb = $[row * 4ul + grp64];
        const half4 hs = half4(sb.x), hb = half4(sb.y);
        const uint4 u = ((const device uint4*)($ + row * 128ul + grp64 * 32u))[half16];
        threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * STR + grp64 * 64u + half16 * 16u);
        threadgroup half4* dst_hi = dst_lo + 8u;
)K",
             sbp, dat) +
           kv4_store_nibbles;
}

const char* tile_row_zero = R"K(        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * STR + sub32 * 32u);
        dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
)K";

}  // namespace

std::string attn_kv_helpers(uint32_t bits) {
    check(bits == 16 || bits == 8 || bits == 4, "attn_kv_helpers (bits 16, 8, or 4)");
    const std::string common = R"K(#ifndef KGEN_ATTN_KV_COMMON
#define KGEN_ATTN_KV_COMMON
struct KvSlabTableRW { device uchar* k_slab[32]; device uchar* v_slab[32]; device half2* ks_slab[32]; device half2* vs_slab[32]; };
struct TreeParams { uint is_tree; uint n_nodes; uint mask_base_pos; uint pad0; uint mask[16]; uint depth[16]; int parent[16];
                    int gdn_load[16]; int gdn_save[16]; };
struct WideTreeRoPEParams { uint depth_base_pos; uint pad0; uint pad1; uint pad2; ushort depth[192]; };
// NeoX RoPE on v[0..7] (32 lanes x 8 = 256 dims) at the M-RoPE positions pos3d_row[j % 3], rotary_dim a multiple of 64.
inline void kva_rope_mrope(thread float (&v)[8], uint rotary_dim, float rope_theta, const device int* pos3d_row, uint lane) {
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
// Tree or causal visibility of KV position kp for query token qt (mask_mode 1 or 0), with the sink + window rule.
inline bool kva_mask_ok(uint qt, uint kp, constant UnifiedAttnParams& p, const device uint* dag_masks) {
    if (p.mask_mode == 1u) {
        if (kp > dag_masks[qt * 8u + 0u]) return false;
        if (p.window_size > 0u && kp >= p.sink_tokens) {
            const uint qp_seq = dag_masks[qt * 8u + 1u];
            const uint q_min  = (qp_seq + 1u > p.window_size) ? (qp_seq + 1u - p.window_size) : 0u;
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
#endif
)K";
    std::vector<std::string> o = {common};
    const std::string k = F("kv$", bits);
    // Register unpack of 16 values of one paged row (g = 64-element group, b = 16-element block), for the reg4d passes.
    if (bits == 16) {
        o.push_back(R"K(// 16 values of one 16-bit KV row into registers: g = 64-element group, b = 16-element block within it.
inline void kv16_unpack16(const device uchar* slab, const device half2* slab_sb, ulong row, uint g, uint b, thread half2 (&out)[8]) {
    const device half2* hp = (const device half2*)(slab + row * 512ul + (g * 64u + b * 16u) * 2u);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) out[i] = hp[i];
})K");
    } else if (bits == 8) {
        o.push_back(R"K(inline void kv8_unpack16(const device uchar* slab, const device half2* slab_sb, ulong row, uint g, uint b, thread half2 (&out)[8]) {
    ar_unpack_kv8(slab, slab_sb, row, g, b, out);
})K");
    } else {
        o.push_back(R"K(// 16 values of one 4-bit KV row into registers: g = 64-element group, b = 16-element block within it (low nibbles hold
// elements 0..31 of the group, high nibbles 32..63).
inline void kv4_unpack16(const device uchar* slab, const device half2* slab_sb, ulong row, uint g, uint b, thread half2 (&out)[8]) {
    const half2 sb = slab_sb[row * 4ul + g];
    const half2 hs = half2(sb.x), hb = half2(sb.y);
    const uint4 u = *(const device uint4*)(slab + row * 128ul + g * 32u + (b & 1u) * 16u);
    const uint shift = (b & 2u) << 1;
    const uchar4 m = uchar4(0x0Fu);
    const uchar4 c0 = (as_type<uchar4>(u.x) >> shift) & m;
    const uchar4 c1 = (as_type<uchar4>(u.y) >> shift) & m;
    const uchar4 c2 = (as_type<uchar4>(u.z) >> shift) & m;
    const uchar4 c3 = (as_type<uchar4>(u.w) >> shift) & m;
    out[0] = fma(half2(c0.x, c0.y), hs, hb); out[1] = fma(half2(c0.z, c0.w), hs, hb);
    out[2] = fma(half2(c1.x, c1.y), hs, hb); out[3] = fma(half2(c1.z, c1.w), hs, hb);
    out[4] = fma(half2(c2.x, c2.y), hs, hb); out[5] = fma(half2(c2.z, c2.w), hs, hb);
    out[6] = fma(half2(c3.x, c3.y), hs, hb); out[7] = fma(half2(c3.z, c3.w), hs, hb);
})K");
    }
    // 32 values of row kr of a 32-token page into sKV[kr][ch * 32 ..] (rows >= tile_k zeroed); 256 threads, hierarchical prefill.
    if (bits == 8) {
        o.push_back(R"K(__attribute__((always_inline)) inline void kv8_hier_ld(threadgroup half (&sKV)[32][264], const device uchar* slab_kv,
    const device half2* slab_sb, uint pg_in_slab, uint tile_k, uint kr, uint ch, uint Hkv, uint hkv) {
    ar_hier_ld_kv8(sKV, slab_kv, slab_sb, pg_in_slab, tile_k, kr, ch, Hkv, hkv);
})K");
    } else {
        std::string body;
        if (bits == 16) {
            body = R"K(        const device uint4* hp = (const device uint4*)(slab_kv + row * 512ul + ch * 64u);
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(&sKV[kr][ch * 32u]);
        dst_u4[0] = hp[0]; dst_u4[1] = hp[1]; dst_u4[2] = hp[2]; dst_u4[3] = hp[3];
)K";
        } else {
            body = std::string(R"K(        uint grp64  = ch >> 1;
        uint half16 = ch & 1u;
        half2 s = slab_sb[row * 4ul + grp64];
        half4 hs = half4(s.x), hb = half4(s.y);
        uint4 u = *(const device uint4*)(slab_kv + row * 128ul + grp64 * 32u + half16 * 16u);
        threadgroup half4* dst_lo = (threadgroup half4*)(&sKV[kr][grp64 * 64u + half16 * 16u]);
        threadgroup half4* dst_hi = dst_lo + 8u;
)K") + kv4_store_nibbles;
        }
        o.push_back(F(R"K(// 32 values of KV row kr (< tile_k, else zeros) of a 32-token page into sKV[kr][ch * 32 ..]; 256 threads fill 32 rows.
__attribute__((always_inline)) inline void $_hier_ld(threadgroup half (&sKV)[32][264], const device uchar* slab_kv,
    const device half2* slab_sb, uint pg_in_slab, uint tile_k, uint kr, uint ch, uint Hkv, uint hkv) {
    threadgroup half4* dst = (threadgroup half4*)(&sKV[kr][ch * 32u]);
    if (kr < tile_k) {
        ulong row = ((ulong)pg_in_slab * Hkv + hkv) * 32ul + kr;
$    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; i++) dst[i] = half4(0.0h);
    }
})K",
                      k, body));
    }
    // 128-thread 16-token tile loaders: paged with rows past tile_valid_k zeroed, paged full tile, flat with zeroing.
    const std::string idx = (bits == 4) ? "    const uint kr = tid >> 3, sub32 = tid & 7u, grp64 = sub32 >> 1, half16 = tid & 1u;\n"
                                        : "    const uint kr = tid >> 3, sub32 = tid & 7u;\n";
    o.push_back(F(R"K(// A 16-token tile of a paged slab (rows >= tile_valid_k zeroed) into sKV rows of STR halves; 128 threads, 32 values each.
template <uint STR>
inline void $_ld_tile(const device uchar* slab_data, const device half2* slab_sb, threadgroup half* sKV, uint pg_in_slab,
    uint tok_in_pg_base, uint tile_valid_k, uint kv_h, uint tid, uint Hkv) {
    const ulong row_base = ((ulong)pg_in_slab * Hkv + kv_h) * 32ul + tok_in_pg_base;
$    if (kr < tile_valid_k) {
        const ulong row = row_base + kr;
$    } else {
$    }
}
// A full 16-token tile of a paged slab into sKV rows of STR halves; 128 threads, 32 values each.
template <uint STR>
inline void $_ld_tile_full(const device uchar* slab_data, const device half2* slab_sb, threadgroup half* sKV, ulong row_base, uint tid) {
$    {
        const ulong row = row_base + kr;
$    }
}
// A 16-token tile of the flat cache [token, Hkv, row] (rows >= tile_valid_k zeroed) into sKV rows of STR halves; 128 threads.
template <uint STR>
inline void $_ld_tile_flat(const device uchar* kv_cache, const device half2* kv_sb, threadgroup half* sKV, uint kv_base_tok,
    uint tile_valid_k, uint kv_h, uint tid, uint Hkv) {
$    if (kr < tile_valid_k) {
        const ulong row = (ulong)(kv_base_tok + kr) * Hkv + kv_h;
$    } else {
$    }
})K",
                  k, idx, tile_row_load(bits, "slab_data", "slab_sb"), tile_row_zero, k, idx, tile_row_load(bits, "slab_data", "slab_sb"), k,
                  idx, tile_row_load(bits, "kv_cache", "kv_sb"), tile_row_zero));
    return join(o, "\n") + "\n";
}

// ------------------------------------------------------------------------------------------------ KV prep
std::string kv_prep_kv(const std::string& name, uint32_t bits, uint32_t Hkv, uint32_t D, bool paged, uint32_t pos_mode) {
    check(D == 256 && Hkv > 0 && (bits == 16 || bits == 8 || bits == 4) && pos_mode <= 3, "kv_prep_kv (head_dim 256, bits 16/8/4, pos_mode 0..3)");
    std::string dst_args = paged ? std::string("constant KvSlabTableRW& slabs [[buffer(8)]], const device uint* phys_page_table [[buffer(9)]]")
                                 : std::string("device uchar* k_cache [[buffer(4)]], device uchar* v_cache [[buffer(5)]]") +
                                       (bits < 16 ? ", device half2* k_sb [[buffer(6)]], device half2* v_sb [[buffer(7)]]" : "");
    static const char* pos_arg[4] = {"", ", const device int* pos3d [[buffer(10)]]", ", constant TreeParams& tp [[buffer(11)]]",
                                     ", constant WideTreeRoPEParams& rp [[buffer(12)]]"};
    static const char* row_cap[4] = {"", "", " || t >= 16u", " || t >= 192u"};
    static const char* pos_what[4] = {"sequential", "M-RoPE", "tree", "wide-tree"};
    dst_args += pos_arg[pos_mode];
    const uint32_t row_bytes = bits == 16 ? 512 : (bits == 8 ? 256 : 128);
    std::string dst;
    if (paged) {
        dst = F(R"K(    const uint log_tok = p.pos + t;
    const uint entry = phys_page_table[log_tok >> 5];
    const uint sidx = (entry >> 16) & 31u, pg_s = entry & 0xFFFFu, tok_pg = log_tok & 31u;
    const ulong row = ((ulong)pg_s * HKV + h) * 32ul + tok_pg;
    device uchar* kdst = slabs.k_slab[sidx] + row * $ul;
    device uchar* vdst = slabs.v_slab[sidx] + row * $ul;
)K",
                row_bytes, row_bytes);
        if (bits < 16) dst += "    device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;\n    device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;\n";
    } else {
        dst = F(R"K(    const ulong row = (ulong)(p.pos + t) * HKV + h;
    device uchar* kdst = k_cache + row * $ul;
    device uchar* vdst = v_cache + row * $ul;
)K",
                row_bytes, row_bytes);
        if (bits < 16) dst += "    device half2* ksbd = k_sb + row * 4ul;\n    device half2* vsbd = v_sb + row * 4ul;\n";
    }
    std::string store;
    if (bits == 16) {
        store = R"K(    device half* kh = (device half*)kdst;
    device half* vh = (device half*)vdst;
    for (uint i = 0u; i < 8u; i++) {
        const uint idx = i * 32u + lane;
        kh[idx] = clamp_h(kv[i]);
        vh[idx] = clamp_h(vv[i]);
    }
)K";
    } else if (bits == 8) {
        auto quant8 = [](const char* a, const char* b, const char* sb, const char* d) {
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
                     a, b, sb, d, d);
        };
        store = F(R"K(    constexpr float QMAX = 255.0f;
    for (uint g = 0u; g < 4u; g++) {
$
$
    }
)K",
                  quant8("kv[2u * g]", "kv[2u * g + 1u]", "ksbd", "kdst"), quant8("vv[2u * g]", "vv[2u * g + 1u]", "vsbd", "vdst"));
    } else {
        // One 64-element group of K or V: lane holds elements a and b (a in the low nibble); scale and minimum as half2.
        auto quant = [](const char* a, const char* b, const char* sb, const char* d) {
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
            $[g * 32u + lane] = uchar(q0 | (q1 << 4u));
        })K",
                     a, b, sb, d);
        };
        store = F(R"K(    constexpr float QMAX = 15.0f;
    for (uint g = 0u; g < 4u; g++) {
$
$
    }
)K",
                  quant("kv[2u * g]", "kv[2u * g + 1u]", "ksbd", "kdst"), quant("vv[2u * g]", "vv[2u * g + 1u]", "vsbd", "vdst"));
    }
    static const char* rope[4] = {"ar_rope_regs(kv, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset, lane);",
                                  "kva_rope_mrope(kv, p.rotary_dim, p.rope_theta, pos3d + (ulong)t * 3ul, lane);",
                                  "ar_rope_regs(kv, p.rotary_dim, p.rope_theta, int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset, lane);",
                                  "ar_rope_regs(kv, p.rotary_dim, p.rope_theta, int(rp.depth_base_pos + uint(rp.depth[t])) + p.rope_offset, lane);"};
    return F(R"K(// K RMSNorm and RoPE ($ positions), then K and V into the $ $-bit KV cache. Grid: (Hkv, M), 32 threads.
kernel void $(const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant FullAttnParams& p [[buffer(3)]], $,
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = $u, HKV = $u;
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
$$})K",
             pos_what[pos_mode], paged ? "paged" : "flat", bits, name, dst_args, D, Hkv, row_cap[pos_mode], rope[pos_mode], dst, store);
}

// ------------------------------------------------------------------------------------------------ paged passes (kgen_attn_rest bodies)
namespace {

std::string rq_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t nq8) {
    std::string code = fa_attn_rq(name, Hq, Hkv, D, nq8);
    replace_all(code, "ar_unpack_kv8(", F("kv$_unpack16(", bits));
    replace_once(code, "over the 8-bit paged KV cache", F("over the $-bit paged KV cache", bits));
    return code;
}

std::string hier_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    std::string code = fa_prefill_hier(name, Hq, Hkv, D);
    replace_all(code, "ar_hier_ld_kv8(", F("kv$_hier_ld(", bits));
    replace_once(code, "over the 8-bit paged KV cache", F("over the $-bit paged KV cache", bits));
    return code;
}

std::string bq48_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    std::string code = fa_attn_bq48(name, Hq, Hkv, D);
    const std::string k = F("kv$", bits);
    // Full tiles load with 128 threads (the 8-bit kernel uses 256); simdgroups 9..11 still run the softmax meanwhile.
    replace_once(code, "if (tid < 256u) ar_ld_kv8_tile_256t(slabs->k_slab",
                 F("if (tid < 128u) $_ld_tile_full<KV_STRIDE>(slabs->k_slab", k));
    replace_once(code, "if (tid < 256u) {\n                    ar_ld_kv8_tile_256t(slabs->v_slab",
                 F("if (tid < 128u) {\n                    $_ld_tile_full<KV_STRIDE>(slabs->v_slab", k));
    replace_all(code, "ar_ld_kv8_tile(", F("$_ld_tile<KV_STRIDE>(", k));
    replace_once(code, "over the 8-bit paged KV cache", F("over the $-bit paged KV cache", bits));
    replace_once(code, "KV8 loads with 256 threads", F("KV$ loads with 128 threads", bits));
    return code;
}

// ------------------------------------------------------------------------------------------------ masked-loop passes
// Pieces shared by the 2d, m1 and flat bq48 passes: they keep every hand-written step (no interior fast path), with the
// window rule, for mask_mode 0 or 1.
struct LoopKv {
    std::string k;   // "kv16" or "kv4"
    bool paged;
    // Load call for K or V into sKV (rows of KV_STRIDE halves), for 128 threads.
    std::string load(char c) const {
        const std::string C(1, c);
        if (paged)
            return F("$_ld_tile<KV_STRIDE>(slabs->$_slab[paged_sidx], slabs->$s_slab[paged_sidx], sKV, paged_pg, paged_toff, tile_valid_k, kv_h, tid, HKV);",
                     k, C, C);
        const std::string up = (c == 'k') ? "K" : "V";
        return F("$_ld_tile_flat<KV_STRIDE>($_cache, $_sb, sKV, kv_base_tok, tile_valid_k, kv_h, tid, HKV);", k, up, up);
    }
};

const char* kernel_args = R"K((const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]], const device uchar* V_cache [[buffer(2)]],
    const device half2* K_sb [[buffer(3)]], const device half2* V_sb [[buffer(4)]],
    const device float* Z_gate [[buffer(5)]], device void* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant UnifiedAttnParams& p [[buffer(8)]], const device uint* dag_masks [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
)K";

// KV split of this threadgroup (window start tile when sink_tokens == 0), and the empty-split exit.
const char* split_head = R"K(    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
    const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint eff_kv_len = min(p.kv_len, max_kv_for_qtile + 1u);
    const uint total_v_tiles = (eff_kv_len + BK - 1u) / BK;
    uint tile_lo = 0u;
    if (p.mask_mode == 0u && p.window_size > 0u && p.sink_tokens == 0u) {
        const uint min_qp_tile = p.q_start_pos + qt_min;
        const uint win_lo_t = (min_qp_tile + 1u > p.window_size) ? (min_qp_tile + 1u - p.window_size) : 0u;
        tile_lo = min(total_v_tiles, win_lo_t / BK);
    }
    const uint active_tiles = total_v_tiles - tile_lo;
    const uint q_div = active_tiles / p.num_splits, r_rem = active_tiles % p.num_splits;
    const uint v_start = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint v_end = v_start + q_div + (split_idx < r_rem ? 1u : 0u);
    if (v_start >= v_end) {   // empty split: -inf LSE, or a zero output with one split
        if (p.num_splits > 1u) {
            for (uint r = tid; r < BQ; r += NTHR) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows)
                    Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] = -INFINITY;
            }
        } else {
            for (uint idx = tid; idx < BQ * (D / 4u); idx += NTHR) {
                const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r;
                if (q_row < total_q_rows)
                    *(device half4*)((device half*)Out_or_PartO + ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D + c4) = half4(0.0h);
            }
        }
        return;
    }
)K";

// Window bounds of the tile loop, and the slab table and page table of a paged cache.
std::string loop_setup(bool paged) {
    std::string s = R"K(    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint win_lo_min = (p.window_size > 0u && tile_min_qp + 1u > p.window_size) ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size) ? (tile_max_kv + 1u - p.window_size) : 0u;
)K";
    if (paged)
        s += "    const device KvSlabTableRO* slabs = (const device KvSlabTableRO*)K_cache;\n"
             "    const device uint* phys_pt = (const device uint*)V_cache;\n";
    return s;
}

// Start of one 16-token tile: bounds, the masked-out skips, and its page.
std::string tile_head(bool paged) {
    std::string s = R"K(        const uint kv_base_tok = vt * BK;
        const uint tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
        if (tile_valid_k == 0u) continue;
        if (kv_base_tok > tile_max_kv) break;
        if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) continue;
)K";
    if (paged)
        s += R"K(        const uint entry = phys_pt[kv_base_tok >> 5];
        const uint paged_sidx = (entry >> 16) & 31u, paged_pg = entry & 0xFFFFu, paged_toff = kv_base_tok & 31u;
)K";
    s += "        if (have_prev_tile) threadgroup_barrier(mem_flags::mem_threadgroup);\n        have_prev_tile = true;\n";
    return s;
}

// No row of the tile is masked (qt0: first query token of the rows the softmax simdgroup owns), and the window spares it.
std::string interior_test(const char* qt0) {
    return F(R"K(const bool mask_free = (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + $ + 1u) ||
                                   (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
            const bool interior = (tile_valid_k == BK) && mask_free &&
                                  (p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max));)K",
             qt0);
}

// Gated half output (one split) or the split's normalized half partial output, for rows r of the tile.
std::string epilogue_store(const char* acc, const char* col) {
    return F(R"K(            if (p.num_splits == 1u) {
                const ulong row_off = ((ulong)qt * HQ + qh) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = $;
                    float v0 = $.thread_elements()[0] * inv_l;
                    float v1 = $.thread_elements()[1] * inv_l;
                    const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                    v0 *= sigmoid(zv.x);
                    v1 *= sigmoid(zv.y);
                    *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_h2(float2(v0, v1));
                }
            } else {
                device half* po_dst = (device half*)Out_or_PartO + (((ulong)qt * HQ + qh) * p.num_splits + split_idx) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = $;
                    const float v0 = $.thread_elements()[0] * inv_l;
                    const float v1 = $.thread_elements()[1] * inv_l;
                    *(device half2*)(po_dst + col) = clamp_h2(float2(v0, v1));
                }
            })K",
             col, acc, acc, col, acc, acc);
}

}  // namespace

// 8 or 24 query rows (8 when the whole batch fits), 4 simdgroups as D quarters, FP32 partial scores (mometal_unified_attn_p1).
std::string attn_p1_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, bool paged) {
    check(D == 256 && Hkv > 0 && Hq % Hkv == 0 && (bits == 16 || bits == 8 || bits == 4), "attn_p1_kv");
    const LoopKv kv{F("kv$", bits), paged};
    std::string args = kernel_args;   // the body takes the kernel's arguments plus the arena
    replace_once(args, "    uint sg [[simdgroup_index_in_threadgroup]]) {\n", "    uint sg [[simdgroup_index_in_threadgroup]]");
    std::string impl_args = args;
    for (const char* attr : {" [[buffer(0)]]", " [[buffer(1)]]", " [[buffer(2)]]", " [[buffer(3)]]", " [[buffer(4)]]", " [[buffer(5)]]",
                             " [[buffer(6)]]", " [[buffer(7)]]", " [[buffer(8)]]", " [[buffer(9)]]", " [[threadgroup_position_in_grid]]",
                             " [[thread_index_in_threadgroup]]", " [[thread_index_in_simdgroup]]", " [[simdgroup_index_in_threadgroup]]"})
        replace_once(impl_args, attr, "");
    std::vector<std::string> o;
    o.push_back(F(R"K(// Attention pass 1 over the $-bit $ KV cache for 8 (Q_batch * GQA <= 8) or 24 Q rows of one KV head and one KV split:
// 4 simdgroups, one per D quarter, FP32 partial scores, 16 KV tokens per step, FP32 output accumulators, mask_mode 0 or 1
// with the window. Grid: (ceil(Q_batch * GQA / 24), Hkv, splits), 128 threads.
template <uint BQ>
inline void $_impl$, threadgroup uint4* sArena) {
)K",
                  bits, paged ? "paged" : "flat", name, impl_args));
    o.push_back(F(R"K(    constexpr uint D = $u, BK = 16u, NTHR = 128u, N_Q8 = BQ / 8u, N_K8 = 2u, D_SUB = 64u, N_D8 = 8u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint GQA = $u, HQ = $u, HKV = $u;
)K",
                  D, Hq / Hkv, Hq, Hkv));
    o.push_back(split_head);
    o.push_back(R"K(    simdgroup_half8x8  Q_reg[N_Q8][N_D8];
    simdgroup_float8x8 O_acc[N_Q8][N_D8];
    {   // Q once, through the arena, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < BQ * (D / 4u); idx += NTHR) {
            const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r;
            half4 qv = half4(0.0h);
            if (q_row < total_q_rows) {
                const float4 qf = *(const device float4*)(Q + ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D + c4);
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
    threadgroup float* sRed0  = (threadgroup float*)(sArena + SKV_U4);
    threadgroup float* sRed1  = sRed0 + (BQ * BK);
    threadgroup float* sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    float row_max[N_Q8], row_sum[N_Q8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) { row_max[qi] = -INFINITY; row_sum[qi] = 0.0f; }
)K");
    o.push_back(loop_setup(paged));
    o.push_back("    bool have_prev_tile = false;\n    for (uint vt = v_start; vt < v_end; ++vt) {\n");
    o.push_back(tile_head(paged));
    o.push_back(F(R"K(        $
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S_part[N_Q8][N_K8];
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
        if (sg == 0u) {
            $
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const uint idx0 = r * BK + c;
                        const uint idx1 = idx0 + 1u;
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
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c    = ki * 8u + fn;
                        const uint idx0 = r * BK + c;
                        const uint idx1 = idx0 + 1u;
                        const bool ok0  = q_ok && (c + 0u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + c + 0u, p, dag_masks);
                        const bool ok1  = q_ok && (c + 1u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + c + 1u, p, dag_masks);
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
        for (uint qi = 0u; qi < N_Q8; ++qi) {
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
        for (uint ki = 0u; ki < N_K8; ++ki) {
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
    }
    if (sg == 0u && fn == 0u) {   // 1/l through sRed0, which is free by now; the LSE of each row
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r = qi * 8u + fm, q_row = q_row_base + r;
            const bool valid_l = (row_sum[qi] > 0.0f && row_max[qi] > -INFINITY);
            sRed0[r] = valid_l ? (1.0f / row_sum[qi]) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows)
                Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] =
                    valid_l ? (row_max[qi] + log2(row_sum[qi])) : -INFINITY;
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
}
)K",
                  kv.load('k'), kv.load('v'), interior_test("qt_min"), epilogue_store("O_acc[qi][di]", "sg * D_SUB + di * 8u + fn")));
    o.push_back(F(R"K(kernel void $$
    threadgroup uint4 sArena[1004];
    if (p.Q_batch * $u <= 8u) $_impl<8u>(Q, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE, p, dag_masks, tgid, tid, lane, sg, sArena);
    else $_impl<24u>(Q, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE, p, dag_masks, tgid, tid, lane, sg, sArena);
})K",
                  name, kernel_args, Hq / Hkv, name, name));
    return join(o, "");
}

// 24 query rows, 6 simdgroups as 3 Q groups x 2 D halves (mometal_unified_attn_p1_2d).
std::string attn_2d_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, bool paged) {
    check(D == 256 && Hkv > 0 && Hq % Hkv == 0 && (bits == 16 || bits == 8 || bits == 4), "attn_2d_kv");
    const LoopKv kv{F("kv$", bits), paged};
    std::vector<std::string> o;
    o.push_back(F(R"K(// Attention pass 1 over the $-bit $ KV cache for 24 Q rows (token x query head) of one KV head and one KV split:
// 6 simdgroups as 3 Q groups x 2 D halves, 16 KV tokens per step, FP32 output accumulators, mask_mode 0 or 1 with the window.
// Grid: (ceil(Q_batch * GQA / 24), Hkv, splits), 192 threads.
kernel void $)K",
                  bits, paged ? "paged" : "flat", name) +
                kernel_args);
    o.push_back(F(R"K(    constexpr uint D = $u, BQ = 24u, BK = 16u, NTHR = 192u, N_K8 = 2u, D_SUB = 128u, N_D8 = 16u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint GQA = $u, HQ = $u, HKV = $u;
    threadgroup uint4 sArena[690];
)K",
                  D, Hq / Hkv, Hq, Hkv));
    o.push_back(split_head);
    o.push_back(R"K(    const uint sg_q = sg >> 1, sg_d = sg & 1u;
    simdgroup_half8x8  Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {   // Q once, through the arena, in batches of up to 16 rows, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        #pragma clang loop unroll(full)
        for (uint r0 = 0u; r0 < BQ; r0 += 16u) {
            const uint n_r = min(16u, BQ - r0);
            for (uint idx = tid; idx < n_r * (D / 4u); idx += NTHR) {
                const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r0 + r;
                half4 qv = half4(0.0h);
                if (q_row < total_q_rows) {
                    const float4 qf = *(const device float4*)(Q + ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D + c4);
                    qv = half4(qf * v_scale_log2);
                }
                *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint row_in_bq = sg_q * 8u;
            if (row_in_bq >= r0 && row_in_bq < r0 + n_r) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di)
                    simdgroup_load(Q_reg[di], sQ_init + (row_in_bq - r0) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE);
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
    float row_max = -INFINITY, row_sum = 0.0f;
)K");
    o.push_back(loop_setup(paged));
    o.push_back("    bool have_prev_tile = false;\n    for (uint vt = v_start; vt < v_end; ++vt) {\n");
    o.push_back(tile_head(paged));
    o.push_back(F(R"K(        if (tid < 128u) $
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S_part[N_K8];
        if (qg_active) {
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
        if (sg_d == 0u && qg_active) {
            const uint r = sg_q * 8u + fm;
            $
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
                float sc0[N_K8], sc1[N_K8];
                float rmax = -INFINITY;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c    = ki * 8u + fn;
                    const uint idx0 = r * BK + c;
                    const bool ok0  = q_ok && (c + 0u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + c + 0u, p, dag_masks);
                    const bool ok1  = q_ok && (c + 1u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + c + 1u, p, dag_masks);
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
        if (qg_active) {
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
    }
    if (sg_d == 0u && fn == 0u && qg_active) {   // 1/l through sRed, which is free by now; the LSE of each row
        const uint r = sg_q * 8u + fm, q_row = q_row_base + r;
        const bool valid_l = (row_sum > 0.0f && row_max > -INFINITY);
        sRed[r] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && q_row < total_q_rows)
            Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] =
                valid_l ? (row_max + log2(row_sum)) : -INFINITY;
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
                  kv.load('k'), kv.load('v'), interior_test("qg_qt_min"), epilogue_store("O_acc[di]", "sg_d * D_SUB + di * 8u + fn")));
    return join(o, "");
}

// 8 query rows, 4 simdgroups (one per D quarter), the softmax in simdgroup 0 (mometal_unified_attn_p1_m1_reg), flat cache.
std::string attn_m1_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    check(D == 256 && Hkv > 0 && Hq % Hkv == 0 && (bits == 16 || bits == 8 || bits == 4), "attn_m1_kv");
    const LoopKv kv{F("kv$", bits), false};
    std::vector<std::string> o;
    o.push_back(F(R"K(// Attention pass 1 over the $-bit flat KV cache for 8 Q rows (token x query head) of one KV head and one KV split:
// 4 simdgroups, one per D quarter, 16 KV tokens per step, FP32 output accumulators, mask_mode 0 or 1 with the window; the
// softmax raises its reference maximum only when a tile exceeds it by more than 4.
// Grid: (ceil(Q_batch * GQA / 8), Hkv, splits), 128 threads.
kernel void $)K",
                  bits, name) +
                kernel_args);
    o.push_back(F(R"K(    constexpr uint D = $u, BQ = 8u, BK = 16u, NTHR = 128u, N_K8 = 2u, D_SUB = 64u, N_D8 = 8u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint GQA = $u, HQ = $u, HKV = $u;
    threadgroup uint4 sArena[598];
)K",
                  D, Hq / Hkv, Hq, Hkv));
    o.push_back(split_head);
    o.push_back(R"K(    simdgroup_half8x8  Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {   // Q once, through the arena, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < BQ * (D / 4u); idx += NTHR) {
            const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u, q_row = q_row_base + r;
            half4 qv = half4(0.0h);
            if (q_row < total_q_rows) {
                const float4 qf = *(const device float4*)(Q + ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D + c4);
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
    float m_ref = -INFINITY, row_sum = 0.0f;
)K");
    o.push_back(loop_setup(false));
    o.push_back("    bool have_prev_tile = false;\n    for (uint vt = v_start; vt < v_end; ++vt) {\n");
    o.push_back(tile_head(false));
    o.push_back(F(R"K(        $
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
        if (sg > 0u) {
            threadgroup half* my_red = sRed0 + (sg - 1u) * (BQ * BK);
            *(threadgroup half2*)(my_red + fm * BK + 0u + fn) = half2(S0.thread_elements()[0], S0.thread_elements()[1]);
            *(threadgroup half2*)(my_red + fm * BK + 8u + fn) = half2(S1.thread_elements()[0], S1.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        $
        if (sg == 0u) {
            $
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
                const bool ok00 = q_ok && (fn + 0u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + fn + 0u, p, dag_masks);
                const bool ok01 = q_ok && (fn + 1u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + fn + 1u, p, dag_masks);
                const bool ok10 = q_ok && (8u + fn + 0u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + 8u + fn + 0u, p, dag_masks);
                const bool ok11 = q_ok && (8u + fn + 1u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + 8u + fn + 1u, p, dag_masks);
                const float sc00 = ok00 ? raw00 : -INFINITY;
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
        if (simd_any(al != 1.0f)) {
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
    }
    threadgroup float* sInvL = (threadgroup float*)sRed0;   // free by now; does not overlap sAlpha
    if (sg == 0u && fn == 0u) {
        const uint q_row = q_row_base + fm;
        const bool valid_l = (row_sum > 0.0f && m_ref > -INFINITY);
        sInvL[fm] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && q_row < total_q_rows)
            Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] =
                valid_l ? (m_ref + log2(row_sum)) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint q_row = q_row_base + fm;
        if (q_row < total_q_rows) {
            const uint qt = q_row / GQA, qh = kv_h * GQA + (q_row % GQA);
            const float inv_l = sInvL[fm];
$
        }
    }
})K",
                  kv.load('k'), kv.load('v'), interior_test("qt_min"), epilogue_store("O_acc[di]", "sg * D_SUB + di * 8u + fn")));
    return join(o, "");
}

// 48 query rows, 12 simdgroups as 3 Q groups x 4 D quarters, FP16 P @ V flushed into FP32 every 512 tokens
// (mometal_unified_attn_p1_2d_bq48 without its paged interior fast path), flat cache.
std::string attn_bq48_flat_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    check(D == 256 && Hkv > 0 && Hq % Hkv == 0 && (bits == 16 || bits == 8 || bits == 4), "attn_bq48_flat_kv");
    const LoopKv kv{F("kv$", bits), false};
    const std::string flush = R"K(        if (sg_d == 0u && fn == 0u && qg_active) {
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
@ZERO@
                }
            }
        }
)K";
    std::string flush_chunk = flush, flush_last = flush;
    replace_once(flush_chunk, "@ZERO@\n", "                    O_h[qi][di] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);\n");
    replace_once(flush_last, "@ZERO@\n", "");
    std::vector<std::string> o;
    o.push_back(F(R"K(// Attention pass 1 over the $-bit flat KV cache for 48 Q rows (token x query head) of one KV head and one KV split:
// 12 simdgroups as 3 Q groups x 4 D quarters, 16 KV tokens per step, FP16 P @ V flushed into FP32 every 512 tokens,
// mask_mode 0 or 1 with the window. Grid: (ceil(Q_batch * GQA / 48), Hkv, splits), 384 threads.
kernel void $)K",
                  bits, name) +
                kernel_args);
    o.push_back(F(R"K(    constexpr uint D = $u, BQ = 48u, BK = 16u, NTHR = 384u, N_Q8 = 2u, N_K8 = 2u, KV_STRIDE = D, P_STRIDE = 16u;
    constexpr uint D_SUB = D / 4u, N_D8 = D_SUB / 8u, GQA = $u, HQ = $u, HKV = $u;
    threadgroup uint4 sArena[(BK * KV_STRIDE * 2u + 3u * BQ * BK * 2u + BQ * P_STRIDE * 2u + BQ * 4u) / 16u];
)K",
                  D, Hq / Hkv, Hq, Hkv));
    o.push_back(split_head);
    o.push_back(R"K(    // Simdgroups 0..8 take D quarters 1..3; simdgroups 9..11 take quarter 0 and run the softmax.
    const uint sg_d = (sg < 9u) ? (1u + (sg % 3u)) : 0u;
    const uint sg_q = (sg < 9u) ? (sg / 3u) : (sg - 9u);
    const uint qg_row_base = q_row_base + sg_q * 16u;
    const bool qg_active = (qg_row_base < total_q_rows);
    const uint qg_qt_min = qg_active ? (qg_row_base / GQA) : 0u;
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
                        const float4 qf = *(const device float4*)(Q + ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D + c4);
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
)K");
    o.push_back(loop_setup(false));
    o.push_back("    bool have_prev_tile = false;\n    for (uint vt = v_start; vt < v_end; ++vt) {\n");
    o.push_back(tile_head(false));
    o.push_back(F(R"K(        if (tid < 128u) $
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 S_part[N_Q8][N_K8];
        if (qg_active) {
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
        } else if (sg_d == 0u && qg_active) {
            $
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const uint r = sg_q * 16u + qi * 8u + fm;
                const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
                const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
                if (interior) {
                    const float sc00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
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
                } else {
                    const uint q_row = q_row_base + r;
                    const bool q_ok  = (q_row < total_q_rows);
                    const uint qt    = q_ok ? (q_row / GQA) : 0u;
                    const bool ok00 = q_ok && (fn + 0u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + fn + 0u, p, dag_masks);
                    const bool ok01 = q_ok && (fn + 1u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + fn + 1u, p, dag_masks);
                    const bool ok10 = q_ok && (8u + fn + 0u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + 8u + fn + 0u, p, dag_masks);
                    const bool ok11 = q_ok && (8u + fn + 1u < tile_valid_k) && kva_mask_ok(qt, kv_base_tok + 8u + fn + 1u, p, dag_masks);
                    const float raw00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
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
        if (qg_active) {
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
    }
    if (tiles_in_chunk > 0u) {   // what remains in O_h into O_f
$    }
    if (sg_d == 0u && fn == 0u && qg_active) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r = sg_q * 16u + qi * 8u + fm, q_row = q_row_base + r;
            const bool valid_l = (row_sum[qi] > 0.0f && m_ref[qi] > -INFINITY);
            sInvL[r] = valid_l ? (1.0f / row_sum[qi]) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows)
                Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] =
                    valid_l ? (m_ref[qi] + log2(row_sum[qi])) : -INFINITY;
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
                  kv.load('k'), kv.load('v'), interior_test("qg_qt_min"), flush_chunk, flush_last,
                  epilogue_store("O_f[qi][di]", "sg_d * D_SUB + di * 8u + fn")));
    return join(o, "");
}

// ------------------------------------------------------------------------------------------------ library
std::string attn_kv_name(int role, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    static const char* tag[AK_COUNT] = {"kv_prep_seq", "kv_prep_mrope", "kv_prep_tree", "kv_prep_wide", "kv_prep_flat_seq",
                                        "kv_prep_flat_mrope", "kv_prep_flat_tree", "prefill_hier", "attn_bq48", "attn_bq8",
                                        "attn_bq16", "attn_bq24", "attn_2d", "attn_p1", "flat_m1", "flat_2d", "flat_bq48", "flat_p1"};
    if (role <= AK_KV_PREP_FLAT_TREE) return F("g_kv$_$_kv$_d$", bits, tag[role], Hkv, D);
    return F("g_kv$_$_q$_kv$_d$", bits, tag[role], Hq, Hkv, D);
}

bool attn_kv_supported(uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t rotary_dim, std::string* why_not) {
    const char* bad = nullptr;
    if (bits != 16 && bits != 8 && bits != 4) bad = "KV bits must be 16, 8, or 4";
    else if (D != 256) bad = "head_dim must be 256";
    else if (Hq == 0 || Hkv == 0 || Hq % Hkv != 0) bad = "query heads must be a nonzero multiple of KV heads";
    else if (rotary_dim % 64 != 0 || rotary_dim > D) bad = "rotary_dim must be a multiple of 64 and at most head_dim";
    if (bad != nullptr && why_not != nullptr) *why_not = bad;
    return bad == nullptr;
}

Library attn_kv_library(uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t rotary_dim, uint32_t roles, std::string* why_not) {
    if (!attn_kv_supported(bits, Hq, Hkv, D, rotary_dim, why_not)) return {};
    Library out;
    std::vector<std::string> parts = {prelude(), tiled_helpers(), attn_rest_helpers(), attn_kv_helpers(bits)};
    auto add = [&](int role, auto make) {
        if ((roles & (1u << role)) == 0u) return;
        const std::string name = attn_kv_name(role, bits, Hq, Hkv, D);
        parts.push_back(make(name));
        out.kernels.push_back(name);
    };
    add(AK_KV_PREP_SEQ, [&](const std::string& n) { return kv_prep_kv(n, bits, Hkv, D, true, 0); });
    add(AK_KV_PREP_MROPE, [&](const std::string& n) { return kv_prep_kv(n, bits, Hkv, D, true, 1); });
    add(AK_KV_PREP_TREE, [&](const std::string& n) { return kv_prep_kv(n, bits, Hkv, D, true, 2); });
    add(AK_KV_PREP_WIDE, [&](const std::string& n) { return kv_prep_kv(n, bits, Hkv, D, true, 3); });
    add(AK_KV_PREP_FLAT_SEQ, [&](const std::string& n) { return kv_prep_kv(n, bits, Hkv, D, false, 0); });
    add(AK_KV_PREP_FLAT_MROPE, [&](const std::string& n) { return kv_prep_kv(n, bits, Hkv, D, false, 1); });
    add(AK_KV_PREP_FLAT_TREE, [&](const std::string& n) { return kv_prep_kv(n, bits, Hkv, D, false, 2); });
    add(AK_PREFILL_HIER, [&](const std::string& n) { return hier_kv(n, bits, Hq, Hkv, D); });
    add(AK_BQ48, [&](const std::string& n) { return bq48_kv(n, bits, Hq, Hkv, D); });
    add(AK_RQ8, [&](const std::string& n) { return rq_kv(n, bits, Hq, Hkv, D, 1); });
    add(AK_RQ16, [&](const std::string& n) { return rq_kv(n, bits, Hq, Hkv, D, 2); });
    add(AK_RQ24, [&](const std::string& n) { return rq_kv(n, bits, Hq, Hkv, D, 3); });
    add(AK_2D, [&](const std::string& n) { return attn_2d_kv(n, bits, Hq, Hkv, D, true); });
    add(AK_P1, [&](const std::string& n) { return attn_p1_kv(n, bits, Hq, Hkv, D, true); });
    add(AK_FLAT_M1, [&](const std::string& n) { return attn_m1_kv(n, bits, Hq, Hkv, D); });
    add(AK_FLAT_2D, [&](const std::string& n) { return attn_2d_kv(n, bits, Hq, Hkv, D, false); });
    add(AK_FLAT_BQ48, [&](const std::string& n) { return attn_bq48_flat_kv(n, bits, Hq, Hkv, D); });
    add(AK_FLAT_P1, [&](const std::string& n) { return attn_p1_kv(n, bits, Hq, Hkv, D, false); });
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
