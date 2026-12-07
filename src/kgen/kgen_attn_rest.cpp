// Attention kernel templates for prefill chunks and 2..7-row verify passes. See kgen_attn_rest.hpp.
#include "kgen_attn_rest.hpp"
#include "kgen_util.hpp"

namespace kgen {
using namespace kgen::util;

std::string attn_rest_helpers() {
    return R"K(struct FullAttnParams { uint M; uint Hq; uint Hkv; uint D; uint rotary_dim; uint pos; uint kv_len; float rope_theta; float eps;
                        float scale; uint num_splits; int rope_offset; uint win_sink; uint win_recent; };
struct UnifiedAttnParams { uint Q_batch; uint kv_len; uint q_start_pos; uint num_splits; float scale_log2; uint window_size;
                           uint sink_tokens; uint ring_capacity; uint mask_mode; uint mask_base_pos; uint min_q_pos; uint max_q_pos;
                           uint use_page_table; uint num_active_pages; uint page_table_stride; uint num_q_heads; uint num_kv_heads;
                           uint head_dim; uint flags; uint pad0; };
struct KvSlabTableRO { const device uchar* k_slab[32]; const device uchar* v_slab[32]; const device half2* ks_slab[32];
                       const device half2* vs_slab[32]; };
// NeoX RoPE on v[0..7] (32 lanes x 8 = 256 dims) when rotary_dim is a multiple of 64.
inline void ar_rope_regs(thread float (&v)[8], uint rotary_dim, float rope_theta, int pos_val, uint lane) {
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
// Tree or causal visibility of KV position kp for query token qt (mask_mode 1 or 0, no window).
inline bool ar_mask_ok(uint qt, uint kp, constant UnifiedAttnParams& p, const device uint* dag_masks) {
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
// 8-bit KV row = 256 bytes plus 4 half2 (scale, min), one per 64-element group.
// 16 values of one row into registers: g = 64-element group, b = 16-element block within it.
inline void ar_unpack_kv8(const device uchar* slab, const device half2* slab_sb, ulong row, uint g, uint b, thread half2 (&out)[8]) {
    const half2 sb = slab_sb[row * 4ul + g];
    const half2 hs = half2(sb.x), hb = half2(sb.y);
    const uint4 u = *(const device uint4*)(slab + row * 256ul + g * 64u + b * 16u);
    const uchar4 c0 = as_type<uchar4>(u.x), c1 = as_type<uchar4>(u.y), c2 = as_type<uchar4>(u.z), c3 = as_type<uchar4>(u.w);
    out[0] = fma(half2(c0.x, c0.y), hs, hb); out[1] = fma(half2(c0.z, c0.w), hs, hb);
    out[2] = fma(half2(c1.x, c1.y), hs, hb); out[3] = fma(half2(c1.z, c1.w), hs, hb);
    out[4] = fma(half2(c2.x, c2.y), hs, hb); out[5] = fma(half2(c2.z, c2.w), hs, hb);
    out[6] = fma(half2(c3.x, c3.y), hs, hb); out[7] = fma(half2(c3.z, c3.w), hs, hb);
}
// 32 values of KV row kr (< tile_k, else zeros) of a 32-token page into sKV[kr][ch * 32 ..]; 256 threads fill 32 rows.
__attribute__((always_inline)) inline void ar_hier_ld_kv8(threadgroup half (&sKV)[32][264], const device uchar* slab_kv,
    const device half2* slab_sb, uint pg_in_slab, uint tile_k, uint kr, uint ch, uint Hkv, uint hkv) {
    threadgroup half4* dst = (threadgroup half4*)(&sKV[kr][ch * 32u]);
    if (kr < tile_k) {
        ulong row = ((ulong)pg_in_slab * Hkv + hkv) * 32ul + kr;
        half2 s = slab_sb[row * 4ul + (ch >> 1)];
        half4 hs = half4(s.x), hb = half4(s.y);
        const device uint4* qp = (const device uint4*)(slab_kv + row * 256ul + ch * 32u);
        uint4 u0 = qp[0], u1 = qp[1];
        dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
        dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
        dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
        dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
        dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
        dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
        dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
        dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; i++) dst[i] = half4(0.0h);
    }
}
// A 16-token tile (rows >= tile_valid_k zeroed) into sKV rows of 256 halves; 128 threads, 32 values each.
inline void ar_ld_kv8_tile(const device uchar* slab_data, const device half2* slab_sb, threadgroup half* sKV, uint pg_in_slab,
    uint tok_in_pg_base, uint tile_valid_k, uint kv_h, uint tid, uint Hkv) {
    const ulong row_base = ((ulong)pg_in_slab * Hkv + kv_h) * 32ul + tok_in_pg_base;
    const uint kr = tid >> 3, sub32 = tid & 7u, grp64 = sub32 >> 1;
    if (kr < tile_valid_k) {
        const ulong row = row_base + kr;
        const half2 sb = slab_sb[row * 4ul + grp64];
        const half4 hs = half4(sb.x), hb = half4(sb.y);
        const device uint4* qp = (const device uint4*)(slab_data + row * 256ul + sub32 * 32u);
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * 256u + sub32 * 32u);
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
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * 256u + sub32 * 32u);
        dst_u4[0] = uint4(0u);
        dst_u4[1] = uint4(0u);
        dst_u4[2] = uint4(0u);
        dst_u4[3] = uint4(0u);
    }
}
// A full 16-token tile into sKV rows of 256 halves; 256 threads, 16 values each.
inline void ar_ld_kv8_tile_256t(const device uchar* slab_data, const device half2* slab_sb, threadgroup half* sKV, ulong row_base, uint tid) {
    const uint kr = tid >> 4, sub16 = tid & 15u, grp64 = sub16 >> 2;
    const ulong row = row_base + kr;
    const half2 sb = slab_sb[row * 4ul + grp64];
    const half4 hs = half4(sb.x), hb = half4(sb.y);
    const uint4 u = *(const device uint4*)(slab_data + row * 256ul + sub16 * 16u);
    threadgroup half4* dst = (threadgroup half4*)(sKV + kr * 256u + sub16 * 16u);
    dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
    dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
    dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
    dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
}
)K";
}

// ------------------------------------------------------------------------------------------------ Q prep (hierarchical)
std::string fa_q_prep_hier(const std::string& name, uint32_t Hq, uint32_t D, uint32_t rotary_dim) {
    check(D == 256 && Hq > 0 && rotary_dim % 64 == 0 && rotary_dim <= D, "fa_q_prep_hier");
    return F(R"K(kernel void $(const device float* q_proj [[buffer(0)]], const device ushort* q_norm [[buffer(1)]],
    device half* q_out [[buffer(2)]], device float* gate_out [[buffer(3)]], constant FullAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = $u, HQ = $u, NV = D / 32u;
    const uint h = tgid.x, t = tgid.y;
    const uint M_pad = (p.M + 63u) & ~63u;
    if (h >= HQ || t >= M_pad) return;
    device half* qhdst = q_out + ((ulong)h * M_pad + t) * D;
    if (t >= p.M) {
        for (uint i = 0u; i < NV; i++) qhdst[i * 32u + lane] = 0.0h;
        return;
    }
    const device float* src = q_proj + ((ulong)t * HQ + h) * (2u * D);
    device float* gdst = gate_out + ((ulong)t * HQ + h) * D;
    float v[8];
    float sq = 0.0f;
    for (uint i = 0u; i < NV; i++) {
        const uint idx = i * 32u + lane;
        const float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[D + idx];
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    for (uint i = 0u; i < NV; i++) v[i] = v[i] * inv_rms * bf16f(q_norm[i * 32u + lane]);
    ar_rope_regs(v, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset, lane);
    const float scale_log2 = p.scale * 1.4426950408889634f;
    for (uint i = 0u; i < NV; i++) qhdst[i * 32u + lane] = clamp_h(v[i] * scale_log2);
})K",
             name, D, Hq);
}

// ------------------------------------------------------------------------------------------------ hierarchical prefill
std::string fa_prefill_hier(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    check(D == 256 && Hkv > 0 && Hq % Hkv == 0, "fa_prefill_hier");
    const uint32_t gqa = Hq / Hkv;
    const bool pair = (gqa % 2 == 0);   // a threadgroup covers 2 Q heads x 32 rows, else 1 head x 64 rows
    // FP16 online-softmax step over one 8x32 score block of a simdgroup; masked tiles test each column against lim.
    auto softmax = [](bool masked) {
        std::string ok, pv;
        for (int i = 0; i < 8; ++i) {
            const int col = (i / 2) * 8 + (i % 2);
            pv += F("                float p$ = ($finite_m) ? exp2(v$ - mn) : 0.0f;\n", i, masked ? F("ok$ && ", i) : "", i);
            if (masked) ok += F("                bool ok$ = ($u + fn < lim);\n", i, col);
        }
        std::string head = masked ? std::string(R"K(                uint gt = t0 + my_rt;
                bool tok_ok = (gt < p.M);
                uint lim = tok_ok ? min(tile_k, (p.pos + gt >= kb) ? (p.pos + gt - kb + 1u) : 0u) : 0u;
)K") + ok + R"K(                if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
                if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
                if (!ok4) v4 = -INFINITY; if (!ok5) v5 = -INFINITY;
                if (!ok6) v6 = -INFINITY; if (!ok7) v7 = -INFINITY;
)K"
                                  : std::string();
        return head + R"K(                float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
)K" + pv +
               R"K(                float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
                *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
                *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
                if (fn == 0u) sA[my_r] = al;)K";
    };
    std::string rescale;
    for (int j = 0; j < 4; ++j)
        for (int e = 0; e < 2; ++e)
            rescale += F("                    O$[j].thread_elements()[$] = (a$ == 0.0f) ? 0.0h : clamp_h(float(O$[j].thread_elements()[$]) * a$);\n",
                         j, e, j, j, e, j);
    const std::string head = F(R"K(// Flushes one 8-row block of a simdgroup's FP16 chunk output into the FP32 running output (or, after the last chunk,
// into the gated half output).
__attribute__((always_inline)) inline void $_flush(const thread simdgroup_half8x8 (&Oq)[8], uint r_idx, uint gt, uint h, uint dq, uint fn,
    bool first_chunk, bool is_last_chunk, constant FullAttnParams& p, const device float* gate, device half* out, device float* o_f32,
    threadgroup const float (&sLg)[64], threadgroup const float (&sAg)[64], threadgroup const float (&sAc)[64]) {
    if (gt >= p.M) return;
    ulong q_off = ((ulong)gt * $u + h) * $ul;
    device float* og = o_f32 + q_off;
    float ag = sAg[r_idx];
    float ac = sAc[r_idx];
    if (is_last_chunk) {
        float inv_l = (sLg[r_idx] > 0.0f) ? (1.0f / sLg[r_idx]) : 0.0f;
        const device float* gp = gate + q_off;
        device half* op = out + q_off;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            uint c = dq * 64u + 8u * j + fn;
            float2 cv = float2(float(Oq[j].thread_elements()[0]), float(Oq[j].thread_elements()[1]));
            float2 scaled_cv = (ac == 0.0f) ? float2(0.0f) : (cv * ac);
            float2 vv = first_chunk
                ? scaled_cv
                : ((ag == 0.0f) ? scaled_cv : fma(*(const device float2*)(og + c), float2(ag), scaled_cv));
            float2 gv = *(const device float2*)(gp + c);
            *(device half2*)(op + c) = half2(clamp_h((vv.x * inv_l) * sigmoid(gv.x)),
                                             clamp_h((vv.y * inv_l) * sigmoid(gv.y)));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            uint c = dq * 64u + 8u * j + fn;
            float2 cv = float2(float(Oq[j].thread_elements()[0]), float(Oq[j].thread_elements()[1]));
            float2 scaled_cv = (ac == 0.0f) ? float2(0.0f) : (cv * ac);
            device float2* ogp = (device float2*)(og + c);
            *ogp = first_chunk
                ? scaled_cv
                : ((ag == 0.0f) ? scaled_cv : fma(*ogp, float2(ag), scaled_cv));
        }
    }
}
// Two-level FlashAttention-2 prefill over the 8-bit paged KV cache: 64 Q rows (token x head) per threadgroup, 32-token KV
// tiles, FP16 output accumulators flushed into FP32 every 512 tokens. Grid: (gqa, Hkv * M_pad / 64), 256 threads.
kernel void $(const device half* q_h [[buffer(0)]], const device float* gate [[buffer(1)]], device half* out [[buffer(2)]],
    device float* o_f32 [[buffer(3)]], constant FullAttnParams& p [[buffer(4)]], constant KvSlabTableRO& slabs [[buffer(9)]],
    const device uint* phys_page_table [[buffer(10)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half  sKV[32][264], sP[64][36];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    constexpr uint BQ = 64u, BK = 32u, STR = 264u, CHUNK_K = 512u, D = $u, HKV = $u, GQA = $u;
    constexpr bool use_gqa2 = $;
    uint n_qt64 = (p.M + BQ - 1u) / BQ;
    uint M_pad = n_qt64 * BQ;
    uint qt64 = tgid.y % n_qt64, hkv = tgid.y / n_qt64;
)K",
                               name, Hq, D, name, D, Hkv, gqa, pair ? "true" : "false");
    const std::string mid = pair ? std::string(R"K(    uint pair_idx = tgid.x >> 1;
    uint sub_q    = tgid.x & 1u;
    uint h0 = hkv * GQA + pair_idx * 2u;
    uint t0 = qt64 * 64u + sub_q * 32u;
)K")
                                 : std::string(R"K(    uint h0 = hkv * GQA + tgid.x;
    uint t0 = qt64 * 64u;
)K");
    const std::string body = F(R"K(    if (tgid.x >= GQA || hkv >= HKV || t0 >= p.M) return;
    uint qh = sg >> 2, dq = sg & 3u;
    uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    if (tid < 64u) { sMg[tid] = -INFINITY; sLg[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint my_h  = use_gqa2 ? (h0 + qh) : h0;
    uint my_qt = use_gqa2 ? (dq * 8u) : (sg * 8u);
    uint my_r  = sg * 8u + fm;
    uint my_rt = my_qt + fm;
    const device half* qp_qk = q_h + ((ulong)my_h * M_pad + t0 + my_qt) * D;
    const uint Q_SPAN = use_gqa2 ? 32u : 64u;
    uint max_kv = p.pos + min(t0 + Q_SPAN, p.M);
    uint kr = tid >> 3, ch = tid & 7u;
    bool first_chunk = true;
    for (uint kb_c = 0; kb_c < max_kv; kb_c += CHUNK_K) {
        uint kb_c_end = min(max_kv, kb_c + CHUNK_K);
        simdgroup_half8x8 O0[8], O1[8], O2[8], O3[8];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            O0[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O1[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O2[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O3[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
        }
        float m_r = -INFINITY, l_r = 0.0f;
        for (uint kb = kb_c; kb < kb_c_end; kb += BK) {
            uint tile_k = min(BK, kb_c_end - kb);
            uint pt_entry = phys_page_table[kb >> 5];
            uint sidx = (pt_entry >> 16) & 31u;
            uint pg_s = pt_entry & 0xFFFFu;
            ar_hier_ld_kv8(sKV, slabs.k_slab[sidx], slabs.ks_slab[sidx], pg_s, tile_k, kr, ch, HKV, hkv);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float,8,8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < D; kk += 8u) {
                simdgroup_half8x8 qa, k0, k1, k2, k3;
                simdgroup_load(qa, qp_qk + kk, D);
                simdgroup_load(k0, &sKV[0][kk],  STR, ulong2(0,0), true);
                simdgroup_load(k1, &sKV[8][kk],  STR, ulong2(0,0), true);
                simdgroup_load(k2, &sKV[16][kk], STR, ulong2(0,0), true);
                simdgroup_load(k3, &sKV[24][kk], STR, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s0, qa, k0, s0);
                simdgroup_multiply_accumulate(s1, qa, k1, s1);
                simdgroup_multiply_accumulate(s2, qa, k2, s2);
                simdgroup_multiply_accumulate(s3, qa, k3, s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ar_hier_ld_kv8(sKV, slabs.v_slab[sidx], slabs.vs_slab[sidx], pg_s, tile_k, kr, ch, HKV, hkv);
            bool interior = (kb + BK <= p.pos + t0);
            float v0 = s0.thread_elements()[0];
            float v1 = s0.thread_elements()[1];
            float v2 = s1.thread_elements()[0];
            float v3 = s1.thread_elements()[1];
            float v4 = s2.thread_elements()[0];
            float v5 = s2.thread_elements()[1];
            float v6 = s3.thread_elements()[0];
            float v7 = s3.thread_elements()[1];
            if (interior) {
$
            } else {
$
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint rb = qh * 32u;
            float a0 = sA[rb+0u+fm], a1 = sA[rb+8u+fm], a2 = sA[rb+16u+fm], a3 = sA[rb+24u+fm];
            if (simd_any((a0 != 1.0f) || (a1 != 1.0f) || (a2 != 1.0f) || (a3 != 1.0f))) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
$                }
            }
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 p0, p1, p2, p3;
                simdgroup_load(p0, &sP[rb + 0u][kk],  36);
                simdgroup_load(p1, &sP[rb + 8u][kk],  36);
                simdgroup_load(p2, &sP[rb + 16u][kk], 36);
                simdgroup_load(p3, &sP[rb + 24u][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    simdgroup_half8x8 vm; simdgroup_load(vm, &sKV[kk][dq * 64u + 8u * j], STR);
                    simdgroup_multiply_accumulate(O0[j], p0, vm, O0[j]);
                    simdgroup_multiply_accumulate(O1[j], p1, vm, O1[j]);
                    simdgroup_multiply_accumulate(O2[j], p2, vm, O2[j]);
                    simdgroup_multiply_accumulate(O3[j], p3, vm, O3[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (fn == 0u) {
            float mg = sMg[my_r], lg = sLg[my_r], mn = max(mg, m_r);
            float ag = (mg == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(mg - mn);
            float ac = (m_r == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m_r - mn);
            sMg[my_r] = mn;
            sLg[my_r] = fma(lg, ag, l_r * ac);
            sAg[my_r] = ag;
            sAc[my_r] = ac;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool is_last_chunk = (kb_c_end >= max_kv);
        uint rb = qh * 32u;
        uint hh = use_gqa2 ? (h0 + qh) : h0;
        uint tb = use_gqa2 ? t0 : (t0 + rb);
        $_flush(O0, rb +  0u + fm, tb +  0u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        $_flush(O1, rb +  8u + fm, tb +  8u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        $_flush(O2, rb + 16u + fm, tb + 16u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        $_flush(O3, rb + 24u + fm, tb + 24u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        first_chunk = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
})K",
                               softmax(false), softmax(true), rescale, name, name, name, name);
    return head + mid + body;
}

// ------------------------------------------------------------------------------------------------ 48-row attention pass
std::string fa_attn_bq48(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    check(D == 256 && Hkv > 0 && Hq % Hkv == 0, "fa_attn_bq48");
    const uint32_t gqa = Hq / Hkv;
    // One 16-token tile: K is in sKV. QK^T over 3 Q groups x 4 D quarters, partial sums of quarters 1..3 into sRed.
    const std::string scores = R"K(                simdgroup_half8x8 S_part[N_Q8][N_K8];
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
                            *(threadgroup half2*)(my_red + r * BK + 0u + fn) =
                                half2(S_part[qi][0].thread_elements()[0], S_part[qi][0].thread_elements()[1]);
                            *(threadgroup half2*)(my_red + r * BK + 8u + fn) =
                                half2(S_part[qi][1].thread_elements()[0], S_part[qi][1].thread_elements()[1]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
)K";
    const std::string red_loads = R"K(                            const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                            const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                            const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                            const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                            const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                            const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
)K";
    // Online softmax for tiles no row masks (simdgroups 9..11).
    const std::string soft_interior = R"K(                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < N_Q8; ++qi) {
                            const uint r = sg_q * 16u + qi * 8u + fm;
                            const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
)K" + red_loads + R"K(                            const float sc00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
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
)K";
    std::string oks;
    for (int c = 0; c < 4; ++c)
        oks += F("                            const bool ok$$ = q_ok && ($u + fn + $u < tile_valid_k) && ar_mask_ok(qt, kv_base_tok + $u + fn + $u, p, dag_masks);\n",
                 c / 2, c % 2, (c / 2) * 8, c % 2, (c / 2) * 8, c % 2);
    const std::string soft_masked = R"K(                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < N_Q8; ++qi) {
                            const uint r     = sg_q * 16u + qi * 8u + fm;
                            const uint q_row = q_row_base + r;
                            const bool q_ok  = (q_row < total_q_rows);
                            const uint qt    = q_ok ? (q_row / GQA) : 0u;
                            const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
)K" + red_loads + oks + R"K(                            const float raw00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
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
)K";
    // FP16 O_h rescale by alpha (zeroed when alpha == 0), P @ V, and the FP32 flush every CHUNK_TILES tiles.
    const std::string flush_body = R"K(                    if (sg_d == 0u && fn == 0u && qg_active) {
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
                                $
                            }
                        }
                    }
)K";
    const std::string pv = R"K(                if (qg_active) {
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
)K" + F(flush_body.c_str(), "O_h[qi][di] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);") +
                            R"K(                    tiles_in_chunk = 0u;
                }
)K";
    std::vector<std::string> o;
    o.push_back(F(R"K(// Attention pass 1 over the 8-bit paged KV cache for 48 Q rows (token x query head) of one KV head and one KV split: 12
// simdgroups as 3 Q groups x 4 D quarters, 16 KV tokens per step, FP16 P @ V flushed into FP32 every 512 tokens.
// Grid: (ceil(Q_batch * GQA / 48), Hkv, splits), 384 threads.
kernel void $(const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]], const device uchar* V_cache [[buffer(2)]],
    const device float* Z_gate [[buffer(5)]], device void* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant UnifiedAttnParams& p [[buffer(8)]], const device uint* dag_masks [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, BQ = 48u, BK = 16u, NTHR = 384u, N_Q8 = 2u, N_K8 = 2u, KV_STRIDE = D, P_STRIDE = 16u;
    constexpr uint D_SUB = D / 4u, N_D8 = D_SUB / 8u, GQA = $u, HQ = $u, HKV = $u;)K",
                  name, D, gqa, Hq, Hkv));
    o.push_back(R"K(    threadgroup uint4 sArena[(BK * KV_STRIDE * 2u + 3u * BQ * BK * 2u + BQ * P_STRIDE * 2u + BQ * 4u) / 16u];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
    const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint eff_kv_len = min(p.kv_len, max_kv_for_qtile + 1u);
    const uint total_v_tiles = (eff_kv_len + BK - 1u) / BK;
    const uint q_div = total_v_tiles / p.num_splits, r_rem = total_v_tiles % p.num_splits;
    const uint v_start0 = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end0 = v_start0 + q_div + (split_idx < r_rem ? 1u : 0u);
    if (v_start0 >= v_end0) {   // empty split: -inf LSE, or a zero output with one split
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
    // Simdgroups 0..8 take D quarters 1..3; simdgroups 9..11 take quarter 0 and run the softmax.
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
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const device KvSlabTableRO* slabs = (const device KvSlabTableRO*)K_cache;
    const device uint* phys_pt        = (const device uint*)V_cache;
    uint v_cur = v_start0;
    bool have_prev_tile = false;
    {   // full tiles below the first token any row masks: KV8 loads with 256 threads
        const uint prefix_end   = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min + 1u) : p.mask_base_pos;
        const uint interior_lim = min(eff_kv_len, prefix_end) / BK;
        const uint v_fast_end   = min(v_end0, interior_lim);
        if (v_cur < v_fast_end) {
            for (; v_cur < v_fast_end; ++v_cur) {
                const uint kv_base_tok = v_cur * BK;
                const uint entry       = phys_pt[kv_base_tok >> 5];
                const uint paged_sidx  = (entry >> 16) & 31u;
                const uint paged_pg    = entry & 0xFFFFu;
                const uint paged_toff  = kv_base_tok & 31u;
                const ulong row_base   = ((ulong)paged_pg * HKV + kv_h) * 32ul + paged_toff;
                if (v_cur > v_start0) threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 256u) ar_ld_kv8_tile_256t(slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV, row_base, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
)K");
    o.push_back(scores);
    o.push_back(R"K(                if (tid < 256u) {
                    ar_ld_kv8_tile_256t(slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV, row_base, tid);
                } else if (sg_d == 0u && qg_active) {
)K" + soft_interior + R"K(                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
)K");
    o.push_back(pv);
    o.push_back(R"K(            }
            have_prev_tile = true;
        }
    }
    if (v_cur < v_end0) {   // masked and partial tiles: loads with 128 threads, rows past the tile zeroed
        for (uint vt = v_cur; vt < v_end0; ++vt) {
                const uint kv_base_tok  = vt * BK;
                const uint tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
                if (tile_valid_k == 0u) continue;
                if (kv_base_tok > tile_max_kv) break;
                const uint entry      = phys_pt[kv_base_tok >> 5];
                const uint paged_sidx = (entry >> 16) & 31u;
                const uint paged_pg   = entry & 0xFFFFu;
                const uint paged_toff = kv_base_tok & 31u;
                if (have_prev_tile) threadgroup_barrier(mem_flags::mem_threadgroup);
                have_prev_tile = true;
                if (tid < 128u)
                    ar_ld_kv8_tile(slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV, paged_pg, paged_toff, tile_valid_k, kv_h, tid, HKV);
                threadgroup_barrier(mem_flags::mem_threadgroup);
)K");
    o.push_back(scores);
    o.push_back(R"K(                if (tid < 128u) {
                    ar_ld_kv8_tile(slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV, paged_pg, paged_toff, tile_valid_k, kv_h, tid, HKV);
                } else if (sg_d == 0u && qg_active) {
                    const bool mask_free = (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qg_qt_min + 1u) ||
                                           (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
                    if ((tile_valid_k == BK) && mask_free) {
)K" + soft_interior + R"K(                    } else {
)K" + soft_masked + R"K(                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
)K");
    o.push_back(pv);
    o.push_back(R"K(        }
    }
    if (tiles_in_chunk > 0u) {   // what remains in O_h into O_f
)K" + F(flush_body.c_str(), "") + R"K(    }
    if (sg_d == 0u && fn == 0u && qg_active) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r     = sg_q * 16u + qi * 8u + fm;
            const uint q_row = q_row_base + r;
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
            const uint r     = sg_q * 16u + qi * 8u + fm;
            const uint q_row = q_row_base + r;
            if (q_row < total_q_rows) {
                const uint qt     = q_row / GQA;
                const uint qh     = kv_h * GQA + (q_row % GQA);
                const float inv_l = sInvL[r];
                if (p.num_splits == 1u) {
                    const ulong row_off = ((ulong)qt * HQ + qh) * D;
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        const uint col = sg_d * D_SUB + di * 8u + fn;
                        float v0 = O_f[qi][di].thread_elements()[0] * inv_l;
                        float v1 = O_f[qi][di].thread_elements()[1] * inv_l;
                        const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                        v0 *= sigmoid(zv.x);
                        v1 *= sigmoid(zv.y);
                        *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_h2(float2(v0, v1));
                    }
                } else {
                    device half* po_dst = (device half*)Out_or_PartO + (((ulong)qt * HQ + qh) * p.num_splits + split_idx) * D;
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        const uint col = sg_d * D_SUB + di * 8u + fn;
                        const float v0 = O_f[qi][di].thread_elements()[0] * inv_l;
                        const float v1 = O_f[qi][di].thread_elements()[1] * inv_l;
                        *(device half2*)(po_dst + col) = clamp_h2(float2(v0, v1));
                    }
                }
            }
        }
    }
})K");
    return join(o, "");
}

// ------------------------------------------------------------------------------------------------ 8/16/24-row attention pass
std::string fa_attn_rq(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t nq8) {
    check(D == 256 && Hkv > 0 && Hq % Hkv == 0 && nq8 >= 1 && nq8 <= 3, "fa_attn_rq");
    const uint32_t gqa = Hq / Hkv;
    // One 16-token tile, unmasked (interior) or masked (tail). The tile's K/V rows are unpacked straight into registers.
    auto tile = [](bool masked) {
        const std::string kload = masked ? std::string(R"K(            if (ki * 8u + fm < tile_valid_k) ar_unpack_kv8(k_slab, ks_slab, row_base + ki * 8u + fm, g, b, kf);
            else { for (uint d = 0u; d < 8u; ++d) kf[d] = half2(0.0h); })K")
                                         : std::string("            ar_unpack_kv8(k_slab, ks_slab, row_base + ki * 8u + fm, g, b, kf);");
        std::string vload = kload;
        for (const auto& [a, b] : {std::pair<std::string, std::string>{"kf", "vf"}, {"k_slab, ks_slab", "v_slab, vs_slab"}}) {
            for (size_t p = vload.find(a); p != std::string::npos; p = vload.find(a, p + b.size())) vload.replace(p, a.size(), b);
        }
        const std::string soft = masked ? std::string(R"K(            const uint q_row = q_row_base + r;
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
            })K")
                                        : std::string(R"K(            const float sc = (float(sRed0[idx]) + float(sRed1[idx])) + (float(sRed2[idx]) + float(sRed3[idx]));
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
            row_sum[sr] = fma(row_sum[sr], al, tl);)K");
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
                 kload, soft, vload);
    };
    const std::string tile_addr = R"K(        const uint entry = phys_pt[kv_base_tok >> 5];
        const uint paged_sidx = (entry >> 16) & 31u, paged_pg = entry & 0xFFFFu, paged_toff = kv_base_tok & 31u;
        const ulong row_base = ((ulong)paged_pg * HKV + kv_h) * 32ul + paged_toff;
        const device uchar* k_slab = slabs->k_slab[paged_sidx];
        const device half2* ks_slab = slabs->ks_slab[paged_sidx];
        const device uchar* v_slab = slabs->v_slab[paged_sidx];
        const device half2* vs_slab = slabs->vs_slab[paged_sidx];)K";
    return F(R"K(// Attention pass 1 over the 8-bit paged KV cache for 8 * NQ8 Q rows (token x query head) of one KV head and one KV split,
// 16 KV tokens per step, K and V unpacked straight into registers, FP32 output accumulators.
// Grid: (ceil(Q_batch * GQA / BQ), Hkv, splits), 128 threads: simdgroup g owns head dims g*64 .. g*64+63.
kernel void $(const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]], const device uchar* V_cache [[buffer(2)]],
    const device float* Z_gate [[buffer(5)]], device void* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant UnifiedAttnParams& p [[buffer(8)]], const device uint* dag_masks [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, BK = 16u, NQ8 = $u, BQ = 8u * NQ8, GQA = $u, HQ = $u, HKV = $u;
    threadgroup half sRed[4 * BQ * 16], sP[BQ * 16];
    threadgroup float sAlpha[BQ];
    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;
    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min = q_row_base / GQA, qt_max = (q_row_end - 1u) / GQA;
    const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint eff_kv_len = min(p.kv_len, max_kv_for_qtile + 1u);
    const uint total_v_tiles = (eff_kv_len + BK - 1u) / BK;
    const uint q_div = total_v_tiles / p.num_splits, r_rem = total_v_tiles % p.num_splits;
    const uint v_start = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end = v_start + q_div + (split_idx < r_rem ? 1u : 0u);
    if (v_start >= v_end) {   // empty split: -inf LSE, or a zero output with one split
        if (p.num_splits > 1u) {
            if (tid < BQ) {
                const uint q_row = q_row_base + tid;
                if (q_row < total_q_rows)
                    Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] = -INFINITY;
            }
        } else {
            for (uint r = 0u; r < BQ; ++r) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const ulong row_off = ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D;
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
                Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] =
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
                const ulong row_off = ((ulong)qt * HQ + qh) * D;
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
                device half* po_dst = (device half*)Out_or_PartO + ((((ulong)qt * HQ + qh) * p.num_splits + split_idx) * D);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    const uint col = g * 64u + b * 16u + di * 2u;
                    *(device half2*)(po_dst + col) = clamp_h2(float2(O_f[qi][di].thread_elements()[0] * inv_l, O_f[qi][di].thread_elements()[1] * inv_l));
                }
            }
        }
    }
})K",
             name, D, nq8, gqa, Hq, Hkv, tile_addr, tile(false), tile_addr, tile(true));
}

// ------------------------------------------------------------------------------------------------ library
std::string attn_rest_name(int role, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    static const char* tag[AR_COUNT] = {"q_prep_hier", "prefill_hier", "attn_bq48", "attn_bq16", "attn_bq24"};
    if (role == AR_Q_PREP_HIER) return F("g_fa_$_q$_d$", tag[role], Hq, D);
    return F("g_fa_$_q$_kv$_d$", tag[role], Hq, Hkv, D);
}

Library attn_rest_library(uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t rotary_dim, std::string* why_not) {
    const char* bad = nullptr;
    if (D != 256) bad = "head_dim must be 256";
    else if (Hkv == 0 || Hq % Hkv != 0) bad = "query heads must be a multiple of KV heads";
    else if (rotary_dim % 64 != 0 || rotary_dim > D) bad = "rotary_dim must be a multiple of 64 and at most head_dim";
    if (bad != nullptr) {
        if (why_not != nullptr) *why_not = bad;
        return {};
    }
    Library out;
    std::vector<std::string> parts = {prelude(), tiled_helpers(), attn_rest_helpers()};
    auto add = [&](int role, std::string code) {
        parts.push_back(std::move(code));
        out.kernels.push_back(attn_rest_name(role, Hq, Hkv, D));
    };
    add(AR_Q_PREP_HIER, fa_q_prep_hier(attn_rest_name(AR_Q_PREP_HIER, Hq, Hkv, D), Hq, D, rotary_dim));
    add(AR_PREFILL_HIER, fa_prefill_hier(attn_rest_name(AR_PREFILL_HIER, Hq, Hkv, D), Hq, Hkv, D));
    add(AR_BQ48, fa_attn_bq48(attn_rest_name(AR_BQ48, Hq, Hkv, D), Hq, Hkv, D));
    add(AR_BQ16, fa_attn_rq(attn_rest_name(AR_BQ16, Hq, Hkv, D), Hq, Hkv, D, 2));
    add(AR_BQ24, fa_attn_rq(attn_rest_name(AR_BQ24, Hq, Hkv, D), Hq, Hkv, D, 3));
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
