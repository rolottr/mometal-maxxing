// QSA indexer and sparse attention templates. See kgen_qsa.hpp.
#include "kgen_qsa.hpp"
#include "kgen_attn.hpp"
#include "kgen_util.hpp"

namespace kgen {
using namespace kgen::util;

bool qsa_supported(const QsaShape& s, std::string* why_not) {
    const char* bad = nullptr;
    if (s.ID != 128) bad = "QSA templates need indexer_head_dim 128 (32 lanes x 4 values)";
    else if (s.IH == 0 || 8u % s.IH != 0u) bad = "QSA scoring needs indexer_n_heads dividing 8";
    else if (s.compress == 0u || 16u % s.compress != 0u) bad = "QSA attention needs compress_ratio dividing 16";
    else if (s.D != 256) bad = "QSA attention needs head_dim 256";
    else if (s.Hkv == 0u || s.Hq % s.Hkv != 0u || s.Hq / s.Hkv > 8u) bad = "QSA attention needs Hq a multiple of Hkv, at most 8 per KV head";
    else if (s.kv_bits != 16u && s.kv_bits != 8u && s.kv_bits != 4u) bad = "QSA attention needs kv_bits in {16, 8, 4}";
    else if (s.paged && s.compress != 4u) bad = "QSA paged slabs need compress_ratio 4 (8 blocks per 32-token page)";
    else if (!s.paged && s.kv_bits != 16u) bad = "QSA flat attention supports 16-bit KV only";
    if (bad != nullptr && why_not != nullptr) *why_not = bad;
    return bad == nullptr;
}

std::string qsa_structs() {
    return R"K(struct QsaParams { uint M; uint pos; uint row0; uint n_blocks; uint stride; uint ring_mask; uint topk; uint sel_stride;
                   uint num_splits; uint proj_stride; uint k_off; uint do_q; uint rotary_dim; float rope_theta; float eps;
                   float score_div; float scale_log2; uint slice; uint cand_stride; uint pad2; };
struct Q4KvSlabTableRW { device uchar* k_slab[16]; device uchar* v_slab[16]; device half2* ks_slab[16];
                         device half2* vs_slab[16]; device uchar* bk_slab[16]; };
struct Q4KvSlabTableRO { const device uchar* k_slab[16]; const device uchar* v_slab[16]; const device half2* ks_slab[16];
                         const device half2* vs_slab[16]; const device uchar* bk_slab[16]; };
// Radix key of a score: scores are sums of relu values, so the float bits of a positive score order like the values;
// zero, -0 and NaN map to 0.
inline uint qsa_key(float s) { return s > 0.0f ? as_type<uint>(s) : 0u; }
// Exclusive prefix sum of v over the threads of a 1024-thread threadgroup in thread order (sW: 32 words).
inline uint qsa_excl_scan(uint v, threadgroup uint* sW, uint lane, uint sg) {
    const uint incl = simd_prefix_inclusive_sum(v);
    if (lane == 31u) sW[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sW[lane] = simd_prefix_exclusive_sum(sW[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = sW[sg] + incl - v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
// Of the n > K values v[0..n): the radix key T of the K-th largest and how many values with key T the top K keep
// (radix select on the key bits: 12, 10, 10). Every thread of the 1024-thread threadgroup calls it.
inline uint2 qsa_threshold(const device float* v, uint n, uint K, threadgroup atomic_uint* hist, threadgroup uint* sW,
                           threadgroup uint* sD, uint tid, uint lane, uint sg) {
    constexpr uint NT = 1024u;
    uint prefix = 0u, pmask = 0u, remaining = K;
    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = pass == 0u ? 20u : (pass == 1u ? 10u : 0u);
        const uint nbins = pass == 0u ? 4096u : 1024u;
        const uint per = nbins / NT;
        for (uint i = tid; i < nbins; i += NT) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < n; j += NT) {
            const uint key = qsa_key(v[j]);
            if ((key & pmask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & (nbins - 1u)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c[4];
        uint tot = 0u;
        for (uint k = 0u; k < per; ++k) {
            c[k] = atomic_load_explicit(&hist[nbins - 1u - (tid * per + k)], memory_order_relaxed);
            tot += c[k];
        }
        uint run = qsa_excl_scan(tot, sW, lane, sg);
        for (uint k = 0u; k < per; ++k) {
            if (run < remaining && remaining <= run + c[k]) {
                sD[0] = nbins - 1u - (tid * per + k);
                sD[1] = run;
            }
            run += c[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sD[0] << shift;
        pmask |= (nbins - 1u) << shift;
        remaining -= sD[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return uint2(prefix, remaining);
}
)K";
}

namespace {

// The compaction after qsa_threshold (thr) over v = sc[0..n): in ascending j, the values above the threshold key and
// the first thr.y equal to it, K slots in all. `write` stores entry j into output slot o.
std::string qsa_compact(const std::string& write) {
    return F(R"K(    const uint T = thr.x, need_eq = thr.y;
    const uint chunk = (n + NT - 1u) / NT;
    const uint j0 = min(n, tid * chunk), j1 = min(n, j0 + chunk);
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint key = qsa_key(sc[j]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    uint gt_b = qsa_excl_scan(gt, sW, lane, sg);
    uint eq_b = qsa_excl_scan(eq, sW, lane, sg);
    for (uint j = j0; j < j1; ++j) {
        const uint key = qsa_key(sc[j]);
        if (key > T) {
            const uint o = gt_b + min(eq_b, need_eq);
            $
            ++gt_b;
        } else if (key == T) {
            if (eq_b < need_eq) {
                const uint o = gt_b + eq_b;
                $
            }
            ++eq_b;
        }
    }
)K",
             write, write);
}

}  // namespace

std::string qsa_prep(const std::string& name, const QsaShape& s) {
    check(qsa_supported(s), "qsa_prep");
    const char* ty = s.bkeys_f16 ? "half" : "float";
    const char* cvt = s.bkeys_f16 ? "clamp_h(v[i])" : "v[i]";
    const std::string bk_arg = s.paged ? "constant Q4KvSlabTableRW& slabs [[buffer(5)]], constant QsaParams& p [[buffer(6)]], const device uint* phys_pt [[buffer(7)]]"
                                       : F("device $* bkeys [[buffer(5)]], constant QsaParams& p [[buffer(6)]]", ty);
    const std::string bk_dst = s.paged
        ? F(R"K(    const uint blk = tok / CR;
    const uint entry = phys_pt[blk >> 3];
    const uint sidx = (entry >> 16) & 15u, pg_s = entry & 0xFFFFu, bk_in_pg = blk & 7u;
    device $* bdst = (device $*)(slabs.bk_slab[sidx]) + ((ulong)pg_s * 8ul + bk_in_pg) * ID;)K", ty, ty)
        : F("    device $* bdst = bkeys + (ulong)(tok / CR) * ID;", ty);
    return F(R"K(// NeoX RoPE on v[0..3] (32 lanes x 4 = 128 dims), rotary_dim a multiple of 64.
inline void qsa_rope(thread float (&v)[4], uint rotary_dim, float rope_theta, uint pos, uint lane) {
    const uint rot = min(rotary_dim, 128u) & ~1u;
    const uint half_rot = rot >> 1;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5, 2u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        float c;
        const float sn = sincos(float(pos) * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * sn);
        v[b + hr_blocks] = fma(x1, c,  x0 * sn);
    }
}
// Indexer prep of token t (position pos + t). Grid (IH + 1, M), 32 threads.
kernel void $(const device float* proj [[buffer(0)]], const device ushort* q_ln [[buffer(1)]],
    const device ushort* k_ln [[buffer(2)]], device $* q_out [[buffer(3)]], device float* ring [[buffer(4)]],
    $, uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint IH = $u, ID = 128u, CR = $u;
    const uint h = tgid.x, t = tgid.y;
    if (t >= p.M || h > IH) return;
    const uint tok = p.pos + t;
    float v[4];
    float sq = 0.0f;
    if (h < IH) {
        if (p.do_q == 0u) return;
        const device float* src = proj + (ulong)t * p.proj_stride + h * ID;
        for (uint i = 0u; i < 4u; i++) {
            v[i] = src[i * 32u + lane];
            sq = fma(v[i], v[i], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
        for (uint i = 0u; i < 4u; i++) v[i] = v[i] * inv_rms * bf16f(q_ln[i * 32u + lane]);
        qsa_rope(v, p.rotary_dim, p.rope_theta, tok, lane);
        device $* dst = q_out + ((ulong)t * IH + h) * ID;
        for (uint i = 0u; i < 4u; i++) dst[i * 32u + lane] = $;
        return;
    }
    const device float* ksrc = proj + (ulong)t * p.proj_stride + p.k_off;
    device float* rdst = ring + (ulong)(tok & p.ring_mask) * ID;
    for (uint i = 0u; i < 4u; i++) rdst[i * 32u + lane] = ksrc[i * 32u + lane];
    if ((tok % CR) != CR - 1u) return;
    const uint first = tok + 1u - CR;
    for (uint i = 0u; i < 4u; i++) {
        float acc = 0.0f;
        for (uint r = 0u; r < CR; r++) {
            const uint row = first + r;
            const float x = (row >= p.pos) ? proj[(ulong)(row - p.pos) * p.proj_stride + p.k_off + i * 32u + lane]
                                           : ring[(ulong)(row & p.ring_mask) * ID + i * 32u + lane];
            acc = (r == 0u) ? x : acc + x;
        }
        v[i] = acc / float(CR);
        sq = fma(v[i], v[i], sq);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
    for (uint i = 0u; i < 4u; i++) v[i] = v[i] * inv_rms * bf16f(k_ln[i * 32u + lane]);
    qsa_rope(v, p.rotary_dim, p.rope_theta, first, lane);
$
    for (uint i = 0u; i < 4u; i++) bdst[i * 32u + lane] = $;
})K",
             name, ty, bk_arg, s.IH, s.compress, ty, cvt, bk_dst, cvt);
}

std::string qsa_score(const std::string& name, const QsaShape& s, uint32_t TQ) {
    check(qsa_supported(s) && (TQ == 2u || TQ == 4u || TQ == 8u) && (TQ * s.IH) % 8u == 0u, "qsa_score");
    const uint32_t NQ8 = TQ * s.IH / 8u, TPF = 8u / s.IH;   // fragments, tokens per fragment
    const char* ty = s.bkeys_f16 ? "half" : "float";
    const char* mty = s.bkeys_f16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
    const std::string kb_arg = s.paged
        ? "const device Q4KvSlabTableRO* slabs [[buffer(1)]], device float* scores [[buffer(2)]], constant QsaParams& p [[buffer(3)]], const device uint* phys_pt [[buffer(4)]]"
        : F("const device $* bkeys [[buffer(1)]], device float* scores [[buffer(2)]], constant QsaParams& p [[buffer(3)]]", ty);
    const std::string kb_ptr = s.paged
        ? F(R"K(    const uint entry = phys_pt[j0 >> 3];
    const uint sidx = (entry >> 16) & 15u, pg_s = entry & 0xFFFFu;
    const device $* kb = (const device $*)(slabs->bk_slab[sidx]) + (ulong)pg_s * 8ul * ID;)K", ty, ty)
        : F("    const device $* kb = bkeys + (ulong)j0 * ID;", ty);
    return F(R"K(// Indexer scores of rows row0 .. row0 + M - 1 for TQ tokens x 32 blocks per threadgroup.
// Grid (ceil(n_blocks / 32), ceil(M / TQ)), 128 threads.
kernel void $(const device $* q [[buffer(0)]], $, uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint IH = $u, ID = 128u, CR = $u, TQ = $u, NQ8 = $u, TPF = $u;
    threadgroup float sS[4][NQ8][64];
    const uint m0 = tgid.y * TQ;
    if (m0 >= p.M) return;
    const uint j0 = tgid.x * 32u + sg * 8u;
    const uint m_last = min(m0 + TQ, p.M) - 1u;
    if (j0 >= (p.pos + p.row0 + m_last + 1u) / CR) return;
    simdgroup_float8x8 acc[NQ8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) acc[qi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device $* qb = q + (ulong)(p.row0 + m0) * IH * ID;
$
    for (uint d = 0u; d < ID; d += 8u) {
        $ kf;
        simdgroup_load(kf, kb + d, ID, ulong2(0, 0), true);
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < NQ8; ++qi) {
            $ qf;
            simdgroup_load(qf, qb + qi * 8u * ID + d, ID);
            simdgroup_multiply_accumulate(acc[qi], qf, kf, acc[qi]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_store(acc[qi], &sS[sg][qi][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint tk = lane >> 3, b = lane & 7u, j = j0 + b;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        const uint m = m0 + qi * TPF + tk;
        if (tk < TPF && m < p.M && j < (p.pos + p.row0 + m + 1u) / CR) {
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint hh = 0u; hh < IH; ++hh) sum += max(sS[sg][qi][(tk * IH + hh) * 8u + b], 0.0f);
            scores[(ulong)m * p.stride + j] = sum / p.score_div;
        }
    }
})K",
             name, ty, kb_arg, s.IH, s.compress, TQ, NQ8, TPF, ty, kb_ptr, mty, mty);
}

std::string qsa_topk(const std::string& name, const QsaShape& s, TopkStage stage) {
    check(qsa_supported(s), "qsa_topk");
    // The row's list: the top `topk` blocks in ascending block order (ties at the threshold to the lower block), then the
    // own partial block when it holds positions up to the token; a row with at most `topk` complete blocks takes all.
    const std::string row_head = R"K(    if (tg >= p.M) return;
    const uint row = p.row0 + tg;
    const uint tok = p.pos + row;
    const uint nc = (tok + 1u) / CR;
    const uint own = ((tok + 1u) % CR) != 0u ? 1u : 0u;
    device uint* out = sel + (ulong)row * p.sel_stride;
    const uint K = p.topk;
    if (nc <= K) {
        for (uint j = tid; j < nc; j += NT) out[j] = j;
        if (tid == 0u) {
            if (own != 0u) out[nc] = nc;
            cnt[row] = nc + own;
        }
        return;
    }
)K";
    const std::string row_tail = R"K(    if (tid == 0u) {
        if (own != 0u) out[K] = nc;
        cnt[row] = K + own;
    }
})K";
    const std::string locals = R"K(    threadgroup atomic_uint hist[4096];
    threadgroup uint sW[32], sD[2];
)K";
    const std::string ids = "uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n";
    if (stage == TopkStage::Whole)
        return F(R"K(// Block selection of rows row0 .. row0 + M - 1 (local row m reads scores row m), the list length into cnt.
// Grid (M), 1024 threads.
kernel void $(const device float* scores [[buffer(0)]], device uint* sel [[buffer(1)]], device uint* cnt [[buffer(2)]],
    constant QsaParams& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    $    constexpr uint CR = $u, NT = 1024u;
$$    const device float* sc = scores + (ulong)tg * p.stride;
    const uint n = nc;
    const uint2 thr = qsa_threshold(sc, n, K, hist, sW, sD, tid, lane, sg);
$$)K",
                 name, ids, s.compress, locals, row_head, qsa_compact("out[o] = j;"), row_tail);
    if (stage == TopkStage::Part)
        return F(R"K(// First stage of the selection of few rows over many blocks: the top `topk` of the slice part * slice .. + slice of local
// row m's complete blocks (all of them when the slice is shorter), ascending, as (score, block) pairs into cand_s /
// cand_i [m, cand_stride] at part * topk. Grid (parts, M), 1024 threads.
kernel void $(const device float* scores [[buffer(0)]], device float* cand_s [[buffer(1)]], device uint* cand_i [[buffer(2)]],
    constant QsaParams& p [[buffer(3)]], uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    $    constexpr uint CR = $u, NT = 1024u;
$    const uint part = tgp.x, tg = tgp.y;
    if (tg >= p.M) return;
    const uint nc = (p.pos + p.row0 + tg + 1u) / CR;
    const uint lo = part * p.slice;
    if (lo >= nc) return;
    const uint n = min(nc - lo, p.slice), K = p.topk;
    const device float* sc = scores + (ulong)tg * p.stride + lo;
    device float* os = cand_s + (ulong)tg * p.cand_stride + part * K;
    device uint* oi = cand_i + (ulong)tg * p.cand_stride + part * K;
    if (n <= K) {
        for (uint j = tid; j < n; j += NT) {
            os[j] = sc[j];
            oi[j] = lo + j;
        }
        return;
    }
    const uint2 thr = qsa_threshold(sc, n, K, hist, sW, sD, tid, lane, sg);
$})K",
                 name, ids, s.compress, locals, qsa_compact("os[o] = sc[j]; oi[o] = lo + j;"));
    return F(R"K(// Second stage: the row's list from its slices' candidates (every complete slice gave topk, the last one the rest of its
// blocks up to topk), which hold the row's top `topk` blocks; the candidates run in ascending block order, so ties at the
// threshold go to the lower block as in one stage. Grid (M), 1024 threads.
kernel void $(const device float* cand_s [[buffer(0)]], const device uint* cand_i [[buffer(1)]], device uint* sel [[buffer(2)]],
    device uint* cnt [[buffer(3)]], constant QsaParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], $    constexpr uint CR = $u, NT = 1024u;
$$    const uint last = (nc - 1u) / p.slice;
    const uint n = last * K + min(K, nc - last * p.slice);
    const device float* sc = cand_s + (ulong)tg * p.cand_stride;
    const device uint* ci = cand_i + (ulong)tg * p.cand_stride;
    const uint2 thr = qsa_threshold(sc, n, K, hist, sW, sD, tid, lane, sg);
$$)K",
             name, ids, s.compress, locals, row_head, qsa_compact("out[o] = ci[j];"), row_tail);
}

std::string qsa_attn(const std::string& name, const QsaShape& s, uint32_t BK) {
    check(qsa_supported(s) && (BK == 16u || BK == 32u) && BK % s.compress == 0u, "qsa_attn");
    const uint32_t NK8 = BK / 8u;
    const uint32_t RSTR = BK + 4u;
    const uint32_t PSTR = BK + 4u;
    const uint32_t PAIR = (BK == 16u) ? 2u : 1u;
    auto unpack_kv = [&](char kv_ch, const char* dst, const char* ok_expr, const char* tok_expr,
                         const char* sidx_expr, const char* row_expr) -> std::string {
        const std::string C(1, kv_ch);
        if (!s.paged) {
            const char* buf = (kv_ch == 'k') ? "K_cache" : "V_cache";
            return F(R"K(                if ($) {
                    const device uint4* hp = (const device uint4*)($ + ((ulong)$ * HKV + kv_h) * 512ul + g * 128u + b * 32u);
                    const uint4 u0 = hp[0], u1 = hp[1];
                    $[0] = as_type<half2>(u0.x); $[1] = as_type<half2>(u0.y);
                    $[2] = as_type<half2>(u0.z); $[3] = as_type<half2>(u0.w);
                    $[4] = as_type<half2>(u1.x); $[5] = as_type<half2>(u1.y);
                    $[6] = as_type<half2>(u1.z); $[7] = as_type<half2>(u1.w);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint d = 0u; d < 8u; ++d) $[d] = half2(0.0h);
                })K",
                     ok_expr, buf, tok_expr, dst, dst, dst, dst, dst, dst, dst, dst, dst);
        }
        if (s.kv_bits == 16u) {
            return F(R"K(                if ($) {
                    const device uint4* hp = (const device uint4*)(slabs->$_slab[$] + $ * 512ul + g * 128u + b * 32u);
                    const uint4 u0 = hp[0], u1 = hp[1];
                    $[0] = as_type<half2>(u0.x); $[1] = as_type<half2>(u0.y);
                    $[2] = as_type<half2>(u0.z); $[3] = as_type<half2>(u0.w);
                    $[4] = as_type<half2>(u1.x); $[5] = as_type<half2>(u1.y);
                    $[6] = as_type<half2>(u1.z); $[7] = as_type<half2>(u1.w);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint d = 0u; d < 8u; ++d) $[d] = half2(0.0h);
                })K",
                     ok_expr, C, sidx_expr, row_expr, dst, dst, dst, dst, dst, dst, dst, dst, dst);
        }
        if (s.kv_bits == 8u) {
            return F(R"K(                if ($) {
                    const half2 sb = slabs->$s_slab[$][$ * 4ul + g];
                    const half2 hs = half2(sb.x), hb = half2(sb.y);
                    const uint4 u = *(const device uint4*)(slabs->$_slab[$] + $ * 256ul + g * 64u + b * 16u);
                    const uchar4 c0 = as_type<uchar4>(u.x), c1 = as_type<uchar4>(u.y);
                    const uchar4 c2 = as_type<uchar4>(u.z), c3 = as_type<uchar4>(u.w);
                    $[0] = fma(half2(c0.x, c0.y), hs, hb); $[1] = fma(half2(c0.z, c0.w), hs, hb);
                    $[2] = fma(half2(c1.x, c1.y), hs, hb); $[3] = fma(half2(c1.z, c1.w), hs, hb);
                    $[4] = fma(half2(c2.x, c2.y), hs, hb); $[5] = fma(half2(c2.z, c2.w), hs, hb);
                    $[6] = fma(half2(c3.x, c3.y), hs, hb); $[7] = fma(half2(c3.z, c3.w), hs, hb);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint d = 0u; d < 8u; ++d) $[d] = half2(0.0h);
                })K",
                     ok_expr, C, sidx_expr, row_expr, C, sidx_expr, row_expr, dst, dst, dst, dst, dst, dst, dst, dst, dst);
        }
        return F(R"K(                if ($) {
                    const half2 sb = slabs->$s_slab[$][$ * 4ul + g];
                    const half2 hs = half2(sb.x), hb = half2(sb.y);
                    const uint4 u = *(const device uint4*)(slabs->$_slab[$] + $ * 128ul + g * 32u + (b & 1u) * 16u);
                    const bool hi = (b >= 2u);
                    const uchar4 c0 = hi ? (as_type<uchar4>(u.x) >> uchar4(4u)) : (as_type<uchar4>(u.x) & uchar4(0x0Fu));
                    const uchar4 c1 = hi ? (as_type<uchar4>(u.y) >> uchar4(4u)) : (as_type<uchar4>(u.y) & uchar4(0x0Fu));
                    const uchar4 c2 = hi ? (as_type<uchar4>(u.z) >> uchar4(4u)) : (as_type<uchar4>(u.z) & uchar4(0x0Fu));
                    const uchar4 c3 = hi ? (as_type<uchar4>(u.w) >> uchar4(4u)) : (as_type<uchar4>(u.w) & uchar4(0x0Fu));
                    $[0] = fma(half2(c0.x, c0.y), hs, hb); $[1] = fma(half2(c0.z, c0.w), hs, hb);
                    $[2] = fma(half2(c1.x, c1.y), hs, hb); $[3] = fma(half2(c1.z, c1.w), hs, hb);
                    $[4] = fma(half2(c2.x, c2.y), hs, hb); $[5] = fma(half2(c2.z, c2.w), hs, hb);
                    $[6] = fma(half2(c3.x, c3.y), hs, hb); $[7] = fma(half2(c3.z, c3.w), hs, hb);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint d = 0u; d < 8u; ++d) $[d] = half2(0.0h);
                })K",
                 ok_expr, C, sidx_expr, row_expr, C, sidx_expr, row_expr, dst, dst, dst, dst, dst, dst, dst, dst, dst);
    };
    const std::string paged_init = s.paged
        ? "    const device Q4KvSlabTableRO* slabs = (const device Q4KvSlabTableRO*)K_cache;\n"
          "    const device uint* phys_pt = (const device uint*)V_cache;\n"
        : "";
    const std::string paged_lookup = s.paged
        ? R"K(            if (li < n_list) {
                const uint t = list[li] * CR + (kr % CR);
                if (t <= q_pos) {
                    ok = true;
                    const uint entry = phys_pt[t >> 5];
                    sidx = (entry >> 16) & 15u;
                    kv_row = ((ulong)(entry & 0xFFFFu) * HKV + kv_h) * 32ul + (t & 31u);
                }
            })K"
        : R"K(            if (li < n_list) {
                const uint t = list[li] * CR + (kr % CR);
                if (t <= q_pos) {
                    ok = true;
                    tokv = t;
                }
            })K";
    const std::string k_block = (PAIR == 2u)
        ? F(R"K(        #pragma clang loop unroll(full)
        for (uint kg = 0u; kg < NK8; kg += 2u) {
            half2 kf0[8], kf1[8];
            const uint ki0 = kg, ki1 = kg + 1u;
$
$
            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 K0, K1;
                K0.thread_elements()[0] = kf0[di].x; K0.thread_elements()[1] = kf0[di].y;
                K1.thread_elements()[0] = kf1[di].x; K1.thread_elements()[1] = kf1[di].y;
                simdgroup_multiply_accumulate(S0, K0, Q_perm[di], S0);
                simdgroup_multiply_accumulate(S1, K1, Q_perm[di], S1);
            }
            my_sRed[(fn + 0u) * RSTR + ki0 * 8u + fm] = S0.thread_elements()[0];
            my_sRed[(fn + 1u) * RSTR + ki0 * 8u + fm] = S0.thread_elements()[1];
            my_sRed[(fn + 0u) * RSTR + ki1 * 8u + fm] = S1.thread_elements()[0];
            my_sRed[(fn + 1u) * RSTR + ki1 * 8u + fm] = S1.thread_elements()[1];
        })K",
            unpack_kv('k', "kf0", "ok_k[ki0]", "tok_k[ki0]", "sidx_k[ki0]", "kv_row_k[ki0]"),
            unpack_kv('k', "kf1", "ok_k[ki1]", "tok_k[ki1]", "sidx_k[ki1]", "kv_row_k[ki1]"))
        : F(R"K(        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < NK8; ++ki) {
            half2 kf[8];
$
            simdgroup_float8x8 S_T = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 K_mat;
                K_mat.thread_elements()[0] = kf[di].x;
                K_mat.thread_elements()[1] = kf[di].y;
                simdgroup_multiply_accumulate(S_T, K_mat, Q_perm[di], S_T);
            }
            my_sRed[(fn + 0u) * RSTR + ki * 8u + fm] = S_T.thread_elements()[0];
            my_sRed[(fn + 1u) * RSTR + ki * 8u + fm] = S_T.thread_elements()[1];
        })K",
            unpack_kv('k', "kf", "ok_k[ki]", "tok_k[ki]", "sidx_k[ki]", "kv_row_k[ki]"));
    const std::string v_block = (PAIR == 2u)
        ? F(R"K(        #pragma clang loop unroll(full)
        for (uint kg = 0u; kg < NK8; kg += 2u) {
            half2 vf0[8], vf1[8];
            const uint ki0 = kg, ki1 = kg + 1u;
$
$
            simdgroup_half8x8 P0, P1;
            simdgroup_load(P0, sP + ki0 * 8u, PSTR);
            simdgroup_load(P1, sP + ki1 * 8u, PSTR);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 V0, V1;
                V0.thread_elements()[0] = vf0[di].x; V0.thread_elements()[1] = vf0[di].y;
                V1.thread_elements()[0] = vf1[di].x; V1.thread_elements()[1] = vf1[di].y;
                simdgroup_multiply_accumulate(O_f[di], P0, V0, O_f[di]);
                simdgroup_multiply_accumulate(O_f[di], P1, V1, O_f[di]);
            }
        })K",
            unpack_kv('v', "vf0", "ok_k[ki0]", "tok_k[ki0]", "sidx_k[ki0]", "kv_row_k[ki0]"),
            unpack_kv('v', "vf1", "ok_k[ki1]", "tok_k[ki1]", "sidx_k[ki1]", "kv_row_k[ki1]"))
        : F(R"K(        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < NK8; ++ki) {
            half2 vf[8];
$
            simdgroup_half8x8 P_mat;
            simdgroup_load(P_mat, sP + ki * 8u, PSTR);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 V_mat;
                V_mat.thread_elements()[0] = vf[di].x;
                V_mat.thread_elements()[1] = vf[di].y;
                simdgroup_multiply_accumulate(O_f[di], P_mat, V_mat, O_f[di]);
            }
        })K",
            unpack_kv('v', "vf", "ok_k[ki]", "tok_k[ki]", "sidx_k[ki]", "kv_row_k[ki]"));
    return F(R"K(// Register-direct zero-sKV sparse attention over the blocks listed in sel (BK = $ keys per tile, FP32 score & O
// accumulators, 4-SG parallel softmax, lazy rescale, 2 barriers/tile). Grid (M, Hkv, splits), 128 threads.
kernel void $(const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]],
    const device uchar* V_cache [[buffer(2)]], const device uint* sel [[buffer(3)]], const device uint* cnt [[buffer(4)]],
    const device float* Z_gate [[buffer(5)]], device half* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant QsaParams& p [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 256u, BK = $u, NK8 = $u, RSTR = $u, PSTR = $u, KPL = BK / 16u;
    constexpr uint GQA = $u, HQ = $u, HKV = $u, CR = $u, BPT = BK / CR;
    threadgroup float sRed[4u * 8u * RSTR];
    threadgroup half  sP[8u * PSTR];
    threadgroup float sAlpha[8u];
    threadgroup uchar sValid[BK];
    const uint qt = tgid.x, kv_h = tgid.y, split_idx = tgid.z;
    if (qt >= p.M) return;
    const uint q_pos = p.pos + qt;
    const uint n_list = cnt[qt];
    const device uint* list = sel + (ulong)qt * p.sel_stride;
    const uint n_tiles = (n_list + BPT - 1u) / BPT;
    const uint per_split = (n_tiles + p.num_splits - 1u) / p.num_splits;
    const uint v_start = min(n_tiles, split_idx * per_split), v_end = min(n_tiles, v_start + per_split);
    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            if (tid < GQA) Part_LSE[((ulong)qt * HQ + kv_h * GQA + tid) * p.num_splits + split_idx] = -INFINITY;
        } else {
            for (uint r = 0u; r < GQA; ++r) {
                const ulong row_off = ((ulong)qt * HQ + kv_h * GQA + r) * D;
                *(device half2*)(Out_or_PartO + row_off + tid * 2u) = half2(0.0h);
            }
        }
        return;
    }
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, g = sg;
    simdgroup_half8x8 Q_perm[8];
    const uint q_dim_base = g * 64u + 16u * (fm >> 1) + (fm & 1u);
    {
        const bool ok0 = (fn < GQA), ok1 = (fn + 1u < GQA);
        const ulong off0 = ok0 ? (((ulong)qt * HQ + kv_h * GQA + fn) * D) : 0ul;
        const ulong off1 = ok1 ? (((ulong)qt * HQ + kv_h * GQA + fn + 1u) * D) : 0ul;
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < 8u; ++di) {
            const uint dim = q_dim_base + di * 2u;
            Q_perm[di].thread_elements()[0] = ok0 ? half(Q[off0 + dim] * p.scale_log2) : half(0.0h);
            Q_perm[di].thread_elements()[1] = ok1 ? half(Q[off1 + dim] * p.scale_log2) : half(0.0h);
        }
    }
    simdgroup_float8x8 O_f[8];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 8u; ++d) O_f[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
$    const uint sm_half = lane >> 4, sm_k = lane & 15u;
    const uint sm_r = sg * 2u + sm_half;
    const bool sm_qok = (sm_r < GQA);
    float m_ref = -INFINITY, row_sum = 0.0f;
    threadgroup float* my_sRed = sRed + g * (8u * RSTR);
    threadgroup float* sRed0 = sRed;
    threadgroup float* sRed1 = sRed + 1u * (8u * RSTR);
    threadgroup float* sRed2 = sRed + 2u * (8u * RSTR);
    threadgroup float* sRed3 = sRed + 3u * (8u * RSTR);
    for (uint vt = v_start; vt < v_end; ++vt) {
        bool ok_k[NK8];
        uint tok_k[NK8], sidx_k[NK8];
        ulong kv_row_k[NK8];
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < NK8; ++ki) {
            const uint kr = ki * 8u + fm;
            const uint li = vt * BPT + (kr / CR);
            bool ok = false;
            uint tokv = 0u, sidx = 0u;
            ulong kv_row = 0ul;
$
            ok_k[ki] = ok;
            tok_k[ki] = tokv;
            sidx_k[ki] = sidx;
            kv_row_k[ki] = kv_row;
            if (sg == 0u && b == 0u) sValid[kr] = ok ? uchar(1u) : uchar(0u);
        }
$
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc_v[KPL];
        float rmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint kp = 0u; kp < KPL; ++kp) {
            const uint kk = kp * 16u + sm_k;
            const uint idx = sm_r * RSTR + kk;
            const bool vis = sm_qok && (sValid[kk] != 0u);
            const float sc = vis ? ((sRed0[idx] + sRed1[idx]) + (sRed2[idx] + sRed3[idx])) : -INFINITY;
            sc_v[kp] = sc;
            rmax = max(rmax, sc);
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float al = 1.0f;
        if (rmax > -INFINITY) {
            const float mp = m_ref;
            if (mp == -INFINITY)       { m_ref = rmax; al = 0.0f; }
            else if (rmax > mp + 4.0f) { m_ref = rmax; al = exp2(mp - m_ref); }
            float tl = 0.0f;
            #pragma clang loop unroll(full)
            for (uint kp = 0u; kp < KPL; ++kp) {
                const uint kk = kp * 16u + sm_k;
                const float pv = (sc_v[kp] > -INFINITY) ? exp2(sc_v[kp] - m_ref) : 0.0f;
                tl += pv;
                sP[sm_r * PSTR + kk] = half(pv);
            }
            tl += simd_shuffle_xor(tl, 1u); tl += simd_shuffle_xor(tl, 2u);
            tl += simd_shuffle_xor(tl, 4u); tl += simd_shuffle_xor(tl, 8u);
            row_sum = fma(row_sum, al, tl);
        } else {
            #pragma clang loop unroll(full)
            for (uint kp = 0u; kp < KPL; ++kp) sP[sm_r * PSTR + kp * 16u + sm_k] = half(0.0h);
        }
        if (sm_k == 0u) sAlpha[sm_r] = al;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float al_r = sAlpha[fm];
            if (simd_any(al_r != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    O_f[di].thread_elements()[0] = (al_r == 0.0f) ? 0.0f : (O_f[di].thread_elements()[0] * al_r);
                    O_f[di].thread_elements()[1] = (al_r == 0.0f) ? 0.0f : (O_f[di].thread_elements()[1] * al_r);
                }
            }
        }
$
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_k == 0u) {
        const bool valid = (row_sum > 0.0f && m_ref > -INFINITY);
        sAlpha[sm_r] = valid ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && sm_qok)
            Part_LSE[((ulong)qt * HQ + kv_h * GQA + sm_r) * p.num_splits + split_idx] = valid ? (m_ref + log2(row_sum)) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = fm;
    if (r < GQA) {
        const uint qh = kv_h * GQA + r;
        const float inv_l = sAlpha[r];
        if (p.num_splits == 1u) {
            const ulong row_off = ((ulong)qt * HQ + qh) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                const uint col = g * 64u + b * 16u + di * 2u;
                float v0 = O_f[di].thread_elements()[0] * inv_l;
                float v1 = O_f[di].thread_elements()[1] * inv_l;
                const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                v0 *= sigmoid(zv.x);
                v1 *= sigmoid(zv.y);
                *(device half2*)(Out_or_PartO + row_off + col) = clamp_h2(float2(v0, v1));
            }
        } else {
            device half* po_dst = Out_or_PartO + (((ulong)qt * HQ + qh) * p.num_splits + split_idx) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                const uint col = g * 64u + b * 16u + di * 2u;
                *(device half2*)(po_dst + col) = clamp_h2(float2(O_f[di].thread_elements()[0] * inv_l, O_f[di].thread_elements()[1] * inv_l));
            }
        }
    }
})K",
             BK, name, BK, NK8, RSTR, PSTR, s.Hq / s.Hkv, s.Hq, s.Hkv, s.compress, paged_init, paged_lookup, k_block, v_block);
}

Library qsa_library(const QsaShape& s, std::string* why_not) {
    if (!qsa_supported(s, why_not)) return {};
    Library out;
    out.kernels = {"q4_qsa_prep", "q4_qsa_score2", "q4_qsa_score8", "q4_qsa_topk", "q4_qsa_attn",
                   "q4_qsa_topk_part", "q4_qsa_topk_merge", "q4_qsa_attn32"};
    out.source = join({prelude(), attn_structs(), qsa_structs(), qsa_prep(out.kernels[0], s), qsa_score(out.kernels[1], s, 2),
                       qsa_score(out.kernels[2], s, 8), qsa_topk(out.kernels[3], s, TopkStage::Whole), qsa_attn(out.kernels[4], s, 16),
                       qsa_topk(out.kernels[5], s, TopkStage::Part), qsa_topk(out.kernels[6], s, TopkStage::Merge),
                       qsa_attn(out.kernels[7], s, 32)},
                      "\n\n") +
                 "\n";
    return out;
}

}  // namespace kgen
