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

std::string qsa_attn(const std::string& name, const QsaShape& s) {
    check(qsa_supported(s), "qsa_attn");
    auto load_row = [&](char kv_ch) -> std::string {
        const std::string C(1, kv_ch);
        if (!s.paged) {
            const char* buf = (kv_ch == 'k') ? "K_cache" : "V_cache";
            return F(R"K(            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
            if (tokv >= 0) {
                const device uint4* hp = (const device uint4*)($ + ((ulong)tokv * HKV + kv_h) * 512ul + sub32 * 64u);
                dst_u4[0] = hp[0]; dst_u4[1] = hp[1]; dst_u4[2] = hp[2]; dst_u4[3] = hp[3];
            } else {
                dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
            })K",
                     buf);
        }
        if (s.kv_bits == 16u) {
            return F(R"K(            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
            if (tokv >= 0) {
                const device uint4* hp = (const device uint4*)(slabs->$_slab[sidx] + kv_row * 512ul + sub32 * 64u);
                dst_u4[0] = hp[0]; dst_u4[1] = hp[1]; dst_u4[2] = hp[2]; dst_u4[3] = hp[3];
            } else {
                dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
            })K",
                     C);
        }
        if (s.kv_bits == 8u) {
            return F(R"K(            if (tokv >= 0) {
                const half2 sb = slabs->$s_slab[sidx][kv_row * 4ul + (sub32 >> 1)];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const device uint4* qp = (const device uint4*)(slabs->$_slab[sidx] + kv_row * 256ul + sub32 * 32u);
                threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                const uint4 u0 = qp[0], u1 = qp[1];
                dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
                dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
                dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
                dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
                dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
            } else {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
            })K",
                     C, C);
        }
        return F(R"K(            if (tokv >= 0) {
                const uint grp64 = sub32 >> 1, half16 = sub32 & 1u;
                const half2 sb = slabs->$s_slab[sidx][kv_row * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint4 u = ((const device uint4*)(slabs->$_slab[sidx] + kv_row * 128ul + grp64 * 32u))[half16];
                threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                threadgroup half4* dst_hi = dst_lo + 8u;
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
                dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
                dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
                dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
                dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
                dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
                dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
                dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
            } else {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
            })K",
                 C, C);
    };
    const std::string paged_init = s.paged
        ? "    const device Q4KvSlabTableRO* slabs = (const device Q4KvSlabTableRO*)K_cache;\n"
          "    const device uint* phys_pt = (const device uint*)V_cache;\n"
        : "";
    const std::string paged_lookup = s.paged
        ? R"K(        uint sidx = 0u;
        ulong kv_row = 0ul;
        {
            const uint li = vt * BPT + kr / CR;
            if (li < n_list) {
                const uint t = list[li] * CR + (kr % CR);
                if (t <= q_pos) {
                    tokv = int(t);
                    const uint entry = phys_pt[t >> 5];
                    sidx = (entry >> 16) & 15u;
                    kv_row = ((ulong)(entry & 0xFFFFu) * HKV + kv_h) * 32ul + (t & 31u);
                }
            }
            if (sub32 == 0u) sTok[kr] = tokv;
)K"
        : R"K(        {
            const uint li = vt * BPT + kr / CR;
            if (li < n_list) {
                const uint t = list[li] * CR + (kr % CR);
                if (t <= q_pos) tokv = int(t);
            }
            if (sub32 == 0u) sTok[kr] = tokv;
)K";
    return F(R"K(// Sparse attention of token qt over the blocks listed in sel (cnt entries: the picked blocks, then its own partial block).
// Grid (M, Hkv, splits), 128 threads.
kernel void $(const device float* Q [[buffer(0)]], const device uchar* K_cache [[buffer(1)]],
    const device uchar* V_cache [[buffer(2)]], const device uint* sel [[buffer(3)]], const device uint* cnt [[buffer(4)]],
    const device float* Z_gate [[buffer(5)]], device half* Out_or_PartO [[buffer(6)]], device float* Part_LSE [[buffer(7)]],
    constant QsaParams& p [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 256u, BK = 16u, NTHR = 128u, N_K8 = 2u, D_SUB = 64u, N_D8 = 8u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint GQA = $u, HQ = $u, HKV = $u, CR = $u, BPT = BK / CR;
    threadgroup uint4 sArena[648];
    threadgroup int sTok[BK];
    const uint qt = tgid.x, kv_h = tgid.y, split_idx = tgid.z;
    if (qt >= p.M) return;
    const uint q_pos = p.pos + qt;
    const uint n_list = cnt[qt];
    const device uint* list = sel + (ulong)qt * p.sel_stride;
    const uint n_tiles = (n_list + BPT - 1u) / BPT;
    const uint per_split = (n_tiles + p.num_splits - 1u) / p.num_splits;
    const uint v_start = min(n_tiles, split_idx * per_split), v_end = min(n_tiles, v_start + per_split);
$    simdgroup_half8x8  Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {   // Q once, through the arena, scaled by scale * log2(e)
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < 8u * (D / 4u); idx += NTHR) {
            const uint r = idx / (D / 4u), c4 = (idx % (D / 4u)) * 4u;
            half4 qv = half4(0.0h);
            if (r < GQA) {
                const float4 qf = *(const device float4*)(Q + ((ulong)qt * HQ + kv_h * GQA + r) * D + c4);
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
    constexpr uint SKV_U4 = (BK * KV_STRIDE * 2u) / 16u, SRED_U4 = (3u * 8u * BK * 4u) / 16u, SP_U4 = (8u * P_STRIDE * 2u) / 16u;
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup float* sRed0  = (threadgroup float*)(sArena + SKV_U4);
    threadgroup float* sRed1  = sRed0 + (8u * BK);
    threadgroup float* sRed2  = sRed0 + 2u * (8u * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint kr = tid >> 3, sub32 = tid & 7u;
    float row_max = -INFINITY, row_sum = 0.0f;
    for (uint vt = v_start; vt < v_end; ++vt) {
        if (vt > v_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        int tokv = -1;
$$
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S_part[N_K8];
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < N_K8; ++ki) S_part[ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 K_frag;
                simdgroup_load(K_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_part[ki], Q_reg[di], K_frag, S_part[ki]);
            }
        }
        if (sg > 0u) {
            threadgroup float* my_red = sRed0 + (sg - 1u) * (8u * BK);
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                const uint c = ki * 8u + fn;
                my_red[fm * BK + c + 0u] = S_part[ki].thread_elements()[0];
                my_red[fm * BK + c + 1u] = S_part[ki].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // V of the same rows over K
$
        }
        if (sg == 0u) {
            const uint r = fm;
            const bool q_ok = (r < GQA);
            float sc0[N_K8], sc1[N_K8];
            float rmax = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                const uint c = ki * 8u + fn;
                const uint idx0 = r * BK + c;
                const uint idx1 = idx0 + 1u;
                const bool ok0 = q_ok && sTok[c] >= 0;
                const bool ok1 = q_ok && sTok[c + 1u] >= 0;
                const float raw0 = S_part[ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                const float raw1 = S_part[ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                sc0[ki] = ok0 ? raw0 : -INFINITY;
                sc1[ki] = ok1 ? raw1 : -INFINITY;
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float alpha = sAlpha[fm];
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[di].thread_elements()[0] *= alpha;
                    O_acc[di].thread_elements()[1] *= alpha;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < N_K8; ++ki) {
            simdgroup_half8x8 P_frag;
            simdgroup_load(P_frag, sP + ki * 8u, P_STRIDE);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_half8x8 V_frag;
                simdgroup_load(V_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(O_acc[di], P_frag, V_frag, O_acc[di]);
            }
        }
    }
    if (v_end > v_start) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && fn == 0u) {   // 1/l through sRed0, free by now; the LSE of each row
        const uint r = fm;
        const bool valid_l = (row_sum > 0.0f && row_max > -INFINITY);
        sRed0[r] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && r < GQA)
            Part_LSE[((ulong)qt * HQ + kv_h * GQA + r) * p.num_splits + split_idx] = valid_l ? (row_max + log2(row_sum)) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = fm;
    if (r < GQA) {
        const uint qh = kv_h * GQA + r;
        const float inv_l = sRed0[r];
        if (p.num_splits == 1u) {
            const ulong row_off = ((ulong)qt * HQ + qh) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                const uint col = sg * D_SUB + di * 8u + fn;
                float v0 = O_acc[di].thread_elements()[0] * inv_l;
                float v1 = O_acc[di].thread_elements()[1] * inv_l;
                const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                v0 *= sigmoid(zv.x);
                v1 *= sigmoid(zv.y);
                *(device half2*)(Out_or_PartO + row_off + col) = clamp_h2(float2(v0, v1));
            }
        } else {
            device half* po_dst = Out_or_PartO + (((ulong)qt * HQ + qh) * p.num_splits + split_idx) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                const uint col = sg * D_SUB + di * 8u + fn;
                const float v0 = O_acc[di].thread_elements()[0] * inv_l;
                const float v1 = O_acc[di].thread_elements()[1] * inv_l;
                *(device half2*)(po_dst + col) = clamp_h2(float2(v0, v1));
            }
        }
    }
})K",
             name, s.Hq / s.Hkv, s.Hq, s.Hkv, s.compress, paged_init, paged_lookup, load_row('k'), load_row('v'));
}

Library qsa_library(const QsaShape& s, std::string* why_not) {
    if (!qsa_supported(s, why_not)) return {};
    Library out;
    out.kernels = {"q4_qsa_prep", "q4_qsa_score2", "q4_qsa_score8", "q4_qsa_topk", "q4_qsa_attn", "q4_qsa_topk_part", "q4_qsa_topk_merge"};
    out.source = join({prelude(), attn_structs(), qsa_structs(), qsa_prep(out.kernels[0], s), qsa_score(out.kernels[1], s, 2),
                       qsa_score(out.kernels[2], s, 8), qsa_topk(out.kernels[3], s, TopkStage::Whole), qsa_attn(out.kernels[4], s),
                       qsa_topk(out.kernels[5], s, TopkStage::Part), qsa_topk(out.kernels[6], s, TopkStage::Merge)},
                      "\n\n") +
                 "\n";
    return out;
}

}  // namespace kgen
