#include "qwen4_impl.hpp"

namespace q4m {

// ------------------------------------------------------------------------------------------------ weights
GdnWeights load_gdn(const mi::SafetensorsStore& st, const std::string& prefix) {
    GdnWeights w;
    w.qkv = load_q4w(st, prefix + ".in_proj_qkv");
    w.z = load_q4w(st, prefix + ".in_proj_z");
    w.a = load_q4w(st, prefix + ".in_proj_a");
    w.b = load_q4w(st, prefix + ".in_proj_b");
    w.out = load_q4w(st, prefix + ".out_proj");
    w.conv_w = st.get(prefix + ".conv1d.weight");
    w.A_log = st.get(prefix + ".A_log");
    w.dt_bias = st.get(prefix + ".dt_bias");
    w.norm = st.get(prefix + ".norm.weight");
    for (const mi::TensorView* t : {&w.conv_w, &w.A_log, &w.dt_bias, &w.norm})
        if (t->dtype != mi::DType::BF16) throw std::runtime_error(prefix + ": conv1d, A_log, dt_bias and norm must be bf16");
    return w;
}

AttnWeights load_attn(const mi::SafetensorsStore& st, const std::string& prefix) {
    AttnWeights w;
    w.q = load_q4w(st, prefix + ".q_proj");
    w.k = load_q4w(st, prefix + ".k_proj");
    w.v = load_q4w(st, prefix + ".v_proj");
    w.o = load_q4w(st, prefix + ".o_proj");
    w.q_norm = st.get(prefix + ".q_norm.weight");
    w.k_norm = st.get(prefix + ".k_norm.weight");
    if (w.q_norm.dtype != mi::DType::BF16 || w.k_norm.dtype != mi::DType::BF16)
        throw std::runtime_error(prefix + ": q_norm and k_norm must be bf16");
    return w;
}

// ------------------------------------------------------------------------------------------------ branches
struct Branches::Impl {
    id<MTLDevice> dev = nil;
    BranchDims d;
    uint32_t gpu_cores = 16;
    double bw_gbs = 200.0;
    mi::blocks::LinearExec lin_exec;
    mi::blocks::GdnExec gdn_exec;
    mi::blocks::AttnExec attn_exec;
    mi::PlacementArena scratch_arena;
    id ab8 = nil, ab16 = nil, head_max = nil, head_mma8 = nil, head_mma16 = nil, head_mma32 = nil, head_t288_max = nil, argmax2 = nil, copy = nil;
    __strong id head_rows_m[5] = {};   // MR in {2, 3, 4, 8, 16}
    uint32_t head_n = 0, head_k = 0;
    // Decode: fused GDN core (M <= kDecodeRows), output projections with HC inject, and fused multi-segment input GEMVs.
    id gdn_core_m1 = nil, gdn_core = nil, gdn_core_m16 = nil, gdn_core_512_p1 = nil, gdn_core_512_p2 = nil, gdn_commit_path = nil;
    id gdn_in[3] = {}, attn_in3[3] = {}, attn_in_dense[3] = {}, attn_in_sparse[3] = {};            // [0=a1, 1=a2, 2=a16]
    id attn_dec = nil, attn_dec_m2 = nil, attn_prep = nil, attn_prep_tree = nil;
    uint32_t gdn_core_tg = 32u * kQ4dGdnSg;
    id gdn_in_m2[3] = {}, attn_in3_m2[3] = {}, attn_in_dense_m2[3] = {}, attn_in_sparse_m2[3] = {};   // M = 2 fused input GEMV [0=a1, 1=a2, 2=a16]
    id gdn_in_m8[2] = {}, attn_in3_m8[2] = {}, attn_in_dense_m8[2] = {}, attn_in_sparse_m8[2] = {};   // M = 3..8 fused register-MMA input
    id gdn_in_t288_m8 = nil, attn_in3_t288_m8 = nil, attn_in_dense_t288_m8 = nil, attn_in_sparse_t288_m8 = nil; // Tile288 M=3..8
    id gdn_in_t288_m16 = nil, attn_in3_t288_m16 = nil, attn_in_dense_t288_m16 = nil, attn_in_sparse_t288_m16 = nil; // Tile288 M=9..32
    id gdn_in_t320_m8 = nil, attn_in3_t320_m8 = nil, attn_in_dense_t320_m8 = nil, attn_in_sparse_t320_m8 = nil; // Tile320 M=3..8
    id gdn_in_t320_m16 = nil, attn_in3_t320_m16 = nil, attn_in_dense_t320_m16 = nil, attn_in_sparse_t320_m16 = nil; // Tile320 M=9..16
    id gdn_in_t320_m24 = nil, attn_in3_t320_m24 = nil, attn_in_dense_t320_m24 = nil, attn_in_sparse_t320_m24 = nil; // Tile320 M=17..24
    id gdn_in_t320_m32 = nil, attn_in3_t320_m32 = nil, attn_in_dense_t320_m32 = nil, attn_in_sparse_t320_m32 = nil; // Tile320 M=25..32
    uint32_t gdn_in_m8_bn = 32u, attn_in3_m8_bn = 32u, attn_in_qsa_m8_bn = 32u;
    id kv_copy_page = nil, kv_paged_transfer = nil, kv_compact_path = nil;   // paged KV COW, MICACHE3, and tree compaction
    uint32_t g1_r = kG1R, g1_nsg = kG1NSG;
    struct OutInjSet {
        uint32_t k = 0;
        __strong id pso1[3] = {};       // [0=a1, 1=a2, 2=a16]
        __strong id pso_m[3][3] = {};   // [0=a1, 1=a2, 2=a16][MR in {2, 3, 8}] (128-thread fallback)
        __strong id pso_m8[2] = {};     // [aligned16] M = 3..8 register-MMA with fused HC inject
        __strong id pso_t288_m8 = nil;  // M = 3..8 slab-major Tile288 register-MMA with fused HC inject (TN=1, KS=4)
        __strong id pso_t288_m16 = nil; // M = 9..32 slab-major Tile288 register-MMA with fused HC inject (TN=2, KS=4)
        __strong id pso_t320_m8 = nil;  // M = 3..8 slab-major Tile320 register-MMA with fused HC inject (TN=1, KS=4)
        __strong id pso_t320_m16 = nil;     // M = 9..16 slab-major Tile320 register-MMA with fused HC inject (TN=1, KS=4)
        __strong id pso_t320_m16_tn2 = nil; // M = 9..16/25..32 slab-major Tile320 register-MMA with fused HC inject (TN=2, KS=4)
        __strong id pso_t320_m16_tn2_ks8 = nil; // M = 9..16/25..32 slab-major Tile320 register-MMA with fused HC inject (TN=2, KS=8)
        __strong id pso_t320_m24_tn2_ks8 = nil; // M = 17..24 slab-major Tile320 register-MMA with fused HC inject (TN=2, KS=8)
        __strong id pso_t320_m32 = nil;         // M = 17..32 slab-major Tile320 register-MMA with fused HC inject (TN=1, KS=4)
        uint32_t m8_bn = 16u;
    };
    static bool q4_a16(const Q4W& w) {
        return (w.w.offset & 15u) == 0u && ((w.in >> 3u) & 3u) == 0u &&
               (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u;
    }
    static bool q4_a2(const Q4W& w) {
        return (w.w.offset & 1u) == 0u && ((w.in >> 3u) & 3u) == 0u &&
               (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u;
    }
    static constexpr uint32_t kOutInjMr[3] = {2, 3, 8};
    static constexpr uint32_t kHeadRowsMr[5] = {2, 3, 4, 8, 16};
    static uint32_t head_bucket(uint32_t M) { return (M <= 2u) ? 0u : (M <= 3u ? 1u : (M <= 4u ? 2u : (M <= 8u ? 3u : 4u))); }
    uint32_t out_inj_n = 0;
    std::vector<OutInjSet> out_inj;   // (in features, pipelines): Hv Dv (GDN out_proj) and Hq Dh (o_proj)
    id tr_h2h = nil, tr_h2f = nil;   // kgen_ane transposes between token-major rows and the ANE's [channel][token] planes
    // Scratch. The attention buffers alias recurrent ones: the two branches never run at the same time.
    id qkv = nil, z = nil, a = nil, b = nil, qkvc = nil, q = nil, k = nil, g = nil, beta = nil, yg = nil, gn = nil;
    id split_o = nil, split_lse = nil, parts = nil, dummy = nil, wy_decay = nil, dag_masks = nil;
    mutable Qsa qsa;   // keeps scratch and pipelines; encode_* run from const paths
    bool has_qsa = false;

    // LM head on M <= kVerifyRows rows (head_mma_max for M = 2..8, gemv_rows otherwise, then argmax2 per row).
    void head_rows_impl(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits, size_t logits_off,
                        id argmax_out, size_t argmax_off, uint32_t M, uint32_t parts_row0, bool write_logits) const {
        if ((head_max == nil && head_mma8 == nil && head_rows_m[0] == nil) || head.out != head_n || head.in != head_k)
            throw std::runtime_error("qwen4: the LM head kernels were not generated for this weight");
        if (parts_row0 + M > kVerifyRows) throw std::runtime_error("qwen4: LM head rows past the argmax scratch");
        const bool use_sb = head.tile.valid() && ((head.bits == 6u && head.tile_bits == 6u) ||
                                                  (head.bits == 4u && head.tile_bits == 4u));
        const bool use_q4_g32 = (!use_sb && head.bits == 4u && head.group_size == 32u);
        const bool use_q8_m16 = (!use_sb && head.bits == 8u && head_mma16 != nil);
        const bool use_t288 = (!use_sb && M >= 2u && M <= 8u && head.tile.valid() && head.bits == 4u && head.group_size == 64u && head_t288_max != nil);
        const bool use_mma32 = (!use_sb && !use_q8_m16 && M >= 17u && M <= 32u && head_mma32 != nil);
        const bool use_mma16 = (!use_mma32 && M >= 9u && M <= ((use_sb || use_q4_g32 || use_q8_m16) ? 32u : 16u) && head_mma16 != nil);
        const bool use_mma8 = use_t288 || (!use_mma32 && !use_mma16 && M >= 2u && M <= 8u && head_mma8 != nil);
        const bool use_mma = use_mma32 || use_mma16 || use_mma8;
        const uint32_t n_tg = use_mma32 ? ceil_div(head.out, 16u) : (use_mma ? ceil_div(head.out, 32u) : ceil_div(head.out, 8u));
        const uint32_t grid_y = use_mma16 ? ceil_div(M, 16u) : 1u;
        const size_t parts_off = size_t(parts_row0) * ceil_div(head.out, 8u) * 8u;   // ArgmaxOut is 8 bytes
        const QmmParams qp{M, head.out, head.in, write_logits ? 0u : 1u};
        if (use_sb) {
            id pso = use_mma16 ? head_mma16 : (use_mma8 ? head_mma8 : head_max);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {head.tile, {x, x_off}, {logits, logits_off}, {parts, parts_off}});
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, grid_y, 1)
                threadsPerThreadgroup:use_mma ? MTLSizeMake(256, 1, 1) : MTLSizeMake(32, 4, 1)];
        } else if (use_t288) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)head_t288_max];
            bind_buffers(enc, {head.tile, {x, x_off}, {logits, logits_off}, {parts, parts_off}});
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            id pso = use_mma32 ? head_mma32 : (use_mma16 ? head_mma16 : (use_mma8 ? head_mma8 : ((M == 1u) ? head_max : head_rows_m[head_bucket(M)])));
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {head.w, head.s, head.b, {x, x_off}, {logits, logits_off}, {parts, parts_off}});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, grid_y, 1)
                threadsPerThreadgroup:use_mma ? MTLSizeMake(256, 1, 1) : MTLSizeMake(32, 4, 1)];
        }
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)argmax2];
        bind_buffers(enc, {{parts, parts_off}, {argmax_out, argmax_off}});
        [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    id row_stage = nil;   // encode_attn_rows: the core output of each row, half [kDecodeRows, Hq Dh]

    // Fused GDN input projection (qkv, z, a, b in one dispatch) of M <= kDecodeRows rows, as encode_gdn's decode path.
    // Returns false (nothing recorded) when the fused kernels are missing.
    bool gdn_in_rows(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, id x, uint32_t M) const {
        if (!(M <= kDecodeRows && ((M <= 2u && gdn_in[0] != nil) || (M >= 3u && gdn_in_m8[0] != nil)))) return false;
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        const bool all_a16 = q4_a16(w.qkv) && q4_a16(w.z) && q4_a16(w.a) && q4_a16(w.b);
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((q4_a2(w.qkv) && q4_a2(w.z) && q4_a2(w.a) && q4_a2(w.b)) ? 1 : 0);
        const bool all_tile_g32 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 32u && w.z.group_size == 32u && w.a.group_size == 32u && w.b.group_size == 32u;
        const bool all_tile_g64 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 64u && w.z.group_size == 64u && w.a.group_size == 64u && w.b.group_size == 64u;
        const QmmParams qp{M, total_n, d.D, 0u};
        if (M <= 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(M == 1u ? gdn_in[tier] : gdn_in_m2[tier])];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv, z, a, b});
            if (M == 2u) [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
        } else if (M >= 17u && M <= 24u && gdn_in_t320_m24 != nil && all_tile_g32) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_t320_m24];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv, z, a, b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && gdn_in_t320_m16 != nil && all_tile_g32) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_t320_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv, z, a, b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (gdn_in_t320_m8 != nil && all_tile_g32) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_t320_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv, z, a, b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && gdn_in_t288_m16 != nil && all_tile_g64) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_t288_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv, z, a, b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (gdn_in_t288_m8 != nil && all_tile_g64) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_t288_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv, z, a, b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_m8[al]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv, z, a, b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / gdn_in_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return true;
    }

    // Fused attention input projection (q, k, v and, with the QSA indexer, its full (sparse) or key-only projection) of
    // M <= kDecodeRows rows, as encode_attn's decode path. Returns false (nothing recorded) when the kernels are missing.
    bool attn_in_rows(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, id x, uint32_t M, bool has_idx, bool sparse) const {
        const bool m2 = (M <= 2u) && ((has_idx && attn_in_dense[0] != nil && attn_in_sparse[0] != nil) || (!has_idx && attn_in3[0] != nil));
        const bool m8 = (M >= 3u && M <= kDecodeRows) &&
                        ((has_idx && attn_in_dense_m8[0] != nil && attn_in_sparse_m8[0] != nil) || (!has_idx && attn_in3_m8[0] != nil));
        if (!m2 && !m8) return false;
        id qp = qkv, kp = q, vp = k;
        const Q4W& iw = has_idx ? (sparse ? w.idx.proj : w.idx.proj_k) : w.v;
        const uint32_t total_n = w.q.out + w.k.out + w.v.out + (has_idx ? iw.out : 0u);
        const bool all_a16 = q4_a16(w.q) && q4_a16(w.k) && q4_a16(w.v) && (!has_idx || q4_a16(iw));
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((q4_a2(w.q) && q4_a2(w.k) && q4_a2(w.v) && (!has_idx || q4_a2(iw))) ? 1 : 0);
        const bool tile_g32 = w.q.tile.valid() && w.k.tile.valid() && w.v.tile.valid() && (!has_idx || iw.tile.valid()) &&
                              w.q.group_size == 32u && w.k.group_size == 32u && w.v.group_size == 32u && (!has_idx || iw.group_size == 32u);
        const bool tile_g64 = w.q.tile.valid() && w.k.tile.valid() && w.v.tile.valid() && (!has_idx || iw.tile.valid()) &&
                              w.q.group_size == 64u && w.k.group_size == 64u && w.v.group_size == 64u && (!has_idx || iw.group_size == 64u);
        id proj = has_idx ? qsa.proj() : dummy;
        const QmmParams qpm{M, total_n, d.D, 0u};
        if (M <= 2u) {
            id pso = has_idx ? (sparse ? (M == 1u ? attn_in_sparse[tier] : attn_in_sparse_m2[tier])
                                   : (M == 1u ? attn_in_dense[tier] : attn_in_dense_m2[tier]))
                         : (M == 1u ? attn_in3[tier] : attn_in3_m2[tier]);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b, x, qp, kp, vp, proj});
            if (M == 2u) [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
            return true;
        }
        id t320_m24 = has_idx ? (sparse ? attn_in_sparse_t320_m24 : attn_in_dense_t320_m24) : attn_in3_t320_m24;
        id t320_m16 = has_idx ? (sparse ? attn_in_sparse_t320_m16 : attn_in_dense_t320_m16) : attn_in3_t320_m16;
        id t320 = has_idx ? (sparse ? attn_in_sparse_t320_m8 : attn_in_dense_t320_m8) : attn_in3_t320_m8;
        id t288_m16 = has_idx ? (sparse ? attn_in_sparse_t288_m16 : attn_in_dense_t288_m16) : attn_in3_t288_m16;
        id t288 = has_idx ? (sparse ? attn_in_sparse_t288_m8 : attn_in_dense_t288_m8) : attn_in3_t288_m8;
        const Q4W& tw = has_idx ? iw : w.v;
        if (M >= 17u && M <= 24u && t320_m24 != nil && tile_g32) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)t320_m24];
            bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, tw.tile, x, qp, kp, vp, proj});
            [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        if ((M >= 9u && t320_m16 != nil && tile_g32) || (t320 != nil && tile_g32) ||
            (M >= 9u && t288_m16 != nil && tile_g64) || (t288 != nil && tile_g64)) {
            const bool use16 = M >= 9u && t320_m16 != nil && tile_g32;
            const bool use320 = !use16 && t320 != nil && tile_g32;
            const bool use288_16 = !use16 && !use320 && M >= 9u && t288_m16 != nil && tile_g64;
            id pso_t = use16 ? t320_m16 : (use320 ? t320 : (use288_16 ? t288_m16 : t288));
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_t];
            bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, tw.tile, x, qp, kp, vp, proj});
            [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / ((use16 || use320) ? 16u : 32u),
                                                  ceil_div(M, (use16 || use288_16) ? 16u : 8u), 1)
                threadsPerThreadgroup:MTLSizeMake(use288_16 ? 128u : 256u, 1, 1)];
            return true;
        }
        id pso = has_idx ? (sparse ? attn_in_sparse_m8[al] : attn_in_dense_m8[al]) : attn_in3_m8[al];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, tw.w, tw.s, tw.b, x, qp, kp, vp, proj});
        [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(total_n / (has_idx ? attn_in_qsa_m8_bn : attn_in3_m8_bn), ceil_div(M, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    id buffer(size_t bytes, bool shared = false) {
        id buf = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:(shared ? MTLResourceStorageModeShared
                                                                                       : MTLResourceStorageModePrivate)];
        if (buf == nil) throw std::runtime_error("qwen4: buffer allocation of " + std::to_string(bytes) + " bytes failed");
        return buf;
    }
};

Branches::Branches() : impl_(std::make_unique<Impl>()) {}
Branches::~Branches() = default;
const BranchDims& Branches::dims() const { return impl_->d; }
id Branches::scratch_heap() const { return impl_->scratch_arena.heap(); }

void Branches::init(id<MTLDevice> dev, const BranchDims& d, const std::vector<const Q4W*>& linears, const Q4W* head,
                    int gpu_cores, double bw_gbs, mi::MetalContext* opt_ctx) {
    Impl& I = *impl_;
    I.dev = dev;
    I.d = d;
    I.gpu_cores = static_cast<uint32_t>(std::max(1, gpu_cores));
    I.bw_gbs = bw_gbs;
    if (d.conv_kernel != 4) throw std::runtime_error("qwen4: the GDN templates need linear_conv_kernel_dim 4");
    if (d.Dh != 256 || d.rotary_dim % 64 != 0 || d.rotary_dim > d.Dh || d.Hkv == 0 || d.Hq % d.Hkv != 0)
        throw std::runtime_error("qwen4: the attention templates need head_dim 256, rotary_dim a multiple of 64 and Hq % Hkv == 0");
    if (d.kv_bits != 16u && d.kv_bits != 8u && d.kv_bits != 4u)
        throw std::runtime_error("qwen4: unsupported kv_bits (expected 16, 8, or 4)");
    if (!d.paged_kv && d.kv_bits != 16u)
        throw std::runtime_error("qwen4: flat KV cache supports 16-bit only (enable paged_kv for 8-bit or 4-bit)");
    if (d.max_rows == 0 || d.max_rows % 64u != 0 || (!d.paged_kv && d.kv_capacity == 0))
        throw std::runtime_error("qwen4: max_rows must be a positive multiple of 64 and kv_capacity positive");
    const auto t0 = std::chrono::steady_clock::now();

    // Linear sets (store epilogue), LM head 1-row argmax, row copy via offline tfc_linear_m30.metallib.
    constexpr uint32_t roles = (1u << mi::LIN2_ST) | (1u << mi::LIN8_ST) |
                               (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    std::vector<mi::LinearShape> shapes;
    bool any_tiled = false;
    auto raw_aligned16 = [](const Q4W& w) -> bool {
        return (w.w.offset & 15u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u && (w.in & 31u) == 0u;
    };
    for (const Q4W* w : linears) {
        if (w == nullptr || w->out == 0) continue;
        if (w->experts != 0) throw std::runtime_error("qwen4: Branches::init takes plain matrices, not stacked experts");
        if (w->tile.valid()) any_tiled = true;
        std::string why;
        if (!mi::linear_supported(w->out, w->in, &why)) continue;   // the a/b projections (out = Hv) have their own kernels
        const bool al = raw_aligned16(*w);
        bool have = false;
        for (const auto& s : shapes) have = have || (s.N == w->out && s.K == w->in && s.a16 == al && s.group_size == w->group_size);
        if (!have) shapes.push_back(mi::LinearShape{w->out, w->in, al, roles, w->group_size});
        if (w->tile.valid() && w->group_size == 64u && !al) {
            bool have_t = false;
            for (const auto& s : shapes) have_t = have_t || (s.N == w->out && s.K == w->in && s.a16 == true && s.group_size == 64u);
            if (!have_t) shapes.push_back(mi::LinearShape{w->out, w->in, true, roles, 64u});
        }
    }
    if (head != nullptr) {
        if (head->in != d.D || head->out % 8u != 0u) throw std::runtime_error("qwen4: lm_head must be [V, hidden] with V % 8 == 0");
        I.head_n = head->out;
        I.head_k = head->in;
    }

    // Validate recurrent and attention decode shapes for offline tfc_gdn_m30 / tfc_q4dec_m30 metallibs.
    if (!(d.Hk > 0 && d.Hv > 0 && d.Hv % d.Hk == 0 && d.Dk == 128 && d.Dv == 128 && d.conv_kernel == 4)) {
        throw std::runtime_error("qwen4: GDN requires Hv % Hk == 0, Dk == Dv == 128 and conv_kernel == 4");
    }
    if (!(d.Dh == 256 && d.Hkv > 0 && d.Hq % d.Hkv == 0 && (d.Hq / d.Hkv) <= 32 &&
          (d.kv_bits == 16u || d.kv_bits == 8u || d.kv_bits == 4u) && (d.paged_kv || d.kv_bits == 16u))) {
        throw std::runtime_error("qwen4: attention decode requires Dh == 256, GQA <= 32, kv_bits in {16, 8, 4}");
    }

    I.out_inj_n = d.D;
    std::vector<uint32_t> inj_k = {d.Hv * d.Dv};
    if (d.Hq * d.Dh != d.Hv * d.Dv) inj_k.push_back(d.Hq * d.Dh);

    auto pick_seg_tn = [](const std::vector<uint32_t>& segs, uint32_t K) -> uint32_t {
        if (K % 64u != 0u) return 0u;
        for (uint32_t tn : {4u, 2u, 1u}) {
            bool ok = true;
            for (uint32_t n : segs) ok = ok && (n > 0u && (n % (8u * tn) == 0u));
            if (ok) return tn;
        }
        return 0u;
    };
    const uint32_t g1_blk = I.g1_r * I.g1_nsg;
    const bool has_gdn_in = (d.C() % g1_blk == 0u && (d.Hv * d.Dv) % g1_blk == 0u && d.Hv % g1_blk == 0u);
    const std::vector<uint32_t> gdn_segs = {d.C(), d.Hv * d.Dv, d.Hv, d.Hv};
    const uint32_t gdn_m8_tn = pick_seg_tn(gdn_segs, d.D);
    if (gdn_m8_tn > 0u) I.gdn_in_m8_bn = 8u * gdn_m8_tn;

    const uint32_t qn = 2u * d.Hq * d.Dh, kvn = d.Hkv * d.Dh;
    const bool has_attn_in3 = (qn % g1_blk == 0u && kvn % g1_blk == 0u);
    const std::vector<uint32_t> attn3_segs = {qn, kvn, kvn};
    const uint32_t attn3_m8_tn = pick_seg_tn(attn3_segs, d.D);
    if (attn3_m8_tn > 0u) I.attn_in3_m8_bn = 8u * attn3_m8_tn;

    const bool has_attn_in_qsa = has_attn_in3 && d.qsa && (d.qsa_dims.ID % g1_blk == 0u) &&
                                 (((d.qsa_dims.IH + 1u) * d.qsa_dims.ID) % g1_blk == 0u);
    const std::vector<uint32_t> attn_dense_segs = {qn, kvn, kvn, d.qsa ? d.qsa_dims.ID : 0u};
    const std::vector<uint32_t> attn_sparse_segs = {qn, kvn, kvn, d.qsa ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : 0u};
    const uint32_t attn_qsa_m8_tn = d.qsa ? std::min(pick_seg_tn(attn_dense_segs, d.D), pick_seg_tn(attn_sparse_segs, d.D)) : 0u;
    if (attn_qsa_m8_tn > 0u) I.attn_in_qsa_m8_bn = 8u * attn_qsa_m8_tn;

    mi::blocks::LinearExecConfig lin_cfg;
    lin_cfg.cache_tag = "tfc_qwen4";
    lin_cfg.enable_metal4_nax = (opt_ctx != nullptr) && (d.q4_group_size == 64u);
    lin_cfg.enable_q4d_gemv1 = true;
    lin_cfg.enable_tile_q4 = any_tiled && (d.q4_group_size == 64u);
    lin_cfg.q4d_g1_r = I.g1_r;
    lin_cfg.q4d_g1_nsg = I.g1_nsg;
    lin_cfg.imm_mask = 0x7u;
    lin_cfg.tg_mult32 = true;
    lin_cfg.group_size = d.q4_group_size;
    I.lin_exec.init(dev, shapes, {}, lin_cfg, opt_ctx);

    mi::blocks::GdnExecConfig gdn_cfg;
    gdn_cfg.Hk = d.Hk;
    gdn_cfg.Hv = d.Hv;
    gdn_cfg.Dk = d.Dk;
    gdn_cfg.Dv = d.Dv;
    gdn_cfg.gate_sigmoid = d.gate_sigmoid;
    gdn_cfg.state_f32 = true;
    gdn_cfg.need_f16_path = false;
    gdn_cfg.need_f32_path = true;
    gdn_cfg.need_wy = true;
    gdn_cfg.need_tree_commit = false;
    gdn_cfg.need_tree_m32 = true;
    gdn_cfg.cache_tag = "tfc_qwen4";
    I.gdn_exec.init(dev, gdn_cfg);

    mi::blocks::AttnExecConfig attn_cfg;
    attn_cfg.Hq = d.Hq;
    attn_cfg.Hkv = d.Hkv;
    attn_cfg.Dh = d.Dh;
    attn_cfg.kv_bits = d.kv_bits;
    attn_cfg.enable_p1_scalar = false;
    attn_cfg.enable_p1_2d = true;
    attn_cfg.enable_prep = true;
    attn_cfg.paged_kv = d.paged_kv;
    attn_cfg.cache_tag = "tfc_qwen4";
    I.attn_exec.init(dev, attn_cfg);

    @autoreleasepool {
        id<MTLLibrary> tfc_lin_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (tfc_lin_lib == nil) throw std::runtime_error("qwen4: embedded tfc_linear_m30.metallib unavailable");
        id<MTLLibrary> tfc_head_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
        if (tfc_head_lib == nil) throw std::runtime_error("qwen4: embedded tfc_head_m30.metallib unavailable");
        std::vector<std::pair<uint32_t, uint32_t>> ab_u32 = {{mi::fc::FC_DIM_N, d.Hv}, {mi::fc::FC_DIM_K, d.D}};
        if (d.q4_group_size != 64u) ab_u32.emplace_back(mi::fc::FC_GROUP_SIZE, d.q4_group_size);
        I.ab8 = make_tfc_pipeline(dev, tfc_head_lib, "tfc_ab_proj8", ab_u32, {}, 0x3Fu, true);
        I.ab16 = make_tfc_pipeline(dev, tfc_head_lib, "tfc_ab_proj16", ab_u32, {}, 0x3Fu, true);
        I.argmax2 = make_pipeline(dev, tfc_head_lib, "tfc_argmax2", 0x0u);
        I.copy = make_pipeline(dev, tfc_lin_lib, "tfc_copy_f32", 0x0u, /*tg_mult32=*/false);
        id<MTLLibrary> tfc_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
        if (tfc_lib == nil) throw std::runtime_error("qwen4: embedded tfc_ops_m30.metallib unavailable");
        I.tr_h2h = make_pipeline(dev, tfc_lib, "tfc_ane_transpose_f16_f16", 0x0u);
        I.tr_h2f = make_pipeline(dev, tfc_lib, "tfc_ane_transpose_f16_f32", 0x0u);
        if (head != nullptr) {
            const bool head_a16 = raw_aligned16(*head);
            const bool head_a2 = !head_a16 && (head->w.offset & 1u) == 0u &&
                                 (head->s.offset & 1u) == 0u && (head->b.offset & 1u) == 0u && (head->in & 31u) == 0u;
            std::vector<std::pair<uint32_t, uint32_t>> head_u32 = {
                {mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}
            };
            if (head->group_size != 64u) head_u32.emplace_back(mi::fc::FC_GROUP_SIZE, head->group_size);
            if (head->tile.valid() && ((head->bits == 6u && head->tile_bits == 6u) ||
                                       (head->bits == 4u && head->tile_bits == 4u))) {
                const bool is_q6 = (head->bits == 6u);
                I.head_max = make_tfc_pipeline(
                    dev, tfc_head_lib, is_q6 ? "tfc_head_q6_gemv1_argmax" : "tfc_head_q4sb_gemv1_argmax", head_u32, {}, 0x1u, true);
                if (head->in % 256u == 0u) {
                    I.head_mma8 = make_tfc_pipeline(
                        dev, tfc_head_lib, is_q6 ? "tfc_head_q6_mma_max" : "tfc_head_q4sb_mma_max", head_u32, {}, 0x1u, true);
                    I.head_mma16 = make_tfc_pipeline(
                        dev, tfc_head_lib, is_q6 ? "tfc_head_q6_mma16_max" : "tfc_head_q4sb_mma16_max", head_u32, {}, 0x1u, true);
                    if (I.head_mma16 != nil && [(id<MTLComputePipelineState>)I.head_mma16 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma16 = nil;
                }
            } else if (head->bits == 8u) {
                I.head_max = make_tfc_pipeline(
                    dev, tfc_head_lib, head_a2 ? "tfc_head_q8_gemv1_argmax_a2" : "tfc_head_q8_gemv1_argmax", head_u32,
                    {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                if (head->in % 64u == 0u) {
                    I.head_mma8 = make_tfc_pipeline(
                        dev, tfc_head_lib, head_a2 ? "tfc_head_q8_mma_max_a2" : "tfc_head_q8_mma_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    I.head_mma16 = make_tfc_pipeline(
                        dev, tfc_head_lib, head_a2 ? "tfc_head_q8_mma16_max_a2" : "tfc_head_q8_mma16_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    if (I.head_mma16 != nil && [(id<MTLComputePipelineState>)I.head_mma16 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma16 = nil;
                    I.head_mma32 = make_tfc_pipeline(
                        dev, tfc_head_lib, head_a2 ? "tfc_head_q8_mma32_max_a2" : "tfc_head_q8_mma32_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    if (I.head_mma32 != nil && [(id<MTLComputePipelineState>)I.head_mma32 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma32 = nil;
                }
            } else {
                I.head_max = make_tfc_pipeline(
                    dev, tfc_lin_lib, "tfc_lin_gemv1_argmax", head_u32, {}, 0x7u, true);
                if (head->group_size == 32u && head->in % 64u == 0u) {
                    if (head->out % 32u == 0u) {
                        I.head_mma8 = make_tfc_pipeline(
                            dev, tfc_head_lib, "tfc_head_mma_max", head_u32,
                            {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    }
                    I.head_mma16 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_q4_g32_mma16_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    if (I.head_mma16 != nil && [(id<MTLComputePipelineState>)I.head_mma16 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma16 = nil;
                    I.head_mma32 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_q4_g32_mma32_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    if (I.head_mma32 != nil && [(id<MTLComputePipelineState>)I.head_mma32 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma32 = nil;
                } else if (head->out % 32u == 0u && head->in % 64u == 0u) {
                    I.head_mma8 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_mma_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    I.head_mma16 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_mma16_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    if (I.head_mma16 != nil && [(id<MTLComputePipelineState>)I.head_mma16 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma16 = nil;
                    I.head_mma32 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_mma32_max", head_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                    if (I.head_mma32 != nil && [(id<MTLComputePipelineState>)I.head_mma32 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma32 = nil;
                    if (head->tile.valid() && head->group_size == 64u) {
                        I.head_t288_max = make_tfc_pipeline(
                            dev, tfc_head_lib, "tfc_head_t288_max",
                            {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}},
                            {}, 0x1u, true);
                        if ([(id<MTLComputePipelineState>)I.head_t288_max maxTotalThreadsPerThreadgroup] < 256u)
                            I.head_t288_max = nil;
                    }
                }
                std::vector<std::pair<uint32_t, uint32_t>> head_rows_u32 = {
                    {mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}, {mi::fc::FC_EPILOGUE, 1u}
                };
                if (head->group_size != 64u) head_rows_u32.emplace_back(mi::fc::FC_GROUP_SIZE, head->group_size);
                for (uint32_t bi = 0; bi < 5u; ++bi) {
                    const uint32_t mr = Impl::kHeadRowsMr[bi];
                    I.head_rows_m[bi] = make_tfc_pipeline(
                        dev, tfc_lib, "tfc_gemv_q4_m" + std::to_string(mr), head_rows_u32,
                        {{mi::fc::FC_ALIGNED16, head_a16}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_SKIP_LOGITS, false}},
                        0x7u, true);
                }
            }
        }

        id<MTLLibrary> q4d_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
        if (q4d_lib == nil) throw std::runtime_error("qwen4: embedded tfc_q4dec_m30.metallib unavailable");
        const std::vector<std::pair<uint32_t, uint32_t>> gdn_dec_u32 = {
            {mi::fc::FC_GDN_HK, d.Hk}, {mi::fc::FC_GDN_HV, d.Hv}
        };
        const std::vector<std::pair<uint32_t, bool>> gdn_dec_bool = {
            {mi::fc::FC_GATE_SIGMOID, d.gate_sigmoid}
        };
        I.gdn_core = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_m8", gdn_dec_u32, gdn_dec_bool, 0x04C2u, true);
        I.gdn_core_m1 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_m1", gdn_dec_u32, gdn_dec_bool, 0x04C2u, true);
        I.gdn_core_m16 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_m16", gdn_dec_u32, gdn_dec_bool, 0x04C2u, true);
        I.gdn_core_tg = 32u * kQ4dGdnSg;
        const bool force_gdn_512 = (std::getenv("MOMETAL_QWEN4_GDN_512") != nullptr);
        if (force_gdn_512 || [(id<MTLComputePipelineState>)I.gdn_core maxTotalThreadsPerThreadgroup] < I.gdn_core_tg) {
            I.gdn_core = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_512", gdn_dec_u32, gdn_dec_bool, 0x04C2u, true);
            I.gdn_core_m1 = nil;
            I.gdn_core_m16 = nil;
            I.gdn_core_512_p1 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_512_p1", gdn_dec_u32, {}, 0x00C2u, true);
            I.gdn_core_512_p2 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_512_p2", gdn_dec_u32, gdn_dec_bool, 0x0004u, true);
            I.gdn_core_tg = 32u * kQ4dGdnSgFallback;
        } else {
            if ([(id<MTLComputePipelineState>)I.gdn_core_m1 maxTotalThreadsPerThreadgroup] < I.gdn_core_tg)
                I.gdn_core_m1 = nil;
            if (I.gdn_core_m16 != nil && [(id<MTLComputePipelineState>)I.gdn_core_m16 maxTotalThreadsPerThreadgroup] < I.gdn_core_tg)
                I.gdn_core_m16 = nil;
        }
        I.gdn_commit_path = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_commit_path", gdn_dec_u32, {}, 0x0u, true);

        const std::vector<std::pair<uint32_t, uint32_t>> attn_dec_u32 = {
            {mi::fc::FC_NUM_Q_HEADS, d.Hq}, {mi::fc::FC_NUM_KV_HEADS, d.Hkv}, {mi::fc::FC_KV_BITS, d.kv_bits}
        };
        I.attn_dec    = make_tfc_pipeline(dev, q4d_lib, d.paged_kv ? "tfc_q4d_attn_dec_paged" : "tfc_q4d_attn_dec_flat",
                                          attn_dec_u32, {}, 0x0u, true);
        I.attn_dec_m2 = make_tfc_pipeline(dev, q4d_lib, d.paged_kv ? "tfc_q4d_attn_dec_m2_paged" : "tfc_q4d_attn_dec_m2_flat",
                                          attn_dec_u32, {}, 0x0u, true);
        const std::vector<std::pair<uint32_t, uint32_t>> attn_prep_u32 = {
            {mi::fc::FC_NUM_Q_HEADS, d.Hq}, {mi::fc::FC_NUM_KV_HEADS, d.Hkv}, {mi::fc::FC_KV_BITS, d.kv_bits},
            {mi::fc::FC_IDX_HEADS, d.qsa ? d.qsa_dims.IH : 0u}, {mi::fc::FC_IDX_COMPRESS, d.qsa ? d.qsa_dims.compress : 0u}
        };
        const char* prep_fn = d.paged_kv
            ? (d.bkeys_f16 ? "tfc_q4d_attn_prep_paged_f16" : "tfc_q4d_attn_prep_paged_f32")
            : (d.bkeys_f16 ? "tfc_q4d_attn_prep_flat_f16"  : "tfc_q4d_attn_prep_flat_f32");
        I.attn_prep = make_tfc_pipeline(dev, q4d_lib, prep_fn, attn_prep_u32, {}, 0x0C18u, true);
        const char* prep_tree_fn = d.paged_kv
            ? (d.bkeys_f16 ? "tfc_q4d_attn_prep_tree_paged_f16" : "tfc_q4d_attn_prep_tree_paged_f32")
            : (d.bkeys_f16 ? "tfc_q4d_attn_prep_tree_flat_f16"  : "tfc_q4d_attn_prep_tree_flat_f32");
        I.attn_prep_tree = make_tfc_pipeline(dev, q4d_lib, prep_tree_fn, attn_prep_u32, {}, 0x0418u, true);
        {
            const std::vector<std::pair<uint32_t, uint32_t>> kv_u32 = {
                {mi::fc::FC_NUM_KV_HEADS, d.Hkv}, {mi::fc::FC_KV_BITS, d.kv_bits}
            };
            const std::vector<std::pair<uint32_t, bool>> kv_bool = {{mi::fc::FC_BKEYS_F16, d.bkeys_f16}};
            if (d.paged_kv) {
                I.kv_copy_page      = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_kv_copy_page", kv_u32, kv_bool, 0x0u, true);
                I.kv_paged_transfer = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_kv_paged_transfer", kv_u32, kv_bool, 0x0u, true);
                I.kv_compact_path   = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_kv_compact_path_paged", kv_u32, {}, 0x2u, true);
            } else {
                I.kv_compact_path   = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_kv_compact_path_flat", kv_u32, {}, 0x0u, true);
            }
        }
        auto check_tg256 = [](__strong id& p) {
            if (p != nil && [(id<MTLComputePipelineState>)p maxTotalThreadsPerThreadgroup] < 256u) p = nil;
        };
        auto mk_seg = [&](const char* fn, uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t imm,
                          bool with_a16 = false, bool a16 = false) {
            std::vector<std::pair<uint32_t, uint32_t>> seg_u32 = {
                {mi::fc::FC_DIM_K, d.D},
                {mi::fc::FC_SEG_N0, n0}, {mi::fc::FC_SEG_N1, n1},
                {mi::fc::FC_SEG_N2, n2}, {mi::fc::FC_SEG_N3, n3}
            };
            if (d.q4_group_size != 64u) seg_u32.emplace_back(mi::fc::FC_GROUP_SIZE, d.q4_group_size);
            std::vector<std::pair<uint32_t, bool>> seg_b;
            if (with_a16) seg_b.emplace_back(mi::fc::FC_ALIGNED16, a16);
            return make_tfc_pipeline(dev, q4d_lib, fn, seg_u32, seg_b, imm, true);
        };
        auto seg_m8_fn = [](uint32_t tn) { return "tfc_q4d_seg4_m8_tn" + std::to_string(tn); };
        for (int tier = 0; tier < 3; ++tier) {
            const bool a16 = (tier == 2);
            const char* f_g4   = (tier == 1) ? "tfc_q4d_gemv4_a2"    : "tfc_q4d_gemv4";
            const char* f_g4m2 = (tier == 1) ? "tfc_q4d_gemv4_m2_a2" : "tfc_q4d_gemv4_m2";
            if (has_gdn_in) {
                I.gdn_in[tier]    = mk_seg(f_g4,   d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu, true, a16);
                I.gdn_in_m2[tier] = mk_seg(f_g4m2, d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu, true, a16);
            }
            if (has_attn_in3) {
                I.attn_in3[tier]    = mk_seg(f_g4,   qn, kvn, kvn, 0u, 0x0FFFu, true, a16);
                I.attn_in3_m2[tier] = mk_seg(f_g4m2, qn, kvn, kvn, 0u, 0x0FFFu, true, a16);
            }
            if (has_attn_in_qsa) {
                I.attn_in_dense[tier]     = mk_seg(f_g4,   qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu, true, a16);
                I.attn_in_sparse[tier]    = mk_seg(f_g4,   qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu, true, a16);
                I.attn_in_dense_m2[tier]  = mk_seg(f_g4m2, qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu, true, a16);
                I.attn_in_sparse_m2[tier] = mk_seg(f_g4m2, qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu, true, a16);
            }
        }
        for (int al = 0; al < 2; ++al) {
            const bool a16 = (al == 1);
            if (gdn_m8_tn > 0u) {
                I.gdn_in_m8[al] = mk_seg(seg_m8_fn(gdn_m8_tn).c_str(), d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu, true, a16);
                check_tg256(I.gdn_in_m8[al]);
            }
            if (attn3_m8_tn > 0u) {
                I.attn_in3_m8[al] = mk_seg(seg_m8_fn(attn3_m8_tn).c_str(), qn, kvn, kvn, 0u, 0x0FFFu, true, a16);
                check_tg256(I.attn_in3_m8[al]);
            }
            if (attn_qsa_m8_tn > 0u) {
                const std::string fn = seg_m8_fn(attn_qsa_m8_tn);
                I.attn_in_dense_m8[al]  = mk_seg(fn.c_str(), qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu, true, a16);
                I.attn_in_sparse_m8[al] = mk_seg(fn.c_str(), qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu, true, a16);
                check_tg256(I.attn_in_dense_m8[al]);
                check_tg256(I.attn_in_sparse_m8[al]);
            }
        }
        auto check_tg128 = [](__strong id& p) {
            if (p != nil && [(id<MTLComputePipelineState>)p maxTotalThreadsPerThreadgroup] < 128u) p = nil;
        };
        if (gdn_m8_tn == 4u && d.q4_group_size == 64u) {
            I.gdn_in_t288_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu);
            I.gdn_in_t288_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu);
            check_tg256(I.gdn_in_t288_m8);
            check_tg128(I.gdn_in_t288_m16);
        }
        if (attn3_m8_tn == 4u && d.q4_group_size == 64u) {
            I.attn_in3_t288_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, 0u, 0x000Fu);
            I.attn_in3_t288_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, 0u, 0x000Fu);
            check_tg256(I.attn_in3_t288_m8);
            check_tg128(I.attn_in3_t288_m16);
        }
        if (attn_qsa_m8_tn == 4u && d.q4_group_size == 64u) {
            I.attn_in_dense_t288_m8   = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu);
            I.attn_in_sparse_t288_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu);
            I.attn_in_dense_t288_m16  = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu);
            I.attn_in_sparse_t288_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu);
            check_tg256(I.attn_in_dense_t288_m8);
            check_tg256(I.attn_in_sparse_t288_m8);
            check_tg128(I.attn_in_dense_t288_m16);
            check_tg128(I.attn_in_sparse_t288_m16);
        }
        if (gdn_m8_tn == 4u && d.q4_group_size == 32u) {
            I.gdn_in_t320_m8  = mk_seg("tfc_q4d_seg4_t320_m8_tn2",      d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu);
            I.gdn_in_t320_m16 = mk_seg("tfc_q4d_seg4_t320_m16_tn2",     d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu);
            I.gdn_in_t320_m24 = mk_seg("tfc_q4d_seg4_t320_m24_tn2_ks8", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu);
            I.gdn_in_t320_m32 = mk_seg("tfc_q4d_seg4_t320_m32_tn2",     d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu);
            check_tg256(I.gdn_in_t320_m8);
            check_tg256(I.gdn_in_t320_m16);
            check_tg256(I.gdn_in_t320_m24);
            check_tg128(I.gdn_in_t320_m32);
        }
        if (attn3_m8_tn == 4u && d.q4_group_size == 32u) {
            I.attn_in3_t320_m8  = mk_seg("tfc_q4d_seg4_t320_m8_tn2",      qn, kvn, kvn, 0u, 0x000Fu);
            I.attn_in3_t320_m16 = mk_seg("tfc_q4d_seg4_t320_m16_tn2",     qn, kvn, kvn, 0u, 0x000Fu);
            I.attn_in3_t320_m24 = mk_seg("tfc_q4d_seg4_t320_m24_tn2_ks8", qn, kvn, kvn, 0u, 0x000Fu);
            I.attn_in3_t320_m32 = mk_seg("tfc_q4d_seg4_t320_m32_tn2",     qn, kvn, kvn, 0u, 0x000Fu);
            check_tg256(I.attn_in3_t320_m8);
            check_tg256(I.attn_in3_t320_m16);
            check_tg256(I.attn_in3_t320_m24);
            check_tg128(I.attn_in3_t320_m32);
        }
        if (attn_qsa_m8_tn == 4u && d.q4_group_size == 32u) {
            I.attn_in_dense_t320_m8   = mk_seg("tfc_q4d_seg4_t320_m8_tn2",      qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu);
            I.attn_in_sparse_t320_m8  = mk_seg("tfc_q4d_seg4_t320_m8_tn2",      qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu);
            I.attn_in_dense_t320_m16  = mk_seg("tfc_q4d_seg4_t320_m16_tn2",     qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu);
            I.attn_in_sparse_t320_m16 = mk_seg("tfc_q4d_seg4_t320_m16_tn2",     qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu);
            I.attn_in_dense_t320_m24  = mk_seg("tfc_q4d_seg4_t320_m24_tn2_ks8", qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu);
            I.attn_in_sparse_t320_m24 = mk_seg("tfc_q4d_seg4_t320_m24_tn2_ks8", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu);
            I.attn_in_dense_t320_m32  = mk_seg("tfc_q4d_seg4_t320_m32_tn2",     qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu);
            I.attn_in_sparse_t320_m32 = mk_seg("tfc_q4d_seg4_t320_m32_tn2",     qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu);
            check_tg256(I.attn_in_dense_t320_m8);
            check_tg256(I.attn_in_sparse_t320_m8);
            check_tg256(I.attn_in_dense_t320_m16);
            check_tg256(I.attn_in_sparse_t320_m16);
            check_tg256(I.attn_in_dense_t320_m24);
            check_tg256(I.attn_in_sparse_t320_m24);
            check_tg128(I.attn_in_dense_t320_m32);
            check_tg128(I.attn_in_sparse_t320_m32);
        }
        for (uint32_t k : inj_k) {
            Impl::OutInjSet set;
            set.k = k;
            std::vector<std::pair<uint32_t, uint32_t>> inj_u32 = {
                {mi::fc::FC_DIM_N, I.out_inj_n}, {mi::fc::FC_DIM_K, k}, {mi::fc::FC_HC_BRANCHES, d.hc}
            };
            if (d.q4_group_size != 64u) inj_u32.emplace_back(mi::fc::FC_GROUP_SIZE, d.q4_group_size);
            for (int tier = 0; tier < 3; ++tier) {
                const std::vector<std::pair<uint32_t, bool>> b_al = {{mi::fc::FC_ALIGNED16, tier == 2}};
                set.pso1[tier] = make_tfc_pipeline(dev, q4d_lib,
                                                   (tier == 1) ? "tfc_q4d_gemv_inj_a2" : "tfc_q4d_gemv_inj",
                                                   inj_u32, b_al, 0x7u, true);
                for (uint32_t bi = 0; bi < 3u; ++bi) {
                    const std::string fn = "tfc_q4d_gemv_rows_inj_m" + std::to_string(Impl::kOutInjMr[bi]) +
                                           ((bi == 0u && tier == 1) ? "_a2" : "");
                    set.pso_m[tier][bi] = make_tfc_pipeline(dev, q4d_lib, fn, inj_u32, b_al, 0x7u, true);
                }
            }
            for (int al = 0; al < 2; ++al) {
                const std::vector<std::pair<uint32_t, bool>> b_al = {{mi::fc::FC_ALIGNED16, al == 1}};
                if (I.out_inj_n % 16u == 0u && k % 64u == 0u) {
                    set.pso_m8[al] = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_mma_out_inj_m8_tn2", inj_u32, b_al, 0x7u, true);
                    check_tg256(set.pso_m8[al]);
                    set.m8_bn = 16u;
                }
            }
            if (d.q4_group_size == 64u && I.out_inj_n % 32u == 0u && k % 64u == 0u) {
                set.pso_t288_m8  = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t288_m8_tn1",  inj_u32, {}, 0x1u, true);
                set.pso_t288_m16 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t288_m16_tn2", inj_u32, {}, 0x1u, true);
                check_tg128(set.pso_t288_m8);
                check_tg128(set.pso_t288_m16);
            }
            if (d.q4_group_size == 32u && I.out_inj_n % 32u == 0u && k % 64u == 0u) {
                const std::vector<std::pair<uint32_t, uint32_t>> inj_t320_u32 = {
                    {mi::fc::FC_DIM_N, I.out_inj_n}, {mi::fc::FC_DIM_K, k}, {mi::fc::FC_HC_BRANCHES, d.hc}
                };
                set.pso_t320_m8          = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t320_m8_tn1",      inj_t320_u32, {}, 0x1u, true);
                set.pso_t320_m16         = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t320_m16_tn1",     inj_t320_u32, {}, 0x1u, true);
                set.pso_t320_m16_tn2     = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t320_m16_tn2",     inj_t320_u32, {}, 0x1u, true);
                set.pso_t320_m16_tn2_ks8 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t320_m16_tn2_ks8", inj_t320_u32, {}, 0x1u, true);
                set.pso_t320_m24_tn2_ks8 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t320_m24_tn2_ks8", inj_t320_u32, {}, 0x1u, true);
                set.pso_t320_m32         = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t320_m32_tn1",     inj_t320_u32, {}, 0x1u, true);
                check_tg128(set.pso_t320_m8);
                check_tg128(set.pso_t320_m16);
                check_tg128(set.pso_t320_m16_tn2);
                check_tg256(set.pso_t320_m16_tn2_ks8);
                check_tg256(set.pso_t320_m24_tn2_ks8);
                check_tg128(set.pso_t320_m32);
            }
            I.out_inj.push_back(std::move(set));
        }
        if ([(id<MTLComputePipelineState>)I.gdn_core maxTotalThreadsPerThreadgroup] < I.gdn_core_tg)
            throw std::runtime_error("qwen4: the GDN decode core needs " + std::to_string(I.gdn_core_tg) + " threads per threadgroup");
        if ([(id<MTLComputePipelineState>)I.attn_dec maxTotalThreadsPerThreadgroup] < 32u * (d.Hq / d.Hkv))
            throw std::runtime_error("qwen4: the attention decode kernel needs more threads per threadgroup");
    }
    if (d.qsa) {   // library 6: the QSA indexer and the sparse attention pass
        QsaDims qd = d.qsa_dims;
        qd.D = d.D;
        qd.Hq = d.Hq;
        qd.Hkv = d.Hkv;
        qd.Dh = d.Dh;
        qd.rotary_dim = d.rotary_dim;
        qd.rope_theta = d.rope_theta;
        qd.eps = d.eps;
        qd.max_rows = d.max_rows;
        qd.kv_bits = d.kv_bits;
        qd.paged = d.paged_kv;
        qd.bkeys_f16 = d.bkeys_f16;
        I.qsa.init(dev, qd);
        I.has_qsa = true;
    }

    // Scratch packed into one interval-colored PlacementArena (tracked private MTLHeap).
    const size_t R = d.max_rows, C = d.C(), VD = size_t(d.Hv) * d.Dv, QD = size_t(d.Hq) * d.Dh, KVD = size_t(d.Hkv) * d.Dh;
    // The chunkwise GDN recurrence (encode_gdn, M >= kWyMinRows) keeps its W and U factors (float32 [chunks, Hv, 64, Dk]
    // each) in qkv and its M factor (float32 [chunks, Hv, 64, 64]) in gn: both are sized for that too.
    const size_t R64 = size_t(ceil_div(d.max_rows, 64u)) * 64u;
    const size_t wy_wu = 2 * R64 * d.Hv * d.Dk * 4, wy_m = R64 * d.Hv * 64u * 4;
    enum : uint64_t {
        P_GDN_IN     = 1ull << 0,
        P_GDN_DECODE = 1ull << 1,
        P_GDN_PREP   = 1ull << 2,
        P_GDN_REC    = 1ull << 3,
        P_GDN_WY     = 1ull << 4,
        P_GDN_NORM   = 1ull << 5,
        P_ATTN_IN    = 1ull << 6,
        P_ATTN_PREP  = 1ull << 7,
        P_ATTN_CORE  = 1ull << 8,
        P_LMHEAD     = 1ull << 9,
    };
    I.scratch_arena.reset();
    const uint32_t h_qkv       = I.scratch_arena.declare("qkv",       std::max(R * std::max<size_t>(C, 2 * QD) * 4, wy_wu),
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP | P_GDN_WY | P_ATTN_IN | P_ATTN_PREP);
    const uint32_t h_z         = I.scratch_arena.declare("z",         R * std::max(VD, QD) * 4,
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP | P_GDN_REC | P_GDN_WY | P_GDN_NORM | P_ATTN_PREP | P_ATTN_CORE);
    const uint32_t h_a         = I.scratch_arena.declare("a",         R * d.Hv * 4,
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP);
    const uint32_t h_b         = I.scratch_arena.declare("b",         R * d.Hv * 4,
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP);
    const uint32_t h_qkvc      = I.scratch_arena.declare("qkvc",      R * C * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY);
    const uint32_t h_q         = I.scratch_arena.declare("q",         R * std::max<size_t>(size_t(d.Hk) * d.Dk, KVD) * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY | P_ATTN_IN | P_ATTN_PREP);
    const uint32_t h_k         = I.scratch_arena.declare("k",         R * std::max<size_t>(size_t(d.Hk) * d.Dk, KVD) * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY | P_ATTN_IN | P_ATTN_PREP);
    const uint32_t h_g         = I.scratch_arena.declare("g",         R * d.Hv * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY);
    const uint32_t h_beta      = I.scratch_arena.declare("beta",      R * d.Hv * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY);
    const uint32_t h_yg        = I.scratch_arena.declare("yg",        R * std::max(VD, QD) * 4,
                                                         P_GDN_REC | P_GDN_WY | P_GDN_NORM | P_ATTN_PREP | P_ATTN_CORE);
    const uint32_t h_gn        = I.scratch_arena.declare("gn",        std::max(R * std::max(VD, QD) * 2, wy_m),
                                                         P_GDN_DECODE | P_GDN_WY | P_GDN_NORM | P_ATTN_CORE);
    const uint32_t h_split_o   = I.scratch_arena.declare("split_o",   size_t(kMaxSplitSlots) * d.Dh * 2, P_ATTN_CORE);
    const uint32_t h_split_lse = I.scratch_arena.declare("split_lse", size_t(kMaxSplitSlots) * 4,        P_ATTN_CORE);
    const uint32_t h_parts     = I.scratch_arena.declare("parts",     size_t(kVerifyRows) * std::max(1u, ceil_div(I.head_n, 8u)) * 8, P_LMHEAD);
    const uint32_t h_wy_decay  = I.scratch_arena.declare("wy_decay",  size_t(ceil_div(d.max_rows, 64u)) * d.Hv * 132u * 4u, P_GDN_WY);
    I.scratch_arena.finalize(dev, /*untracked=*/false);
    I.qkv       = I.scratch_arena.buffer(h_qkv);
    I.z         = I.scratch_arena.buffer(h_z);
    I.a         = I.scratch_arena.buffer(h_a);
    I.b         = I.scratch_arena.buffer(h_b);
    I.qkvc      = I.scratch_arena.buffer(h_qkvc);
    I.q         = I.scratch_arena.buffer(h_q);
    I.k         = I.scratch_arena.buffer(h_k);
    I.g         = I.scratch_arena.buffer(h_g);
    I.beta      = I.scratch_arena.buffer(h_beta);
    I.yg        = I.scratch_arena.buffer(h_yg);
    I.gn        = I.scratch_arena.buffer(h_gn);
    I.split_o   = I.scratch_arena.buffer(h_split_o);
    I.split_lse = I.scratch_arena.buffer(h_split_lse);
    I.parts     = I.scratch_arena.buffer(h_parts);
    I.wy_decay  = I.scratch_arena.buffer(h_wy_decay);
    I.dummy     = I.buffer(256);
    I.row_stage = I.buffer(size_t(kDecodeRows) * QD * 2);
    I.dag_masks = I.buffer(size_t(kVerifyRows) * 8u * sizeof(uint32_t), /*shared=*/true);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[qwen4] tfc: %zu linear shapes%s, scratch %.1f/%.1f MiB, specialized in %.0f ms\n",
                 shapes.size(), I.lin_exec.metal4_nax_active() ? " (Metal4-NAX)" : "",
                 I.scratch_arena.heap_bytes() / (1024.0 * 1024.0),
                 I.scratch_arena.naive_bytes() / (1024.0 * 1024.0), ms);
}

GdnState Branches::new_gdn_state() {
    const BranchDims& d = impl_->d;
    GdnState s;
    s.conv = impl_->buffer(size_t(d.conv_kernel - 1) * d.C() * 4, true);
    s.ssm = impl_->buffer(size_t(d.Hv) * d.Dv * d.Dk * 4, true);
    s.conv_next = impl_->buffer(size_t(d.conv_kernel - 1) * d.C() * 4, true);
    zero(s);
    return s;
}

GdnVerify Branches::new_gdn_verify() {
    const BranchDims& d = impl_->d;
    const size_t C = d.C();
    const size_t tape_row = size_t(d.Hk) * d.Dk + size_t(d.Hv) * d.Dv + 2u * d.Hv;
    GdnVerify v;
    v.qkv[0] = impl_->buffer(size_t(kVerifyRows) * C * 4);
    v.qkv[1] = impl_->buffer(size_t(kVerifyRows) * C * 4);
    v.tape[0] = impl_->buffer(size_t(kVerifyRows) * tape_row * 4);
    v.tape[1] = impl_->buffer(size_t(kVerifyRows) * tape_row * 4);
    v.cur = 0;
    return v;
}

KvCache Branches::new_kv_cache(uint32_t tokens) {
    const BranchDims& d = impl_->d;
    KvCache c;
    if (d.paged_kv) {
        c.buf_slab_table = impl_->buffer(sizeof(Q4KvSlabTableHost), true);
        std::memset([(id<MTLBuffer>)c.buf_slab_table contents], 0, sizeof(Q4KvSlabTableHost));
        c.cap = 0;
        if (impl_->has_qsa) {
            c.idx = impl_->qsa.new_state(0);
            c.idx.bkeys = c.buf_slab_table;
        }
        return c;
    }
    if (tokens == 0) tokens = d.kv_capacity;
    const size_t bytes = size_t(tokens) * d.Hkv * d.Dh * 2;
    c.k = impl_->buffer(bytes, true);
    c.v = impl_->buffer(bytes, true);
    std::memset([(id<MTLBuffer>)c.k contents], 0, bytes);
    std::memset([(id<MTLBuffer>)c.v contents], 0, bytes);
    c.cap = tokens;
    if (impl_->has_qsa) c.idx = impl_->qsa.new_state(tokens);
    return c;
}

void Branches::grow_kv(KvCache& c, uint32_t tokens, uint32_t valid, id blit) {
    const BranchDims& d = impl_->d;
    if (d.paged_kv || tokens <= c.cap) return;
    const size_t row = size_t(d.Hkv) * d.Dh * 2, bytes = size_t(tokens) * row, keep = size_t(std::min(valid, c.cap)) * row;
    auto grow = [&](id old) {
        id nb = impl_->buffer(bytes, true);
        if (keep > 0)
            [(id<MTLBlitCommandEncoder>)blit copyFromBuffer:(id<MTLBuffer>)old sourceOffset:0 toBuffer:(id<MTLBuffer>)nb
                                          destinationOffset:0 size:keep];
        return nb;
    };
    c.k = grow(c.k);
    c.v = grow(c.v);
    if (impl_->has_qsa) impl_->qsa.grow(c.idx, tokens, valid, blit);
    c.cap = tokens;
}

size_t Branches::kv_bytes(const BranchDims& d, uint32_t tokens) {
    QsaDims qd = d.qsa_dims;
    qd.max_rows = d.max_rows;
    qd.bkeys_f16 = d.bkeys_f16;
    const size_t row_bytes = (d.kv_bits == 16u) ? (size_t(d.Dh) * 2u) : ((d.kv_bits == 8u) ? (size_t(d.Dh) + 16u) : (size_t(d.Dh) / 2u + 16u));
    return size_t(tokens) * d.Hkv * row_bytes * 2u + (d.qsa ? Qsa::state_bytes(qd, tokens) : 0u);
}

Qsa& Branches::qsa() { return impl_->qsa; }
const Qsa& Branches::qsa() const { return impl_->qsa; }

void Branches::zero(const GdnState& s) {
    for (id b : {s.conv, s.ssm}) std::memset([(id<MTLBuffer>)b contents], 0, [(id<MTLBuffer>)b length]);
}

void Branches::encode_linear(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, size_t x_off, id y, size_t y_off,
                             uint32_t M) {
    impl_->lin_exec.encode_linear(enc, as_q4_ref(w), x, x_off, y, y_off, M, /*add_res=*/false);
}

void Branches::encode_gdn(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M, id h,
                          id inject, GdnVerify* v, uint32_t flush_keep, GdnVerify* flush_v) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_gdn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.a.out != d.Hv || w.b.out != d.Hv || w.qkv.out != d.C() || w.z.out != d.Hv * d.Dv || w.out.out != d.D)
        throw std::runtime_error("qwen4: GatedDeltaNet weights do not match the configured shapes");
    if (h != nil && M > (v != nullptr ? kVerifyRows : kDecodeRows))
        throw std::runtime_error("qwen4: encode_gdn fuses the inject only up to kDecodeRows (or kVerifyRows for verify) rows");
    if (v != nullptr) {
        if (M > kVerifyRows) throw std::runtime_error("qwen4: a verify call takes at most " + std::to_string(kVerifyRows) + " rows");
        encode_gdn_verify(enc, w, s, x, y, M, *v, h, inject, flush_keep);
        return;
    }

    const bool gdn_core_ok = (I.gdn_core_512_p1 == nil || M <= 8u);
    if (M <= kDecodeRows && gdn_core_ok && ((M <= 2u && I.gdn_in[0] != nil) || (M >= 3u && I.gdn_in_m8[0] != nil))) {
        // Fused 1..8 row GDN input projection (qkv + z + a + b in one dispatch), then fused core, then out_proj + inject.
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        const bool all_a16 = Impl::q4_a16(w.qkv) && Impl::q4_a16(w.z) && Impl::q4_a16(w.a) && Impl::q4_a16(w.b);
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((Impl::q4_a2(w.qkv) && Impl::q4_a2(w.z) && Impl::q4_a2(w.a) && Impl::q4_a2(w.b)) ? 1 : 0);
        const bool all_tile_g32 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 32u && w.z.group_size == 32u && w.a.group_size == 32u && w.b.group_size == 32u;
        const bool all_tile_g64 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 64u && w.z.group_size == 64u && w.a.group_size == 64u && w.b.group_size == 64u;
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, I.qkv, I.z, I.a, I.b});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m2[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M >= 17u && M <= 24u && I.gdn_in_t320_m24 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m24];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && I.gdn_in_t320_m16 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (I.gdn_in_t320_m8 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && I.gdn_in_t288_m16 != nil && all_tile_g64) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t288_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (I.gdn_in_t288_m8 != nil && all_tile_g64) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t288_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m8[al]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.gdn_in_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier(enc);
        const bool has_flush = (flush_keep > 0u && flush_v != nullptr);
        const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, has_flush ? flush_keep : 0u, 2u, 0u};
        id gdn_pso = (M <= 1u && I.gdn_core_m1 != nil) ? I.gdn_core_m1
                   : ((M >= 2u && I.gdn_core_m16 != nil) ? I.gdn_core_m16 : I.gdn_core);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, has_flush ? flush_v->qkv[flush_v->cur] : I.dummy,
                           has_flush ? flush_v->tape[flush_v->cur] : I.dummy, I.dummy}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        std::swap(s.conv, s.conv_next);
        barrier(enc);
        encode_out(enc, w.out, I.gn, y, M, h, inject);
        return;
    }

    if ((M > kDecodeRows || !gdn_core_ok) && flush_keep > 0u && flush_v != nullptr) {
        encode_gdn_commit(enc, w, s, *flush_v, flush_keep, kVerifyRows);
        barrier(enc);
        flush_keep = 0u;
    }

    // Projections: qkv [M, C], z [M, Hv Dv] (float32). With the chunkwise recurrence, z runs alongside the recurrence over
    // the chunks (few threadgroups, one chunk after another) instead of here.
    const bool wy = M >= kWyMinRows;
    encode_linear(enc, w.qkv, x, 0, I.qkv, 0, M);
    if (!wy) encode_linear(enc, w.z, x, 0, I.z, 0, M);
    encode_gdn_core(enc, w, s, x, M, /*z_ready=*/!wy, flush_keep, flush_v);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

// A speculative verify call: qkv goes to v.qkv[next_bank] and the compact recurrence tape (k_norm, v_silu, g, beta) goes
// to v.tape[next_bank]. When flush_keep > 0, the previous verify's accepted rows are replayed in registers from
// v.tape[prev_bank] into s.ssm and s.conv is advanced in O(1) before running the M new rows (no shadow ssm buffer).
void Branches::encode_gdn_verify(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M,
                                 GdnVerify& v, id h, id inject, uint32_t flush_keep) {
    const Impl& I = *impl_;
    // Route M = 17..32 linear verify through Tree-WY only on 512-thread fallback (1024t CHUNK=16 core handles M=2..32 in 1.57 ms).
    if (M > 16u && M <= kVerifyRows && I.gdn_core_512_p1 != nil && I.gdn_exec.has_tree_m32()) {
        const VerifyTree lin_tree = VerifyTree::make_linear(M);
        const VerifyCommitPath lin_flush = VerifyCommitPath::make_linear(flush_keep);
        encode_gdn_verify_tree(enc, w, s, x, y, lin_tree, v, h, inject, flush_keep > 0u ? &lin_flush : nullptr);
        return;
    }
    const BranchDims& d = I.d;
    const uint32_t prev_bank = v.cur;
    const uint32_t next_bank = v.cur ^ 1u;
    id qkv_dst = v.qkv[next_bank];
    if (M <= kVerifyRows && ((M <= 2u && I.gdn_in[0] != nil) || (M >= 3u && I.gdn_in_m8[0] != nil))) {
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        const bool all_a16 = Impl::q4_a16(w.qkv) && Impl::q4_a16(w.z) && Impl::q4_a16(w.a) && Impl::q4_a16(w.b);
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((Impl::q4_a2(w.qkv) && Impl::q4_a2(w.z) && Impl::q4_a2(w.a) && Impl::q4_a2(w.b)) ? 1 : 0);
        const bool all_tile_g32 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 32u && w.z.group_size == 32u && w.a.group_size == 32u && w.b.group_size == 32u;
        const bool all_tile_g64 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 64u && w.z.group_size == 64u && w.a.group_size == 64u && w.b.group_size == 64u;
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m2[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M >= 17u && M <= 24u && I.gdn_in_t320_m24 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m24];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && I.gdn_in_t320_m16 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (I.gdn_in_t320_m8 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && I.gdn_in_t288_m16 != nil && all_tile_g64) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t288_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (I.gdn_in_t288_m8 != nil && all_tile_g64) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t288_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m8[al]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.gdn_in_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        encode_linear(enc, w.qkv, x, 0, qkv_dst, 0, M);
        encode_linear(enc, w.z, x, 0, I.z, 0, M);
        {
            const QmmParams qp{M, d.Hv, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(M <= 8u ? I.ab8 : I.ab16)];
            bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    barrier(enc);
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, flush_keep, 1u, 0u};
    if (M > 8u && I.gdn_core_512_p1 != nil && I.gdn_core_512_p2 != nil) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p1];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias});
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        bind_buffers(enc, {flush_keep > 0u ? v.qkv[prev_bank] : I.dummy, v.tape[next_bank], I.qkv}, 9);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p2];
        bind_buffers(enc, {s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        bind_buffers(enc, {s.ssm, flush_keep > 0u ? v.tape[prev_bank] : I.dummy, v.tape[next_bank], I.qkv}, 5);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    } else {
        id gdn_pso = (M <= 1u && I.gdn_core_m1 != nil) ? I.gdn_core_m1
                   : ((M >= 2u && I.gdn_core_m16 != nil) ? I.gdn_core_m16 : I.gdn_core);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, flush_keep > 0u ? v.qkv[prev_bank] : I.dummy,
                           flush_keep > 0u ? v.tape[prev_bank] : I.dummy, v.tape[next_bank]}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    }
    if (flush_keep > 0u) std::swap(s.conv, s.conv_next);
    v.cur = next_bank;
    barrier(enc);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

void Branches::encode_gdn_commit(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, GdnVerify& v, uint32_t keep,
                                 uint32_t M) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (keep == 0 || keep > M || M > kVerifyRows) throw std::runtime_error("qwen4: encode_gdn_commit keep/M out of range");
    // Standalone tape flush: replay `keep` rows from v.tape[v.cur] into s.ssm and advance s.conv in O(1) (M = 0).
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), -1.0f, d.Dk, d.Dv, 0u, keep, 0u, 0u};
    id gdn_pso = (I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
    bind_buffers(enc, {I.dummy, w.conv_w, s.conv, s.conv_next, I.dummy, I.dummy, w.A_log, w.dt_bias, s.ssm, I.dummy, w.norm, I.dummy});
    [enc setBytes:&cp length:sizeof(cp) atIndex:12];
    bind_buffers(enc, {s.ssm, v.qkv[v.cur], v.tape[v.cur], I.dummy}, 13);
    [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    std::swap(s.conv, s.conv_next);
}

void Branches::encode_gdn_commit_path(id<MTLComputeCommandEncoder> enc, GdnState& s, GdnVerify& v, const VerifyCommitPath& path) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (path.keep == 0u || path.keep > kVerifyRows)
        throw std::runtime_error("qwen4: encode_gdn_commit_path keep out of range");
    struct {
        uint32_t keep, pad0, pad1, pad2;
        uint32_t path[32];
    } cp{};
    cp.keep = path.keep;
    for (uint32_t i = 0u; i < path.keep; ++i) cp.path[i] = path.path[i];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_commit_path];
    bind_buffers(enc, {s.conv, s.conv_next, s.ssm, s.ssm, v.qkv[v.cur], v.tape[v.cur]});
    [enc setBytes:&cp length:sizeof(cp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    std::swap(s.conv, s.conv_next);
}

void Branches::encode_gdn_verify_tree(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y,
                                      const VerifyTree& tree, GdnVerify& v, id h, id inject,
                                      const VerifyCommitPath* flush_path) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    const uint32_t M = tree.n_nodes;
    if (M == 0u || M > kVerifyRows)
        throw std::runtime_error("qwen4: encode_gdn_verify_tree M outside 1..kVerifyRows");
    const uint32_t prev_bank = v.cur;
    const uint32_t next_bank = v.cur ^ 1u;
    id qkv_dst = v.qkv[next_bank];

    // 1. Fused input projections (qkv -> qkv_dst, z -> I.z, a -> I.a, b -> I.b).
    if ((M <= 2u && I.gdn_in[0] != nil) || (M >= 3u && I.gdn_in_m8[0] != nil)) {
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        const bool all_a16 = Impl::q4_a16(w.qkv) && Impl::q4_a16(w.z) && Impl::q4_a16(w.a) && Impl::q4_a16(w.b);
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((Impl::q4_a2(w.qkv) && Impl::q4_a2(w.z) && Impl::q4_a2(w.a) && Impl::q4_a2(w.b)) ? 1 : 0);
        const bool all_tile_g32 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 32u && w.z.group_size == 32u && w.a.group_size == 32u && w.b.group_size == 32u;
        const bool all_tile_g64 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 64u && w.z.group_size == 64u && w.a.group_size == 64u && w.b.group_size == 64u;
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m2[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M >= 17u && M <= 24u && I.gdn_in_t320_m24 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m24];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && I.gdn_in_t320_m16 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (I.gdn_in_t320_m8 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && I.gdn_in_t288_m16 != nil && all_tile_g64) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t288_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (I.gdn_in_t288_m8 != nil && all_tile_g64) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t288_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m8[al]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.gdn_in_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        encode_linear(enc, w.qkv, x, 0, qkv_dst, 0, M);
        encode_linear(enc, w.z, x, 0, I.z, 0, M);
        {
            const QmmParams qp{M, d.Hv, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(M <= 8u ? I.ab8 : I.ab16)];
            bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    barrier(enc);

    // 2. Tree-WY M<=32: parallel conv1d+QK-norm prework -> 32x32 WY factor -> single-read s.ssm verify -> gated RMSNorm.
    mi::blocks::GdnTreeM32RtHost rt{};
    rt.eps_qk = 1e-6f / float(d.Dk);
    rt.eps_norm = d.eps;
    rt.Dk = d.Dk;
    rt.Dv = d.Dv;
    rt.M = M;
    rt.flush_keep = (flush_path != nullptr) ? flush_path->keep : 0u;
    for (uint32_t i = 0u; i < M; ++i) {
        rt.parent[i] = tree.parent[i];
        rt.anc_mask[i] = tree.anc_mask[i];
    }
    if (flush_path != nullptr) {
        for (uint32_t i = 0u; i < flush_path->keep && i < 32u; ++i) rt.prev_path[i] = flush_path->path[i];
    }
    I.gdn_exec.encode_tree_prework_m32(enc, qkv_dst, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias,
                                       rt.flush_keep > 0u ? v.qkv[prev_bank] : I.dummy, v.tape[next_bank], I.q, rt);
    barrier(enc);
    if (M <= 8u) {
        I.gdn_exec.encode_tree_wy_verify_m8_f32(enc, I.q, v.tape[next_bank], s.ssm, I.yg, s.ssm,
                                                rt.flush_keep > 0u ? v.tape[prev_bank] : I.dummy, rt);
    } else {
        const uint32_t bm = (M <= 16u) ? 16u : 32u;
        const size_t w_bytes = size_t(d.Hv) * bm * d.Dk * sizeof(float);
        I.gdn_exec.encode_tree_wy_factor_m32(enc, I.q, v.tape[next_bank], I.qkv, 0u, I.qkv, w_bytes, I.gn, 0u, I.wy_decay, 0u, rt);
        barrier(enc);
        I.gdn_exec.encode_tree_wy_verify_m32(enc, I.q, I.qkv, 0u, I.qkv, w_bytes, I.gn, 0u, I.wy_decay, 0u,
                                             s.ssm, I.yg, s.ssm, rt.flush_keep > 0u ? v.tape[prev_bank] : I.dummy, rt);
    }
    barrier(enc);
    I.gdn_exec.encode_gated_norm(enc, I.yg, 0u, I.z, w.norm, I.gn, M, d.eps, /*use_f16=*/false);
    if (rt.flush_keep > 0u) std::swap(s.conv, s.conv_next);
    v.cur = next_bank;
    barrier(enc);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

void Branches::encode_gdn_core(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, uint32_t M, bool z_ready,
                               uint32_t flush_keep, GdnVerify* flush_v) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    const bool wy = M >= kWyMinRows;
    if (M <= kDecodeRows && !z_ready) throw std::runtime_error("qwen4: encode_gdn_core needs z for up to kDecodeRows rows");
    {   // a and b [M, Hv] (float32)
        const QmmParams qp{M, d.Hv, d.D, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(M <= 8u ? I.ab8 : I.ab16)];
        bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, I.a, I.b});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier(enc);

    if (M <= kDecodeRows && (I.gdn_core_512_p1 == nil || M <= 8u)) {   // one dispatch for the core of all M tokens; the new conv taps go to conv_next
        const bool has_flush = (flush_keep > 0u && flush_v != nullptr);
        const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, has_flush ? flush_keep : 0u, 2u, 0u};
        id gdn_pso = (M <= 1u && I.gdn_core_m1 != nil) ? I.gdn_core_m1
                   : ((M >= 2u && I.gdn_core_m16 != nil) ? I.gdn_core_m16 : I.gdn_core);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, has_flush ? flush_v->qkv[flush_v->cur] : I.dummy,
                           has_flush ? flush_v->tape[flush_v->cur] : I.dummy, I.dummy}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        std::swap(s.conv, s.conv_next);
        barrier(enc);
        return;
    }

    // conv1d + SiLU over the conv taps, q/k normalized, g = exp(-exp(A_log) softplus(a + dt_bias)), beta = sigmoid(b).
    I.gdn_exec.encode_prework(enc, I.qkv, w.conv_w, s.conv, I.qkvc, I.q, I.k, I.a, I.b,
                              w.A_log, w.dt_bias, I.g, I.beta, M, 1e-6f / float(d.Dk), /*use_f16=*/false);
    barrier(enc);
    I.gdn_exec.encode_conv_update(enc, I.qkv, s.conv, M);
    if (wy) {
        const uint32_t nc = ceil_div(M, 64u);
        const size_t w_bytes = size_t(nc) * d.Hv * 64u * d.Dk * 4u;
        barrier(enc);
        I.gdn_exec.encode_wy_factor(enc, I.q, I.k, I.qkvc, size_t(2) * d.Hk * d.Dk * 4u,
                                    I.g, I.beta, I.qkv, 0, I.qkv, w_bytes, I.gn, 0, I.wy_decay, 0, M);
        barrier(enc);
        I.gdn_exec.encode_wy_recurrence(enc, I.q, I.k, I.qkv, 0, I.qkv, w_bytes, I.gn, 0, I.wy_decay, 0,
                                        s.ssm, I.yg, 0, s.ssm, M);
        if (!z_ready) encode_linear(enc, w.z, x, 0, I.z, 0, M);
    } else {
        I.gdn_exec.encode_recurrence(enc, I.q, I.k, I.qkvc, I.g, I.beta, s.ssm, s.ssm, I.yg, 0, M, /*use_f16=*/false);
    }
    barrier(enc);
    I.gdn_exec.encode_gated_norm(enc, I.yg, 0, I.z, w.norm, I.gn, M, d.eps, /*use_f16=*/false);
    barrier(enc);
}

void Branches::encode_out(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, id y, uint32_t M, id h, id inject) {
    const Impl& I = *impl_;
    if (h == nil) {
        encode_linear(enc, w, x, 0, y, 0, M);
        return;
    }
    const Impl::OutInjSet* found = nullptr;
    for (const Impl::OutInjSet& s : I.out_inj)
        if (s.k == w.in) found = &s;
    if (found == nullptr || w.out != I.out_inj_n || M == 0 || M > kVerifyRows)
        throw std::runtime_error("qwen4: no fused output projection for this shape or row count");
    const bool is_a16 = Impl::q4_a16(w);
    const int al = is_a16 ? 1 : 0;
    const int tier = is_a16 ? 2 : (Impl::q4_a2(w) ? 1 : 0);
    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso1[tier]];
        bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
        [enc dispatchThreadgroups:MTLSizeMake(w.out / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        return;
    }
    if (M >= 17u && M <= 24u && w.tile.valid() && w.group_size == 32u && found->pso_t320_m24_tn2_ks8 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_t320_m24_tn2_ks8];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (M >= 9u && w.tile.valid() && w.group_size == 32u && found->pso_t320_m16_tn2_ks8 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_t320_m16_tn2_ks8];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (M >= 9u && w.tile.valid() && w.group_size == 32u && found->pso_t320_m16_tn2 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_t320_m16_tn2];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M >= 9u && w.tile.valid() && w.group_size == 32u && found->pso_t320_m16 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_t320_m16];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 8u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M >= 3u && w.tile.valid() && w.group_size == 32u && found->pso_t320_m8 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_t320_m8];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 8u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M >= 9u && w.tile.valid() && w.group_size == 64u && found->pso_t288_m16 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_t288_m16];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M >= 3u && w.tile.valid() && w.group_size == 64u && found->pso_t288_m8 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_t288_m8];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 8u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M >= 3u && found->pso_m8[al] != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m8[al]];
        bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / found->m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    const uint32_t bi = (M == 2u) ? 0u : (M == 3u ? 1u : 2u);
    const QmmParams qp{M, w.out, w.in, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m[tier][bi]];
    bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
    [enc setBytes:&qp length:sizeof(qp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(w.out / 4u, (bi == 2u) ? ceil_div(M, 8u) : 1u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Branches::encode_attn(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                           uint32_t pos, id h, id inject, id phys_pt) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.q.out != 2u * d.Hq * d.Dh || w.k.out != d.Hkv * d.Dh || w.v.out != d.Hkv * d.Dh || w.o.out != d.D)
        throw std::runtime_error("qwen4: attention weights do not match the configured shapes");
    if (h != nil && M > kVerifyRows) throw std::runtime_error("qwen4: encode_attn fuses the inject only up to kVerifyRows rows");
    id qp = I.qkv, kp = I.q, vp = I.k;   // aliases, see Impl and encode_attn_core
    const bool qsa = I.has_qsa && w.idx.proj.out != 0, sparse = qsa && I.qsa.sparse(pos, M);
    id kv0 = d.paged_kv ? c.buf_slab_table : c.k;
    id kv1 = d.paged_kv ? phys_pt : c.v;
    const bool can_fused_attn_m2 = (M <= 2u) && ((qsa && I.attn_in_dense[0] != nil && I.attn_in_sparse[0] != nil) || (!qsa && I.attn_in3[0] != nil));
    const bool can_fused_attn_m8 = (M >= 3u && M <= kVerifyRows) && ((qsa && I.attn_in_dense_m8[0] != nil && I.attn_in_sparse_m8[0] != nil) || (!qsa && I.attn_in3_m8[0] != nil));
    if (can_fused_attn_m2 || can_fused_attn_m8) {
        const Q4W& iw = qsa ? (sparse ? w.idx.proj : w.idx.proj_k) : w.v;
        const uint32_t total_n = w.q.out + w.k.out + w.v.out + (qsa ? iw.out : 0u);
        const bool all_a16 = Impl::q4_a16(w.q) && Impl::q4_a16(w.k) && Impl::q4_a16(w.v) && (!qsa || Impl::q4_a16(iw));
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((Impl::q4_a2(w.q) && Impl::q4_a2(w.k) && Impl::q4_a2(w.v) && (!qsa || Impl::q4_a2(iw))) ? 1 : 0);
        const bool attn_tile_g32 = w.q.tile.valid() && w.k.tile.valid() && w.v.tile.valid() && (!qsa || iw.tile.valid()) &&
                                   w.q.group_size == 32u && w.k.group_size == 32u && w.v.group_size == 32u && (!qsa || iw.group_size == 32u);
        const bool attn_tile_g64 = w.q.tile.valid() && w.k.tile.valid() && w.v.tile.valid() && (!qsa || iw.tile.valid()) &&
                                   w.q.group_size == 64u && w.k.group_size == 64u && w.v.group_size == 64u && (!qsa || iw.group_size == 64u);
        if (M == 1u) {
            id pso = qsa ? (sparse ? I.attn_in_sparse[tier] : I.attn_in_dense[tier]) : I.attn_in3[tier];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qp, kp, vp, qsa ? I.qsa.proj() : I.dummy});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            id pso = qsa ? (sparse ? I.attn_in_sparse_m2[tier] : I.attn_in_dense_m2[tier]) : I.attn_in3_m2[tier];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qp, kp, vp, qsa ? I.qsa.proj() : I.dummy});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (qsa) {
            const QmmParams qpm{M, total_n, d.D, 0u};
            id t320_m24_pso = sparse ? I.attn_in_sparse_t320_m24 : I.attn_in_dense_t320_m24;
            id t320_m16_pso = sparse ? I.attn_in_sparse_t320_m16 : I.attn_in_dense_t320_m16;
            id t320_pso = sparse ? I.attn_in_sparse_t320_m8 : I.attn_in_dense_t320_m8;
            id t288_m16_pso = sparse ? I.attn_in_sparse_t288_m16 : I.attn_in_dense_t288_m16;
            id t288_pso = sparse ? I.attn_in_sparse_t288_m8 : I.attn_in_dense_t288_m8;
            if (M >= 17u && M <= 24u && t320_m24_pso != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t320_m24_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && t320_m16_pso != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t320_m16_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (t320_pso != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t320_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && t288_m16_pso != nil && attn_tile_g64) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t288_m16_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (t288_pso != nil && attn_tile_g64) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t288_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(sparse ? I.attn_in_sparse_m8[al] : I.attn_in_dense_m8[al])];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                                   x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / I.attn_in_qsa_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            const QmmParams qpm{M, total_n, d.D, 0u};
            if (M >= 17u && M <= 24u && I.attn_in3_t320_m24 != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t320_m24];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && I.attn_in3_t320_m16 != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t320_m16];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (I.attn_in3_t320_m8 != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t320_m8];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && I.attn_in3_t288_m16 != nil && attn_tile_g64) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t288_m16];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (I.attn_in3_t288_m8 != nil && attn_tile_g64) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t288_m8];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_m8[al]];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b,
                                   w.v.w, w.v.s, w.v.b, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / I.attn_in3_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        barrier(enc);
        // Core with Q/K/V and index_qk_proj already projected: single fused prep dispatch.
        const uint32_t kv_len = pos + M;
        const struct {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
            float rope_theta, eps;
        } apr{M,
              pos,
              d.rotary_dim,
              qsa ? (sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u,
              qsa ? (sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u,
              qsa ? I.qsa.ring_mask() : 0u,
              sparse ? 1u : 0u,
              0u,
              d.rope_theta,
              d.eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_prep];
        if (qsa) {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, I.yg, I.z, kv0, kv1, I.qsa.proj(), w.idx.q_ln, w.idx.k_ln,
                               I.qsa.q_buf(), c.idx.ring, d.paged_kv ? I.dummy : c.idx.bkeys});
        } else {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, I.yg, I.z, kv0, kv1, I.dummy, I.dummy, I.dummy,
                               I.dummy, I.dummy, I.dummy});
        }
        [enc setBytes:&apr length:sizeof(apr) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq + d.Hkv + (qsa ? (d.qsa_dims.IH + 1u) : 0u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier(enc);
        if (sparse) {
            encode_attn_sparse(enc, c, M, pos, phys_pt);
        } else if (M >= 2u && kv_len >= 512u && M * kv_len >= 2560u) {
            // At medium/long dense context (kv_len >= 512, M * kv_len >= 2560), KV is SLC-resident and scalar FlashDecoding
            // becomes compute-bound; the 2D simdgroup-matrix kernel (BQ=24) reads K/V once for all M*GQA query rows.
            const uint32_t BQ = 24u;
            const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ, d.kv_bits);
            UnifiedAttnParams up{};
            up.Q_batch = M;
            up.kv_len = kv_len;
            up.q_start_pos = pos;
            up.num_splits = splits;
            up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            up.mask_mode = 0u;
            up.mask_base_pos = pos;
            up.min_q_pos = pos;
            up.max_q_pos = pos + M - 1u;
            up.use_page_table = d.paged_kv ? 2u : 0u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            I.attn_exec.encode_2d_with_combine(enc, I.yg, kv0, kv1, nil, nil, I.z, I.gn, I.split_o, I.split_lse, I.dummy, up, BQ);
            barrier(enc);
        } else {
            const bool m2_batched = (M == 2u && I.attn_dec_m2 != nil);
            const uint32_t grid_m = m2_batched ? 1u : M;
            uint32_t splits = 1u;
            if (kv_len > 64u) {
                const uint32_t target_tgs = 2u * I.gpu_cores;
                const uint32_t max_by_len = std::max(1u, ceil_div(kv_len, 16u));
                const uint32_t max_by_ws = std::max(1u, kMaxSplitSlots / std::max(1u, M * d.Hq));
                splits = std::min({ceil_div(target_tgs, std::max(1u, grid_m * d.Hkv)), max_by_len, max_by_ws, 64u});
                const uint32_t chunk = ((kv_len + splits - 1u) / splits + 7u) & ~7u;
                splits = std::max(1u, ceil_div(kv_len, chunk));
            }
            UnifiedAttnParams up{};
            up.Q_batch = M;
            up.kv_len = kv_len;
            up.q_start_pos = pos;
            up.num_splits = splits;
            up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            up.use_page_table = d.paged_kv ? 1u : 0u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(m2_batched ? I.attn_dec_m2 : I.attn_dec)];
            bind_buffers(enc, {I.yg, kv0, kv1, I.z, splits == 1u ? I.gn : I.split_o, splits == 1u ? I.dummy : I.split_lse});
            [enc setBytes:&up length:sizeof(up) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, splits, grid_m) threadsPerThreadgroup:MTLSizeMake(32u * (d.Hq / d.Hkv), 1, 1)];
            if (splits > 1u) {
                barrier(enc);
                I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, I.z, I.gn, up);
            }
            barrier(enc);
        }
        encode_out(enc, w.o, I.gn, y, M, h, inject);
        return;
    }
    encode_linear(enc, w.q, x, 0, qp, 0, M);
    encode_linear(enc, w.k, x, 0, kp, 0, M);
    encode_linear(enc, w.v, x, 0, vp, 0, M);
    encode_attn_core(enc, w, c, x, M, pos, /*proj_barrier=*/true, /*idx_ready=*/false, phys_pt);
    encode_out(enc, w.o, I.gn, y, M, h, inject);
}

// proj_barrier: the caller recorded the q/k/v projections without a barrier after them (this records the indexer projection
// next to them, then the barrier); else it put a barrier after them (the indexer projection gets its own).
void Branches::encode_attn_core(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, uint32_t M, uint32_t pos,
                                bool proj_barrier, bool idx_ready, id phys_pt) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (!d.paged_kv && uint64_t(pos) + M > c.cap)
        throw std::runtime_error("qwen4: attention at positions " + std::to_string(pos) + ".." + std::to_string(pos + M - 1) +
                                 " is past the KV cache capacity of " + std::to_string(c.cap) + " tokens");
    id qp = I.qkv, kp = I.q, vp = I.k, aq = I.yg, gate = I.z, ao = I.gn;   // aliases, see Impl
    id kv0 = d.paged_kv ? c.buf_slab_table : c.k;
    id kv1 = d.paged_kv ? phys_pt : c.v;
    const uint32_t kv_len = pos + M;
    // QSA: the full index_qk_proj when this chunk selects, else only its key rows (the block keys are kept from the start).
    const bool qsa = I.has_qsa && w.idx.proj.out != 0, sparse = qsa && I.qsa.sparse(pos, M);
    if (qsa && !idx_ready) encode_linear(enc, sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    if (proj_barrier || (qsa && !idx_ready)) barrier(enc);

    if (M <= kDecodeRows) {
        const struct {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
            float rope_theta, eps;
        } apr{M,
              pos,
              d.rotary_dim,
              qsa ? (sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u,
              qsa ? (sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u,
              qsa ? I.qsa.ring_mask() : 0u,
              sparse ? 1u : 0u,
              0u,
              d.rope_theta,
              d.eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_prep];
        if (qsa) {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, aq, gate, kv0, kv1, I.qsa.proj(), w.idx.q_ln, w.idx.k_ln,
                               I.qsa.q_buf(), c.idx.ring, d.paged_kv ? I.dummy : c.idx.bkeys});
        } else {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, aq, gate, kv0, kv1, I.dummy, I.dummy, I.dummy,
                               I.dummy, I.dummy, I.dummy});
        }
        [enc setBytes:&apr length:sizeof(apr) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq + d.Hkv + (qsa ? (d.qsa_dims.IH + 1u) : 0u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        const FullAttnParams fp{M,          d.Hq, d.Hkv, d.Dh, d.rotary_dim, pos, kv_len, d.rope_theta, d.eps,
                                1.0f / std::sqrt(float(d.Dh)), 1u, 0, 0u, 0u};
        I.attn_exec.encode_q_prep(enc, qp, w.q_norm, aq, gate, fp);
        I.attn_exec.encode_kv_prep(enc, kp, vp, w.k_norm, fp, kv0, kv1, d.paged_kv);
        if (qsa) I.qsa.encode_prep(enc, w.idx, c.idx, M, pos, sparse, phys_pt);
    }
    barrier(enc);
    if (sparse) {
        encode_attn_sparse(enc, c, M, pos, phys_pt);
        return;
    }

    // Causal attention over kv_len keys, out * sigmoid(gate) as half [M, Hq Dh].
    const uint32_t BQ = 24u;
    if (M <= kDecodeRows && !(M >= 2u && kv_len >= 512u && M * kv_len >= 2560u)) {
        // Dedicated FP32-accumulating GQA FlashDecoding pass for short dense context (M == 2 batched over one KV pass).
        const bool m2_batched = (M == 2u && I.attn_dec_m2 != nil);
        const uint32_t grid_m = m2_batched ? 1u : M;
        uint32_t splits = 1u;
        if (kv_len > 64u) {
            const uint32_t target_tgs = 2u * I.gpu_cores;
            const uint32_t max_by_len = std::max(1u, ceil_div(kv_len, 16u));
            const uint32_t max_by_ws = std::max(1u, kMaxSplitSlots / std::max(1u, M * d.Hq));
            splits = std::min({ceil_div(target_tgs, std::max(1u, grid_m * d.Hkv)), max_by_len, max_by_ws, 64u});
            const uint32_t chunk = ((kv_len + splits - 1u) / splits + 7u) & ~7u;
            splits = std::max(1u, ceil_div(kv_len, chunk));
        }
        UnifiedAttnParams up{};
        up.Q_batch = M;
        up.kv_len = kv_len;
        up.q_start_pos = pos;
        up.num_splits = splits;
        up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
        up.use_page_table = d.paged_kv ? 1u : 0u;
        up.num_q_heads = d.Hq;
        up.num_kv_heads = d.Hkv;
        up.head_dim = d.Dh;
        up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(m2_batched ? I.attn_dec_m2 : I.attn_dec)];
        bind_buffers(enc, {aq, kv0, kv1, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse});
        [enc setBytes:&up length:sizeof(up) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, splits, grid_m) threadsPerThreadgroup:MTLSizeMake(32u * (d.Hq / d.Hkv), 1, 1)];
        if (splits > 1u) {
            barrier(enc);
            I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, gate, ao, up);
        }
        barrier(enc);
        return;
    }
    const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ, d.kv_bits);
    UnifiedAttnParams up{};
    up.Q_batch = M;
    up.kv_len = kv_len;
    up.q_start_pos = pos;
    up.num_splits = splits;
    up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
    up.mask_mode = 0u;
    up.mask_base_pos = pos;
    up.min_q_pos = pos;
    up.max_q_pos = pos + M - 1u;
    up.use_page_table = d.paged_kv ? 2u : 0u;
    up.num_q_heads = d.Hq;
    up.num_kv_heads = d.Hkv;
    up.head_dim = d.Dh;
    up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
    I.attn_exec.encode_2d_with_combine(enc, aq, kv0, kv1, nil, nil, gate, ao, I.split_o, I.split_lse, I.dummy, up, BQ);
    barrier(enc);
}

void Branches::encode_kv_copy_page(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t src_entry, uint32_t dst_entry,
                                   uint32_t num_tokens, bool copy_bkeys) {
    const Impl& I = *impl_;
    if (I.kv_copy_page == nil || num_tokens == 0u) return;
    const struct { uint32_t src_entry, dst_entry, num_tokens, copy_bkeys; } cp{
        src_entry, dst_entry, num_tokens, copy_bkeys ? 1u : 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_copy_page];
    [enc setBuffer:(id<MTLBuffer>)c.buf_slab_table offset:0 atIndex:0];
    [enc setBytes:&cp length:sizeof(cp) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.Hkv, num_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Branches::encode_kv_paged_transfer(id<MTLComputeCommandEncoder> enc, const KvCache& c, id phys_pt, id flat_buf, size_t k_off,
                                        size_t v_off, size_t ks_off, size_t vs_off, size_t bk_off, uint32_t start_tok,
                                        uint32_t num_tokens, bool load, bool has_bkeys) {
    const Impl& I = *impl_;
    if (I.kv_paged_transfer == nil || num_tokens == 0u) return;
    const struct { uint32_t start_tok, num_tokens, dir, has_bkeys; } tp{
        start_tok, num_tokens, load ? 1u : 0u, has_bkeys ? 1u : 0u};
    const bool has_sb = I.d.kv_bits < 16u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_paged_transfer];
    bind_buffers(enc, {c.buf_slab_table, phys_pt, {flat_buf, k_off}, {flat_buf, v_off}});
    [enc setBuffer:(id<MTLBuffer>)(has_sb ? flat_buf : I.dummy) offset:(has_sb ? ks_off : 0u) atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)(has_sb ? flat_buf : I.dummy) offset:(has_sb ? vs_off : 0u) atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)(has_bkeys ? flat_buf : I.dummy) offset:(has_bkeys ? bk_off : 0u) atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.Hkv, num_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

id Branches::proj_buf(bool attn, int i) const {
    const Impl& I = *impl_;
    if (attn) return i == 0 ? I.qkv : (i == 1 ? I.q : I.k);
    return i == 0 ? I.qkv : I.z;
}

id Branches::core_out() const { return impl_->gn; }

void Branches::encode_transpose(id<MTLComputeCommandEncoder> enc, bool to_float, id src, size_t src_off, uint32_t ss, id dst,
                                size_t dst_off, uint32_t ds, uint32_t R, uint32_t C) {
    if (R == 0 || C == 0) return;
    struct { uint32_t R, C, ss, ds; } const rt{R, C, ss, ds};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(to_float ? impl_->tr_h2f : impl_->tr_h2h)];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&rt length:sizeof(rt) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(C, 32u), ceil_div(R, 32u), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

void Branches::encode_attn_sparse(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t M, uint32_t pos, id phys_pt) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    id aq = I.yg, gate = I.z, ao = I.gn;   // as in encode_attn
    I.qsa.encode_select(enc, c.idx, M, pos, 3, phys_pt);
    barrier(enc);
    // Each token reads at most topk + 1 blocks; one threadgroup per (token, KV head) and split.
    const QsaDims& qd = I.qsa.dims();
    id kv0 = d.paged_kv ? c.buf_slab_table : c.k;
    id kv1 = d.paged_kv ? phys_pt : c.v;
    uint32_t splits = choose_splits((qd.topk + 1u) * qd.compress, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots,
                                    d.Hq / d.Hkv, d.kv_bits);
    const uint32_t max_sp_ws = std::max(1u, kMaxSplitSlots / std::max(1u, M * d.Hq));
    if (M >= 4u && M <= 32u && (qd.topk + 1u) * qd.compress >= 1024u) {
        // Align (M * Hkv * splits) to an exact multiple of gpu_cores (e.g. splits=10 on 40-core M4 Max for M=8/16/24/32).
        uint32_t a = std::max(1u, M * d.Hkv), b = std::max(1u, I.gpu_cores);
        while (b != 0u) { const uint32_t r = a % b; a = b; b = r; }
        const uint32_t wave_step = std::max(1u, I.gpu_cores / a);
        const uint32_t max_sp = std::min({max_sp_ws, std::max(1u, ((qd.topk + 1u) * qd.compress) / 128u), 12u});
        uint32_t best_sp = splits;
        for (uint32_t k = wave_step; k <= max_sp; k += wave_step) {
            if (k >= 8u) best_sp = k;
        }
        splits = std::min(std::max(splits, best_sp), max_sp_ws);
    }
    I.qsa.encode_attn(enc, aq, kv0, kv1, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse, M, pos, splits);
    if (splits > 1u) {
        barrier(enc);
        UnifiedAttnParams up{};
        up.Q_batch = M;
        up.num_splits = splits;
        up.num_q_heads = d.Hq;
        up.num_kv_heads = d.Hkv;
        up.head_dim = d.Dh;
        up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
        I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, gate, ao, up);
    }
    barrier(enc);
}

void Branches::encode_attn_tree(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y,
                                const VerifyTree& tree, uint32_t base_pos, id h, id inject, id phys_pt) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    const uint32_t M = tree.n_nodes;
    if (M == 0u || M > kVerifyRows)
        throw std::runtime_error("qwen4: encode_attn_tree M outside 1..kVerifyRows");
    if (!d.paged_kv && uint64_t(base_pos) + M > c.cap)
        throw std::runtime_error("qwen4: encode_attn_tree past flat KV capacity");
    id qp = I.qkv, kp = I.q, vp = I.k;
    const bool qsa = I.has_qsa && w.idx.proj.out != 0u;
    const bool sparse = qsa && I.qsa.sparse_tree(base_pos, tree.max_depth);
    id kv0 = d.paged_kv ? c.buf_slab_table : c.k;
    id kv1 = d.paged_kv ? phys_pt : c.v;

    // 1. Input projections (fused Q/K/V/idx).
    const bool can_fused_m2 = (M <= 2u) && ((qsa && I.attn_in_dense[0] != nil && I.attn_in_sparse[0] != nil) || (!qsa && I.attn_in3[0] != nil));
    const bool can_fused_m8 = (M >= 3u) && ((qsa && I.attn_in_dense_m8[0] != nil && I.attn_in_sparse_m8[0] != nil) || (!qsa && I.attn_in3_m8[0] != nil));
    if (can_fused_m2 || can_fused_m8) {
        const Q4W& iw = qsa ? (sparse ? w.idx.proj : w.idx.proj_k) : w.v;
        const uint32_t total_n = w.q.out + w.k.out + w.v.out + (qsa ? iw.out : 0u);
        const bool all_a16 = Impl::q4_a16(w.q) && Impl::q4_a16(w.k) && Impl::q4_a16(w.v) && (!qsa || Impl::q4_a16(iw));
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((Impl::q4_a2(w.q) && Impl::q4_a2(w.k) && Impl::q4_a2(w.v) && (!qsa || Impl::q4_a2(iw))) ? 1 : 0);
        const bool attn_tile_g32 = w.q.tile.valid() && w.k.tile.valid() && w.v.tile.valid() && (!qsa || iw.tile.valid()) &&
                                   w.q.group_size == 32u && w.k.group_size == 32u && w.v.group_size == 32u && (!qsa || iw.group_size == 32u);
        const bool attn_tile_g64 = w.q.tile.valid() && w.k.tile.valid() && w.v.tile.valid() && (!qsa || iw.tile.valid()) &&
                                   w.q.group_size == 64u && w.k.group_size == 64u && w.v.group_size == 64u && (!qsa || iw.group_size == 64u);
        if (M == 1u) {
            id pso = qsa ? (sparse ? I.attn_in_sparse[tier] : I.attn_in_dense[tier]) : I.attn_in3[tier];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qp, kp, vp, qsa ? I.qsa.proj() : I.dummy});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            id pso = qsa ? (sparse ? I.attn_in_sparse_m2[tier] : I.attn_in_dense_m2[tier]) : I.attn_in3_m2[tier];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qp, kp, vp, qsa ? I.qsa.proj() : I.dummy});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (qsa) {
            const QmmParams qpm{M, total_n, d.D, 0u};
            id t320_m24_pso = sparse ? I.attn_in_sparse_t320_m24 : I.attn_in_dense_t320_m24;
            id t320_m16_pso = sparse ? I.attn_in_sparse_t320_m16 : I.attn_in_dense_t320_m16;
            id t320_pso = sparse ? I.attn_in_sparse_t320_m8 : I.attn_in_dense_t320_m8;
            id t288_m16_pso = sparse ? I.attn_in_sparse_t288_m16 : I.attn_in_dense_t288_m16;
            id t288_pso = sparse ? I.attn_in_sparse_t288_m8 : I.attn_in_dense_t288_m8;
            if (M >= 17u && M <= 24u && t320_m24_pso != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t320_m24_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && t320_m16_pso != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t320_m16_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (t320_pso != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t320_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && t288_m16_pso != nil && attn_tile_g64) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t288_m16_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (t288_pso != nil && attn_tile_g64) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t288_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(sparse ? I.attn_in_sparse_m8[al] : I.attn_in_dense_m8[al])];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                                   x, qp, kp, vp, I.qsa.proj()});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / I.attn_in_qsa_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            const QmmParams qpm{M, total_n, d.D, 0u};
            if (M >= 17u && M <= 24u && I.attn_in3_t320_m24 != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t320_m24];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && I.attn_in3_t320_m16 != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t320_m16];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (I.attn_in3_t320_m8 != nil && attn_tile_g32) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t320_m8];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M >= 9u && I.attn_in3_t288_m16 != nil && attn_tile_g64) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_t288_m16];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, w.v.tile, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_m8[al]];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b,
                                   w.v.w, w.v.s, w.v.b, x, qp, kp, vp, I.dummy});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / I.attn_in3_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    } else {
        encode_linear(enc, w.q, x, 0, qp, 0, M);
        encode_linear(enc, w.k, x, 0, kp, 0, M);
        encode_linear(enc, w.v, x, 0, vp, 0, M);
        if (qsa) encode_linear(enc, sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    }
    barrier(enc);

    // 2. Tree-exact Q/K/V/QSA prep: RoPE at base_pos + depth[t], KV at slot base_pos + t, QSA raw K -> c.idx.tree_raw_k.
    struct {
        uint32_t M, base_pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
        float rope_theta, eps;
        uint32_t depth[32];
    } apr{};
    apr.M = M;
    apr.base_pos = base_pos;
    apr.rotary_dim = d.rotary_dim;
    apr.proj_stride = qsa ? (sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u;
    apr.k_off = qsa ? (sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u;
    apr.ring_mask = qsa ? I.qsa.ring_mask() : 0u;
    apr.do_q = sparse ? 1u : 0u;
    apr.rope_theta = d.rope_theta;
    apr.eps = d.eps;
    for (uint32_t i = 0u; i < M; ++i) apr.depth[i] = tree.depth[i];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_prep_tree];
    if (qsa) {
        bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, I.yg, I.z, kv0, kv1,
                           I.qsa.proj(), w.idx.q_ln, I.qsa.q_buf(), c.idx.tree_raw_k});
    } else {
        bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, I.yg, I.z, kv0, kv1,
                           I.dummy, I.dummy, I.dummy, I.dummy});
    }
    [enc setBytes:&apr length:sizeof(apr) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(d.Hq + d.Hkv + (qsa ? (d.qsa_dims.IH + 1u) : 0u), M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    barrier(enc);

    // 3. Attention core: either tree-exact sparse QSA or dense UnifiedAttn mask_mode=1.
    if (sparse) {
        QsaTreeMetaHost meta{};
        meta.base_pos = base_pos;
        meta.M = M;
        meta.nb_prefix = base_pos / d.qsa_dims.compress;
        for (uint32_t i = 0u; i < M; ++i) meta.depth[i] = tree.depth[i];
        std::memcpy(meta.anc_at_depth, tree.anc_at_depth, sizeof(meta.anc_at_depth));
        I.qsa.encode_select_tree(enc, w.idx, c.idx, meta, phys_pt);
        barrier(enc);
        const QsaDims& qd = I.qsa.dims();
        uint32_t splits = choose_splits((qd.topk + 1u) * qd.compress, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs,
                                        kMaxSplitSlots, d.Hq / d.Hkv, d.kv_bits);
        const uint32_t max_sp_ws = std::max(1u, kMaxSplitSlots / std::max(1u, M * d.Hq));
        if (M >= 4u && M <= 32u && (qd.topk + 1u) * qd.compress >= 1024u) {
            uint32_t a = std::max(1u, M * d.Hkv), b = std::max(1u, I.gpu_cores);
            while (b != 0u) { const uint32_t r = a % b; a = b; b = r; }
            const uint32_t wave_step = std::max(1u, I.gpu_cores / a);
            const uint32_t max_sp = std::min({max_sp_ws, std::max(1u, ((qd.topk + 1u) * qd.compress) / 128u), 12u});
            uint32_t best_sp = splits;
            for (uint32_t k = wave_step; k <= max_sp; k += wave_step) {
                if (k >= 8u) best_sp = k;
            }
            splits = std::min(std::max(splits, best_sp), max_sp_ws);
        }
        I.qsa.encode_attn_tree(enc, I.yg, kv0, kv1, I.z, splits == 1u ? I.gn : I.split_o,
                               splits == 1u ? I.dummy : I.split_lse, meta, splits);
        if (splits > 1u) {
            barrier(enc);
            UnifiedAttnParams up{};
            up.Q_batch = M;
            up.num_splits = splits;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, I.z, I.gn, up);
        }
        barrier(enc);
    } else {
        uint32_t* dm = static_cast<uint32_t*>([(id<MTLBuffer>)I.dag_masks contents]);
        std::memset(dm, 0, size_t(kVerifyRows) * 8u * sizeof(uint32_t));
        for (uint32_t qt = 0u; qt < M; ++qt) {
            dm[qt * 8u + 0u] = base_pos + qt;
            dm[qt * 8u + 1u] = base_pos + tree.depth[qt];
            dm[qt * 8u + 2u] = tree.anc_mask[qt];
        }
        const uint32_t kv_len = base_pos + M;
        const uint32_t BQ = 24u;
        const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs,
                                              kMaxSplitSlots, BQ, d.kv_bits);
        UnifiedAttnParams up{};
        up.Q_batch = M;
        up.kv_len = kv_len;
        up.q_start_pos = base_pos;
        up.num_splits = splits;
        up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
        up.mask_mode = 1u;
        up.mask_base_pos = base_pos;
        up.min_q_pos = base_pos;
        up.max_q_pos = base_pos + M - 1u;
        up.use_page_table = d.paged_kv ? 2u : 0u;
        up.num_q_heads = d.Hq;
        up.num_kv_heads = d.Hkv;
        up.head_dim = d.Dh;
        up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
        I.attn_exec.encode_2d_with_combine(enc, I.yg, kv0, kv1, nil, nil, I.z, I.gn, I.split_o, I.split_lse, I.dag_masks, up, BQ);
        barrier(enc);
    }
    encode_out(enc, w.o, I.gn, y, M, h, inject);
}

void Branches::encode_kv_compact_path(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t base_pos,
                                      const VerifyCommitPath& path, id phys_pt) {
    const Impl& I = *impl_;
    if (path.keep == 0u || path.is_linear) return;
    struct {
        uint32_t base_pos, keep, pad0, pad1;
        uint32_t path[32];
    } cp{};
    cp.base_pos = base_pos;
    cp.keep = path.keep;
    for (uint32_t i = 0u; i < path.keep; ++i) cp.path[i] = path.path[i];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_compact_path];
    if (I.d.paged_kv) {
        bind_buffers(enc, {c.buf_slab_table, phys_pt});
    } else {
        bind_buffers(enc, {c.k, c.v});
    }
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.Hkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Branches::encode_qsa_commit_path(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c,
                                      uint32_t base_pos, const VerifyCommitPath& path, id phys_pt) {
    Impl& I = *impl_;
    if (!I.has_qsa || w.idx.proj.out == 0u || path.keep == 0u) return;
    I.qsa.encode_commit_path(enc, w.idx, c.idx, base_pos, path.path, path.keep, phys_pt);
}

void Branches::encode_head_argmax(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                  id argmax_out, size_t logits_off, size_t argmax_off, bool skip_logits) {
    const Impl& I = *impl_;
    if (I.head_max == nil || head.out != I.head_n || head.in != I.head_k)
        throw std::runtime_error("qwen4: the LM head kernels were not generated for this weight");
    const uint32_t n_tg = ceil_div(head.out, 8u);
    const QmmParams qp{1u, head.out, head.in, skip_logits ? 1u : 0u};   // add_residual=1 skips writing [V] shared logits
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.head_max];
    if (head.tile.valid() && ((head.bits == 6u && head.tile_bits == 6u) || (head.bits == 4u && head.tile_bits == 4u))) {
        bind_buffers(enc, {head.tile, {x, x_off}, {logits, logits_off}, I.parts});
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
    } else {
        bind_buffers(enc, {head.w, head.s, head.b, {x, x_off}, {logits, logits_off}, I.parts});
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    barrier(enc);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.argmax2];
    bind_buffers(enc, {I.parts, {argmax_out, argmax_off}});
    [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Branches::encode_head_argmax_rows(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, id logits, id argmax_out,
                                       uint32_t M, bool write_logits) {
    encode_head_argmax_rows_at(enc, head, x, 0, logits, 0, argmax_out, 0, M, write_logits);
}

void Branches::encode_head_argmax_rows_at(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                          size_t logits_off, id argmax_out, size_t argmax_off, uint32_t M, bool write_logits) {
    if (M == 0 || M > kVerifyRows) throw std::runtime_error("qwen4: encode_head_argmax_rows takes 1.." + std::to_string(kVerifyRows) + " rows");
    const size_t D = impl_->head_k, V = impl_->head_n;
    const bool use_sb_m32 = head.tile.valid() && ((head.bits == 6u && head.tile_bits == 6u) || (head.bits == 4u && head.tile_bits == 4u)) && impl_->head_mma16 != nil;
    const uint32_t step = (impl_->head_mma32 != nil || use_sb_m32) ? 32u : ((impl_->head_mma16 != nil) ? 16u : ((impl_->head_mma8 != nil) ? 8u : 16u));
    for (uint32_t m0 = 0; m0 < M; m0 += step)
        impl_->head_rows_impl(enc, head, x, x_off + size_t(m0) * D * 2u, logits, logits_off + size_t(m0) * V * 4u, argmax_out,
                              argmax_off + size_t(m0) * 4u, std::min(step, M - m0), m0, write_logits);
}

void Branches::encode_copy_f32(id<MTLComputeCommandEncoder> enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t n) {
    [enc setComputePipelineState:(id<MTLComputePipelineState>)impl_->copy];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Branches::encode_gdn_rows(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState* const* s, id x, id y, uint32_t M,
                               id h, id inject) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0u || M > kDecodeRows || s == nullptr)
        throw std::runtime_error("qwen4: encode_gdn_rows requires 1..kDecodeRows rows and states");
    if (w.a.out != d.Hv || w.b.out != d.Hv || w.qkv.out != d.C() || w.z.out != d.Hv * d.Dv || w.out.out != d.D)
        throw std::runtime_error("qwen4: GatedDeltaNet weights do not match the configured shapes");
    id gdn_pso = (I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
    if (gdn_pso == nil) throw std::runtime_error("qwen4: GDN decode core kernel unavailable for batched decode");

    if (!I.gdn_in_rows(enc, w, x, M)) {
        encode_linear(enc, w.qkv, x, 0, I.qkv, 0, M);
        encode_linear(enc, w.z, x, 0, I.z, 0, M);
        const QmmParams qp{M, d.Hv, d.D, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(M <= 8u ? I.ab8 : I.ab16)];
        bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, I.a, I.b});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier(enc);

    const size_t c_bytes = size_t(d.C()) * 4u;
    const size_t ab_bytes = size_t(d.Hv) * 4u;
    const size_t z_bytes = size_t(d.Hv) * d.Dv * 4u;
    const size_t gn_bytes = size_t(d.Hv) * d.Dv * 2u;
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, 1u, 0u, 2u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
    for (uint32_t r = 0u; r < M; ++r) {
        GdnState& sr = *s[r];
        bind_buffers(enc, {{I.qkv, size_t(r) * c_bytes}, w.conv_w, sr.conv, sr.conv_next,
                           {I.a, size_t(r) * ab_bytes}, {I.b, size_t(r) * ab_bytes},
                           w.A_log, w.dt_bias, sr.ssm, {I.z, size_t(r) * z_bytes}, w.norm,
                           {I.gn, size_t(r) * gn_bytes}});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {sr.ssm, I.dummy, I.dummy, I.dummy}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        std::swap(sr.conv, sr.conv_next);
    }
    barrier(enc);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

void Branches::encode_attn_rows(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, const AttnRow* rows,
                                id x, id y, uint32_t M, id h, id inject) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0u || M > kDecodeRows || rows == nullptr)
        throw std::runtime_error("qwen4: encode_attn_rows requires 1..kDecodeRows rows");
    if (!d.paged_kv) throw std::runtime_error("qwen4: encode_attn_rows requires paged KV");
    if (w.q.out != 2u * d.Hq * d.Dh || w.k.out != d.Hkv * d.Dh || w.v.out != d.Hkv * d.Dh || w.o.out != d.D)
        throw std::runtime_error("qwen4: attention weights do not match the configured shapes");
    if (I.attn_prep == nil || I.attn_dec == nil)
        throw std::runtime_error("qwen4: attention decode kernels unavailable for batched decode");

    const bool has_qsa = I.has_qsa && w.idx.proj.out != 0;
    bool any_sparse = false;
    for (uint32_t r = 0u; r < M; ++r)
        if (has_qsa && I.qsa.sparse(rows[r].pos, 1u)) any_sparse = true;

    id qp = I.qkv, kp = I.q, vp = I.k;
    if (!I.attn_in_rows(enc, w, x, M, has_qsa, any_sparse)) {
        encode_linear(enc, w.q, x, 0, qp, 0, M);
        encode_linear(enc, w.k, x, 0, kp, 0, M);
        encode_linear(enc, w.v, x, 0, vp, 0, M);
        if (has_qsa) encode_linear(enc, any_sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    }
    barrier(enc);

    // Phase 2: prep all M rows while qp/kp/vp are live (yg/z/qsa.q_buf do not alias qp/kp/vp or split_o/gn).
    const size_t q_row_f32 = size_t(d.Hq) * d.Dh;
    const size_t kv_row_f32 = size_t(d.Hkv) * d.Dh;
    const uint32_t proj_stride = has_qsa ? (any_sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u;
    const uint32_t k_off = has_qsa ? (any_sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u;
    const size_t bk_elem = d.bkeys_f16 ? 2u : 4u;
    const size_t qsa_q_row_bytes = has_qsa ? size_t(d.qsa_dims.IH) * d.qsa_dims.ID * bk_elem : 0u;
    const uint32_t prep_tgs = d.Hq + d.Hkv + (has_qsa ? (d.qsa_dims.IH + 1u) : 0u);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_prep];
    for (uint32_t r = 0u; r < M; ++r) {
        const bool row_sparse = has_qsa && I.qsa.sparse(rows[r].pos, 1u);
        const struct {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
            float rope_theta, eps;
        } apr{1u,
              rows[r].pos,
              d.rotary_dim,
              proj_stride,
              k_off,
              has_qsa ? I.qsa.ring_mask() : 0u,
              row_sparse ? 1u : 0u,
              0u,
              d.rope_theta,
              d.eps};
        const size_t qp_off = size_t(r) * 2u * q_row_f32 * 4u;
        const size_t kv_off = size_t(r) * kv_row_f32 * 4u;
        const size_t q_off = size_t(r) * q_row_f32 * 4u;
        if (has_qsa) {
            bind_buffers(enc, {{qp, qp_off}, {kp, kv_off}, {vp, kv_off}, w.q_norm, w.k_norm,
                               {I.yg, q_off}, {I.z, q_off}, c.buf_slab_table, rows[r].phys_pt,
                               {I.qsa.proj(), size_t(r) * proj_stride * 4u}, w.idx.q_ln, w.idx.k_ln,
                               {I.qsa.q_buf(), size_t(r) * qsa_q_row_bytes}, rows[r].ring, I.dummy});
        } else {
            bind_buffers(enc, {{qp, qp_off}, {kp, kv_off}, {vp, kv_off}, w.q_norm, w.k_norm,
                               {I.yg, q_off}, {I.z, q_off}, c.buf_slab_table, rows[r].phys_pt,
                               I.dummy, I.dummy, I.dummy, I.dummy, I.dummy, I.dummy});
        }
        [enc setBytes:&apr length:sizeof(apr) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(prep_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    barrier(enc);

    // Phase 3: per-row attention into I.row_stage[r].
    bool prev_open = false;
    for (uint32_t r = 0u; r < M; ++r) {
        const bool row_sparse = has_qsa && I.qsa.sparse(rows[r].pos, 1u);
        const size_t q_off = size_t(r) * q_row_f32 * 4u;
        const size_t out_off = size_t(r) * q_row_f32 * 2u;
        if (row_sparse) {
            if (r > 0u) {
                if (prev_open) barrier(enc);
                encode_copy_f32(enc, I.qsa.q_buf(), size_t(r) * qsa_q_row_bytes, I.qsa.q_buf(), 0,
                                static_cast<uint32_t>(qsa_q_row_bytes / 4u));
                encode_copy_f32(enc, I.yg, q_off, I.yg, 0, static_cast<uint32_t>(q_row_f32));
                encode_copy_f32(enc, I.z, q_off, I.z, 0, static_cast<uint32_t>(q_row_f32));
                barrier(enc);
            }
            encode_attn_sparse(enc, c, 1u, rows[r].pos, rows[r].phys_pt);
            encode_copy_f32(enc, I.gn, 0, I.row_stage, out_off, static_cast<uint32_t>(q_row_f32 / 2u));
            barrier(enc);
            prev_open = false;
        } else {
            const uint32_t kv_len = rows[r].pos + 1u;
            uint32_t splits = 1u;
            if (kv_len > 64u) {
                const uint32_t target_tgs = 2u * I.gpu_cores;
                const uint32_t max_by_len = std::max(1u, ceil_div(kv_len, 16u));
                const uint32_t max_by_ws = std::max(1u, kMaxSplitSlots / std::max(1u, d.Hq));
                splits = std::min({ceil_div(target_tgs, std::max(1u, d.Hkv)), max_by_len, max_by_ws, 64u});
                const uint32_t chunk = ((kv_len + splits - 1u) / splits + 7u) & ~7u;
                splits = std::max(1u, ceil_div(kv_len, chunk));
            }
            UnifiedAttnParams up{};
            up.Q_batch = 1u;
            up.kv_len = kv_len;
            up.q_start_pos = rows[r].pos;
            up.num_splits = splits;
            up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            up.use_page_table = 1u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_dec];
            bind_buffers(enc, {{I.yg, q_off}, c.buf_slab_table, rows[r].phys_pt, {I.z, q_off},
                               splits == 1u ? BufferBinding{I.row_stage, out_off} : BufferBinding{I.split_o, 0u},
                               splits == 1u ? BufferBinding{I.dummy, 0u} : BufferBinding{I.split_lse, 0u}});
            [enc setBytes:&up length:sizeof(up) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, splits, 1) threadsPerThreadgroup:MTLSizeMake(32u * (d.Hq / d.Hkv), 1, 1)];
            if (splits > 1u) {
                barrier(enc);
                I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, I.z, I.row_stage, up, q_off, out_off);
                barrier(enc);
                prev_open = false;
            } else {
                prev_open = true;
            }
        }
    }
    if (prev_open) barrier(enc);
    encode_out(enc, w.o, I.row_stage, y, M, h, inject);
}

void Branches::encode_gdn_spans_verify(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, const GdnSpan* spans,
                                       uint32_t n_spans, GdnVerify& v, id x, id y, uint32_t M, id h, id inject) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0u || M > kDecodeRows || spans == nullptr || n_spans == 0u)
        throw std::runtime_error("qwen4: encode_gdn_spans_verify requires 1..kDecodeRows rows and spans");
    if (w.a.out != d.Hv || w.b.out != d.Hv || w.qkv.out != d.C() || w.z.out != d.Hv * d.Dv || w.out.out != d.D)
        throw std::runtime_error("qwen4: GatedDeltaNet weights do not match the configured shapes");

    // Write all M rows' qkv directly into v.qkv[0] (bank 0, sized to kVerifyRows >= kDecodeRows).
    id qkv_dst = v.qkv[0];
    if ((M <= 2u && I.gdn_in[0] != nil) || (M >= 3u && I.gdn_in_m8[0] != nil)) {
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        const bool all_a16 = Impl::q4_a16(w.qkv) && Impl::q4_a16(w.z) && Impl::q4_a16(w.a) && Impl::q4_a16(w.b);
        const int al = all_a16 ? 1 : 0;
        const int tier = all_a16 ? 2 : ((Impl::q4_a2(w.qkv) && Impl::q4_a2(w.z) && Impl::q4_a2(w.a) && Impl::q4_a2(w.b)) ? 1 : 0);
        const bool all_tile_g32 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 32u && w.z.group_size == 32u && w.a.group_size == 32u && w.b.group_size == 32u;
        const bool all_tile_g64 = w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid() &&
                                  w.qkv.group_size == 64u && w.z.group_size == 64u && w.a.group_size == 64u && w.b.group_size == 64u;
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m2[tier]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M >= 9u && I.gdn_in_t320_m16 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m16];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (I.gdn_in_t320_m8 != nil && all_tile_g32) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t320_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 16u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (I.gdn_in_t288_m8 != nil && all_tile_g64) {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_t288_m8];
            bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m8[al]];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.gdn_in_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        encode_linear(enc, w.qkv, x, 0, qkv_dst, 0, M);
        encode_linear(enc, w.z, x, 0, I.z, 0, M);
        const QmmParams qp{M, d.Hv, d.D, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(M <= 8u ? I.ab8 : I.ab16)];
        bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, I.a, I.b});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier(enc);

    const size_t c_bytes = size_t(d.C()) * 4u;
    const size_t ab_bytes = size_t(d.Hv) * 4u;
    const size_t z_bytes = size_t(d.Hv) * d.Dv * 4u;
    const size_t gn_bytes = size_t(d.Hv) * d.Dv * 2u;
    const size_t tape_bytes = (size_t(d.Hk) * d.Dk + size_t(d.Hv) * d.Dv + 2u * d.Hv) * 4u;

    for (uint32_t i = 0u; i < n_spans; ++i) {
        GdnState& sr = *spans[i].state;
        const uint32_t off = spans[i].row_off;
        const uint32_t nr = spans[i].n_rows;
        const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, nr, 0u, 1u, 0u};
        if (nr > 8u && I.gdn_core_512_p1 != nil && I.gdn_core_512_p2 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p1];
            bind_buffers(enc, {{qkv_dst, size_t(off) * c_bytes}, w.conv_w, sr.conv, sr.conv_next,
                               {I.a, size_t(off) * ab_bytes}, {I.b, size_t(off) * ab_bytes}, w.A_log, w.dt_bias});
            [enc setBytes:&cp length:sizeof(cp) atIndex:8];
            bind_buffers(enc, {I.dummy, {v.tape[0], size_t(off) * tape_bytes}, I.qkv}, 9);
            [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
            barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p2];
            bind_buffers(enc, {sr.ssm, {I.z, size_t(off) * z_bytes}, w.norm, {I.gn, size_t(off) * gn_bytes}});
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            bind_buffers(enc, {sr.ssm, I.dummy, {v.tape[0], size_t(off) * tape_bytes}, I.qkv}, 5);
            [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
            barrier(enc);
        } else {
            id gdn_pso = (nr <= 1u && I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
            bind_buffers(enc, {{qkv_dst, size_t(off) * c_bytes}, w.conv_w, sr.conv, sr.conv_next,
                               {I.a, size_t(off) * ab_bytes}, {I.b, size_t(off) * ab_bytes},
                               w.A_log, w.dt_bias, sr.ssm, {I.z, size_t(off) * z_bytes}, w.norm,
                               {I.gn, size_t(off) * gn_bytes}});
            [enc setBytes:&cp length:sizeof(cp) atIndex:12];
            bind_buffers(enc, {sr.ssm, I.dummy, I.dummy, {v.tape[0], size_t(off) * tape_bytes}}, 13);
            [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        }
    }
    v.cur = 0u;
    barrier(enc);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

void Branches::encode_gdn_commit_slice(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s,
                                       const GdnVerify& v, uint32_t row_off, uint32_t keep) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (keep == 0u || row_off + keep > kVerifyRows)
        throw std::runtime_error("qwen4: encode_gdn_commit_slice row_off/keep out of range");
    const size_t c_bytes = size_t(d.C()) * 4u;
    const size_t tape_bytes = (size_t(d.Hk) * d.Dk + size_t(d.Hv) * d.Dv + 2u * d.Hv) * 4u;
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), -1.0f, d.Dk, d.Dv, 0u, keep, 0u, 0u};
    id gdn_pso = (I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
    bind_buffers(enc, {I.dummy, w.conv_w, s.conv, s.conv_next, I.dummy, I.dummy, w.A_log, w.dt_bias, s.ssm, I.dummy, w.norm, I.dummy});
    [enc setBytes:&cp length:sizeof(cp) atIndex:12];
    bind_buffers(enc, {s.ssm, {v.qkv[0], size_t(row_off) * c_bytes}, {v.tape[0], size_t(row_off) * tape_bytes}, I.dummy}, 13);
    [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    std::swap(s.conv, s.conv_next);
}

void Branches::encode_attn_spans(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c,
                                 const AttnSpan* spans, uint32_t n_spans, id x, id y, uint32_t M, id h, id inject) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0u || M > kDecodeRows || spans == nullptr || n_spans == 0u)
        throw std::runtime_error("qwen4: encode_attn_spans requires 1..kDecodeRows rows and spans");
    if (!d.paged_kv) throw std::runtime_error("qwen4: encode_attn_spans requires paged KV");
    if (w.q.out != 2u * d.Hq * d.Dh || w.k.out != d.Hkv * d.Dh || w.v.out != d.Hkv * d.Dh || w.o.out != d.D)
        throw std::runtime_error("qwen4: attention weights do not match the configured shapes");
    if (I.attn_prep == nil || I.attn_dec == nil)
        throw std::runtime_error("qwen4: attention decode kernels unavailable for batched verify");

    const bool has_qsa = I.has_qsa && w.idx.proj.out != 0;
    bool any_sparse = false;
    uint32_t sum_rows = 0u;
    for (uint32_t i = 0u; i < n_spans; ++i) {
        if (spans[i].n_rows == 0u || spans[i].row_off != sum_rows)
            throw std::runtime_error("qwen4: encode_attn_spans requires contiguous non-empty spans from 0");
        sum_rows += spans[i].n_rows;
        if (has_qsa && I.qsa.sparse(spans[i].pos, spans[i].n_rows)) any_sparse = true;
    }
    if (sum_rows != M) throw std::runtime_error("qwen4: encode_attn_spans sum(n_rows) != M");

    id qp = I.qkv, kp = I.q, vp = I.k;
    if (!I.attn_in_rows(enc, w, x, M, has_qsa, any_sparse)) {
        encode_linear(enc, w.q, x, 0, qp, 0, M);
        encode_linear(enc, w.k, x, 0, kp, 0, M);
        encode_linear(enc, w.v, x, 0, vp, 0, M);
        if (has_qsa) encode_linear(enc, any_sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    }
    barrier(enc);

    const size_t q_row_f32 = size_t(d.Hq) * d.Dh;
    const size_t kv_row_f32 = size_t(d.Hkv) * d.Dh;
    const uint32_t proj_stride = has_qsa ? (any_sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u;
    const uint32_t k_off = has_qsa ? (any_sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u;
    const size_t bk_elem = d.bkeys_f16 ? 2u : 4u;
    const size_t qsa_q_row_bytes = has_qsa ? size_t(d.qsa_dims.IH) * d.qsa_dims.ID * bk_elem : 0u;
    const uint32_t prep_tgs = d.Hq + d.Hkv + (has_qsa ? (d.qsa_dims.IH + 1u) : 0u);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_prep];
    for (uint32_t i = 0u; i < n_spans; ++i) {
        const uint32_t off = spans[i].row_off;
        const uint32_t nr = spans[i].n_rows;
        const bool sp = has_qsa && I.qsa.sparse(spans[i].pos, nr);
        const struct {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
            float rope_theta, eps;
        } apr{nr, spans[i].pos, d.rotary_dim, proj_stride, k_off, has_qsa ? I.qsa.ring_mask() : 0u,
              sp ? 1u : 0u, 0u, d.rope_theta, d.eps};
        const size_t qp_off = size_t(off) * 2u * q_row_f32 * 4u;
        const size_t kv_off = size_t(off) * kv_row_f32 * 4u;
        const size_t q_off = size_t(off) * q_row_f32 * 4u;
        if (has_qsa) {
            bind_buffers(enc, {{qp, qp_off}, {kp, kv_off}, {vp, kv_off}, w.q_norm, w.k_norm,
                               {I.yg, q_off}, {I.z, q_off}, c.buf_slab_table, spans[i].phys_pt,
                               {I.qsa.proj(), size_t(off) * proj_stride * 4u}, w.idx.q_ln, w.idx.k_ln,
                               {I.qsa.q_buf(), size_t(off) * qsa_q_row_bytes}, spans[i].ring, I.dummy});
        } else {
            bind_buffers(enc, {{qp, qp_off}, {kp, kv_off}, {vp, kv_off}, w.q_norm, w.k_norm,
                               {I.yg, q_off}, {I.z, q_off}, c.buf_slab_table, spans[i].phys_pt,
                               I.dummy, I.dummy, I.dummy, I.dummy, I.dummy, I.dummy});
        }
        [enc setBytes:&apr length:sizeof(apr) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(prep_tgs, nr, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    barrier(enc);

    // Safe move of [off..off+nr) -> [0..nr) in f32 elements: bounces through dead I.qkv when ranges overlap (off < nr).
    auto move_to_zero = [&](id buf, uint32_t off, uint32_t nr, size_t row_bytes) {
        if (off == 0u || nr == 0u || row_bytes == 0u) return;
        const uint32_t n_f32 = static_cast<uint32_t>((size_t(nr) * row_bytes) / 4u);
        const size_t src_off = size_t(off) * row_bytes;
        if (off < nr) {
            encode_copy_f32(enc, buf, src_off, I.qkv, 0u, n_f32);
            barrier(enc);
            encode_copy_f32(enc, I.qkv, 0u, buf, 0u, n_f32);
        } else {
            encode_copy_f32(enc, buf, src_off, buf, 0u, n_f32);
        }
    };

    bool prev_open = false;
    for (uint32_t i = 0u; i < n_spans; ++i) {
        const uint32_t off = spans[i].row_off;
        const uint32_t nr = spans[i].n_rows;
        const uint32_t pos = spans[i].pos;
        const uint32_t kv_len = pos + nr;
        const bool sp = has_qsa && I.qsa.sparse(pos, nr);
        const size_t q_off = size_t(off) * q_row_f32 * 4u;
        const size_t out_off = size_t(off) * q_row_f32 * 2u;
        if (sp) {
            if (off > 0u) {
                if (prev_open) barrier(enc);
                move_to_zero(I.qsa.q_buf(), off, nr, qsa_q_row_bytes);
                if (off < nr) barrier(enc);
                move_to_zero(I.yg, off, nr, q_row_f32 * 4u);
                if (off < nr) barrier(enc);
                move_to_zero(I.z, off, nr, q_row_f32 * 4u);
                barrier(enc);
            }
            encode_attn_sparse(enc, c, nr, pos, spans[i].phys_pt);
            encode_copy_f32(enc, I.gn, 0u, I.row_stage, out_off, static_cast<uint32_t>((size_t(nr) * q_row_f32) / 2u));
            barrier(enc);
            prev_open = false;
        } else if (nr >= 2u && kv_len >= 512u && nr * kv_len >= 2560u) {
            if (off > 0u) {
                if (prev_open) barrier(enc);
                move_to_zero(I.yg, off, nr, q_row_f32 * 4u);
                if (off < nr) barrier(enc);
                move_to_zero(I.z, off, nr, q_row_f32 * 4u);
                barrier(enc);
            }
            const uint32_t BQ = 24u;
            const uint32_t splits = choose_splits(kv_len, nr, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ, d.kv_bits);
            UnifiedAttnParams up{};
            up.Q_batch = nr;
            up.kv_len = kv_len;
            up.q_start_pos = pos;
            up.num_splits = splits;
            up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            up.mask_mode = 0u;
            up.mask_base_pos = pos;
            up.min_q_pos = pos;
            up.max_q_pos = pos + nr - 1u;
            up.use_page_table = 2u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            I.attn_exec.encode_2d_with_combine(enc, I.yg, c.buf_slab_table, spans[i].phys_pt, nil, nil,
                                               I.z, I.gn, I.split_o, I.split_lse, I.dummy, up, BQ);
            barrier(enc);
            encode_copy_f32(enc, I.gn, 0u, I.row_stage, out_off, static_cast<uint32_t>((size_t(nr) * q_row_f32) / 2u));
            barrier(enc);
            prev_open = false;
        } else {
            const bool m2_batched = (nr == 2u && I.attn_dec_m2 != nil);
            const uint32_t grid_m = m2_batched ? 1u : nr;
            uint32_t splits = 1u;
            if (kv_len > 64u) {
                const uint32_t target_tgs = 2u * I.gpu_cores;
                const uint32_t max_by_len = std::max(1u, ceil_div(kv_len, 16u));
                const uint32_t max_by_ws = std::max(1u, kMaxSplitSlots / std::max(1u, nr * d.Hq));
                splits = std::min({ceil_div(target_tgs, std::max(1u, grid_m * d.Hkv)), max_by_len, max_by_ws, 64u});
                const uint32_t chunk = ((kv_len + splits - 1u) / splits + 7u) & ~7u;
                splits = std::max(1u, ceil_div(kv_len, chunk));
            }
            UnifiedAttnParams up{};
            up.Q_batch = nr;
            up.kv_len = kv_len;
            up.q_start_pos = pos;
            up.num_splits = splits;
            up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            up.use_page_table = 1u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(m2_batched ? I.attn_dec_m2 : I.attn_dec)];
            bind_buffers(enc, {{I.yg, q_off}, c.buf_slab_table, spans[i].phys_pt, {I.z, q_off},
                               splits == 1u ? BufferBinding{I.row_stage, out_off} : BufferBinding{I.split_o, 0u},
                               splits == 1u ? BufferBinding{I.dummy, 0u} : BufferBinding{I.split_lse, 0u}});
            [enc setBytes:&up length:sizeof(up) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, splits, grid_m) threadsPerThreadgroup:MTLSizeMake(32u * (d.Hq / d.Hkv), 1, 1)];
            if (splits > 1u) {
                barrier(enc);
                I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, I.z, I.row_stage, up, q_off, out_off);
                barrier(enc);
                prev_open = false;
            } else {
                prev_open = true;
            }
        }
    }
    if (prev_open) barrier(enc);
    encode_out(enc, w.o, I.row_stage, y, M, h, inject);
}

}  // namespace q4m
