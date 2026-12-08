#include "qwen38_internal.hpp"

namespace mi {

void Qwen38Model::add_suffix_corpus(const int* tokens, int n_tokens) {
    suffix_cache_.add_repo_doc(tokens, n_tokens);
}


void Qwen38Model::encode_qmm_q4_f16x(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    lin_exec_.encode_linear(enc_id, as_q4_ref(w), x_buf, x_off, y_buf, y_off, M, add_res,
                            buf_sk_part_, static_cast<uint32_t>(hidden_size_));
}

void Qwen38Model::encode_qmm_partials(id enc_id, const Q4Weight& w, id x_buf, size_t x_off, uint32_t M, uint32_t sk) {
    lin_exec_.encode_partials(enc_id, as_q4_ref(w), x_buf, x_off, buf_sk_part_, M, sk);
}

void Qwen38Model::encode_qmm_q4_f16x_and_norm(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
    uint32_t M, const TensorView& next_norm, id normed_buf
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t sk = (M == 1u) ? 2u : mi::linear_sk(w.in_dim);
    encode_qmm_partials(enc, w, x_buf, x_off, M, sk);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_sk_reduce_norm_mt(enc, buf_sk_part_, y_buf, y_off, next_norm, nil, normed_buf, M, w.out_dim, w.in_dim, sk);
}

void Qwen38Model::encode_qmm_q4_f16x_and_dual_norm(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
    uint32_t M, const TensorView& next_norm, id out_f32_buf, id out_f16_buf
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t sk = (M == 1u) ? 2u : mi::linear_sk(w.in_dim);
    encode_qmm_partials(enc, w, x_buf, x_off, M, sk);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_sk_reduce_norm_mt(enc, buf_sk_part_, y_buf, y_off, next_norm, out_f32_buf, out_f16_buf, M, w.out_dim, w.in_dim, sk);
}

void Qwen38Model::encode_sk_reduce_norm_mt(
    id enc_id, id part_y_buf, id hid_buf, size_t hid_off,
    const TensorView& next_norm, id dual_out_f32, id out_f16_buf,
    uint32_t M, uint32_t N, uint32_t K, uint32_t sk
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const QmmSkNormParams sp{M, N, K, 1u, sk, rms_eps_};
    const uint32_t n_tiles = ((N & 3u) == 0u) ? ceil_div(N, 512u) : ceil_div(N, 128u);
    // The two-pass reducer is used for M >= 2 only. At M == 1 the single-pass reducer needs one dispatch
    // and one barrier fewer per call.
    const bool use_mt = (M >= 2u) &&
                        (pso_mma_sk_reduce_rmsnorm_mt_p1_ != nil) &&
                        (dual_out_f32 != nil ? pso_mma_sk_reduce_dual_norm_mt_p2_ != nil
                                             : pso_mma_sk_reduce_rmsnorm_mt_p2_ != nil) &&
                        (buf_sk_part_sq_ != nil) &&
                        (static_cast<size_t>(M) * n_tiles * sizeof(float) <= [(id<MTLBuffer>)buf_sk_part_sq_ length]);
    static const bool use_1pass_norm = []() {
        const char* v = std::getenv("MOMETAL_TFC_1PASS_NORM");
        return !(v != nullptr && std::strcmp(v, "0") == 0);
    }();
    if (use_1pass_norm && M >= 1u && M <= 8u && dual_out_f32 == nil &&
        N == static_cast<uint32_t>(hidden_size_) && N <= 8192u && (N & 3u) == 0u) {
        id p1_pso = (sk == 2u) ? pso_gen_gemv_[2] : ((sk == gen_mlp_sk_) ? pso_tfc_red1_norm_skm_ : nil);
        if (p1_pso != nil && clamp_tg_width(p1_pso, 1024u) == 1024u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)p1_pso];
            bind_buffers(enc, {part_y_buf, {hid_buf, hid_off}, next_norm, out_f16_buf});
            const struct { uint32_t N; float eps; } nr{N, rms_eps_};
            [enc setBytes:&nr length:sizeof(nr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            return;
        }
    }
    const bool use_tfc_red = (M >= 2u) && (dual_out_f32 == nil) && (N == static_cast<uint32_t>(hidden_size_)) &&
                             ((N % 512u) == 0u) && (pso_gen_mlp_[3] != nil) &&
                             (buf_sk_part_sq_ != nil) &&
                             (static_cast<size_t>(M) * n_tiles * sizeof(float) <= [(id<MTLBuffer>)buf_sk_part_sq_ length]) &&
                             ((sk == 2u && pso_tfc_out_red_p1_ != nil) || (sk == gen_mlp_sk_ && pso_gen_mlp_[2] != nil));
    if (use_tfc_red) {
        id p1_pso = (sk == 2u) ? pso_tfc_out_red_p1_ : pso_gen_mlp_[2];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)p1_pso];
        bind_buffers(enc, {part_y_buf, {hid_buf, hid_off}, buf_sk_part_sq_});
        [enc dispatchThreadgroups:MTLSizeMake(N / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[3]];
        bind_buffers(enc, {{hid_buf, hid_off}, next_norm, buf_sk_part_sq_, out_f16_buf});
        const struct { uint32_t N; float eps; } nr{N, rms_eps_};
        [enc setBytes:&nr length:sizeof(nr) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }
    if (use_mt) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_rmsnorm_mt_p1_];
        bind_buffers(enc, {part_y_buf, {hid_buf, hid_off}, buf_sk_part_sq_});
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        id p2_pso = (dual_out_f32 != nil) ? pso_mma_sk_reduce_dual_norm_mt_p2_ : pso_mma_sk_reduce_rmsnorm_mt_p2_;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)p2_pso];
        bind_buffers(enc, {{hid_buf, hid_off}, next_norm, buf_sk_part_sq_, out_f16_buf});
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        if (dual_out_f32 != nil) [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }

    id reduce_pso = (dual_out_f32 != nil) ? pso_mma_sk_reduce_dual_norm_f16_ : pso_mma_sk_reduce_norm_f16_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)reduce_pso];
    bind_buffers(enc, {part_y_buf, {hid_buf, hid_off}, next_norm, out_f16_buf});
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    if (dual_out_f32 != nil) [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(reduce_pso, 1024u), 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// Offline Two-Tier TFC linear and MLP pipelines specialized from embedded tfc_linear_m30.metallib:
// gate/up + SwiGLU for the target, MTP head and DFlash drafter at every row count, all Q4 linear sets,
// and the fused down + reduce + norm paths for the target when the shape fits. MOMETAL_HAND_MLP=1 skips fused paths.

// The MLP block for 1..4 rows with the generated kernels. Returns false when the layer does not match them.
bool Qwen38Model::encode_gen_mlp_small(id enc_id, const LayerWeights& lw, uint32_t M, const TensorView& next_norm, size_t hid_off) {
    if (pso_gen_gemv_[0] == nil || M < 1u || M > 4u) return false;
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_), sk = gen_mlp_sk_;
    if (lw.gate_proj.out_dim != I || lw.gate_proj.in_dim != H || lw.down_proj.out_dim != H || lw.down_proj.in_dim != I) return false;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t tiles = H / 512u;
    if (gen_gemv_uses_[M]++ == 0) std::fprintf(stderr, "[gen-gemv] first use, M=%u\n", M);
    const auto& g = lw.gate_proj; const auto& u = lw.up_proj; const auto& dn = lw.down_proj;
    if (g.tile.buffer != nil && dn.tile.buffer != nil) {
        encode_swiglu(enc, g, u, buf_normed_, 0, buf_mlp_gate_, M);
        barrier();
        const uint32_t dn_sk = (M == 1u) ? 2u : sk;
        encode_qmm_partials(enc, dn, buf_mlp_gate_, 0, M, dn_sk);
        barrier();
        encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, next_norm, nil, buf_normed_, M, H, I, dn_sk);
        return true;
    }
    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[0]];
        bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, buf_normed_, buf_mlp_gate_});
        [enc dispatchThreadgroups:MTLSizeMake(I / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[1]];
        bind_buffers(enc, {dn.w, dn.s, dn.b, buf_mlp_gate_, buf_sk_part_});
        [enc dispatchThreadgroups:MTLSizeMake(H / 8u, 1, 2) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[2]];
        bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}, next_norm, buf_normed_});
        { const struct { uint32_t N; float eps; } nr{H, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        barrier();
        return true;
    }
    QmmParams qp{M, I, H, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[1 + M]];
    bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, buf_normed_, buf_mlp_gate_});
    if (M == 4u) [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(I / (M == 4u ? 8u : 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    if (M < 4u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[4 + M]];
        bind_buffers(enc, {dn.w, dn.s, dn.b, buf_mlp_gate_, buf_sk_part_});
        [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[12]];
        bind_buffers(enc, {dn.w, dn.s, dn.b, buf_mlp_gate_, buf_sk_part_});
        { QmmSkParams sp{M, H, I, 1u, sk}; [enc setBytes:&sp length:sizeof(sp) atIndex:6]; }
        [enc dispatchThreadgroups:MTLSizeMake(H / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[M < 4u ? 6 + M : 10]];
    bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}, buf_sk_part_sq_});
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[11]];
    bind_buffers(enc, {{buf_hidden_, hid_off}, next_norm, buf_sk_part_sq_, buf_normed_});
    { const struct { uint32_t N; float eps; } nr{H, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    return true;
}


// The down projection with residual add for M > 8, with the engine's tile choice. Returns false when not covered.
bool Qwen38Model::encode_gen_down_big(id enc_id, const LayerWeights& lw, uint32_t M, size_t hid_off) {
    if (lw.down_proj.tile.buffer != nil) return false;
    if (pso_gen_nb_[2] == nil || pso_gen_tiled_[1] == nil || M <= 8u) return false;
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_);
    if (lw.down_proj.out_dim != H || lw.down_proj.in_dim != I) return false;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto small = [&](uint32_t m, uint32_t row0) {
        const uint32_t nb = (m <= 8u) ? 1u : ((m <= 16u || (m >= 25u && m <= 32u)) ? 2u : 3u);
        QmmParams qp{m, H, I, 1u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_nb_[1 + nb]];
        bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, {buf_mlp_gate_, static_cast<size_t>(row0) * I * 2u},
                           {buf_hidden_, hid_off + static_cast<size_t>(row0) * H * 4u}});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H / (nb < 3u ? 32u : 16u), ceil_div(m, 8u * nb), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto tiled = [&](uint32_t m) {
        QmmParams qp{m, H, I, 1u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_tiled_[1]];
        bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, buf_mlp_gate_, {buf_hidden_, hid_off}});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H / 64u, ceil_div(m, 64u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    if (gen_nb_uses_++ == 0) std::fprintf(stderr, "[gen-nb] first use (down, M=%u)\n", M);
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {   // tiled rows, then the remainder; they write disjoint rows
        const uint32_t main_m = M & ~63u;
        tiled(main_m);
        small(M - main_m, main_m);
    } else if (M >= 49u) {
        tiled(M);
    } else {
        small(M, 0u);
    }
    return true;
}


// One-row output projection (K = value heads x value dim) with split-K, then reduce + residual + the next RMSNorm.
void Qwen38Model::encode_gen_d1_outproj(id enc_id, const Q4Weight& w, id x_buf, const TensorView& norm) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    if (w.tile.buffer != nil) {
        encode_qmm_partials(enc, w, x_buf, 0, 1u, 2u);
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[5]];
        bind_buffers(enc, {w.w, w.s, w.b, x_buf, buf_sk_part_});
        [enc dispatchThreadgroups:MTLSizeMake(w.out_dim / 8u, 1, 2) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const struct { uint32_t N; float eps; } nr{w.out_dim, rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[6]];
    bind_buffers(enc, {buf_sk_part_, buf_hidden_, norm, buf_normed_});
    [enc setBytes:&nr length:sizeof(nr) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::encode_gen_mlp(id enc_id, const LayerWeights& lw, uint32_t M, const TensorView& next_norm, size_t hid_off) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_);
    const uint32_t tiles = H / 512u;
    if (lw.gate_proj.tile.buffer != nil && lw.down_proj.tile.buffer != nil) {
        if (gen_mlp_uses_++ == 0) std::fprintf(stderr, "[gen-mlp] first use, M=%u, Tile576/Tile288\n", M);
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, M);
        barrier();
        encode_qmm_partials(enc, lw.down_proj, buf_mlp_gate_, 0, M, gen_mlp_sk_);
        barrier();
        encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, next_norm, nil, buf_normed_, M, H, I, gen_mlp_sk_);
        return;
    }
    const int sw_i = q4_pair_aligned16(lw.gate_proj, lw.up_proj) ? 0 : 4;
    const int dn_i = q4_is_aligned16(lw.down_proj) ? 1 : 5;
    if (gen_mlp_uses_++ == 0) std::fprintf(stderr, "[gen-mlp] first use, M=%u, gate/up %s, down %s\n", M,
                                           sw_i == 0 ? "aligned" : "unaligned", dn_i == 1 ? "aligned" : "unaligned");
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[sw_i]];
    bind_buffers(enc, {lw.gate_proj.w, lw.gate_proj.s, lw.gate_proj.b, lw.up_proj.w, lw.up_proj.s, lw.up_proj.b,
                       buf_normed_, buf_mlp_gate_});
    { QmmParams qp{M, I, H, 0u}; [enc setBytes:&qp length:sizeof(qp) atIndex:8]; }
    [enc dispatchThreadgroups:MTLSizeMake(I / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[dn_i]];
    bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, buf_mlp_gate_, buf_sk_part_});
    { QmmSkParams sp{M, H, I, 1u, gen_mlp_sk_}; [enc setBytes:&sp length:sizeof(sp) atIndex:6]; }
    [enc dispatchThreadgroups:MTLSizeMake(H / 32u, 1, gen_mlp_sk_) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[2]];
    bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}, buf_sk_part_sq_});
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[3]];
    bind_buffers(enc, {{buf_hidden_, hid_off}, next_norm, buf_sk_part_sq_, buf_normed_});
    { const struct { uint32_t N; float eps; } nr{H, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
}

void Qwen38Model::encode_mlp_q4(id enc_id, const LayerWeights& lw, uint32_t M,
                                const TensorView* next_norm, id dual_out_f32, size_t hid_off) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // MLP that reads the ANE's 4-bit weights in model.hwx directly, so the GPU keeps no second copy of them.
    if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
        const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
        const uint32_t tgx_gu_m1 = ceil_div(sl.intermediate_size / 8u, 4u);
        const uint32_t tgx_gu_m8 = sl.intermediate_size / 16u;
        const uint32_t tgx_dn_sk = 16u * ceil_div(sl.hidden_size / 128u, 4u);
        const uint32_t n_q_down  = 2u * sl.n_subblocks;
        const uint32_t sk_down   = (M == 1u) ? n_q_down : std::min<uint32_t>(n_q_down, 4u);

        if (M == 1u) {
            AneShareParams ap = make_ane_share_params(sl, 1u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_m1_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_m1_sk_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (next_norm != nullptr) {
                encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, *next_norm, dual_out_f32, buf_normed_,
                                         1u, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), sk_down);
                return;
            } else {
                QmmSkParams sp{1u, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        if (M <= 8u) {
            AneShareParams ap = make_ane_share_params(sl, M);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_bf16_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_sk4_bf16_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (next_norm != nullptr) {
                encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, *next_norm, dual_out_f32, buf_normed_,
                                         M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), sk_down);
                return;
            } else {
                QmmSkParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        // M = 9..48: 16-row or 24-row tiles, chosen by the cost estimate in use_m16. M = 49..160 uses the
        // 32-row tiles below.
        if (M <= 48u && pso_ane_hf4_swiglu_m16_bf16_ != nil && pso_ane_hf4_down_m16_sk4_bf16_ != nil &&
            static_cast<size_t>(sk_down) * M * hidden_size_ * sizeof(float) <= [(id<MTLBuffer>)buf_mlp_up_ length]) {
            AneShareParams ap = make_ane_share_params(sl, M);
            const bool use_m16 = (ceil_div(M, 16u) * 403u < ceil_div(M, 24u) * 595u);
            const uint32_t bm  = use_m16 ? 16u : 24u;
            const uint32_t m_tiles = ceil_div(M, bm);
            id pso_gu = use_m16 ? pso_ane_hf4_swiglu_m16_bf16_   : pso_ane_hf4_swiglu_m24_bf16_;
            id pso_dn = use_m16 ? pso_ane_hf4_down_m16_sk4_bf16_ : pso_ane_hf4_down_m24_sk4_bf16_;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, m_tiles, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkNormParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down, rms_eps_};
            if (next_norm != nullptr) {
                if (dual_out_f32 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_dual_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_dual_norm_f16_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u), 1, 1)];
                }
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        // M <= 160: 32-row tiled SwiGLU, then split-K down_proj. The input is buf_normed_, already written in
        // FP16 by the preceding RMSNorm.
        if (M <= 160u && pso_ane_hf4_swiglu_tiled32_ != nil && pso_ane_hf4_down_tiled32_sk_ != nil) {
            AneShareParams ap = make_ane_share_params(sl, M);
            const uint32_t m_tiles  = ceil_div(M, 32u);
            const uint32_t tgx_gu32 = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 4u);
            const uint32_t tgx_dn32 = 16u * ceil_div(sl.hidden_size / 128u, 4u);
            const uint32_t n_q      = 2u * sl.n_subblocks;
            const uint32_t want_sk  = (M <= 64u) ? 4u : 2u;
            const size_t part_cap   = [(id<MTLBuffer>)buf_mlp_up_ length];
            uint32_t sk = 1u;
            for (uint32_t cand : {want_sk, 2u, 1u}) {
                if (cand <= n_q && (n_q % cand == 0u) &&
                    static_cast<size_t>(cand) * M * hidden_size_ * sizeof(float) <= part_cap) {
                    sk = cand;
                    break;
                }
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_tiled32_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu32, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_tiled32_sk_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn32, m_tiles, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkNormParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk, rms_eps_};
            if (next_norm != nullptr) {
                if (dual_out_f32 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_dual_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_dual_norm_f16_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u), 1, 1)];
                }
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }
        // M > 160: 64-row tiled kernels over model.hwx.
        AneShareParams ap = make_ane_share_params(sl, M);
        const uint32_t m_tiles = ceil_div(M, 64u);
        const uint32_t tgx_tiled_gu = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 8u);
        const uint32_t tgx_tiled_dn = 16u * ceil_div(sl.hidden_size / 128u, 8u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_gateup_];
        bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_, buf_mlp_up_});
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_gu, m_tiles, 2u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        // SwiGLU writes FP16 into buf_normed_, which is free here and does not overlap the FP32 buf_mlp_gate_.
        uint32_t n_elem = M * static_cast<uint32_t>(intermediate_size_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_f16_];
        bind_buffers(enc, {buf_mlp_gate_, buf_mlp_up_, buf_normed_});
        [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_down_];
        bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, {buf_hidden_, hid_off}});
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_dn, m_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
        return;
    }

    if (M <= 4u && next_norm != nullptr && dual_out_f32 == nil && encode_gen_mlp_small(enc, lw, M, *next_norm, hid_off)) return;
    if (M == 1u) {
        // M = 1: QMV SwiGLU, then down_proj, fused with the split-K reduce and the next RMSNorm when it qualifies.
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, 1u);
        barrier();
        if (next_norm != nullptr && lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim >= 6144u) {
            if (dual_out_f32 != nil) {
                encode_qmm_q4_f16x_and_dual_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u,
                                                 *next_norm, dual_out_f32, buf_normed_);
            } else {
                encode_qmm_q4_f16x_and_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u, *next_norm, buf_normed_);
            }
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u, true);
            barrier();
        }
        return;
    } else if (M <= 8u) {
        if (pso_gen_mlp_[0] != nil && M >= 5u && next_norm != nullptr && dual_out_f32 == nil && (hidden_size_ % 512) == 0 &&
            lw.gate_proj.out_dim == static_cast<uint32_t>(intermediate_size_) && lw.gate_proj.in_dim == static_cast<uint32_t>(hidden_size_) &&
            lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim == static_cast<uint32_t>(intermediate_size_)) {
            encode_gen_mlp(enc, lw, M, *next_norm, hid_off);
            return;
        }
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, M);
        barrier();
        if (next_norm != nullptr && lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim >= 6144u) {
            if (dual_out_f32 != nil) {
                encode_qmm_q4_f16x_and_dual_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M,
                                                 *next_norm, dual_out_f32, buf_normed_);
            } else {
                encode_qmm_q4_f16x_and_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, *next_norm, buf_normed_);
            }
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, true);
            barrier();
        }
        return;
    } else {
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, M);
        const uint32_t gH = static_cast<uint32_t>(hidden_size_), gI = static_cast<uint32_t>(intermediate_size_);
        const bool gen_tiled_shape = (lw.down_proj.tile.buffer == nil) && (pso_gen_tiled_[1] != nil) &&
                                     lw.gate_proj.out_dim == gI && lw.gate_proj.in_dim == gH &&
                                     lw.down_proj.out_dim == gH && lw.down_proj.in_dim == gI;
        barrier();

        // The generated down kernel replaces the engine's plain 64-row tiled kernel; chunks it splits into a tiled
        // part and a small remainder (M > 64 with 1..48 extra rows) stay hand-written.
        if (gen_tiled_shape && encode_gen_down_big(enc, lw, M, hid_off)) {
        } else if (gen_tiled_shape && M >= 49u && !(M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u)) {
            if (gen_tiled_uses_[1]++ == 0) std::fprintf(stderr, "[gen-tiled] first use (down, M=%u)\n", M);
            QmmParams dp{M, gH, gI, 1u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_tiled_[1]];
            bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, buf_mlp_gate_, {buf_hidden_, hid_off}});
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(gH / 64u, ceil_div(M, 64u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, true);
        }
        barrier();
        return;
    }
}

void Qwen38Model::encode_unified_attn(
    id enc_id, id q_buf, id k_cache, id v_cache, id k_sb, id v_sb,
    id z_gate, id out_buf, uint32_t Q_batch, int start_pos, uint32_t kv_len,
    bool is_mtp, bool is_tree, bool use_tree_buf,
    bool use_quest, uint32_t quest_budget_pages,
    uint32_t win_sink, uint32_t win_size, bool out_f16,
    int paged_layer_idx
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool is_paged = (paged_layer_idx >= 0);
    const uint32_t Hq  = static_cast<uint32_t>(num_heads_);
    const uint32_t Hkv = static_cast<uint32_t>(num_kv_heads_);
    const uint32_t D   = static_cast<uint32_t>(head_dim_);
    const uint32_t gqa = Hq / std::max(1u, Hkv);
    const uint32_t q_rows = Q_batch * gqa;
    const blocks::AttnExec& aex = is_mtp ? mtp_attn_exec_ : attn_exec_;
    // Register-direct paged attention (D = 256, threadgroup 128). It takes every target decode and verify
    // batch of up to 8 rows with q_rows <= 48 and no window.
    const bool use_reg4d  = (!is_mtp && is_paged && D == 256u && win_size == 0u &&
                             Q_batch <= 8u && q_rows <= 48u && aex.pso_p1_reg4d(0) != nil);
    id pso_reg4d = nil;
    uint32_t bq_reg4d = 24u;
    if (use_reg4d) {
        if (q_rows <= 8u)       { pso_reg4d = aex.pso_p1_reg4d(0); bq_reg4d = 8u;  }
        else if (q_rows <= 16u) { pso_reg4d = aex.pso_p1_reg4d(1); bq_reg4d = 16u; }
        else if (q_rows <= 24u) { pso_reg4d = aex.pso_p1_reg4d(2); bq_reg4d = 24u; }
        else if (q_rows <= 32u) { pso_reg4d = aex.pso_p1_reg4d(1); bq_reg4d = 16u; } // two tiles of 16
        else                    { pso_reg4d = aex.pso_p1_reg4d(2); bq_reg4d = 24u; } // two tiles of 24
    }
    id pso_p1_bq48   = aex.pso_p1_2d_bq48();
    id pso_p1_2d     = aex.pso_p1_2d();
    id pso_p1_m1_reg = aex.pso_p1_m1_reg();
    const bool use_bq48   = (!use_reg4d && D == 256u && q_rows > 24u && pso_p1_bq48 != nil &&
                             [(id<MTLComputePipelineState>)pso_p1_bq48 maxTotalThreadsPerThreadgroup] >= 384u);
    const bool use_m1_reg = (!use_reg4d && !use_bq48 && D == 256u && Q_batch == 1u && pso_p1_m1_reg != nil);
    const bool use_2d     = (!use_reg4d && !use_bq48 && !use_m1_reg && D == 256u && q_rows > 8u && pso_p1_2d != nil);
    const uint32_t BQ     = use_reg4d ? bq_reg4d : (use_bq48 ? 48u : (use_m1_reg ? 8u : ((D == 256u) ? 24u : 16u)));
    const uint32_t tg_p1  = use_reg4d ? 128u : (use_bq48 ? 384u : (use_2d ? 192u : 128u));
    const uint32_t qm     = kv_bits_to_quant_mode(is_mtp ? mtp_kv_bits_ : kv_bits_);

    uint32_t eff_kv_for_split = use_quest
        ? std::min(kv_len, quest_budget_pages * QUEST_PAGE_SIZE)
        : ((win_size > 0u) ? std::min(kv_len, win_sink + win_size + Q_batch) : kv_len);
    const uint32_t splits = choose_split_kv(
        eff_kv_for_split, Q_batch, Hq, Hkv, D, qm,
        static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
        ctx_.estimated_bandwidth_gbs(),
        static_cast<uint32_t>(max_split_slots_),
        BQ);

    uint32_t dag_local[16 * 8] = {};
    uint32_t min_qp = static_cast<uint32_t>(start_pos);
    uint32_t max_qp = (kv_len > 0u) ? (kv_len - 1u) : 0u;
    if (is_tree) {
        if (use_tree_buf) {
            min_qp = cur_tree_.mask_base_pos;
            max_qp = (kv_len > 0u) ? (kv_len - 1u) : 0u;
        } else {
            fill_dag_masks_from_tree(cur_tree_, dag_local, min_qp, max_qp);
        }
    } else {
        min_qp = static_cast<uint32_t>(start_pos);
        max_qp = static_cast<uint32_t>(start_pos) + Q_batch - 1u;
    }

    uint32_t flags = 0u;
    if (z_gate != nil) flags |= UATTN_FLAG_HAS_GATE;
    if (out_f16)       flags |= UATTN_FLAG_OUT_F16;
    if (use_quest)     flags |= UATTN_FLAG_PAGE_COUNTS;

    UnifiedAttnParams up{};
    up.Q_batch           = Q_batch;
    up.kv_len            = kv_len;
    up.q_start_pos       = static_cast<uint32_t>(start_pos);
    up.num_splits        = splits;
    up.scale_log2        = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;
    up.window_size       = win_size;
    up.sink_tokens       = win_sink;
    up.ring_capacity     = 0u;
    up.mask_mode         = is_tree ? 1u : 0u;
    up.mask_base_pos     = is_tree ? cur_tree_.mask_base_pos : static_cast<uint32_t>(start_pos);
    up.min_q_pos         = min_qp;
    up.max_q_pos         = max_qp;
    up.use_page_table    = is_paged ? (use_quest ? 3u : 2u) : (use_quest ? 1u : 0u);
    up.num_active_pages  = use_quest ? quest_budget_pages : 0u;
    up.page_table_stride = use_quest ? QUEST_MAX_ACTIVE_PAGES : 0u;
    up.num_q_heads       = Hq;
    up.num_kv_heads      = Hkv;
    up.head_dim          = D;
    up.flags             = flags;
    up.pad0              = 0u;

    id pso_p1 = use_reg4d ? pso_reg4d
              : (use_bq48 ? pso_p1_bq48
                          : (use_m1_reg ? pso_p1_m1_reg
                                        : (use_2d ? pso_p1_2d : aex.pso_p1())));
    id pso_p2 = aex.pso_combine();

    if (is_paged) {
        use_kv_slab_resources(enc, paged_layer_idx, /*write=*/false);
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_p1];
    [enc setBuffer:(id<MTLBuffer>)q_buf offset:0 atIndex:0];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_, buf_dummy_, buf_dummy_}, 1);
    } else {
        bind_buffers(enc, {k_cache, v_cache}, 1);
        [enc setBuffer:(id<MTLBuffer>)(k_sb ? k_sb : buf_dummy_) offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)(v_sb ? v_sb : buf_dummy_) offset:0 atIndex:4];
    }
    [enc setBuffer:(id<MTLBuffer>)(z_gate ? z_gate : buf_dummy_) offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? out_buf : buf_split_o_) offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
    [enc setBytes:&up length:sizeof(up) atIndex:8];
    if (is_tree) {
        if (use_tree_buf) {
            [enc setBuffer:(id<MTLBuffer>)buf_dag_masks_ offset:0 atIndex:9];
        } else {
            [enc setBytes:dag_local length:std::min<uint32_t>(Q_batch, 16u) * 8u * sizeof(uint32_t) atIndex:9];
        }
    } else {
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:9];
    }
    [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_quest_pages_ : buf_dummy_) offset:0 atIndex:10];
    [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_quest_counts_ : buf_dummy_) offset:0 atIndex:11];
    bind_buffers(enc, {buf_dummy_, buf_dummy_}, 12);

    const uint32_t n_qtiles = ceil_div(Q_batch * gqa, BQ);
    [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, splits)
        threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];

    if (splits > 1u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_p2];
        bind_buffers(enc, {buf_split_o_, buf_split_m_});
        [enc setBuffer:(id<MTLBuffer>)(z_gate ? z_gate : buf_dummy_) offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:3];
        [enc setBytes:&up length:sizeof(up) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, Q_batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void Qwen38Model::encode_layer_attn_only(
    id enc_id, int layer_idx, id hid_buf, uint32_t M, int start_pos, bool record_gdn, bool skip_input_norm
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const LayerWeights& lw = layers_[layer_idx];
    const LayerState& st = states_[layer_idx];
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // Input RMSNorm from hid_buf into buf_normed_ (FP16), unless qwen_ane_add_and_rmsnorm_f16 already applied it.
    if (!skip_input_norm) {
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {hid_buf, lw.input_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    if (!lw.is_linear) {
        qmm(lw.q_proj, buf_normed_, 0, buf_qkv_, 0, false);
        qmm(lw.k_proj, buf_normed_, 0, buf_k_,   0, false);
        qmm(lw.v_proj, buf_normed_, 0, buf_v_,   0, false);
        barrier();

        uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
        FullAttnParams fp{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };

        const uint32_t M_pad = (M + 63u) & ~63u;
        const bool use_hier = (M >= HIER_MIN_M) &&
                              (M <= 1024u) &&
                              (head_dim_ == 256) && (start_pos >= 1024) && (num_heads_ % num_kv_heads_ == 0) &&
                              (static_cast<size_t>(M_pad) * num_heads_ * head_dim_ * 2u <= [(id<MTLBuffer>)buf_qkv_conv_ length]) &&
                              (static_cast<size_t>(M) * num_heads_ * head_dim_ * 4u <= [(id<MTLBuffer>)buf_split_o_ length]);
        use_kv_slab_resources(enc, layer_idx, /*write=*/true);
        const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : 0u;
        encode_fa_q_prep(enc, lw.q_norm, fp, use_hier, pos_mode);
        encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil, pos_mode);
        barrier();

        if (use_hier) {
            encode_fa_prefill_hier(enc, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil);
        } else {
            encode_unified_attn(enc, buf_q_, nil, nil, nil, nil,
                                buf_z_, buf_attn_out_, M, start_pos, kv_len,
                                /*is_mtp=*/false, /*is_tree=*/false, /*use_tree_buf=*/false,
                                /*use_quest=*/false, 0u, 0u, 0u, /*out_f16=*/true, /*paged_layer_idx=*/layer_idx);
        }
        barrier();

        qmm(lw.o_proj, buf_attn_out_, 0, hid_buf, 0, true);
        barrier();
        return;
    }

    // Linear attention (GatedDeltaNet). This path runs during prefill only, so record_gdn is ignored.
    (void)record_gdn;
    id qkv_dst = buf_qkv_;
    id a_dst   = buf_a_;
    id b_dst   = buf_b_;

    qmm(lw.in_proj_qkv, buf_normed_, 0, qkv_dst, 0, false);
    qmm(lw.in_proj_z,   buf_normed_, 0, buf_z_,  0, false);
    if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_in_proj_ab16_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        qmm(lw.in_proj_b,   buf_normed_, 0, b_dst,   0, false);
        qmm(lw.in_proj_a,   buf_normed_, 0, a_dst,   0, false);
    }
    barrier();

    const size_t val_f16_bytes = static_cast<size_t>(M) * lin_num_v_heads_ * lin_head_v_dim_ * sizeof(uint16_t);
    const size_t y_f16_off     = (val_f16_bytes + 255ull) & ~255ull;
    const bool use_gdn_f16     = (M > 8u) &&
                                 (lin_head_k_dim_ == 128 && lin_head_v_dim_ == 128) &&
                                 (y_f16_off + val_f16_bytes <= [(id<MTLBuffer>)buf_qkv_conv_ length]);

    {
        id cs_out = st.conv_state;
        GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                         static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        if (M <= 8u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_fused_];
            bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, cs_out, buf_qkv_conv_, buf_q_, buf_k_, a_dst, b_dst,
                               lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            gdn_exec_.encode_prework(enc, qkv_dst, lw.conv1d_w, st.conv_state,
                                     buf_qkv_conv_, buf_q_, buf_k_, a_dst, b_dst,
                                     lw.A_log, lw.dt_bias, buf_g_, buf_beta_, M, rms_eps_, use_gdn_f16);
            barrier();
            gdn_exec_.encode_conv_update(enc, qkv_dst, cs_out, M);
            if (!use_gdn_f16) {
                // The FP32 recurrence writes buf_attn_out_, which may alias buf_qkv_.
                barrier();
            }
        }
    }

    {
        const bool use_wy_prefill = use_gdn_f16 && (M >= 128u) &&
                                    (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) &&
                                    (gdn_exec_.pso_wy_factor() != nil && gdn_exec_.pso_wy_rec() != nil);
        if (use_wy_prefill) {
            const uint32_t num_chunks = ceil_div(M, 64u);
            ensure_gdn_wy_scratch(num_chunks);
            const uint32_t sr_salt = (++gdn_sr_step_) * 0x9E3779B9u ^ (static_cast<uint32_t>(layer_idx) * 0x85EBCA6Bu);
            gdn_exec_.encode_wy_factor(enc, buf_q_, buf_k_, buf_qkv_conv_, 0, buf_g_, buf_beta_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_W_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_Utilde_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_M_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_decay_, M, sr_salt);
            barrier();
            gdn_exec_.encode_wy_recurrence(enc, buf_q_, buf_k_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_W_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_Utilde_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_M_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_decay_,
                                           st.ssm_state, buf_qkv_conv_, y_f16_off, st.ssm_state, M, sr_salt);
            barrier();
        } else {
            gdn_exec_.encode_recurrence(enc, buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_,
                                        st.ssm_state, st.ssm_state,
                                        use_gdn_f16 ? buf_qkv_conv_ : buf_attn_out_,
                                        use_gdn_f16 ? y_f16_off : 0u, M, use_gdn_f16);
            barrier();
        }
    }

    gdn_exec_.encode_gated_norm(enc, use_gdn_f16 ? buf_qkv_conv_ : buf_attn_out_,
                                use_gdn_f16 ? y_f16_off : 0u, buf_z_, lw.gdn_norm, buf_gdn_normed_,
                                M, rms_eps_, use_gdn_f16);
    barrier();

    qmm(lw.out_proj, buf_gdn_normed_, 0, hid_buf, 0, true);
    barrier();
}

void Qwen38Model::encode_final_norm_and_mtp(
    id enc_id, id hid_buf, id tok_buf, size_t tok_off, uint32_t M, int start_pos,
    bool compute_logits, bool compute_argmax
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    if (mtp_loaded_) {
        size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(float);
        size_t dst_off = (start_pos > 0) ? row_bytes : 0;
        if (start_pos > 0) {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {buf_mtp_last_hid_, buf_mtp_in_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
            bind_buffers(enc, {hid_buf, final_norm_, {buf_mtp_in_hid_, dst_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        size_t last_hid_off = dst_off + static_cast<size_t>(M - 1u) * row_bytes;
        {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {{buf_mtp_in_hid_, last_hid_off}, buf_mtp_last_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (compute_logits) {
            // At the end of prefill the lm_head runs on the last row only.
            size_t last_off = static_cast<size_t>(M - 1u) * row_bytes;
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{hid_buf, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (compute_argmax) {
                QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
                uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
                bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
            }
            barrier();
        }
        uint32_t mtp_total = (start_pos == 0) ? (M > 1u ? M - 1u : 0u) : M;
        size_t mtp_tok_base = tok_off + ((start_pos == 0) ? sizeof(int) : 0);
        int mtp_pos_base = (start_pos == 0) ? 0 : (start_pos - 1);
        const size_t base_mrope_off = cur_mrope_off_;
        uint32_t done = 0;
        while (done < mtp_total) {
            uint32_t sub = std::min<uint32_t>(static_cast<uint32_t>(chunk_size_), mtp_total - done);
            if (cur_mrope_buf_ != nil) {
                cur_mrope_off_ = base_mrope_off + static_cast<size_t>(done) * 3u * sizeof(int);
            }
            encode_mtp_kv_prime(enc, tok_buf, mtp_tok_base + static_cast<size_t>(done) * sizeof(int),
                                buf_mtp_in_hid_, static_cast<size_t>(done) * row_bytes,
                                static_cast<int>(sub), mtp_pos_base + static_cast<int>(done));
            barrier();
            done += sub;
        }
        cur_mrope_off_ = base_mrope_off;
        return;
    }

    if (compute_logits) {
        size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        {
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{hid_buf, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (compute_argmax) {
            QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
            uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
            bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
        }
    }
}

void Qwen38Model::encode_ane_tail_mlp(id enc_id, const LayerWeights& lw, id hid_buf, size_t tail_hid_off, uint32_t gm) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
    NormParams np{gm, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {{hid_buf, tail_hid_off}, pan, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
        const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
        const uint32_t tgx_gu_m1 = ceil_div(sl.intermediate_size / 8u, 4u);
        const uint32_t tgx_gu_m8 = sl.intermediate_size / 16u;
        const uint32_t tgx_dn_sk = 16u * ceil_div(sl.hidden_size / 128u, 4u);
        const uint32_t n_q_down  = 2u * sl.n_subblocks;
        const uint32_t sk_down   = (gm == 1u) ? n_q_down : std::min<uint32_t>(n_q_down, 4u);
        if (gm <= 8u) {
            // Tails of 1..8 rows use the micro-batch kernels; 9..48 use the m16/m24 kernels, 49..160 the 32-row tiles.
            AneShareParams ap = make_ane_share_params(sl, gm);
            if (gm == 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_m1_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_m1_sk_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_bf16_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_sk4_bf16_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            }
            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            bind_buffers(enc, {buf_sk_part_, {hid_buf, tail_hid_off}});
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (gm <= 48u &&
                   pso_ane_hf4_swiglu_m16_bf16_ != nil && pso_ane_hf4_down_m16_sk4_bf16_ != nil &&
                   static_cast<size_t>(sk_down) * gm * hidden_size_ * sizeof(float) <= [(id<MTLBuffer>)buf_mlp_up_ length]) {
            AneShareParams ap = make_ane_share_params(sl, gm);
            const bool use_m16 = (ceil_div(gm, 16u) * 403u < ceil_div(gm, 24u) * 595u);
            const uint32_t bm  = use_m16 ? 16u : 24u;
            const uint32_t m_tiles = ceil_div(gm, bm);
            id pso_gu = use_m16 ? pso_ane_hf4_swiglu_m16_bf16_   : pso_ane_hf4_swiglu_m24_bf16_;
            id pso_dn = use_m16 ? pso_ane_hf4_down_m16_sk4_bf16_ : pso_ane_hf4_down_m24_sk4_bf16_;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, m_tiles, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            bind_buffers(enc, {buf_mlp_up_, {hid_buf, tail_hid_off}});
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (gm <= 160u && pso_ane_hf4_swiglu_tiled32_ != nil && pso_ane_hf4_down_tiled32_sk_ != nil) {
            // Up to 160 rows: 32-row tiled SwiGLU, then split-K down_proj. The split-K partials go to
            // buf_mlp_up_, which the fused SwiGLU leaves unused. buf_sk_part_ is too small for this many rows.
            AneShareParams ap = make_ane_share_params(sl, gm);
            const uint32_t m_tiles  = ceil_div(gm, 32u);
            const uint32_t tgx_gu32 = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 4u);
            const uint32_t tgx_dn32 = 16u * ceil_div(sl.hidden_size / 128u, 4u);
            const uint32_t n_q      = 2u * sl.n_subblocks;
            const uint32_t want_sk  = (gm <= 64u) ? 4u : 2u;
            const size_t part_cap   = [(id<MTLBuffer>)buf_mlp_up_ length];
            uint32_t sk = 1u;
            for (uint32_t cand : {want_sk, 2u, 1u}) {
                if (cand <= n_q && (n_q % cand == 0u) &&
                    static_cast<size_t>(cand) * gm * hidden_size_ * sizeof(float) <= part_cap) {
                    sk = cand;
                    break;
                }
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_tiled32_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu32, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_tiled32_sk_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn32, m_tiles, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            bind_buffers(enc, {buf_mlp_up_, {hid_buf, tail_hid_off}});
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            AneShareParams ap = make_ane_share_params(sl, gm);
            const uint32_t m_tiles = ceil_div(gm, 64u);
            const uint32_t tgx_tiled_gu = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 8u);
            const uint32_t tgx_tiled_dn = 16u * ceil_div(sl.hidden_size / 128u, 8u);

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_gateup_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_gu, m_tiles, 2u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            // SwiGLU writes FP16 into buf_normed_, which is free here and does not overlap the FP32 buf_mlp_gate_.
            uint32_t n_elem = gm * static_cast<uint32_t>(intermediate_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_f16_];
            bind_buffers(enc, {buf_mlp_gate_, buf_mlp_up_, buf_normed_});
            [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_down_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, {hid_buf, tail_hid_off}});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_dn, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, gm, /*rows8=*/true);
        barrier();
        encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, hid_buf, tail_hid_off, gm, true);
    }
}

void Qwen38Model::forward_ane_chunk(const int* tokens, int n_chunk, bool is_last, bool compute_argmax,
                                    const int* pos3d, const float* const* vis_ptrs, int df_capture_from_pos,
                                    const int* prev_pos3d, bool allow_mid_chunk_cancel, int end_rope_delta) {
    // Two-half prefill that overlaps the GPU and the ANE. Half A is slot 0 (buf_hidden_), half B is slot 1
    // (buf_hidden_alt_). While the GPU runs attention or GDN and packs the IOSurface for half s, the ANE
    // runs the MLP of half 1 - s.
    const int blk = ane_->block_rows(); // 256 by default
    const int ane_max_half = ane_->active_subs() * blk; // 512 with the defaults
    const int n_pieces = ane_->num_pieces();
    const int single_tail_max = 64; // GPU tail rows that half B alone may take; half A stays whole blocks
    const int gpu_cores = ctx_.estimated_gpu_cores();
    int mA = 0, mB = 0;
    int ane_m[2] = { 0, 0 };
    int gpu_m[2] = { 0, 0 };
    if (gpu_cores >= 32 && ((blk >= 256 && n_chunk <= blk + 128) || (blk < 256 && n_chunk <= blk + 64))) {
        // Short chunk on a GPU with 32 or more cores: half A runs its MLP on the ANE, half B stays on the GPU.
        if (n_chunk <= blk + 64) {
            mB = std::min(64, n_chunk / 2);
            mA = n_chunk - mB;
        } else {
            mA = blk;
            mB = n_chunk - blk;
        }
        ane_m[0] = mA; ane_m[1] = 0;
        gpu_m[0] = 0;  gpu_m[1] = mB;
    } else if (gpu_cores >= 16 && gpu_cores < 32 && n_chunk <= blk + 64) {
        // The same split for 16..31 GPU cores, up to blk + 64 tokens.
        mB = std::min(64, n_chunk / 2);
        mA = n_chunk - mB;
        ane_m[0] = mA; ane_m[1] = 0;
        gpu_m[0] = 0;  gpu_m[1] = mB;
    } else if (n_chunk <= 2 * blk) {
        // Up to 2 * blk: an even split, one block per half, no GPU tail.
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (n_chunk <= 2 * blk + single_tail_max) {
        // Up to 64 more: half A is exactly blk and half B takes the tail of 1..64 rows on the GPU.
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = blk; ane_m[1] = blk;
        gpu_m[0] = 0;   gpu_m[1] = mB - blk;
    } else if (2 * blk <= ane_max_half && n_chunk <= 3 * blk) {
        // Up to 3 * blk, when a half can hold two blocks: one block in half A, the rest in half B.
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (2 * blk <= ane_max_half && n_chunk <= 3 * blk + single_tail_max) {
        // Up to 64 more: the same split, with a GPU tail of 1..64 rows on half B.
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = blk;
        ane_m[1] = 2 * blk;
        gpu_m[0] = 0;
        gpu_m[1] = mB - 2 * blk;
    } else if (n_chunk <= 2 * ane_max_half) {
        // Up to 2 * ane_max_half: an even split, no GPU tail.
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (n_chunk <= 2 * ane_max_half + single_tail_max) {
        // Up to 64 more: half A is exactly ane_max_half and half B takes the tail of 1..64 rows on the GPU.
        // mB <= ane_max_half + 64 fits C_attn.
        mA = ane_max_half;
        mB = n_chunk - ane_max_half;
        ane_m[0] = ane_max_half; ane_m[1] = ane_max_half;
        gpu_m[0] = 0;            gpu_m[1] = mB - ane_max_half;
    } else {
        // Larger: ane_max_half rows per half on the ANE, and the tail split across both halves on the GPU.
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = std::min(mA, ane_max_half);
        ane_m[1] = std::min(mB, ane_max_half);
        gpu_m[0] = mA - ane_m[0];
        gpu_m[1] = mB - ane_m[1];
    }
    const int ms[2] = { mA, mB };
    const int qs[2] = { (ane_m[0] > 0) ? ((ane_m[0] + blk - 1) / blk) : 0,
                             (ane_m[1] > 0) ? ((ane_m[1] + blk - 1) / blk) : 0 };
    if (mA > ane_max_half + single_tail_max || mB > ane_max_half + single_tail_max ||
        qs[0] > ane_->active_subs() || qs[1] > ane_->active_subs()) {
        throw std::runtime_error("ANE chunk split exceeded buffer capacity: n_chunk=" + std::to_string(n_chunk) +
                                 " mA=" + std::to_string(mA) + " mB=" + std::to_string(mB) +
                                 " blk=" + std::to_string(blk) + " max_half=" + std::to_string(ane_max_half));
    }
    const int pos_off[2] = { pos_, pos_ + mA };
    const size_t tok_off[2] = { 0, static_cast<size_t>(mA) * sizeof(int) };
    id hid_bufs[2] = { buf_hidden_, buf_hidden_alt_ };

    // DFlash capture range of each half: its rows at or after df_capture_from_pos. Early chunks capture nothing.
    int df_cap_src[2] = { 0, 0 };
    int df_cap_n[2]   = { 0, 0 };
    int df_cap_dst[2] = { 0, 0 };
    int df_cap_pos[2] = { 0, 0 };
    if (dflash_loaded_) {
        for (int s = 0; s < 2; ++s) {
            int c0 = std::max(pos_off[s], df_capture_from_pos);
            int c1 = pos_off[s] + ms[s];
            if (c1 > c0) {
                df_cap_src[s] = c0 - pos_off[s];
                df_cap_n[s]   = c1 - c0;
                df_cap_pos[s] = c0;
            }
        }
        df_cap_dst[0] = 0;
        df_cap_dst[1] = df_cap_n[0];
    }

    std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens, static_cast<size_t>(n_chunk) * sizeof(int));
    if (use_cpu_embed_) {
        cpu_embed_.gather_f32(tokens, ms[0], reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        if (ms[1] > 0) {
            cpu_embed_.gather_f32(tokens + mA, ms[1], reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_alt_ contents]));
        }
    }

    // M-RoPE positions and vision-embedding scatter for multimodal chunks. Entry 0 of buf_mrope_pos_ holds the
    // position of token pos_ - 1, which MTP priming reads.
    constexpr size_t kMropePrefixBytes = 3u * sizeof(int);
    size_t mrope_off[2] = { kMropePrefixBytes, kMropePrefixBytes + static_cast<size_t>(mA) * 3u * sizeof(int) };
    uint32_t vis_count[2] = { 0, 0 };
    size_t vis_emb_off[2] = { 0, 0 };
    size_t vis_rows_off[2] = { 0, 0 };
    if (pos3d != nullptr || vis_ptrs != nullptr) {
        size_t max_c = 2ull * (static_cast<size_t>(ane_max_half) + 64ull) + 1ull;
        if (!buf_mrope_pos_ || [(id<MTLBuffer>)buf_mrope_pos_ length] < max_c * 3u * sizeof(int)) {
            buf_mrope_pos_ = ctx_.alloc_shared(max_c * 3u * sizeof(int));
        }
        if (!buf_vis_embeds_) buf_vis_embeds_ = ctx_.alloc_shared(max_c * hidden_size_ * sizeof(float));
        if (!buf_vis_rows_)   buf_vis_rows_   = ctx_.alloc_shared(max_c * sizeof(uint32_t));
        if (pos3d != nullptr) {
            int* mr_dst = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mrope_pos_ contents]);
            if (prev_pos3d != nullptr) {
                mr_dst[0] = prev_pos3d[0]; mr_dst[1] = prev_pos3d[1]; mr_dst[2] = prev_pos3d[2];
            } else {
                const int prev_r = (pos_ > 0) ? (pos_ - 1 + rope_delta_) : 0;
                mr_dst[0] = prev_r; mr_dst[1] = prev_r; mr_dst[2] = prev_r;
            }
            std::memcpy(mr_dst + 3, pos3d, static_cast<size_t>(n_chunk) * 3u * sizeof(int));
        }
        if (vis_ptrs != nullptr) {
            float* dst_emb = reinterpret_cast<float*>([(id<MTLBuffer>)buf_vis_embeds_ contents]);
            uint32_t* dst_rows = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_vis_rows_ contents]);
            uint32_t k = 0;
            for (int s = 0; s < 2; ++s) {
                vis_emb_off[s]  = static_cast<size_t>(k) * hidden_size_ * sizeof(float);
                vis_rows_off[s] = static_cast<size_t>(k) * sizeof(uint32_t);
                int base = (s == 0) ? 0 : mA;
                for (int r = 0; r < ms[s]; ++r) {
                    const float* vp = vis_ptrs[base + r];
                    if (vp != nullptr) {
                        std::memcpy(dst_emb + static_cast<size_t>(k) * hidden_size_, vp,
                                    static_cast<size_t>(hidden_size_) * sizeof(float));
                        dst_rows[k] = static_cast<uint32_t>(r);
                        ++k;
                        ++vis_count[s];
                    }
                }
            }
        }
    }

    const bool is_c4d = ane_->is_conv4d();
    const bool use_buf_io = is_c4d && ane_->has_mtl_buffers() &&
                            pso_ane_add_rmsnorm_conv4d_buf_ != nil &&
                            pso_ane_prep_buf_f16_ != nil &&
                            pso_ane_pack_conv4d_buf_ != nil;
    auto encode_ane_add = [&](id<MTLComputeCommandEncoder> enc, int s) {
        int m_tot = ane_m[s];
        for (int sub = 0; sub < qs[s]; ++sub) {
            int row0 = sub * blk;
            uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
            size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
            AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
            [enc setBytes:&ap length:sizeof(ap) atIndex:1];
            if (is_c4d) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, sub_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    };

    auto encode_ane_add_and_norm = [&](id<MTLComputeCommandEncoder> enc, int s, int L) {
        const LayerWeights& lw = layers_[L];
        int m_tot = ane_m[s];
        if (use_buf_io) {
            // Add and RMSNorm read the ANE output through MTLBuffers over the IOSurfaces, not through textures.
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                const int p1 = (n_pieces > 1) ? 1 : 0;
                AneBufAddNormParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces),
                    static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, 0)),
                    static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, p1)),
                    rms_eps_, 0u, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_rmsnorm_conv4d_buf_];
                [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, 0)  offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, p1) offset:0 atIndex:1];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}}, 2);
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(sub_m, 8u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (gpu_m[s] > 0) {
                size_t hid_off  = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(uint16_t);
                NormParams np{static_cast<uint32_t>(gpu_m[s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}});
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(gpu_m[s]), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return;
        }
        if (is_c4d) {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBytes:&ap length:sizeof(ap) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (qs[s] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            NormParams np{static_cast<uint32_t>(ms[s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {hid_bufs[s], lw.input_norm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(ms[s]), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        for (int sub = 0; sub < qs[s]; ++sub) {
            int row0 = sub * blk;
            uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
            size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
            size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
            AneAddNormParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_norm_f16_];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
            bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}});
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // The GPU tail rows already have the layer L-1 MLP added in place, so they only need the RMSNorm.
        if (gpu_m[s] > 0) {
            size_t hid_off  = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
            size_t norm_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(uint16_t);
            NormParams np{static_cast<uint32_t>(gpu_m[s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(gpu_m[s]), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    };

    const bool prof = mometal_profile_enabled();
    double gpu_wait_ms = 0.0, ane_wait_ms = 0.0;
    double gdn_gpu_ms = 0.0, fa_gpu_ms = 0.0, gdn_ane_ms = 0.0, fa_ane_ms = 0.0;
    bool slot_inflight[2] = { false, false };

    auto encode_step_cb = [&](int L, int s, id<MTLSharedEvent> wait_ev = nil, uint64_t wait_val = 0ull) -> id<MTLCommandBuffer> {
        const LayerWeights& lw = layers_[L];
        id inv1_buf = ane_->inv1_buffer(L);
        uint32_t has_inv1 = (inv1_buf != nil) ? 1u : 0u;
        id inv1_bind = (inv1_buf != nil) ? inv1_buf : buf_normed_;

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        if (wait_ev != nil && wait_val > 0ull) {
            [cb encodeWaitForEvent:wait_ev value:wait_val];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        bool skip_norm = false;
        if (L == 0) {
            if (!use_cpu_embed_) {
                EmbedParams ep{static_cast<uint32_t>(ms[s]), static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
                bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, {buf_token_ids_, tok_off[s]},
                                   hid_bufs[s]});
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, ms[s], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            if (vis_count[s] > 0) {
                ScatterEmbedParams sp{vis_count[s], static_cast<uint32_t>(hidden_size_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scatter_embeds_];
                bind_buffers(enc, {{buf_vis_embeds_, vis_emb_off[s]}, {buf_vis_rows_, vis_rows_off[s]}, hid_bufs[s]});
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, vis_count[s], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            // Add the ANE MLP output of layer L-1 and compute the input RMSNorm of layer L in one pass.
            encode_ane_add_and_norm(enc, s, L);
            barrier();
            if (dflash_loaded_ && df_cap_n[s] > 0) {
                int df_slot = dflash_->target_capture_slot(L - 1);
                if (df_slot >= 0) {
                    // No barrier follows: the capture only reads hid_bufs[s], as layer L's input projections do.
                    encode_dflash_capture(enc, hid_bufs[s], df_cap_src[s], df_cap_dst[s], df_cap_n[s], df_slot);
                }
            }
            skip_norm = true;
        }

        // Attention or GatedDeltaNet of layer L for half s, on the GPU. The ANE works on half 1 - s meanwhile.
        cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
        cur_mrope_off_ = mrope_off[s];
        encode_layer_attn_only(enc, L, hid_bufs[s], static_cast<uint32_t>(ms[s]), pos_off[s], false, skip_norm);
        cur_mrope_buf_ = nil;
        cur_mrope_off_ = 0;

        // Post-attention RMSNorm, then pack [x'/r | r | 0] as FP16 into the ANE input IOSurface.
        int m_tot = ane_m[s];
        if (use_buf_io && qs[s] > 0) {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AneBufPackParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                    static_cast<uint32_t>(blk), static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                    has_inv1, rms_eps_, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_buf_f16_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.post_attn_norm, inv1_bind, {buf_normed_, norm_off}});
                [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:4];
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
            const uint32_t tgy_tp = ceil_div(static_cast<uint32_t>(blk), 32u);
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AneBufPackParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                    static_cast<uint32_t>(blk), static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                    has_inv1, rms_eps_, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_conv4d_buf_];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:1];
                [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (is_c4d && qs[s] > 0) {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_f16_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.post_attn_norm, inv1_bind, {buf_normed_, norm_off}});
                [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
            const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
            const uint32_t tgy_tp = ceil_div(static_cast<uint32_t>(blk), 32u);
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_transpose_pack_];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.post_attn_norm, inv1_bind});
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(blk, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // The trailing gpu_m[s] rows run their MLP on the GPU, reading the same model.hwx weights as the ANE.
        if (gpu_m[s] > 0) {
            if (qs[s] > 0) barrier();
            uint32_t gm = static_cast<uint32_t>(gpu_m[s]);
            size_t tail_hid_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
            encode_ane_tail_mlp(enc, lw, hid_bufs[s], tail_hid_off, gm);
        }

        // On the last prefill chunk, the last 16 layers each mark a few model.hwx buffers with useResource:.
        // macOS unwires no-copy MTLBuffers that no command buffer has used for about a second; touching
        // them here spreads the re-wiring over the prefill instead of paying it in the first decode round.
        if (is_last && ane_share_ && ane_share_->shared_count() > 0) {
            const int warm_start_L = std::max(0, num_layers_ - 16);
            if (L >= warm_start_L) {
                const int warm_steps = (num_layers_ - warm_start_L) * 2;
                const int step_idx   = (L - warm_start_L) * 2 + s;
                const int k_lo       = (step_idx * num_layers_) / warm_steps;
                const int k_hi       = ((step_idx + 1) * num_layers_) / warm_steps;
                for (int k = k_lo; k < k_hi; ++k) {
                    if (layers_[k].ane_share_idx >= 0 && ane_share_->has_layer(layers_[k].ane_share_idx)) {
                        id hwx_b = ane_share_->layer(layers_[k].ane_share_idx).hwx_buf;
                        if (hwx_b != nil) {
                            [enc useResource:(id<MTLBuffer>)hwx_b usage:MTLResourceUsageRead];
                        }
                    }
                }
            }
        }
        [enc endEncoding];
        return cb;
    };

    // Pipeline ordering across CPU, GPU and ANE:
    //   - The CPU encodes the next command buffer while the GPU runs cur_cb.
    //   - When the ANE is the bottleneck, slot s is submitted before waiting on slot 1 - s.
    //   - When the GPU is the bottleneck (slot 1 - s is done), the next GPU step is committed before slot s.
    struct AneSlotDrainGuard {
        AneMlpEngine* ane;
        bool* inflight;
        id<MTLCommandBuffer> gpu_cb = nil;
        id<MTLCommandBuffer> ring_cbs[4] = {nil, nil, nil, nil};
        bool active = true;
        ~AneSlotDrainGuard() {
            if (active) {
                // Cancel the pending ANE event waits first, so a GPU command buffer blocked on one can finish.
                if (ane && (inflight[0] || inflight[1])) {
                    ane->cancel_and_drain_slots();
                    inflight[0] = false;
                    inflight[1] = false;
                }
                if (gpu_cb != nil) {
                    if (gpu_cb.status >= MTLCommandBufferStatusCommitted &&
                        gpu_cb.status < MTLCommandBufferStatusCompleted) {
                        [gpu_cb waitUntilCompleted];
                    }
                    gpu_cb = nil;
                }
                for (int k = 0; k < 4; ++k) {
                    if (ring_cbs[k] != nil) {
                        if (ring_cbs[k].status >= MTLCommandBufferStatusCommitted &&
                            ring_cbs[k].status < MTLCommandBufferStatusCompleted) {
                            [ring_cbs[k] waitUntilCompleted];
                        }
                        ring_cbs[k] = nil;
                    }
                }
            }
        }
    } ane_drain_guard{ane_.get(), slot_inflight};

    const bool has_cancel = allow_mid_chunk_cancel && static_cast<bool>(prefill_cancel_fn_);
    id<MTLBuffer> gdn_cancel_bak = nil;
    if (has_cancel && pos_ > 0) {
        size_t tot_gdn_bytes = 0;
        for (int k = 0; k < num_layers_; ++k) {
            if (!layers_[k].is_linear) continue;
            tot_gdn_bytes += [(id<MTLBuffer>)states_[k].conv_state length];
            tot_gdn_bytes += [(id<MTLBuffer>)states_[k].ssm_state length];
        }
        if (tot_gdn_bytes > 0) {
            if (buf_gdn_cancel_bak_ == nil || [(id<MTLBuffer>)buf_gdn_cancel_bak_ length] < tot_gdn_bytes) {
                buf_gdn_cancel_bak_ = ctx_.alloc_private(tot_gdn_bytes);
            }
            gdn_cancel_bak = (id<MTLBuffer>)buf_gdn_cancel_bak_;
            @autoreleasepool {
                id<MTLCommandBuffer> bcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                size_t boff = 0;
                for (int k = 0; k < num_layers_; ++k) {
                    if (!layers_[k].is_linear) continue;
                    size_t cs_sz = [(id<MTLBuffer>)states_[k].conv_state length];
                    size_t ss_sz = [(id<MTLBuffer>)states_[k].ssm_state length];
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[k].conv_state sourceOffset:0
                                toBuffer:gdn_cancel_bak destinationOffset:boff size:cs_sz];
                    boff += cs_sz;
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[k].ssm_state sourceOffset:0
                                toBuffer:gdn_cancel_bak destinationOffset:boff size:ss_sz];
                    boff += ss_sz;
                }
                [blit endEncoding];
                [bcb commit];
                [bcb waitUntilCompleted];
                if (bcb.error) {
                    throw std::runtime_error(std::string("Metal ANE GDN backup blit error: ") +
                                             [[bcb.error localizedDescription] UTF8String]);
                }
            }
        }
    }

    auto restore_gdn_from_bak = [&]() -> bool {
        if (gdn_cancel_bak == nil && pos_ > 0) return false;
        @autoreleasepool {
            id<MTLCommandBuffer> rcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [rcb blitCommandEncoder];
            size_t boff = 0;
            for (int k = 0; k < num_layers_; ++k) {
                if (!layers_[k].is_linear) continue;
                size_t cs_sz = [(id<MTLBuffer>)states_[k].conv_state length];
                size_t ss_sz = [(id<MTLBuffer>)states_[k].ssm_state length];
                if (gdn_cancel_bak != nil) {
                    [blit copyFromBuffer:gdn_cancel_bak sourceOffset:boff
                                toBuffer:(id<MTLBuffer>)states_[k].conv_state destinationOffset:0 size:cs_sz];
                    boff += cs_sz;
                    [blit copyFromBuffer:gdn_cancel_bak sourceOffset:boff
                                toBuffer:(id<MTLBuffer>)states_[k].ssm_state destinationOffset:0 size:ss_sz];
                    boff += ss_sz;
                } else {
                    [blit fillBuffer:(id<MTLBuffer>)states_[k].conv_state range:NSMakeRange(0, cs_sz) value:0];
                    [blit fillBuffer:(id<MTLBuffer>)states_[k].ssm_state range:NSMakeRange(0, ss_sz) value:0];
                }
            }
            [blit endEncoding];
            [rcb commit];
            [rcb waitUntilCompleted];
            return (rcb.error == nil);
        }
    };

    // With shared events the GPU command buffers wait for the ANE on the GPU, so the CPU does not block per layer.
    const bool use_async_ev = (!prof && ane_->shared_event(0) != nil && ane_->shared_event(1) != nil);
    id<MTLSharedEvent> slot_ev[2] = {
        use_async_ev ? (id<MTLSharedEvent>)ane_->shared_event(0) : nil,
        use_async_ev ? (id<MTLSharedEvent>)ane_->shared_event(1) : nil
    };
    uint64_t slot_ev_val[2]   = { slot_ev[0] ? slot_ev[0].signaledValue : 0ull,
                                  slot_ev[1] ? slot_ev[1].signaledValue : 0ull };
    uint64_t slot_wait_val[2] = { 0ull, 0ull };

    auto drain_async_ring_and_cancel = [&]() {
        ane_->cancel_and_drain_slots();
        slot_inflight[0] = false;
        slot_inflight[1] = false;
        for (int k = 0; k < 4; ++k) {
            if (ane_drain_guard.ring_cbs[k] != nil) {
                [ane_drain_guard.ring_cbs[k] waitUntilCompleted];
                ane_drain_guard.ring_cbs[k] = nil;
            }
        }
        ane_drain_guard.active = false;
    };

    if (use_async_ev) {
        @autoreleasepool {
            const int total_steps = num_layers_ * 2;
            for (int step = 0; step < total_steps; ++step) {
                const int L = step >> 1;
                const int s = step & 1;
                const int ridx = step & 3;

                if (ane_drain_guard.ring_cbs[ridx] != nil) {
                    id<MTLCommandBuffer> old_cb = ane_drain_guard.ring_cbs[ridx];
                    [old_cb waitUntilCompleted];
                    ane_drain_guard.ring_cbs[ridx] = nil;
                    if (old_cb.error || ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                        std::string err_msg = old_cb.error
                            ? (std::string("Metal ANE-async GPU error: ") + [[old_cb.error localizedDescription] UTF8String])
                            : (std::string("ANE async slot error: ") +
                               (ane_->has_slot_error(0) ? ane_->take_slot_error(0) : ane_->take_slot_error(1)));
                        drain_async_ring_and_cancel();
                        restore_gdn_from_bak();
                        throw std::runtime_error(err_msg);
                    }
                }

                if (has_cancel && prefill_cancel_fn_()) {
                    drain_async_ring_and_cancel();
                    if (!restore_gdn_from_bak()) {
                        throw std::runtime_error("Metal ANE GDN cancel-restore blit error");
                    }
                    prefill_cancelled_ = true;
                    return;
                }

                id<MTLCommandBuffer> cb = encode_step_cb(L, s, slot_wait_val[s] > 0ull ? slot_ev[s] : nil, slot_wait_val[s]);
                if (qs[s] > 0) {
                    const uint64_t gpu_sig = ++slot_ev_val[s];
                    const uint64_t ane_sig = ++slot_ev_val[s];
                    [cb encodeSignalEvent:slot_ev[s] value:gpu_sig];
                    [cb commit];
                    ane_drain_guard.ring_cbs[ridx] = cb;
                    ane_->submit_slot_async_event(L, s, qs[s], slot_ev[s], gpu_sig, ane_sig);
                    slot_inflight[s] = true;
                    slot_wait_val[s] = ane_sig;
                } else {
                    [cb commit];
                    ane_drain_guard.ring_cbs[ridx] = cb;
                    slot_wait_val[s] = 0ull;
                }
            }

            // Encode and commit the finalize command buffers of both halves. Each waits for its ANE event on the GPU.
            id<MTLCommandBuffer> cb_fin0 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (slot_wait_val[0] > 0ull) [cb_fin0 encodeWaitForEvent:slot_ev[0] value:slot_wait_val[0]];
            {
                id<MTLComputeCommandEncoder> enc = [cb_fin0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                const int qs_fin0 = qs[0];
                if (qs_fin0 > 0) encode_ane_add(enc, 0);
                if (mtp_loaded_) {
                    if (qs_fin0 > 0) barrier();
                    cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
                    cur_mrope_off_ = (pos_ == 0) ? kMropePrefixBytes : 0;
                    encode_final_norm_and_mtp(enc, buf_hidden_, buf_token_ids_, 0,
                                              static_cast<uint32_t>(mA), pos_, false, false);
                    cur_mrope_buf_ = nil;
                    cur_mrope_off_ = 0;
                }
                if (dflash_loaded_ && df_cap_n[0] > 0) {
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        if (qs_fin0 > 0) barrier();
                        encode_dflash_capture(enc, buf_hidden_, df_cap_src[0], df_cap_dst[0], df_cap_n[0], slot_last);
                    }
                    barrier();
                    if (pos3d != nullptr) {
                        const int h0_end_delta = (mA < n_chunk)
                            ? (pos3d[static_cast<size_t>(mA) * 3 + 0] - (pos_ + mA))
                            : ((end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_);
                        encode_dflash_context_commit_mrope(
                            enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0],
                            pos3d + static_cast<size_t>(df_cap_src[0]) * 3, h0_end_delta);
                    } else {
                        encode_dflash_context_commit(enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0]);
                    }
                }
                [enc endEncoding];
            }
            [cb_fin0 commit];
            ane_drain_guard.gpu_cb = cb_fin0;

            id<MTLCommandBuffer> cb_fin1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (slot_wait_val[1] > 0ull) [cb_fin1 encodeWaitForEvent:slot_ev[1] value:slot_wait_val[1]];
            {
                id<MTLComputeCommandEncoder> enc = [cb_fin1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                const int qs_fin1 = qs[1];
                if (qs_fin1 > 0) encode_ane_add(enc, 1);
                if (mtp_loaded_ || is_last) {
                    if (qs_fin1 > 0) barrier();
                    cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
                    cur_mrope_off_ = static_cast<size_t>(mA) * 3u * sizeof(int);
                    encode_final_norm_and_mtp(enc, buf_hidden_alt_, buf_token_ids_, tok_off[1],
                                              static_cast<uint32_t>(mB), pos_ + mA, is_last, is_last && compute_argmax);
                    cur_mrope_buf_ = nil;
                    cur_mrope_off_ = 0;
                }
                if (dflash_loaded_ && df_cap_n[1] > 0) {
                    barrier();
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        encode_dflash_capture(enc, buf_hidden_alt_, df_cap_src[1], df_cap_dst[1], df_cap_n[1], slot_last);
                        barrier();
                    }
                    if (pos3d != nullptr) {
                        const int h1_end_delta = (end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_;
                        encode_dflash_context_commit_mrope(
                            enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1],
                            pos3d + static_cast<size_t>(mA + df_cap_src[1]) * 3, h1_end_delta);
                    } else {
                        encode_dflash_context_commit(enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1]);
                    }
                }
                [enc endEncoding];
            }
            [cb_fin1 commit];

            // Wait for the remaining ring command buffers and for cb_fin0 and cb_fin1. On a GPU or ANE error,
            // cancel the ANE before waiting on later command buffers: an event that is never signalled would
            // block them forever.
            NSError* first_cb_err = nil;
            std::string ane_err_str;
            bool canceled_ane = false;
            auto abort_ane_early = [&]() {
                if (!canceled_ane) {
                    if (ane_err_str.empty()) {
                        if (ane_->has_slot_error(0)) ane_err_str = ane_->take_slot_error(0);
                        else if (ane_->has_slot_error(1)) ane_err_str = ane_->take_slot_error(1);
                    }
                    canceled_ane = true;
                    ane_->cancel_and_drain_slots();
                    slot_inflight[0] = false;
                    slot_inflight[1] = false;
                }
            };
            for (int k = 0; k < 4; ++k) {
                if (ane_drain_guard.ring_cbs[k] != nil) {
                    id<MTLCommandBuffer> rcb = ane_drain_guard.ring_cbs[k];
                    [rcb waitUntilCompleted];
                    ane_drain_guard.ring_cbs[k] = nil;
                    if (rcb.error) {
                        if (!first_cb_err) first_cb_err = rcb.error;
                        abort_ane_early();
                    } else if (ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                        abort_ane_early();
                    }
                }
            }
            [cb_fin0 waitUntilCompleted];
            if (cb_fin0.error) {
                if (!first_cb_err) first_cb_err = cb_fin0.error;
                abort_ane_early();
            } else if (ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                abort_ane_early();
            }
            [cb_fin1 waitUntilCompleted];
            if (cb_fin1.error) {
                if (!first_cb_err) first_cb_err = cb_fin1.error;
                abort_ane_early();
            }

            // Wait for the ANE slots and collect their errors. After a GPU error wait_slot is skipped.
            if (first_cb_err || !ane_err_str.empty()) {
                abort_ane_early();
            } else {
                for (int s = 0; s < 2; ++s) {
                    if (slot_inflight[s]) {
                        try {
                            ane_->wait_slot(s);
                        } catch (const std::exception& e) {
                            if (ane_err_str.empty()) ane_err_str = e.what();
                        }
                        slot_inflight[s] = false;
                    }
                }
            }
            ane_drain_guard.active = false;
            if (first_cb_err || !ane_err_str.empty()) {
                restore_gdn_from_bak();
                mtp_seeded_ = false;
                if (dflash_loaded_ && (df_cap_n[0] > 0 || df_cap_n[1] > 0)) ++df_ring_epoch_;
                if (first_cb_err) {
                    throw std::runtime_error(std::string("Metal ANE async finalize error: ") +
                                             [[first_cb_err localizedDescription] UTF8String]);
                }
                throw std::runtime_error(ane_err_str);
            }
        }
        pos_ += n_chunk;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_cap_n[0] > 0 || df_cap_n[1] > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        return;
    }

    @autoreleasepool {
        const int total_steps = num_layers_ * 2;
        id<MTLCommandBuffer> cur_cb = encode_step_cb(0, 0);
        auto tg0 = std::chrono::steady_clock::now();
        [cur_cb commit];
        ane_drain_guard.gpu_cb = cur_cb;

        for (int step = 0; step < total_steps; ++step) {
            int L = step >> 1;
            int s = step & 1;
            int other = 1 - s;

            bool cancelled_now = (has_cancel && prefill_cancel_fn_());
            // Encode the next step on the CPU while the GPU runs cur_cb.
            id<MTLCommandBuffer> next_cb = nil;
            if (!cancelled_now && step + 1 < total_steps) {
                next_cb = encode_step_cb((step + 1) >> 1, (step + 1) & 1);
            }

            [cur_cb waitUntilCompleted];
            ane_drain_guard.gpu_cb = nil;
            if (cur_cb.error) {
                ane_->drain_all_slots();
                slot_inflight[0] = false;
                slot_inflight[1] = false;
                ane_drain_guard.active = false;
                restore_gdn_from_bak();
                throw std::runtime_error(std::string("Metal ANE-pipeline GPU error: ") +
                                         [[cur_cb.error localizedDescription] UTF8String]);
            }
            if (cancelled_now || (has_cancel && prefill_cancel_fn_())) {
                if (slot_inflight[0] || slot_inflight[1]) {
                    ane_->drain_all_slots();
                    slot_inflight[0] = false;
                    slot_inflight[1] = false;
                }
                ane_drain_guard.active = false;
                if (!restore_gdn_from_bak()) {
                    throw std::runtime_error("Metal ANE GDN cancel-restore blit error");
                }
                prefill_cancelled_ = true;
                return;
            }
            auto tg1 = std::chrono::steady_clock::now();
            if (prof) {
                double dt = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
                gpu_wait_ms += dt;
                if (layers_[L].is_linear) gdn_gpu_ms += dt; else fa_gpu_ms += dt;
            }

            if (slot_inflight[other] && ane_->is_slot_done(other)) {
                // The GPU is the bottleneck: slot `other` is already done, so commit the next GPU step first,
                // then submit slot s.
                ane_->wait_slot(other);
                slot_inflight[other] = false;
                if (next_cb != nil) {
                    tg0 = std::chrono::steady_clock::now();
                    [next_cb commit];
                    cur_cb = next_cb;
                    ane_drain_guard.gpu_cb = cur_cb;
                }
                if (qs[s] > 0) {
                    ane_->submit_slot(L, s, qs[s]);
                    slot_inflight[s] = true;
                }
            } else {
                // The ANE is the bottleneck (or this is step 0): submit slot s first, so the ANE is never idle,
                // then wait for slot `other`.
                if (qs[s] > 0) {
                    ane_->submit_slot(L, s, qs[s]);
                    slot_inflight[s] = true;
                }
                if (slot_inflight[other]) {
                    auto ta0 = std::chrono::steady_clock::now();
                    ane_->wait_slot(other);
                    slot_inflight[other] = false;
                    if (prof) {
                        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
                        ane_wait_ms += dt;
                        if (layers_[L].is_linear) gdn_ane_ms += dt; else fa_ane_ms += dt;
                    }
                }
                if (next_cb != nil) {
                    tg0 = std::chrono::steady_clock::now();
                    [next_cb commit];
                    cur_cb = next_cb;
                    ane_drain_guard.gpu_cb = cur_cb;
                }
            }
        }
    }

    // Finalize half 0 (last-layer MLP add and MTP priming) on the GPU while the ANE still runs the last layer
    // of half 1. The buffers of half 0 (buf_hidden_, output_texture(0, *)) are not shared with half 1.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        const int qs_fin0 = qs[0];
        if (qs_fin0 > 0) {
            encode_ane_add(enc, 0);
        }
        if (mtp_loaded_) {
            if (qs_fin0 > 0) barrier();
            cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
            cur_mrope_off_ = (pos_ == 0) ? kMropePrefixBytes : 0;
            encode_final_norm_and_mtp(enc, buf_hidden_, buf_token_ids_, 0,
                                      static_cast<uint32_t>(mA), pos_, false, false);
            cur_mrope_buf_ = nil;
            cur_mrope_off_ = 0;
        }
        if (dflash_loaded_ && df_cap_n[0] > 0) {
            int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
            if (slot_last >= 0) {
                if (qs_fin0 > 0) barrier();
                encode_dflash_capture(enc, buf_hidden_, df_cap_src[0], df_cap_dst[0], df_cap_n[0], slot_last);
            }
            barrier();
            if (pos3d != nullptr) {
                const int h0_end_delta = (mA < n_chunk)
                    ? (pos3d[static_cast<size_t>(mA) * 3 + 0] - (pos_ + mA))
                    : ((end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_);
                encode_dflash_context_commit_mrope(
                    enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0],
                    pos3d + static_cast<size_t>(df_cap_src[0]) * 3, h0_end_delta);
            } else {
                encode_dflash_context_commit(enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0]);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            ane_->drain_all_slots();
            slot_inflight[0] = false;
            slot_inflight[1] = false;
            ane_drain_guard.active = false;
            restore_gdn_from_bak();
            throw std::runtime_error(std::string("Metal ANE finalize half0 error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    if (slot_inflight[1]) {
        auto ta0 = std::chrono::steady_clock::now();
        ane_->wait_slot(1);
        slot_inflight[1] = false;
        if (prof) ane_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    }
    ane_drain_guard.active = false;
    if (prof) {
        std::fprintf(stderr, "[ane_prof] chunk=%d (mA=%d[ane:%d,gpu:%d],mB=%d[ane:%d,gpu:%d]): gpu_cb=%.1f ms (gdn=%.1f fa=%.1f) | ane_extra_wait=%.1f ms (gdn=%.1f fa=%.1f)\n",
                     n_chunk, mA, ane_m[0], gpu_m[0], mB, ane_m[1], gpu_m[1],
                     gpu_wait_ms, gdn_gpu_ms, fa_gpu_ms, ane_wait_ms, gdn_ane_ms, fa_ane_ms);
    }

    // Finalize half 1: last-layer MLP add, final RMSNorm, lm_head, and the MTP and DFlash commits of half 1.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        const int qs_fin1 = qs[1];
        if (qs_fin1 > 0) {
            encode_ane_add(enc, 1);
        }
        if (mtp_loaded_ || is_last) {
            if (qs_fin1 > 0) barrier();
            cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
            cur_mrope_off_ = static_cast<size_t>(mA) * 3u * sizeof(int);
            encode_final_norm_and_mtp(enc, buf_hidden_alt_, buf_token_ids_, tok_off[1],
                                      static_cast<uint32_t>(mB), pos_ + mA, is_last, is_last && compute_argmax);
            cur_mrope_buf_ = nil;
            cur_mrope_off_ = 0;
        }
        if (dflash_loaded_ && df_cap_n[1] > 0) {
            barrier();
            int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
            if (slot_last >= 0) {
                encode_dflash_capture(enc, buf_hidden_alt_, df_cap_src[1], df_cap_dst[1], df_cap_n[1], slot_last);
                barrier();
            }
            if (pos3d != nullptr) {
                const int h1_end_delta = (end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_;
                encode_dflash_context_commit_mrope(
                    enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1],
                    pos3d + static_cast<size_t>(mA + df_cap_src[1]) * 3, h1_end_delta);
            } else {
                encode_dflash_context_commit(enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1]);
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            restore_gdn_from_bak();
            mtp_seeded_ = false;
            if (dflash_loaded_ && (df_cap_n[0] > 0 || df_cap_n[1] > 0)) ++df_ring_epoch_;
            throw std::runtime_error(std::string("Metal ANE finalize half1 error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    pos_ += n_chunk;
    if (dflash_loaded_) {
        df_kv_len_ = pos_;
        if (df_cap_n[0] > 0 || df_cap_n[1] > 0) {
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        }
    }
}

void Qwen38Model::encode_fa_q_prep(
    id enc_id, const TensorView& q_norm, const FullAttnParams& fp,
    bool is_hier, uint32_t pos_mode, bool use_tree_buf, const void* wide_rope_params
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = pso_fa_q_prep_[is_hier ? 1 : 0][pos_mode];
    const uint32_t rows = is_hier ? ((fp.M + 63u) & ~63u) : fp.M;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {buf_qkv_, q_norm});
    [enc setBuffer:(id<MTLBuffer>)(is_hier ? buf_qkv_conv_ : buf_q_) offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    if (pos_mode == 1u) {
        [enc setBuffer:(id<MTLBuffer>)cur_mrope_buf_ offset:cur_mrope_off_ atIndex:5];
    } else if (pos_mode == 2u) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:6];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:6];
    } else if (pos_mode == 3u) {
        [enc setBytes:wide_rope_params length:sizeof(WideTreeRoPEParams) atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_heads_, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Qwen38Model::encode_fa_kv_prep(
    id enc_id, const TensorView& k_norm, const FullAttnParams& fp,
    bool is_paged, int paged_layer_idx, id k_cache, id v_cache,
    id k_sb, id v_sb, uint32_t pos_mode, bool use_tree_buf, const void* wide_rope_params
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = is_paged ? pso_fa_kv_prep_paged_[pos_mode] : pso_fa_kv_prep_mtp_[pos_mode];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {buf_k_, buf_v_, k_norm});
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_}, 8);
    } else {
        bind_buffers(enc, {k_cache, v_cache}, 4);
        if (k_sb != nil) {
            bind_buffers(enc, {k_sb, v_sb}, 6);
        }
    }
    if (pos_mode == 1u) {
        [enc setBuffer:(id<MTLBuffer>)cur_mrope_buf_ offset:cur_mrope_off_ atIndex:10];
    } else if (pos_mode == 2u) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:11];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:11];
    } else if (pos_mode == 3u) {
        [enc setBytes:wide_rope_params length:sizeof(WideTreeRoPEParams) atIndex:12];
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, fp.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Qwen38Model::encode_fa_prefill_hier(
    id enc_id, const FullAttnParams& fp, bool is_paged, int paged_layer_idx,
    id k_cache, id v_cache, id k_sb, id v_sb
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t gqa = static_cast<uint32_t>(num_heads_ / num_kv_heads_);
    const uint32_t M_pad = (fp.M + 63u) & ~63u;
    id pso = is_paged ? pso_fa_prefill_hier_paged_ : pso_fa_prefill_hier_mtp_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {buf_qkv_conv_, buf_z_, buf_attn_out_, buf_split_o_});
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_}, 9);
    } else {
        bind_buffers(enc, {k_cache, v_cache}, 5);
        if (k_sb != nil) {
            bind_buffers(enc, {k_sb, v_sb}, 7);
        }
    }
    [enc dispatchThreadgroups:MTLSizeMake(gqa, static_cast<uint32_t>(num_kv_heads_) * (M_pad / 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_quest_build_bounds(
    id enc_id, const QuestParams& qp, bool is_paged, int paged_layer_idx,
    id k_cache, id k_sb, id k_bounds
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = is_paged ? pso_quest_build_bounds_paged_ : pso_quest_build_bounds_flat_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)k_bounds offset:0 atIndex:0];
    [enc setBytes:&qp length:sizeof(qp) atIndex:1];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_}, 4);
    } else {
        [enc setBuffer:(id<MTLBuffer>)k_cache offset:0 atIndex:2];
        if (k_sb != nil) {
            [enc setBuffer:(id<MTLBuffer>)k_sb offset:0 atIndex:3];
        }
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, qp.end_page - qp.start_page, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_full_attn_layer(
    id enc_id, const LayerWeights& lw, id k_cache, id v_cache, uint32_t M, int start_pos,
    id k_sb, id v_sb, bool skip_input_norm, const TensorView* next_norm, id dual_out_f32,
    id k_bounds, int* quest_built_pages, bool is_mtp, bool use_tree_buf, int paged_layer_idx
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool is_paged = (paged_layer_idx >= 0);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // Input RMSNorm, unless the previous layer's down_proj reduce already applied it.
    if (!skip_input_norm) {
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const bool gen_fa1 = (pso_gen_d1_[0] != nil) && (M == 1u) && !is_mtp && is_paged && (kv_bits_ == 8) &&
                         (cur_mrope_buf_ == nil) && (sparse_kv_budget_ == 0) && (next_norm != nullptr) &&
                         (lw.o_proj.in_dim == gen_out_k_) && (lw.o_proj.out_dim == static_cast<uint32_t>(hidden_size_));
    if (gen_fa1 && gen_d1_uses_[1]++ == 0) std::fprintf(stderr, "[gen-d1] first use (attention layer)\n");
    // Q with gate, K and V projections, dispatched together.
    if (lw.q_proj.tile.buffer != nil && lw.k_proj.tile.buffer != nil && lw.v_proj.tile.buffer != nil) {
        qmm(lw.q_proj, buf_normed_, 0, buf_qkv_, 0, false);
        qmm(lw.k_proj, buf_normed_, 0, buf_k_,   0, false);
        qmm(lw.v_proj, buf_normed_, 0, buf_v_,   0, false);
    } else if (gen_fa1) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[2]];
        bind_buffers(enc, {lw.q_proj.w, lw.q_proj.s, lw.q_proj.b, buf_normed_, buf_qkv_});
        [enc dispatchThreadgroups:MTLSizeMake(lw.q_proj.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[3]];
        bind_buffers(enc, {lw.k_proj.w, lw.k_proj.s, lw.k_proj.b, buf_normed_, buf_k_});
        [enc dispatchThreadgroups:MTLSizeMake(lw.k_proj.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        bind_buffers(enc, {lw.v_proj.w, lw.v_proj.s, lw.v_proj.b, buf_normed_, buf_v_});
        [enc dispatchThreadgroups:MTLSizeMake(lw.v_proj.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (M >= 4u && M <= 8u && pso_tfc_fa_qkv_[0] != nil &&
               lw.q_proj.out_dim == 2u * static_cast<uint32_t>(num_heads_ * head_dim_) &&
               lw.k_proj.out_dim == static_cast<uint32_t>(num_kv_heads_ * head_dim_) &&
               lw.v_proj.out_dim == static_cast<uint32_t>(num_kv_heads_ * head_dim_) &&
               lw.q_proj.in_dim == static_cast<uint32_t>(hidden_size_)) {
        const bool al = q4_is_aligned16(lw.q_proj) && q4_is_aligned16(lw.k_proj) && q4_is_aligned16(lw.v_proj);
        const uint32_t tot_n = lw.q_proj.out_dim + lw.k_proj.out_dim + lw.v_proj.out_dim;
        const QmmParams qp{M, tot_n, lw.q_proj.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_tfc_fa_qkv_[al ? 1 : 0]];
        bind_buffers(enc, {lw.q_proj.w, lw.q_proj.s, lw.q_proj.b,
                           lw.k_proj.w, lw.k_proj.s, lw.k_proj.b,
                           lw.v_proj.w, lw.v_proj.s, lw.v_proj.b,
                           lw.q_proj.w, lw.q_proj.s, lw.q_proj.b,
                           buf_normed_, buf_qkv_, buf_k_, buf_v_, buf_qkv_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(tot_n / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        qmm(lw.q_proj, buf_normed_, 0, buf_qkv_, 0, false);
        qmm(lw.k_proj, buf_normed_, 0, buf_k_,   0, false);
        qmm(lw.v_proj, buf_normed_, 0, buf_v_,   0, false);
    }
    barrier();
    enc = prof_mark(enc, "fa.attn");

    uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
    bool use_vsplit = ((M <= 8u || (cur_tree_.is_tree != 0u && M <= 16u)) && kv_len >= 128u && head_dim_ == 256 && (num_heads_ % num_kv_heads_ == 0));
    bool use_gqa6 = use_vsplit && (num_heads_ == num_kv_heads_ * 6) && (kv_len >= 1024u);
    // Past 2560 tokens the MTP drafter attends to 128 sink tokens and the 2048 most recent. This affects
    // drafts only: the target layers stay dense or use the configured Quest budget.
    uint32_t win_sink   = (is_mtp && kv_len > 2560u) ? 128u : 0u;
    uint32_t win_recent = (is_mtp && kv_len > 2560u) ? 2048u : 0u;
    uint32_t total_pages = ceil_div(kv_len, QUEST_PAGE_SIZE);
    uint32_t budget_pages = (sparse_kv_budget_ > 0)
        ? std::clamp<uint32_t>(static_cast<uint32_t>(sparse_kv_budget_) / QUEST_PAGE_SIZE,
                               QUEST_SINK_PAGES + QUEST_RECENT_PAGES + 16u, QUEST_MAX_ACTIVE_PAGES)
        : 0u;
    bool use_quest = (!is_mtp) && use_gqa6 && (sparse_kv_budget_ > 0) && (k_bounds != nil) && (quest_built_pages != nullptr) &&
                     (total_pages > budget_pages + 64u) && (total_pages <= QUEST_SCORE_STRIDE);
    FullAttnParams fp{
        M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
        static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
        static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
        1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
        win_sink, win_recent
    };

    const bool is_tree = (cur_tree_.is_tree != 0u);
    const uint32_t M_pad = (M + 63u) & ~63u;
    const bool use_hier = (!is_tree) &&
                          (M >= HIER_MIN_M) &&
                          (M <= 1024u) &&
                          (head_dim_ == 256) && (start_pos >= 1024) && (num_heads_ % num_kv_heads_ == 0) &&
                          (static_cast<size_t>(M_pad) * num_heads_ * head_dim_ * 2u <= [(id<MTLBuffer>)buf_qkv_conv_ length]) &&
                          (static_cast<size_t>(M) * num_heads_ * head_dim_ * 4u <= [(id<MTLBuffer>)buf_split_o_ length]);
    if (is_paged) {
        use_kv_slab_resources(enc, paged_layer_idx, /*write=*/true);
    }
    const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : (is_tree ? 2u : 0u);
    encode_fa_q_prep(enc, lw.q_norm, fp, use_hier, pos_mode, use_tree_buf);
    encode_fa_kv_prep(enc, lw.k_norm, fp, is_paged, paged_layer_idx, k_cache, v_cache, k_sb, v_sb, pos_mode, use_tree_buf);
    barrier();

    if (use_hier) {
        encode_fa_prefill_hier(enc, fp, is_paged, paged_layer_idx, k_cache, v_cache, k_sb, v_sb);
    } else {
        if (use_quest) {
            uint32_t recent_start_page = total_pages - QUEST_RECENT_PAGES;
            QuestParams qp{
                kv_len, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_), M,
                static_cast<uint32_t>(*quest_built_pages), recent_start_page, total_pages,
                QUEST_SINK_PAGES, recent_start_page, budget_pages, QUEST_MAX_ACTIVE_PAGES, QUEST_SCORE_STRIDE
            };
            if (qp.end_page > qp.start_page) {
                encode_quest_build_bounds(enc, qp, is_paged, paged_layer_idx, k_cache, k_sb, k_bounds);
                barrier();
                *quest_built_pages = static_cast<int>(qp.end_page);
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_score_pages_];
            bind_buffers(enc, {buf_q_, k_bounds, buf_quest_scores_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 16, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_select_topk_];
            bind_buffers(enc, {buf_quest_scores_, buf_quest_pages_, buf_quest_counts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        const uint32_t win_sz = (win_recent > 0u) ? win_recent : 0u;
        encode_unified_attn(enc, buf_q_, k_cache, v_cache, k_sb, v_sb,
                            buf_z_, buf_attn_out_, M, start_pos, kv_len,
                            is_mtp, is_tree, use_tree_buf,
                            use_quest, budget_pages, win_sink, win_sz, /*out_f16=*/true, paged_layer_idx);
    }
    barrier();

    enc = prof_mark(enc, "fa.out");
    const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
    if (gen_fa1) {
        encode_gen_d1_outproj(enc, lw.o_proj, buf_attn_out_, pan);
    } else if (M >= 1u && M <= 8u && lw.o_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.o_proj.in_dim >= 6144u) {
        // o_proj with its split-K reduce, residual add and the post-attention norm in one pass.
        encode_qmm_q4_f16x_and_norm(enc, lw.o_proj, buf_attn_out_, 0, buf_hidden_, 0, M, pan, buf_normed_);
    } else {
        qmm(lw.o_proj, buf_attn_out_, 0, buf_hidden_, 0, true);
        barrier();

        // Post-attention RMSNorm
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {buf_hidden_, pan, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    enc = prof_mark(enc, "fa.mlp");
    encode_mlp_q4(enc, lw, M, next_norm, dual_out_f32);
    if (prof_cb_ != nil) prof_cur_enc_ = enc;
}

void Qwen38Model::encode_chunk(
    id enc_id, int M_int, int start_pos, bool compute_logits, bool compute_argmax,
    bool verify_all_logits, bool record_gdn, float compact_margin, bool use_tree_buf,
    int df_cap_src_row, int df_cap_n_rows, const Sampler* compact_sampler
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    struct ProfExit { Qwen38Model* m; id<MTLComputeCommandEncoder> __strong* e; ~ProfExit() { if (m->prof_cb_ != nil) m->prof_cur_enc_ = *e; } } prof_exit{this, &enc};
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto bind_tree = [&](uint32_t idx) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:idx];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:idx];
    };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // 1. Embedding lookup
    {
        if (!use_cpu_embed_) {
            EmbedParams ep{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
            bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_token_ids_, buf_hidden_});
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (cur_vis_count_ > 0 && cur_vis_emb_buf_ != nil && cur_vis_rows_buf_ != nil) {
            ScatterEmbedParams sp{cur_vis_count_, static_cast<uint32_t>(hidden_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scatter_embeds_];
            bind_buffers(enc, {{cur_vis_emb_buf_, cur_vis_emb_off_}, {cur_vis_rows_buf_, cur_vis_rows_off_},
                               buf_hidden_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, cur_vis_count_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    // 2. Layers. For M = 1..8 each split-K reduce also applies the residual add and the next RMSNorm.
    const bool mlp_can_fuse_norm = (ane_share_ && ane_share_->shared_count() == num_layers_) ||
                                   (intermediate_size_ >= 6144);
    const bool fuse_decode_norms = (M >= 1u && M <= 8u) && mlp_can_fuse_norm;
    const bool fuse_final_dual   = (verify_all_logits && M >= 2u && M <= 8u && fuse_decode_norms);
    const bool fuse_final_m1     = (M == 1u && !verify_all_logits && !mtp_loaded_ && compute_logits && fuse_decode_norms);
    const bool use_r7 = (M <= 8u);
    const int prev_rec_slot = rec_slot_;
    const int cur_rec_slot  = 1 - rec_slot_;
    const bool use_tree_wy_m8 = record_gdn && (M >= 1u && M <= 8u) &&
                                (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) &&
                                (buf_rec_wy_k_[cur_rec_slot] != nil) &&
                                (!use_tree_buf || buf_gdn_tree_wy_params_ != nil) &&
                                (pso_gdn_tree_wy_verify_m8_ != nil) && (gdn_exec_.pso_tree_wy_commit() != nil);
    PathReplayParams lazy_pr{};
    if (record_gdn && pending_replay_m_ > 0) {
        if (use_tree_wy_m8 || rec_slot_used_wy_[prev_rec_slot]) {
            // Commit the pending tokens here when this round or the previous one uses Tree-WY. Otherwise the
            // replay is folded into this round's GDN kernels through lazy_pr.
            encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
        } else {
            lazy_pr.len = static_cast<uint32_t>(pending_replay_m_);
            for (uint32_t j = 0; j < lazy_pr.len; ++j) lazy_pr.path[j] = pending_path_[j];
        }
    }
    TreeParams lin_tp{};
    GdnTreeWyParams wy_lin_p{};
    if (use_tree_wy_m8) {
        lin_tp.is_tree = 0u;
        lin_tp.n_nodes = M;
        for (uint32_t t = 0; t < 16u; ++t) lin_tp.parent[t] = static_cast<int32_t>(t) - 1;
        wy_lin_p.M        = M;
        wy_lin_p.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
        wy_lin_p.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
        wy_lin_p.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
        wy_lin_p.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
        wy_lin_p.v_stride = static_cast<uint32_t>(lin_conv_dim_);
        wy_lin_p.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
        wy_lin_p.slot_base = 0u;
        wy_lin_p.out_base  = 0u;
        for (uint32_t t = 0; t < 8u; ++t) {
            wy_lin_p.parent[t] = (cur_tree_.is_tree != 0u) ? cur_tree_.parent[t] : (static_cast<int32_t>(t) - 1);
            wy_lin_p.mask[t]   = 0u; // the kernel builds the masks from parent[]
        }
    }
    for (int i = 0; i < num_layers_; ++i) {
        const LayerWeights& lw = layers_[i];
        LayerState& st = states_[i];
        const bool skip_in_norm = fuse_decode_norms && (i > 0);
        const bool is_last_layer = (i + 1 == num_layers_);
        const TensorView* next_in_norm = fuse_decode_norms
            ? (!is_last_layer ? &layers_[i + 1].input_norm
                              : ((fuse_final_dual || fuse_final_m1) ? &final_norm_ : nullptr))
            : nullptr;
        id dual_f32 = (is_last_layer && fuse_final_dual && mtp_loaded_) ? buf_mtp_verify_hid_ : nil;

        if (!lw.is_linear) {
            enc = prof_mark(enc, "fa.proj");
            encode_full_attn_layer(enc, lw, nil, nil, M, start_pos, nil, nil,
                                   skip_in_norm, next_in_norm, dual_f32, st.k_bounds, &st.quest_built_pages,
                                   /*is_mtp=*/false, use_tree_buf, /*paged_layer_idx=*/i);
            if (prof_cb_ != nil) enc = prof_cur_enc_;
            if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
                int df_slot = dflash_->target_capture_slot(i);
                if (df_slot >= 0) {
                    enc = prof_mark(enc, "dfcap");
                    encode_dflash_capture(enc, buf_hidden_, df_cap_src_row, 0, df_cap_n_rows, df_slot);
                    if (is_last_layer) barrier();
                }
            }
            continue;
        }

        enc = prof_mark(enc, "gdn.proj");
        // Input RMSNorm, unless the previous layer's down_proj reduce already applied it.
        if (!skip_in_norm) {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        id qkv_dst = record_gdn ? rec_qkv_[cur_rec_slot][i] : buf_qkv_;
        const bool gen_d1 = (pso_gen_d1_[0] != nil) && (M == 1u) && !record_gdn && (cur_tree_.is_tree == 0u) && use_r7 && fuse_decode_norms;
        if (gen_d1 && gen_d1_uses_[0]++ == 0) std::fprintf(stderr, "[gen-d1] first use (recurrent layer)\n");
        id a_dst   = record_gdn ? rec_a_[cur_rec_slot][i]   : buf_a_;
        id b_dst   = record_gdn ? rec_b_[cur_rec_slot][i]   : buf_b_;

        if (gen_d1) {
            if (lw.in_proj_qkv.tile.buffer != nil && lw.in_proj_z.tile.buffer != nil) {
                qmm(lw.in_proj_qkv, buf_normed_, 0, qkv_dst, 0, false);
                qmm(lw.in_proj_z,   buf_normed_, 0, buf_z_,  0, false);
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[0]];
                bind_buffers(enc, {lw.in_proj_qkv.w, lw.in_proj_qkv.s, lw.in_proj_qkv.b, buf_normed_, qkv_dst});
                [enc dispatchThreadgroups:MTLSizeMake(lw.in_proj_qkv.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[1]];
                bind_buffers(enc, {lw.in_proj_z.w, lw.in_proj_z.s, lw.in_proj_z.b, buf_normed_, buf_z_});
                [enc dispatchThreadgroups:MTLSizeMake(lw.in_proj_z.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[4]];
            bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s, lw.in_proj_b.b,
                               buf_normed_, a_dst, b_dst});
            { QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u}; [enc setBytes:&qp length:sizeof(qp) atIndex:9]; }
            [enc dispatchThreadgroups:MTLSizeMake(2u * lw.in_proj_a.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
        if (lw.in_proj_qkv.tile.buffer == nil && lw.in_proj_z.tile.buffer == nil &&
            M >= 4u && M <= 8u && pso_tfc_gdn_qkvz_[0] != nil &&
            lw.in_proj_qkv.out_dim == static_cast<uint32_t>(lin_conv_dim_) &&
            lw.in_proj_z.out_dim == static_cast<uint32_t>(lin_num_v_heads_ * lin_head_v_dim_) &&
            lw.in_proj_qkv.in_dim == static_cast<uint32_t>(hidden_size_)) {
            const bool al = q4_is_aligned16(lw.in_proj_qkv) && q4_is_aligned16(lw.in_proj_z);
            const uint32_t tot_n = lw.in_proj_qkv.out_dim + lw.in_proj_z.out_dim;
            const QmmParams qp{M, tot_n, lw.in_proj_qkv.in_dim, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_tfc_gdn_qkvz_[al ? 1 : 0]];
            bind_buffers(enc, {lw.in_proj_qkv.w, lw.in_proj_qkv.s, lw.in_proj_qkv.b,
                               lw.in_proj_z.w,   lw.in_proj_z.s,   lw.in_proj_z.b,
                               lw.in_proj_qkv.w, lw.in_proj_qkv.s, lw.in_proj_qkv.b,
                               lw.in_proj_qkv.w, lw.in_proj_qkv.s, lw.in_proj_qkv.b,
                               buf_normed_, qkv_dst, buf_z_, qkv_dst, qkv_dst});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(tot_n / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            qmm(lw.in_proj_qkv, buf_normed_, 0, qkv_dst, 0, false);
            qmm(lw.in_proj_z,   buf_normed_, 0, buf_z_,  0, false);
        }
        if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
            QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
            id ab_pso = (pso_gen_ab8_ != nil) ? pso_gen_ab8_ : pso_mma_in_proj_ab_f16x_;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ab_pso];
            bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                               lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
            QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(pso_gen_ab16_ != nil ? pso_gen_ab16_ : pso_qmm_q4_in_proj_ab16_f16x_)];
            bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                               lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            qmm(lw.in_proj_b,   buf_normed_, 0, b_dst,   0, false);
            qmm(lw.in_proj_a,   buf_normed_, 0, a_dst,   0, false);
        }
        }
        barrier();

        const bool is_tree = (cur_tree_.is_tree != 0u);
        const size_t val_f16_bytes = static_cast<size_t>(M) * lin_num_v_heads_ * lin_head_v_dim_ * sizeof(uint16_t);
        const size_t y_f16_off     = (val_f16_bytes + 255ull) & ~255ull;
        const bool use_gdn_f16     = !record_gdn && !is_tree && !use_r7 && (M > 8u) &&
                                     (lin_head_k_dim_ == 128 && lin_head_v_dim_ == 128) &&
                                     (y_f16_off + val_f16_bytes <= [(id<MTLBuffer>)buf_qkv_conv_ length]);

        const int lin_idx = lin_layer_index_[static_cast<size_t>(i)];
        enc = prof_mark(enc, "gdn.prework");
        {
            GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                             static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
            if (use_tree_wy_m8) {
                // Tree-WY prework: does not modify st.conv_state; writes K into buf_rec_wy_k_[cur_rec_slot].
                const size_t wy_k_off = static_cast<size_t>(lin_idx) * rec_wy_k_stride_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_];
                bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_,
                                   {buf_rec_wy_k_[cur_rec_slot], wy_k_off}, a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_,
                                   buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                if (is_tree) bind_tree(14u);
                else         [enc setBytes:&lin_tp length:sizeof(lin_tp) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (record_gdn) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_lazy_];
                bind_buffers(enc, {rec_qkv_[prev_rec_slot][i], qkv_dst, lw.conv1d_w, st.conv_state, buf_qkv_conv_,
                                   buf_q_, buf_k_, rec_a_[prev_rec_slot][i], rec_b_[prev_rec_slot][i], a_dst, b_dst,
                                   lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:15];
                [enc setBytes:&lazy_pr length:sizeof(lazy_pr) atIndex:16];
                if (use_tree_buf && is_tree) bind_tree(17u);
                else                         [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (is_tree) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_];
                bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_, buf_k_,
                                   a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                bind_tree(14u);
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (use_r7) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_fused_];
                bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_, buf_k_,
                                   a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                gdn_exec_.encode_prework(enc, qkv_dst, lw.conv1d_w, st.conv_state,
                                         buf_qkv_conv_, buf_q_, buf_k_, a_dst, b_dst,
                                         lw.A_log, lw.dt_bias, buf_g_, buf_beta_, M, rms_eps_, use_gdn_f16);
                barrier();
                gdn_exec_.encode_conv_update(enc, qkv_dst, st.conv_state, M);
                if (!use_gdn_f16) {
                    // The FP32 recurrence writes buf_attn_out_, which may alias buf_qkv_.
                    barrier();
                }
            }
        }

        enc = prof_mark(enc, "gdn.rec");
        {
            const bool use_wy_prefill = (!record_gdn && !is_tree && use_gdn_f16 && M >= 128u &&
                                         lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                         gdn_exec_.pso_wy_factor() != nil && gdn_exec_.pso_wy_rec() != nil);
            if (use_tree_wy_m8) {
                const size_t wy_k_off = static_cast<size_t>(lin_idx) * rec_wy_k_stride_;
                const size_t wy_u_off = static_cast<size_t>(lin_idx) * rec_wy_u_stride_;
                const size_t wy_g_off = static_cast<size_t>(lin_idx) * rec_wy_gamma_stride_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_verify_m8_];
                bind_buffers(enc, {buf_q_, {buf_rec_wy_k_[cur_rec_slot], wy_k_off}, buf_qkv_conv_, buf_g_, buf_beta_,
                                   st.ssm_state, buf_attn_out_, {buf_rec_wy_u_[cur_rec_slot], wy_u_off},
                                   {buf_rec_wy_gamma_[cur_rec_slot], wy_g_off}});
                if (use_tree_buf && is_tree) {
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_tree_wy_params_ offset:0 atIndex:9];
                } else {
                    [enc setBytes:&wy_lin_p length:sizeof(wy_lin_p) atIndex:9];
                }
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                      static_cast<uint32_t>(lin_num_v_heads_), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (use_wy_prefill) {
                const uint32_t num_chunks = ceil_div(M, 64u);
                ensure_gdn_wy_scratch(num_chunks);
                const uint32_t sr_salt = (++gdn_sr_step_) * 0x9E3779B9u ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
                gdn_exec_.encode_wy_factor(enc, buf_q_, buf_k_, buf_qkv_conv_, 0, buf_g_, buf_beta_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_W_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_Utilde_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_M_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_decay_, M, sr_salt);
                barrier();
                gdn_exec_.encode_wy_recurrence(enc, buf_q_, buf_k_,
                                               buf_gdn_wy_scratch_, gdn_wy_off_W_,
                                               buf_gdn_wy_scratch_, gdn_wy_off_Utilde_,
                                               buf_gdn_wy_scratch_, gdn_wy_off_M_,
                                               buf_gdn_wy_scratch_, gdn_wy_off_decay_,
                                               st.ssm_state, buf_qkv_conv_, y_f16_off, st.ssm_state, M, sr_salt);
                barrier();
            } else {
                GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                                static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                                static_cast<uint32_t>(lin_conv_dim_)};
                if (record_gdn) {
                    id rec_pso = is_tree
                        ? ((cur_tree_.pad0 <= 1u) ? pso_gdn_rec_tree_lazy_s1_
                                                  : ((cur_tree_.pad0 == 2u) ? pso_gdn_rec_tree_lazy_s2_ : pso_gdn_rec_tree_lazy_))
                        : pso_gdn_rec_lazy_;
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)rec_pso];
                    bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, st.ssm_state, buf_attn_out_});
                    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                    [enc setBytes:&lazy_pr length:sizeof(lazy_pr) atIndex:8];
                    if (is_tree) bind_tree(9u);
                } else {
                    id rec_pso = use_gdn_f16 ? gdn_exec_.pso_rec_f16() : (is_tree ? pso_gdn_rec_tree_ : gdn_exec_.pso_rec_f32());
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)rec_pso];
                    bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, st.ssm_state});
                    if (use_gdn_f16) [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:6];
                    else             [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
                    if (is_tree) bind_tree(9u);
                }
                [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();
            }
        }

        enc = prof_mark(enc, "gdn.norm");
        gdn_exec_.encode_gated_norm(enc, use_gdn_f16 ? buf_qkv_conv_ : buf_attn_out_,
                                    use_gdn_f16 ? y_f16_off : 0u, buf_z_, lw.gdn_norm, buf_gdn_normed_,
                                    M, rms_eps_, use_gdn_f16);
        barrier();

        enc = prof_mark(enc, "gdn.out");
        const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
        if (gen_d1) {
            encode_gen_d1_outproj(enc, lw.out_proj, buf_gdn_normed_, pan);
        } else if (fuse_decode_norms && lw.out_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.out_proj.in_dim >= 6144u) {
            // out_proj with its split-K reduce, residual add and the post-attention norm in one pass.
            encode_qmm_q4_f16x_and_norm(enc, lw.out_proj, buf_gdn_normed_, 0, buf_hidden_, 0, M, pan, buf_normed_);
        } else {
            qmm(lw.out_proj, buf_gdn_normed_, 0, buf_hidden_, 0, true);
            barrier();

            // Post-attention RMSNorm
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {buf_hidden_, pan, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        enc = prof_mark(enc, "mlp");
        encode_mlp_q4(enc, lw, M, next_in_norm, dual_f32);
        if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
            int df_slot = dflash_->target_capture_slot(i);
            if (df_slot >= 0) {
                enc = prof_mark(enc, "dfcap");
                encode_dflash_capture(enc, buf_hidden_, df_cap_src_row, 0, df_cap_n_rows, df_slot);
                if (is_last_layer) barrier();
            }
        }
    }
    if (record_gdn) {
        rec_slot_used_wy_[cur_rec_slot] = use_tree_wy_m8;
        rec_slot_ = cur_rec_slot;
        pending_replay_m_ = 0;
    }

    enc = prof_mark(enc, "head");
    // 3. Final RMSNorm and lm_head.
    if (verify_all_logits) {
        const uint32_t V = static_cast<uint32_t>(vocab_size_);
        uint32_t n_tg_am = 128u;
        bool fused_lmh_max = false;
        if (M >= 2u && M <= 8u) {
            if (!fuse_final_dual) {
                NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
                if (mtp_loaded_) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
                    bind_buffers(enc, {buf_hidden_, final_norm_, buf_mtp_verify_hid_});
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                    bind_buffers(enc, {buf_hidden_, final_norm_, buf_normed_});
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            }
            // buf_normed_ (FP16) is valid here, and buf_mtp_verify_hid_ (FP32) when mtp_loaded_.
            if (compute_argmax || compact_margin > 0.0f) {
                const uint32_t skip_logits = (compute_argmax && compact_margin == 0.0f) ? 1u : 0u;
                QmmParams qp{M, lm_head_.out_dim, lm_head_.in_dim, skip_logits};
                n_tg_am = ceil_div(lm_head_.out_dim, 32u);
                const bool lmh_a16 = q4_is_aligned16(lm_head_);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lmh_a16 ? pso_mma_lmhead_max_f16x_a16_ : pso_mma_lmhead_max_f16x_)];
                bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_mtp_logits_,
                                   buf_argmax_parts_});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                fused_lmh_max = true;
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_mtp_logits_, 0, M, false);
            }
        } else {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            if (mtp_loaded_) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
                bind_buffers(enc, {buf_hidden_, final_norm_, buf_mtp_verify_hid_});
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                bind_buffers(enc, {buf_hidden_, final_norm_, buf_normed_});
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_mtp_logits_, 0, M, false);
        }
        if (compute_argmax) {
            barrier();
            if (!fused_lmh_max) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
                bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_});
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_, buf_mtp_argmax_});
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (compact_margin > 0.0f && compact_sampler != nullptr && compactor_.ready()) {
            // Compact the candidates within compact_margin of each row's maximum, on the GPU (penalty-aware).
            barrier();
            if (!fused_lmh_max) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
                bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_});
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            compactor_.encode_from_parts(enc, buf_mtp_logits_, buf_argmax_parts_, n_tg_am, M, compact_sampler);
        }
        return;
    }

    if (mtp_loaded_) {
        // Final-norm all M target rows into buf_mtp_in_hid_. When start_pos > 0 they start at row 1 and row 0
        // holds the previous chunk's buf_mtp_last_hid_, the hidden that MTP KV priming pairs with token 0.
        size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(float);
        size_t dst_off = (start_pos > 0) ? row_bytes : 0;
        if (start_pos > 0) {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {buf_mtp_last_hid_, buf_mtp_in_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
            bind_buffers(enc, {buf_hidden_, final_norm_, {buf_mtp_in_hid_, dst_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        // Save the last row in buf_mtp_last_hid_ for the next chunk or the first MTP seed.
        size_t last_hid_off = dst_off + static_cast<size_t>(M - 1u) * row_bytes;
        {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {{buf_mtp_in_hid_, last_hid_off}, buf_mtp_last_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        if (compute_logits) {
            // At the end of prefill the lm_head runs on the last row only.
            size_t last_off = static_cast<size_t>(M - 1u) * row_bytes;
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{buf_hidden_, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (compute_argmax) {
                QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
                uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)((pso_gen_d1_[7] != nil) ? pso_gen_d1_[7] : (q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_))];
                bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
            }
            barrier();
        }

        // Fill the MTP KV cache: each token is paired with the target hidden of the token before it.
        if (start_pos == 0 && M > 1u) {
            encode_mtp_kv_prime(enc, buf_token_ids_, sizeof(int), buf_mtp_in_hid_, 0, static_cast<int>(M - 1u), 0);
        } else if (start_pos > 0) {
            const size_t saved_off = cur_mrope_off_;
            if (cur_mrope_buf_ != nil && cur_mrope_off_ >= 3u * sizeof(int)) {
                cur_mrope_off_ -= 3u * sizeof(int);
            }
            encode_mtp_kv_prime(enc, buf_token_ids_, 0, buf_mtp_in_hid_, 0, static_cast<int>(M), start_pos - 1);
            cur_mrope_off_ = saved_off;
        }
        return;
    }

    if (compute_logits) {
        if (!fuse_final_m1) {
            size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{buf_hidden_, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        if (compute_argmax) {
            QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
            uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)((pso_gen_d1_[7] != nil) ? pso_gen_d1_[7] : (q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_))];
            bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
        }
    }

    if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
        barrier();
        if (cur_mrope_buf_ != nil) {
            const int* chunk_pos3d = reinterpret_cast<const int*>(
                static_cast<const uint8_t*>([(id<MTLBuffer>)cur_mrope_buf_ contents]) + cur_mrope_off_);
            encode_dflash_context_commit_mrope(
                enc, 0, df_cap_n_rows, start_pos + df_cap_src_row,
                chunk_pos3d + static_cast<size_t>(df_cap_src_row) * 3,
                cur_chunk_end_rope_delta_);
        } else {
            encode_dflash_context_commit(enc, 0, df_cap_n_rows, start_pos + df_cap_src_row);
        }
    }
}


void Qwen38Model::push_history_tokens_batch(const int* tokens, size_t n, bool deduplicate_suffix) {
    if (!tokens || n == 0) return;
    token_history_.reserve(token_history_.size() + n);
    uint32_t* rm = buf_draft_row_map_
        ? reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]) : nullptr;
    const size_t rm_sz = draft_in_map_.size();
    uint32_t* ex = (bs_enabled_ && bitscreen_.extra_ids_host() != nullptr)
        ? bitscreen_.extra_ids_host() : nullptr;
    const size_t ex_sz = bs_in_extra_.size();

    for (size_t i = 0; i < n; ++i) {
        const int tok = tokens[i];
        token_history_.push_back(tok);
        if (tok < 0) continue;
        const uint32_t utok = static_cast<uint32_t>(tok);
        if (rm && utok < rm_sz && !draft_in_map_[utok] && draft_row_count_ < draft_row_map_cap_) {
            draft_in_map_[utok] = 1u;
            rm[draft_row_count_++] = utok;
        }
        if (ex && utok >= bs_vocab_ && utok < ex_sz && !bs_in_extra_[utok] && bs_extra_count_ < 128u) {
            bs_in_extra_[utok] = 1u;
            ex[bs_extra_count_++] = utok;
        }
    }
    if (deduplicate_suffix) {
        suffix_cache_.ingest_restored_prefix(tokens, n);
    } else {
        suffix_cache_.push_session_tokens(tokens, n);
    }
    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }
}

void Qwen38Model::push_history_token(int tok) {
    add_draft_token(tok);
    suffix_cache_.push_session_token(tok);
    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }
    token_history_.push_back(tok);
}


const float* Qwen38Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    prefill_cancelled_ = false;
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const int orig_pos = pos_;
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pos_, n_tokens, cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? std::max(0, pos_ - 1) : -1);

    auto t0 = std::chrono::steady_clock::now();
    int offset = 0;
    const int ane_base_chunk = (ane_ && ane_->ready()) ? (2 * ane_->active_subs() * ane_->block_rows()) : 0;
    const int ane_max_chunk = ane_base_chunk;
    // forward_ane_chunk() checks for cancellation at every half-layer step and restores the GDN state, so
    // chunks keep their full size when a cancel callback is set.
    const bool has_cancel = static_cast<bool>(prefill_cancel_fn_);
    const int ane_min = ane_min_;
    const int df_cap_from = dflash_loaded_ ? std::max(0, (pos_ + n_tokens) - dflash_->config().sliding_window) : INT_MAX;
    bool used_ane = false;
    while (offset < n_tokens) {
        if (has_cancel && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            break;
        }
        int rem = n_tokens - offset;
        if (ane_max_chunk > 0 && rem >= ane_min) {
            int m = std::min(ane_max_chunk, rem);
            // A tail of at most 128 tokens joins this ANE pass; forward_ane_chunk runs it on the GPU.
            if (rem > ane_max_chunk && rem <= ane_base_chunk + 128) {
                m = rem;
            } else if (rem > ane_max_chunk && rem - m < ane_min && rem <= 2 * ane_max_chunk) {
                // The tail would be shorter than ane_min: split evenly across two ANE chunks instead.
                m = rem / 2;
            }
            bool is_last = (offset + m == n_tokens);
            forward_ane_chunk(tokens + offset, m, is_last, is_last && (out_argmax != nullptr), nullptr, nullptr, df_cap_from);
            if (prefill_cancelled_) break;
            used_ane = true;
            offset += m;
            continue;
        }
        (void)used_ane;

        int m = std::min(chunk_size_, rem);
        bool is_last = (offset + m == n_tokens);
        int df_src = -1, df_n = 0;
        if (dflash_loaded_) {
            int c0 = std::max(pos_, df_cap_from);
            int c1 = pos_ + m;
            if (c1 > c0) { df_src = c0 - pos_; df_n = c1 - c0; }
        }
        std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens + offset, static_cast<size_t>(m) * sizeof(int));
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tokens + offset, m, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, 0.0f, false, df_src, df_n);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal command buffer error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        pos_ += m;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_n > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        offset += m;
    }

    if (prefill_cancelled_) {
        kv_pool_.truncate_seq(active_kv_pages_, pos_);
        if (dflash_loaded_ && offset > 0 && df_cap_from > orig_pos) {
            df_ring_valid_from_ = std::max(df_ring_valid_from_, std::min(pos_, df_cap_from));
        }
    }
    if (offset > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, orig_pos, tokens, offset, rope_delta_, active_img_sig_);
    }
    sync_page_table_gpu();
    if (offset > 0) push_history_tokens_batch(tokens, static_cast<size_t>(offset), false);
    if (offset >= 2) {
        // A prefill starts a turn: reset the suffix cursor and the per-turn calibration.
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
        wide_last_acc_ = 0;
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
        turn_boundary_pending_ = true;
    }
    // Size the draft vocabulary from the prompt: widen to a tier when more than 10% of the regular tokens lie
    // above the tier below it. A few rare ids do not widen it.
    if (draft_vocab_size_ < static_cast<uint32_t>(vocab_size_) && offset >= 16) {
        int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
        for (int i = 0; i < offset; ++i) {
            int tk = tokens[i];
            if (tk < 0 || static_cast<uint32_t>(tk) >= special_tok_lo_) continue;
            ++n_reg;
            if (tk >= static_cast<int>(FAST_DRAFT_VOCAB)) ++n_gt32;
            if (tk >= static_cast<int>(MED_DRAFT_VOCAB))  ++n_gt64;
            if (tk >= static_cast<int>(HI_DRAFT_VOCAB))   ++n_gt152;
        }
        if (n_reg >= 16) {
            if (n_gt152 * 10 > n_reg) {
                draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
            } else if (n_gt64 * 10 > n_reg && draft_vocab_size_ < HI_DRAFT_VOCAB) {
                draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            } else if (n_gt32 * 10 > n_reg && draft_vocab_size_ < MED_DRAFT_VOCAB) {
                draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            }
        }
    }

    // forward() advanced the target directly, so the MTP seed is stale. The first MTP round seeds again.
    if (offset > 0) {
        mtp_seeded_ = false;
        mtp_pos_ = pos_ - 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = offset;
    }
    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

EncodedImage Qwen38Model::encode_image_url(const std::string& url) {
    if (!has_vision()) {
        throw std::runtime_error("Model does not have vision tower weights loaded");
    }
    return vision_->encode_url(url);
}

int Qwen38Model::count_image_tokens_url(const std::string& url) const {
    if (!has_vision()) {
        throw std::runtime_error("Model does not have vision tower weights loaded");
    }
    return vision_->count_image_tokens_url(url);
}

const float* Qwen38Model::forward_multimodal(
    const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
    int* out_argmax, StepStats* stats
) {
    if (images.empty()) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }
    prefill_cancelled_ = false;
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const int orig_pos = pos_;
    const uint64_t orig_img_sig = active_img_sig_;
    auto hash_single_image = [](const EncodedImage& img) -> uint64_t {
        if (img.content_hash != 0ull) return img.content_hash;
        uint64_t h = RadixKvPool::splitmix64(
            (static_cast<uint64_t>(img.grid_h) << 32) ^ static_cast<uint64_t>(img.grid_w) ^ 0x9E3779B97F4A7C15ull);
        if (!img.embeddings_empty()) {
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, img.embeddings_data(), sizeof(b0));
            std::memcpy(&b1, img.embeddings_data() + (img.embeddings_size() - 1u), sizeof(b1));
            h = RadixKvPool::splitmix64(h ^ (static_cast<uint64_t>(b0) << 32) ^ static_cast<uint64_t>(b1));
        }
        return h ? h : 1ull;
    };
    auto compute_img_sig = [&](size_t n_imgs) -> uint64_t {
        if (n_imgs == 0u) return orig_img_sig;
        std::vector<uint64_t> all_hashes = active_image_hashes_;
        all_hashes.reserve(all_hashes.size() + n_imgs);
        for (size_t k = 0; k < n_imgs; ++k) {
            all_hashes.push_back(hash_single_image(images[k]));
        }
        uint64_t h = RadixKvPool::hash_image_hashes(all_hashes);
        return h ? h : 1ull;
    };

    // 1. Validate every image span and embedding before any KV page changes, and build the 3D M-RoPE positions.
    std::vector<int> all_pos3d(static_cast<size_t>(n_tokens) * 3);
    std::vector<const float*> all_vis_ptrs(static_cast<size_t>(n_tokens), nullptr);
    std::vector<int> img_end_off(images.size(), INT_MAX);
    int cur_rope = pos_ + rope_delta_;
    size_t img_idx = 0;

    for (int i = 0; i < n_tokens; ) {
        if (tokens[i] == image_token_id_) {
            if (img_idx >= images.size()) {
                throw std::runtime_error("Multimodal prompt has more image_pad spans than provided images");
            }
            const EncodedImage& img = images[img_idx++];
            if (img.grid_h <= 0 || img.grid_w <= 0 || (img.grid_h % 2) != 0 || (img.grid_w % 2) != 0) {
                throw std::runtime_error("Multimodal encoded image has invalid grid dimensions");
            }
            int llm_gh = img.grid_h / 2;
            int llm_gw = img.grid_w / 2;
            int n_img = img.num_tokens();
            if (n_img <= 0 || n_img != llm_gh * llm_gw || i + n_img > n_tokens) {
                throw std::runtime_error("Multimodal image_pad token count mismatch with encoded image");
            }
            const size_t expected_emb = static_cast<size_t>(n_img) * static_cast<size_t>(hidden_size_);
            if (img.embeddings_size() != expected_emb) {
                throw std::runtime_error("Multimodal encoded image embedding size mismatch with model hidden_size");
            }
            for (int k = 0; k < n_img; ++k) {
                if (tokens[i + k] != image_token_id_) {
                    throw std::runtime_error("Multimodal image_pad span interrupted by non-image token");
                }
            }
            for (int r = 0; r < llm_gh; ++r) {
                for (int c = 0; c < llm_gw; ++c) {
                    int k = r * llm_gw + c;
                    int idx = i + k;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 0] = cur_rope;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 1] = cur_rope + r;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 2] = cur_rope + c;
                    all_vis_ptrs[static_cast<size_t>(idx)] =
                        img.embeddings_data() + static_cast<size_t>(k) * hidden_size_;
                }
            }
            cur_rope += std::max(llm_gh, llm_gw);
            i += n_img;
            img_end_off[img_idx - 1] = i;
        } else {
            all_pos3d[static_cast<size_t>(i) * 3 + 0] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3 + 1] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3 + 2] = cur_rope;
            cur_rope += 1;
            ++i;
        }
    }
    if (img_idx != images.size()) {
        throw std::runtime_error("Multimodal prompt has fewer image_pad spans than provided images");
    }

    active_img_sig_ = compute_img_sig(images.size());
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pos_, n_tokens, cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? std::max(0, pos_ - 1) : -1);

    auto t0 = std::chrono::steady_clock::now();

    // 2. Process in ANE or GPU chunks, with M-RoPE positions and the vision embeddings scattered in.
    int offset = 0;
    const int ane_base_chunk = (ane_ && ane_->ready()) ? (2 * ane_->active_subs() * ane_->block_rows()) : 0;
    const int ane_max_chunk = ane_base_chunk;
    const bool has_cancel = static_cast<bool>(prefill_cancel_fn_);
    const size_t max_vis_c = std::max<size_t>(
        static_cast<size_t>(chunk_size_),
        ane_base_chunk > 0 ? static_cast<size_t>(ane_base_chunk + 128) : static_cast<size_t>(chunk_size_)
    );

    auto align_end_outside_image = [&](int m_cand) -> int {
        if (m_cand <= 0 || offset + m_cand >= n_tokens) return m_cand;
        if (all_vis_ptrs[offset + m_cand] == nullptr || all_vis_ptrs[offset + m_cand - 1] == nullptr) return m_cand;
        int cut = offset + m_cand - 1;
        while (cut > offset && all_vis_ptrs[cut - 1] != nullptr) --cut;
        return (cut > offset) ? (cut - offset) : m_cand;
    };

    const int ane_min = ane_min_;
    const int df_cap_from = dflash_loaded_ ? std::max(0, (pos_ + n_tokens) - dflash_->config().sliding_window) : INT_MAX;
    while (offset < n_tokens) {
        // No cancellation inside an image span, so rope_delta_ and the kept prefix end on an image boundary.
        const bool in_image_span = (offset > 0 && all_vis_ptrs[offset] != nullptr && all_vis_ptrs[offset - 1] != nullptr);
        if (has_cancel && !in_image_span && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            break;
        }
        int rem = n_tokens - offset;
        if (ane_max_chunk > 0 && rem >= ane_min) {
            int m = std::min(ane_max_chunk, rem);
            if (rem > ane_max_chunk && rem <= ane_base_chunk + 128) {
                m = rem;
            } else if (rem > ane_max_chunk && rem - m < ane_min && rem <= 2 * ane_max_chunk) {
                m = rem / 2;
            }
            m = align_end_outside_image(m);
            if (m >= ane_min) {
                bool is_last = (offset + m == n_tokens);
                const int* prev_p3d = (offset > 0)
                    ? (all_pos3d.data() + static_cast<size_t>(offset - 1) * 3)
                    : nullptr;
                const int chunk_end_delta = (offset + m < n_tokens)
                    ? (all_pos3d[static_cast<size_t>(offset + m) * 3 + 0] - (pos_ + m))
                    : (cur_rope - (pos_ + m));
                forward_ane_chunk(tokens + offset, m, is_last, is_last && (out_argmax != nullptr),
                                  all_pos3d.data() + static_cast<size_t>(offset) * 3,
                                  all_vis_ptrs.data() + offset, df_cap_from, prev_p3d,
                                  /*allow_mid_chunk_cancel=*/!in_image_span, chunk_end_delta);
                if (prefill_cancelled_) break;
                offset += m;
                rope_delta_ = chunk_end_delta;
                continue;
            }
        }

        int m = align_end_outside_image(std::min(chunk_size_, rem));
        bool is_last = (offset + m == n_tokens);
        int df_src = -1, df_n = 0;
        if (dflash_loaded_) {
            int c0 = std::max(pos_, df_cap_from);
            int c1 = pos_ + m;
            if (c1 > c0) { df_src = c0 - pos_; df_n = c1 - c0; }
        }
        std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens + offset, static_cast<size_t>(m) * sizeof(int));
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tokens + offset, m, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }

        if (!buf_mrope_pos_ || [(id<MTLBuffer>)buf_mrope_pos_ length] < (max_vis_c + 1ull) * 3u * sizeof(int)) {
            buf_mrope_pos_ = ctx_.alloc_shared((max_vis_c + 1ull) * 3u * sizeof(int));
        }
        if (!buf_vis_embeds_) buf_vis_embeds_ = ctx_.alloc_shared(max_vis_c * hidden_size_ * sizeof(float));
        if (!buf_vis_rows_)   buf_vis_rows_   = ctx_.alloc_shared(max_vis_c * sizeof(uint32_t));

        {
            int* mr_dst = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mrope_pos_ contents]);
            if (offset > 0) {
                const int* prev_p3d = all_pos3d.data() + static_cast<size_t>(offset - 1) * 3;
                mr_dst[0] = prev_p3d[0]; mr_dst[1] = prev_p3d[1]; mr_dst[2] = prev_p3d[2];
            } else {
                const int prev_r = (pos_ > 0) ? (pos_ - 1 + rope_delta_) : 0;
                mr_dst[0] = prev_r; mr_dst[1] = prev_r; mr_dst[2] = prev_r;
            }
            std::memcpy(mr_dst + 3,
                        all_pos3d.data() + static_cast<size_t>(offset) * 3,
                        static_cast<size_t>(m) * 3u * sizeof(int));
        }

        float* dst_emb = reinterpret_cast<float*>([(id<MTLBuffer>)buf_vis_embeds_ contents]);
        uint32_t* dst_rows = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_vis_rows_ contents]);
        uint32_t vcnt = 0;
        for (int r = 0; r < m; ++r) {
            const float* vp = all_vis_ptrs[offset + r];
            if (vp != nullptr) {
                std::memcpy(dst_emb + static_cast<size_t>(vcnt) * hidden_size_, vp,
                            static_cast<size_t>(hidden_size_) * sizeof(float));
                dst_rows[vcnt] = static_cast<uint32_t>(r);
                ++vcnt;
            }
        }

        cur_mrope_buf_    = buf_mrope_pos_;
        cur_mrope_off_    = 3u * sizeof(int);
        cur_vis_emb_buf_  = (vcnt > 0) ? buf_vis_embeds_ : nil;
        cur_vis_emb_off_  = 0;
        cur_vis_rows_buf_ = (vcnt > 0) ? buf_vis_rows_ : nil;
        cur_vis_rows_off_ = 0;
        cur_vis_count_    = vcnt;
        cur_chunk_end_rope_delta_ = (offset + m < n_tokens)
            ? (all_pos3d[static_cast<size_t>(offset + m) * 3 + 0] - (pos_ + m))
            : (cur_rope - (pos_ + m));

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, 0.0f, false, df_src, df_n);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                cur_mrope_buf_ = nil;
                cur_vis_count_ = 0;
                throw std::runtime_error(std::string("Metal multimodal command buffer error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        cur_mrope_buf_ = nil;
        cur_vis_count_ = 0;
        pos_ += m;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_n > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        offset += m;
        rope_delta_ = cur_chunk_end_rope_delta_;
    }

    // Decode steps after this use the RoPE position pos + rope_delta_.
    if (!prefill_cancelled_) {
        rope_delta_ = cur_rope - pos_;
        for (size_t k = 0; k < images.size(); ++k) {
            active_image_hashes_.push_back(hash_single_image(images[k]));
        }
    } else {
        size_t done_imgs = 0;
        while (done_imgs < img_end_off.size() && img_end_off[done_imgs] <= offset) ++done_imgs;
        active_img_sig_ = compute_img_sig(done_imgs);
        for (size_t k = 0; k < done_imgs; ++k) {
            active_image_hashes_.push_back(hash_single_image(images[k]));
        }
        kv_pool_.truncate_seq(active_kv_pages_, pos_);
        if (dflash_loaded_ && offset > 0 && df_cap_from > orig_pos) {
            df_ring_valid_from_ = std::max(df_ring_valid_from_, std::min(pos_, df_cap_from));
        }
    }

    if (offset > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, orig_pos, tokens, offset, rope_delta_, active_img_sig_);
    }
    sync_page_table_gpu();
    if (offset > 0) push_history_tokens_batch(tokens, static_cast<size_t>(offset), false);
    if (offset >= 2) {
        // A prefill starts a turn: reset the suffix cursor and the per-turn calibration.
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
        wide_last_acc_ = 0;
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
        turn_boundary_pending_ = true;
    }
    if (offset > 0) {
        mtp_seeded_ = false;
        mtp_pos_ = pos_ - 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = offset;
    }
    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int Qwen38Model::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    forward(&token, 1, &next_tok, stats);
    return next_tok;
}


} // namespace mi
