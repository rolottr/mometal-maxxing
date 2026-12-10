#include "qwen4_impl.hpp"
#include "engine_rt.hpp"

namespace mi {

void Qwen4Model::Impl::encode_df_capture(id<MTLComputeCommandEncoder> enc, id src_f16, uint32_t src_row_off,
                                         uint32_t dst_row_off, uint32_t n_rows, uint32_t slot_idx) const {
    if (n_rows == 0u) return;
    const DFlashConfig& c = df.engine->config();
    const q4m::DFlashCaptureParams cp{n_rows, dims.D, static_cast<uint32_t>(c.target_layer_ids.size()),
                                      slot_idx, src_row_off, dst_row_off};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.capture_f16];
    bind_buffers(enc, {src_f16, df.buf_capture});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(dims.D >> 2, n_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen4Model::Impl::encode_df_linear(id<MTLComputeCommandEncoder> enc, const DFlashQ4Weight& w, const __strong id* pso_set,
                                        id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M) const {
    if (M == 0u) return;
    const uint32_t N = w.out_dim, K = w.in_dim;
    auto dispatch = [&](int role, uint32_t m, size_t xo, size_t yo, MTLSize grid, MTLSize tg) {
        const q4m::QmmParams p{m, N, K, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_set[role]];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, xo}, {y_buf, yo}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    };
    if (M == 1u) {
        dispatch(mi::LIN1_ST, 1u, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 8u), 1, 1), MTLSizeMake(32, 4, 1));
        return;
    }
    if (M <= 8u) {
        if ((M == 2u || M == 3u) && (K & 63u) == 0u && (x_off & 15u) == 0u)
            dispatch(M == 2u ? mi::LIN2_ST : mi::LIN3_ST, M, x_off, y_off,
                     MTLSizeMake(q4m::ceil_div(N, 16u), 1, 1), MTLSizeMake(128, 1, 1));
        else
            dispatch(mi::LIN8_ST, M, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        return;
    }
    auto block = [&](uint32_t m, size_t xo, size_t yo) {
        if (m <= 8u)
            dispatch(mi::LIN8_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        else if (m <= 16u || (m >= 25u && m <= 32u))
            dispatch(mi::LIN16_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 32u), q4m::ceil_div(m, 16u), 1), MTLSizeMake(256, 1, 1));
        else
            dispatch(mi::LIN24_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 16u), q4m::ceil_div(m, 24u), 1), MTLSizeMake(256, 1, 1));
    };
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {
        const uint32_t main_m = M & ~63u;
        dispatch(mi::LINT_ST, main_m, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 64u), main_m / 64u, 1), MTLSizeMake(128, 1, 1));
        block(M - main_m, x_off + size_t(main_m) * K * 2u, y_off + size_t(main_m) * N * 4u);
        return;
    }
    if (M <= 48u) { block(M, x_off, y_off); return; }
    dispatch(mi::LINT_ST, M, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 64u), q4m::ceil_div(M, 64u), 1), MTLSizeMake(128, 1, 1));
}

void Qwen4Model::Impl::encode_df_context_commit(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off,
                                                uint32_t n_rows, uint32_t pos_start, id src_cap_buf) const {
    if (n_rows == 0u) return;
    id cap_src = (src_cap_buf != nil) ? src_cap_buf : df.buf_capture;
    const DFlashConfig& c = df.engine->config();
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const uint32_t n_tgt = static_cast<uint32_t>(c.target_layer_ids.size());
    const DFlashQ4Weight& fc_w = df.engine->fc();
    const TensorView& hnorm = df.engine->hidden_norm();

    uint32_t done = 0u;
    while (done < n_rows) {
        const uint32_t sub = std::min(n_rows - done, Df::kCtxChunk);
        const size_t cap_off = size_t(cap_row_off + done) * n_tgt * H * sizeof(uint16_t);
        if (sub <= 8u && fc_w.in_dim >= 6144u) {
            const uint32_t sk = (sub == 1u) ? 2u : df.fc_sk;
            const q4m::QmmSkParams sp{sub, fc_w.out_dim, fc_w.in_dim, 0u, sk};
            if (sub == 1u) {
                if (fc_w.tile.valid() && df.pso_fc_t288_p1 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc_t288_p1];
                    bind_buffers(enc, {fc_w.tile, {cap_src, cap_off}, df.buf_sk_part});
                    [enc dispatchThreadgroups:MTLSizeMake(fc_w.out_dim / 32u, 1, 2u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc[mi::LIN1_P]];
                    bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {cap_src, cap_off}, df.buf_sk_part});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(fc_w.out_dim, 8u), 1, sk) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
            } else if (fc_w.tile.valid() && df.pso_fc_t288_p != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc_t288_p];
                bind_buffers(enc, {fc_w.tile, {cap_src, cap_off}, df.buf_sk_part});
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(fc_w.out_dim / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc[sk == 8u ? mi::LIN8_P8 : mi::LIN8_P]];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {cap_src, cap_off}, df.buf_sk_part});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(fc_w.out_dim, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            q4m::barrier(enc);
            const q4m::DFlashSkNormParams snp{sub, H, sk, c.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sk == 2u ? df.pso.sk_rmsnorm_2 : df.pso.sk_rmsnorm_fc)];
            bind_buffers(enc, {df.buf_sk_part, hnorm, df.buf_x});
            [enc setBytes:&snp length:sizeof(snp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        } else {
            encode_df_linear(enc, fc_w, df.pso_fc, cap_src, cap_off, df.buf_q, 0, sub);
            q4m::barrier(enc);
            const q4m::DFlashNormParams np{sub, H, c.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.rmsnorm];
            bind_buffers(enc, {df.buf_q, hnorm, df.buf_x});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        }

        const q4m::DFlashKvWriteParams kp{sub, Hkv, Dh, pos_start + done, win, c.rope_theta, c.rms_eps, 0};
        const size_t kv_slice = size_t(sub) * Hkv * Dh * sizeof(float);
        if (sub <= 8u) {
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                df.engine->encode_qkv_fused(enc, df.pso.kv_fused, nullptr, dl.k_proj, dl.v_proj,
                                            df.buf_x, 0, nil, 0, df.buf_k, off, df.buf_v, off, sub, /*trailing_barrier=*/false);
            }
            q4m::barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.kv_write];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                bind_buffers(enc, {{df.buf_k, off}, {df.buf_v, off}, dl.k_norm,
                                   df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            q4m::barrier(enc);
        } else {
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                encode_df_linear(enc, dl.k_proj, df.pso_kv, df.buf_x, 0, df.buf_k, off, sub);
                encode_df_linear(enc, dl.v_proj, df.pso_kv, df.buf_x, 0, df.buf_v, off, sub);
            }
            q4m::barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.kv_write];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                bind_buffers(enc, {{df.buf_k, off}, {df.buf_v, off}, dl.k_norm,
                                   df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            q4m::barrier(enc);
        }
        done += sub;
    }
}

void Qwen4Model::Impl::encode_df_context_commit_path(id<MTLComputeCommandEncoder> enc, const q4m::VerifyCommitPath& path,
                                                     uint32_t pos_start) const {
    if (path.keep == 0u) return;
    if (path.is_linear) {
        encode_df_context_commit(enc, 0u, path.keep, pos_start, df.buf_capture);
        return;
    }
    const DFlashConfig& c = df.engine->config();
    const uint32_t row_elems = static_cast<uint32_t>(c.target_layer_ids.size()) * static_cast<uint32_t>(c.hidden_size);
    struct {
        uint32_t keep, row_elems, pad0, pad1;
        uint32_t path[32];
    } gp{};
    gp.keep = path.keep;
    gp.row_elems = row_elems;
    for (uint32_t i = 0u; i < path.keep && i < 32u; ++i) gp.path[i] = path.path[i];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.gather_capture];
    bind_buffers(enc, {df.buf_capture, df.buf_capture_path});
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(row_elems >> 2u, path.keep, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    encode_df_context_commit(enc, 0u, path.keep, pos_start, df.buf_capture_path);
}

void Qwen4Model::Impl::flush_df_pending_commit() {
    if (!df.on || df.pending_commit <= 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (df.pending_path.keep > 0u && !df.pending_path.is_linear) {
            encode_df_context_commit_path(enc, df.pending_path, static_cast<uint32_t>(df.pending_pos));
        } else {
            encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 DFlash context flush");
    }
    df.kv_len = df.pending_pos + df.pending_commit;
    df.pending_commit = 0;
    df.pending_path = {};
}

void Qwen4Model::Impl::encode_df_draft_step(id<MTLComputeCommandEncoder> enc, int start_pos, int anchor_token, Sampler* sampler,
                                            bool commit_pending) {
    const DFlashConfig& c = df.engine->config();
    const uint32_t B = static_cast<uint32_t>(c.block_size);
    const uint32_t P = B - 1u;
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t I_df = static_cast<uint32_t>(c.intermediate_size);
    const uint32_t Hq = static_cast<uint32_t>(c.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const float eps = c.rms_eps;

    // 0. Commit deferred captured context rows from the previous round into DFlash's KV ring.
    if (commit_pending && df.pending_commit > 0) {
        if (df.pending_path.keep > 0u && !df.pending_path.is_linear) {
            encode_df_context_commit_path(enc, df.pending_path, static_cast<uint32_t>(df.pending_pos));
        } else {
            encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        }
        df.kv_len = df.pending_pos + df.pending_commit;
        df.pending_commit = 0;
        df.pending_path = {};
    }

    const int valid_ctx = std::max(0, df.kv_len - df.ring_valid_from);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, c.sliding_window));
    const uint32_t gqa = Hq / std::max(1u, Hkv);
    const uint32_t n_qtiles = q4m::ceil_div(B * gqa, 32u);
    const uint32_t base_tgs = std::max(1u, n_qtiles * Hkv);
    const uint32_t total_v_tiles = std::max(1u, (eff_ctx + B + 31u) / 32u);
    const uint32_t max_spl = std::min(Df::kMaxSplitSlots / std::max(1u, B * Hq), total_v_tiles);
    const uint32_t target_tgs = static_cast<uint32_t>(std::max(1, ctx.estimated_gpu_cores())) * 2u;
    const uint32_t num_splits = (total_v_tiles <= 2u)
        ? 1u
        : std::clamp(q4m::ceil_div(target_tgs, base_tgs), 1u, std::min(max_spl, 32u));

    const q4m::DFlashNormParams np_b{B, H, eps};
    const q4m::DFlashQkvPrepParams qkvp{B, Hq, Hkv, Dh, static_cast<uint32_t>(start_pos), c.rope_theta, eps, 0};
    q4m::UnifiedAttnParams up{};
    up.Q_batch = B;
    up.kv_len = static_cast<uint32_t>(df.kv_len);
    up.q_start_pos = static_cast<uint32_t>(start_pos);
    up.num_splits = num_splits;
    up.scale_log2 = (1.0f / std::sqrt(static_cast<float>(Dh))) * 1.4426950408889634f;
    up.window_size = win;
    up.sink_tokens = static_cast<uint32_t>(std::max(0, df.ring_valid_from));
    up.ring_capacity = win;
    up.mask_mode = 2u;
    up.mask_base_pos = static_cast<uint32_t>(start_pos);
    up.min_q_pos = static_cast<uint32_t>(start_pos);
    up.max_q_pos = static_cast<uint32_t>(start_pos) + B - 1u;
    up.num_q_heads = Hq;
    up.num_kv_heads = Hkv;
    up.head_dim = Dh;
    up.flags = q4m::UATTN_FLAG_OUT_F16 | q4m::UATTN_FLAG_Q_HALF_H8;

    // 1. Layer-0 input layernorm (buf_h already populated on CPU by embed.gather_f32).
    if (c.num_layers > 0) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.rmsnorm];
        bind_buffers(enc, {df.buf_h, df.engine->layer(0).input_layernorm, df.buf_x});
        [enc setBytes:&np_b length:sizeof(np_b) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4m::barrier(enc);
    }

    // 2. Five DFlash 2 layers (causal GQA + dynamic causal conv + SwiGLU MLP).
    for (int l = 0; l < c.num_layers; ++l) {
        const DFlashLayerWeights& dl = df.engine->layer(l);
        df.engine->encode_kernel_proj_conv_prep(enc, df.pso.kp_conv, dl.attn_kernel_proj, dl.attn_base_kernel,
                                                df.buf_x, 0, df.buf_dyn, 0, df.buf_x2, 0, B);
        df.engine->encode_qkv_fused(enc, df.pso.qkv_fused, &dl.q_proj, dl.k_proj, dl.v_proj,
                                    df.buf_x2, 0, df.buf_q, 0, df.buf_k, 0, df.buf_v, 0, B);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.qkv_prep];
        bind_buffers(enc, {df.buf_q, df.buf_k, df.buf_v, dl.q_norm, dl.k_norm, df.buf_q_h, df.buf_kn, df.buf_vn});
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        q4m::barrier(enc);

        const uint32_t n_qtiles = q4m::ceil_div(B * gqa, 32u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.attn_p1];
        bind_buffers(enc, {df.buf_q_h, df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)],
                           df.buf_dummy, df.buf_dummy, df.buf_dummy,
                           num_splits == 1u ? df.buf_attn_out : df.buf_split_o,
                           num_splits == 1u ? df.buf_dummy : df.buf_split_lse});
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        bind_buffers(enc, {df.buf_dummy, df.buf_dummy, df.buf_dummy, df.buf_kn, df.buf_vn}, 9);
        [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4m::barrier(enc);
        if (num_splits > 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.attn_p2];
            bind_buffers(enc, {df.buf_split_o, df.buf_split_lse, df.buf_dummy, df.buf_attn_out});
            [enc setBytes:&up length:sizeof(up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4m::barrier(enc);
        }

        df.engine->encode_o_proj_conv_fin_norm(
            enc, df.pso.oproj_conv, df.pso.rms_apply, dl.o_proj, dl.attn_base_kernel,
            dl.post_attention_layernorm, df.buf_attn_out, 0, df.buf_dyn, 0, df.buf_h, 0,
            df.buf_o, 0, df.buf_x, 0, B, 0u);
        df.engine->encode_kernel_proj_conv_prep(enc, df.pso.kp_conv, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                                                df.buf_x, 0, df.buf_dyn, 0, df.buf_x2, 0, B);

        const q4m::QmmParams swp{B, I_df, H, 0u};
        if (dl.gate_proj.tile.valid() && df.pso_sw8_t576 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_sw8_t576];
            bind_buffers(enc, {dl.gate_proj.tile, df.buf_x2, df.buf_mlp_mid});
            [enc setBytes:&swp length:sizeof(swp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(I_df / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_sw8];
            bind_buffers(enc, {dl.gate_proj.w, dl.gate_proj.s, dl.gate_proj.b,
                               dl.up_proj.w, dl.up_proj.s, dl.up_proj.b, df.buf_x2, df.buf_mlp_mid});
            [enc setBytes:&swp length:sizeof(swp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(I_df, 16u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        q4m::barrier(enc);

        const bool is_last = (l + 1 == c.num_layers);
        const TensorView& next_norm_w = is_last ? df.engine->norm() : df.engine->layer(l + 1).input_layernorm;
        const uint32_t sk = df.down_sk;
        const q4m::QmmSkParams sp{B, H, I_df, 0u, sk};
        if (dl.down_proj.tile.valid() && df.pso_dn_t288_p != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_dn_t288_p];
            bind_buffers(enc, {dl.down_proj.tile, df.buf_mlp_mid, df.buf_sk_part});
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(H / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_dn[sk == 8u ? mi::LIN8_P8 : mi::LIN8_P]];
            bind_buffers(enc, {dl.down_proj.w, dl.down_proj.s, dl.down_proj.b, df.buf_mlp_mid, df.buf_sk_part});
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(H, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        q4m::barrier(enc);
        if (H <= 2048u && sk <= 2u) {
            const q4m::DFlashSkConvNormParams scnp{B, H, static_cast<uint32_t>(c.conv_group_size), 1u, is_last ? 1u : 0u, sk, eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.sk_conv_fin_norm];
            bind_buffers(enc, {df.buf_sk_part, df.buf_dyn, dl.mlp_base_kernel, df.buf_h, next_norm_w, df.buf_x});
            [enc setBytes:&scnp length:sizeof(scnp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        } else {
            df.engine->encode_sk_reduce_conv_fin_norm(
                enc, df.pso.sk_conv_add, df.pso.rms_apply, dl.mlp_base_kernel, next_norm_w,
                df.buf_sk_part, 0, df.buf_dyn, 0, df.buf_h, 0, df.buf_o, 0, df.buf_x, 0, B, sk, is_last ? 1u : 0u);
        }
    }

    // 3. Selector hidden projection + BitScreen (or Q4 MMA) lm_head top-K + GPU candidate selector.
    {
        const TensorView& hp = df.engine->selector_hidden_proj();
        const q4m::DFlashHiddenProjParams hpp{P, static_cast<uint32_t>(c.selector_rank), H};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.hidden_proj];
        bind_buffers(enc, {df.buf_x, hp, df.buf_sel_h});
        [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(hpp.R, 4u), q4m::ceil_div(P, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    const q4m::Q4W& dh = df.lm_head.w.valid() ? df.lm_head : lm_head;
    const bool small_v = df.use_small();
    const bool run_bs = df.bs && df.bs_head.ready() && (df.bs_mode == 2 || !small_v);
    if (run_bs) {
        const bool small_bs = (df.bs_mode == 2) && df.use_bs_small();
        df.bs_head.encode_topk(enc, df.buf_x,
                               dh.w.buffer, dh.w.offset,
                               dh.s.buffer, dh.s.offset,
                               dh.b.buffer, dh.b.offset,
                               P, small_bs, small_bs ? df.bs_extra_small : df.bs_extra,
                               df.sel_top_k, df.buf_topk_out);
    } else {
        DFlashGpuLmHeadArgs lha{};
        lha.x_f16_buf       = df.buf_x;
        lha.logits_buf      = mtp.vlogits;
        lha.row_map_buf     = small_v ? df.buf_row_map : nil;
        lha.part_cands_buf  = df.buf_topk_part;
        lha.out_cands_buf   = df.buf_topk_out;
        lha.num_rows        = P;
        lha.v_eff           = small_v ? df.small_rows : static_cast<uint32_t>(info.vocab_size);
        lha.max_part_chunks = std::max<uint32_t>(256u, q4m::ceil_div(static_cast<uint32_t>(info.vocab_size), 2048u));
        lha.top_k           = df.sel_top_k;
        df.engine->encode_lmhead_topk_fast(enc, df.pso.lmh_q4, df.pso.topk_p1_idx,
                                           df.pso.topk_p2, dh.w, dh.s, dh.b, lha);
    }
    if (df.engine->has_gpu_codebooks() && df.pso.cand_select != nil) {
        DFlashGpuSelectArgs sa{};
        sa.topk_cands_buf      = df.buf_topk_out;
        sa.sel_h_f16_buf       = df.buf_sel_h;
        sa.out_token_ids_buf   = df.buf_draft_ids;
        sa.out_draft_dists_buf = df.buf_draft_dists;
        sa.anchor_token        = anchor_token;
        sa.write_anchor_at_0   = true;
        sa.cand_k              = df.sel_top_k;
        if (sampler != nullptr) {
            const SamplerConfig& sc = sampler->config();
            sa.sampled          = !sampler->is_greedy();
            sa.temperature      = sc.temperature;
            sa.top_k            = sc.top_k;
            sa.top_p            = sc.top_p;
            sa.repeat_penalty   = sc.repeat_penalty;
            sa.presence_penalty = sc.presence_penalty;
            sa.seed             = sampler->next_seed();
            // Keep in-block & anchor presence_penalty in DFlash cand_select; only pass the full
            // historical seen_bitset when repeat_penalty != 1.0 (passing historical seen_bitset with
            // presence_penalty over-penalizes BitScreen's pre-penalty top-16 candidates on code/bench;
            // target verify still applies exact full presence_penalty losslessly).
            const bool need_hist_mask = (sc.repeat_penalty != 1.0f);
            if (need_hist_mask && compactor.ready()) {
                compactor.sync_seen(sampler);
                sa.seen_mask_buf = compactor.seen_bitset_buffer();
                sa.seen_mask_len = static_cast<uint32_t>(info.vocab_size);
            }
        }
        df.engine->encode_candidate_select(enc, df.pso.cand_select, sa, /*trailing_barrier=*/false);
    }
}



void Qwen4Model::Impl::encode_attn_commit(id<MTLComputeCommandEncoder> enc) {
    Mtp& T = mtp;
    if (!T.attn_commit) return;
    for (const ExecStep& st : exec_steps) {
        const Layer& L = layers[st.layer_idx];
        if (!L.attn) continue;
        const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
        if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
        if (!T.commit_path.is_linear) {
            br.encode_kv_compact_path(enc, kc, T.attn_commit_base_pos, T.commit_path, buf_kv_pt);
        }
        br.encode_qsa_commit_path(enc, L.at, kc, T.attn_commit_base_pos, T.commit_path, buf_kv_pt);
    }
    T.attn_commit = false;
}

void Qwen4Model::Impl::encode_commit(id<MTLComputeCommandEncoder> enc) {
    Mtp& T = mtp;
    if (T.attn_commit) {
        encode_attn_commit(enc);
        q4m::barrier(enc);
    }
    if (!T.commit) return;
    for (const ExecStep& st : exec_steps) {
        const Layer& L = layers[st.layer_idx];
        if (!L.attn) {
            if (T.commit_path.keep > 0u && !T.commit_path.is_linear) {
                br.encode_gdn_commit_path(enc, gdn[static_cast<size_t>(st.state)], T.gv[static_cast<size_t>(st.state)], T.commit_path);
            } else {
                br.encode_gdn_commit(enc, L.gdn, gdn[static_cast<size_t>(st.state)], T.gv[static_cast<size_t>(st.state)], T.keep, T.vM);
            }
        }
    }
    for (auto& p : ples) p->encode_keep(enc);
    T.commit = false;
}

// The MTP layer on `rows` rows: hidden states hin rows [0, rows), token embeddings e rows [e_row0, e_row0 + rows), RoPE
// positions pos0.. (its KV cache rows); output streams in mtp.h rows [0, rows).
void Qwen4Model::Impl::encode_mtp_layer(id<MTLComputeCommandEncoder> enc, uint32_t rows, uint32_t pos0, size_t e_row0) {
    Mtp& T = mtp;
    const uint32_t D = dims.D, HC = dims.HC;
    struct RowNormRtHost { uint32_t M, D; float eps; };
    const RowNormRtHost pe{rows, D, dims.eps}, ph{rows, HC * D, dims.eps};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.rms_e];
    bind_buffers(enc, {{T.e, e_row0 * D * 4u}, T.w_e, T.ne});
    [enc setBytes:&pe length:sizeof(pe) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.rms_h];
    bind_buffers(enc, {T.hin, T.w_h, T.nh});
    [enc setBytes:&ph length:sizeof(ph) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    br.encode_linear(enc, T.fc_e, T.ne, 0, T.fe, 0, rows);
    br.encode_linear(enc, T.fc_h, T.nh, 0, T.fh, 0, rows * HC);
    q4m::barrier(enc);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.fuse];
    bind_buffers(enc, {T.fe, T.fh, T.h});
    [enc setBytes:&rows length:sizeof(rows) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(size_t(rows) * HC * D / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    hc.encode_mix(enc, T.attn_hc, T.h, x, inject, rows);
    q4m::barrier(enc);
    const bool fuse_inj = (rows <= 3u);
    if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, T.kv, mtp_pool.num_slabs(), true);
    br.encode_attn(enc, T.at, T.kv, x, y, rows, pos0, fuse_inj ? T.h : nil, fuse_inj ? inject : nil, buf_mtp_pt);
    q4m::barrier(enc);
    if (fuse_inj) hc.encode_mix(enc, T.mlp_hc, T.h, x, inject, rows);
    else          hc.encode_inject_mix(enc, T.mlp_hc, T.h, y, x, inject, rows);
    q4m::barrier(enc);
    q4m::Moe& mtp_moe = T.moe_exec ? *T.moe_exec : moe;
    if (rows > q4m::Branches::kDecodeRows || !mtp_moe.encode_inject(enc, T.moe, x, y, T.h, inject, rows)) {
        mtp_moe.encode(enc, T.moe, x, y, rows);
        q4m::barrier(enc);
        hc.encode_inject(enc, T.h, y, inject, rows);
    }
}

// e rows [e_row0, e_row0 + rows) = the embeddings of the token ids in `ids` (uint, on the GPU).
void Qwen4Model::Impl::encode_embed_gpu(id<MTLComputeCommandEncoder> enc, id ids, uint32_t rows, size_t e_row0) {
    Mtp& T = mtp;
    const uint32_t KW = dims.D / 8u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_embed];
    bind_buffers(enc, {T.emb.w, T.emb.s, T.emb.b, ids, {T.e, e_row0 * dims.D * 4u}});
    [enc dispatchThreads:MTLSizeMake(KW, rows, 1) threadsPerThreadgroup:MTLSizeMake(KW, 1, 1)];
}

void Qwen4Model::Impl::encode_draft_head(id<MTLComputeCommandEncoder> enc) {
    Mtp& T = mtp;
    hc.encode_final(enc, T.final_hc, T.hlast, x, 1u);
    q4m::barrier(enc);
    if (!T.bs || !T.bs_head.ready()) {
        br.encode_head_argmax(enc, lm_head, x, 0, T.logits, T.argmax, 0, 0, /*skip_logits=*/true);
        return;
    }
    const bool small = T.use_small();
    T.bs_head.encode_argmax(enc, x,
                            lm_head.w.buffer, lm_head.w.offset,
                            lm_head.s.buffer, lm_head.s.offset,
                            lm_head.b.buffer, lm_head.b.offset,
                            1u, small, small ? T.bs_extra_small : T.bs_extra, T.argmax);
}

// Recorded behind a main-model call of M rows (tokens) at pos_before: the MTP layer on the pending row (if its next
// token is not the one it ran with: tokens[0]) and on the call's rows, row j with next token tokens[j + 1]; the last
// row's next token is the call's argmax on the GPU when the call ends in one (last), every row's own argmax for a
// verify. Then the draft head on the row of the last emitted token (a verify: row n, found on the GPU) and its
// main-model streams to hpend. Without an argmax (an inner prefill chunk) the last row stays pending.
void Qwen4Model::Impl::encode_mtp_sync(id<MTLComputeCommandEncoder> enc, const int* tokens, uint32_t M, uint32_t pos_before,
                                       bool last, bool verify, id hm) {
    Mtp& T = mtp;
    const uint32_t D = dims.D, row = dims.HC * dims.D, R = dims.max_rows;
    float* ef = static_cast<float*>([(id<MTLBuffer>)T.e contents]);
    const bool pend_row = !verify && (T.pend == 1 || (T.pend == 2 && tokens[0] != T.guess));
    const bool gpu_last = verify || last;
    const uint32_t np = pend_row ? 1u : 0u, nc = gpu_last ? M : M - 1u;   // pending rows, call rows run now
    // CPU-known next tokens: the pending row's (tokens[0]), then call rows j < M - 1 outside a verify (tokens[j + 1]).
    std::vector<int> known;
    if (pend_row) known.push_back(tokens[0]);
    if (!verify) known.insert(known.end(), tokens + 1, tokens + M);
    // e rows: [pending][call rows]; the pending row alone first when both do not fit in R rows.
    const bool split = np + nc > R;
    if (pend_row) {
        br.encode_copy_f32(enc, T.hpend, 0, T.hin, 0, row);
        if (split) {
            embed.gather_f32(known.data(), 1, ef);
            q4m::barrier(enc);
            encode_mtp_layer(enc, 1u, pos_before - 1u, 0);
            q4m::barrier(enc);
        }
    }
    const uint32_t r0 = split ? 0u : np;          // hin / e row of call row 0
    const size_t e0 = split ? size_t(R) : 0u;     // e row of hin row 0 in the call's pass
    if (nc > 0) br.encode_copy_f32(enc, hm, 0, T.hin, size_t(r0) * row * 4u, nc * row);
    const size_t n_known = split ? known.size() - 1u : known.size();
    if (n_known > 0) embed.gather_f32(known.data() + (split ? 1 : 0), static_cast<int>(n_known), ef + e0 * D);
    if (verify) encode_embed_gpu(enc, T.vargmax, M, e0);
    else if (last) encode_embed_gpu(enc, argmax, 1u, e0 + r0 + M - 1u);
    const uint32_t rows = r0 + nc;
    if (rows > 0) {
        q4m::barrier(enc);
        encode_mtp_layer(enc, rows, pos_before - r0, e0);
    }
    q4m::barrier(enc);
    if (verify) {   // row n: n = the leading drafts equal to the verify's argmax rows
        const uint32_t k = M - 1u;
        id<MTLComputePipelineState> pick_pso = (id<MTLComputePipelineState>)T.p_pick;
        const NSUInteger pick_tg = std::max<NSUInteger>(32u, std::min<NSUInteger>(1024u, [pick_pso maxTotalThreadsPerThreadgroup]) & ~NSUInteger(31u));
        [enc setComputePipelineState:pick_pso];
        bind_buffers(enc, {T.dtok, T.vargmax, T.h, hm, T.hlast, T.hpend, T.nacc});
        [enc setBytes:&k length:sizeof(k) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(pick_tg, 1, 1)];
    } else {
        if (gpu_last) br.encode_copy_f32(enc, T.h, size_t(rows - 1u) * row * 4u, T.hlast, 0, row);
        br.encode_copy_f32(enc, hm, size_t(M - 1u) * row * 4u, T.hpend, 0, row);
    }
    if (gpu_last) {
        q4m::barrier(enc);
        encode_draft_head(enc);
    }
    T.pend = gpu_last ? 2 : 1;
}

// One draft step in its own command buffer: the MTP layer on one row at pos0 with `token`, whose hidden state is hpend
// (the main model's, the pending row) or hlast (the previous draft step's output streams); its streams to hlast, then
// the draft head (mtp.argmax). Returns GPU ms.
double Qwen4Model::Impl::run_mtp_step(uint32_t pos0, int token, bool from_pend, bool wait) {
    Mtp& T = mtp;
    const uint32_t row = dims.HC * dims.D;
    embed.gather_f32(&token, 1, static_cast<float*>([(id<MTLBuffer>)T.e contents]));
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_unretained_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    br.encode_copy_f32(enc, from_pend ? T.hpend : T.hlast, 0, T.hin, 0, row);
    q4m::barrier(enc);
    encode_mtp_layer(enc, 1u, pos0, 0);
    q4m::barrier(enc);
    br.encode_copy_f32(enc, T.h, 0, T.hlast, 0, row);
    q4m::barrier(enc);
    encode_draft_head(enc);
    [enc endEncoding];
    [cb commit];
    if (!wait) {
        T.chain_cb = cb;
        return 0.0;
    }
    mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
    MetalContext::check_command_buffer(cb, "qwen4 MTP draft");
    return q4m::cb_gpu_ms(cb);
}

double Qwen4Model::Impl::wait_mtp_step() {
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)mtp.chain_cb;
    mtp.chain_cb = nil;
    if (cb == nil) return 0.0;
    mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
    MetalContext::check_command_buffer(cb, "qwen4 MTP draft");
    return q4m::cb_gpu_ms(cb);
}

// After a sampled verify call at pos (before its advance): the MTP layer again on verify rows [h_row0, h_row0 + rows)
// (main-model streams h, still the verify's), row j with its real next token next_tokens[j - h_row0], at RoPE positions
// pos + h_row0..; it rewrites their MTP KV rows. The last row's streams to hpend and its MTP streams to hlast, then the
// draft head (mtp.argmax). Before the verify's commit is recorded. Returns GPU ms.
double Qwen4Model::Impl::run_mtp_rows(uint32_t h_row0, uint32_t rows, const int* next_tokens) {
    Mtp& T = mtp;
    const uint32_t row = dims.HC * dims.D;
    embed.gather_f32(next_tokens, static_cast<int>(rows), static_cast<float*>([(id<MTLBuffer>)T.e contents]));
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    br.encode_copy_f32(enc, h, size_t(h_row0) * row * 4u, T.hin, 0, rows * row);
    q4m::barrier(enc);
    encode_mtp_layer(enc, rows, static_cast<uint32_t>(pos) + h_row0, 0);
    q4m::barrier(enc);
    br.encode_copy_f32(enc, T.h, size_t(rows - 1u) * row * 4u, T.hlast, 0, row);
    br.encode_copy_f32(enc, h, size_t(h_row0 + rows - 1u) * row * 4u, T.hpend, 0, row);
    q4m::barrier(enc);
    encode_draft_head(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    MetalContext::check_command_buffer(cb, "qwen4 MTP rows");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

// After the last command buffer of a call: the next round's first draft (a verify's guess is its row n's argmax: the
// caller sets it).
void Qwen4Model::Impl::mtp_after(bool last, bool verify) {
    if (!mtp.on || !(last || verify)) return;
    mtp.d1 = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)mtp.argmax contents]));
    mtp.c1 = draft_conf();
    if (!verify) mtp.guess = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)argmax contents]));
}

// Appends this chunk's rows to the dump files of the current forward call (number dump.seq, from 0):
//   <dir>/f<seq>_tokens.i32   int32 [n]          the input token ids
//   <dir>/f<seq>_argmax.i32   int32 [n]          argmax of every position
//   <dir>/f<seq>_logits.f32   float32 [r, V]     logits of the last r = min(n, keep) positions
// and for each layer i selected by MOMETAL_QWEN4_DUMP_LAYERS:


// One round: k draft tokens (the first from the last call's MTP pass when it ran with this anchor, else from one MTP
// step on the pending row; the rest one MTP row each, chained on the previous step's output streams; drafting stops
// early at an unlikely draft, see Mtp::tau), one verify call of the main model on [anchor, drafts] (k + 1 rows, each
// with the bits of a one-token step) that also runs the MTP pass for the next round, acceptance, and the commit of the
// accepted rows recorded at the start of the next command buffer.
void Qwen4Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    const mi::SpecMode rt_mode = static_cast<mi::SpecMode>(mi::engine_rt().spec_mode.load(std::memory_order_relaxed));
    const int rt_max_ver = mi::engine_rt().max_verify_tokens.load(std::memory_order_relaxed);
    if (rt_mode == mi::SpecMode::M1 || rt_max_ver <= 1) {
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }
    if (rt_mode == mi::SpecMode::Mtp) {
        if (impl_->mtp.on) { mtp_round(anchor_token, nullptr, out_tokens, stats); return; }
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }
    if (impl_->df.on) { dflash_round(anchor_token, nullptr, out_tokens, stats); return; }
    mtp_round(anchor_token, nullptr, out_tokens, stats);
}

bool Qwen4Model::supports_mtp_sampled() const { return impl_->mtp.on || impl_->df.on; }

void Qwen4Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    const mi::SpecMode rt_mode = static_cast<mi::SpecMode>(mi::engine_rt().spec_mode.load(std::memory_order_relaxed));
    const int rt_max_ver = mi::engine_rt().max_verify_tokens.load(std::memory_order_relaxed);
    if (rt_mode == mi::SpecMode::M1 || rt_max_ver <= 1) {
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, impl_->info.vocab_size));
        return;
    }
    if (rt_mode == mi::SpecMode::Mtp) {
        if (impl_->mtp.on) { mtp_round(anchor_token, &sampler, out_tokens, stats); return; }
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, impl_->info.vocab_size));
        return;
    }
    if (impl_->df.on) { dflash_round(anchor_token, &sampler, out_tokens, stats); return; }
    mtp_round(anchor_token, &sampler, out_tokens, stats);
}

void Qwen4Model::dflash_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    Impl& I = *impl_;
    Impl::Df& D = I.df;
    const DFlashConfig& c = D.engine->config();
    const int V = I.info.vocab_size;
    auto one_step = [&](StepStats* st) {
        if (sampler == nullptr) {
            out_tokens.push_back(forward_greedy(anchor_token, st));
        } else {
            const float* lg = forward(&anchor_token, 1, nullptr, st);
            out_tokens.push_back(sampler->sample(lg, V));
        }
    };
    if (anchor_token < 0 || anchor_token >= V)
        throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_token) + " outside the vocabulary");

    // Read live runtime knobs once per round (lock-free atomics from mi::engine_rt()).
    const auto& ert = mi::engine_rt();
    const mi::SpecMode rt_mode = static_cast<mi::SpecMode>(ert.spec_mode.load(std::memory_order_relaxed));
    const int rt_max_ver = std::clamp(ert.max_verify_tokens.load(std::memory_order_relaxed), 1, static_cast<int>(q4m::Branches::kVerifyRows));
    const int rt_chain_blocks = std::clamp(ert.df_chain_blocks.load(std::memory_order_relaxed), 1, 2);
    const bool rt_dyn_horizon = ert.dyn_horizon.load(std::memory_order_relaxed) && D.dyn.enabled;

    if (rt_mode == mi::SpecMode::M1 || rt_max_ver <= 1) {
        one_step(stats);
        return;
    }
    if (rt_mode == mi::SpecMode::Mtp) {
        if (I.mtp.on) mtp_round(anchor_token, sampler, out_tokens, stats);
        else one_step(stats);
        return;
    }

    const int B = c.block_size, P = B - 1;
    int spec_cap_k = std::min({static_cast<int>(q4m::Branches::kVerifyRows) - 1, rt_max_ver - 1, I.ctx_limit - I.pos - 1});
    if (I.mtp.max_spec > 0) spec_cap_k = std::min(spec_cap_k, I.mtp.max_spec - 1);
    const int df_max_k = std::min(P, spec_cap_k);
    if (df_max_k <= 0) {
        one_step(stats);
        return;
    }
    const int fused_cap = static_cast<int>(q4m::Branches::kDecodeRows);
    const bool allow_tree = (rt_mode == mi::SpecMode::Auto || rt_mode == mi::SpecMode::Tree16 || rt_mode == mi::SpecMode::Tree24) &&
                            D.engine->has_gpu_codebooks() && (spec_cap_k >= 2);
    const int tree_budget = [&]() -> int {
        if (!allow_tree) return 0;
        const int mode_cap = (rt_mode == mi::SpecMode::Tree16)
            ? 16
            : ((rt_mode == mi::SpecMode::Tree24) ? 24 : std::min(24, fused_cap));
        return std::min(spec_cap_k + 1, mode_cap);
    }();
    const int pld_mode_cap_k = [&]() -> int {
        if (rt_mode == mi::SpecMode::Chain8) return std::min(spec_cap_k, 15);
        if (rt_mode == mi::SpecMode::Tree16) return std::min(spec_cap_k, 15);
        if (rt_mode == mi::SpecMode::Tree24) return std::min(spec_cap_k, 23);
        if (rt_mode == mi::SpecMode::Copy32) return std::min(spec_cap_k, mi::spec::ContextCopyV2Policy::kMaxPldK);
        // Auto stays inside the fused kDecodeRows envelope (16 today, auto-widens to 32 when kDecodeRows==32).
        return std::min({spec_cap_k, mi::spec::ContextCopyV2Policy::kMaxPldK, fused_cap - 1});
    }();

    OnUnwind on_fail([&]() { I.fail_reset(); });
    const int old_pos = I.pos;
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    double ms = 0.0;
    static const bool trace = std::getenv("MOMETAL_QWEN4_MTP_TRACE") != nullptr;
    const auto w0 = std::chrono::steady_clock::now();

    // 1. ContextCopy V2 suffix-cache fast path (widened to M <= 32 in auto / copy32 modes!).
    bool used_pld = false;
    bool from_suffix_stream = false;
    bool was_stream_cont = false;
    if (I.suffix.compact_epoch() != I.suffix_compact_epoch) {
        I.suffix_compact_epoch = I.suffix.compact_epoch();
        if (I.suffix_from_sess) {
            I.suffix_cursor = -1;
            I.suffix_stale_steps = 0;
        }
    }
    const int32_t prev_cursor = I.suffix_cursor;
    const bool prev_from_sess = I.suffix_from_sess;
    const int prev_stale = I.suffix_stale_steps;
    std::vector<int> vt;
    vt.reserve(static_cast<size_t>(spec_cap_k + 1));
    vt.push_back(anchor_token);

    const std::vector<int>& eos = I.info.eos_token_ids;
    auto is_eos = [&](int tok) { return std::find(eos.begin(), eos.end(), tok) != eos.end(); };

    if (I.pld_enabled && pld_mode_cap_k >= 2 && I.token_history.size() >= 2u) {
        const int pld_max_k = pld_mode_cap_k;
        if (D.suffix_stream.pos < D.suffix_stream.len && anchor_token == D.suffix_stream.expect_anchor &&
            (D.suffix_stream.len - D.suffix_stream.pos) >= 2) {
            const int avail = std::min(pld_max_k, D.suffix_stream.len - D.suffix_stream.pos);
            const int take = mi::spec::ContextCopyV2Policy::choose_pld_cap(
                avail, is_greedy, /*was_stream_cont=*/true, I.suffix_streak, /*cur_near=*/true, /*match_len=*/16, D.dyn, pld_max_k);
            for (int j = 0; j < take; ++j) {
                const int tok = D.suffix_stream.buf[D.suffix_stream.pos + j];
                if (tok < 0 || tok >= V) break;
                vt.push_back(tok);
                if (is_eos(tok)) break;
            }
            if (vt.size() >= 3u) {
                used_pld = true;
                from_suffix_stream = true;
                was_stream_cont = true;
            } else {
                vt.resize(1);
                D.suffix_stream.reset();
            }
        } else {
            D.suffix_stream.reset();
            const SuffixResult sr0 = I.suffix.lookup(
                I.token_history, anchor_token, /*mtp_d1=*/-1, SuffixBranch::MAX_CONT,
                I.suffix_cursor, I.suffix_from_sess);
            bool cur_near0 = false;
            if (mi::spec::ContextCopyV2Policy::accept_lookup(
                    sr0, I.suffix_cursor, I.suffix_from_sess, I.suffix_stale_steps, &cur_near0)) {
                const SuffixBranch& top = sr0.b[0];
                D.suffix_stream.load(top.cont, top.cont_len);
                D.suffix_stream.expect_anchor = anchor_token;
                I.suffix_cursor = top.best_pos - 1;
                I.suffix_from_sess = top.from_session;
                I.suffix_stale_steps = 0;
                const int avail = std::min(pld_max_k, D.suffix_stream.len);
                const int take = mi::spec::ContextCopyV2Policy::choose_pld_cap(
                    avail, is_greedy, /*was_stream_cont=*/false, I.suffix_streak, cur_near0, top.match_len, D.dyn, pld_max_k);
                for (int j = 0; j < take; ++j) {
                    const int tok = D.suffix_stream.buf[j];
                    if (tok < 0 || tok >= V) break;
                    vt.push_back(tok);
                    if (is_eos(tok)) break;
                }
                if (vt.size() >= 3u) {
                    used_pld = true;
                    from_suffix_stream = true;
                } else {
                    vt.resize(1);
                    D.suffix_stream.reset();
                    I.suffix_cursor = prev_cursor;
                    I.suffix_from_sess = prev_from_sess;
                    I.suffix_stale_steps = prev_stale;
                }
            }
        }
    } else {
        D.suffix_stream.reset();
    }

    int k_df = 0;
    int k_b2 = 0;
    int k_tail = 0;
    SuffixBranch hybrid_branch{};
    bool use_tree_verify = false;
    mi::spec::SpecTreePlan tree_plan{};
    q4m::VerifyTree vtree{};
    DraftDist b1_dists[8];
    DraftDist b2_dists[8];
    bool have_b1_dists = false;

    auto run_df_step_cb = [&](int step_pos, int step_anchor, bool commit_pending) {
        float* h_dst = static_cast<float*>([(id<MTLBuffer>)D.buf_h contents]);
        I.embed.gather_f32(&step_anchor, 1, h_dst);
        const size_t H_sz = D.mask_embed.size();
        for (int j = 1; j < B; ++j)
            std::memcpy(h_dst + static_cast<size_t>(j) * H_sz, D.mask_embed.data(), H_sz * sizeof(float));
        @autoreleasepool {
            const bool want_mtl4 = mi::engine_rt().metal_runner.load(std::memory_order_relaxed) != static_cast<int>(mi::MetalRunner::Mtl3);
            if (I.mtl4.ready() && want_mtl4) {
                static const bool mtl4_fb = (std::getenv("MOMETAL_MTL4_FEEDBACK") != nullptr &&
                                             std::string(std::getenv("MOMETAL_MTL4_FEEDBACK")) == "1");
                const bool want_gpu = mtl4_fb && (stats != nullptr || trace);
                I.mtl4.begin_frame();
                OnUnwind m4_unwind([&]() { I.mtl4.abort_frame(); });
                id<MTLComputeCommandEncoder> enc = I.mtl4.begin_compute_encoder();
                I.encode_df_draft_step(enc, step_pos, step_anchor, sampler, commit_pending);
                I.mtl4.end_encoder_and_commit(/*record_gpu_time=*/want_gpu);
                ms += I.mtl4.wait_complete(/*low_latency_spin=*/true, /*want_gpu_ms=*/want_gpu);
            } else {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                I.encode_df_draft_step(enc, step_pos, step_anchor, sampler, commit_pending);
                [enc endEncoding];
                [cb commit];
                mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
                MetalContext::check_command_buffer(cb, "qwen4 DFlash draft");
                ms += q4m::cb_gpu_ms(cb);
            }
        }
    };

    if (!used_pld) {
        // 1b. Run Block 1 DFlash 2 draft step + candidate selection.
        run_df_step_cb(old_pos, anchor_token, /*commit_pending=*/true);

        vt.resize(static_cast<size_t>(df_max_k + 1));
        float draft_confs[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        bool have_confs = false;
        if (D.engine->has_gpu_codebooks() && D.pso.cand_select != nil) {
            const int* dids = static_cast<const int*>([(id<MTLBuffer>)D.buf_draft_ids contents]);
            for (int j = 1; j <= df_max_k; ++j) {
                const int tok = dids[j];
                vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
            }
            const DraftDist* dds = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
            for (int j = 0; j < df_max_k && j < 8; ++j) {
                b1_dists[j] = dds[j];
                draft_confs[j] = is_greedy ? dds[j].q_top1 : (0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q);
            }
            have_confs = true;
            have_b1_dists = true;
        } else {
            std::vector<int> cpu_ids(static_cast<size_t>(P), 0);
            const auto* cands = static_cast<const LogitCand*>([(id<MTLBuffer>)D.buf_topk_out contents]);
            const auto* sel_h = static_cast<const uint16_t*>([(id<MTLBuffer>)D.buf_sel_h contents]);
            const uint32_t* seen_ptr = nullptr;
            size_t seen_len = 0;
            float rp = 1.0f, pp = 0.0f;
            if (sampler != nullptr) {
                const SamplerConfig& sc = sampler->config();
                rp = sc.repeat_penalty;
                pp = sc.presence_penalty;
                if (rp != 1.0f && I.compactor.ready()) {
                    I.compactor.sync_seen(sampler);
                    seen_ptr = I.compactor.seen_bitset_words();
                    seen_len = static_cast<size_t>(V);
                }
            }
            if (is_greedy) {
                D.engine->select_greedy(anchor_token, cands, sel_h, cpu_ids.data(), rp, pp, seen_ptr, seen_len,
                                        static_cast<int>(D.sel_top_k));
            } else {
                const SamplerConfig& sc = sampler->config();
                auto* dds = static_cast<DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
                D.engine->select_sampled(anchor_token, cands, sel_h, sc.temperature, sampler->next_seed(), cpu_ids.data(), dds,
                                         sc.top_k, sc.top_p, rp, pp, seen_ptr, seen_len, static_cast<int>(D.sel_top_k));
                for (int j = 0; j < df_max_k && j < 8; ++j) {
                    b1_dists[j] = dds[j];
                    draft_confs[j] = 0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q;
                }
                have_confs = true;
                have_b1_dists = true;
            }
            for (int j = 1; j <= df_max_k; ++j) {
                const int tok = cpu_ids[static_cast<size_t>(j - 1)];
                vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
            }
        }
        std::memcpy(D.last_confs, draft_confs, sizeof(draft_confs));
        D.last_have_confs = have_confs;

        // 1c. Always compute the exact Chain8 linear baseline (+ Hybrid DFlash2 + ContextCopy V2 Tail) first
        // so `--spec-mode auto` never drops below Chain8 or skips Hybrid ContextCopy tails.
        const int lin_k_df = (have_confs && rt_dyn_horizon && df_max_k > 1)
            ? D.dyn.choose_k(df_max_k, draft_confs)
            : df_max_k;
        float s_df_all = 1.0f;
        float exp_df_tok = 1.0f;
        bool lin_has_eos = false;
        for (int j = 0; j < lin_k_df; ++j) {
            if (have_confs) {
                s_df_all *= D.dyn.prob_of_conf(draft_confs[j]);
                exp_df_tok += s_df_all;
            }
            if (is_eos(vt[static_cast<size_t>(j + 1)])) { lin_has_eos = true; break; }
        }
        int lin_k_tail = 0;
        float lin_exp_tok = exp_df_tok;
        if (I.pld_enabled && have_confs && !lin_has_eos && lin_k_df >= 1 &&
            pld_mode_cap_k > lin_k_df && I.token_history.size() >= 2u) {
            const float min_surv = is_greedy
                ? mi::spec::HybridTailPolicy::kMinSurvivalGreedy
                : mi::spec::HybridTailPolicy::kMinSurvivalSampled;
            if (s_df_all >= min_surv) {
                const size_t keep_hist = std::min<size_t>(I.token_history.size(), 32u);
                D.hybrid_q_hist.clear();
                D.hybrid_q_hist.reserve(keep_hist + static_cast<size_t>(lin_k_df));
                D.hybrid_q_hist.insert(D.hybrid_q_hist.end(),
                                       I.token_history.end() - static_cast<ptrdiff_t>(keep_hist),
                                       I.token_history.end());
                for (int j = 0; j < lin_k_df; ++j) D.hybrid_q_hist.push_back(vt[static_cast<size_t>(j)]);
                const SuffixResult sr_tail = I.suffix.lookup(
                    D.hybrid_q_hist, vt[static_cast<size_t>(lin_k_df)], /*mtp_d1=*/-1, SuffixBranch::MAX_CONT,
                    I.suffix_cursor, I.suffix_from_sess);
                bool tail_cur_near = false;
                if (mi::spec::ContextCopyV2Policy::accept_lookup(
                        sr_tail, I.suffix_cursor, I.suffix_from_sess, I.suffix_stale_steps, &tail_cur_near)) {
                    const SuffixBranch& top = sr_tail.b[0];
                    int avail_tail = 0;
                    const int max_scan = std::min(top.cont_len, pld_mode_cap_k - lin_k_df);
                    for (int j = 0; j < max_scan; ++j) {
                        const int tok = top.cont[j];
                        if (tok < 0 || tok >= V) break;
                        ++avail_tail;
                        if (is_eos(tok)) break;
                    }
                    lin_k_tail = mi::spec::HybridTailPolicy::choose_tail_k(
                        lin_k_df, s_df_all, exp_df_tok, avail_tail, pld_mode_cap_k,
                        is_greedy, tail_cur_near, top.match_len, D.dyn);
                    if (lin_k_tail > 0) {
                        hybrid_branch = top;
                        const float p_tail = is_greedy
                            ? ((tail_cur_near || top.match_len >= 6) ? 0.96f : 0.90f)
                            : (tail_cur_near ? 0.92f : 0.85f);
                        float S_tail = s_df_all;
                        for (int kt = 1; kt <= lin_k_tail; ++kt) {
                            S_tail *= p_tail;
                            lin_exp_tok += S_tail;
                        }
                    }
                }
            }
        }
        const float lin_rate = lin_exp_tok / (D.dyn.rho_draft + D.dyn.scale_m32_cap(1 + lin_k_df + lin_k_tail, fused_cap));

        // 1d. Dynamic entropy-guided tree / 2-block chained DFlash 2 planner (strictly Pareto-gated in auto mode).
        bool took_tree_or_b2 = false;
        const bool skip_tree_for_hybrid = (lin_k_tail > 0 && rt_mode == mi::SpecMode::Auto);
        if (allow_tree && have_confs && tree_budget >= 3 && !skip_tree_for_hybrid) {
            // Optional 2-block chained DFlash 2 spine extension (depth 14-15) only when Block 1 full-block
            // survival is high enough for M=9..15 to beat M=8 (>= 0.70 at kDecodeRows=16, >= 0.50 at 32).
            int b2_len = 0;
            float extra_draft_rho = 0.0f;
            float s_b1_all = 1.0f;
            bool b1_has_eos = false;
            for (int j = 0; j < df_max_k; ++j) {
                s_b1_all *= D.dyn.prob_of_conf(draft_confs[j]);
                if (is_eos(vt[static_cast<size_t>(j + 1)])) { b1_has_eos = true; break; }
            }
            const float b2_min_surv = (fused_cap >= 32 || rt_mode == mi::SpecMode::Tree24) ? 0.50f : 0.70f;
            const bool want_b2 = (rt_chain_blocks >= 2 && !b1_has_eos && df_max_k == P && tree_budget >= 12 &&
                                  s_b1_all >= b2_min_surv && (old_pos + P + P) < I.ctx_limit);

            // Snapshot Block 1 selector inputs into reusable buffers before any Block 2 draft overwrites them.
            bool b1_snapshotted = false;
            auto ensure_b1_snapshot = [&]() {
                if (b1_snapshotted) return;
                const size_t k_cnt = static_cast<size_t>(P) * static_cast<size_t>(D.sel_top_k);
                const size_t h_cnt = static_cast<size_t>(P) * static_cast<size_t>(c.selector_rank);
                D.b1_cands_buf.resize(k_cnt);
                D.b1_sel_h_buf.resize(h_cnt);
                std::memcpy(D.b1_cands_buf.data(), [(id<MTLBuffer>)D.buf_topk_out contents], k_cnt * sizeof(LogitCand));
                std::memcpy(D.b1_sel_h_buf.data(), [(id<MTLBuffer>)D.buf_sel_h contents], h_cnt * sizeof(uint16_t));
                b1_snapshotted = true;
            };
            if (want_b2) {
                ensure_b1_snapshot();
                const int b2_anchor = vt[static_cast<size_t>(P)];
                run_df_step_cb(old_pos + P, b2_anchor, /*commit_pending=*/false);
                const DraftDist* dds2 = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
                b2_len = std::min(P, tree_budget - 1 - P);
                for (int j = 0; j < b2_len && j < 8; ++j) b2_dists[j] = dds2[j];
                extra_draft_rho = D.dyn.rho_draft;
            }

            // Optional hybrid ContextCopy branch at root (when distinct from Block 1 top-1).
            SuffixBranch root_copy_branch{};
            const int* copy_ptr = nullptr;
            int copy_len = 0;
            float copy_p = 0.0f;
            if (I.pld_enabled && lin_k_tail == 0 && I.token_history.size() >= 2u) {
                const SuffixResult sr_hyb = I.suffix.lookup(
                    I.token_history, anchor_token, /*mtp_d1=*/-1, SuffixBranch::MAX_CONT,
                    I.suffix_cursor, I.suffix_from_sess);
                if (sr_hyb.n_branches >= 1 && sr_hyb.b[0].match_len >= 3 && sr_hyb.b[0].cont_len >= 2 &&
                    sr_hyb.b[0].cont[0] != vt[1]) {
                    const SuffixBranch& top = sr_hyb.b[0];
                    const bool near_c = mi::spec::ContextCopyV2Policy::is_pos_near(
                        top.best_pos, top.from_session, I.suffix_cursor, I.suffix_from_sess, I.suffix_stale_steps);
                    if (near_c || top.match_len >= 5) {
                        root_copy_branch = top;
                        copy_ptr = root_copy_branch.cont;
                        copy_len = std::min(root_copy_branch.cont_len, std::max(0, tree_budget - 2));
                        copy_p = near_c ? 0.85f : 0.72f;
                    }
                }
            }

            const SamplerConfig sc = (sampler != nullptr) ? sampler->config() : SamplerConfig{};
            const uint32_t* seen_ptr = (sampler != nullptr && sc.repeat_penalty != 1.0f && I.compactor.ready())
                ? I.compactor.seen_bitset_words() : nullptr;
            const size_t seen_len = seen_ptr ? static_cast<size_t>(V) : 0u;

            auto score_off_spine = [&](int pos_idx, int par_tok, DraftDist& out_dd) -> bool {
                if (pos_idx < 0 || pos_idx >= df_max_k) return false;
                ensure_b1_snapshot();
                D.engine->score_position_for_parent(
                    pos_idx, par_tok, D.b1_cands_buf.data(), D.b1_sel_h_buf.data(), out_dd,
                    !is_greedy, sc.temperature, sc.top_k, sc.top_p, sc.repeat_penalty, sc.presence_penalty,
                    &anchor_token, 1, seen_ptr, seen_len, static_cast<int>(D.sel_top_k));
                return out_dd.count > 0u;
            };

            tree_plan = mi::spec::build_entropy_tree(
                anchor_token,
                b1_dists, df_max_k,
                b2_len > 0 ? b2_dists : nullptr, b2_len,
                copy_ptr, copy_len, copy_p,
                tree_budget, is_greedy, D.dyn, rt_dyn_horizon, extra_draft_rho,
                score_off_spine, fused_cap);

            const bool force_explicit_nodyn = (!rt_dyn_horizon && (rt_mode == mi::SpecMode::Tree16 || rt_mode == mi::SpecMode::Tree24));
            if (tree_plan.is_tree) {
                const float req_margin = (rt_mode == mi::SpecMode::Auto) ? (is_greedy ? 1.03f : 1.05f) : 1.00f;
                if (force_explicit_nodyn || tree_plan.expected_rate > lin_rate * req_margin) {
                    vt.resize(static_cast<size_t>(tree_plan.n_nodes));
                    vtree.n_nodes = static_cast<uint32_t>(tree_plan.n_nodes);
                    for (int i = 0; i < tree_plan.n_nodes; ++i) {
                        vt[static_cast<size_t>(i)] = tree_plan.tokens[i];
                        vtree.parent[i] = tree_plan.parent[i];
                    }
                    vtree.finalize();
                    use_tree_verify = vtree.is_tree;
                    k_df = tree_plan.n_spine_b1;
                    k_b2 = tree_plan.n_spine_b2;
                    k_tail = 0;
                    took_tree_or_b2 = true;
                }
            } else if (tree_plan.n_spine_b2 > 0 &&
                       (force_explicit_nodyn || tree_plan.expected_rate > lin_rate * 1.02f)) {
                // 2-block LINEAR spine: runs fast core_m8 + full verify_linear_block (CanOT2-BTV) with zero tree overhead!
                vt.resize(static_cast<size_t>(tree_plan.n_nodes));
                for (int i = 0; i < tree_plan.n_nodes; ++i) vt[static_cast<size_t>(i)] = tree_plan.tokens[i];
                use_tree_verify = false;
                k_df = tree_plan.n_spine_b1;
                k_b2 = tree_plan.n_spine_b2;
                k_tail = 0;
                took_tree_or_b2 = true;
            }
        }
        if (!took_tree_or_b2) {
            vt.resize(static_cast<size_t>(lin_k_df + 1));
            k_df = lin_k_df;
            k_b2 = 0;
            k_tail = lin_k_tail;
            for (int j = 0; j < k_tail; ++j) vt.push_back(hybrid_branch.cont[j]);
            use_tree_verify = false;
        }
    } else {
        D.last_have_confs = false;
    }
    const double draft_gpu = ms;
    const auto w1 = std::chrono::steady_clock::now();

    // 2. Verify M tokens in one target forward (tree or linear; fuses previous GDN flush and captures target hiddens).
    const int k = static_cast<int>(vt.size()) - 1;
    const uint32_t M = static_cast<uint32_t>(k + 1);
    I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/false);
    static const char* const prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    if (I.prof_verify) std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    I.run_chunk(vt.data(), M, true, &ms, /*verify=*/true, nullptr, /*write_vlogits=*/!is_greedy,
                is_greedy ? nullptr : sampler, use_tree_verify ? &vtree : nullptr);
    if (I.prof_verify) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        double sum = 0.0;
        std::fprintf(stderr, "[qwen4 profile verify] M=%u%s, GPU ms:", M, use_tree_verify ? " (tree)" : "");
        for (int kk = 0; kk < Impl::kProfCount; ++kk) { std::fprintf(stderr, " %s %.2f", names[kk], I.prof_ms[kk]); sum += I.prof_ms[kk]; }
        std::fprintf(stderr, " | sum %.2f\n", sum);
    }

    // 3. Exact lossless acceptance (tree multi-branch, greedy linear, linear block BTV verify, or deterministic PLD verify).
    int n = 0;
    int spine_b1_acc = 0;
    bool hit_eos_stop = false;
    q4m::VerifyCommitPath cpath{};
    int accepted_toks[q4m::Branches::kVerifyRows] = {};

    if (use_tree_verify) {
        const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)I.mtp.vargmax contents]);
        const bool has_vc = (!is_greedy && v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        auto lazy_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Mtp::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        const auto tres = mi::spec::verify_tree_lossless(
            tree_plan, a, is_greedy ? nullptr : sampler, all_cands, cand_cnts,
            Impl::Mtp::kMaxVerifyCands, V, lazy_row_lg, eos, out_tokens);
        n = tres.accepted;
        hit_eos_stop = tres.hit_eos;
        cpath.keep = static_cast<uint32_t>(tres.keep);
        cpath.is_linear = tres.path_is_linear;
        for (int i = 0; i < tres.keep; ++i) {
            cpath.path[i] = tres.path[i];
            accepted_toks[i] = tree_plan.tokens[tres.path[i]];
        }
        for (int i = 1; i < tres.keep; ++i) {
            if (tree_plan.node_kind[tres.path[i]] == 1u) ++spine_b1_acc;
            else break;
        }
    } else if (is_greedy) {
        const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)I.mtp.vargmax contents]);
        const auto res = mi::spec::verify_greedy_linear(k, vt.data(), a, eos, out_tokens);
        n = res.accepted;
        spine_b1_acc = std::min(n, k_df);
        hit_eos_stop = res.hit_eos;
        cpath = q4m::VerifyCommitPath::make_linear(static_cast<uint32_t>(n + 1));
        for (int i = 0; i <= n; ++i) accepted_toks[i] = vt[static_cast<size_t>(i)];
    } else if (!used_pld) {
        const DraftDist* raw_dds = have_b1_dists
            ? b1_dists
            : static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
        const DraftDist* dds = raw_dds;
        if (k_b2 > 0 || k_tail > 0) {
            D.hybrid_dds.resize(static_cast<size_t>(k));
            for (int j = 0; j < k_df && j < k; ++j) D.hybrid_dds[static_cast<size_t>(j)] = raw_dds[j];
            for (int j = 0; j < k_b2 && (k_df + j) < k; ++j) D.hybrid_dds[static_cast<size_t>(k_df + j)] = b2_dists[j];
            for (int j = k_df + k_b2; j < k; ++j) D.hybrid_dds[static_cast<size_t>(j)] = DraftDist{};
            dds = D.hybrid_dds.data();
        }
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        uint32_t overflow_mask = 0u;
        if (all_cands == nullptr || cand_cnts == nullptr) {
            overflow_mask = (static_cast<uint32_t>(k + 1) >= 32u) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(k + 1)) - 1u);
        } else {
            for (int j = 0; j <= k; ++j) {
                if (cand_cnts[j] == 0u || cand_cnts[j] > Impl::Mtp::kMaxVerifyCands) {
                    overflow_mask |= (1u << static_cast<uint32_t>(j));
                }
            }
        }
        const float* lg = (overflow_mask != 0u)
            ? I.read_private_vlogits_rows(overflow_mask, static_cast<uint32_t>(k + 1))
            : nullptr;
        const float* lg_rows[q4m::Branches::kVerifyRows]{};
        const LogitCand* gc_rows[q4m::Branches::kVerifyRows]{};
        for (int j = 0; j <= k; ++j) {
            lg_rows[j] = (lg && (((overflow_mask >> static_cast<uint32_t>(j)) & 1u) != 0u))
                ? (lg + static_cast<size_t>(j) * V)
                : nullptr;
            gc_rows[j] = all_cands ? (all_cands + static_cast<size_t>(j) * Impl::Mtp::kMaxVerifyCands) : nullptr;
        }
        int eos_for_call = eos.empty() ? -1 : eos[0];
        for (int j = 0; j < k; ++j) {
            if (is_eos(vt[static_cast<size_t>(j + 1)])) {
                eos_for_call = vt[static_cast<size_t>(j + 1)];
                break;
            }
        }
        const LinearBlockVerifyResult lbr = sampler->verify_linear_block(
            k, vt.data() + 1, dds, lg ? lg_rows : nullptr, V,
            all_cands ? gc_rows : nullptr, cand_cnts,
            all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
            /*observe_tokens=*/true, eos_for_call);
        n = lbr.accepted_count;
        spine_b1_acc = std::min(n, k_df);
        for (int j = 0; j < n; ++j) out_tokens.push_back(vt[static_cast<size_t>(j + 1)]);
        out_tokens.push_back(lbr.bonus_token);
        hit_eos_stop = lbr.stopped_at_eos || is_eos(lbr.bonus_token);
        cpath = q4m::VerifyCommitPath::make_linear(static_cast<uint32_t>(n + 1));
        for (int i = 0; i <= n; ++i) accepted_toks[i] = vt[static_cast<size_t>(i)];
    } else {
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        auto lazy_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Mtp::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        const auto res = mi::spec::verify_sampled_deterministic_linear(
            k, vt.data(), *sampler, all_cands, cand_cnts, Impl::Mtp::kMaxVerifyCands, V, lazy_row_lg, eos, out_tokens);
        n = res.accepted;
        hit_eos_stop = res.hit_eos;
        cpath = q4m::VerifyCommitPath::make_linear(static_cast<uint32_t>(n + 1));
        for (int i = 0; i <= n; ++i) accepted_toks[i] = vt[static_cast<size_t>(i)];
    }

    const int bonus_tok = out_tokens.back();
    if (!use_tree_verify && k_tail > 0 && n > k_df) {
        const int tail_acc = n - k_df;
        I.suffix_cursor = hybrid_branch.best_pos + tail_acc;
        I.suffix_from_sess = hybrid_branch.from_session;
        if (n == k && !hit_eos_stop && !is_eos(bonus_tok) &&
            k_tail < hybrid_branch.cont_len && bonus_tok == hybrid_branch.cont[k_tail]) {
            D.suffix_stream.load(hybrid_branch.cont, hybrid_branch.cont_len);
            D.suffix_stream.pos = k_tail + 1;
            D.suffix_stream.expect_anchor = bonus_tok;
            I.suffix_stale_steps = 0;
            I.suffix_streak = std::min(I.suffix_streak + 1, 4);
        } else {
            D.suffix_stream.reset();
            I.suffix_stale_steps = (n == k) ? 0 : 1;
            I.suffix_streak = (tail_acc >= 4) ? std::max(1, I.suffix_streak) : 0;
        }
    } else {
        D.suffix_stream.advance_after_round(from_suffix_stream, k, n, hit_eos_stop, bonus_tok, eos);
        mi::spec::ContextCopyV2Policy::update_after_round(
            used_pld, was_stream_cont, k, n, prev_cursor, prev_from_sess, prev_stale,
            I.suffix_cursor, I.suffix_from_sess, I.suffix_streak, I.suffix_stale_steps);
    }

    const auto w2 = std::chrono::steady_clock::now();
    const double draft_wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
    const double verify_wall_ms = std::chrono::duration<double, std::milli>(w2 - w1).count();
    if (!used_pld && D.last_have_confs && k_df > 0) {
        D.dyn.observe(k_df, spine_b1_acc, D.last_confs);
    }
    if (trace) {
        if (use_tree_verify) {
            std::fprintf(stderr, "[dflash] pos %d M=%u depth=%u accepted %d [tree b1=%d b2=%d cp=%d%s] | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms\n",
                         old_pos, M, vtree.max_depth, n, tree_plan.n_spine_b1, tree_plan.n_spine_b2, tree_plan.n_copy_nodes,
                         cpath.is_linear ? " lin" : " br", draft_wall_ms, draft_gpu,
                         verify_wall_ms, ms - draft_gpu, I.enc_ms);
        } else if (k_b2 > 0) {
            std::fprintf(stderr, "[dflash] pos %d k %d accepted %d [chain2 %d+%d] | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms\n",
                         old_pos, k, n, k_df, k_b2, draft_wall_ms, draft_gpu,
                         verify_wall_ms, ms - draft_gpu, I.enc_ms);
        } else if (k_tail > 0) {
            std::fprintf(stderr, "[dflash] pos %d k %d accepted %d [hybrid %d+%d] | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms\n",
                         old_pos, k, n, k_df, k_tail, draft_wall_ms, draft_gpu,
                         verify_wall_ms, ms - draft_gpu, I.enc_ms);
        } else {
            std::fprintf(stderr, "[dflash] pos %d k %d accepted %d%s | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms\n",
                         old_pos, k, n, used_pld ? " [pld]" : "", draft_wall_ms, draft_gpu,
                         verify_wall_ms, ms - draft_gpu, I.enc_ms);
        }
    }

    const uint32_t keep = cpath.keep;
    if (use_tree_verify) {
        for (auto& p : I.ples) p->keep_path(cpath.path, keep);
    } else {
        for (auto& p : I.ples) p->keep(keep);
    }
    D.note(accepted_toks, static_cast<size_t>(keep));
    I.push_history(accepted_toks, static_cast<size_t>(keep), /*reset_cursor=*/false);
    I.mtp.commit = true;
    I.mtp.keep = keep;
    I.mtp.vM = M;
    I.mtp.commit_path = cpath;
    I.mtp.attn_commit = use_tree_verify;
    I.mtp.attn_commit_base_pos = static_cast<uint32_t>(old_pos);
    I.mtp.attn_commit_keep = use_tree_verify ? keep : 0u;
    if (use_tree_verify) {
        for (uint32_t i = 0u; i < keep && i < 32u; ++i) I.mtp.attn_commit_toks[i] = accepted_toks[i];
    }
    D.pending_commit = static_cast<int>(keep);
    D.pending_pos = old_pos;
    D.pending_path = cpath;
    I.pos += static_cast<int>(keep);
    if (!use_tree_verify) {
        I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, accepted_toks, static_cast<int>(keep), 0, 0);
        I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + static_cast<int>(keep));
        I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    }
    if (stats != nullptr) {
        stats->gpu_ms += ms;
        stats->tokens_processed += static_cast<int>(keep);
        stats->mtp_drafted += k;
        stats->mtp_accepted += n;
        if (used_pld) stats->pld_hits += 1;
    }
}

void Qwen4Model::mtp_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    Impl& I = *impl_;
    Impl::Mtp& T = I.mtp;
    const int V = I.info.vocab_size;
    auto one_step = [&](StepStats* st) {   // a plain one-token step (which drafts for the next round)
        if (sampler == nullptr) {
            out_tokens.push_back(forward_greedy(anchor_token, st));
        } else {
            const float* lg = forward(&anchor_token, 1, nullptr, st);
            out_tokens.push_back(sampler->sample(lg, V));
        }
    };
    if (anchor_token < 0 || anchor_token >= V)
        throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_token) + " outside the vocabulary");
    int max_k = T.on ? static_cast<int>(q4m::Branches::kVerifyRows) - 1 : 0;
    if (T.max_spec > 0) max_k = std::min(max_k, T.max_spec - 1);
    max_k = std::min(max_k, I.ctx_limit - I.pos - 1);
    int k = std::min(T.on ? T.depth : 0, max_k);
    if (max_k <= 0 || k <= 0 || T.pend == 0) {
        one_step(stats);
        return;
    }
    OnUnwind on_fail([&]() { I.fail_reset(); });
    const int old_pos = I.pos;
    double ms = 0.0;
    static const bool trace = std::getenv("MOMETAL_QWEN4_MTP_TRACE") != nullptr;
    const auto w0 = std::chrono::steady_clock::now();
    std::vector<int> vt{anchor_token};   // the verify call's tokens: anchor, then the drafts
    std::vector<float> conf;
    auto draft = [&]() { return static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)T.argmax contents])); };
    if (T.pend == 2 && T.guess == anchor_token) {
        vt.push_back(T.d1);
        conf.push_back(T.c1);
    } else {   // the pending row with the real next token
        I.prepare_kv_write(old_pos - 1, 1, /*is_mtp=*/true);
        ms += I.run_mtp_step(static_cast<uint32_t>(old_pos - 1), anchor_token, /*from_pend=*/true);
        I.mtp_pool.commit_tokens(I.mtp_kv_pages, old_pos - 1, &anchor_token, 1, 0, 0);
        I.sync_page_table_gpu(true, static_cast<size_t>((old_pos - 1) >> RadixKvPool::PAGE_SHIFT));
        vt.push_back(draft());
        conf.push_back(I.draft_conf());
        T.pend = 2;
        T.guess = anchor_token;
        T.d1 = vt.back();
        T.c1 = conf.back();
    }
    float p_all = conf.back();
    bool used_pld = false;
    SuffixResult sr{};
    if (I.pld_enabled && max_k >= 2 && I.token_history.size() >= 2u) {
        sr = I.suffix.lookup(I.token_history, anchor_token, vt[1], max_k, I.suffix_cursor, I.suffix_from_sess);
        if (sr.n_branches >= 1 && sr.b[0].cont_len >= 2) {
            const SuffixBranch& sb = sr.b[0];
            const bool greedy = (sampler == nullptr);
            const bool agrees = (sb.cont[0] == vt[1]);
            const bool long_ctx = (I.token_history.size() >= 4096u && I.suffix_cursor < 0);
            const bool hybrid_hit =
                agrees &&
                (greedy ? (long_ctx ? (sb.match_len >= 5 || (sb.match_len >= 4 && p_all >= 0.80f))
                                    : (sb.match_len >= 4 || (sb.match_len >= 3 && sb.count >= 2)))
                        : ((sb.match_len >= 4 && p_all >= 0.70f) || (sb.from_session && sb.match_len >= 5)));
            const bool strong_override =
                !agrees &&
                (greedy ? (sb.cont_len >= 3 &&
                           ((p_all < 0.85f || I.suffix_streak > 0)
                                ? (long_ctx ? (sb.match_len >= 6) : (sb.match_len >= 5 || (sb.match_len >= 4 && sb.count >= 2)))
                                : (sb.match_len >= 8)))
                        : (sb.cont_len >= 4 && sb.from_session && sb.match_len >= 6));
            if (hybrid_hit || strong_override) {
                int cap = (sampler == nullptr)
                              ? (I.suffix_streak >= 2 ? 31 : (I.suffix_streak >= 1 ? 15 : 7))
                              : 7;
                if (sb.match_len <= 3) cap = std::min(cap, 3);
                else if (sb.match_len == 4 && sb.count < 2 && I.suffix_cursor < 0) cap = std::min(cap, 5);
                const int take = std::min({cap, sb.cont_len, max_k});
                vt.resize(1);
                for (int j = 0; j < take; ++j) {
                    const int tok = sb.cont[j];
                    if (tok < 0 || tok >= V) break;
                    vt.push_back(tok);
                }
                if (vt.size() >= 3u) used_pld = true;
                else {
                    vt.resize(1);
                    vt.push_back(T.d1);
                }
            }
        }
    }
    if (!used_pld && T.bs && p_all < T.tau) {   // an unlikely first draft: a one-token step
        StepStats st{};
        one_step(&st);
        if (stats != nullptr) {
            stats->gpu_ms += ms + st.gpu_ms;
            stats->tokens_processed += st.tokens_processed;
        }
        return;
    }
    // Depth 2 (Mtp::tau2): the second draft's step overlaps the recording of the verify call.
    const bool overlap = !used_pld && (k == 2) && !(T.bs && p_all < T.tau2);
    if (!used_pld && k == 2 && !overlap) k = 1;
    for (int j = 2; j <= k && !overlap && !used_pld; ++j) {
        const int mp = old_pos - 2 + j;
        I.prepare_kv_write(mp, 1, /*is_mtp=*/true);
        ms += I.run_mtp_step(static_cast<uint32_t>(mp), vt.back(), /*from_pend=*/false);
        const float c = I.draft_conf();
        if (T.bs && p_all * c < T.tau) break;   // the chain step's MTP KV row is rewritten before it is read
        p_all *= c;
        vt.push_back(draft());
        conf.push_back(c);
    }
    std::function<void()> fill_last;
    uint32_t* dt = static_cast<uint32_t*>([(id<MTLBuffer>)T.dtok contents]);
    if (overlap) {
        // Reserve all 3 MTP KV slots before submitting the async chain step so we never mutate buf_mtp_pt/slab tables while chain_cb runs.
        I.prepare_kv_write(old_pos, 3, /*is_mtp=*/true);
        I.run_mtp_step(static_cast<uint32_t>(old_pos), vt.back(), /*from_pend=*/false, /*wait=*/false);
        vt.push_back(vt.back());   // a stand-in for the second draft until its step is done
        fill_last = [&]() {
            ms += I.wait_mtp_step();
            const int d2 = draft();
            conf.push_back(I.draft_conf());
            vt[2] = d2;
            dt[1] = static_cast<uint32_t>(d2);
            I.embed.gather_f32(&d2, 1, static_cast<float*>([(id<MTLBuffer>)I.e contents]) + size_t(2) * I.dims.D);
            for (auto& p : I.ples) p->refill_last(vt.data(), 3u);
        };
    }
    k = static_cast<int>(vt.size()) - 1;
    const uint32_t M = static_cast<uint32_t>(k + 1);
    for (int j = 0; j < k; ++j) dt[j] = static_cast<uint32_t>(vt[static_cast<size_t>(j) + 1]);
    I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/false);
    if (!overlap) I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/true);
    const double draft_gpu = ms;
    const auto w1 = std::chrono::steady_clock::now();
    static const char* const prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    if (I.prof_verify) std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    const float v_margin = (sampler != nullptr && !sampler->is_greedy()) ? sampler->compact_margin() : 0.0f;
    I.run_chunk(vt.data(), M, true, &ms, /*verify=*/true, fill_last, /*write_vlogits=*/(sampler != nullptr),
                (sampler != nullptr && !sampler->is_greedy()) ? sampler : nullptr);
    if (I.prof_verify) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        double sum = 0.0;
        std::fprintf(stderr, "[qwen4 profile verify] M=%u, GPU ms:", M);
        for (int kk = 0; kk < Impl::kProfCount; ++kk) { std::fprintf(stderr, " %s %.2f", names[kk], I.prof_ms[kk]); sum += I.prof_ms[kk]; }
        std::fprintf(stderr, " | sum %.2f\n", sum);
    }
    const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)T.vargmax contents]);
    const uint32_t n_gpu = *static_cast<const uint32_t*>([(id<MTLBuffer>)T.nacc contents]);   // the greedy count
    int n = 0;
    uint32_t fix_rows = 0;   // sampled: MTP rows run again with their real next tokens (run_mtp_rows)
    if (sampler == nullptr) {
        const std::vector<int>& eos = I.info.eos_token_ids;
        uint32_t n_raw = 0;
        while (n_raw < static_cast<uint32_t>(k) && vt[n_raw + 1u] == static_cast<int>(a[n_raw])) ++n_raw;
        if (n_gpu != n_raw) throw std::logic_error("qwen4: the GPU and the CPU disagree on the accepted draft count");
        bool hit_eos = false;
        for (uint32_t j = 0; j < n_raw; ++j) {
            const int tok = static_cast<int>(a[j]);
            out_tokens.push_back(tok);
            if (std::find(eos.begin(), eos.end(), tok) != eos.end()) {   // accepted EOS ends the round uncommitted
                hit_eos = true;
                break;
            }
            ++n;
        }
        if (!hit_eos) {
            out_tokens.push_back(static_cast<int>(a[n]));
            T.guess = static_cast<int>(a[n]);
        } else {
            // An accepted EOS draft was not committed (n < n_gpu): restore MTP's pending row to row n.
            I.prepare_kv_write(old_pos + n, 1, /*is_mtp=*/true);
            ms += I.run_mtp_rows(static_cast<uint32_t>(n), 1u, &out_tokens.back());
            fix_rows = 1u;
            T.pend = 2;
            T.guess = out_tokens.back();
            T.d1 = draft();
            T.c1 = I.draft_conf();
        }
    } else {
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        auto lazy_mtp_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Mtp::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        const std::vector<int>& eos = I.info.eos_token_ids;
        bool stopped = false;
        for (; n < k; ++n) {
            const int d = vt[static_cast<size_t>(n) + 1];
            bool ok = false;
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(n) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[n] : 0u;
            const int t = sampler->sample_or_accept_draft_dist(gc, cnt, all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                                                               lazy_mtp_row_lg(n), V, d, nullptr, ok);
            out_tokens.push_back(t);
            if (!ok) {
                stopped = true;
                break;
            }
            if (std::find(eos.begin(), eos.end(), d) != eos.end()) {   // an accepted EOS ends the round as its last token
                stopped = true;
                break;
            }
            sampler->observe(d);
        }
        if (!stopped) {
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(k) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[k] : 0u;
            out_tokens.push_back(sampler->sample_from_cands(gc, cnt, all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                                                            lazy_mtp_row_lg(k), V));
        }
        const int t_next = out_tokens.back();
        if (static_cast<uint32_t>(n) == n_gpu && t_next == static_cast<int>(a[n])) {
            T.guess = t_next;
        } else {
            const uint32_t first = std::min(static_cast<uint32_t>(n), n_gpu), rows = static_cast<uint32_t>(n) + 1u - first;
            std::vector<int> nx(vt.begin() + first + 1, vt.begin() + n + 1);
            nx.push_back(t_next);
            I.prepare_kv_write(old_pos + static_cast<int>(first), static_cast<int>(rows), /*is_mtp=*/true);
            ms += I.run_mtp_rows(first, rows, nx.data());
            fix_rows = rows;
            T.pend = 2;
            T.guess = t_next;
            T.d1 = draft();
            T.c1 = I.draft_conf();
        }
    }
    if (trace) {
        const auto w2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[mtp] pos %d k %d accepted %d | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms | conf", I.pos, k,
                     n, std::chrono::duration<double, std::milli>(w1 - w0).count(), draft_gpu,
                     std::chrono::duration<double, std::milli>(w2 - w1).count(), ms - draft_gpu, I.enc_ms);
        for (float c : conf) std::fprintf(stderr, " %.4f", c);
        if (sampler != nullptr) std::fprintf(stderr, " | gpu accepted %u, MTP rows run again %u", n_gpu, fix_rows);
        std::fprintf(stderr, "\n");
    }
    for (auto& p : I.ples) p->keep(static_cast<uint32_t>(n + 1));
    T.note(vt.data(), static_cast<size_t>(n) + 1u);
    if (used_pld && n > 0) {
        I.suffix_cursor = sr.b[0].best_pos + n;
        I.suffix_from_sess = sr.b[0].from_session;
        if (n == k) I.suffix_streak = std::min(I.suffix_streak + 1, 4);
        else if (n >= 4) I.suffix_streak = std::max(1, I.suffix_streak);
        else I.suffix_streak = 0;
    } else {
        I.suffix_cursor = -1;
        I.suffix_streak = 0;
    }
    I.push_history(vt.data(), static_cast<size_t>(n) + 1u, /*reset_cursor=*/false);
    T.commit = true;
    T.keep = static_cast<uint32_t>(n + 1);
    T.vM = M;
    T.commit_path = q4m::VerifyCommitPath::make_linear(static_cast<uint32_t>(n + 1));
    T.attn_commit = false;
    I.pos += n + 1;
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, vt.data(), n + 1, 0, 0);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    I.mtp_pool.commit_tokens(I.mtp_kv_pages, old_pos, vt.data(), n + 1, 0, 0);
    I.mtp_pool.truncate_seq(I.mtp_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(true, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (stats != nullptr) {
        stats->gpu_ms += ms;
        stats->tokens_processed += n + 1;
        stats->mtp_drafted += k;
        stats->mtp_accepted += n;
        if (used_pld) stats->pld_hits += 1;
    }
}



} // namespace mi
