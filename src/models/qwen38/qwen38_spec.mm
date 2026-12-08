#include "qwen38_internal.hpp"

namespace mi {

void Qwen38Model::encode_mtp_kv_prime(
    id enc_id, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off, int M_int, int start_pos
) {
    // Fills the MTP KV cache for prefilled tokens. The MTP has one layer and forward() resets mtp_seeded_, so
    // these rows only need mtp_k_cache_ and mtp_v_cache_ (fc, input_norm, k_proj, v_proj, fa_kv_prep).
    // q_proj, attention, o_proj and the MLP are not run.
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    {
        MtpConcatParams cp{M, static_cast<uint32_t>(hidden_size_), rms_eps_, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_f16_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, {tok_buf, tok_off}, {hid_buf, hid_off},
                           mtp_.pre_fc_norm_embedding, mtp_.pre_fc_norm_hidden, buf_mtp_concat_});
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, M, false);
        barrier();
    }

    const LayerWeights& lw = mtp_.layer;
    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    qmm(lw.k_proj, buf_normed_, 0, buf_k_, 0, false);
    qmm(lw.v_proj, buf_normed_, 0, buf_v_, 0, false);
    barrier();

    uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
    FullAttnParams fp{
        M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
        static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
        static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
        1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
        0u, 0u
    };
    const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : 0u;
    encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/false, -1,
                      mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_, pos_mode);
    barrier();
}

void Qwen38Model::encode_mtp_steps(
    id enc_id, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off,
    int M_int, int start_pos, bool compute_argmax_last,
    id argmax_dst_buf, size_t argmax_dst_off,
    const DraftSampleSpec* sample_spec
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // Q4 embedding and the two pre-fc norms into buf_mtp_concat_ (FP16), then mtp.fc.
    {
        MtpConcatParams cp{M, static_cast<uint32_t>(hidden_size_), rms_eps_, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_f16_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, {tok_buf, tok_off}, {hid_buf, hid_off},
                           mtp_.pre_fc_norm_embedding, mtp_.pre_fc_norm_hidden, buf_mtp_concat_});
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, M, false);
        barrier();
    }

    // The MTP full-attention layer over the MTP KV cache. For M = 2..8 without a tree, rows 0..M-2 only need
    // k_proj, v_proj and KV prep, because the MTP has one layer: q_proj, attention, o_proj and the MLP run on
    // row M-1 only. The general path clears the M-RoPE binding, because the MTP uses scalar positions.
    if (M >= 2u && M <= 8u && cur_tree_.is_tree == 0u) {
        const LayerWeights& lw = mtp_.layer;
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        const size_t last_norm_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(uint16_t);
        const size_t last_hid_off  = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        encode_qmm_q4_f16x(enc, lw.q_proj, buf_normed_, last_norm_off, buf_qkv_, 0, 1u, false);
        encode_qmm_q4_f16x(enc, lw.k_proj, buf_normed_, 0, buf_k_, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.v_proj, buf_normed_, 0, buf_v_, 0, M, false);
        barrier();

        const uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
        const uint32_t q_pos  = kv_len - 1u;

        // fa_kv_prep covers all M rows [start_pos..q_pos]; fa_q_prep covers row M-1 at q_pos. One barrier follows both.
        FullAttnParams fp_kv{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };
        encode_fa_kv_prep(enc, lw.k_norm, fp_kv, /*is_paged=*/false, -1,
                          mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_, 0u);

        FullAttnParams fp{
            1u, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            q_pos, kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };
        encode_fa_q_prep(enc, lw.q_norm, fp, /*is_hier=*/false, 0u);
        barrier();

        encode_unified_attn(enc, buf_q_, mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_,
                            buf_z_, buf_attn_out_, 1u, static_cast<int>(q_pos), kv_len,
                            /*is_mtp=*/true, /*is_tree=*/false, /*use_tree_buf=*/false,
                            /*use_quest=*/false, 0u, 0u, 0u, /*out_f16=*/true);
        barrier();

        encode_qmm_q4_f16x(enc, lw.o_proj, buf_attn_out_, 0, buf_hidden_, last_hid_off, 1u, true);
        barrier();

        NormParams np1{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {{buf_hidden_, last_hid_off}, lw.post_attn_norm, buf_normed_});
        [enc setBytes:&np1 length:sizeof(np1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_mlp_q4(enc, lw, 1u, nullptr, nil, last_hid_off);
    } else {
        id saved_mrope = cur_mrope_buf_;
        cur_mrope_buf_ = nil;
        encode_full_attn_layer(enc, mtp_.layer, mtp_k_cache_, mtp_v_cache_, M, start_pos, mtp_k_sb_, mtp_v_sb_,
                               false, nullptr, nil, nil, nullptr, /*is_mtp=*/true, /*use_tree_buf=*/false);
        cur_mrope_buf_ = saved_mrope;
    }

    // Final MTP norm of the last row: FP32 into buf_mtp_seed_hid_, FP16 into buf_normed_ for the draft lm_head.
    {
        size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
        bind_buffers(enc, {{buf_hidden_, last_off}, mtp_.norm, buf_mtp_seed_hid_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
        barrier();
    }

    if (compute_argmax_last) {
        Q4Weight draft_head = lm_head_;
        uint32_t V = draft_vocab_size_;
        draft_head.out_dim = V;
        encode_qmm_q4_f16x(enc, draft_head, buf_normed_, 0, buf_logits_, 0, 1u, false);
        barrier();
        uint32_t n_tg = 128u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
        bind_buffers(enc, {buf_logits_, buf_argmax_parts_});
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        id dst_b = (argmax_dst_buf != nil) ? argmax_dst_buf : buf_argmax_out_;
        size_t dst_o = (argmax_dst_buf != nil) ? argmax_dst_off : 0;
        if (sample_spec != nullptr && sample_spec->temp > 0.0f && sample_spec->dist_buf != nil) {
            // Sample the draft token on the GPU, with top-k and top-p truncation.
            DraftSampleParams dsp{
                V, n_tg, 1.0f / sample_spec->temp, 14.0f * sample_spec->temp,
                static_cast<uint32_t>(sample_spec->seed & 0xFFFFFFFFull),
                static_cast<uint32_t>(sample_spec->seed >> 32),
                static_cast<uint32_t>(std::max(0, sample_spec->top_k)),
                sample_spec->top_p
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_];
            bind_buffers(enc, {buf_logits_, buf_argmax_parts_, {dst_b, dst_o},
                               {sample_spec->dist_buf, sample_spec->dist_off}});
            [enc setBytes:&dsp length:sizeof(dsp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_, {dst_b, dst_o}});
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
    }
}

Qwen38Model::TreeParams Qwen38Model::make_tree_params(const int* parents, int n_nodes, uint32_t mask_base_pos) {
    TreeParams tp{};
    if (n_nodes <= 0 || n_nodes > 16) {
        throw std::runtime_error("make_tree_params: n_nodes out of range [1..16]");
    }
    tp.is_tree = 1u;
    tp.n_nodes = static_cast<uint32_t>(n_nodes);
    tp.mask_base_pos = mask_base_pos;
    int rem_child[16] = {};
    bool needs_save[16] = {};
    for (int t = 0; t < n_nodes; ++t) {
        tp.parent[t] = parents[t];
        tp.gdn_load[t] = -1;
        tp.gdn_save[t] = -1;
        if (parents[t] < 0) {
            tp.depth[t] = 0u;
            tp.mask[t] = (1u << t);
        } else {
            int p = parents[t];
            if (p >= t) {
                throw std::runtime_error("make_tree_params: non-topological parent index");
            }
            tp.depth[t] = tp.depth[p] + 1u;
            tp.mask[t] = tp.mask[p] | (1u << t);
            rem_child[p]++;
            // A parent needs a GDN checkpoint when a child does not directly follow it (forks, non-DFS order).
            if (p != t - 1) {
                needs_save[p] = true;
            }
        }
    }
    bool slot_used[4] = {};
    int slot_of[16];
    uint32_t max_slot = 0u;
    for (int t = 0; t < 16; ++t) slot_of[t] = -1;
    for (int t = 0; t < n_nodes; ++t) {
        if (t > 0) {
            int p = parents[t];
            if (p != t - 1) {
                if (slot_of[p] < 0) {
                    throw std::runtime_error("make_tree_params: missing GDN checkpoint slot for parent");
                }
                tp.gdn_load[t] = slot_of[p];
            }
            rem_child[p]--;
            if (rem_child[p] == 0 && slot_of[p] >= 0) {
                slot_used[slot_of[p]] = false;
                slot_of[p] = -1;
            }
        }
        if (needs_save[t]) {
            int s = -1;
            for (int k = 0; k < 4; ++k) {
                if (!slot_used[k]) { s = k; break; }
            }
            if (s < 0) throw std::runtime_error("Tree exceeds 4 simultaneous GDN fork checkpoints");
            slot_used[s] = true;
            slot_of[t] = s;
            tp.gdn_save[t] = s;
            max_slot = std::max(max_slot, static_cast<uint32_t>(s + 1));
        }
    }
    tp.pad0 = max_slot;
    return tp;
}

void Qwen38Model::encode_kv_compact_path(id enc_id, int pre_pos, const uint32_t* path, int len) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    PathReplayParams pr{};
    pr.len = static_cast<uint32_t>(len);
    pr.pre_pos = static_cast<uint32_t>(pre_pos);
    pr.Hkv = static_cast<uint32_t>(num_kv_heads_);
    pr.D = static_cast<uint32_t>(head_dim_);
    pr.kv_bits = static_cast<uint32_t>(kv_bits_);
    for (int j = 0; j < len; ++j) pr.path[j] = path[j];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_compact_paged_];
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) continue;
        use_kv_slab_resources(enc, i, /*write=*/true);
        bind_buffers(enc, {states_[i].buf_slab_table, buf_kv_page_table_});
        [enc setBytes:&pr length:sizeof(pr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::encode_gdn_replay_compute(id enc_id, int accepted_plus_one, const uint32_t* path) {
    if (accepted_plus_one <= 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(accepted_plus_one);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    PathReplayParams pr{};
    pr.len = M;
    for (uint32_t j = 0; j < M; ++j) pr.path[j] = (path != nullptr) ? path[j] : j;

    // The linear layers do not depend on each other here, so they are dispatched together.
    std::vector<int> lin_layers;
    lin_layers.reserve(static_cast<size_t>(num_layers_));
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) lin_layers.push_back(i);
    }
    if (lin_layers.empty()) return;

    const GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                           static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};

    // Tree-WY rank-L commit: when the verify pass kept its WY factors, the state is committed from them with
    // no recurrence replay. All linear layers are dispatched before one barrier.
    if (rec_slot_used_wy_[rec_slot_] && buf_rec_wy_k_[rec_slot_] != nil && gdn_exec_.pso_tree_wy_commit() != nil && M <= 8u) {
        pr.pad0 = GDN_REPLAY_FLAG_CONV_STATE_ONLY;
        GdnTreeWyCommitParams cp{};
        cp.len         = M;
        cp.Hk          = static_cast<uint32_t>(lin_num_k_heads_);
        cp.Hv          = static_cast<uint32_t>(lin_num_v_heads_);
        cp.Dk          = static_cast<uint32_t>(lin_head_k_dim_);
        cp.Dv          = static_cast<uint32_t>(lin_head_v_dim_);
        cp.k_slot_base = 0u;
        cp.u_slot_base = 0u;
        const uint32_t salt_base = (++gdn_sr_step_) * 0x9E3779B9u;
        for (uint32_t j = 0; j < M; ++j) cp.path[j] = static_cast<uint16_t>(pr.path[j]);

        // conv_state update only (GDN_REPLAY_FLAG_CONV_STATE_ONLY): reads rec_qkv_, writes st.conv_state.
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_path_];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&pr length:sizeof(pr) atIndex:14];
        for (int i : lin_layers) {
            const LayerWeights& lw = layers_[i];
            const LayerState& st = states_[i];
            bind_buffers(enc, {rec_qkv_[rec_slot_][i], lw.conv1d_w, st.conv_state, st.conv_state, buf_dummy_,
                               buf_dummy_, buf_dummy_, rec_a_[rec_slot_][i], rec_b_[rec_slot_][i], lw.A_log, lw.dt_bias,
                               buf_dummy_, buf_dummy_});
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Rank-L commit: updates st.ssm_state in place, rounding stochastically to BF16 (sr_salt).
        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_exec_.pso_tree_wy_commit()];
        const MTLSize commit_grid = MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                static_cast<uint32_t>(lin_num_v_heads_), 1);
        for (int i : lin_layers) {
            const int lin_idx = lin_layer_index_[static_cast<size_t>(i)];
            const LayerState& st = states_[i];
            cp.sr_salt = salt_base ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
            bind_buffers(enc, {{buf_rec_wy_k_[rec_slot_], static_cast<size_t>(lin_idx) * rec_wy_k_stride_},
                               {buf_rec_wy_u_[rec_slot_], static_cast<size_t>(lin_idx) * rec_wy_u_stride_},
                               {buf_rec_wy_gamma_[rec_slot_], static_cast<size_t>(lin_idx) * rec_wy_gamma_stride_},
                               st.ssm_state, st.ssm_state});
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreadgroups:commit_grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
        return;
    }

    // Otherwise replay the recurrence, in batches of layers. GDN_REPLAY_FLAG_SKIP_Q_OUT skips the unused Q outputs.
    pr.pad0 = GDN_REPLAY_FLAG_SKIP_Q_OUT;
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t st_conv = align256(static_cast<size_t>(M) * lin_conv_dim_ * sizeof(float));
    const size_t st_q    = align256(static_cast<size_t>(M) * lin_num_k_heads_ * lin_head_k_dim_ * sizeof(float));
    const size_t st_k    = st_q;
    const size_t st_gb   = align256(static_cast<size_t>(M) * lin_num_v_heads_ * sizeof(float));
    size_t max_b = lin_layers.size();
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_qkv_conv_ length]) / std::max<size_t>(1u, st_conv));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_q_ length])        / std::max<size_t>(1u, st_q));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_k_ length])        / std::max<size_t>(1u, st_k));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_g_ length])        / std::max<size_t>(1u, st_gb));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_beta_ length])     / std::max<size_t>(1u, st_gb));
    const size_t batch_n = std::max<size_t>(1u, max_b);

    // Bit 31 of rp.C selects state-only replay: the recurrence does not write buf_attn_out_.
    const GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                          static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                          static_cast<uint32_t>(lin_conv_dim_) | 0x80000000u};

    for (size_t b0 = 0; b0 < lin_layers.size(); b0 += batch_n) {
        const size_t b1 = std::min(lin_layers.size(), b0 + batch_n);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_path_];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&pr length:sizeof(pr) atIndex:14];
        for (size_t bi = b0; bi < b1; ++bi) {
            const int i = lin_layers[bi];
            const size_t slot = bi - b0;
            const LayerWeights& lw = layers_[i];
            const LayerState& st = states_[i];
            bind_buffers(enc, {rec_qkv_[rec_slot_][i], lw.conv1d_w, st.conv_state, st.conv_state,
                               {buf_qkv_conv_, slot * st_conv}, {buf_q_, slot * st_q}, {buf_k_, slot * st_k},
                               rec_a_[rec_slot_][i], rec_b_[rec_slot_][i], lw.A_log, lw.dt_bias, {buf_g_, slot * st_gb},
                               {buf_beta_, slot * st_gb}});
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_exec_.pso_rec_f32()];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        for (size_t bi = b0; bi < b1; ++bi) {
            const int i = lin_layers[bi];
            const size_t slot = bi - b0;
            const LayerState& st = states_[i];
            bind_buffers(enc, {{buf_q_, slot * st_q}, {buf_k_, slot * st_k}, {buf_qkv_conv_, slot * st_conv},
                               {buf_g_, slot * st_gb}, {buf_beta_, slot * st_gb}, st.ssm_state, buf_attn_out_});
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        barrier();
    }
}


void Qwen38Model::update_mtp_depth_ema(int accepted, int K) {
    // EMA of the per-token acceptance probability. Rounds of depth K <= 1 are skipped: they say nothing
    // about acceptance at depth 2 and beyond.
    if (K >= 2) {
        float trials = static_cast<float>(accepted) + ((accepted < K) ? 1.0f : 0.5f);
        float obs_p  = (accepted == K)
            ? std::min(0.95f, (static_cast<float>(accepted) + 0.5f) / (static_cast<float>(K) + 1.0f))
            : (static_cast<float>(accepted) / trials);
        mtp_alpha_ema_ = 0.82f * mtp_alpha_ema_ + 0.18f * obs_p;
    }
}


void Qwen38Model::flush_pending_mtp() {
    if (!pending_sync_ && !(dflash_loaded_ && df_pending_commit_ > 0)) return;
    if (dflash_loaded_) {
        const int orig_df_commit = df_pending_commit_;
        const int orig_df_pos = df_pending_pos_;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (pending_path_noncontig_ && pending_path_len_ > 0) {
                encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
            }
            if (pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
            }
            if (orig_df_commit > 0) {
                encode_dflash_context_commit(enc, 0, orig_df_commit, orig_df_pos);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal DFlash flush sync error: ") + [[cb.error localizedDescription] UTF8String]);
            }
        }
        pending_replay_m_ = 0;
        if (orig_df_commit > 0) {
            df_kv_len_ = orig_df_pos + orig_df_commit;
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            df_pending_commit_ = 0;
        }
        pending_sync_ = false;
        pending_path_noncontig_ = false;
        return;
    }
    int* sync_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mtp_sync_ids_ contents]);
    std::memcpy(sync_ptr, pending_feed_tokens_,
                static_cast<size_t>(pending_feed_off_ + pending_feed_count_) * sizeof(int));

    int next_mtp_pos = mtp_pos_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        if (pending_path_noncontig_ && pending_path_len_ > 0) {
            invalidate_ram_snapshots_from(pending_kv_pre_pos_);
            encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
        }
        if (pending_replay_m_ > 0) {
            encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
        }

        id feed_hid_buf = buf_mtp_verify_hid_;
        if (pending_path_noncontig_ && pending_path_len_ > 0) {
            PathReplayParams pr{};
            pr.len = pending_path_len_;
            pr.D = static_cast<uint32_t>(hidden_size_);
            for (uint32_t j = 0; j < pending_path_len_; ++j) pr.path[j] = pending_path_[j];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_hid_path_];
            bind_buffers(enc, {buf_mtp_verify_hid_, buf_mtp_in_hid_});
            [enc setBytes:&pr length:sizeof(pr) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, pending_path_len_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            feed_hid_buf = buf_mtp_in_hid_;
        }

        // Keeps the committed MTP invariant (mtp_pos_ == pos_ - 1, mtp_seeded_ == false): only the
        // pending_feed_count_ - 1 committed tokens enter the MTP KV, not the uncommitted bonus token, and
        // feed_hid_buf[pending_feed_count_ - 1] is stored in buf_mtp_last_hid_.
        int cur_pos = pending_mtp_pos_;
        if (pending_seed_first_) {
            encode_mtp_steps(enc, buf_mtp_sync_ids_, 0, buf_mtp_last_hid_, 0, 1, cur_pos, false);
            cur_pos += 1;
        }
        const int commit_feed = std::max(0, pending_feed_count_ - 1);
        if (commit_feed > 0) {
            encode_mtp_steps(enc, buf_mtp_sync_ids_, static_cast<size_t>(pending_feed_off_) * sizeof(int),
                             feed_hid_buf, 0, commit_feed, cur_pos, false);
        }
        next_mtp_pos = cur_pos + commit_feed;

        // buf_mtp_last_hid_ must hold the last committed hidden: save_state, forward() and the next seed read it.
        if (pending_feed_count_ > 0) {
            size_t last_off = static_cast<size_t>(pending_feed_count_ - 1) * hidden_size_ * sizeof(float);
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {{feed_hid_buf, last_off}, buf_mtp_last_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal flush sync error: ") + [[cb.error localizedDescription] UTF8String]);
        }
    }
    pending_replay_m_ = 0;
    mtp_pos_ = next_mtp_pos;
    if (pending_feed_count_ > 0 || pending_seed_first_) {
        mtp_seeded_ = false;
    }
    if (pending_path_noncontig_ && pending_path_len_ > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, pending_kv_pre_pos_, pending_win_tokens_,
                               static_cast<int>(pending_path_len_), rope_delta_, active_img_sig_);
        sync_page_table_gpu();
    }
    pending_sync_ = false;
    pending_path_noncontig_ = false;
}

void Qwen38Model::encode_mtp_tree_expand(
    id enc_id, const int* parents, int n_nodes, int pre_draft_mtp_pos,
    bool is_greedy, float draft_temp, int top_k, float top_p,
    uint64_t seed_base, const int* prefilled_mask,
    int start_depth, int max_expand_depth,
    int init_kv_cursor, const int* init_kv_slot, const uint32_t* init_kv_mask,
    bool need_greedy_dist, const int* init_hid_alias
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    int depth[16] = {};
    int children[16][4];
    int n_child[16] = {};
    int max_d = 0;
    for (int t = 0; t < n_nodes; ++t) {
        if (parents[t] >= 0) {
            int p = parents[t];
            depth[t] = depth[p] + 1;
            if (depth[t] > max_d) max_d = depth[t];
            if (n_child[p] < 4) children[p][n_child[p]++] = t;
        }
    }

    int kv_slot[16];
    uint32_t kv_mask[16] = {};
    for (int t = 0; t < 16; ++t) {
        kv_slot[t] = init_kv_slot ? init_kv_slot[t] : -1;
        kv_mask[t] = init_kv_mask ? init_kv_mask[t] : 0u;
    }
    int kv_cursor = init_kv_cursor;

    Q4Weight draft_head = lm_head_;
    const uint32_t V = draft_row_count_;
    draft_head.out_dim = V;
    const float inv_t = is_greedy ? 1.0f : (1.0f / std::max(draft_temp, 1e-4f));
    const float margin = is_greedy ? 12.0f : (14.0f * std::max(draft_temp, 0.01f));

    int d_lim = std::min(max_d, max_expand_depth);
    bool expanded[16] = {};
    bool tok_known[16] = {};
    expanded[0] = true;
    tok_known[0] = true;
    for (int u = 1; u < n_nodes; ++u) {
        if (kv_slot[u] >= 0) expanded[u] = true;
    }
    for (int u = 1; u < n_nodes; ++u) {
        int p = parents[u];
        if (depth[u] == 1 || (prefilled_mask && prefilled_mask[u] != 0) || (p >= 0 && expanded[p])) {
            tok_known[u] = true;
        }
    }

    // Wavefront expansion: each wave batches every node that is ready (up to 8), across branches and depths,
    // so a forked tree needs fewer MTP steps than one step per depth.
    for (int wave = 0; wave < 16; ++wave) {
        int batch[8];
        int B = 0;
        for (int u = 1; u < n_nodes; ++u) {
            if (expanded[u] || depth[u] < start_depth || depth[u] >= d_lim || n_child[u] == 0) continue;
            int p = parents[u];
            if (!tok_known[u] || (p > 0 && !expanded[p])) continue;
            bool need = false;
            for (int c = 0; c < n_child[u]; ++c) {
                if (!prefilled_mask || prefilled_mask[children[u][c]] == 0) { need = true; break; }
            }
            if (need && B < 8) batch[B++] = u;
        }
        if (B == 0) break;

        int step_kv_pos = pre_draft_mtp_pos + kv_cursor;
        MtpGatherParams gp{};
        gp.B = static_cast<uint32_t>(B);
        gp.D = static_cast<uint32_t>(hidden_size_);
        gp.eps = rms_eps_;
        gp.V = static_cast<uint32_t>(vocab_size_);

        TreeParams mtp_tp{};
        mtp_tp.is_tree = 1u;
        mtp_tp.n_nodes = static_cast<uint32_t>(B);
        mtp_tp.mask_base_pos = static_cast<uint32_t>(pre_draft_mtp_pos);

        DraftBatchParams dbp{};
        dbp.B = static_cast<uint32_t>(B);
        dbp.V = V;
        dbp.inv_temp = inv_t;
        dbp.margin = margin;
        // The seed mixes seed_base, the wave, the first node, start_depth and B, so each step has its own stream.
        const uint64_t step_seed = RadixKvPool::splitmix64(
            seed_base ^
            (static_cast<uint64_t>(wave) * 0x9E3779B97F4A7C15ull) ^
            (static_cast<uint64_t>(batch[0]) << 16) ^
            (static_cast<uint64_t>(start_depth) << 32) ^
            static_cast<uint64_t>(B));
        dbp.seed_lo = static_cast<uint32_t>(step_seed & 0xFFFFFFFFull);
        dbp.seed_hi = static_cast<uint32_t>(step_seed >> 32);
        dbp.top_k = is_greedy ? 0u : static_cast<uint32_t>(std::max(0, top_k));
        dbp.top_p = is_greedy ? 1.0f : top_p;
        dbp.greedy = is_greedy ? 1u : 0u;

        for (int r = 0; r < B; ++r) {
            int u = batch[r];
            int p = parents[u];
            gp.in_tok_idx[r] = static_cast<uint32_t>(u);
            gp.in_hid_idx[r] = (init_hid_alias && init_hid_alias[p] >= 0)
                ? static_cast<uint32_t>(init_hid_alias[p])
                : static_cast<uint32_t>(p);
            gp.out_hid_idx[r] = static_cast<uint32_t>(u);

            int slot = kv_cursor++;
            kv_slot[u] = slot;
            uint32_t m = (1u << slot);
            if (p > 0 && kv_slot[p] >= 0) m |= kv_mask[p];
            kv_mask[u] = m;

            mtp_tp.mask[r] = m;
            mtp_tp.depth[r] = static_cast<uint32_t>(depth[u] - 1);
            mtp_tp.parent[r] = -1;
            mtp_tp.gdn_load[r] = -1;
            mtp_tp.gdn_save[r] = -1;

            // The children that are not prefilled, in node order (at most 3).
            int dsts[3] = {-1, -1, -1};
            int nd = 0;
            for (int c = 0; c < n_child[u] && nd < 3; ++c) {
                int ch = children[u][c];
                if (!prefilled_mask || prefilled_mask[ch] == 0) dsts[nd++] = ch;
            }
            dbp.out_tok_idx[r] = static_cast<uint32_t>(dsts[0]);
            dbp.out_alt0_idx[r] = (nd >= 2) ? dsts[1] : -1;
            dbp.out_alt1_idx[r] = (nd >= 3) ? dsts[2] : -1;
            dbp.out_dist_idx[r] = static_cast<uint32_t>(u);
        }

        // 1. Gather the Q4 embeddings and the parent hiddens, norm both, into buf_mtp_concat_ (FP16 [B, 2*D]).
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_gather_f16_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_token_ids_, buf_mtp_seed_hid_,
                           mtp_.pre_fc_norm_embedding, mtp_.pre_fc_norm_hidden, buf_mtp_concat_});
        [enc setBytes:&gp length:sizeof(gp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // 2. mtp.fc into buf_hidden_ [B, D].
        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, static_cast<uint32_t>(B), false);
        barrier();

        // 3. The MTP full-attention layer. A single node on a contiguous prefix needs no tree mask.
        id saved_mrope = cur_mrope_buf_;
        TreeParams saved_tree = cur_tree_;
        cur_mrope_buf_ = nil;
        bool is_linear_step = (B == 1 && kv_slot[batch[0]] == depth[batch[0]] - 1 &&
                               kv_mask[batch[0]] == ((1u << depth[batch[0]]) - 1u));
        cur_tree_ = is_linear_step ? TreeParams{} : mtp_tp;
        encode_full_attn_layer(enc, mtp_.layer, mtp_k_cache_, mtp_v_cache_, static_cast<uint32_t>(B), step_kv_pos,
                               mtp_k_sb_, mtp_v_sb_, false, nullptr, nil, nil, nullptr, /*is_mtp=*/true, /*use_tree_buf=*/false);
        cur_tree_ = saved_tree;
        cur_mrope_buf_ = saved_mrope;

        for (int r = 0; r < B; ++r) {
            int u = batch[r];
            expanded[u] = true;
            for (int c = 0; c < n_child[u]; ++c) tok_known[children[u][c]] = true;
        }

        // 4. Dual norm: FP32 rows scattered to buf_mtp_seed_hid_[out_hid_idx[r]], FP16 rows to buf_normed_[r].
        if (B == 1) {
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            size_t dst_off = static_cast<size_t>(gp.out_hid_idx[0]) * hidden_size_ * sizeof(float);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
            bind_buffers(enc, {buf_hidden_, mtp_.norm, {buf_mtp_seed_hid_, dst_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_scatter_f16_];
            bind_buffers(enc, {buf_hidden_, mtp_.norm, buf_mtp_seed_hid_, buf_normed_});
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        // 5. Draft lm_head (encode_draft_lm_head): BitScreen with Q4 rescore, or the Q4 row-map path.
        uint32_t dV = 0u, d_nparts = 0u;
        id d_rmap = encode_draft_lm_head(enc, static_cast<uint32_t>(B), dV, d_nparts);
        dbp.V = dV;
        dbp.n_parts = d_nparts;

        // 6. Draft sampling (top-k, top-p) and extraction of alternatives; the tokens go to buf_token_ids_.
        if (is_greedy && !need_greedy_dist && B == 1 && dbp.out_alt0_idx[0] < 0) {
            uint32_t n_tg_am = dbp.n_parts;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_,
                               {buf_token_ids_, static_cast<size_t>(dbp.out_tok_idx[0]) * sizeof(uint32_t)}});
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_batch_];
            bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_, buf_token_ids_, buf_draft_dists_});
            [enc setBytes:&dbp length:sizeof(dbp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)(d_rmap ? d_rmap : buf_dummy_) offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }
}

void Qwen38Model::forward_mtp_tree_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const int pre_pos = pos_;
    const int max_emit = (max_spec_tokens_ > 0)
        ? std::min(MAX_VERIFY, std::max(2, max_spec_tokens_))
        : MAX_VERIFY;
    const int max_depth = max_emit - 1;
    if (pending_sync_ && pending_path_noncontig_ && pending_path_len_ > 0) {
        // Run the non-contiguous KV compaction, the GDN replay and the hidden-state gather before the KV pages
        // are committed, so a later command-buffer error cannot rerun encode_kv_compact_path on released slots.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
            if (pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_);
            }
            PathReplayParams pr{};
            pr.len = pending_path_len_;
            pr.D = static_cast<uint32_t>(hidden_size_);
            for (uint32_t j = 0; j < pending_path_len_; ++j) pr.path[j] = pending_path_[j];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_hid_path_];
            bind_buffers(enc, {buf_mtp_verify_hid_, buf_mtp_in_hid_});
            [enc setBytes:&pr length:sizeof(pr) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, pending_path_len_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            uint32_t total_f = pending_path_len_ * static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {buf_mtp_in_hid_, buf_mtp_verify_hid_});
            [enc setBytes:&total_f length:sizeof(total_f) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total_f, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal paged tree compact error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        kv_pool_.commit_tokens(active_kv_pages_, pending_kv_pre_pos_, pending_win_tokens_,
                               static_cast<int>(pending_path_len_), rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        pending_replay_m_ = 0;
        pending_path_noncontig_ = false;
    }
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, std::min(16, max_seq_len_ - pre_pos), cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pre_pos, pending_sync_ ? std::min(mtp_pos_, pending_mtp_pos_) : mtp_pos_);

    auto t0 = std::chrono::steady_clock::now();
    int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
    tid_ptr[0] = anchor_token;

    const float scfg_temp = is_greedy ? 0.0f : sampler->config().temperature;
    const int   scfg_topk = is_greedy ? 0    : sampler->config().top_k;
    const float scfg_topp = is_greedy ? 1.0f : sampler->config().top_p;
    const float draft_temp = is_greedy ? 1.0f : (scfg_temp * 0.85f);
    const float draft_top_p = scfg_topp;
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const Sampler* compact_s = is_greedy ? nullptr : sampler;
    const uint64_t round_seed = is_greedy ? 0x123456789ABCDEF0ull : sampler->next_seed();
    const uint64_t cb1_seed   = is_greedy ? (round_seed ^ 0x55AA55AA55AA55AAull) : sampler->next_seed();
    const uint64_t cb2a_seed  = is_greedy ? (round_seed ^ 0xA5A5A5A55A5A5A5Aull) : sampler->next_seed();

    const int saved_mtp_pos_round = mtp_pos_;
    const bool saved_mtp_seeded_round = mtp_seeded_;
    const bool saved_pending_sync_round = pending_sync_;

    // Encodes the MTP sync and the root draft: writes buf_mtp_seed_hid_[0], buf_draft_dists_[0] and the root children.
    auto encode_root_sync = [&](id<MTLComputeCommandEncoder> enc, int out_c0, int out_a0, int out_a1, bool run_lm_head, bool need_dist = true) {
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        if (pending_sync_) {
            // A non-contiguous path is compacted above, before this point. A contiguous GDN replay
            // (pending_replay_m_) runs inside the verify pass, in encode_chunk().
            int cur_pos = pending_mtp_pos_;
            if (pending_seed_first_) {
                encode_mtp_steps(enc, buf_mtp_sync_ids_, 0, buf_mtp_last_hid_, 0, 1, cur_pos, false);
                cur_pos += 1;
            }
            if (pending_feed_count_ > 0) {
                encode_mtp_steps(enc, buf_mtp_sync_ids_, static_cast<size_t>(pending_feed_off_) * sizeof(int),
                                 buf_mtp_verify_hid_, 0, pending_feed_count_, cur_pos, false);
                cur_pos += pending_feed_count_;
            }
            mtp_pos_ = cur_pos;
            mtp_seeded_ = true;
            pending_sync_ = false;
            pending_path_noncontig_ = false;
        } else if (!mtp_seeded_) {
            encode_mtp_steps(enc, buf_token_ids_, 0, buf_mtp_last_hid_, 0, 1, mtp_pos_, false);
            mtp_pos_ += 1;
            mtp_seeded_ = true;
        }

        if (run_lm_head) {
            // buf_normed_ already holds the normed root MTP hidden (FP16), written by pso_rmsnorm_dual_.
            uint32_t V = 0u, n_tg = 0u;
            id rmap = encode_draft_lm_head(enc, 1u, V, n_tg);

            if (is_greedy && !need_dist && out_a0 < 0 && out_a1 < 0) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                bind_buffers(enc, {buf_argmax_parts_,
                                   {buf_token_ids_, static_cast<size_t>(out_c0) * sizeof(uint32_t)}});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
                return;
            }

            DraftBatchParams dbp{};
            dbp.B = 1u;
            dbp.V = V;
            dbp.n_parts = n_tg;
            dbp.inv_temp = is_greedy ? 1.0f : (1.0f / std::max(draft_temp, 1e-4f));
            dbp.margin = is_greedy ? 12.0f : (14.0f * std::max(draft_temp, 0.01f));
            dbp.seed_lo = static_cast<uint32_t>(round_seed & 0xFFFFFFFFull);
            dbp.seed_hi = static_cast<uint32_t>(round_seed >> 32);
            dbp.top_k = is_greedy ? 0u : static_cast<uint32_t>(std::max(0, scfg_topk));
            dbp.top_p = is_greedy ? 1.0f : draft_top_p;
            dbp.greedy = is_greedy ? 1u : 0u;
            dbp.out_tok_idx[0] = static_cast<uint32_t>(out_c0);
            dbp.out_alt0_idx[0] = out_a0;
            dbp.out_alt1_idx[0] = out_a1;
            dbp.out_dist_idx[0] = 0u;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_batch_];
            bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_, buf_token_ids_, buf_draft_dists_});
            [enc setBytes:&dbp length:sizeof(dbp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)rmap offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    };

    if (pending_sync_) {
        int* sync_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mtp_sync_ids_ contents]);
        std::memcpy(sync_ptr, pending_feed_tokens_,
                    static_cast<size_t>(pending_feed_off_ + pending_feed_count_) * sizeof(int));
    }

    int parents[16] = {};
    int prefilled[16] = {};
    int M = 8;
    bool used_pld = false;
    bool linear_fast = false;
    int pre_draft_mtp_pos = mtp_pos_;

    // Suffix fast path: a long suffix-cache match is verified as a linear draft without running the MTP drafter.
    SuffixResult sr0 = pld_enabled_ ? suffix_cache_.lookup(token_history_, anchor_token) : SuffixResult{};
    bool pre_cb1_suffix = (sr0.n_branches >= 1 && sr0.b[0].cont_len >= 5 && sr0.b[0].from_session &&
                           (is_greedy ? (sr0.b[0].match_len >= 5 || (sr0.b[0].match_len >= 4 && sr0.b[0].count >= 2))
                                      : (sr0.b[0].match_len >= 6)));
    if (pre_cb1_suffix) {
        used_pld = true;
        linear_fast = true;
        M = std::min({MAX_VERIFY, max_emit, sr0.b[0].cont_len + 1});
        for (int d = 0; d < M - 1; ++d) { tid_ptr[d + 1] = sr0.b[0].cont[d]; prefilled[d + 1] = 1; }
        for (int i = 0; i < M; ++i) parents[i] = i - 1;

        @autoreleasepool {
            const int saved_rec_slot = rec_slot_;
            const int saved_pending_replay_m = pending_replay_m_;
            const bool saved_rec_wy0 = rec_slot_used_wy_[0];
            const bool saved_rec_wy1 = rec_slot_used_wy_[1];
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_root_sync(enc, 1, -1, -1, false);
            pre_draft_mtp_pos = mtp_pos_;
            encode_chunk(enc, M, pre_pos, true, is_greedy, true, true, v_margin, false, -1, 0, compact_s);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                mtp_pos_ = saved_mtp_pos_round;
                mtp_seeded_ = saved_mtp_seeded_round;
                pending_sync_ = saved_pending_sync_round;
                pending_path_noncontig_ = false;
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal MTP suffix-fast error: ") + [[cb.error localizedDescription] UTF8String]);
            }
        }
    } else {
        // cb1 drafts depths 0 and 1. With tri_probe it also expands the two alternative root children.
        const bool tri_probe = (bs_enabled_ ? (mtp_alpha_ema_ < 0.78f)
                                            : (mtp_alpha_ema_ < 0.78f && pre_pos >= 8192));
        const int probe1_p[3] = {-1, 0, 1};
        const int probe3_p[8] = {-1, 0, 1, 1, 0, 4, 0, 6};
        @autoreleasepool {
            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_root_sync(enc1, 1, tri_probe ? 4 : -1, tri_probe ? 6 : -1, true);
            pre_draft_mtp_pos = mtp_pos_;
            encode_mtp_tree_expand(enc1, tri_probe ? probe3_p : probe1_p, tri_probe ? 8 : 3,
                                   pre_draft_mtp_pos, is_greedy, draft_temp,
                                   scfg_topk, draft_top_p, cb1_seed, nullptr, 1, 2, 0, nullptr, nullptr, true);
            [enc1 endEncoding];
            [cb1 commit];

            // Encode the verify command buffer for the predicted (M, tree) while the GPU runs cb1.
            const bool allow_pre_cb2 = (sparse_kv_budget_ == 0) && (max_emit >= 8);
            const int pre_M = (last_t7_m_ > 0) ? last_t7_m_ : ((pre_pos >= 32768) ? 4 : 8);
            const bool pre_tree = (last_t7_m_ > 0) ? last_t7_tree_ : true;
            const int saved_rec_slot = rec_slot_;
            const int saved_pending_replay_m = pending_replay_m_;
            const bool saved_rec_wy0 = rec_slot_used_wy_[0];
            const bool saved_rec_wy1 = rec_slot_used_wy_[1];
            id<MTLCommandBuffer> cb2_pre = nil;
            if (allow_pre_cb2) {
                cb2_pre = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc_pre = [cb2_pre computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (pre_tree) {
                    TreeParams dummy_tp{};
                    dummy_tp.is_tree = 1u;
                    dummy_tp.n_nodes = static_cast<uint32_t>(pre_M);
                    dummy_tp.mask_base_pos = static_cast<uint32_t>(pre_pos);
                    dummy_tp.pad0 = 2u;
                    cur_tree_ = dummy_tp;
                }
                encode_chunk(enc_pre, pre_M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/pre_tree,
                             -1, 0, compact_s);
                cur_tree_ = TreeParams{};
                [enc_pre endEncoding];
            }

            mi::CompletionSync::wait(cb1, /*low_latency_spin=*/true);
            if (cb1.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                mtp_pos_ = saved_mtp_pos_round;
                mtp_seeded_ = saved_mtp_seeded_round;
                pending_sync_ = saved_pending_sync_round;
                pending_path_noncontig_ = false;
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal MTP cb1 error: ") + [[cb1.error localizedDescription] UTF8String]);
            }

            DraftDist* all_dd_mut = reinterpret_cast<DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
            const DraftDist& d0 = all_dd_mut[0];
            const DraftDist& d1 = all_dd_mut[1];
            const float q0 = d0.q_top1;
            const float q1 = d1.q_top1;
            const int c0 = static_cast<int>(d0.sampled_id);
            const int c1 = static_cast<int>(d1.sampled_id);
            const int a0 = static_cast<int>(d0.alt_id[0]);
            const int a1 = static_cast<int>(d0.alt_id[1]);
            const int a2 = static_cast<int>(d0.alt_id[2]);
            const uint32_t ac0 = d0.alt_count;
            const int a1_0 = static_cast<int>(d1.alt_id[0]);
            const uint32_t ac1 = d1.alt_count;
            const float a = std::clamp(mtp_alpha_ema_, 0.25f, 0.92f);
            const float q1_a0 = (tri_probe && ac0 >= 1u) ? all_dd_mut[4].q_top1 : a;
            const int a0_c1   = (tri_probe && ac0 >= 1u) ? static_cast<int>(all_dd_mut[4].sampled_id) : -1;
            const float q1_a1 = (tri_probe && ac0 >= 2u) ? all_dd_mut[6].q_top1 : a;
            const int a1_c1   = (tri_probe && ac0 >= 2u) ? static_cast<int>(all_dd_mut[6].sampled_id) : -1;

            constexpr float fork_bias = 1.12f;
            auto lookup_prob = [](const DraftDist& dd, int tok) -> float {
                for (uint32_t i = 0; i < dd.count && i < 256u; ++i) {
                    if (static_cast<int>(dd.cands[i].id) == tok) return dd.cands[i].val;
                }
                return 0.0f;
            };
            // Under sampling, the planning probabilities are read from the sorted distribution cands[] and not
            // from alt_id[], which depends on the draws c0 and c1. Planning on the draws would bias which
            // drafts are kept.
            const float p0_a0 = is_greedy ? ((ac0 >= 1u) ? lookup_prob(d0, a0) : 0.0f)
                                          : ((d0.count >= 2u) ? d0.cands[1].val : 0.0f);
            const float p0_a1 = is_greedy ? ((ac0 >= 2u) ? lookup_prob(d0, a1) : 0.0f)
                                          : ((d0.count >= 3u) ? d0.cands[2].val : 0.0f);
            const float p0_a2 = is_greedy ? ((ac0 >= 3u) ? lookup_prob(d0, a2) : 0.0f)
                                          : ((d0.count >= 4u) ? d0.cands[3].val : 0.0f);
            const float p1_a0 = is_greedy ? ((ac1 >= 1u) ? lookup_prob(d1, a1_0) : 0.0f)
                                          : ((d1.count >= 2u) ? d1.cands[1].val : 0.0f);

            SuffixResult sr = pld_enabled_ ? suffix_cache_.lookup(token_history_, anchor_token, c0) : SuffixResult{};

            int skip_expand[16] = {};
            int exp_start_d = 1;
            int exp_kv_cur = tri_probe ? 3 : 1;
            int exp_kv_slot[16];
            int exp_hid_alias[16];
            uint32_t exp_kv_mask[16] = {};
            for (int i = 0; i < 16; ++i) { exp_kv_slot[i] = -1; exp_hid_alias[i] = -1; }
            exp_kv_slot[1] = 0;
            exp_kv_mask[1] = 1u;
            skip_expand[1] = 1;
            skip_expand[2] = 1;

            bool do_hybrid_pld = false;
            // Under sampling, s1_hit does not depend on the draw c1, and the suffix node 2 is verified as a
            // deterministic draft (prefilled[2] = 1, dd0 = nullptr), so acceptance is not counted twice.
            bool s1_hit = (sr.n_branches >= 1 && sr.b[0].cont_len >= 3 && sr.b[0].cont[0] == c0 &&
                           (is_greedy
                               ? (sr.b[0].match_len >= 4 || (sr.b[0].match_len == 3 && sr.b[0].cont_len >= 4 && sr.b[0].cont[1] == c1))
                               : ((sr.b[0].from_session && sr.b[0].match_len >= 4 && q0 >= 0.85f) ||
                                  (!sr.b[0].from_session && sr.b[0].match_len >= 6 && sr.b[0].cont_len >= 4 && q0 >= 0.85f))));
            if (s1_hit && max_depth >= 4 && sr.n_branches >= 2 && sr.b[0].match_len >= 4 && sr.b[0].cont_len >= 4 &&
                sr.b[1].match_len >= 4 && sr.b[1].cont_len >= 3 && q0 < 0.88f) {
                used_pld = true;
                const int t43[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                std::memcpy(parents, t43, sizeof(t43));
                for (int j = 0; j < 4; ++j) {
                    tid_ptr[1 + j] = sr.b[0].cont[j];
                    prefilled[1 + j] = (j == 0) ? 0 : 1;
                }
                for (int j = 0; j < 3; ++j) { tid_ptr[5 + j] = sr.b[1].cont[j]; prefilled[5 + j] = 1; }
            } else if (s1_hit) {
                used_pld = true;
                linear_fast = true;
                M = std::min({MAX_VERIFY, max_emit, sr.b[0].cont_len + 1});
                for (int d = 0; d < M - 1; ++d) {
                    tid_ptr[d + 1] = sr.b[0].cont[d];
                    prefilled[d + 1] = (d == 0) ? 0 : 1;
                }
                for (int i = 0; i < M; ++i) parents[i] = i - 1;
            } else if (max_depth >= 4 && sr.n_branches >= 1 && sr.b[0].cont_len >= 3 && sr.b[0].cont[0] != c0 &&
                       ((sr.b[0].match_len >= 4 && q0 < 0.985f) ||
                        (sr.b[0].from_session && sr.b[0].match_len == 3 && q0 < 0.95f))) {
                const int t_hyb[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                std::memcpy(parents, t_hyb, sizeof(t_hyb));
                tid_ptr[5] = sr.b[0].cont[0]; prefilled[5] = 1; skip_expand[5] = 1;
                tid_ptr[6] = sr.b[0].cont[1]; prefilled[6] = 1; skip_expand[6] = 1;
                tid_ptr[7] = sr.b[0].cont[2]; prefilled[7] = 1; skip_expand[7] = 1;
                exp_start_d = 2;
                do_hybrid_pld = true;
                used_pld = true;
            } else {
                // Score each topology by expected accepted tokens per millisecond. The cost comes from
                // estimate_verify_ms(M) and ema_cb2_ms_.
                const float bw_scale = 546.0f / std::clamp(static_cast<float>(ctx_.estimated_bandwidth_gbs()), 60.0f, 1200.0f);
                const float model_scale = std::clamp(
                    (static_cast<float>(num_layers_) / 64.0f) *
                    (static_cast<float>(hidden_size_) * static_cast<float>(intermediate_size_) / (5120.0f * 17408.0f)),
                    0.05f, 4.0f);
                const int eff_kv = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_ + 2048)
                    ? sparse_kv_budget_
                    : pre_pos;
                const float ctx_frac = static_cast<float>(eff_kv) / 126976.0f;
                const float kv_scale = (kv_bits_ == 16) ? 1.75f : ((kv_bits_ == 4) ? 0.62f : 1.0f);
                const float mtp_frac = ctx_frac;
                const float mtp_kv_scale = (mtp_kv_bits_ == 4) ? 0.62f : kv_scale;
                const float mtp_cb1  = (1.9f * bw_scale) + ((eff_kv >= 1024) ? ((tri_probe ? 2.4f : 2.0f) * mtp_frac * mtp_kv_scale * bw_scale) : (tri_probe ? 0.13f : 0.0f));
                const float prior_m8 = 42.9f * model_scale * bw_scale;
                const float ema_ratio = (ema_cb2_ms_ > 0.0f) ? std::clamp(ema_cb2_ms_ / std::max(prior_m8, 1.0f), 0.72f, 1.38f) : 1.0f;
                const float quest_ovh = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_ + 2048) ? (0.5f * static_cast<float>(pre_pos) / 126976.0f) : 0.0f;
                auto verify_m_ms = [&](int m) -> float {
                    const float base_only = ((m == 2) ? 34.4f : ((m == 3) ? 38.0f : ((m <= 4) ? 39.9f : 41.9f))) * model_scale * bw_scale;
                    const float prior_bm  = ((m == 2) ? 35.3f : ((m == 3) ? 38.9f : ((m <= 4) ? 40.8f : 42.9f))) * model_scale * bw_scale;
                    const float est_tot   = static_cast<float>(estimate_verify_ms(m, /*is_wide=*/false));
                    const float est_attn  = std::max(0.0f, est_tot - base_only);
                    return prior_bm * ema_ratio + est_attn + quest_ovh + mtp_cb1;
                };
                const float verify_m2 = verify_m_ms(2);
                const float verify_m3 = verify_m_ms(3);
                const float verify_m4 = verify_m_ms(4);
                const float verify_m5 = verify_m_ms(5);
                const float verify_m8 = verify_m_ms(8);
                const float wave_b1  = (bs_enabled_ ? 0.80f : 0.85f) * bw_scale + ((eff_kv >= 1024) ? (1.15f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                const float wave_b2  = (bs_enabled_ ? 0.92f : 1.05f) * bw_scale + ((eff_kv >= 1024) ? (1.35f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                const float wave_b3  = (bs_enabled_ ? 0.95f : 1.15f) * bw_scale + ((eff_kv >= 1024) ? (1.55f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                auto ovl_for = [&](int m) -> float { return (allow_pre_cb2 && m == pre_M) ? 0.05f : 0.65f; };
                auto m2_cost = [&](float w_ms) { return verify_m2 + std::max(ovl_for(2), w_ms); };
                auto m3_cost = [&](float w_ms) { return verify_m3 + std::max(ovl_for(3), w_ms); };
                auto m4_cost = [&](float w_ms) { return verify_m4 + std::max(ovl_for(4), w_ms); };
                auto m5_cost = [&](float w_ms) { return verify_m5 + std::max(ovl_for(5), w_ms); };
                auto m8_cost = [&](float w_ms) { return verify_m8 + std::max(ovl_for(8), w_ms); };

                // Depth-1 logits come from the MTP's own hidden state and are flatter than the target's, so q1 is
                // floored at 0.28 * a. Without the floor a low q1 cuts rounds to M=2 while acceptance is high.
                const float q1_eff = std::max(q1, 0.28f * a);
                const float p01 = q0 * q1_eff;
                // Acceptance probability at depths 2..6: each hop multiplies by a smaller factor, because the
                // 1-layer MTP drafts from its own output.
                const float d2 = a * 0.88f;
                const float d3 = d2 * (a * 0.84f);
                const float d4 = d3 * (a * 0.80f);
                const float d5 = d4 * (a * 0.76f);
                const float d6 = d5 * (a * 0.72f);

                float e_lin7 = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4 + d5 + d6);
                float r_lin7 = e_lin7 / m8_cost(5.0f * wave_b1);
                float e_lin5 = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4);
                float r_lin5 = e_lin5 / m8_cost(3.0f * wave_b1);
                float e_f1   = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * q0 * p1_a0 * (1.0f + d2 + d3);
                float r_f1   = (ac1 >= 1u && p1_a0 > 0.03f) ? (e_f1 / m8_cost(2.0f * wave_b2)) : -1.0f;
                float e_r52  = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4) + fork_bias * p0_a0 * (1.0f + q1_a0);
                float c_r52  = tri_probe ? m8_cost(3.0f * wave_b1) : m8_cost(wave_b2 + 2.0f * wave_b1);
                float r_r52  = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_r52 / c_r52) : -1.0f;
                float e_r43  = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * p0_a0 * (1.0f + q1_a0 * (1.0f + d2));
                float c_r43  = tri_probe ? m8_cost(wave_b2 + wave_b1) : m8_cost(2.0f * wave_b2);
                float r_r43  = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_r43 / c_r43) : -1.0f;
                float e_df   = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * (q0 * p1_a0 + p0_a0 * (1.0f + q1_a0));
                float c_df   = tri_probe ? m8_cost(2.0f * wave_b1) : m8_cost(wave_b2 + wave_b1);
                float r_df   = (ac0 >= 1u && ac1 >= 1u && p0_a0 > 0.03f && p1_a0 > 0.03f) ? (e_df / c_df) : -1.0f;
                float e_r3w  = 1.0f + q0 + p01 * (1.0f + d2) + fork_bias * (p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1));
                float c_r3w  = tri_probe ? m8_cost(wave_b1) : m8_cost(wave_b3);
                float r_r3w  = (ac0 >= 2u && p0_a1 > 0.03f) ? (e_r3w / c_r3w) : -1.0f;
                float e_t3z  = 1.0f + q0 + p01 + fork_bias * (q0 * p1_a0 + p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1));
                float r_t3z  = (tri_probe && ac0 >= 2u && ac1 >= 1u && p0_a1 > 0.03f && p1_a0 > 0.03f) ? (e_t3z / m8_cost(0.0f)) : -1.0f;
                float e_r4w  = 1.0f + q0 + p01 + fork_bias * (p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1) + p0_a2);
                float r_r4w  = (tri_probe && ac0 >= 3u && p0_a2 > 0.03f) ? (e_r4w / m8_cost(0.0f)) : -1.0f;

                // M = 4 topologies
                float e_m4_l3   = 1.0f + q0 + p01 * (1.0f + d2);
                float r_m4_l3   = e_m4_l3 / m4_cost(wave_b1);
                float e_m4_rf21 = 1.0f + q0 + p01 + fork_bias * p0_a0;
                float r_m4_rf21 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m4_rf21 / m4_cost(0.0f)) : -1.0f;
                float e_m4_df1  = 1.0f + q0 + p01 + fork_bias * q0 * p1_a0;
                float r_m4_df1  = (ac1 >= 1u && p1_a0 > 0.03f) ? (e_m4_df1 / m4_cost(0.0f)) : -1.0f;
                float e_m4_r3w  = 1.0f + q0 + fork_bias * (p0_a0 + p0_a1);
                float r_m4_r3w  = (ac0 >= 2u && p0_a1 > 0.03f) ? (e_m4_r3w / m4_cost(0.0f)) : -1.0f;
                float e_m4_rf12 = 1.0f + q0 + fork_bias * p0_a0 * (1.0f + q1_a0);
                float r_m4_rf12 = (tri_probe && ac0 >= 1u && p0_a0 > 0.03f) ? (e_m4_rf12 / m4_cost(0.0f)) : -1.0f;

                // M = 2, 3, 5 topologies
                float e_m2_l1   = 1.0f + q0;
                float r_m2_l1   = e_m2_l1 / m2_cost(0.0f);
                float e_m3_l2   = 1.0f + q0 + p01;
                float r_m3_l2   = e_m3_l2 / m3_cost(0.0f);
                float e_m3_rf   = 1.0f + q0 + fork_bias * p0_a0;
                float r_m3_rf   = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m3_rf / m3_cost(0.0f)) : -1.0f;
                float e_m5_l4   = 1.0f + q0 + p01 * (1.0f + d2 + d3);
                float r_m5_l4   = e_m5_l4 / m5_cost(2.0f * wave_b1);
                float e_m5_rf31 = 1.0f + q0 + p01 * (1.0f + d2) + fork_bias * p0_a0;
                float r_m5_rf31 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m5_rf31 / m5_cost(wave_b1)) : -1.0f;
                float e_m5_rf22 = 1.0f + q0 + p01 + fork_bias * p0_a0 * (1.0f + q1_a0);
                float r_m5_rf22 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m5_rf22 / m5_cost(tri_probe ? 0.0f : wave_b1)) : -1.0f;

                float scores[20] = {r_lin7, r_lin5, r_f1, r_r52, r_r43, r_df, r_r3w, r_t3z, r_r4w,
                                    r_m4_l3, r_m4_rf21, r_m4_df1, r_m4_r3w, r_m4_rf12,
                                    r_m2_l1, r_m3_l2, r_m3_rf, r_m5_l4, r_m5_rf31, r_m5_rf22};
                constexpr int kTopoMaxDepth[20] = {7, 5, 4, 5, 4, 4, 3, 2, 2,
                                                   3, 2, 2, 1, 2,
                                                   1, 2, 1, 4, 3, 2};
                for (int k = 0; k < 20; ++k) {
                    if (kTopoMaxDepth[k] > max_depth) scores[k] = -1.0f;
                }
                int best = 0;
                for (int k = 1; k < 20; ++k) if (scores[k] > scores[best]) best = k;

                if (scores[best] < 0.0f) {
                    // No topology fits max_depth (a small max_spec_tokens_): build one within the limit.
                    if (max_depth == 1 && ac0 >= 1u) {
                        M = (ac0 >= 2u) ? 4 : 3;
                        parents[0] = -1; parents[1] = 0; parents[2] = 0; parents[3] = 0;
                        tid_ptr[2] = a0; skip_expand[2] = 1;
                        if (M == 4) { tid_ptr[3] = a1; skip_expand[3] = 1; }
                        exp_start_d = 16;
                    } else {
                        linear_fast = true;
                        M = std::clamp(max_emit, 2, 8);
                        for (int i = 0; i < M; ++i) parents[i] = i - 1;
                        exp_start_d = (M > 3) ? 2 : 16;
                    }
                } else if (best == 0) {
                    linear_fast = true; M = 8;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 1) {
                    linear_fast = true; M = 6;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 2) {
                    const int tf1[8] = {-1, 0, 1, 2, 3, 1, 5, 6};
                    std::memcpy(parents, tf1, sizeof(tf1));
                    tid_ptr[5] = a1_0; skip_expand[5] = 1;
                    exp_start_d = 2;
                } else if (best == 3) {
                    const int t52[8] = {-1, 0, 1, 2, 3, 4, 0, 6};
                    std::memcpy(parents, t52, sizeof(t52));
                    tid_ptr[6] = a0; skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[7] = a0_c1; skip_expand[7] = 1;
                        all_dd_mut[6] = all_dd_mut[4];
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 4) {
                    const int t43[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                    std::memcpy(parents, t43, sizeof(t43));
                    tid_ptr[5] = a0; skip_expand[5] = 1;
                    if (tri_probe) {
                        tid_ptr[6] = a0_c1; skip_expand[6] = 1;
                        all_dd_mut[5] = all_dd_mut[4];
                        exp_kv_slot[5] = 1;
                        exp_kv_mask[5] = 2u;
                        exp_hid_alias[5] = 4;
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 5) {
                    const int tdf[8] = {-1, 0, 1, 2, 3, 1, 0, 6};
                    std::memcpy(parents, tdf, sizeof(tdf));
                    tid_ptr[5] = a1_0; skip_expand[5] = 1;
                    tid_ptr[6] = a0;   skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[7] = a0_c1; skip_expand[7] = 1;
                        all_dd_mut[6] = all_dd_mut[4];
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 6) {
                    const int t3w[8] = {-1, 0, 1, 2, 0, 4, 0, 6};
                    std::memcpy(parents, t3w, sizeof(t3w));
                    tid_ptr[4] = a0; skip_expand[4] = 1;
                    tid_ptr[6] = a1; skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[5] = a0_c1; skip_expand[5] = 1;
                        tid_ptr[7] = a1_c1; skip_expand[7] = 1;
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 7) {
                    std::memcpy(parents, probe3_p, sizeof(probe3_p));
                    exp_start_d = 16;
                } else if (best == 8) {
                    const int tr4w[8] = {-1, 0, 1, 0, 3, 0, 5, 0};
                    std::memcpy(parents, tr4w, sizeof(tr4w));
                    DraftDist dd_a0 = all_dd_mut[4];
                    DraftDist dd_a1 = all_dd_mut[6];
                    tid_ptr[3] = a0;    skip_expand[3] = 1;
                    tid_ptr[4] = a0_c1; skip_expand[4] = 1;
                    tid_ptr[5] = a1;    skip_expand[5] = 1;
                    tid_ptr[6] = a1_c1; skip_expand[6] = 1;
                    tid_ptr[7] = a2;    skip_expand[7] = 1;
                    all_dd_mut[3] = dd_a0;
                    all_dd_mut[5] = dd_a1;
                    exp_start_d = 16;
                } else if (best == 9) {
                    linear_fast = true; M = 4;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 10) {
                    M = 4;
                    const int tm4rf[4] = {-1, 0, 1, 0};
                    std::memcpy(parents, tm4rf, sizeof(tm4rf));
                    tid_ptr[3] = a0; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 11) {
                    M = 4;
                    const int tm4df[4] = {-1, 0, 1, 1};
                    std::memcpy(parents, tm4df, sizeof(tm4df));
                    tid_ptr[3] = a1_0; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 12) {
                    M = 4;
                    const int tm4w[4] = {-1, 0, 0, 0};
                    std::memcpy(parents, tm4w, sizeof(tm4w));
                    tid_ptr[2] = a0; skip_expand[2] = 1;
                    tid_ptr[3] = a1; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 13) {
                    M = 4;
                    const int tm4rf12[4] = {-1, 0, 0, 2};
                    std::memcpy(parents, tm4rf12, sizeof(tm4rf12));
                    tid_ptr[2] = a0;    skip_expand[2] = 1;
                    tid_ptr[3] = a0_c1; skip_expand[3] = 1;
                    all_dd_mut[2] = all_dd_mut[4];
                    exp_start_d = 16;
                } else if (best == 14) {
                    linear_fast = true; M = 2;
                    parents[0] = -1; parents[1] = 0;
                    exp_start_d = 16;
                } else if (best == 15) {
                    linear_fast = true; M = 3;
                    parents[0] = -1; parents[1] = 0; parents[2] = 1;
                    exp_start_d = 16;
                } else if (best == 16) {
                    M = 3;
                    parents[0] = -1; parents[1] = 0; parents[2] = 0;
                    tid_ptr[2] = a0; skip_expand[2] = 1;
                    exp_start_d = 16;
                } else if (best == 17) {
                    linear_fast = true; M = 5;
                    for (int i = 0; i < 5; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 18) {
                    M = 5;
                    const int tm5rf31[5] = {-1, 0, 1, 2, 0};
                    std::memcpy(parents, tm5rf31, sizeof(tm5rf31));
                    tid_ptr[4] = a0; skip_expand[4] = 1;
                    exp_start_d = 2;
                } else {
                    M = 5;
                    const int tm5rf22[5] = {-1, 0, 1, 0, 3};
                    std::memcpy(parents, tm5rf22, sizeof(tm5rf22));
                    tid_ptr[3] = a0; skip_expand[3] = 1;
                    if (tri_probe) {
                        tid_ptr[4] = a0_c1; skip_expand[4] = 1;
                        all_dd_mut[3] = all_dd_mut[4];
                        exp_start_d = 16;
                    } else {
                        exp_start_d = 1;
                    }
                }
            }

            // Verify stage. The remaining tree expansion goes in cb2a. cb2_pre is committed as cb2 when its M and
            // tree flag match the chosen topology; otherwise cb2 is encoded here.
            double prof_cb2a_gpu = 0.0, prof_cb2b_gpu = 0.0;
            const bool need_expand = (!used_pld || do_hybrid_pld) && (exp_start_d < 16);
            id<MTLCommandBuffer> cb2a = nil;
            if (need_expand) {
                cb2a = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2a = [cb2a computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_mtp_tree_expand(enc2a, parents, M, pre_draft_mtp_pos, is_greedy, draft_temp, scfg_topk, draft_top_p,
                                       cb2a_seed, skip_expand, exp_start_d, 16, exp_kv_cur, exp_kv_slot, exp_kv_mask, false, exp_hid_alias);
                [enc2a endEncoding];
                [cb2a commit];
            }
            TreeParams final_tp{};
            if (!linear_fast) {
                final_tp = make_tree_params(parents, M, static_cast<uint32_t>(pre_pos));
            }
            const bool pre_uses_wy = (pre_M <= 8 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                      buf_rec_wy_k_[0] != nil && buf_gdn_tree_wy_params_ != nil &&
                                      pso_gdn_tree_wy_verify_m8_ != nil && gdn_exec_.pso_tree_wy_commit() != nil);
            const bool pre_hit = (cb2_pre != nil) && (M == pre_M) && ((!linear_fast) == pre_tree) &&
                                 (!pre_tree || pre_uses_wy || final_tp.pad0 <= 2u);
            id<MTLCommandBuffer> cb2 = nil;
            if (pre_hit) {
                if (pre_tree) {
                    std::memcpy([(id<MTLBuffer>)buf_tree_params_ contents], &final_tp, sizeof(final_tp));
                    if (pre_uses_wy && buf_gdn_tree_wy_params_ != nil) {
                        GdnTreeWyParams wy_p{};
                        wy_p.M        = static_cast<uint32_t>(M);
                        wy_p.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
                        wy_p.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
                        wy_p.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
                        wy_p.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
                        wy_p.v_stride = static_cast<uint32_t>(lin_conv_dim_);
                        wy_p.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
                        for (int t = 0; t < 8; ++t) {
                            wy_p.parent[t] = final_tp.parent[t];
                            wy_p.mask[t]   = 0u;
                        }
                        std::memcpy([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], &wy_p, sizeof(wy_p));
                    }
                    uint32_t mn_qp = 0u, mx_kv = 0u;
                    fill_dag_masks_from_tree(final_tp, reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]), mn_qp, mx_kv);
                }
                cb2 = cb2_pre;
                [cb2 commit];
            } else {
                if (cb2_pre != nil) {
                    rec_slot_ = saved_rec_slot;
                    pending_replay_m_ = saved_pending_replay_m;
                    rec_slot_used_wy_[0] = saved_rec_wy0;
                    rec_slot_used_wy_[1] = saved_rec_wy1;
                }
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!linear_fast) cur_tree_ = final_tp;
                encode_chunk(enc2, M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             -1, 0, compact_s);
                cur_tree_ = TreeParams{};
                [enc2 endEncoding];
                [cb2 commit];
            }
            last_t7_m_ = M;
            last_t7_tree_ = !linear_fast;
            [cb2 waitUntilCompleted];
            if ((cb2a && cb2a.error) || cb2.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                if (saved_pending_replay_m > 0) {
                    // cb1 already synced the MTP KV and compacted the path; only the GDN replay is still pending.
                    pending_sync_ = true;
                    pending_seed_first_ = false;
                    pending_feed_count_ = 0;
                    pending_mtp_pos_ = mtp_pos_;
                    pending_path_noncontig_ = false;
                }
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                if (cb2a && cb2a.error) throw std::runtime_error(std::string("Metal MTP expand error: ") + [[cb2a.error localizedDescription] UTF8String]);
                throw std::runtime_error(std::string("Metal MTP verify error: ") + [[cb2.error localizedDescription] UTF8String]);
            }

            // Update ema_cb2_ms_, the non-attention time of the verify command buffer, normalised to M=8.
            const double cb2_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
            if (cb2_ms > 2.0 && cb2_ms < 500.0 && M >= 2 && M <= 8) {
                const float bw_s = 546.0f / std::clamp(static_cast<float>(ctx_.estimated_bandwidth_gbs()), 60.0f, 1200.0f);
                const float ms_s = std::clamp(
                    (static_cast<float>(num_layers_) / 64.0f) *
                    (static_cast<float>(hidden_size_) * static_cast<float>(intermediate_size_) / (5120.0f * 17408.0f)),
                    0.05f, 4.0f);
                const float base_only = ((M == 2) ? 34.4f : ((M == 3) ? 38.0f : ((M <= 4) ? 39.9f : 41.9f))) * ms_s * bw_s;
                const float prior_bm  = ((M == 2) ? 35.3f : ((M == 3) ? 38.9f : ((M <= 4) ? 40.8f : 42.9f))) * ms_s * bw_s;
                const float prior_m8  = 42.9f * ms_s * bw_s;
                const float est_tot   = static_cast<float>(estimate_verify_ms(M, /*is_wide=*/false));
                const float est_a     = std::max(0.0f, est_tot - base_only);
                const float obs_raw   = (static_cast<float>(cb2_ms) - est_a) * (prior_m8 / std::max(prior_bm, 1.0f));
                const float obs = std::clamp(obs_raw, 0.70f * prior_m8, 1.50f * prior_m8);
                const float cur = (ema_cb2_ms_ > 0.0f) ? ema_cb2_ms_ : prior_m8;
                ema_cb2_ms_ = 0.85f * cur + 0.15f * obs;
            }

            if (mometal_profile_enabled()) {
                if (cb2a) prof_cb2a_gpu = (cb2a.GPUEndTime - cb2a.GPUStartTime) * 1000.0;
                prof_cb2b_gpu = cb2_ms;
                const uint32_t* pr0 = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
                int tgt0 = static_cast<int>(pr0[0]);
                int hit_rank = (tgt0 == c0) ? 0 : ((ac0 >= 1u && tgt0 == a0) ? 1 : ((ac0 >= 2u && tgt0 == a1) ? 2 : ((ac0 >= 3u && tgt0 == static_cast<int>(d0.alt_id[2])) ? 3 : -1)));
                std::fprintf(stderr, "[mtp_prof] pos=%d M=%d lin=%d pld=%d pre=%d q0=%.3f p0a0=%.3f p0a1=%.3f q1=%.3f ema=%.3f hit0=%d cb2a=%.2f cb2b=%.2f\n",
                             pre_pos, M, linear_fast ? 1 : 0, used_pld ? 1 : 0, pre_hit ? 1 : 0, q0, p0_a0, p0_a1, q1, mtp_alpha_ema_, hit_rank, prof_cb2a_gpu, prof_cb2b_gpu);
            }
        }
    }

    // Tree verification. Greedy accepts the child equal to the target argmax; sampling uses verify_tree_node_dist.
    int children[16][4];
    int n_child[16] = {};
    for (int t = 1; t < M; ++t) {
        int p = parents[t];
        if (p >= 0 && n_child[p] < 4) children[p][n_child[p]++] = t;
    }

    const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
    const LogitCand* all_cands = compactor_.cands_host();
    const uint32_t* cand_cnts = compactor_.counts_host();
    const DraftDist* draft_dists = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
    auto lazy_row_logits = [&](int row_idx) -> const float* {
        if (v_margin > 0.0f && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= MAX_VERIFY_CANDS) return nullptr;
        return read_private_verify_row(buf_mtp_logits_, static_cast<uint32_t>(row_idx));
    };

    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    uint32_t win_path[16];
    int win_len = 0;
    win_path[win_len++] = 0u;
    int cur = 0;
    int accepted = 0;
    int bonus_tok = 0;

    while (true) {
        int nc = n_child[cur];
        if (nc == 0) {
            if (is_greedy) {
                bonus_tok = static_cast<int>(preds[cur]);
            } else {
                const float* row_lg = lazy_row_logits(cur);
                const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
                bonus_tok = sampler->sample_from_cands(row_cands, cand_cnts[cur], MAX_VERIFY_CANDS, row_lg, vocab_size_);
            }
            out_tokens.push_back(bonus_tok);
            break;
        }

        int ch_toks[4];
        for (int b = 0; b < nc; ++b) ch_toks[b] = tid_ptr[children[cur][b]];

        if (is_greedy) {
            int target_tok = static_cast<int>(preds[cur]);
            int hit = -1;
            for (int b = 0; b < nc; ++b) {
                if (ch_toks[b] == target_tok) { hit = b; break; }
            }
            if (hit >= 0) {
                if (is_eos_token(target_tok)) {
                    // EOS inside the batch: emit it as the final, uncommitted token, so no state follows EOS.
                    bonus_tok = target_tok;
                    out_tokens.push_back(bonus_tok);
                    break;
                }
                int nxt = children[cur][hit];
                out_tokens.push_back(target_tok);
                win_path[win_len++] = static_cast<uint32_t>(nxt);
                ++accepted;
                cur = nxt;
            } else {
                bonus_tok = target_tok;
                out_tokens.push_back(bonus_tok);
                break;
            }
        } else {
            const float* row_lg = lazy_row_logits(cur);
            const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
            const DraftDist* dd0 = (prefilled[children[cur][0]] == 0) ? &draft_dists[cur] : nullptr;
            int chosen_b = -1;
            int tok = sampler->verify_tree_node_dist(
                row_cands, cand_cnts[cur], MAX_VERIFY_CANDS, row_lg, vocab_size_,
                ch_toks, nc, dd0, chosen_b
            );
            if (chosen_b >= 0) {
                if (is_eos_token(ch_toks[chosen_b])) {
                    bonus_tok = ch_toks[chosen_b];
                    out_tokens.push_back(bonus_tok);
                    break;
                }
                int nxt = children[cur][chosen_b];
                out_tokens.push_back(ch_toks[chosen_b]);
                sampler->observe(ch_toks[chosen_b]);
                win_path[win_len++] = static_cast<uint32_t>(nxt);
                ++accepted;
                cur = nxt;
            } else {
                bonus_tok = tok;
                out_tokens.push_back(bonus_tok);
                break;
            }
        }
    }

    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);
    if (!used_pld) {
        int ndepth[16] = {};
        int max_d = 1;
        for (int t = 1; t < M; ++t) {
            ndepth[t] = (parents[t] >= 0) ? (ndepth[parents[t]] + 1) : 1;
            if (ndepth[t] > max_d) max_d = ndepth[t];
        }
        update_mtp_depth_ema(accepted, max_d);
    }

    pos_ = pre_pos + win_len;
    int win_toks[16] = {};
    for (int j = 0; j < win_len; ++j) {
        win_toks[j] = tid_ptr[win_path[j]];
        push_history_token(win_toks[j]);
    }

    bool is_contig = true;
    for (int j = 0; j < win_len; ++j) {
        if (win_path[j] != static_cast<uint32_t>(j)) { is_contig = false; break; }
    }
    if (is_contig) {
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, win_toks, win_len, rope_delta_, active_img_sig_);
        sync_page_table_gpu();
    } else {
        for (int j = 0; j < win_len; ++j) pending_win_tokens_[j] = win_toks[j];
    }

    // The GDN state of the win_len accepted tokens is replayed inside the next round's verify pass.
    pending_replay_m_ = win_len;

    pending_sync_ = true;
    pending_path_noncontig_ = !is_contig;
    pending_kv_pre_pos_ = pre_pos;
    pending_path_len_ = static_cast<uint32_t>(win_len);
    for (int j = 0; j < win_len; ++j) pending_path_[j] = win_path[j];
    pending_seed_first_ = false;
    pending_mtp_pos_ = pre_draft_mtp_pos;
    pending_feed_count_ = win_len;
    pending_feed_off_ = 0;
    for (int j = 0; j < accepted; ++j) pending_feed_tokens_[j] = tid_ptr[win_path[j + 1]];
    pending_feed_tokens_[accepted] = bonus_tok;

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = accepted + 1;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = M - 1;
        stats->pld_hits = used_pld ? 1 : 0;
    }
}

void Qwen38Model::encode_dflash_capture(
    id enc_id, id src_hid_buf, int src_row_off, int dst_row_off, int n_rows, int slot_idx
) {
    if (n_rows <= 0 || slot_idx < 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const DFlashConfig& dcfg = dflash_->config();
    DFlashCaptureParams cp{
        static_cast<uint32_t>(n_rows),
        static_cast<uint32_t>(hidden_size_),
        static_cast<uint32_t>(dcfg.target_layer_ids.size()),
        static_cast<uint32_t>(slot_idx),
        static_cast<uint32_t>(src_row_off),
        static_cast<uint32_t>(dst_row_off)
    };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.capture];
    bind_buffers(enc, {src_hid_buf, buf_df_capture_});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(ceil_div(cp.D, 4u), cp.M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_dflash_context_commit(id enc_id, int cap_row_off, int n_rows, int pos_start,
                                               int rope_offset_override) {
    if (n_rows <= 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const DFlashConfig& dcfg = dflash_->config();
    const uint32_t H = static_cast<uint32_t>(dcfg.hidden_size);
    const uint32_t Hkv = static_cast<uint32_t>(dcfg.num_kv_heads);
    const uint32_t D_h = static_cast<uint32_t>(dcfg.head_dim);
    const uint32_t win = static_cast<uint32_t>(dcfg.sliding_window);
    const int eff_rope_offset = (rope_offset_override == INT_MIN) ? rope_delta_ : rope_offset_override;
    const size_t n_tgt = dcfg.target_layer_ids.size();
    const Q4Weight fc_w = as_q4(dflash_->fc());
    const TensorView& hnorm = dflash_->hidden_norm();

    int done = 0;
    while (done < n_rows) {
        const int sub = std::min(n_rows - done, static_cast<int>(c_attn_));
        const uint32_t sub_u = static_cast<uint32_t>(sub);
        const size_t cap_off = static_cast<size_t>(cap_row_off + done) * n_tgt * hidden_size_ * sizeof(uint16_t);

        // fc over the captured target-layer hiddens, then RMSNorm into buf_normed_ (FP16 [sub, hidden]).
        // For sub <= 8 the fc runs split-K. Its reduce and norm (dflash_sk_reduce_sq_p1 and
        // dflash_rmsnorm_apply_f16) use buf_qkv_ and buf_df_o_ as scratch and leave buf_df_h_ untouched.
        const bool can_df_sk_mt =
            (df_pso_.sk_sq_fc != nil && df_pso_.rms_apply != nil &&
             [(id<MTLBuffer>)buf_qkv_ length] >= static_cast<size_t>(sub_u) * H * sizeof(float) &&
             [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(sub_u, H));
        if (sub_u <= 8u && fc_w.out_dim == static_cast<uint32_t>(hidden_size_) && fc_w.in_dim >= 6144u &&
            (can_df_sk_mt || df_pso_.sk_rmsnorm_fc != nil)) {
            const uint32_t sk = (sub_u == 1u) ? 2u : ((fc_w.in_dim >= 12288u) ? 8u : 2u);
            QmmSkParams sp{sub_u, fc_w.out_dim, fc_w.in_dim, 0u, sk};
            if (sub_u == 1u) {
                id sk_pso = lin_pso(fc_w, mi::LIN1_P);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)sk_pso];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {buf_df_capture_, cap_off}, buf_sk_part_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(fc_w.out_dim, 8u), 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                id sk_pso = lin_pso(fc_w, sk == 8u ? mi::LIN8_P8 : mi::LIN8_P);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)sk_pso];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {buf_df_capture_, cap_off}, buf_sk_part_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(fc_w.out_dim, 32u), 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            if (can_df_sk_mt) {
                dflash_->encode_sk_reduce_rmsnorm(
                    enc, (sk == 2u ? df_pso_.sk_sq_2 : df_pso_.sk_sq_fc),
                    df_pso_.rms_apply,
                    hnorm, buf_sk_part_, 0, buf_qkv_, 0, buf_df_o_, 0, buf_normed_, 0, sub_u, sk);
            } else {
                DFlashSkNormParams snp{sub_u, H, sk, dcfg.rms_eps};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(sk == 2u ? df_pso_.sk_rmsnorm_2 : df_pso_.sk_rmsnorm_fc)];
                bind_buffers(enc, {buf_sk_part_, hnorm, buf_normed_});
                [enc setBytes:&snp length:sizeof(snp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(sub_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            encode_qmm_q4_f16x(enc, fc_w, buf_df_capture_, cap_off, buf_qkv_, 0, sub_u, false);
            barrier();

            DFlashNormParams np{sub_u, H, dcfg.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.rmsnorm];
            bind_buffers(enc, {buf_qkv_, hnorm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // Project the context K/V of every DFlash layer, apply k_norm and RoPE, and write the FP16 ring. When
        // they fit, all layers go into disjoint slices of buf_qkv_ (K) and buf_z_ (V), so one barrier follows
        // the projections and one the ring writes. Neither buffer overlaps buf_normed_ in scratch_heap_.
        DFlashKvWriteParams kp{
            sub_u, Hkv, D_h, static_cast<uint32_t>(pos_start + done), win, dcfg.rope_theta, dcfg.rms_eps, eff_rope_offset
        };
        const size_t kv_slice_bytes = static_cast<size_t>(sub_u) * Hkv * D_h * sizeof(float);
        const size_t total_kv_bytes = kv_slice_bytes * static_cast<size_t>(dcfg.num_layers);
        const bool can_batch_kv =
            (H < 6144u) &&
            (total_kv_bytes <= [(id<MTLBuffer>)buf_qkv_ length]) &&
            (total_kv_bytes <= [(id<MTLBuffer>)buf_z_ length]);
        if (can_batch_kv) {
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                const size_t off = static_cast<size_t>(l) * kv_slice_bytes;
                encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_normed_, 0, buf_qkv_, off, sub_u, false);
                encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_normed_, 0, buf_z_,   off, sub_u, false);
            }
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.kv_write];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                const size_t off = static_cast<size_t>(l) * kv_slice_bytes;
                bind_buffers(enc, {{buf_qkv_, off}, {buf_z_, off}, dl.k_norm, df_k_cache_[l], df_v_cache_[l]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub_u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            barrier();
        } else {
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                if (sub_u <= 8u && df_pso_.kv_fused != nil &&
                    dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u && dl.v_proj.in_dim == dl.k_proj.in_dim) {
                    dflash_->encode_qkv_fused(enc, df_pso_.kv_fused, nullptr, dl.k_proj, dl.v_proj,
                                              buf_normed_, 0, nil, 0, buf_k_, 0, buf_v_, 0, sub_u);
                } else {
                    encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_normed_, 0, buf_k_, 0, sub_u, false);
                    encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_normed_, 0, buf_v_, 0, sub_u, false);
                    barrier();
                }

                [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.kv_write];
                bind_buffers(enc, {buf_k_, buf_v_, dl.k_norm, df_k_cache_[l], df_v_cache_[l]});
                [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub_u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            }
        }
        done += sub;
    }
}

void Qwen38Model::encode_dflash_context_commit_mrope(
    id enc_id, int cap_row_off, int n_rows, int pos_start, const int* pos3d_cap, int end_rope_delta
) {
    if (n_rows <= 0) return;
    if (!pos3d_cap) {
        encode_dflash_context_commit(enc_id, cap_row_off, n_rows, pos_start);
        return;
    }
    // Splits the captured rows into runs with a constant rope_offset = pos3d_t - pos. Text tokens get the
    // M-RoPE temporal position that decode uses (pos + rope_delta_). An image span takes the offset of the
    // text run after it, so its positions keep increasing.
    int r = 0;
    while (r < n_rows) {
        const int t_r = pos3d_cap[static_cast<size_t>(r) * 3 + 0];
        const int d_r = t_r - (pos_start + r);
        // An image span is a run of tokens that share the temporal coordinate t_r.
        if (r + 1 < n_rows && pos3d_cap[static_cast<size_t>(r + 1) * 3 + 0] == t_r) {
            int end_img = r + 1;
            while (end_img < n_rows && pos3d_cap[static_cast<size_t>(end_img) * 3 + 0] == t_r) {
                ++end_img;
            }
            const int img_delta = (end_img < n_rows)
                ? (pos3d_cap[static_cast<size_t>(end_img) * 3 + 0] - (pos_start + end_img))
                : end_rope_delta;
            // Fold the following text run that has the same img_delta into this commit call.
            int end_run = end_img;
            while (end_run < n_rows) {
                const int tr = pos3d_cap[static_cast<size_t>(end_run) * 3 + 0];
                if (end_run + 1 < n_rows && pos3d_cap[static_cast<size_t>(end_run + 1) * 3 + 0] == tr) break;
                if (tr - (pos_start + end_run) != img_delta) break;
                ++end_run;
            }
            encode_dflash_context_commit(enc_id, cap_row_off + r, end_run - r, pos_start + r, img_delta);
            r = end_run;
        } else {
            int end_txt = r + 1;
            while (end_txt < n_rows) {
                const int tr = pos3d_cap[static_cast<size_t>(end_txt) * 3 + 0];
                if (end_txt + 1 < n_rows && pos3d_cap[static_cast<size_t>(end_txt + 1) * 3 + 0] == tr) break;
                if (tr - (pos_start + end_txt) != d_r) break;
                ++end_txt;
            }
            encode_dflash_context_commit(enc_id, cap_row_off + r, end_txt - r, pos_start + r, d_r);
            r = end_txt;
        }
    }
}

void Qwen38Model::encode_dflash_draft_step(id enc_id, int start_pos) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const DFlashConfig& dcfg = dflash_->config();
    const uint32_t B   = static_cast<uint32_t>(dcfg.block_size);
    const uint32_t P   = B - 1u;
    const uint32_t H   = static_cast<uint32_t>(dcfg.hidden_size);
    const uint32_t Hq  = static_cast<uint32_t>(dcfg.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(dcfg.num_kv_heads);
    const uint32_t D_h = static_cast<uint32_t>(dcfg.head_dim);
    const uint32_t gs  = static_cast<uint32_t>(dcfg.conv_group_size);
    const uint32_t win = static_cast<uint32_t>(dcfg.sliding_window);
    const float eps    = dcfg.rms_eps;

    // 0. Commit the context rows deferred from the previous step, in this command buffer.
    if (df_pending_commit_ > 0) {
        encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
        df_kv_len_ = df_pending_pos_ + df_pending_commit_;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
    }

    // 1. Embed [anchor_id, MASK ...] with the target's embed_tokens_ into buf_df_h_ (FP32 [B, H]).
    if (!use_cpu_embed_) {
        EmbedParams ep{B, H, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_df_ids_, buf_df_h_});
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const int valid_ctx    = std::max(0, df_kv_len_ - df_ring_valid_from_);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, dcfg.sliding_window));
    const uint32_t df_gqa  = Hq / std::max(1u, Hkv);
    const uint32_t num_splits = choose_split_kv(
        eff_ctx + B, B, Hq, Hkv, D_h, 0u,
        static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
        ctx_.estimated_bandwidth_gbs(),
        static_cast<uint32_t>(max_split_slots_));
    const DFlashNormParams np_b{B, H, eps};
    const DFlashConvParams cp_prep{B, H, gs, 0u};
    const uint32_t conv_prep_x = ((H & 3u) == 0u && (gs & 3u) == 0u) ? (H >> 2u) : H;
    const DFlashConvNormParams cnp_mid{B, H, gs, 1u, 0u, eps};
    const DFlashConvNormParams cnp_fin{B, H, gs, 1u, 1u, eps};
    const DFlashQkvPrepParams qkvp{B, Hq, Hkv, D_h, static_cast<uint32_t>(start_pos), dcfg.rope_theta, eps, rope_delta_};
    UnifiedAttnParams df_up{};
    df_up.Q_batch       = B;
    df_up.kv_len        = static_cast<uint32_t>(df_kv_len_);
    df_up.q_start_pos   = static_cast<uint32_t>(start_pos);
    df_up.num_splits    = num_splits;
    df_up.scale_log2    = (1.0f / std::sqrt(static_cast<float>(dcfg.head_dim))) * 1.4426950408889634f;
    df_up.window_size   = win;
    // With mask_mode == 2, sink_tokens carries df_ring_valid_from_, so ring slots that were not written
    // (for example after a restore) are not attended.
    df_up.sink_tokens   = static_cast<uint32_t>(std::max(0, df_ring_valid_from_));
    df_up.ring_capacity = win;
    df_up.mask_mode     = 2u;
    df_up.mask_base_pos = static_cast<uint32_t>(start_pos);
    df_up.min_q_pos     = static_cast<uint32_t>(start_pos);
    df_up.max_q_pos     = static_cast<uint32_t>(start_pos) + B - 1u;
    df_up.num_q_heads   = Hq;
    df_up.num_kv_heads  = Hkv;
    df_up.head_dim      = D_h;
    df_up.flags         = UATTN_FLAG_OUT_F16 | UATTN_FLAG_Q_HALF_H8;

    // 2. DFlash decoder layers. Only the layer-0 input norm is a separate dispatch: the post-attention norms,
    //    the later input norms and the final norm are fused into the conv-finish kernels.
    if (dcfg.num_layers > 0) {
        const DFlashLayerWeights& dl0 = dflash_->layer(0);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.rmsnorm];
        bind_buffers(enc, {buf_df_h_, dl0.input_layernorm, buf_df_x_});
        [enc setBytes:&np_b length:sizeof(np_b) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const uint32_t conv_G = (gs > 0u) ? (H / gs) : 0u;
    const bool can_df_kp_conv =
        (df_pso_.kp_conv != nil && B >= 1u && B <= 8u &&
         dcfg.conv_kernel_size == 2 && conv_G > 0u && (H % gs) == 0u);
    const bool can_df_qkv = (df_pso_.qkv_fused != nil);
    const bool can_df_oproj_conv =
        (df_pso_.oproj_conv != nil && df_pso_.rms_apply != nil &&
         B >= 1u && B <= 8u && dcfg.conv_kernel_size == 2 &&
         [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(B, H));
    const bool can_df_sk_conv =
        (df_pso_.sk_conv_add != nil && df_pso_.rms_apply != nil &&
         B >= 1u && B <= 8u && dcfg.conv_kernel_size == 2 &&
         [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(B, H));

    for (int l = 0; l < dcfg.num_layers; ++l) {
        const DFlashLayerWeights& dl = dflash_->layer(l);

        // 2a. attn_conv kernel projection and conv prepare, into buf_df_dyn_ and buf_df_x2_.
        if (can_df_kp_conv && dl.attn_kernel_proj.out_dim == 4u * conv_G && dl.attn_kernel_proj.in_dim == H) {
            dflash_->encode_kernel_proj_conv_prep(
                enc, df_pso_.kp_conv, dl.attn_kernel_proj, dl.attn_base_kernel,
                buf_df_x_, 0, buf_df_dyn_, 0, buf_df_x2_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.attn_kernel_proj), buf_df_x_, 0, buf_df_dyn_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.conv_prep];
            bind_buffers(enc, {buf_df_x_, buf_df_dyn_, dl.attn_base_kernel, buf_df_x2_});
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(conv_prep_x, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2b. Q, K and V projections, then q_norm, k_norm and RoPE over the full head dimension.
        if (can_df_qkv && dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u &&
            dl.q_proj.in_dim == dl.k_proj.in_dim && dl.v_proj.in_dim == dl.k_proj.in_dim) {
            dflash_->encode_qkv_fused(
                enc, df_pso_.qkv_fused, &dl.q_proj, dl.k_proj, dl.v_proj,
                buf_df_x2_, 0, buf_q_, 0, buf_k_, 0, buf_v_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.q_proj), buf_df_x2_, 0, buf_q_, 0, B, false);
            encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_df_x2_, 0, buf_k_, 0, B, false);
            encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_df_x2_, 0, buf_v_, 0, B, false);
            barrier();
        }

        [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.qkv_prep];
        bind_buffers(enc, {buf_q_, buf_k_, buf_v_, dl.q_norm, dl.k_norm, buf_df_q_h_, buf_df_kn_, buf_df_vn_});
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        // 2c. Bidirectional sliding-window attention over the ring and the block rows. The block rows are read
        //     from buf_df_kn_ and buf_df_vn_ and are not written to the ring.
        {
            const uint32_t df_n_qtiles = ceil_div(B * df_gqa, 16u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.attn_p1];
            bind_buffers(enc, {buf_df_q_h_, df_k_cache_[l], df_v_cache_[l], buf_dummy_, buf_dummy_, buf_dummy_});
            [enc setBuffer:(id<MTLBuffer>)((num_splits == 1u) ? buf_df_attn_out_ : buf_split_o_) offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)((num_splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
            [enc setBytes:&df_up length:sizeof(df_up) atIndex:8];
            bind_buffers(enc, {buf_dummy_, buf_dummy_, buf_dummy_, buf_df_kn_, buf_df_vn_}, 9);
            [enc dispatchThreadgroups:MTLSizeMake(df_n_qtiles, Hkv, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (num_splits > 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.attn_p2];
                bind_buffers(enc, {buf_split_o_, buf_split_m_, buf_dummy_, buf_df_attn_out_});
                [enc setBytes:&df_up length:sizeof(df_up) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            }
        }

        // 2d. o_proj, attn_conv finish, residual add into buf_df_h_, then post_attention_layernorm into buf_df_x_.
        if (can_df_oproj_conv && dl.o_proj.out_dim == H && dl.o_proj.in_dim > 0u && (dl.o_proj.in_dim & 63u) == 0u) {
            dflash_->encode_o_proj_conv_fin_norm(
                enc, df_pso_.oproj_conv, df_pso_.rms_apply,
                dl.o_proj, dl.attn_base_kernel, dl.post_attention_layernorm,
                buf_df_attn_out_, 0, buf_df_dyn_, 0, buf_df_h_, 0,
                buf_df_o_, 0, buf_df_x_, 0, B, 0u);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.o_proj), buf_df_attn_out_, 0, buf_df_o_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.conv_fin_norm];
            bind_buffers(enc, {buf_df_o_, buf_df_dyn_, dl.attn_base_kernel, buf_df_h_, dl.post_attention_layernorm,
                               buf_df_x_});
            [enc setBytes:&cnp_mid length:sizeof(cnp_mid) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2e. mlp_conv kernel projection and conv prepare, into buf_df_dyn_ and buf_df_x2_.
        if (can_df_kp_conv && dl.mlp_kernel_proj.out_dim == 4u * conv_G && dl.mlp_kernel_proj.in_dim == H) {
            dflash_->encode_kernel_proj_conv_prep(
                enc, df_pso_.kp_conv, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                buf_df_x_, 0, buf_df_dyn_, 0, buf_df_x2_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.mlp_kernel_proj), buf_df_x_, 0, buf_df_dyn_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.conv_prep];
            bind_buffers(enc, {buf_df_x_, buf_df_dyn_, dl.mlp_base_kernel, buf_df_x2_});
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(conv_prep_x, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2f. SwiGLU, down_proj (split-K when it fits), then mlp_conv finish, residual add and the next norm.
        encode_swiglu(enc, as_q4(dl.gate_proj), as_q4(dl.up_proj), buf_df_x2_, 0, buf_mlp_gate_, B, /*rows8=*/true);
        barrier();

        const bool is_last_df = (l + 1 == dcfg.num_layers);
        const TensorView& next_norm_w = is_last_df ? dflash_->norm() : dflash_->layer(l + 1).input_layernorm;
        if (B >= 2u && B <= 8u && dl.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) &&
            dl.down_proj.in_dim >= 6144u && (can_df_sk_conv || df_pso_.sk_conv_fin_norm != nil)) {
            const uint32_t sk = (dl.down_proj.in_dim >= 12288u) ? 8u : 2u;
            QmmSkParams sp{B, dl.down_proj.out_dim, dl.down_proj.in_dim, 0u, sk};
            id dn_sk_pso = lin_pso(as_q4(dl.down_proj), sk == 8u ? mi::LIN8_P8 : mi::LIN8_P);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)dn_sk_pso];
            bind_buffers(enc, {dl.down_proj.w, dl.down_proj.s, dl.down_proj.b, buf_mlp_gate_, buf_sk_part_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(dl.down_proj.out_dim, 32u), 1, sk)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (can_df_sk_conv) {
                dflash_->encode_sk_reduce_conv_fin_norm(
                    enc, df_pso_.sk_conv_add, df_pso_.rms_apply,
                    dl.mlp_base_kernel, next_norm_w,
                    buf_sk_part_, 0, buf_df_dyn_, 0, buf_df_h_, 0,
                    buf_df_o_, 0, buf_df_x_, 0, B, sk, is_last_df ? 1u : 0u);
            } else {
                DFlashSkConvNormParams scnp{B, H, gs, 1u, is_last_df ? 1u : 0u, sk, eps};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.sk_conv_fin_norm];
                bind_buffers(enc, {buf_sk_part_, buf_df_dyn_, dl.mlp_base_kernel, buf_df_h_, next_norm_w, buf_df_x_});
                [enc setBytes:&scnp length:sizeof(scnp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.down_proj), buf_mlp_gate_, 0, buf_df_o_, 0, B, false);
            barrier();

            const DFlashConvNormParams& cnp_use = is_last_df ? cnp_fin : cnp_mid;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.conv_fin_norm];
            bind_buffers(enc, {buf_df_o_, buf_df_dyn_, dl.mlp_base_kernel, buf_df_h_, next_norm_w, buf_df_x_});
            [enc setBytes:&cnp_use length:sizeof(cnp_use) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    // 3. Selector hidden_proj, then the Q4 lm_head over the draft vocabulary with top-k selection (df_sel_top_k_).
    if (dcfg.num_layers == 0) {
        const TensorView& fnorm = dflash_->norm();
        DFlashNormParams np_p{P, H, eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.rmsnorm];
        bind_buffers(enc, {{buf_df_h_, static_cast<size_t>(H) * sizeof(float)}, fnorm, buf_df_x_});
        [enc setBytes:&np_p length:sizeof(np_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    {
        const TensorView& hp = dflash_->selector_hidden_proj();
        DFlashHiddenProjParams hpp{P, static_cast<uint32_t>(dcfg.selector_rank), H};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.hidden_proj];
        bind_buffers(enc, {buf_df_x_, hp, buf_df_sel_h_});
        [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(hpp.R, 4u), ceil_div(P, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // A draft vocabulary smaller than the full one goes through the row map; the full vocabulary needs no map.
    const uint32_t v_full = static_cast<uint32_t>(vocab_size_);
    const uint32_t rmap_cap_base = std::min<uint32_t>(draft_row_map_cap_, v_full);
    if (buf_draft_row_map_ != nil && draft_vocab_size_ < v_full &&
        draft_vocab_size_ <= rmap_cap_base && draft_vocab_size_ > draft_vbase_) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    const bool use_rmap = (buf_draft_row_map_ != nil &&
                           draft_vocab_size_ < v_full &&
                           draft_vocab_size_ <= draft_vbase_ && draft_row_count_ > 0u);
    if (!use_rmap && bs_enabled_ && bitscreen_.ready()) {
        // Full-vocab (248k) multilingual DFlash drafting via unified BitScreen top-K head.
        bitscreen_.encode_topk(enc, buf_df_x_,
                               lm_head_.w.buffer, lm_head_.w.offset,
                               lm_head_.s.buffer, lm_head_.s.offset,
                               lm_head_.b.buffer, lm_head_.b.offset,
                               P, /*use_small=*/false, bs_extra_count_, df_sel_top_k_, buf_df_topk_out_);
        return;
    }
    DFlashGpuLmHeadArgs lha{};
    lha.x_f16_buf       = buf_df_x_;
    lha.row_map_buf     = use_rmap ? buf_draft_row_map_ : nil;
    lha.logits_buf      = buf_mtp_logits_;
    lha.part_cands_buf  = buf_df_topk_part_;
    lha.out_cands_buf   = buf_df_topk_out_;
    lha.num_rows        = P;
    lha.v_eff           = use_rmap
        ? draft_row_count_
        : std::min<uint32_t>(draft_vocab_size_, static_cast<uint32_t>(vocab_size_));
    lha.max_part_chunks = std::max<uint32_t>(256u, ceil_div(static_cast<uint32_t>(vocab_size_), 2048u));
    lha.top_k           = df_sel_top_k_;
    if (df_pso_.lmh_topk_p1 != nil) {
        dflash_->encode_lmhead_topk(enc, df_pso_.lmh_topk_p1, df_pso_.topk_p2,
                                    lm_head_.w, lm_head_.s, lm_head_.b, lha, ctx_.estimated_gpu_cores());
    } else {
        dflash_->encode_lmhead_topk_fast(enc, df_pso_.lmh_q4, df_pso_.topk_p1_idx, df_pso_.topk_p2,
                                         lm_head_.w, lm_head_.s, lm_head_.b, lha);
    }
}

// ============================================================================
// Wide-DAG (M <= 192) verification, with Quest page selection per block of 8 rows
// ============================================================================
void Qwen38Model::ensure_wide_dag_buffers(uint32_t cap_m, bool need_cands, bool need_logits) {
    const uint32_t target_cap = (cap_m <= 64u) ? 64u : ((cap_m <= 128u) ? 128u : WIDE_DAG_MAX_NODES);
    if (wide_rec_cap_ < target_cap) {
        wide_rec_qkv_.resize(static_cast<size_t>(num_layers_), nil);
        wide_rec_a_.resize(static_cast<size_t>(num_layers_), nil);
        wide_rec_b_.resize(static_cast<size_t>(num_layers_), nil);
        for (int i = 0; i < num_layers_; ++i) {
            if (!layers_[i].is_linear) continue;
            wide_rec_qkv_[i] = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_conv_dim_ * sizeof(float));
            wide_rec_a_[i]   = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_num_v_heads_ * sizeof(float));
            wide_rec_b_[i]   = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_num_v_heads_ * sizeof(float));
        }
        wide_rec_cap_ = target_cap;
    }
    if (need_logits && buf_wide_logits_ == nil) {
        buf_wide_logits_ = ctx_.alloc_private(static_cast<size_t>(WIDE_LM_STRIPE) * vocab_size_ * sizeof(float));
    }
    if (buf_wide_am_parts_ == nil) {
        const size_t n_parts_max = std::max<size_t>(128u, ceil_div(static_cast<uint32_t>(vocab_size_), 64u));
        buf_wide_am_parts_ = ctx_.alloc_private(static_cast<size_t>(WIDE_DAG_MAX_NODES) * n_parts_max * 8ull);
    }
    if (buf_wide_argmax_ == nil) {
        buf_wide_argmax_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(uint32_t));
    }
    if (buf_wide_row_max_ == nil) {
        buf_wide_row_max_ = ctx_.alloc_private(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(float));
    }
    if (buf_wide_cnt_ == nil) {
        buf_wide_cnt_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(uint32_t));
    }
    if (need_cands && buf_wide_cands_ == nil) {
        buf_wide_cands_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * MAX_VERIFY_CANDS * sizeof(LogitCand));
    }
    if (sparse_kv_budget_ > 0 && buf_wide_quest_scores_ == nil) {
        constexpr uint32_t MAX_QB = 24u; // ceil_div(192, 8)
        buf_wide_quest_scores_ = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * 7ull * QUEST_SCORE_STRIDE * sizeof(float));
        buf_wide_quest_pages_  = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * QUEST_MAX_ACTIVE_PAGES * sizeof(uint32_t));
        buf_wide_quest_counts_ = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * sizeof(uint32_t));
    }
}

void Qwen38Model::encode_wide_dag_attn_gdn(
    id enc_id, int layer_idx, id hid_buf, const WideDag& dag,
    const HlDfsPlan& hl_plan, int pre_pos, uint32_t min_q_pos, uint32_t max_kv_pos
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const LayerWeights& lw = layers_[layer_idx];
    LayerState& st = states_[layer_idx];
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t M = dag.n_nodes;

    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {hid_buf, lw.input_norm, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    if (!lw.is_linear) {
        // Full-attention layer: Q/K/V projections, tree-RoPE Q and KV prep, Quest when enabled, attention, o_proj.
        encode_qmm_q4_f16x(enc, lw.q_proj, buf_normed_, 0, buf_qkv_, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.k_proj, buf_normed_, 0, buf_k_,   0, M, false);
        encode_qmm_q4_f16x(enc, lw.v_proj, buf_normed_, 0, buf_v_,   0, M, false);
        barrier();

        const uint32_t kv_len = static_cast<uint32_t>(pre_pos + static_cast<int>(M));
        FullAttnParams fp{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(pre_pos), kv_len,
            rope_theta_, rms_eps_, 1.0f / std::sqrt(static_cast<float>(head_dim_)),
            1u, rope_delta_, 0u, 0u
        };
        WideTreeRoPEParams rp{};
        rp.depth_base_pos = static_cast<uint32_t>(pre_pos);
        std::memcpy(rp.depth, dag.depth, sizeof(rp.depth));

        use_kv_slab_resources(enc, layer_idx, /*write=*/true);
        encode_fa_q_prep(enc, lw.q_norm, fp, /*is_hier=*/false, 3u, /*use_tree_buf=*/false, &rp);
        encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil, 3u, /*use_tree_buf=*/false, &rp);
        barrier();

        // Quest block-sparse page scoring, done per block of 8 query rows.
        const uint32_t total_pages  = ceil_div(kv_len, QUEST_PAGE_SIZE);
        const uint32_t budget_pages = (sparse_kv_budget_ > 0)
            ? std::min<uint32_t>(QUEST_MAX_ACTIVE_PAGES,
                                 std::max<uint32_t>(QUEST_SINK_PAGES + QUEST_RECENT_PAGES + 16u,
                                                    static_cast<uint32_t>(sparse_kv_budget_) / QUEST_PAGE_SIZE))
            : 0u;
        const bool use_quest = (sparse_kv_budget_ > 0 && st.k_bounds != nil &&
                                buf_wide_quest_scores_ != nil && total_pages > budget_pages + 64u &&
                                total_pages > QUEST_SINK_PAGES + QUEST_RECENT_PAGES &&
                                total_pages <= QUEST_SCORE_STRIDE &&
                                head_dim_ == 256 && num_heads_ == num_kv_heads_ * 6);
        if (use_quest) {
            const uint32_t recent_start_page = total_pages - QUEST_RECENT_PAGES;
            const uint32_t num_qb = ceil_div(M, 8u);
            QuestParams qp{
                kv_len, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_), M,
                static_cast<uint32_t>(st.quest_built_pages), recent_start_page, total_pages,
                QUEST_SINK_PAGES, recent_start_page, budget_pages, QUEST_MAX_ACTIVE_PAGES, QUEST_SCORE_STRIDE
            };
            if (qp.end_page > qp.start_page) {
                use_kv_slab_resources(enc, layer_idx, /*write=*/false);
                encode_quest_build_bounds(enc, qp, /*is_paged=*/true, layer_idx, nil, nil, st.k_bounds);
                barrier();
                st.quest_built_pages = static_cast<int>(qp.end_page);
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_score_pages_mblock8_];
            bind_buffers(enc, {buf_q_, st.k_bounds, buf_wide_quest_scores_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 16, ceil_div(num_qb, 4u))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_select_topk_mblock8_];
            bind_buffers(enc, {buf_wide_quest_scores_, buf_wide_quest_pages_, buf_wide_quest_counts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, num_qb, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // Attention with the DAG masks (mask_mode == 1), over the Quest-selected pages when Quest is active.
        const uint32_t Hq  = static_cast<uint32_t>(num_heads_);
        const uint32_t Hkv = static_cast<uint32_t>(num_kv_heads_);
        const uint32_t D   = static_cast<uint32_t>(head_dim_);
        const uint32_t gqa = Hq / std::max(1u, Hkv);
        const bool use_bq48 = (D == 256u && M * gqa > 24u && attn_exec_.pso_p1_2d_bq48() != nil &&
                               [(id<MTLComputePipelineState>)attn_exec_.pso_p1_2d_bq48() maxTotalThreadsPerThreadgroup] >= 384u);
        const bool use_2d   = (!use_bq48 && D == 256u && M * gqa > 8u && attn_exec_.pso_p1_2d() != nil);
        const uint32_t BQ   = use_bq48 ? 48u : ((D == 256u) ? 24u : 16u);
        const uint32_t tg_p1 = use_bq48 ? 384u : (use_2d ? 192u : 128u);
        const uint32_t qm  = kv_bits_to_quant_mode(kv_bits_);
        const uint32_t eff_kv = use_quest ? std::min(kv_len, budget_pages * QUEST_PAGE_SIZE) : kv_len;
        const uint32_t splits = choose_split_kv(
            eff_kv, M, Hq, Hkv, D, qm,
            static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
            ctx_.estimated_bandwidth_gbs(),
            static_cast<uint32_t>(max_split_slots_),
            BQ);

        UnifiedAttnParams up{};
        up.Q_batch           = M;
        up.kv_len            = kv_len;
        up.q_start_pos       = static_cast<uint32_t>(pre_pos);
        up.num_splits        = splits;
        up.scale_log2        = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;
        up.window_size       = 0u;
        up.sink_tokens       = 0u;
        up.ring_capacity     = 0u;
        up.mask_mode         = 1u;
        up.mask_base_pos     = static_cast<uint32_t>(pre_pos);
        up.min_q_pos         = min_q_pos;
        up.max_q_pos         = max_kv_pos;
        up.use_page_table    = use_quest ? 3u : 2u;
        up.num_active_pages  = use_quest ? budget_pages : 0u;
        up.page_table_stride = use_quest ? QUEST_MAX_ACTIVE_PAGES : 0u;
        up.num_q_heads       = Hq;
        up.num_kv_heads      = Hkv;
        up.head_dim          = D;
        up.flags             = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16 |
                               (use_quest ? (UATTN_FLAG_PAGE_COUNTS | WIDE_UATTN_FLAG_QUEST_PER_QBLOCK) : 0u);
        up.pad0              = 0u;

        use_kv_slab_resources(enc, layer_idx, /*write=*/false);
        id pso_wide_p1 = use_bq48 ? attn_exec_.pso_p1_2d_bq48()
                                  : (use_2d ? attn_exec_.pso_p1_2d() : attn_exec_.pso_p1());
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_wide_p1];
        bind_buffers(enc, {buf_q_, st.buf_slab_table, buf_kv_page_table_, buf_dummy_, buf_dummy_, buf_z_});
        [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_attn_out_ : buf_split_o_) offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)buf_dag_masks_ offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_wide_quest_pages_ : buf_dummy_) offset:0 atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_wide_quest_counts_ : buf_dummy_) offset:0 atIndex:11];
        bind_buffers(enc, {buf_dummy_, buf_dummy_}, 12);
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(M * gqa, BQ), Hkv, splits)
            threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];

        if (splits > 1u) {
            barrier();
            attn_exec_.encode_combine(enc, buf_split_o_, buf_split_m_, buf_z_, buf_attn_out_, up);
        }
        barrier();

        encode_qmm_q4_f16x(enc, lw.o_proj, buf_attn_out_, 0, hid_buf, 0, M, true);
        barrier();
        return;
    }

    // Linear (GatedDeltaNet) layer: the projections are written into wide_rec_{qkv,a,b}_[layer_idx].
    id qkv_buf = wide_rec_qkv_[layer_idx];
    id a_buf   = wide_rec_a_[layer_idx];
    id b_buf   = wide_rec_b_[layer_idx];

    encode_qmm_q4_f16x(enc, lw.in_proj_qkv, buf_normed_, 0, qkv_buf, 0, M, false);
    encode_qmm_q4_f16x(enc, lw.in_proj_z,   buf_normed_, 0, buf_z_,  0,       M, false);
    if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_buf, b_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_in_proj_ab16_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_buf, b_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_qmm_q4_f16x(enc, lw.in_proj_b, buf_normed_, 0, b_buf, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.in_proj_a, buf_normed_, 0, a_buf, 0, M, false);
    }
    barrier();

    // Tree GDN prework over wide_rec_qkv_[layer_idx], with the parent links taken from the DAG.
    const bool use_wide_wy64 = (M <= 64u &&
                                lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                pso_gdn_tree_wy_factor_m64_ != nil &&
                                pso_gdn_tree_wy_verify_m64_ != nil &&
                                gdn_exec_.pso_tree_wy_commit() != nil);
    const int lin_idx = lin_layer_index_[static_cast<size_t>(layer_idx)];
    if (use_wide_wy64) ensure_wide_wy_buffers();
    const bool run_wide_wy64 = use_wide_wy64 && (buf_wide_wy_k_ != nil) && (lin_idx >= 0);
    {
        GdnPrepParams pp{dag.n_nodes, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                         static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        WideTreePreworkParams wp = dag.build_prework_params();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_wide_];
        bind_buffers(enc, {qkv_buf, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_});
        if (run_wide_wy64) {
            [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_k_ offset:static_cast<size_t>(lin_idx) * wide_wy_k_stride_ atIndex:6];
        } else {
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
        }
        bind_buffers(enc, {a_buf, b_buf, lw.A_log, lw.dt_bias, buf_g_, buf_beta_}, 7);
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&wp length:sizeof(wp) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, ceil_div(M, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
    }

    if (run_wide_wy64) {
        // Tree-WY verify for M <= 64, in FP32. The rank-L commit reuses its factors, so no replay is needed.
        const size_t wy_k_off = static_cast<size_t>(lin_idx) * wide_wy_k_stride_;
        const size_t wy_u_off = static_cast<size_t>(lin_idx) * wide_wy_u_stride_;
        const size_t wy_g_off = static_cast<size_t>(lin_idx) * wide_wy_gamma_stride_;
        GdnTreeWy64Params w64{};
        w64.M        = M;
        w64.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
        w64.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
        w64.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
        w64.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
        w64.v_stride = static_cast<uint32_t>(lin_conv_dim_);
        w64.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
        w64.slot_base = 0u;
        w64.out_base  = 0u;
        for (uint32_t t = 0u; t < M; ++t) {
            w64.parent[t] = dag.parent[t];
            w64.mask64[t] = dag.mask64[t][0];
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_factor_m64_];
        bind_buffers(enc, {buf_q_, {buf_wide_wy_k_, wy_k_off}, buf_qkv_conv_, buf_g_, buf_beta_,
                           {buf_wide_wy_scratch_, wide_wy_off_W_}, {buf_wide_wy_scratch_, wide_wy_off_Utilde_},
                           {buf_wide_wy_scratch_, wide_wy_off_M_}, {buf_wide_wy_gamma_, wy_g_off},
                           {buf_wide_wy_scratch_, wide_wy_off_dec_}});
        [enc setBytes:&w64 length:sizeof(w64) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(lin_num_v_heads_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_verify_m64_];
        bind_buffers(enc, {buf_q_, {buf_wide_wy_scratch_, wide_wy_off_W_}, {buf_wide_wy_scratch_, wide_wy_off_Utilde_},
                           {buf_wide_wy_scratch_, wide_wy_off_M_}, {buf_wide_wy_scratch_, wide_wy_off_dec_},
                           st.ssm_state, buf_attn_out_, {buf_wide_wy_u_, wy_u_off}});
        [enc setBytes:&w64 length:sizeof(w64) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                              static_cast<uint32_t>(lin_num_v_heads_), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
    } else {
        // Heavy-light tree GDN recurrence with up to 7 state slots; the 4-slot kernel is used when the plan fits it.
        const bool use_s4 = hl_plan.fits_s4_kernel();
        id pso_hl = use_s4 ? pso_gdn_rec_tree_hl_bf16_s4_ : pso_gdn_rec_tree_hl_bf16_;
        const uint32_t tg_y = use_s4 ? 4u : 2u;
        GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                        static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                        static_cast<uint32_t>(lin_conv_dim_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_hl];
        bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, st.ssm_state, buf_attn_out_});
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc setBytes:&hl_plan.params length:sizeof(hl_plan.params) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
            threadsPerThreadgroup:MTLSizeMake(32, tg_y, 1)];
        barrier();
    }

    // Gated RMSNorm, then out_proj with residual add into hid_buf.
    gdn_exec_.encode_gated_norm(enc, buf_attn_out_, 0, buf_z_, lw.gdn_norm, buf_gdn_normed_, M, rms_eps_, /*use_f16=*/false);
    barrier();
    encode_qmm_q4_f16x(enc, lw.out_proj, buf_gdn_normed_, 0, hid_buf, 0, M, true);
    barrier();
}

void Qwen38Model::encode_wide_dag_lmhead_verify(
    id enc_id, id hid_buf, uint32_t M, bool is_greedy, float compact_margin, const Sampler* compact_sampler
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t V = static_cast<uint32_t>(vocab_size_);

    // Final RMSNorm into buf_normed_[0 .. M-1] (FP16).
    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {hid_buf, final_norm_, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // Greedy path: tiled Q4 lm_head fused with a per-tile maximum, then argmax. No logits are stored.
    // Used when M nearly fills its 64-row tiles (M mod 64 is 0 or at least 49).
    const uint32_t m_rem64 = M & 63u;
    const bool aligned_for_fused64 = (M >= 49u) && (m_rem64 == 0u || m_rem64 >= 49u);
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    id lmh_tiled_pso = lmh_a16 ? pso_qmm_q4_tiled_lmhead_max_f16x_a16_ : pso_qmm_q4_tiled_lmhead_max_f16x_;
    if (is_greedy && lmh_tiled_pso != nil && aligned_for_fused64) {
        const uint32_t n_tiles = ceil_div(V, 64u);
        const uint32_t m_tiles = ceil_div(M, 64u);
        QmmParams qp{M, lm_head_.out_dim, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)lmh_tiled_pso];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_wide_am_parts_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, m_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
        bind_buffers(enc, {buf_wide_am_parts_, buf_wide_argmax_});
        [enc setBytes:&n_tiles length:sizeof(n_tiles) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // Otherwise run the lm_head in stripes of WIDE_LM_STRIPE rows, each followed by argmax or candidate
    // compaction; buf_wide_logits_ holds one stripe. For sampled decoding with compact_margin <= 0 and
    // M > WIDE_LM_STRIPE nothing runs here: buf_normed_ stays valid and try_forward_wide_dag computes rows on demand.
    if (!is_greedy && compact_margin <= 0.0f && M > WIDE_LM_STRIPE) {
        return;
    }
    // buf_wide_logits_ is allocated only when the striped lm_head runs.
    if (buf_wide_logits_ == nil) {
        buf_wide_logits_ = ctx_.alloc_private(static_cast<size_t>(WIDE_LM_STRIPE) * vocab_size_ * sizeof(float));
    }
    const uint32_t n_tg_am = 128u;
    for (uint32_t r0 = 0u; r0 < M; r0 += WIDE_LM_STRIPE) {
        const uint32_t rm = std::min(WIDE_LM_STRIPE, M - r0);
        const size_t x_off = static_cast<size_t>(r0) * hidden_size_ * sizeof(uint16_t);
        encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, x_off, buf_wide_logits_, 0, rm, false);
        barrier();

        if (is_greedy) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
            bind_buffers(enc, {buf_wide_logits_, buf_wide_am_parts_});
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_wide_am_parts_, {buf_wide_argmax_, static_cast<size_t>(r0) * sizeof(uint32_t)}});
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r0 + rm < M) barrier();
        } else if (compact_margin > 0.0f && compact_sampler != nullptr && compactor_.ready()) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
            bind_buffers(enc, {buf_wide_logits_, buf_wide_am_parts_});
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            compactor_.encode_from_parts_into(enc, buf_wide_logits_, buf_wide_am_parts_, n_tg_am,
                                              buf_wide_row_max_, buf_wide_cands_, buf_wide_cnt_,
                                              rm, compact_sampler, r0);
            if (r0 + rm < M) barrier();
        }
    }
}

double Qwen38Model::estimate_verify_ms(int M, bool is_wide) const {
    // Latency model T(M) in milliseconds. The constants are priors for a 40-core GPU at 546 GB/s and the
    // 64-layer reference model. They are scaled by bandwidth, core count, model size and KV precision, and
    // replaced by measured GPU-time EMAs once those exist.
    if (M <= 0) return 0.0;
    const int eff_ctx = (sparse_kv_budget_ > 0 && pos_ > sparse_kv_budget_) ? sparse_kv_budget_ : pos_;
    const double ctx_k = static_cast<double>(eff_ctx) * 1e-3;

    const double bw_scale = 546.0 / std::clamp(ctx_.estimated_bandwidth_gbs(), 60.0, 1200.0);
    const double core_scale = 40.0 / std::clamp(static_cast<double>(ctx_.estimated_gpu_cores()), 7.0, 128.0);
    const double model_scale = std::clamp(
        (static_cast<double>(num_layers_) / 64.0) *
        (static_cast<double>(hidden_size_) * static_cast<double>(intermediate_size_) / (5120.0 * 17408.0)),
        0.05, 4.0);
    const double kv_byte_scale = (kv_bits_ == 16) ? 1.75 : ((kv_bits_ == 4) ? 0.62 : 1.0);
    const int num_fa_layers = num_layers_ / std::max(1, full_attn_interval_);
    const double fa_geom_scale =
        (static_cast<double>(num_fa_layers) / 16.0) *
        (static_cast<double>(num_kv_heads_) * static_cast<double>(head_dim_) / (4.0 * 256.0));
    const double attn_hw_scale  = fa_geom_scale * kv_byte_scale * bw_scale;
    const double mem_hw_scale   = model_scale * bw_scale;
    const double comp_hw_scale  = model_scale * core_scale;
    const double mixed_hw_scale = 0.5 * mem_hw_scale + 0.5 * comp_hw_scale;

    if (!is_wide && M <= 8) {
        const bool reg4d_on   = (head_dim_ == 256 && attn_exec_.pso_p1_reg4d(0) != nil);
        const bool attn_2d_on = (attn_exec_.pso_p1_2d() != nil);
        const int gqa_est     = num_heads_ / std::max(1, num_kv_heads_);
        const bool bq48_on    = (head_dim_ == 256 && M * gqa_est > 24 && attn_exec_.pso_p1_2d_bq48() != nil);
        // With the reg4d kernels the matrix multiply dominates, not KV bytes, so KV4 scales by 0.96, not 0.62.
        const double reg4d_kv_scale = (kv_bits_ == 16) ? 1.50 : ((kv_bits_ == 4) ? 0.96 : 1.0);
        const double reg4d_attn_hw  = fa_geom_scale * reg4d_kv_scale * bw_scale;
        if (M == 1) {
            const double base1 = (ema_df_base_ms_[0] > 0.1f)
                ? (static_cast<double>(ema_df_base_ms_[0]) * (33.4 / 39.9))
                : ((ema_df_base_ms_[1] > 0.1f)
                    ? (static_cast<double>(ema_df_base_ms_[1]) * (33.4 / 41.9))
                    : (33.4 * mem_hw_scale));
            const double m1_slope = reg4d_on ? (0.072 * reg4d_attn_hw) : (0.091 * attn_hw_scale);
            return base1 + m1_slope * ctx_k;
        }
        // base4 does not fall back to ema_df_base_ms_[1], so slow M=5..8 rounds do not raise the M=2..4 estimate.
        const double prior_b4 = (M == 2) ? 34.4 : ((M == 3) ? 38.0 : 39.9);
        const double base4 = (ema_df_base_ms_[0] > 0.1f)
            ? (static_cast<double>(ema_df_base_ms_[0]) * (prior_b4 / 39.9))
            : (prior_b4 * mem_hw_scale);
        const double base8 = (ema_df_base_ms_[1] > 0.1f)
            ? static_cast<double>(ema_df_base_ms_[1])
            : ((ema_df_base_ms_[0] > 0.1f)
                ? (static_cast<double>(ema_df_base_ms_[0]) * (41.9 / 39.9))
                : (41.9 * mem_hw_scale));
        if (reg4d_on) {
            const double slope = (M == 2) ? 0.105
                               : ((M <= 4) ? 0.146
                               : ((M == 5) ? 0.184 : 0.275));
            return ((M <= 4) ? base4 : base8) + slope * reg4d_attn_hw * ctx_k;
        }
        if (M <= 4) {
            return base4 + (attn_2d_on ? 0.175 : 0.193) * attn_hw_scale * ctx_k;
        }
        const double m8_slope = bq48_on ? 0.310 : (attn_2d_on ? 0.334 : 0.365);
        return base8 + m8_slope * attn_hw_scale * ctx_k;
    }

    const double kv_attn_extra = (ctx_k > 1.0)
        ? (ctx_k * (0.30 + 0.008 * static_cast<double>(M)) * attn_hw_scale)
        : 0.0;

    auto gpu_mlp_ms = [&](int g) -> double {
        if (g <= 0) return 0.0;
        if (g == 1) return 18.8 * mem_hw_scale;
        if (g <= 8) return 24.0 * mem_hw_scale;
        if (g <= 56 || (g >= 65 && g <= 72)) {
            const double t16 = static_cast<double>((g + 15) / 16) * 40.3;
            const double t24 = static_cast<double>((g + 23) / 24) * 59.5;
            return (std::min(t16, t24) + 2.0) * comp_hw_scale;
        }
        return static_cast<double>((g + 31) / 32) * 84.5 * comp_hw_scale;
    };
    auto wide_nonmlp_half = [&](int m) -> double {
        if (m <= 0) return 0.0;
        if (m <= 16) return 40.0 * mem_hw_scale;
        if (m <= 32) return 58.0 * mixed_hw_scale;
        if (m <= 48) return 82.0 * mixed_hw_scale;
        if (m <= 64) return 109.0 * comp_hw_scale;
        return (109.0 + 1.60 * static_cast<double>(m - 64)) * comp_hw_scale;
    };
    const double lm_ms = ((M <= 32) ? 7.0 : (11.5 * static_cast<double>((M + 63) / 64))) * mem_hw_scale;
    const double raw_wide_ms = wide_nonmlp_half(M) + gpu_mlp_ms(M) + lm_ms + kv_attn_extra;
    return raw_wide_ms * static_cast<double>(ema_wide_scale_);
}

// ============================================================================
// Helpers: spine-first DAG reorder (M <= 16) and the NEON bigram scorer
// ============================================================================
static inline void reorder_dag_spine_first(WideDag& dag) {
    const uint32_t M = dag.n_nodes;
    if (M <= 2u || M > 16u) return;

    uint8_t placed[16]{};
    uint16_t order[16]{};
    uint32_t ord_n = 0u;

    // 1. Walk the primary spine (branch_id == 0) from root 0. It takes positions [0..L_spine].
    int32_t cur = 0;
    while (cur >= 0 && ord_n < M) {
        order[ord_n++] = static_cast<uint16_t>(cur);
        placed[cur] = 1u;
        int32_t next_sp = -1;
        for (uint32_t u = static_cast<uint32_t>(cur) + 1u; u < M; ++u) {
            if (dag.parent[u] == cur && dag.branch_id[u] == 0u) {
                next_sp = static_cast<int32_t>(u);
                break;
            }
        }
        cur = next_sp;
    }
    // 2. Append the off-spine subtrees in DFS pre-order, so that a single child directly follows its
    //    parent (parent == t - 1) and needs no GDN fork checkpoint.
    auto dfs_emit = [&](auto& self, uint32_t node) -> void {
        if (placed[node] || ord_n >= M) return;
        order[ord_n++] = static_cast<uint16_t>(node);
        placed[node] = 1u;
        for (uint32_t c = node + 1u; c < M; ++c) {
            if (!placed[c] && dag.parent[c] == static_cast<int16_t>(node)) {
                self(self, c);
            }
        }
    };
    for (uint32_t u = 0u; u < M; ++u) {
        if (!placed[u]) dfs_emit(dfs_emit, u);
    }
    if (ord_n != M) return;

    bool already_id = true;
    for (uint32_t i = 0u; i < M; ++i) {
        if (order[i] != i) { already_id = false; break; }
    }
    if (already_id) return;

    uint16_t old_to_new[16]{};
    for (uint32_t i = 0u; i < M; ++i) old_to_new[order[i]] = static_cast<uint16_t>(i);

    WideDag reordered;
    reordered.reset(dag.mask_base_pos);
    for (uint32_t i = 0u; i < M; ++i) {
        const uint16_t u = order[i];
        const int16_t np = (dag.parent[u] < 0) ? static_cast<int16_t>(-1)
                                               : static_cast<int16_t>(old_to_new[dag.parent[u]]);
        reordered.add_node(
            dag.token_id[u], np, dag.draft_dist_idx[u],
            dag.branch_id[u], dag.node_priority[u], dag.draft_node_kind[u], dag.wor_rank[u]
        );
    }
    dag = reordered;
}

static inline float df_bf16_u16_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float df_f16_u16_to_f32(uint16_t bits) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#else
    const uint32_t sign = (bits >> 15u) & 1u;
    const uint32_t exp  = (bits >> 10u) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) u = (sign << 31u);
    else if (exp == 31u) u = (sign << 31u) | 0x7F800000u | (mant << 13u);
    else u = (sign << 31u) | ((exp + 112u) << 23u) | (mant << 13u);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

// Scores the DFlash candidates of position `pos` given the previous token `pred_tok`:
//   score(k) = topk_cands[pos * K + k].val + dot(pred_cb[pred_tok] * sel_h[pos], succ_cb[cand_id]).
// Writes the valid candidates to out_sorted in descending order and returns their count.
static inline uint32_t dflash_score_bigram_row(
    int pred_tok,
    int pos,
    uint32_t K,
    uint32_t R,
    uint32_t V,
    const LogitCand* topk_cands,
    const uint16_t* sel_h_f16,
    const uint8_t* pred_cb_bytes,
    const uint8_t* succ_cb_bytes,
    LogitCand* out_sorted
) {
    if (!topk_cands || K == 0u || K > 32u) return 0u;
    const LogitCand* row_c = topk_cands + static_cast<size_t>(pos) * K;
    const bool has_cb = (pred_cb_bytes && succ_cb_bytes && sel_h_f16 &&
                         pred_tok >= 0 && static_cast<uint32_t>(pred_tok) < V && R > 0u && R <= 1024u);

    float v_buf[1024];
    if (has_cb) {
        const uint8_t* pr_b = pred_cb_bytes + static_cast<size_t>(pred_tok) * R * 2u;
        const uint16_t* sh_p = sel_h_f16 + static_cast<size_t>(pos) * R;
        uint32_t r = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
        for (; r + 4u <= R; r += 4u) {
            uint16_t pb_raw[4];
            std::memcpy(pb_raw, pr_b + static_cast<size_t>(r) * 2u, 8u);
            float32x4_t pf = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pb_raw), 16));
            float16x4_t sh = vld1_f16(reinterpret_cast<const __fp16*>(sh_p + r));
            vst1q_f32(v_buf + r, vmulq_f32(pf, vcvt_f32_f16(sh)));
        }
#endif
        for (; r < R; ++r) {
            uint16_t pb_u16 = 0u;
            std::memcpy(&pb_u16, pr_b + static_cast<size_t>(r) * 2u, 2u);
            v_buf[r] = df_bf16_u16_to_f32(pb_u16) * df_f16_u16_to_f32(sh_p[r]);
        }
    }

    uint32_t n_valid = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t cid = row_c[k].id;
        const float uval = row_c[k].val;
        if (cid >= V || !std::isfinite(uval)) continue;
        float dot = 0.0f;
        if (has_cb) {
            const uint8_t* sc_b = succ_cb_bytes + static_cast<size_t>(cid) * R * 2u;
            uint32_t r = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (; r + 8u <= R; r += 8u) {
                uint16_t s_raw[8];
                std::memcpy(s_raw, sc_b + static_cast<size_t>(r) * 2u, 16u);
                float32x4_t sf0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_raw), 16));
                float32x4_t sf1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_raw + 4), 16));
                acc0 = vfmaq_f32(acc0, vld1q_f32(v_buf + r), sf0);
                acc1 = vfmaq_f32(acc1, vld1q_f32(v_buf + r + 4u), sf1);
            }
            dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
            for (; r < R; ++r) {
                uint16_t sc_u16 = 0u;
                std::memcpy(&sc_u16, sc_b + static_cast<size_t>(r) * 2u, 2u);
                dot += v_buf[r] * df_bf16_u16_to_f32(sc_u16);
            }
        }
        const float total = uval + dot;
        if (!std::isfinite(total)) continue;
        out_sorted[n_valid++] = LogitCand{total, cid};
    }

    std::sort(out_sorted, out_sorted + n_valid, [](const LogitCand& a, const LogitCand& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    });
    return n_valid;
}

static inline void dflash_softmax_topW(const LogitCand* sorted, uint32_t n, float temp, float* out_p, int* out_id, int W) {
    for (int i = 0; i < W; ++i) { out_p[i] = 0.0f; out_id[i] = -1; }
    if (!sorted || n == 0u || W <= 0) return;
    const float inv_t = 1.0f / std::max(temp, 1e-4f);
    const float top_s = sorted[0].val;
    float w[32];
    const uint32_t m = std::min(n, 32u);
    float sum = 0.0f;
    for (uint32_t i = 0u; i < m; ++i) {
        float wi = std::exp((sorted[i].val - top_s) * inv_t);
        if (!std::isfinite(wi) || wi < 0.0f) wi = 0.0f;
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0f)) {
        out_p[0] = 1.0f;
        out_id[0] = static_cast<int>(sorted[0].id);
        return;
    }
    const float inv_s = 1.0f / sum;
    for (uint32_t i = 0u; i < m && i < static_cast<uint32_t>(W); ++i) {
        out_p[i] = w[i] * inv_s;
        out_id[i] = static_cast<int>(sorted[i].id);
    }
}

void Qwen38Model::begin_decode_turn_if_needed() {
    if (!turn_boundary_pending_) return;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    df_dyn_horizon_.reset_cal();
    last_bonus_entropy_ = -1.0f;
}

bool Qwen38Model::try_forward_wide_dag(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens,
                                       StepStats* stats, SuffixResult* out_sr) {
    const bool kWideProf = mometal_profile_enabled();
    if (!spec_capabilities().supports_wide_dag()) return false;
    if (!pld_enabled_) return false;
    if (pos_ + 16 > max_seq_len_) return false;
    if (max_spec_tokens_ > 0 && max_spec_tokens_ < 16) return false;

    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const Sampler* compact_s = is_greedy ? nullptr : sampler;

    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }

    // Look up the suffix cache, preferring a match next to the previous cursor position.
    const uint64_t sr_epoch = suffix_cache_.compact_epoch();
    SuffixResult sr = suffix_cache_.lookup(
        token_history_, anchor_token, -1, SuffixBranch::MAX_CONT,
        last_suffix_src_pos_, last_suffix_from_sess_);
    if (out_sr) *out_sr = sr;

    // Cooling down after a low-acceptance round. The lookup above still ran, so out_sr is filled for the caller.
    if (wide_miss_cooldown_ > 0) {
        wide_last_acc_ = 0;
        return false;
    }

    const bool exact_short = (sr.n_branches == 0 || sr.b[0].cont_len < 16 || sr.b[0].match_len < 4);

    const bool cursor_locked = (last_suffix_src_pos_ >= 0 && sr.n_branches >= 1 &&
                                sr.b[0].from_session == last_suffix_from_sess_ &&
                                sr.b[0].best_pos >= last_suffix_src_pos_ - 4 &&
                                sr.b[0].best_pos <= last_suffix_src_pos_ + 32);

    const int suffix_match_len = (sr.n_branches >= 1) ? sr.b[0].match_len : 0;
    const int suffix_cont_len  = (sr.n_branches >= 1) ? sr.b[0].cont_len  : 0;

    uint32_t M_cap = 128u;
    M_cap = std::min<uint32_t>(M_cap, static_cast<uint32_t>(max_seq_len_ - pos_));
    if (max_spec_tokens_ > 0) {
        M_cap = std::min<uint32_t>(M_cap, static_cast<uint32_t>(max_spec_tokens_));
    }
    if (!is_greedy && v_margin <= 0.0f) {
        M_cap = std::min<uint32_t>(M_cap, WIDE_LM_STRIPE);
    }
    if (M_cap < 16u) {
        wide_last_acc_ = 0;
        return false;
    }

    const bool ambiguous_unlocked = (sr.n_branches >= 1 && sr.b[0].count > 1 && !cursor_locked);
    const int min_match = (wide_last_acc_ >= 24) ? 10 : 16;
    if (exact_short || suffix_match_len < min_match || suffix_cont_len < 32 || ambiguous_unlocked) {
        wide_last_acc_ = 0;
        return false;
    }

    // Choose the node budget and topology with SubmodularTreeDP, with estimate_verify_ms as the cost.
    WideDag dag;
    int planned_spine_len = 0;
    float T_ms[WIDE_DAG_MAX_NODES + 1] = {};
    for (uint32_t m = 1u; m <= M_cap; ++m) {
        T_ms[m] = static_cast<float>(estimate_verify_ms(static_cast<int>(m), /*is_wide=*/(m > 8u)));
    }

    // Per-step survival probability from the hazard estimator, raised for long confirmed matches.
    const float p_hz = wide_hazard_est_.step_survival_prob();
    const bool clean_window = (wide_hazard_est_.hazard_mean() <= 0.032f);

    SubmodularTreeDP dp;
    dp.reset(anchor_token, 0u);

    float p_step = p_hz;
    if (wide_last_acc_ >= 30 && suffix_match_len >= 20 && suffix_cont_len >= 112 && clean_window) {
        p_step = std::max(p_step, 0.996f);
    } else if (((wide_last_acc_ >= 7 || cursor_locked) || wide_last_acc_ >= 24) &&
               suffix_match_len >= 12 && suffix_cont_len >= 64 && clean_window) {
        p_step = std::max(p_step, 0.986f);
    }
    const bool solo_primary = (sr.n_branches == 1) || cursor_locked ||
                              (sr.b[0].match_len >= sr.b[1].match_len + 4 &&
                               suffix_cont_len >= static_cast<int>(M_cap - 1u));
    DpBranchSpec b0{};
    b0.toks = sr.b[0].cont;
    b0.len = sr.b[0].cont_len;
    b0.p_first = solo_primary ? std::min(0.996f, p_step) : 0.80f;
    b0.p_step = p_step;
    b0.branch_id = 0u;
    dp.attach_branch(0, b0, static_cast<int>(M_cap - 1u));
    if (!solo_primary && sr.n_branches >= 2 && sr.b[1].cont_len > 0) {
        DpBranchSpec b1{};
        b1.toks = sr.b[1].cont;
        b1.len = sr.b[1].cont_len;
        b1.p_first = 0.18f;
        b1.p_step = std::min(p_step, 0.96f);
        b1.branch_id = 1u;
        dp.attach_branch(0, b1, static_cast<int>(M_cap - 1u));
    }

    const DpSolveResult sol = dp.solve(T_ms, M_cap, 1u);
    if (sol.best_m < 16u) {
        // The planner prefers fewer than 16 nodes: leave this round to the narrow path.
        wide_last_acc_ = 0;
        return false;
    }
    dp.materialize(sol, dag, static_cast<uint32_t>(pos_));
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        if (dag.branch_id[u] == 0u) ++planned_spine_len;
    }
    if (planned_spine_len <= 0) planned_spine_len = static_cast<int>(dag.n_nodes - 1u);

    if (dag.n_nodes < 12u) return false;

    auto t0 = std::chrono::steady_clock::now();

    // Flush a deferred GDN replay or DFlash KV commit from a narrow round before the wide verify.
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) {
        flush_pending_mtp();
    }
    const int pre_pos = pos_;
    dag.mask_base_pos = static_cast<uint32_t>(pre_pos);

    const HlDfsPlan full_plan = compile_heavy_light_dfs(dag);
    if (!full_plan.valid) return false;

    const uint32_t M = dag.n_nodes;
    const uint32_t m_rem64 = M & 63u;
    const bool aligned_for_fused64 = (M >= 49u) && (m_rem64 == 0u || m_rem64 >= 49u);
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    id lmh_tiled_pso = lmh_a16 ? pso_qmm_q4_tiled_lmhead_max_f16x_a16_ : pso_qmm_q4_tiled_lmhead_max_f16x_;
    const bool uses_fused64_greedy = is_greedy && (lmh_tiled_pso != nil) && aligned_for_fused64;
    const bool skip_wide_logits = uses_fused64_greedy || (!is_greedy && v_margin <= 0.0f && M > WIDE_LM_STRIPE);
    ensure_wide_dag_buffers(M, (!is_greedy && v_margin > 0.0f), /*need_logits=*/!skip_wide_logits);

    // Make the KV pages for [pre_pos, pre_pos + M) writable. The copy-on-write page copies are encoded into
    // the verify command buffer.
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, static_cast<int>(M), cow_ops);
    struct WideCowGuard {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        int pre_pos;
        bool committed = false;
        ~WideCowGuard() {
            if (!committed) {
                if (!ops.empty()) {
                    self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                }
                self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                self->sync_page_table_gpu();
            }
        }
    } wide_cow_guard{this, cow_ops, pre_pos, false};
    invalidate_ram_snapshots_from(pre_pos);

    // Fill buf_token_ids_ and buf_dag_masks_.
    {
        int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        for (uint32_t i = 0; i < M; ++i) tid_ptr[i] = dag.token_id[i];
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tid_ptr, static_cast<int>(M),
                                  reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }
    }

    uint32_t* dag_masks_ptr = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]);
    uint32_t mn_all = 0u, mx_all = 0u;
    dag.fill_unified_dag_masks(dag_masks_ptr, mn_all, mx_all, 0u, M);

    // Save the Quest page counts so that a Metal error can roll them back.
    std::vector<int> saved_quest_pages;
    if (sparse_kv_budget_ > 0) {
        saved_quest_pages.resize(static_cast<size_t>(num_layers_));
        for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
    }
    auto rollback_wide_error = [&]() {
        if (!saved_quest_pages.empty()) {
            for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
        }
        if (!wide_cow_guard.committed && !cow_ops.empty()) {
            kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
            wide_cow_guard.committed = true;
        }
        kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
        sync_page_table_gpu();
    };

    // Run the wide-DAG verify and the final lm_head in one command buffer.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        if (!cow_ops.empty()) {
            encode_cow_page_copies(enc, cow_ops);
        }

        if (!use_cpu_embed_) {
            EmbedParams ep{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
            bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_token_ids_, buf_hidden_});
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        for (int L = 0; L < num_layers_; ++L) {
            const LayerWeights& lw = layers_[L];
            encode_wide_dag_attn_gdn(enc, L, buf_hidden_, dag, full_plan, pre_pos, mn_all, mx_all);
            // Post-attention RMSNorm + MLP
            const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {buf_hidden_, pan, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            encode_mlp_q4(enc, lw, M);
            if (dflash_loaded_) {
                int df_slot = dflash_->target_capture_slot(L);
                if (df_slot >= 0) {
                    encode_dflash_capture(enc, buf_hidden_, 0, 0, static_cast<int>(M), df_slot);
                }
            }
        }

        encode_wide_dag_lmhead_verify(enc, buf_hidden_, M, is_greedy, v_margin, compact_s);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            rollback_wide_error();
            throw std::runtime_error(std::string("Metal Wide-DAG CB error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
        kv_pool_.finish_cow_ops(cow_ops);
        wide_cow_guard.committed = true;
    }

    // Verify the DAG against the target outputs.
    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    WideDagVerifyResult vr{};
    if (is_greedy) {
        const uint32_t* u_preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_wide_argmax_ contents]);
        int32_t i_preds[WIDE_DAG_MAX_NODES];
        for (uint32_t i = 0; i < M; ++i) i_preds[i] = static_cast<int32_t>(u_preds[i]);
        vr = verify_wide_dag_greedy_argmax(dag, i_preds);
    } else {
        const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
        const LogitCand* cands = (v_margin > 0.0f)
            ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_wide_cands_ contents]) : nullptr;
        const uint32_t* cnts = (v_margin > 0.0f)
            ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_wide_cnt_ contents]) : nullptr;

        // buf_wide_logits_ is GPU-private. Use compacted GPU candidates when every row fits within
        // MAX_VERIFY_CANDS; otherwise compute any overflowing row's full logits on demand into 1-row buf_logits_.
        bool need_ondemand_lmhead = (cands == nullptr || cnts == nullptr);
        if (!need_ondemand_lmhead) {
            for (uint32_t u = 0u; u < M; ++u) {
                const uint32_t rc = cnts[u];
                if (rc == 0u || rc > MAX_VERIFY_CANDS ||
                    !std::isfinite(cands[static_cast<size_t>(u) * MAX_VERIFY_CANDS].val)) {
                    need_ondemand_lmhead = true;
                    break;
                }
            }
        }

        if (!need_ondemand_lmhead) {
            vr = verify_wide_dag(
                dag, *sampler, /*full_logits=*/nullptr, vocab_size_, cands, cnts, MAX_VERIFY_CANDS,
                /*draft_dists=*/nullptr, 0, /*observe_tokens=*/has_pen, /*use_gumbel_clock=*/!has_pen,
                &info_.eos_token_ids);
        } else {
            // Compute full logits for one row at a time.
            auto compute_row_full_logits = [&](uint16_t row) -> const float* {
                @autoreleasepool {
                    id<MTLCommandBuffer> lcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> lenc = [lcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    const size_t x_off = static_cast<size_t>(row) * static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
                    encode_qmm_q4_f16x(lenc, lm_head_, buf_normed_, x_off, buf_logits_, 0, 1u, false);
                    [lenc endEncoding];
                    [lcb commit];
                    [lcb waitUntilCompleted];
                    if (lcb.error) {
                        rollback_wide_error();
                        throw std::runtime_error(std::string("Metal Wide-DAG overflow row LM-head error: ") +
                                                 [[lcb.error localizedDescription] UTF8String]);
                    }
                }
                return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            };

            std::array<std::vector<uint16_t>, WIDE_DAG_MAX_NODES> ch_map{};
            for (uint32_t u = 1u; u < M; ++u) {
                if (dag.parent[u] >= 0 && static_cast<uint32_t>(dag.parent[u]) < u) {
                    ch_map[static_cast<uint32_t>(dag.parent[u])].push_back(static_cast<uint16_t>(u));
                }
            }
            uint16_t cur = 0u;
            vr.accepted_nodes.push_back(cur);
            int child_toks[WIDE_DAG_MAX_NODES];
            uint16_t child_nodes[WIDE_DAG_MAX_NODES];
            const bool use_gc = !has_pen;

            while (true) {
                const LogitCand* row_cands = (cands != nullptr)
                    ? (cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
                const uint32_t row_cnt = (cnts != nullptr) ? cnts[cur] : 0u;
                const bool row_ovf = (row_cands == nullptr || cnts == nullptr || row_cnt == 0u ||
                                      row_cnt > MAX_VERIFY_CANDS || !std::isfinite(row_cands[0].val));
                const float* row_lg = row_ovf ? compute_row_full_logits(cur) : nullptr;
                const LogitCand* eff_cands = row_ovf ? nullptr : row_cands;
                const uint32_t eff_cnt = row_ovf ? 0u : row_cnt;
                const auto& ch = ch_map[cur];

                if (use_gc) {
                    const uint64_t seq_pos = static_cast<uint64_t>(dag.mask_base_pos) +
                                             static_cast<uint64_t>(dag.depth[cur]);
                    const int pred = sampler->sample_gumbel_clock(
                        eff_cands, eff_cnt, MAX_VERIFY_CANDS, row_lg, vocab_size_, seq_pos);
                    vr.emitted_tokens.push_back(pred);
                    int32_t match_child = -1;
                    for (uint16_t c : ch) {
                        if (dag.token_id[c] == pred) { match_child = static_cast<int32_t>(c); break; }
                    }
                    if (match_child < 0 || is_eos_token(pred)) {
                        vr.bonus_token = pred;
                        vr.last_accepted_node = cur;
                        vr.num_draft_accepted = static_cast<int>(vr.accepted_nodes.size()) - 1;
                        break;
                    }
                    if (has_pen) sampler->observe(pred);
                    cur = static_cast<uint16_t>(match_child);
                    vr.accepted_nodes.push_back(cur);
                    continue;
                }

                int n_ch = 0;
                int chosen_child = -1;
                int chosen_tok = 0;
                for (uint16_t c : ch) {
                    const int tok = dag.token_id[c];
                    bool dup = false;
                    for (int j = 0; j < n_ch; ++j) if (child_toks[j] == tok) { dup = true; break; }
                    if (dup) continue;
                    child_nodes[n_ch] = c;
                    child_toks[n_ch] = tok;
                    ++n_ch;
                }
                chosen_tok = sampler->verify_tree_node_dist(
                    eff_cands, eff_cnt, MAX_VERIFY_CANDS, row_lg, vocab_size_,
                    child_toks, n_ch, /*child0_dist=*/nullptr, chosen_child);
                vr.emitted_tokens.push_back(chosen_tok);
                if (chosen_child < 0 || chosen_child >= n_ch || is_eos_token(chosen_tok)) {
                    vr.bonus_token = chosen_tok;
                    vr.last_accepted_node = cur;
                    vr.num_draft_accepted = static_cast<int>(vr.accepted_nodes.size()) - 1;
                    break;
                }
                if (has_pen) sampler->observe(chosen_tok);
                cur = child_nodes[chosen_child];
                vr.accepted_nodes.push_back(cur);
            }
        }
    }

    // Stop at an EOS inside the path, so tokens after it are not committed to the KV, GDN or DFlash state.
    int accepted = 0;
    int bonus_tok = vr.bonus_token;
    uint16_t last_node = 0u;
    for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
        const int tok = vr.emitted_tokens[i];
        out_tokens.push_back(tok);
        if (i + 1 < vr.accepted_nodes.size() && !is_eos_token(tok)) {
            ++accepted;
            last_node = vr.accepted_nodes[i + 1];
        } else {
            bonus_tok = tok;
            break;
        }
    }

    const uint32_t win_len = static_cast<uint32_t>(accepted + 1);
    WidePathReplayParams wpr = extract_winning_path(
        dag, last_node, static_cast<uint32_t>(pre_pos),
        static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
        static_cast<uint32_t>(kv_bits_));
    bool path_noncontig = false;
    for (uint32_t j = 0; j < wpr.len; ++j) {
        if (wpr.path[j] != j) { path_noncontig = true; break; }
    }

    // Commit the winning path: GDN replay, paged KV compaction and the DFlash context commit.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();

        // Gather the winning rows of buf_df_capture_ in place. Safe because wpr.path increases and path[j] >= j.
        if (dflash_loaded_ && path_noncontig) {
            const size_t row_bytes = dflash_->config().target_layer_ids.size() *
                                     static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t j = 0; j < wpr.len; ++j) {
                if (wpr.path[j] != j) {
                    [blit copyFromBuffer:(id<MTLBuffer>)buf_df_capture_
                            sourceOffset:static_cast<size_t>(wpr.path[j]) * row_bytes
                                toBuffer:(id<MTLBuffer>)buf_df_capture_
                       destinationOffset:static_cast<size_t>(j) * row_bytes
                                    size:row_bytes];
                }
            }
            [blit endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        // Full-attention layers: compact the non-contiguous KV rows. No barrier is needed against the GDN replay.
        if (path_noncontig) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_compact_paged_wide_];
            [enc setBytes:&wpr length:sizeof(wpr) atIndex:3];
            for (int L = 0; L < num_layers_; ++L) {
                if (layers_[L].is_linear) continue;
                LayerState& st = states_[L];
                use_kv_slab_resources(enc, L, /*write=*/true);
                bind_buffers(enc, {st.buf_slab_table, buf_kv_page_table_});
                [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }

        // The linear layers are independent of each other. For M <= 64 use the Tree-WY rank-L commit;
        // otherwise replay the path in batches with GDN_REPLAY_FLAG_SKIP_Q_OUT.
        std::vector<int> wide_lin_layers;
        wide_lin_layers.reserve(static_cast<size_t>(num_layers_));
        for (int L = 0; L < num_layers_; ++L) {
            if (layers_[L].is_linear) wide_lin_layers.push_back(L);
        }

        const GdnPrepParams pp{win_len, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                               static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        const bool wide_used_wy64 = (M <= 64u && buf_wide_wy_k_ != nil &&
                                     pso_gdn_tree_wy_factor_m64_ != nil && pso_gdn_tree_wy_verify_m64_ != nil &&
                                     gdn_exec_.pso_tree_wy_commit() != nil && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128);
        if (wide_used_wy64) {
            WidePathReplayParams wpr_conv = wpr;
            wpr_conv.pad0 = GDN_REPLAY_FLAG_CONV_STATE_ONLY;
            GdnTreeWyCommitParams cp{};
            cp.len         = win_len;
            cp.Hk          = static_cast<uint32_t>(lin_num_k_heads_);
            cp.Hv          = static_cast<uint32_t>(lin_num_v_heads_);
            cp.Dk          = static_cast<uint32_t>(lin_head_k_dim_);
            cp.Dv          = static_cast<uint32_t>(lin_head_v_dim_);
            cp.k_slot_base = 0u;
            cp.u_slot_base = 0u;
            const uint32_t salt_base = (++gdn_sr_step_) * 0x9E3779B9u;
            for (uint32_t j = 0u; j < win_len; ++j) cp.path[j] = wpr.path[j];

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_wide_];
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc setBytes:&wpr_conv length:sizeof(wpr_conv) atIndex:15];
            for (int L : wide_lin_layers) {
                const LayerWeights& lw = layers_[L];
                LayerState& st = states_[L];
                bind_buffers(enc, {wide_rec_qkv_[L], lw.conv1d_w, st.conv_state, st.conv_state, buf_dummy_, buf_dummy_,
                                   buf_dummy_, wide_rec_a_[L], wide_rec_b_[L], lw.A_log, lw.dt_bias, buf_dummy_,
                                   buf_dummy_});
                [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_exec_.pso_tree_wy_commit()];
            const MTLSize commit_grid = MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                    static_cast<uint32_t>(lin_num_v_heads_), 1);
            for (int L : wide_lin_layers) {
                const int lin_idx = lin_layer_index_[static_cast<size_t>(L)];
                LayerState& st = states_[L];
                cp.sr_salt = salt_base ^ (static_cast<uint32_t>(L) * 0x85EBCA6Bu);
                bind_buffers(enc, {{buf_wide_wy_k_, static_cast<size_t>(lin_idx) * wide_wy_k_stride_},
                                   {buf_wide_wy_u_, static_cast<size_t>(lin_idx) * wide_wy_u_stride_},
                                   {buf_wide_wy_gamma_, static_cast<size_t>(lin_idx) * wide_wy_gamma_stride_},
                                   st.ssm_state, st.ssm_state});
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:commit_grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier();
        } else {
            WidePathReplayParams wpr_skipq = wpr;
            wpr_skipq.pad0 = GDN_REPLAY_FLAG_SKIP_Q_OUT;
            auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
            const size_t st_conv = align256(static_cast<size_t>(win_len) * lin_conv_dim_ * sizeof(float));
            const size_t st_q    = align256(static_cast<size_t>(win_len) * lin_num_k_heads_ * lin_head_k_dim_ * sizeof(float));
            const size_t st_k    = st_q;
            const size_t st_gb   = align256(static_cast<size_t>(win_len) * lin_num_v_heads_ * sizeof(float));
            size_t max_b = wide_lin_layers.size();
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_qkv_conv_ length]) / std::max<size_t>(1u, st_conv));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_q_ length])        / std::max<size_t>(1u, st_q));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_k_ length])        / std::max<size_t>(1u, st_k));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_g_ length])        / std::max<size_t>(1u, st_gb));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_beta_ length])     / std::max<size_t>(1u, st_gb));
            const size_t batch_n = std::max<size_t>(1u, max_b);

            const GdnRecParams rp{win_len, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                                  static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                                  static_cast<uint32_t>(lin_conv_dim_) | 0x80000000u};

            for (size_t b0 = 0; b0 < wide_lin_layers.size(); b0 += batch_n) {
                const size_t b1 = std::min(wide_lin_layers.size(), b0 + batch_n);

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_wide_];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc setBytes:&wpr_skipq length:sizeof(wpr_skipq) atIndex:15];
                for (size_t bi = b0; bi < b1; ++bi) {
                    const int L = wide_lin_layers[bi];
                    const size_t slot = bi - b0;
                    const LayerWeights& lw = layers_[L];
                    LayerState& st = states_[L];
                    bind_buffers(enc, {wide_rec_qkv_[L], lw.conv1d_w, st.conv_state, st.conv_state,
                                       {buf_qkv_conv_, slot * st_conv}, {buf_q_, slot * st_q}, {buf_k_, slot * st_k},
                                       wide_rec_a_[L], wide_rec_b_[L], lw.A_log, lw.dt_bias, {buf_g_, slot * st_gb},
                                       {buf_beta_, slot * st_gb}});
                    [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_exec_.pso_rec_f32()];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                for (size_t bi = b0; bi < b1; ++bi) {
                    const int L = wide_lin_layers[bi];
                    const size_t slot = bi - b0;
                    LayerState& st = states_[L];
                    bind_buffers(enc, {{buf_q_, slot * st_q}, {buf_k_, slot * st_k}, {buf_qkv_conv_, slot * st_conv},
                                       {buf_g_, slot * st_gb}, {buf_beta_, slot * st_gb}, st.ssm_state, buf_attn_out_});
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
                    [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                barrier();
            }
        }

        if (dflash_loaded_) {
            encode_dflash_context_commit(enc, 0, static_cast<int>(win_len), pre_pos);
            df_kv_len_ = pre_pos + static_cast<int>(win_len);
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            df_pending_commit_ = 0;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            rollback_wide_error();
            throw std::runtime_error(std::string("Metal Wide-DAG commit CB error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    // Commit the KV pages and update host state and the hazard estimator.
    pos_ = pre_pos + static_cast<int>(win_len);
    {
        int committed[WIDE_DAG_MAX_NODES];
        for (uint32_t j = 0; j < win_len; ++j) committed[j] = dag.token_id[wpr.path[j]];
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, committed, static_cast<int>(win_len),
                               rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        push_history_tokens_batch(committed, static_cast<size_t>(win_len), false);
    }
    wide_hazard_est_.observe(accepted, std::max(1, planned_spine_len));
    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);

    // Clear the suffix continuation and any pending sync; the wide path committed synchronously.
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_throttle_skip_ = 0;
    df_zero_streak_ = 0;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;

    wide_last_acc_ = accepted;
    // After a round that accepted less than 75% of M, skip the wide path for the next 3 narrow rounds.
    wide_miss_cooldown_ = (accepted * 4 < static_cast<int>(M) * 3) ? 3 : 0;
    // Cursor invariant: last_suffix_src_pos_ is the arena index of hist.back(), so the next anchor_token
    // is expected at last_suffix_src_pos_ + 1. push_history_tokens_batch() above may have compacted the
    // session arena, which invalidates session positions.
    const bool sr_epoch_valid = (suffix_cache_.compact_epoch() == sr_epoch);
    if (sr.n_branches >= 1 && sr.b[0].best_pos >= 0) {
        int win_b = 0;
        if (accepted >= 1 && sr.n_branches >= 2 && sr.b[1].best_pos >= 0 &&
            dag.token_id[wpr.path[1]] == sr.b[1].cont[0] && dag.token_id[wpr.path[1]] != sr.b[0].cont[0]) {
            win_b = 1;
        }
        if (sr.b[win_b].from_session && !sr_epoch_valid) {
            last_suffix_src_pos_ = -1;
        } else {
            last_suffix_src_pos_ = sr.b[win_b].best_pos + static_cast<int32_t>(accepted);
            last_suffix_from_sess_ = sr.b[win_b].from_session;
        }
        last_suffix_stale_steps_ = 0;
    } else {
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
    }

    auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double prior_wide_ms = estimate_verify_ms(static_cast<int>(M), /*is_wide=*/true) /
                                 std::max(0.1, static_cast<double>(ema_wide_scale_));
    if (prior_wide_ms > 1.0 && total_ms > 1.0) {
        const float ratio = std::clamp(static_cast<float>(total_ms / prior_wide_ms), 0.5f, 2.5f);
        ema_wide_scale_ = 0.80f * ema_wide_scale_ + 0.20f * ratio;
    }
    if (kWideProf) {
        std::fprintf(stderr, "[wide_prof] pos=%d M=%u acc=%d/%u total=%.2fms (%.1f tok/s)\n",
                     pre_pos, M, accepted, M - 1u, total_ms,
                     (total_ms > 0.0) ? (1000.0 * static_cast<double>(win_len) / total_ms) : 0.0);
    }
    if (stats) {
        stats->gpu_ms = total_ms;
        stats->tokens_processed = static_cast<int>(win_len);
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = static_cast<int>(M - 1u);
        stats->pld_hits = 1;
    }
    return true;
}

void Qwen38Model::forward_dflash_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    // Reset per-turn state after a prefill or a snapshot restore.
    begin_decode_turn_if_needed();

    // Try a wide-DAG verify first; it handles long suffix-cache matches. Other text falls through to the
    // DFlash rounds below.
    SuffixResult wide_sr{};
    bool has_wide_sr = false;
    if (pld_enabled_ && pos_ + 16 <= max_seq_len_ && (max_spec_tokens_ <= 0 || max_spec_tokens_ >= 16)) {
        has_wide_sr = true;
        if (try_forward_wide_dag(anchor_token, sampler, out_tokens, stats, &wide_sr)) {
            return;
        }
    }
    const DFlashConfig& dcfg = dflash_->config();
    const int B = dcfg.block_size; // rows per block: the anchor and the drafts
    const int K = B - 1;           // drafted tokens per block
    const int spec_cap = (max_spec_tokens_ > 0) ? max_spec_tokens_ : B;
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const Sampler* compact_s = is_greedy ? nullptr : sampler;
    const int pre_pos = pos_;
    const int verify_B_cap = std::min(B, std::max(1, spec_cap));
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, verify_B_cap, cow_ops);
    struct DFlashCowGuard {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        int pre_pos;
        bool committed = false;
        ~DFlashCowGuard() {
            if (!committed) {
                if (!ops.empty()) {
                    self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                }
                self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                self->sync_page_table_gpu();
            }
        }
    } cow_guard{this, cow_ops, pre_pos, false};
    invalidate_ram_snapshots_from(pre_pos);

    auto t0 = std::chrono::steady_clock::now();

    int draft[MAX_VERIFY] = {};
    DraftDist df_dists[MAX_VERIFY] = {};
    const DraftDist* active_df_dists = df_dists;
    bool use_sampled_q = false;
    bool used_pld = false;
    bool from_suffix_stream = false;
    int verify_K = K;
    double cb1_gpu_ms = 0.0, cb2_gpu_ms = 0.0, sel_us = 0.0;

    // State of a draft-tree round
    WideDag m8_dag;
    DraftDist m8_btv_dists[16]{};
    int m8_btv_num_dists = 0;
    bool ran_m8_tree = false;
    int m8_spine_len = K;
    float m8_raw_d0_pred = -1.0f;
    int m8_d0_mode1_id = -1;
    SuffixResult dflash_sr{};

    const bool kDfProf = mometal_profile_enabled();
    auto compute_dist_entropy = [](const double* probs, size_t n) -> float {
        double h = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double p = probs[i];
            if (p > 1e-15) h -= p * std::log(p);
        }
        return static_cast<float>(h);
    };

    // Suffix fast path: when a suffix-cache continuation is active, or a lookup is unambiguous, verify that
    // continuation directly and skip the DFlash draft.
    if (pld_enabled_ && spec_cap >= 2) {
        if (df_suffix_pos_ < df_suffix_len_ && anchor_token == df_suffix_expect_anchor_ &&
            (df_suffix_len_ - df_suffix_pos_) >= 2) {
            verify_K = std::min({K, spec_cap - 1, df_suffix_len_ - df_suffix_pos_});
            for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[df_suffix_pos_ + d];
            used_pld = true;
            from_suffix_stream = true;
        } else {
            df_suffix_pos_ = 0;
            df_suffix_len_ = 0;
            df_suffix_expect_anchor_ = -1;
            if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
                last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
                if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
            }
            const SuffixResult sr0 = has_wide_sr
                ? wide_sr
                : suffix_cache_.lookup(
                      token_history_, anchor_token, -1, SuffixBranch::MAX_CONT,
                      last_suffix_src_pos_, last_suffix_from_sess_);
            dflash_sr = sr0;
            if (sr0.n_branches >= 1) {
                const SuffixBranch& top = sr0.b[0];
                const bool cur_near = (last_suffix_src_pos_ >= 0 && top.from_session == last_suffix_from_sess_ &&
                                       top.best_pos >= last_suffix_src_pos_ - 8 && top.best_pos <= last_suffix_src_pos_ + 96);
                const bool unambiguous = (sr0.n_branches == 1) || cur_near ||
                                         (top.match_len >= 6 && top.match_len >= sr0.b[1].match_len + 2);
                const int min_match = 8;
                const int min_cont = 5;
                if (unambiguous && top.match_len >= min_match && top.cont_len >= min_cont) {
                    df_suffix_len_ = std::min(top.cont_len, SuffixBranch::MAX_CONT);
                    std::memcpy(df_suffix_buf_, top.cont, static_cast<size_t>(df_suffix_len_) * sizeof(int));
                    df_suffix_pos_ = 0;
                    df_suffix_expect_anchor_ = anchor_token;
                    // Start the cursor at top.best_pos - 1, so adding accepted + 1 after verify lands on hist.back().
                    last_suffix_src_pos_ = top.best_pos - 1;
                    last_suffix_from_sess_ = top.from_session;
                    last_suffix_stale_steps_ = 0;
                    verify_K = std::min({K, spec_cap - 1, df_suffix_len_});
                    for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[d];
                    used_pld = true;
                    from_suffix_stream = true;
                }
            }
        }
        if (used_pld) {
            // A suffix hit cancels the throttle.
            df_throttle_skip_ = 0;
            df_zero_streak_ = 0;
        }
    } else {
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
    }

    // Verify cost estimates for M in {1, 2, 4, 8}: measured EMAs where available, otherwise scaled priors.
    const double model_scale = std::clamp(
        (static_cast<double>(num_layers_) / 64.0) *
        (static_cast<double>(hidden_size_) * static_cast<double>(intermediate_size_) / (5120.0 * 17408.0)),
        0.05, 4.0);
    const double bw_scale = 546.0 / std::clamp(ctx_.estimated_bandwidth_gbs(), 60.0, 1200.0);
    const float mem_scale = static_cast<float>(model_scale * bw_scale);
    const float df1_prior_ms = ((draft_vocab_size_ > 65536u) ? 5.13f : 3.60f) * static_cast<float>(bw_scale);
    const float df1_ms = (ema_df_cb1_ms_ > 0.1f) ? ema_df_cb1_ms_ : df1_prior_ms;
    const float gdn4_ms = 0.93f * mem_scale;
    const float gdn8_ms = 1.00f * mem_scale;
    const float t1_est = static_cast<float>(estimate_verify_ms(1, /*is_wide=*/false));
    const float t1_ms  = (df_m1_ms_ > 0.1f) ? df_m1_ms_ : std::max(t1_est, 1.0f);
    const float t2_tot = static_cast<float>(estimate_verify_ms(2, /*is_wide=*/false)) + gdn4_ms + df1_ms;
    const float t4_tot = static_cast<float>(estimate_verify_ms(4, /*is_wide=*/false)) + gdn4_ms + df1_ms;
    const float t8_tot = static_cast<float>(estimate_verify_ms(8, /*is_wide=*/false)) + gdn8_ms + df1_ms;

    // Decide before drafting whether a plain one-token decode is cheaper. The Bayes-risk gate, an active
    // throttle or a one-token budget selects it.
    const bool gate_skip_m1 = (spec_cap > 1 && df_throttle_skip_ <= 0) &&
        m1_gate_.should_skip_to_m1(t1_ms, t4_tot, t8_tot, 0.0f, last_bonus_entropy_, 1.0f, t2_tot);
    if (!used_pld && (spec_cap <= 1 || df_throttle_skip_ > 0 || gate_skip_m1)) {
        if (df_throttle_skip_ > 0 && spec_cap > 1) --df_throttle_skip_;
        int next_tok = 0;
        float bonus_H = -1.0f;
        bool had_pending_work = false;
        @autoreleasepool {
            const bool saved_pending_sync = pending_sync_;
            const int saved_pending_replay_m = pending_replay_m_;
            const int saved_df_pending_commit = df_pending_commit_;
            const int saved_df_kv_len = df_kv_len_;
            const int saved_df_ring_max = df_ring_max_written_;
            std::vector<int> saved_quest_pages;
            if (sparse_kv_budget_ > 0) {
                saved_quest_pages.resize(static_cast<size_t>(num_layers_));
                for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
            }

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, 1, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            bool need_pre_barrier = false;
            if (pending_sync_ && pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
                pending_replay_m_ = 0;
                need_pre_barrier = true;
            }
            pending_sync_ = false;
            pending_path_noncontig_ = false;
            if (df_pending_commit_ > 0) {
                encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
                df_kv_len_ = df_pending_pos_ + df_pending_commit_;
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
                df_pending_commit_ = 0;
                need_pre_barrier = true;
            }
            had_pending_work = need_pre_barrier;
            if (need_pre_barrier) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_cow_page_copies(enc, cow_ops);
            encode_chunk(enc, 1, pre_pos, true, is_greedy, false, false, 0.0f, false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/1);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                pending_sync_ = saved_pending_sync;
                pending_replay_m_ = saved_pending_replay_m;
                df_pending_commit_ = saved_df_pending_commit;
                df_kv_len_ = saved_df_kv_len;
                df_ring_max_written_ = saved_df_ring_max;
                if (!saved_quest_pages.empty()) {
                    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
                }
                kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal DFlash-throttled M=1 CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        if (!had_pending_work && cb2_gpu_ms > 0.1) {
            const float m1_ms = static_cast<float>(cb2_gpu_ms);
            df_m1_ms_ = (df_m1_ms_ > 0.0f) ? (0.75f * df_m1_ms_ + 0.25f * m1_ms) : m1_ms;
        }
        if (is_greedy) {
            next_tok = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
        } else {
            const float* lg = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            const size_t pn = sampler->extract_target_distribution(
                nullptr, 0u, 0u, lg, vocab_size_, cal_p_ids_, cal_p_probs_);
            next_tok = (pn > 0u) ? sampler->sample_from_dist(cal_p_ids_.data(), cal_p_probs_.data(), pn) : 0;
            if (pn > 0u) bonus_H = compute_dist_entropy(cal_p_probs_.data(), pn);
        }
        last_bonus_entropy_ = bonus_H;
        m1_gate_.observe_m1_skip(bonus_H);
        out_tokens.push_back(next_tok);
        pos_ = pre_pos + 1;
        df_kv_len_ = pos_;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, &anchor_token, 1, rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        push_history_token(anchor_token);
        if (kDfProf) {
            std::fprintf(stderr, "[df_prof] pos=%d throttle_m1=1 gate=%d ema=%.3f H=%.2f m1_ms=%.2f rnd_ms=%.2f rem=%d cb2=%.2fms\n",
                         pre_pos, gate_skip_m1 ? 1 : 0, df_ema_acc_, bonus_H, df_m1_ms_, df_round_ms_, df_throttle_skip_, cb2_gpu_ms);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (stats) {
            stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats->tokens_processed = 1;
            stats->mtp_accepted = 0;
            stats->mtp_drafted = 0;
            stats->pld_hits = 0;
        }
        return;
    }

    // Use a draft tree when the linear acceptance rate is low, and whenever spec_cap < B, so that a round
    // does not draft past the token budget.
    const bool use_m8_tree = (!used_pld) && (B == 8) && (df_ema_acc_ < 0.72f || spec_cap < B);

    @autoreleasepool {
        const int saved_rec_slot = rec_slot_;
        const bool saved_rec_wy[2] = { rec_slot_used_wy_[0], rec_slot_used_wy_[1] };
        const int saved_pending_replay_m = pending_replay_m_;
        const int saved_df_pending_commit = df_pending_commit_;
        const int saved_df_kv_len = df_kv_len_;
        const int saved_df_ring_max = df_ring_max_written_;
        std::vector<int> saved_quest_pages;
        if (sparse_kv_budget_ > 0) {
            saved_quest_pages.resize(static_cast<size_t>(num_layers_));
            for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
        }
        auto restore_verify_state = [&]() {
            rec_slot_ = saved_rec_slot;
            rec_slot_used_wy_[0] = saved_rec_wy[0];
            rec_slot_used_wy_[1] = saved_rec_wy[1];
            pending_replay_m_ = saved_pending_replay_m;
            if (!saved_quest_pages.empty()) {
                for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
            }
            if (!cow_ops.empty()) {
                kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
            }
            kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
            sync_page_table_gpu();
        };
        auto restore_all_state = [&]() {
            restore_verify_state();
            df_pending_commit_ = saved_df_pending_commit;
            df_kv_len_ = saved_df_kv_len;
            df_ring_max_written_ = saved_df_ring_max;
        };

        // Draft sampling parameters. Tree rounds divide the temperature by 0.85 and apply no top-k or top-p
        // cut; linear rounds use the sampler's settings.
        const float sel_rp = sampler ? sampler->config().repeat_penalty : 1.0f;
        const float sel_pp = sampler ? sampler->config().presence_penalty : 0.0f;
        const bool sampled_sel = !(is_greedy || sampler->config().temperature <= 0.0f);
        const bool kant_sel = use_m8_tree && sampled_sel;
        const float df_temp = sampled_sel ? (kant_sel ? (sampler->config().temperature / 0.85f) : sampler->config().temperature) : 0.0f;
        const int   df_topk = sampled_sel ? (kant_sel ? 0 : sampler->config().top_k) : 0;
        const float df_topp = sampled_sel ? (kant_sel ? 1.0f : sampler->config().top_p) : 1.0f;

        if (used_pld) {
            // Suffix verify in one command buffer. Rows are [anchor_token, draft[0..verify_K-1]].
            const int verify_B = verify_K + 1;
            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            for (int d = 0; d < verify_K; ++d) tid_ptr[d + 1] = draft[d];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, verify_B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (df_pending_commit_ > 0) {
                encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
                df_kv_len_ = df_pending_pos_ + df_pending_commit_;
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
                df_pending_commit_ = 0;
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_cow_page_copies(enc, cow_ops);
            encode_chunk(enc, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, compact_s);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash-PLD verify CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        } else if (use_m8_tree) {
            // Draft-tree round. The first command buffer runs the DFlash draft. While it runs, the CPU encodes
            // the verify command buffer against buf_tree_params_ and buf_gdn_tree_wy_params_, which are filled
            // once the tree is known.
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            if (use_cpu_embed_) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                cpu_embed_.gather_f32(&anchor_token, 1, df_h);
                const size_t row_f = static_cast<size_t>(hidden_size_);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * row_f, df_mask_embed_.data(), row_f * sizeof(float));
                }
            }

            // Tree rounds do not run dflash_candidate_select on the GPU: the CPU scores the candidates and
            // builds the tree after the draft completes.
            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_dflash_draft_step(enc1, pre_pos);
            [enc1 endEncoding];
            [cb1 commit];

            // Encode the verify command buffer on the CPU while the GPU runs the draft. A rollback restores
            // saved_quest_pages and rec_slot_used_wy_, so this also holds with Quest (--sparse-kv).
            const int capped_B = std::min(B, spec_cap);
            const float m_ratio = t8_tot / std::max(t4_tot, 1.0f);
            const bool allow_pre_cb2 = !prof_on_ && (buf_tree_params_ != nil) && (buf_dag_masks_ != nil);
            const bool dual_pre_cb2 = allow_pre_cb2 && (capped_B == B) && (m_ratio >= 1.05f && m_ratio <= 1.80f);
            const bool pre_uses_wy = (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                      buf_rec_wy_k_[0] != nil && buf_gdn_tree_wy_params_ != nil &&
                                      pso_gdn_tree_wy_verify_m8_ != nil && gdn_exec_.pso_tree_wy_commit() != nil);
            const uint32_t pre_pad0 = (last_m8_pad0_ <= 1u) ? 1u : 2u;
            int pre_M = (capped_B < B)
                ? capped_B
                : ((last_m8_chosen_ >= 2 && last_m8_chosen_ <= B)
                      ? last_m8_chosen_
                      : (((m_ratio >= 1.25f && df_ema_acc_ < 0.55f) ||
                          (m_ratio >= 1.22f && df_ema_acc_ < 0.42f)) ? 4 : B));

            auto restore_pre_meta = [&]() {
                rec_slot_ = saved_rec_slot;
                rec_slot_used_wy_[0] = saved_rec_wy[0];
                rec_slot_used_wy_[1] = saved_rec_wy[1];
                pending_replay_m_ = saved_pending_replay_m;
                if (!saved_quest_pages.empty()) {
                    for (int i = 0; i < num_layers_; ++i) {
                        states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
                    }
                }
            };
            auto encode_pre_candidate = [&](int cand_M, int& out_rec_slot, int& out_pend_m,
                                            bool out_rec_wy[2],
                                            std::vector<int>& out_qpages) -> id<MTLCommandBuffer> {
                restore_pre_meta();
                id<MTLCommandBuffer> cb_c = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb_c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                cur_tree_ = TreeParams{};
                cur_tree_.is_tree = 1u;
                cur_tree_.n_nodes = static_cast<uint32_t>(cand_M);
                cur_tree_.mask_base_pos = static_cast<uint32_t>(pre_pos);
                cur_tree_.pad0 = pre_pad0; // GDN fork slots: picks the 1-slot or 2-slot kernel (unused with Tree-WY)
                encode_chunk(enc2, cand_M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/true,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/cand_M, compact_s);
                cur_tree_ = TreeParams{};
                [enc2 endEncoding];
                out_rec_slot = rec_slot_;
                out_pend_m = pending_replay_m_;
                out_rec_wy[0] = rec_slot_used_wy_[0];
                out_rec_wy[1] = rec_slot_used_wy_[1];
                if (!saved_quest_pages.empty()) {
                    out_qpages.resize(static_cast<size_t>(num_layers_));
                    for (int i = 0; i < num_layers_; ++i) out_qpages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
                }
                return cb_c;
            };

            id<MTLCommandBuffer> cb2_pre_a = nil, cb2_pre_b = nil;
            int pre_a_M = 0, pre_b_M = 0;
            int pre_a_rec = saved_rec_slot, pre_a_pend = saved_pending_replay_m;
            int pre_b_rec = saved_rec_slot, pre_b_pend = saved_pending_replay_m;
            bool pre_a_wy[2] = { saved_rec_wy[0], saved_rec_wy[1] };
            bool pre_b_wy[2] = { saved_rec_wy[0], saved_rec_wy[1] };
            std::vector<int> pre_a_qp, pre_b_qp;
            if (dual_pre_cb2) {
                if (last_m8_chosen_ >= 2 && last_m8_chosen_ < B) {
                    pre_a_M = last_m8_chosen_;
                    if (last_m8_chosen_ <= 3) {
                        pre_b_M = (last_m8_chosen_ == 2) ? 3 : 4;
                    } else if (last_m8_chosen_ == 4 && df_ema_acc_ < 0.35f) {
                        pre_b_M = 2;
                    } else {
                        pre_b_M = B;
                    }
                } else {
                    pre_a_M = 4;
                    pre_b_M = B;
                }
                cb2_pre_a = encode_pre_candidate(pre_a_M, pre_a_rec, pre_a_pend, pre_a_wy, pre_a_qp);
                cb2_pre_b = encode_pre_candidate(pre_b_M, pre_b_rec, pre_b_pend, pre_b_wy, pre_b_qp);
            } else if (allow_pre_cb2) {
                pre_a_M = pre_M;
                cb2_pre_a = encode_pre_candidate(pre_M, pre_a_rec, pre_a_pend, pre_a_wy, pre_a_qp);
            }

            mi::CompletionSync::wait(cb1, /*low_latency_spin=*/true);
            if (cb1.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree CB1 error: ") +
                                         [[cb1.error localizedDescription] UTF8String]);
            }
            cb1_gpu_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;
            if (cb1_gpu_ms > 0.1) {
                const float c1 = static_cast<float>(cb1_gpu_ms);
                ema_df_cb1_ms_ = (ema_df_cb1_ms_ > 0.1f) ? (0.80f * ema_df_cb1_ms_ + 0.20f * c1) : c1;
            }

            // On the CPU: build a top-K DraftDist per node, then the tree with SubmodularTreeDP::build_dflash_btv_tree.
            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t* sel_h_f16   = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            const uint8_t* pred_cb_b    = reinterpret_cast<const uint8_t*>(dflash_->pred_codebook().host_ptr);
            const uint8_t* succ_cb_b    = reinterpret_cast<const uint8_t*>(dflash_->succ_codebook().host_ptr);
            const uint32_t df_K         = df_sel_top_k_;
            const uint32_t df_R         = static_cast<uint32_t>(dcfg.selector_rank);
            const uint32_t df_V         = static_cast<uint32_t>(vocab_size_);

            const bool apply_pen = (sampler != nullptr && sampler->has_penalties() && compactor_.ready());
            if (apply_pen) compactor_.sync_seen(sampler);
            const uint32_t* seen_words = apply_pen ? compactor_.seen_bitset_words() : nullptr;
            const size_t seen_len = apply_pen ? static_cast<size_t>(vocab_size_) : 0u;
            const float rel_raw = std::clamp(df_ema_d0_hit_ / std::max(df_ema_d0_pred_, 0.15f), 0.30f, 1.0f);
            const float rel_norm = (sampled_sel && df_ema_acc_ >= 0.28f)
                ? 1.0f
                : std::clamp(rel_raw / 0.85f, 0.35f, 1.0f);
            const float gamma_cal = rel_norm * rel_norm;
            const float base_plan_t = sampled_sel ? std::max(sampler->config().temperature, 0.1f) : 0.70f;
            const float cal_temp = std::clamp(base_plan_t / std::max(gamma_cal, 0.28f), base_plan_t, 2.50f);

            auto build_row_dist = [&](int row_d, int parent_tok, float temp_use, DraftDist& out_q) -> bool {
                out_q = DraftDist{};
                if (row_d < 0 || row_d >= K) return false;
                LogitCand scored[32];
                const uint32_t nv = dflash_score_bigram_row(
                    parent_tok, row_d, df_K, df_R, df_V,
                    topk_cands, sel_h_f16, pred_cb_b, succ_cb_b, scored);
                if (nv == 0u) return false;
                if (apply_pen) {
                    for (uint32_t j = 0u; j < nv; ++j) {
                        const uint32_t cid = scored[j].id;
                        const bool is_s = (seen_words != nullptr && cid < seen_len &&
                                           ((seen_words[cid >> 5u] >> (cid & 31u)) & 1u) != 0u) ||
                                          (anchor_token >= 0 && cid == static_cast<uint32_t>(anchor_token)) ||
                                          (parent_tok >= 0 && cid == static_cast<uint32_t>(parent_tok));
                        if (is_s) {
                            float v = scored[j].val;
                            if (sel_pp != 0.0f) v -= sel_pp;
                            if (sel_rp != 1.0f) v = (v > 0.0f) ? (v / sel_rp) : (v * sel_rp);
                            scored[j].val = v;
                        }
                    }
                    std::sort(scored, scored + nv, [](const LogitCand& a, const LogitCand& b) {
                        if (a.val != b.val) return a.val > b.val;
                        return a.id < b.id;
                    });
                }
                float ps[32]{};
                int ids[32]{};
                dflash_softmax_topW(scored, nv, temp_use, ps, ids, static_cast<int>(nv));
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < nv; ++j) {
                    if (ids[j] >= 0 && std::isfinite(ps[j]) && ps[j] > 0.0f) {
                        out_q.cands[cnt++] = LogitCand{ps[j], static_cast<uint32_t>(ids[j])};
                    }
                }
                if (cnt == 0u) return false;
                out_q.count = cnt;
                out_q.q_top1 = out_q.cands[0].val;
                out_q.sampled_id = out_q.cands[0].id;
                out_q.sampled_q = out_q.cands[0].val;
                out_q.alt_count = 0u;
                for (uint32_t j = 1u; j < cnt && out_q.alt_count < 3u; ++j) {
                    out_q.alt_id[out_q.alt_count++] = out_q.cands[j].id;
                }
                return true;
            };

            if (sampled_sel) {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists,
                                        df_topk, df_topp,
                                        sel_rp, sel_pp, seen_words, seen_len,
                                        static_cast<int>(df_K));
                active_df_dists = df_dists;
                use_sampled_q = true;
                if (df_dists[0].count > 0u) {
                    m8_raw_d0_pred = df_dists[0].cands[0].val;
                    m8_d0_mode1_id = static_cast<int>(df_dists[0].cands[0].id);
                }
            } else {
                use_sampled_q = false;
                int cur_pred = anchor_token;
                for (int d = 0; d < K; ++d) {
                    if (d == 0) {
                        DraftDist ref_q{};
                        if (build_row_dist(0, cur_pred, 0.70f, ref_q)) {
                            m8_raw_d0_pred = ref_q.q_top1;
                            m8_d0_mode1_id = static_cast<int>(ref_q.cands[0].id);
                        }
                    }
                    if (build_row_dist(d, cur_pred, cal_temp, df_dists[d])) {
                        draft[d] = static_cast<int>(df_dists[d].cands[0].id);
                        cur_pred = draft[d];
                    } else {
                        draft[d] = 0;
                    }
                }
            }

            const float child_dist_t = sampled_sel ? std::max(sampler->config().temperature, 1e-3f) : cal_temp;
            auto bigram_dist_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
                return build_row_dist(child_depth_idx, parent_tok, child_dist_t, out_q);
            };

            const uint32_t dp_m_max = static_cast<uint32_t>(capped_B);
            const bool is_m1_recovery_probe = (m1_gate_.consec_skips() > 0);
            const uint32_t dp_m_min = std::min<uint32_t>(is_m1_recovery_probe ? 4u : 2u, dp_m_max);
            float T_ms_m8[17]{};
            T_ms_m8[0] = 1.0f;
            T_ms_m8[1] = std::max(t1_ms, 1.0f);
            for (uint32_t m = 2u; m <= dp_m_max && m <= 16u; ++m) {
                const float gm = (m <= 4u) ? gdn4_ms : gdn8_ms;
                const float tm = static_cast<float>(estimate_verify_ms(static_cast<int>(m), /*is_wide=*/(m > 8u))) + gm + df1_ms;
                T_ms_m8[m] = std::max(T_ms_m8[m - 1u], tm);
            }

            int extra_det_toks[2]{};
            int num_extra_det = 0;
            if (pld_enabled_ && dflash_sr.n_branches >= 1 && dflash_sr.b[0].match_len >= 4 &&
                dflash_sr.b[0].cont_len >= 1 && dflash_sr.b[0].cont[0] >= 0) {
                extra_det_toks[num_extra_det++] = dflash_sr.b[0].cont[0];
            }

            SubmodularTreeDP dp_m8;
            const BtvTreeResult btr = dp_m8.build_dflash_btv_tree(
                m8_dag, anchor_token, static_cast<uint32_t>(pre_pos), K,
                T_ms_m8, sampled_sel, sampler,
                df_dists, m8_btv_dists, 16,
                bigram_dist_fn,
                dp_m_max, dp_m_min,
                num_extra_det > 0 ? extra_det_toks : nullptr, num_extra_det,
                pld_enabled_ ? &suffix_cache_ : nullptr,
                pld_enabled_ ? &token_history_ : nullptr,
                last_suffix_src_pos_, last_suffix_from_sess_,
                sampled_sel ? BtvTreeMode::AUTO : BtvTreeMode::GREEDY_PQ,
                sampled_sel ? &temp_cal_ : nullptr,
                m1_gate_.accept_mean()
            );
            m8_btv_num_dists = btr.num_dists;
            if (m8_dag.n_nodes < 2u && capped_B >= 2) {
                m8_dag.add_node(draft[0] >= 0 ? draft[0] : 0, 0, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
            }
            reorder_dag_spine_first(m8_dag);
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();

            const int M8 = static_cast<int>(m8_dag.n_nodes);
            int parents_m8[16];
            bool is_linear_m8 = true;
            for (int i = 0; i < M8; ++i) {
                parents_m8[i] = static_cast<int>(m8_dag.parent[i]);
                if (parents_m8[i] != i - 1) is_linear_m8 = false;
            }
            TreeParams final_tp = make_tree_params(parents_m8, M8, static_cast<uint32_t>(pre_pos));
            last_m8_chosen_ = M8;
            last_m8_pad0_ = final_tp.pad0;

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int i = 0; i < M8; ++i) tid_ptr[i] = m8_dag.token_id[i];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, M8, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb2 = nil;
            bool prof_round = false;
            const bool hit_a = (cb2_pre_a != nil) && (M8 == pre_a_M) && (pre_uses_wy || final_tp.pad0 <= pre_pad0);
            const bool hit_b = (!hit_a) && (cb2_pre_b != nil) && (M8 == pre_b_M) && (pre_uses_wy || final_tp.pad0 <= pre_pad0);
            if (hit_a || hit_b) {
                std::memcpy([(id<MTLBuffer>)buf_tree_params_ contents], &final_tp, sizeof(final_tp));
                if (buf_gdn_tree_wy_params_ != nil) {
                    GdnTreeWyParams wyp{};
                    wyp.M         = static_cast<uint32_t>(M8);
                    wyp.Hk        = static_cast<uint32_t>(lin_num_k_heads_);
                    wyp.Hv        = static_cast<uint32_t>(lin_num_v_heads_);
                    wyp.Dk        = static_cast<uint32_t>(lin_head_k_dim_);
                    wyp.Dv        = static_cast<uint32_t>(lin_head_v_dim_);
                    wyp.v_stride  = static_cast<uint32_t>(lin_conv_dim_);
                    wyp.v_offset  = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
                    wyp.slot_base = 0u;
                    wyp.out_base  = 0u;
                    for (int t = 0; t < M8 && t < 8; ++t) {
                        wyp.parent[t] = parents_m8[t];
                        wyp.mask[t]   = 0u;
                    }
                    std::memcpy([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], &wyp, sizeof(wyp));
                }
                uint32_t mn_qp = 0u, mx_kv = 0u;
                fill_dag_masks_from_tree(
                    final_tp, reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]), mn_qp, mx_kv);
                cb2 = hit_a ? cb2_pre_a : cb2_pre_b;
                rec_slot_ = hit_a ? pre_a_rec : pre_b_rec;
                pending_replay_m_ = hit_a ? pre_a_pend : pre_b_pend;
                rec_slot_used_wy_[0] = hit_a ? pre_a_wy[0] : pre_b_wy[0];
                rec_slot_used_wy_[1] = hit_a ? pre_a_wy[1] : pre_b_wy[1];
                const auto& win_qp = hit_a ? pre_a_qp : pre_b_qp;
                if (!win_qp.empty()) {
                    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = win_qp[static_cast<size_t>(i)];
                }
            } else {
                restore_pre_meta();
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                prof_round = prof_on_ && (M8 == 8);
                struct ProfGuard {
                    Qwen38Model* self;
                    bool active;
                    ~ProfGuard() { if (active) { self->prof_cb_ = nil; self->prof_cur_enc_ = nil; } }
                } prof_guard{this, prof_round};
                id<MTLComputeCommandEncoder> enc2 = prof_round
                    ? (id<MTLComputeCommandEncoder>)prof_begin(cb2, "pre")
                    : [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                cur_tree_ = is_linear_m8 ? TreeParams{} : final_tp;
                encode_chunk(enc2, M8, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/M8, compact_s);
                cur_tree_ = TreeParams{};
                if (prof_round) { enc2 = (id<MTLComputeCommandEncoder>)prof_cur_enc_; }
                [enc2 endEncoding];
            }
            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.error) {
                restore_verify_state();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree CB2 error: ") +
                                         [[cb2.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
            if (prof_round) prof_finish_round(cb2_gpu_ms);
            if (cb2_gpu_ms > 0.5) {
                const int eff_ctx_ema = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_) ? sparse_kv_budget_ : pre_pos;
                const double ctx_k_ema = static_cast<double>(eff_ctx_ema) * 1e-3;
                const double kv_bs = (kv_bits_ == 16) ? 1.75 : ((kv_bits_ == 4) ? 0.62 : 1.0);
                const double fa_gs = (static_cast<double>(num_layers_ / std::max(1, full_attn_interval_)) / 16.0) *
                                     (static_cast<double>(num_kv_heads_) * static_cast<double>(head_dim_) / (4.0 * 256.0));
                const bool reg4d_on   = (head_dim_ == 256 && attn_exec_.pso_p1_reg4d(0) != nil);
                const bool attn_2d_on = (attn_exec_.pso_p1_2d() != nil);
                const int gqa_ema     = num_heads_ / std::max(1, num_kv_heads_);
                const bool bq48_on    = (head_dim_ == 256 && M8 * gqa_ema > 24 && attn_exec_.pso_p1_2d_bq48() != nil);
                const double kv_bs_eff = reg4d_on
                    ? ((kv_bits_ == 16) ? 1.50 : ((kv_bits_ == 4) ? 0.96 : 1.0))
                    : kv_bs;
                const double m8_slope = reg4d_on
                    ? ((M8 == 2) ? 0.105 : ((M8 <= 4) ? 0.146 : ((M8 == 5) ? 0.184 : 0.275)))
                    : (bq48_on ? 0.310 : (attn_2d_on ? 0.334 : 0.365));
                const double attn_slope = (reg4d_on
                    ? m8_slope
                    : ((M8 <= 4) ? (attn_2d_on ? 0.175 : 0.193) : m8_slope)) * fa_gs * kv_bs_eff * bw_scale;
                const double gdn_sub = (M8 <= 4) ? static_cast<double>(gdn4_ms) : static_cast<double>(gdn8_ms);
                const double prior_m_base = (M8 == 2) ? 34.4 : ((M8 == 3) ? 38.0 : ((M8 <= 4) ? 39.9 : 41.9));
                const double canon_base   = (M8 <= 4) ? 39.9 : 41.9;
                const double prior_b      = prior_m_base * static_cast<double>(mem_scale);
                const double obs_raw      = std::clamp(cb2_gpu_ms - attn_slope * ctx_k_ema - gdn_sub, 0.4 * prior_b, 2.5 * prior_b);
                const double obs_base     = obs_raw * (canon_base / prior_m_base);
                const int bslot = (M8 <= 4) ? 0 : 1;
                ema_df_base_ms_[bslot] = (ema_df_base_ms_[bslot] > 0.1f)
                    ? (0.80f * ema_df_base_ms_[bslot] + 0.20f * static_cast<float>(obs_base))
                    : static_cast<float>(obs_base);
            }
            ran_m8_tree = true;
            verify_K = std::max(1, M8 - 1);
            m8_spine_len = 0;
            for (int i = 1; i < M8; ++i) {
                if (m8_dag.branch_id[i] == 0u) ++m8_spine_len;
            }
            if (m8_spine_len <= 0) m8_spine_len = verify_K;
        } else if (df_use_1cb_) {
            // One command buffer: draft, candidate selection and target verify run on the GPU with no CPU step between.
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            use_sampled_q = sampled_sel;

            DFlashGpuSelectArgs sargs{};
            sargs.topk_cands_buf      = buf_df_topk_out_;
            sargs.sel_h_f16_buf       = buf_df_sel_h_;
            sargs.out_token_ids_buf   = buf_token_ids_;
            sargs.out_draft_dists_buf = sampled_sel ? buf_draft_dists_ : nil;
            if (sampler != nullptr && sampler->has_penalties() && compactor_.ready()) {
                compactor_.sync_seen(sampler);
                sargs.seen_mask_buf = compactor_.seen_bitset_buffer();
                sargs.seen_mask_len = static_cast<uint32_t>(vocab_size_);
            }
            sargs.anchor_token        = anchor_token;
            sargs.sampled             = sampled_sel;
            sargs.write_anchor_at_0   = true;
            sargs.temperature         = df_temp;
            sargs.seed                = sampled_sel ? sampler->next_seed() : 0ull;
            sargs.top_k               = df_topk;
            sargs.top_p               = df_topp;
            sargs.repeat_penalty      = sel_rp;
            sargs.presence_penalty    = sel_pp;
            sargs.cand_k              = df_sel_top_k_;

            const int verify_B = verify_B_cap;
            verify_K = std::max(1, verify_B - 1);
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_cow_page_copies(enc, cow_ops);
            encode_dflash_draft_step(enc, pre_pos);
            dflash_->encode_candidate_select(enc, df_pso_.cand_select, sargs);
            encode_chunk(enc, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, compact_s);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal 1-CB DFlash draft+verify CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb1_gpu_ms = 0.0;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;

            const int* tid_ptr = reinterpret_cast<const int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int d = 0; d < verify_K; ++d) draft[d] = tid_ptr[d + 1];
            if (sampled_sel) {
                active_df_dists = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
            }
        } else {
            // Two command buffers with candidate selection on the CPU between them (used with CPU embedding).
            const int verify_B = verify_B_cap;
            verify_K = std::max(1, verify_B - 1);
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            if (use_cpu_embed_) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                cpu_embed_.gather_f32(&anchor_token, 1, df_h);
                const size_t row_f = static_cast<size_t>(hidden_size_);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * row_f, df_mask_embed_.data(), row_f * sizeof(float));
                }
            }

            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_dflash_draft_step(enc1, pre_pos);
            [enc1 endEncoding];
            [cb1 commit];

            const bool allow_pre_cb2 = true;
            id<MTLCommandBuffer> cb2 = nil;
            if (allow_pre_cb2) {
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                encode_chunk(enc2, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, compact_s);
                [enc2 endEncoding];
            }

            mi::CompletionSync::wait(cb1, /*low_latency_spin=*/true);
            if (cb1.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash draft CB error: ") +
                                         [[cb1.error localizedDescription] UTF8String]);
            }
            cb1_gpu_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;

            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t* sel_h_f16   = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            const bool use_seen_bits = (sampler != nullptr && sampler->has_penalties() && compactor_.ready());
            if (use_seen_bits) compactor_.sync_seen(sampler);
            const uint32_t* seen_ptr = use_seen_bits ? compactor_.seen_bitset_words() : nullptr;
            const size_t seen_len    = use_seen_bits ? static_cast<size_t>(vocab_size_) : 0u;
            if (!sampled_sel) {
                dflash_->select_greedy(anchor_token, topk_cands, sel_h_f16, draft,
                                       sel_rp, sel_pp, seen_ptr, seen_len,
                                       static_cast<int>(df_sel_top_k_));
                use_sampled_q = false;
            } else {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists,
                                        df_topk, df_topp,
                                        sel_rp, sel_pp, seen_ptr, seen_len,
                                        static_cast<int>(df_sel_top_k_));
                use_sampled_q = true;
            }
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            for (int d = 0; d < verify_K; ++d) tid_ptr[d + 1] = draft[d];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, verify_B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            if (!allow_pre_cb2) {
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                encode_chunk(enc2, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, compact_s);
                [enc2 endEncoding];
            }

            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.error) {
                restore_verify_state();
                throw std::runtime_error(std::string("Metal DFlash verify CB error: ") +
                                         [[cb2.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
        }
    }

    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    // Verification. Greedy accepts drafts equal to the target argmax; sampling uses tree or block verification.
    int accepted = 0;
    int bonus_tok = 0;
    bool hit_eos_stop = false;
    uint32_t win_path[MAX_VERIFY] = {};
    int committed_toks[MAX_VERIFY] = {};
    bool path_noncontig = false;

    if (ran_m8_tree) {
        WideDagVerifyResult vr{};
        if (is_greedy) {
            const uint32_t* u_preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
            int32_t i_preds[MAX_VERIFY];
            for (uint32_t i = 0; i < m8_dag.n_nodes; ++i) i_preds[i] = static_cast<int32_t>(u_preds[i]);
            vr = verify_wide_dag_greedy_argmax(m8_dag, i_preds);
        } else {
            const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
            const LogitCand* all_cands = (v_margin > 0.0f && compactor_.ready()) ? compactor_.cands_host() : nullptr;
            const uint32_t* cand_cnts  = (v_margin > 0.0f && compactor_.ready()) ? compactor_.counts_host() : nullptr;
            bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
            if (!need_full) {
                for (uint32_t r = 0; r < m8_dag.n_nodes; ++r) {
                    if (cand_cnts[r] == 0u || cand_cnts[r] > MAX_VERIFY_CANDS) { need_full = true; break; }
                }
            }
            id tmp_logits = nil;
            const float* all_logits = need_full ? read_private_verify_rows_tmp(buf_mtp_logits_, m8_dag.n_nodes, tmp_logits) : nullptr;
            vr = verify_wide_dag_btv(
                m8_dag, *sampler, all_logits, vocab_size_, all_cands, cand_cnts, MAX_VERIFY_CANDS,
                (use_sampled_q && m8_btv_num_dists > 0) ? m8_btv_dists : nullptr,
                use_sampled_q ? m8_btv_num_dists : 0,
                /*observe_tokens=*/has_pen, /*use_gumbel_clock=*/!has_pen,
                &info_.eos_token_ids);
        }
        // Stop at an EOS inside the path and record the winning path.
        win_path[0] = 0u;
        committed_toks[0] = anchor_token;
        for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
            const int tok = vr.emitted_tokens[i];
            out_tokens.push_back(tok);
            if (i + 1 < vr.accepted_nodes.size() && !is_eos_token(tok)) {
                ++accepted;
                win_path[accepted] = static_cast<uint32_t>(vr.accepted_nodes[i + 1]);
                committed_toks[accepted] = m8_dag.token_id[win_path[accepted]];
            } else {
                bonus_tok = tok;
                if (is_eos_token(tok)) hit_eos_stop = true;
                break;
            }
        }
        for (int j = 0; j <= accepted; ++j) {
            if (win_path[j] != static_cast<uint32_t>(j)) { path_noncontig = true; break; }
        }
    } else if (is_greedy) {
        const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
        for (int d = 0; d < verify_K; ++d) {
            if (static_cast<int>(preds[d]) == draft[d]) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                ++accepted;
            } else {
                break;
            }
        }
        if (!hit_eos_stop) {
            bonus_tok = static_cast<int>(preds[accepted]);
            out_tokens.push_back(bonus_tok);
        }
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    } else if (use_sampled_q) {
        // Linear block verification (Sun et al. 2024, Algorithm 2).
        const LogitCand* all_cands = (v_margin > 0.0f && compactor_.ready()) ? compactor_.cands_host() : nullptr;
        const uint32_t* cand_cnts  = (v_margin > 0.0f && compactor_.ready()) ? compactor_.counts_host() : nullptr;
        bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
        if (!need_full) {
            for (int d = 0; d <= verify_K; ++d) {
                if (cand_cnts[d] == 0u || cand_cnts[d] > MAX_VERIFY_CANDS) { need_full = true; break; }
            }
        }
        id tmp_logits = nil;
        const float* all_logits = need_full ? read_private_verify_rows_tmp(buf_mtp_logits_, static_cast<uint32_t>(verify_K + 1), tmp_logits) : nullptr;
        const float* lg_rows[MAX_VERIFY + 1]{};
        const LogitCand* gc_rows[MAX_VERIFY + 1]{};
        for (int d = 0; d <= verify_K; ++d) {
            lg_rows[d] = all_logits ? (all_logits + static_cast<size_t>(d) * vocab_size_) : nullptr;
            gc_rows[d] = all_cands ? (all_cands + static_cast<size_t>(d) * MAX_VERIFY_CANDS) : nullptr;
        }
        int eos_for_call = info_.eos_token_ids.empty() ? -1 : info_.eos_token_ids[0];
        for (int d = 0; d < verify_K; ++d) {
            if (is_eos_token(draft[d])) { eos_for_call = draft[d]; break; }
        }
        const LinearBlockVerifyResult lbr = sampler->verify_linear_block(
            verify_K, draft, active_df_dists, all_logits ? lg_rows : nullptr, vocab_size_,
            all_cands ? gc_rows : nullptr,
            cand_cnts,
            all_cands ? MAX_VERIFY_CANDS : 0u,
            /*observe_tokens=*/true, eos_for_call);
        accepted = lbr.accepted_count;
        bonus_tok = lbr.bonus_token;
        hit_eos_stop = lbr.stopped_at_eos || is_eos_token(bonus_tok);
        for (int d = 0; d < accepted; ++d) out_tokens.push_back(draft[d]);
        out_tokens.push_back(bonus_tok);
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    } else {
        const LogitCand* all_cands = compactor_.cands_host();
        const uint32_t* cand_cnts  = compactor_.counts_host();
        auto lazy_df_row_lg = [&](int row_idx) -> const float* {
            if (v_margin > 0.0f && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= MAX_VERIFY_CANDS) return nullptr;
            return read_private_verify_row(buf_mtp_logits_, static_cast<uint32_t>(row_idx));
        };
        const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
        const bool use_clock_det = (!use_sampled_q && !has_pen);
        bool stopped = false;
        for (int d = 0; d < verify_K; ++d) {
            const float* row_lg        = lazy_df_row_lg(d);
            const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(d) * MAX_VERIFY_CANDS) : nullptr;
            bool ok = false;
            int tok = 0;
            if (use_clock_det) {
                tok = sampler->sample_gumbel_clock(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_,
                    static_cast<uint64_t>(pre_pos + d));
                ok = (tok == draft[d]);
            } else {
                const DraftDist* dd = use_sampled_q ? &active_df_dists[d] : nullptr;
                tok = sampler->sample_or_accept_draft_dist(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_, draft[d], dd, ok);
            }
            if (ok) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    stopped = true;
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                sampler->observe(draft[d]);
                ++accepted;
            } else {
                bonus_tok = tok;
                out_tokens.push_back(bonus_tok);
                stopped = true;
                break;
            }
        }
        if (!stopped) {
            const float* last_lg        = lazy_df_row_lg(verify_K);
            const LogitCand* last_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(verify_K) * MAX_VERIFY_CANDS) : nullptr;
            bonus_tok = use_clock_det
                ? sampler->sample_gumbel_clock(
                      last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_,
                      static_cast<uint64_t>(pre_pos + verify_K))
                : sampler->sample_from_cands(last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_);
            out_tokens.push_back(bonus_tok);
        }
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    }

    // Advance the suffix continuation if every draft was accepted and the bonus token matches it; otherwise drop it.
    if (from_suffix_stream && accepted == verify_K && !hit_eos_stop && !is_eos_token(bonus_tok) &&
        (df_suffix_pos_ + verify_K) < df_suffix_len_ &&
        bonus_tok == df_suffix_buf_[df_suffix_pos_ + verify_K]) {
        df_suffix_pos_ += verify_K + 1;
        df_suffix_expect_anchor_ = bonus_tok;
    } else {
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
    }

    // Update the DFlash acceptance EMA, the M=1 gate, the temperature calibrator and the throttle.
    if (!used_pld) {
        const float rnd_ms = static_cast<float>(cb1_gpu_ms + cb2_gpu_ms);
        if (rnd_ms > 0.1f) {
            df_round_ms_ = (df_round_ms_ > 0.0f) ? (0.75f * df_round_ms_ + 0.25f * rnd_ms) : rnd_ms;
        }
        // On tree rounds, divide accepted tokens by the spine length, floored at 4. Without the floor a
        // shallow tree that accepts one token would count as a full acceptance and inflate df_ema_acc_.
        const int eff_denom = ran_m8_tree ? std::max(4, m8_spine_len) : std::max(1, verify_K);
        const float acc_rate = std::min(1.0f, static_cast<float>(accepted) / static_cast<float>(eff_denom));
        df_ema_acc_ = 0.75f * df_ema_acc_ + 0.25f * acc_rate;
        if (accepted == 0) {
            ++df_zero_streak_;
        } else {
            df_zero_streak_ = 0;
        }
        if (!ran_m8_tree && use_sampled_q && active_df_dists != nullptr && verify_K > 0) {
            float confs[8] = {};
            const int nk = std::min(verify_K, 8);
            for (int d = 0; d < nk; ++d) {
                confs[d] = 0.5f * active_df_dists[d].q_top1 + 0.5f * active_df_dists[d].sampled_q;
            }
            df_dyn_horizon_.observe(nk, accepted, confs);
        }
        if (ran_m8_tree && m8_raw_d0_pred >= 0.0f) {
            const int emitted_d0 = (accepted >= 1) ? committed_toks[1] : bonus_tok;
            const float d0_hit = (m8_d0_mode1_id >= 0 && emitted_d0 == m8_d0_mode1_id) ? 1.0f : 0.0f;
            df_ema_d0_hit_  = 0.80f * df_ema_d0_hit_  + 0.20f * d0_hit;
            df_ema_d0_pred_ = 0.80f * df_ema_d0_pred_ + 0.20f * m8_raw_d0_pred;
        }
        float bonus_H = -1.0f;
        if (!is_greedy) {
            const LogitCand* all_cands = (v_margin > 0.0f && compactor_.ready()) ? compactor_.cands_host() : nullptr;
            const uint32_t* cand_cnts  = (v_margin > 0.0f && compactor_.ready()) ? compactor_.counts_host() : nullptr;
            auto lazy_cal_row_lg = [&](uint32_t r_idx) -> const float* {
                if (all_cands && cand_cnts && cand_cnts[r_idx] > 0u && cand_cnts[r_idx] <= MAX_VERIFY_CANDS) return nullptr;
                return read_private_verify_row(buf_mtp_logits_, r_idx);
            };
            const uint32_t b_row = win_path[accepted];
            bool b_row_extracted = false;
            if (use_sampled_q) {
                const int max_cal_d = std::min(accepted, std::min(verify_K, K) - 1);
                for (int d = 0; d <= max_cal_d; ++d) {
                    if (ran_m8_tree && d > 0 && committed_toks[d] != draft[d - 1]) break;
                    const DraftDist& q_raw = ran_m8_tree ? df_dists[d] : active_df_dists[d];
                    if (q_raw.count < 2u) continue;
                    const uint32_t r_idx = win_path[d];
                    const size_t pn = sampler->extract_target_distribution(
                        all_cands ? (all_cands + static_cast<size_t>(r_idx) * MAX_VERIFY_CANDS) : nullptr,
                        cand_cnts ? cand_cnts[r_idx] : 0u,
                        all_cands ? MAX_VERIFY_CANDS : 0u,
                        lazy_cal_row_lg(r_idx),
                        vocab_size_, cal_p_ids_, cal_p_probs_);
                    if (pn > 0u) {
                        temp_cal_.update_depth(d, cal_p_ids_.data(), cal_p_probs_.data(), pn, q_raw);
                        if (r_idx == b_row) {
                            bonus_H = compute_dist_entropy(cal_p_probs_.data(), pn);
                            b_row_extracted = true;
                        }
                    }
                }
            }
            if (!b_row_extracted) {
                const size_t b_pn = sampler->extract_target_distribution(
                    all_cands ? (all_cands + static_cast<size_t>(b_row) * MAX_VERIFY_CANDS) : nullptr,
                    cand_cnts ? cand_cnts[b_row] : 0u,
                    all_cands ? MAX_VERIFY_CANDS : 0u,
                    lazy_cal_row_lg(b_row),
                    vocab_size_, cal_p_ids_, cal_p_probs_);
                if (b_pn > 0u) bonus_H = compute_dist_entropy(cal_p_probs_.data(), b_pn);
            }
        }
        last_bonus_entropy_ = bonus_H;
        m1_gate_.observe(accepted, ran_m8_tree ? std::max(1, m8_spine_len) : std::max(1, verify_K), bonus_H);
        const int z_thresh = ran_m8_tree ? 6 : 4;
        if (accepted == 0 && df_zero_streak_ >= z_thresh && df_round_ms_ > 0.1f) {
            const float est_m1_ms = (df_m1_ms_ > 0.1f) ? df_m1_ms_ : (0.72f * df_round_ms_);
            const float cost_ratio = std::clamp(df_round_ms_ / est_m1_ms, 1.05f, 3.0f);
            const float expected_toks = 1.0f + static_cast<float>(verify_K) * df_ema_acc_;
            if (expected_toks < 0.94f * cost_ratio) {
                df_throttle_skip_ = 12;
            }
        }
    } else {
        wide_hazard_est_.observe(accepted, verify_K);
        if (accepted >= 2) {
            df_ema_acc_ = std::max(df_ema_acc_, 0.30f);
            df_zero_streak_ = 0;
        }
    }
    wide_last_acc_ = used_pld ? accepted : 0;
    if (wide_miss_cooldown_ > 0) --wide_miss_cooldown_;
    if (used_pld) {
        if (last_suffix_src_pos_ >= 0) {
            last_suffix_src_pos_ += static_cast<int32_t>(accepted + 1);
            last_suffix_stale_steps_ = 0;
        }
    } else if (last_suffix_src_pos_ >= 0) {
        if (++last_suffix_stale_steps_ >= 4) {
            last_suffix_src_pos_ = -1;
            last_suffix_stale_steps_ = 0;
        }
    }

    const int win_len = accepted + 1;
    if (path_noncontig) {
        // A non-contiguous tree branch won. encode_kv_compact_path() must run before kv_pool_.commit_tokens(),
        // which releases the speculative source pages past pre_pos + win_len.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (dflash_loaded_) {
                const size_t row_bytes = dflash_->config().target_layer_ids.size() *
                                         static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (int j = 0; j < win_len; ++j) {
                    if (win_path[j] != static_cast<uint32_t>(j)) {
                        [blit copyFromBuffer:(id<MTLBuffer>)buf_df_capture_
                                sourceOffset:static_cast<size_t>(win_path[j]) * row_bytes
                                    toBuffer:(id<MTLBuffer>)buf_df_capture_
                           destinationOffset:static_cast<size_t>(j) * row_bytes
                                        size:row_bytes];
                    }
                }
                [blit endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_kv_compact_path(enc, pre_pos, win_path, win_len);
            encode_gdn_replay_compute(enc, win_len, win_path);
            if (dflash_loaded_) {
                encode_dflash_context_commit(enc, 0, win_len, pre_pos);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree non-contig commit error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        if (dflash_loaded_) {
            df_kv_len_ = pre_pos + win_len;
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        }
        pending_sync_ = false;
        pending_replay_m_ = 0;
        pending_path_noncontig_ = false;
        pending_path_len_ = 0;
        df_pending_commit_ = 0;
    } else {
        // Contiguous path: defer the GDN replay and the DFlash context commit to the next round's command buffer.
        pending_sync_ = true;
        pending_replay_m_ = win_len;
        pending_path_noncontig_ = false;
        pending_path_len_ = static_cast<uint32_t>(win_len);
        for (int j = 0; j < win_len; ++j) pending_path_[j] = static_cast<uint32_t>(j);
        df_pending_commit_ = win_len;
        df_pending_pos_ = pre_pos;
    }

    pos_ = pre_pos + win_len;
    kv_pool_.commit_tokens(active_kv_pages_, pre_pos, committed_toks, win_len, rope_delta_, active_img_sig_);
    sync_page_table_gpu();
    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);
    push_history_tokens_batch(committed_toks, static_cast<size_t>(win_len), false);

    if (kDfProf) {
        std::fprintf(stderr, "[df_prof] pos=%d acc=%d/%d pld=%d tree=%d nc=%d ema=%.2f cb1=%.2fms sel=%.1fus cb2=%.2fms\n",
                     pre_pos, accepted, verify_K, used_pld ? 1 : 0, ran_m8_tree ? 1 : 0, path_noncontig ? 1 : 0,
                     df_ema_acc_, cb1_gpu_ms, sel_us, cb2_gpu_ms);
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = win_len;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = verify_K;
        stats->pld_hits = used_pld ? 1 : 0;
    }
}

void Qwen38Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    if (dflash_loaded_) {
        if (pos_ + dflash_->config().block_size > max_seq_len_) {
            int nxt = forward_greedy(anchor_token, stats);
            out_tokens.push_back(nxt);
            return;
        }
        forward_dflash_impl(anchor_token, nullptr, out_tokens, stats);
        return;
    }
    if (!mtp_loaded_ || pos_ + MAX_VERIFY > max_seq_len_ ||
        (max_spec_tokens_ > 0 && max_spec_tokens_ <= 1)) {
        int nxt = forward_greedy(anchor_token, stats);
        out_tokens.push_back(nxt);
        return;
    }
    forward_mtp_tree_impl(anchor_token, nullptr, out_tokens, stats);
}

void Qwen38Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    if (dflash_loaded_) {
        if (pos_ + dflash_->config().block_size > max_seq_len_) {
            const float* lg = forward(&anchor_token, 1, nullptr, stats);
            out_tokens.push_back(sampler.sample(lg, vocab_size_));
            return;
        }
        forward_dflash_impl(anchor_token, &sampler, out_tokens, stats);
        return;
    }
    if (!mtp_loaded_ || pos_ + MAX_VERIFY > max_seq_len_ ||
        (max_spec_tokens_ > 0 && max_spec_tokens_ <= 1)) {
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, vocab_size_));
        return;
    }
    forward_mtp_tree_impl(anchor_token, &sampler, out_tokens, stats);
}


} // namespace mi
