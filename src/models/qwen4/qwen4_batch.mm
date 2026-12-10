// Multi-sequence slot management and batched decode (B = 2..4) for Qwen4Model.
#include "qwen4_impl.hpp"

namespace mi {

void Qwen4Model::Impl::wait_snapshot_blits() {
    for (auto& s : ram_snapshots) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
    }
}

std::vector<id> Qwen4Model::Impl::collect_slot_buffers(const SeqSlot& s) const {
    std::vector<id> out;
    auto push = [&](id b) {
        if (b != nil) out.push_back(b);
    };
    for (const q4m::GdnState& g : s.gdn) {
        push(g.conv);
        push(g.ssm);
        push(g.conv_next);
    }
    for (id r : s.qsa_rings) push(r);
    for (const auto& ps : s.ple_seqs) {
        if (!ps) continue;
        for (id b : q4m::Ple::seq_buffers(*ps)) push(b);
    }
    push(s.buf_kv_pt);
    push(s.buf_mtp_pt);
    push(s.mtp_qsa_ring);
    push(s.mtp_hlast);
    push(s.mtp_hpend);
    for (id b : s.df_k_cache) push(b);
    for (id b : s.df_v_cache) push(b);
    return out;
}

void Qwen4Model::Impl::register_extra_buffers(const std::vector<id>& bufs) {
    if (!ctx.supports_residency_set() || bufs.empty()) return;
    ctx.add_resident_allocations(bufs, /*commit_now=*/true, /*required=*/true);
    res_allocs.insert(res_allocs.end(), bufs.begin(), bufs.end());
}

void Qwen4Model::Impl::unregister_extra_buffers(const std::vector<id>& bufs) {
    if (!ctx.supports_residency_set() || bufs.empty()) return;
    ctx.remove_resident_allocations(bufs, /*commit_now=*/true);
    std::unordered_set<const void*> dead;
    dead.reserve(bufs.size());
    for (id b : bufs) dead.insert((__bridge const void*)b);
    res_allocs.erase(
        std::remove_if(res_allocs.begin(), res_allocs.end(),
                       [&](id b) { return dead.count((__bridge const void*)b) != 0u; }),
        res_allocs.end());
}

std::unique_ptr<Qwen4Model::Impl::SeqSlot> Qwen4Model::Impl::make_seq_slot(bool empty_shell) {
    auto s = std::make_unique<SeqSlot>();
    s->qsa_rings.assign(kv.size(), nil);
    s->ple_seqs.reserve(ples.size());
    if (empty_shell) {
        for (const auto& p : ples) s->ple_seqs.push_back(p->new_seq(nil));
        return s;
    }

    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    auto buf = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: sequence slot buffer allocation failed");
        return b;
    };

    s->gdn.reserve(gdn.size());
    for (size_t j = 0; j < gdn.size(); ++j) s->gdn.push_back(br.new_gdn_state());
    if (bd.qsa) {
        for (size_t j = 0; j < kv.size(); ++j) s->qsa_rings[j] = br.qsa().new_state(0).ring;
    }
    for (const auto& p : ples) s->ple_seqs.push_back(p->new_seq(dev));

    const size_t max_pages = (static_cast<size_t>(ctx_limit) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
    s->buf_kv_pt = buf(std::max<size_t>(max_pages, 64u) * sizeof(uint32_t), true);
    std::memset([(id<MTLBuffer>)s->buf_kv_pt contents], 0, [(id<MTLBuffer>)s->buf_kv_pt length]);

    if (mtp.on) {
        s->buf_mtp_pt = buf(std::max<size_t>(max_pages, 64u) * sizeof(uint32_t), true);
        std::memset([(id<MTLBuffer>)s->buf_mtp_pt contents], 0, [(id<MTLBuffer>)s->buf_mtp_pt length]);
        if (mtp_has_qsa) s->mtp_qsa_ring = br.qsa().new_state(0).ring;
        const size_t hcd_bytes = size_t(dims.HC) * dims.D * sizeof(float);
        s->mtp_hlast = buf(hcd_bytes, false);
        s->mtp_hpend = buf(hcd_bytes, false);
    }

    if (df.on && df.engine) {
        const DFlashConfig& c = df.engine->config();
        const size_t ring_sz = size_t(c.num_kv_heads) * size_t(c.sliding_window) * size_t(c.head_dim) * sizeof(uint16_t);
        s->df_k_cache.resize(static_cast<size_t>(c.num_layers), nil);
        s->df_v_cache.resize(static_cast<size_t>(c.num_layers), nil);
        for (int l = 0; l < c.num_layers; ++l) {
            s->df_k_cache[static_cast<size_t>(l)] = buf(ring_sz, false);
            s->df_v_cache[static_cast<size_t>(l)] = buf(ring_sz, false);
        }
        s->df_dyn = df.dyn;
        s->df_dyn.reset_cal();
    }

    s->suffix_compact_epoch = s->suffix_sess.compact_epoch();
    return s;
}

void Qwen4Model::Impl::swap_live_with(SeqSlot& s) {
    std::swap(pos, s.pos);
    gdn.swap(s.gdn);
    for (size_t j = 0; j < kv.size(); ++j) std::swap(kv[j].idx.ring, s.qsa_rings[j]);
    for (size_t j = 0; j < ples.size(); ++j) ples[j]->swap_seq(*s.ple_seqs[j]);
    active_kv_pages.swap(s.active_kv_pages);
    synced_kv_pt.swap(s.synced_kv_pt);
    std::swap(buf_kv_pt, s.buf_kv_pt);

    if (mtp.on) {
        mtp_kv_pages.swap(s.mtp_kv_pages);
        synced_mtp_pt.swap(s.synced_mtp_pt);
        std::swap(buf_mtp_pt, s.buf_mtp_pt);
        if (mtp_has_qsa) std::swap(mtp.kv.idx.ring, s.mtp_qsa_ring);
        std::swap(mtp.hlast, s.mtp_hlast);
        std::swap(mtp.hpend, s.mtp_hpend);
        std::swap(mtp.pend, s.mtp_pend);
        std::swap(mtp.guess, s.mtp_guess);
        std::swap(mtp.d1, s.mtp_d1);
        std::swap(mtp.c1, s.mtp_c1);
        std::swap(mtp.n_seen, s.mtp_n_seen);
        std::swap(mtp.n_high, s.mtp_n_high);
    }

    if (df.on) {
        df.k_cache.swap(s.df_k_cache);
        df.v_cache.swap(s.df_v_cache);
        std::swap(df.kv_len, s.df_kv_len);
        std::swap(df.ring_valid_from, s.df_ring_valid_from);
        std::swap(df.n_seen, s.df_n_seen);
        std::swap(df.n_high, s.df_n_high);
        std::swap(df.suffix_stream, s.df_suffix_stream);
        std::swap(df.dyn, s.df_dyn);
        for (int i = 0; i < 8; ++i) std::swap(df.last_confs[i], s.df_last_confs[i]);
        std::swap(df.last_have_confs, s.df_last_have_confs);
    }

    suffix.swap_session(s.suffix_sess);
    token_history.swap(s.token_history);
    std::swap(suffix_cursor, s.suffix_cursor);
    std::swap(suffix_from_sess, s.suffix_from_sess);
    std::swap(suffix_streak, s.suffix_streak);
    std::swap(suffix_stale_steps, s.suffix_stale_steps);
    std::swap(suffix_compact_epoch, s.suffix_compact_epoch);
}

void Qwen4Model::Impl::select_slot(int slot) {
    if (slot < 0 || slot >= num_seq_slots()) {
        throw std::out_of_range("qwen4: seq_select slot " + std::to_string(slot) + " out of range");
    }
    if (slot == cur_slot) return;
    // Flush any pending speculative state of the outgoing slot before parking it so shared scratch
    // (mtp.gv, df.buf_capture) never holds uncommitted state across slots.
    wait_mtp_step();
    flush_pending_commit();
    flush_df_pending_commit();
    swap_live_with(*seq_slots_[static_cast<size_t>(cur_slot)]);
    swap_live_with(*seq_slots_[static_cast<size_t>(slot)]);
    cur_slot = slot;
}

int Qwen4Model::seq_slots() const { return impl_->num_seq_slots(); }

int Qwen4Model::seq_selected() const { return impl_->cur_slot; }

int Qwen4Model::seq_position(int slot) const {
    const Impl& I = *impl_;
    if (slot < 0 || slot >= I.num_seq_slots()) {
        throw std::out_of_range("qwen4: seq_position slot " + std::to_string(slot) + " out of range");
    }
    return (slot == I.cur_slot) ? I.pos : I.seq_slots_[static_cast<size_t>(slot)]->pos;
}

void Qwen4Model::seq_select(int slot) { impl_->select_slot(slot); }

int Qwen4Model::set_seq_slots(int n) {
    Impl& I = *impl_;
    const int target = std::clamp(n, 1, kMaxSeqSlots);
    const int cur_n = I.num_seq_slots();
    if (target == cur_n) return cur_n;

    I.wait_pending_save();
    I.wait_snapshot_blits();
    I.wait_mtp_step();
    I.flush_pending_commit();
    I.flush_df_pending_commit();

    if (target > cur_n) {
        if (I.seq_slots_.empty()) {
            I.seq_slots_.push_back(I.make_seq_slot(/*empty_shell=*/true));
        }
        while (static_cast<int>(I.seq_slots_.size()) < target) {
            try {
                auto sl = I.make_seq_slot(/*empty_shell=*/false);
                I.register_extra_buffers(I.collect_slot_buffers(*sl));
                I.seq_slots_.push_back(std::move(sl));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[qwen4] set_seq_slots(%d): stopped at %zu slots (%s)\n",
                             target, I.seq_slots_.size(), e.what());
                break;
            }
        }
        if (I.seq_slots_.size() == 1u) I.seq_slots_.clear();
    } else {
        if (I.cur_slot >= target) I.select_slot(0);
        for (int s = target; s < cur_n; ++s) {
            auto& sl = I.seq_slots_[static_cast<size_t>(s)];
            if (!sl) continue;
            I.kv_pool.release_pages(sl->active_kv_pages);
            I.mtp_pool.release_pages(sl->mtp_kv_pages);
            I.unregister_extra_buffers(I.collect_slot_buffers(*sl));
            sl.reset();
        }
        I.seq_slots_.resize(static_cast<size_t>(target));
        if (target == 1) I.seq_slots_.clear();
        if (I.kv_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u, /*is_mtp=*/false);
        if (I.mtp.on && I.mtp_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u, /*is_mtp=*/true);
    }

    I.update_kv_cache_bytes();
    return I.num_seq_slots();
}

bool Qwen4Model::supports_batched_decode() const {
    const Impl& I = *impl_;
    return I.bd.paged_kv && I.dims.max_rows >= 2u;
}

const float* Qwen4Model::forward_batch(const int* slots, const int* tokens, int n, int* out_argmax, StepStats* stats) {
    Impl& I = *impl_;
    if (slots == nullptr || tokens == nullptr || n <= 0) {
        throw std::invalid_argument("qwen4: forward_batch needs at least one (slot, token) pair");
    }
    if (!supports_batched_decode()) return nullptr;
    if (n > kMaxSeqSlots || n > static_cast<int>(q4m::Branches::kDecodeRows)) return nullptr;

    // Fall back to sequential forward() when debug activation dump or stage profile is active.
    if (const char* dd = std::getenv("MOMETAL_QWEN4_DUMP"); dd != nullptr && *dd != 0) return nullptr;
    if (std::getenv("MOMETAL_QWEN4_PROFILE") != nullptr) return nullptr;

    const int n_avail = I.num_seq_slots();
    const int V = I.info.vocab_size;
    uint32_t seen_mask = 0u;
    for (int i = 0; i < n; ++i) {
        const int s = slots[i];
        if (s < 0 || s >= n_avail) {
            throw std::out_of_range("qwen4: forward_batch slot " + std::to_string(s) + " out of range");
        }
        const uint32_t bit = 1u << static_cast<uint32_t>(s);
        if ((seen_mask & bit) != 0u) {
            throw std::invalid_argument("qwen4: forward_batch duplicate slot " + std::to_string(s));
        }
        seen_mask |= bit;
        if (tokens[i] < 0 || tokens[i] >= V) {
            throw std::invalid_argument("qwen4: token id " + std::to_string(tokens[i]) + " outside the vocabulary");
        }
        const int p = seq_position(s);
        if (p + 1 > I.ctx_limit) {
            throw std::runtime_error("qwen4: slot " + std::to_string(s) + " context would reach " +
                                     std::to_string(p + 1) + " tokens; limit is " + std::to_string(I.ctx_limit));
        }
    }

    const int saved_slot = I.cur_slot;
    struct SlotGuard {
        Impl& I;
        int saved;
        ~SlotGuard() {
            if (I.cur_slot != saved) {
                try {
                    I.select_slot(saved);
                } catch (...) {
                }
            }
        }
    } slot_guard{I, saved_slot};

    if (n == 1) {
        I.select_slot(slots[0]);
        const float* lg = forward(&tokens[0], 1, out_argmax, stats);
        I.select_slot(saved_slot);
        return lg;
    }

    I.wait_snapshot_blits();

    // Ensure every participating slot is committed and has exclusive writable KV pages before the GPU pass.
    int old_pos[kMaxSeqSlots] = {};
    bool mtp_pend_row[kMaxSeqSlots] = {};
    for (int i = 0; i < n; ++i) {
        I.select_slot(slots[i]);
        I.wait_mtp_step();
        I.flush_pending_commit();
        old_pos[i] = I.pos;
        mtp_pend_row[i] = I.mtp.on && I.pos > 0 &&
                          (I.mtp.pend == 1 || (I.mtp.pend == 2 && tokens[i] != I.mtp.guess));
        I.prepare_kv_write(old_pos[i], 1, /*is_mtp=*/false);
        if (mtp_pend_row[i]) I.prepare_kv_write(old_pos[i] - 1, 1, /*is_mtp=*/true);
    }
    I.select_slot(saved_slot);

    // Lazily allocate shared batched output buffers ([kMaxSeqSlots, V] logits and [kMaxSeqSlots] argmax).
    if (I.batch_logits == nil) {
        id<MTLDevice> dev = (id<MTLDevice>)I.ctx.device();
        I.batch_logits = [dev newBufferWithLength:size_t(kMaxSeqSlots) * size_t(V) * sizeof(float)
                                          options:MTLResourceStorageModeShared];
        I.batch_argmax = [dev newBufferWithLength:std::max<size_t>(size_t(kMaxSeqSlots) * sizeof(uint32_t), 16u)
                                          options:MTLResourceStorageModeShared];
        if (I.batch_logits == nil || I.batch_argmax == nil) {
            I.batch_logits = nil;
            I.batch_argmax = nil;
            throw std::runtime_error("qwen4: failed to allocate batched output buffers");
        }
        I.register_extra_buffers({I.batch_logits, I.batch_argmax});
    }

    const uint32_t M = static_cast<uint32_t>(n);
    const uint32_t D = I.dims.D, HC = I.dims.HC;
    const uint32_t h_elems = M * HC * D;

    // Failure after this point resets participating slots so none are left half-advanced.
    OnUnwind on_fail([&]() {
        for (int i = 0; i < n; ++i) {
            try {
                I.select_slot(slots[i]);
                I.fail_reset();
            } catch (...) {
            }
        }
    });

    I.embed.gather_f32(tokens, n, static_cast<float*>([(id<MTLBuffer>)I.e contents]));
    if (I.mtp.on) {
        float* mef = static_cast<float*>([(id<MTLBuffer>)I.mtp.e contents]);
        for (int i = 0; i < n; ++i) {
            if (mtp_pend_row[i]) I.embed.gather_f32(&tokens[i], 1, mef + size_t(i) * D);
        }
    }

    auto slot_gdn = [&](int s, int st) -> q4m::GdnState* {
        return (s == I.cur_slot) ? &I.gdn[static_cast<size_t>(st)]
                                 : &I.seq_slots_[static_cast<size_t>(s)]->gdn[static_cast<size_t>(st)];
    };
    auto slot_ring = [&](int s, int st) -> id {
        return (s == I.cur_slot) ? I.kv[static_cast<size_t>(st)].idx.ring
                                 : I.seq_slots_[static_cast<size_t>(s)]->qsa_rings[static_cast<size_t>(st)];
    };
    auto slot_kv_pt = [&](int s) -> id {
        return (s == I.cur_slot) ? I.buf_kv_pt : I.seq_slots_[static_cast<size_t>(s)]->buf_kv_pt;
    };
    auto slot_ple = [&](int s, int p) -> q4m::Ple::Seq* {
        return (s == I.cur_slot) ? nullptr : I.seq_slots_[static_cast<size_t>(s)]->ple_seqs[static_cast<size_t>(p)].get();
    };

    double gpu_ms = 0.0;
    const bool use_mtl4 = I.mtl4.ready();
    static const bool mtl4_fb_env = (std::getenv("MOMETAL_MTL4_FEEDBACK") != nullptr &&
                                     std::string(std::getenv("MOMETAL_MTL4_FEEDBACK")) == "1");
    const bool mtl4_want_gpu = mtl4_fb_env && (stats != nullptr);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        std::vector<id<MTLCommandBuffer>> committed;
        auto end_enc = [&]() {
            if (!use_mtl4 && enc != nil) [enc endEncoding];
            enc = nil;
        };
        auto flush = [&]() {
            if (use_mtl4) {
                I.mtl4.end_encoder_and_commit(/*record_gpu_time=*/mtl4_want_gpu);
                enc = I.mtl4.begin_compute_encoder();
                return;
            }
            end_enc();
            [cb commit];
            committed.push_back(cb);
            cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        };
        OnUnwind gpu_unwind([&]() {
            if (use_mtl4) {
                I.mtl4.abort_frame();
                return;
            }
            if (enc != nil) end_enc();
            for (id<MTLCommandBuffer> c : committed) [c waitUntilCompleted];
        });

        if (use_mtl4) {
            I.mtl4.begin_frame();
            enc = I.mtl4.begin_compute_encoder();
        } else {
            cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        }

        const int throw_at = test_throw_layer();
        I.hc.encode_tile(enc, I.e, I.h, M);
        q4m::barrier(enc);

        for (size_t si = 0; si < I.exec_steps.size(); ++si) {
            const Impl::ExecStep& st = I.exec_steps[si];
            const size_t li = st.layer_idx;
            const Impl::Layer& L = I.layers[li];

            if (st.save_anchor) {
                I.br.encode_copy_f32(enc, I.h, 0, I.h_anchor, 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.workspace_entry) {
                I.loop.encode_workspace_entry(enc, st.pass, I.h_anchor, I.h_sprev, I.h, M, /*precompute_mixers=*/true, 0u);
            }
            if (st.cross_mixer) {
                I.loop.encode_mixer(enc, st.pass, static_cast<int>(li), I.h, I.h_sprev, M, /*z_precomputed=*/true, 0u);
            }
            if (L.ple >= 0) {
                flush();   // commit earlier layers before CPU PLE n-gram gather (matches run_chunk late_ple)
                q4m::Ple::Seq* ple_ptrs[kMaxSeqSlots];
                for (int i = 0; i < n; ++i) ple_ptrs[i] = slot_ple(slots[i], L.ple);
                I.ples[static_cast<size_t>(L.ple)]->prepare_rows(tokens, M, ple_ptrs);
                I.ples[static_cast<size_t>(L.ple)]->encode_rows(enc, I.h, M, ple_ptrs);
                q4m::barrier(enc);
            }

            I.hc.encode_mix(enc, L.attn_hc, I.h, I.x, I.inject, M);
            q4m::barrier(enc);
            if (static_cast<int>(li) == throw_at) {
                throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
            }

            const bool br_edit = I.edit.has_branch(li);
            const bool br_inj = !br_edit;
            if (L.attn) {
                const q4m::KvCache& kc = I.kv[static_cast<size_t>(st.state)];
                if (!I.ctx.supports_residency_set()) I.use_kv_slab_resources(enc, kc, I.kv_pool.num_slabs(), true);
                q4m::Branches::AttnRow arows[kMaxSeqSlots];
                for (int i = 0; i < n; ++i) {
                    arows[i].ring = slot_ring(slots[i], st.state);
                    arows[i].phys_pt = slot_kv_pt(slots[i]);
                    arows[i].pos = static_cast<uint32_t>(old_pos[i]);
                }
                I.br.encode_attn_rows(enc, L.at, kc, arows, I.x, I.y, M, br_inj ? I.h : nil, br_inj ? I.inject : nil);
            } else {
                q4m::GdnState* gstates[kMaxSeqSlots];
                for (int i = 0; i < n; ++i) gstates[i] = slot_gdn(slots[i], st.state);
                I.br.encode_gdn_rows(enc, L.gdn, gstates, I.x, I.y, M, br_inj ? I.h : nil, br_inj ? I.inject : nil);
            }
            q4m::barrier(enc);
            if (br_edit) {
                I.encode_edit(enc, I.edit.br_slot[li], I.edit.br_s[li], I.y, nil, nil, M);
                q4m::barrier(enc);
            }

            if (!br_inj) I.hc.encode_inject_mix(enc, L.mlp_hc, I.h, I.y, I.x, I.inject, M);
            else         I.hc.encode_mix(enc, L.mlp_hc, I.h, I.x, I.inject, M);
            q4m::barrier(enc);

            const bool mlp_edit = I.edit.has_moe(li);
            if (I.moe.encode_inject(enc, L.moe, I.x, I.y, I.h, I.inject, M)) {
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, I.h, I.inject, M);
                    q4m::barrier(enc);
                }
            } else {
                I.moe.encode(enc, L.moe, I.x, I.y, M);
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, nil, nil, M);
                    q4m::barrier(enc);
                }
                I.hc.encode_inject(enc, I.h, I.y, I.inject, M);
                q4m::barrier(enc);
            }

            if (st.save_s0) {
                I.br.encode_copy_f32(enc, I.h, 0, I.h_s0, 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.save_sprev) {
                I.br.encode_copy_f32(enc, I.h, 0, I.h_sprev, 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.apply_loop_cd) {
                const q4m::LoopConfig& lc = I.loop.config();
                id ref_buf = (lc.num_passes == 2 || lc.loop_cd_ref == "prev") ? I.h_sprev : I.h_s0;
                I.loop.encode_loop_cd(enc, I.h, ref_buf, I.h, M);
            }
            const size_t next_si = si + 1u;
            if (next_si < I.exec_steps.size() && next_si % 20u == 0u) flush();
        }

        // Final mixer and LM head for all M rows (weights read once).
        I.hc.encode_final(enc, I.final_hc, I.h, I.x, M);
        q4m::barrier(enc);
        I.br.encode_head_argmax_rows(enc, I.lm_head, I.x, I.batch_logits, I.batch_argmax, M, /*write_logits=*/true);

        // Keep MTP drafter KV & hpend consistent for every slot so any slot can resume forward_mtp_* seamlessly.
        if (I.mtp.on) {
            q4m::barrier(enc);
            const uint32_t row_elems = HC * D;
            struct MtpBindGuard {
                Impl& impl;
                id saved_pt;
                id saved_ring;
                ~MtpBindGuard() {
                    impl.buf_mtp_pt = saved_pt;
                    impl.mtp.kv.idx.ring = saved_ring;
                }
            } mtp_guard{I, I.buf_mtp_pt, I.mtp.kv.idx.ring};
            for (int i = 0; i < n; ++i) {
                const int s = slots[i];
                id hpend_r = (s == I.cur_slot) ? I.mtp.hpend : I.seq_slots_[static_cast<size_t>(s)]->mtp_hpend;
                if (mtp_pend_row[i]) {
                    I.buf_mtp_pt = (s == I.cur_slot) ? mtp_guard.saved_pt : I.seq_slots_[static_cast<size_t>(s)]->buf_mtp_pt;
                    if (I.mtp_has_qsa) {
                        I.mtp.kv.idx.ring =
                            (s == I.cur_slot) ? mtp_guard.saved_ring : I.seq_slots_[static_cast<size_t>(s)]->mtp_qsa_ring;
                    }
                    I.br.encode_copy_f32(enc, hpend_r, 0, I.mtp.hin, 0, row_elems);
                    q4m::barrier(enc);
                    I.encode_mtp_layer(enc, 1u, static_cast<uint32_t>(old_pos[i] - 1), static_cast<size_t>(i));
                    q4m::barrier(enc);
                    I.buf_mtp_pt = mtp_guard.saved_pt;
                    I.mtp.kv.idx.ring = mtp_guard.saved_ring;
                }
                I.br.encode_copy_f32(enc, I.h, size_t(i) * row_elems * 4u, hpend_r, 0, row_elems);
                q4m::barrier(enc);
            }
        }

        if (use_mtl4) {
            I.mtl4.end_encoder_and_commit(/*record_gpu_time=*/mtl4_want_gpu);
            gpu_ms += I.mtl4.wait_complete(/*low_latency_spin=*/true, /*want_gpu_ms=*/mtl4_want_gpu);
        } else {
            end_enc();
            [cb commit];
            committed.push_back(cb);
            mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
            for (id<MTLCommandBuffer> c : committed) MetalContext::check_command_buffer(c, "qwen4 forward_batch");
            gpu_ms += q4m::cb_span_ms(committed.front(), cb);
        }
    }

    // Commit per-slot metadata (positions, KV radix commit, token history, drafter state) and restore saved_slot.
    for (int i = 0; i < n; ++i) {
        I.select_slot(slots[i]);
        I.pos = old_pos[i] + 1;
        I.push_history(&tokens[i], 1, /*reset_cursor=*/false);
        I.kv_pool.commit_tokens(I.active_kv_pages, old_pos[i], &tokens[i], 1, 0, 0);
        I.kv_pool.truncate_seq(I.active_kv_pages, I.pos);
        I.sync_page_table_gpu(/*is_mtp=*/false, static_cast<size_t>(old_pos[i] >> RadixKvPool::PAGE_SHIFT));
        if (I.mtp.on) {
            I.mtp.note(&tokens[i], 1);
            if (mtp_pend_row[i]) {
                I.mtp_pool.commit_tokens(I.mtp_kv_pages, old_pos[i] - 1, &tokens[i], 1, 0, 0);
            }
            I.mtp_pool.truncate_seq(I.mtp_kv_pages, old_pos[i]);
            I.sync_page_table_gpu(/*is_mtp=*/true, static_cast<size_t>(std::max(0, old_pos[i] - 1) >> RadixKvPool::PAGE_SHIFT));
            I.mtp.pend = 1;
            I.mtp.guess = -1;
            I.mtp.d1 = -1;
        }
        if (I.df.on) {
            I.df.note(&tokens[i], 1);
            I.df.kv_len = I.pos;
            I.df.ring_valid_from = I.pos;
            I.df.pending_commit = 0;
            I.df.suffix_stream.reset();
        }
    }
    I.select_slot(saved_slot);

    if (out_argmax != nullptr) {
        const uint32_t* am = static_cast<const uint32_t*>([(id<MTLBuffer>)I.batch_argmax contents]);
        for (int i = 0; i < n; ++i) out_argmax[i] = static_cast<int>(am[i]);
    }
    if (stats != nullptr) {
        stats->gpu_ms += gpu_ms;
        stats->tokens_processed += n;
    }
    return static_cast<const float*>([(id<MTLBuffer>)I.batch_logits contents]);
}

} // namespace mi
