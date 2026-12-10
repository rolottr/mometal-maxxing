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

bool Qwen4Model::supports_batched_spec() const {
    const Impl& I = *impl_;
    return I.bd.paged_kv && I.dims.max_rows >= 2u && I.df.on && I.df.engine != nullptr && !I.mtp.on &&
           !I.mtp.gv.empty() && I.mtp.vlogits != nil && I.mtp.vargmax != nil &&
           I.df.cap_rows >= q4m::Branches::kDecodeRows;
}

bool Qwen4Model::forward_batch_spec(BatchSpecItem* items, int n, StepStats* stats) {
    Impl& I = *impl_;
    if (items == nullptr || n <= 0) {
        throw std::invalid_argument("qwen4: forward_batch_spec needs at least one item");
    }
    if (!supports_batched_spec()) return false;
    if (n > kMaxSeqSlots) return false;
    if (const char* dd = std::getenv("MOMETAL_QWEN4_DUMP"); dd != nullptr && *dd != 0) return false;
    if (std::getenv("MOMETAL_QWEN4_PROFILE") != nullptr) return false;

    const int n_avail = I.num_seq_slots();
    const int V = I.info.vocab_size;
    uint32_t seen_mask = 0u;
    for (int i = 0; i < n; ++i) {
        const int s = items[i].slot;
        if (s < 0 || s >= n_avail) {
            throw std::out_of_range("qwen4: forward_batch_spec slot " + std::to_string(s) + " out of range");
        }
        const uint32_t bit = 1u << static_cast<uint32_t>(s);
        if ((seen_mask & bit) != 0u) {
            throw std::invalid_argument("qwen4: forward_batch_spec duplicate slot " + std::to_string(s));
        }
        seen_mask |= bit;
        if (items[i].anchor_token < 0 || items[i].anchor_token >= V) {
            throw std::invalid_argument("qwen4: anchor token outside the vocabulary");
        }
        if (items[i].max_tokens < 1) {
            throw std::invalid_argument("qwen4: forward_batch_spec max_tokens must be >= 1");
        }
        const int p = seq_position(s);
        if (p + 1 > I.ctx_limit) {
            throw std::runtime_error("qwen4: slot " + std::to_string(s) + " context would reach " +
                                     std::to_string(p + 1) + " tokens; limit is " + std::to_string(I.ctx_limit));
        }
        items[i].out_tokens.clear();
        items[i].accepted = 0;
        items[i].drafted = 0;
        items[i].pld_hits = 0;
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
        I.select_slot(items[0].slot);
        set_max_spec_tokens(items[0].max_tokens);
        StepStats st{};
        if (items[0].sampler != nullptr && !items[0].sampler->is_greedy()) {
            forward_mtp_sampled(items[0].anchor_token, *items[0].sampler, items[0].out_tokens, &st);
        } else {
            forward_mtp_greedy(items[0].anchor_token, items[0].out_tokens, &st);
        }
        set_max_spec_tokens(0);
        items[0].accepted = st.mtp_accepted;
        items[0].drafted = st.mtp_drafted;
        items[0].pld_hits = st.pld_hits;
        if (stats != nullptr) {
            stats->gpu_ms += st.gpu_ms;
            stats->tokens_processed += st.tokens_processed;
            stats->mtp_accepted += st.mtp_accepted;
            stats->mtp_drafted += st.mtp_drafted;
            stats->pld_hits += st.pld_hits;
        }
        I.select_slot(saved_slot);
        return true;
    }

    I.wait_snapshot_blits();

    auto& D = I.df;
    const DFlashConfig& c = D.engine->config();
    const int B_blk = c.block_size;
    const int P_df = B_blk - 1;
    const std::vector<int>& eos = I.info.eos_token_ids;
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    const int max_total_rows = static_cast<int>(
        std::min<uint32_t>({q4m::Branches::kDecodeRows, q4m::Branches::kVerifyRows, 32u}));
    const bool use_mtl4 = I.mtl4.ready();
    static const bool mtl4_fb_env = (std::getenv("MOMETAL_MTL4_FEEDBACK") != nullptr &&
                                     std::string(std::getenv("MOMETAL_MTL4_FEEDBACK")) == "1");
    const bool mtl4_want_gpu = mtl4_fb_env && (stats != nullptr);

    struct SlotPlan {
        int slot = 0;
        int old_pos = 0;
        int row_off = 0;
        int k = 0;
        int k_df = 0;
        int k_tail = 0;
        bool is_greedy = true;
        bool used_pld = false;
        bool from_suffix_stream = false;
        bool was_stream_cont = false;
        int prev_cursor = -1;
        bool prev_from_sess = true;
        int prev_stale = 0;
        bool have_confs = false;
        float confs[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        SuffixBranch hybrid_branch{};
        std::vector<int> vt;
        std::vector<DraftDist> dds;
    };
    SlotPlan plans[kMaxSeqSlots];
    double gpu_ms = 0.0;

    // Stage 1: per-slot drafting (ContextCopy V2 / SuffixCache first, else DFlash 2 + optional hybrid tail),
    // keeping total verify rows sum(k_i + 1) <= max_total_rows (kDecodeRows) while redistributing unused rows fairly.
    int rem_rows = max_total_rows;
    bool any_sampled = false;
    for (int i = 0; i < n; ++i) {
        SlotPlan& sp = plans[i];
        sp.slot = items[i].slot;
        sp.is_greedy = (items[i].sampler == nullptr || items[i].sampler->is_greedy());
        if (!sp.is_greedy) any_sampled = true;

        I.select_slot(sp.slot);
        I.wait_mtp_step();
        I.flush_pending_commit();
        I.flush_df_pending_commit();
        sp.old_pos = I.pos;

        const int slots_left = n - i;
        // Reserve at least 1 row for each remaining slot; divide remaining rows fairly across remaining slots.
        const int fair_rows = std::max(1, rem_rows / slots_left);
        const int ctx_rows = std::max(1, I.ctx_limit - sp.old_pos);
        const int slot_max_rows = std::min({fair_rows, items[i].max_tokens, ctx_rows});
        const int spec_cap_k = std::max(0, slot_max_rows - 1);
        const int df_max_k = std::min(P_df, spec_cap_k);
        const int anchor_token = items[i].anchor_token;

        sp.vt.clear();
        sp.vt.push_back(anchor_token);
        sp.prev_cursor = I.suffix_cursor;
        sp.prev_from_sess = I.suffix_from_sess;
        sp.prev_stale = I.suffix_stale_steps;

        // 1a. ContextCopy V2 / SuffixCache lookup (zero GPU cost).
        if (I.pld_enabled && spec_cap_k >= 2 && I.token_history.size() >= 2u) {
            if (D.suffix_stream.pos < D.suffix_stream.len && anchor_token == D.suffix_stream.expect_anchor &&
                (D.suffix_stream.len - D.suffix_stream.pos) >= 2) {
                const int avail = std::min(spec_cap_k, D.suffix_stream.len - D.suffix_stream.pos);
                const int take = mi::spec::ContextCopyV2Policy::choose_pld_cap(
                    avail, sp.is_greedy, /*was_stream_cont=*/true, I.suffix_streak, /*cursor_near=*/true, 16, D.dyn);
                for (int j = 0; j < take; ++j) {
                    const int tok = D.suffix_stream.buf[D.suffix_stream.pos + j];
                    if (tok < 0 || tok >= V) break;
                    sp.vt.push_back(tok);
                    if (is_eos(tok)) break;
                }
                if (sp.vt.size() >= 3u) {
                    sp.used_pld = true;
                    sp.from_suffix_stream = true;
                    sp.was_stream_cont = true;
                } else {
                    sp.vt.resize(1);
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
                    const int avail = std::min(spec_cap_k, D.suffix_stream.len);
                    const int take = mi::spec::ContextCopyV2Policy::choose_pld_cap(
                        avail, sp.is_greedy, /*was_stream_cont=*/false, I.suffix_streak, cur_near0, top.match_len, D.dyn);
                    for (int j = 0; j < take; ++j) {
                        const int tok = D.suffix_stream.buf[j];
                        if (tok < 0 || tok >= V) break;
                        sp.vt.push_back(tok);
                        if (is_eos(tok)) break;
                    }
                    if (sp.vt.size() >= 3u) {
                        sp.used_pld = true;
                        sp.from_suffix_stream = true;
                    } else {
                        sp.vt.resize(1);
                        D.suffix_stream.reset();
                        I.suffix_cursor = sp.prev_cursor;
                        I.suffix_from_sess = sp.prev_from_sess;
                        I.suffix_stale_steps = sp.prev_stale;
                    }
                }
            }
        } else {
            D.suffix_stream.reset();
        }

        // 1b. DFlash 2 draft if ContextCopy did not trigger and slot has draft budget.
        if (!sp.used_pld && df_max_k >= 1) {
            float* h_dst = static_cast<float*>([(id<MTLBuffer>)D.buf_h contents]);
            I.embed.gather_f32(&anchor_token, 1, h_dst);
            const size_t H_sz = D.mask_embed.size();
            for (int j = 1; j < B_blk; ++j)
                std::memcpy(h_dst + static_cast<size_t>(j) * H_sz, D.mask_embed.data(), H_sz * sizeof(float));
            @autoreleasepool {
                if (use_mtl4) {
                    I.mtl4.begin_frame();
                    OnUnwind m4_unwind([&]() { I.mtl4.abort_frame(); });
                    id<MTLComputeCommandEncoder> enc = I.mtl4.begin_compute_encoder();
                    I.encode_df_draft_step(enc, sp.old_pos, anchor_token, sp.is_greedy ? nullptr : items[i].sampler);
                    I.mtl4.end_encoder_and_commit(/*record_gpu_time=*/mtl4_want_gpu);
                    gpu_ms += I.mtl4.wait_complete(/*low_latency_spin=*/true, /*want_gpu_ms=*/mtl4_want_gpu);
                } else {
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    I.encode_df_draft_step(enc, sp.old_pos, anchor_token, sp.is_greedy ? nullptr : items[i].sampler);
                    [enc endEncoding];
                    [cb commit];
                    mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
                    MetalContext::check_command_buffer(cb, "qwen4 batch DFlash draft");
                    gpu_ms += q4m::cb_gpu_ms(cb);
                }
            }

            sp.vt.resize(static_cast<size_t>(df_max_k + 1));
            if (D.engine->has_gpu_codebooks() && D.pso.cand_select != nil) {
                const int* dids = static_cast<const int*>([(id<MTLBuffer>)D.buf_draft_ids contents]);
                for (int j = 1; j <= df_max_k; ++j) {
                    const int tok = dids[j];
                    sp.vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
                }
                const DraftDist* dds = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
                sp.dds.assign(dds, dds + df_max_k);
                for (int j = 0; j < df_max_k && j < 8; ++j) {
                    sp.confs[j] = sp.is_greedy ? dds[j].q_top1 : (0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q);
                }
                sp.have_confs = true;
            } else {
                std::vector<int> cpu_ids(static_cast<size_t>(P_df), 0);
                const auto* cands = static_cast<const LogitCand*>([(id<MTLBuffer>)D.buf_topk_out contents]);
                const auto* sel_h = static_cast<const uint16_t*>([(id<MTLBuffer>)D.buf_sel_h contents]);
                const uint32_t* seen_ptr = nullptr;
                size_t seen_len = 0;
                float rp = 1.0f, pp = 0.0f;
                if (!sp.is_greedy) {
                    const SamplerConfig& sc = items[i].sampler->config();
                    rp = sc.repeat_penalty;
                    pp = sc.presence_penalty;
                    if (rp != 1.0f && I.compactor.ready()) {
                        I.compactor.sync_seen(items[i].sampler);
                        seen_ptr = I.compactor.seen_bitset_words();
                        seen_len = static_cast<size_t>(V);
                    }
                }
                if (sp.is_greedy) {
                    D.engine->select_greedy(anchor_token, cands, sel_h, cpu_ids.data(), rp, pp, seen_ptr, seen_len,
                                            static_cast<int>(D.sel_top_k));
                } else {
                    const SamplerConfig& sc = items[i].sampler->config();
                    auto* dds = static_cast<DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
                    D.engine->select_sampled(anchor_token, cands, sel_h, sc.temperature, items[i].sampler->next_seed(),
                                             cpu_ids.data(), dds, sc.top_k, sc.top_p, rp, pp, seen_ptr, seen_len,
                                             static_cast<int>(D.sel_top_k));
                    sp.dds.assign(dds, dds + df_max_k);
                    for (int j = 0; j < df_max_k && j < 8; ++j)
                        sp.confs[j] = 0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q;
                    sp.have_confs = true;
                }
                for (int j = 1; j <= df_max_k; ++j) {
                    const int tok = cpu_ids[static_cast<size_t>(j - 1)];
                    sp.vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
                }
            }
            if (sp.have_confs && D.dyn.enabled && df_max_k > 1) {
                int opt_k = D.dyn.choose_k(df_max_k, sp.confs);
                // When n >= 2 slots share one target verify pass, fixed weight-read cost is already amortized across
                // peers so marginal per-row cost is lower than B=1; keep at least 2 drafts when position-0 confidence
                // is healthy without bloating hopeless low-confidence sampled tails.
                if (df_max_k >= 2 && sp.confs[0] >= 0.35f) opt_k = std::max(opt_k, 2);
                sp.vt.resize(static_cast<size_t>(opt_k + 1));
                if (static_cast<int>(sp.dds.size()) > opt_k) sp.dds.resize(static_cast<size_t>(opt_k));
            }
            sp.k_df = static_cast<int>(sp.vt.size()) - 1;

            // 1c. Optional hybrid ContextCopy tail within remaining slot budget.
            bool df_has_eos = false;
            for (int j = 1; j <= sp.k_df; ++j) {
                if (is_eos(sp.vt[static_cast<size_t>(j)])) { df_has_eos = true; break; }
            }
            if (I.pld_enabled && sp.have_confs && !df_has_eos && sp.k_df >= 1 &&
                spec_cap_k > sp.k_df && I.token_history.size() >= 2u) {
                float s_df_all = 1.0f, exp_df_tok = 1.0f;
                for (int j = 0; j < sp.k_df; ++j) {
                    s_df_all *= D.dyn.prob_of_conf(sp.confs[j]);
                    exp_df_tok += s_df_all;
                }
                const float min_surv = sp.is_greedy ? mi::spec::HybridTailPolicy::kMinSurvivalGreedy
                                                    : mi::spec::HybridTailPolicy::kMinSurvivalSampled;
                if (s_df_all >= min_surv) {
                    const size_t keep_hist = std::min<size_t>(I.token_history.size(), 32u);
                    D.hybrid_q_hist.clear();
                    D.hybrid_q_hist.reserve(keep_hist + static_cast<size_t>(sp.k_df));
                    D.hybrid_q_hist.insert(D.hybrid_q_hist.end(),
                                           I.token_history.end() - static_cast<ptrdiff_t>(keep_hist),
                                           I.token_history.end());
                    for (int j = 0; j < sp.k_df; ++j) D.hybrid_q_hist.push_back(sp.vt[static_cast<size_t>(j)]);
                    const SuffixResult sr_tail = I.suffix.lookup(
                        D.hybrid_q_hist, sp.vt[static_cast<size_t>(sp.k_df)], /*mtp_d1=*/-1, SuffixBranch::MAX_CONT,
                        I.suffix_cursor, I.suffix_from_sess);
                    bool tail_cur_near = false;
                    if (mi::spec::ContextCopyV2Policy::accept_lookup(
                            sr_tail, I.suffix_cursor, I.suffix_from_sess, I.suffix_stale_steps, &tail_cur_near)) {
                        const SuffixBranch& top = sr_tail.b[0];
                        int avail_tail = 0;
                        const int max_scan = std::min(top.cont_len, spec_cap_k - sp.k_df);
                        for (int j = 0; j < max_scan; ++j) {
                            const int tok = top.cont[j];
                            if (tok < 0 || tok >= V) break;
                            ++avail_tail;
                            if (is_eos(tok)) break;
                        }
                        sp.k_tail = mi::spec::HybridTailPolicy::choose_tail_k(
                            sp.k_df, s_df_all, exp_df_tok, avail_tail, spec_cap_k,
                            sp.is_greedy, tail_cur_near, top.match_len, D.dyn);
                        if (sp.k_tail > 0) {
                            for (int j = 0; j < sp.k_tail; ++j) {
                                sp.vt.push_back(top.cont[j]);
                                sp.dds.push_back(DraftDist{});
                            }
                            sp.hybrid_branch = top;
                        }
                    }
                }
            }
        }

        sp.k = static_cast<int>(sp.vt.size()) - 1;
        rem_rows -= (sp.k + 1);
        I.prepare_kv_write(sp.old_pos, sp.k + 1, /*is_mtp=*/false);
    }
    I.select_slot(saved_slot);

    // Flatten all slots' tokens into [0..M-1].
    std::vector<int> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(max_total_rows));
    for (int i = 0; i < n; ++i) {
        plans[i].row_off = static_cast<int>(flat_tokens.size());
        flat_tokens.insert(flat_tokens.end(), plans[i].vt.begin(), plans[i].vt.end());
    }
    const uint32_t M = static_cast<uint32_t>(flat_tokens.size());
    const uint32_t D_dim = I.dims.D, HC = I.dims.HC;
    const uint32_t h_elems = M * HC * D_dim;

    // Failure after this point resets participating slots so none are left half-advanced.
    OnUnwind on_fail([&]() {
        for (int i = 0; i < n; ++i) {
            try {
                I.select_slot(plans[i].slot);
                I.fail_reset();
            } catch (...) {
            }
        }
    });

    I.embed.gather_f32(flat_tokens.data(), static_cast<int>(M), static_cast<float*>([(id<MTLBuffer>)I.e contents]));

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

    // Stage 2: ONE shared batched target verify pass across all M = sum(k_i + 1) rows.
    bool slot_compacted[kMaxSeqSlots] = {};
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
            for (id<MTLCommandBuffer> cbuf : committed) [cbuf waitUntilCompleted];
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
                flush();
                q4m::Ple::Span pspans[kMaxSeqSlots];
                for (int i = 0; i < n; ++i) {
                    pspans[i].seq = slot_ple(plans[i].slot, L.ple);
                    pspans[i].row_off = static_cast<uint32_t>(plans[i].row_off);
                    pspans[i].n_rows = static_cast<uint32_t>(plans[i].k + 1);
                }
                I.ples[static_cast<size_t>(L.ple)]->prepare_spans(flat_tokens.data(), pspans, static_cast<uint32_t>(n));
                I.ples[static_cast<size_t>(L.ple)]->encode_spans(enc, I.h, pspans, static_cast<uint32_t>(n));
                q4m::barrier(enc);
            }

            I.hc.encode_mix(enc, L.attn_hc, I.h, I.x, I.inject, M);
            q4m::barrier(enc);

            // Capture DFlash 2 target hidden states across all M rows simultaneously.
            if (li > 0u) {
                const bool cap_prev = (I.loop.active() && static_cast<int>(li) == I.loop.config().core_start)
                                          ? (st.pass == 0)
                                          : st.is_final_pass;
                if (cap_prev) {
                    const int df_slot = D.engine->target_capture_slot(static_cast<int>(li) - 1);
                    if (df_slot >= 0) I.encode_df_capture(enc, I.x, 0u, 0u, M, static_cast<uint32_t>(df_slot));
                }
            }
            if (static_cast<int>(li) == throw_at) {
                throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
            }

            const bool br_edit = I.edit.has_branch(li);
            const bool br_inj = !br_edit;
            if (L.attn) {
                const q4m::KvCache& kc = I.kv[static_cast<size_t>(st.state)];
                if (!I.ctx.supports_residency_set()) I.use_kv_slab_resources(enc, kc, I.kv_pool.num_slabs(), true);
                q4m::Branches::AttnSpan aspans[kMaxSeqSlots];
                for (int i = 0; i < n; ++i) {
                    aspans[i].ring = slot_ring(plans[i].slot, st.state);
                    aspans[i].phys_pt = slot_kv_pt(plans[i].slot);
                    aspans[i].pos = static_cast<uint32_t>(plans[i].old_pos);
                    aspans[i].row_off = static_cast<uint32_t>(plans[i].row_off);
                    aspans[i].n_rows = static_cast<uint32_t>(plans[i].k + 1);
                }
                I.br.encode_attn_spans(enc, L.at, kc, aspans, static_cast<uint32_t>(n),
                                       I.x, I.y, M, br_inj ? I.h : nil, br_inj ? I.inject : nil);
            } else {
                q4m::Branches::GdnSpan gspans[kMaxSeqSlots];
                for (int i = 0; i < n; ++i) {
                    gspans[i].state = slot_gdn(plans[i].slot, st.state);
                    gspans[i].row_off = static_cast<uint32_t>(plans[i].row_off);
                    gspans[i].n_rows = static_cast<uint32_t>(plans[i].k + 1);
                }
                I.br.encode_gdn_spans_verify(enc, L.gdn, gspans, static_cast<uint32_t>(n),
                                             I.mtp.gv[static_cast<size_t>(st.state)],
                                             I.x, I.y, M, br_inj ? I.h : nil, br_inj ? I.inject : nil);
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

        I.hc.encode_final(enc, I.final_hc, I.h, I.x, M);
        q4m::barrier(enc);
        const int df_last_slot = D.engine->target_capture_slot(static_cast<int>(I.layers.size()) - 1);
        if (df_last_slot >= 0) I.encode_df_capture(enc, I.x, 0u, 0u, M, static_cast<uint32_t>(df_last_slot));

        I.br.encode_head_argmax_rows(enc, I.lm_head, I.x, I.mtp.vlogits, I.mtp.vargmax, M, /*write_logits=*/any_sampled);
        if (any_sampled && I.compactor.ready()) {
            bool did_barrier = false;
            for (int i = 0; i < n; ++i) {
                if (plans[i].is_greedy) continue;
                const SamplerConfig& sc = items[i].sampler->config();
                const float rp = (std::isfinite(sc.repeat_penalty) && sc.repeat_penalty > 0.0f) ? sc.repeat_penalty : 1.0f;
                const float t = (std::isfinite(sc.temperature) && sc.temperature > 0.0f) ? sc.temperature : 0.0f;
                const float pp = std::isfinite(sc.presence_penalty) ? sc.presence_penalty : 0.0f;
                // Exact tight lossless raw-logit bound for rp == 1.0 (both pp >= 0 and pp < 0):
                // L'(v) = L(v) - pp * seen[v] >= L'_max - 18.5*T implies L(v) >= L_max - (18.5*T + |pp|).
                const float raw_margin = std::max(0.05f, 18.5f * t + std::fabs(pp) + 0.05f);
                if (rp == 1.0f && raw_margin > 0.0f) {
                    if (!did_barrier) { q4m::barrier(enc); did_barrier = true; }
                    I.compactor.encode_from_argmax_raw(enc, I.mtp.vlogits, I.mtp.vargmax,
                                                       static_cast<uint32_t>(plans[i].k + 1), raw_margin,
                                                       static_cast<uint32_t>(plans[i].row_off));
                    slot_compacted[i] = true;
                }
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
            for (id<MTLCommandBuffer> cbuf : committed) MetalContext::check_command_buffer(cbuf, "qwen4 forward_batch_spec");
            gpu_ms += q4m::cb_span_ms(committed.front(), cb);
        }
    }

    // Stage 3: 100% lossless per-slot acceptance (greedy, DFlash DraftDist linear block, or deterministic PLD).
    const uint32_t* all_argmax = static_cast<const uint32_t*>([(id<MTLBuffer>)I.mtp.vargmax contents]);
    const LogitCand* all_cands = (any_sampled && I.compactor.ready()) ? I.compactor.cands_host() : nullptr;
    const uint32_t* cand_cnts = (any_sampled && I.compactor.ready()) ? I.compactor.counts_host() : nullptr;

    uint32_t overflow_mask = 0u;
    if (any_sampled) {
        for (int i = 0; i < n; ++i) {
            if (plans[i].is_greedy) continue;
            const int off = plans[i].row_off;
            for (int j = 0; j <= plans[i].k; ++j) {
                const int r = off + j;
                if (!slot_compacted[i] || all_cands == nullptr || cand_cnts == nullptr ||
                    cand_cnts[r] == 0u || cand_cnts[r] > Impl::Mtp::kMaxVerifyCands) {
                    overflow_mask |= (1u << static_cast<uint32_t>(r));
                }
            }
        }
    }
    const float* fallback_lg = (overflow_mask != 0u) ? I.read_private_vlogits_rows(overflow_mask, M) : nullptr;

    int keep_rows[kMaxSeqSlots] = {};
    for (int i = 0; i < n; ++i) {
        SlotPlan& sp = plans[i];
        const int off = sp.row_off;
        int acc = 0;
        bool hit_eos_stop = false;
        if (sp.is_greedy) {
            const auto res = mi::spec::verify_greedy_linear(sp.k, sp.vt.data(), all_argmax + off, eos, items[i].out_tokens);
            acc = res.accepted;
            hit_eos_stop = res.hit_eos;
        } else if (!sp.used_pld && sp.k > 0) {
            const float* lg_rows[q4m::Branches::kVerifyRows]{};
            const LogitCand* gc_rows[q4m::Branches::kVerifyRows]{};
            uint32_t cnt_rows[q4m::Branches::kVerifyRows]{};
            for (int j = 0; j <= sp.k; ++j) {
                const int r = off + j;
                const bool ov = ((overflow_mask >> static_cast<uint32_t>(r)) & 1u) != 0u;
                lg_rows[j] = (ov && fallback_lg != nullptr) ? (fallback_lg + static_cast<size_t>(r) * V) : nullptr;
                gc_rows[j] = (!ov && all_cands != nullptr) ? (all_cands + static_cast<size_t>(r) * Impl::Mtp::kMaxVerifyCands) : nullptr;
                cnt_rows[j] = (!ov && cand_cnts != nullptr) ? cand_cnts[r] : 0u;
            }
            int eos_for_call = eos.empty() ? -1 : eos[0];
            for (int j = 0; j < sp.k; ++j) {
                if (is_eos(sp.vt[static_cast<size_t>(j + 1)])) {
                    eos_for_call = sp.vt[static_cast<size_t>(j + 1)];
                    break;
                }
            }
            const LinearBlockVerifyResult lbr = items[i].sampler->verify_linear_block(
                sp.k, sp.vt.data() + 1, sp.dds.data(), fallback_lg ? lg_rows : nullptr, V,
                all_cands ? gc_rows : nullptr, cnt_rows,
                all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                /*observe_tokens=*/true, eos_for_call);
            acc = lbr.accepted_count;
            for (int j = 0; j < acc; ++j) items[i].out_tokens.push_back(sp.vt[static_cast<size_t>(j + 1)]);
            items[i].out_tokens.push_back(lbr.bonus_token);
            hit_eos_stop = lbr.stopped_at_eos || is_eos(lbr.bonus_token);
        } else {
            auto lazy_row_lg = [&](int row_j) -> const float* {
                const int r = off + row_j;
                const bool ov = ((overflow_mask >> static_cast<uint32_t>(r)) & 1u) != 0u;
                if (!ov) return nullptr;
                return fallback_lg ? (fallback_lg + static_cast<size_t>(r) * V) : I.read_private_vlogits_row(static_cast<uint32_t>(r));
            };
            const LogitCand* row_cands = (slot_compacted[i] && all_cands != nullptr)
                ? (all_cands + static_cast<size_t>(off) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t* row_cnts = (slot_compacted[i] && cand_cnts != nullptr) ? (cand_cnts + off) : nullptr;
            const auto res = mi::spec::verify_sampled_deterministic_linear(
                sp.k, sp.vt.data(), *items[i].sampler, row_cands, row_cnts,
                row_cands ? Impl::Mtp::kMaxVerifyCands : 0u, V, lazy_row_lg, eos, items[i].out_tokens);
            acc = res.accepted;
            hit_eos_stop = res.hit_eos;
        }
        keep_rows[i] = acc + 1;
        items[i].accepted = acc;
        items[i].drafted = sp.k;
        items[i].pld_hits = (sp.used_pld && acc > 0) ? 1 : 0;

        // Update per-slot DynHorizon & suffix cursor/streak (host-side, zero GPU).
        I.select_slot(sp.slot);
        if (sp.have_confs && D.dyn.enabled && sp.k_df > 0) {
            D.dyn.observe(sp.k_df, std::min(acc, sp.k_df), sp.confs);
        }
        const int bonus_tok = items[i].out_tokens.back();
        if (sp.k_tail > 0 && acc > sp.k_df) {
            const int tail_acc = acc - sp.k_df;
            I.suffix_cursor = sp.hybrid_branch.best_pos + tail_acc;
            I.suffix_from_sess = sp.hybrid_branch.from_session;
            if (acc == sp.k && !hit_eos_stop && !is_eos(bonus_tok) &&
                sp.k_tail < sp.hybrid_branch.cont_len && bonus_tok == sp.hybrid_branch.cont[sp.k_tail]) {
                D.suffix_stream.load(sp.hybrid_branch.cont, sp.hybrid_branch.cont_len);
                D.suffix_stream.pos = sp.k_tail + 1;
                D.suffix_stream.expect_anchor = bonus_tok;
                I.suffix_stale_steps = 0;
                I.suffix_streak = std::min(I.suffix_streak + 1, 4);
            } else {
                D.suffix_stream.reset();
                I.suffix_stale_steps = 0;
                I.suffix_streak = std::min(I.suffix_streak + 1, 4);
            }
        } else {
            D.suffix_stream.advance_after_round(sp.from_suffix_stream, sp.k, acc, hit_eos_stop, bonus_tok, eos);
            mi::spec::ContextCopyV2Policy::update_after_round(
                sp.used_pld, sp.was_stream_cont, sp.k, acc, sp.prev_cursor, sp.prev_from_sess, sp.prev_stale,
                I.suffix_cursor, I.suffix_from_sess, I.suffix_streak, I.suffix_stale_steps);
        }
    }
    I.select_slot(saved_slot);

    // Prepare PLE host rollback for every slot before the commit CB.
    for (size_t p = 0; p < I.ples.size(); ++p) {
        for (int i = 0; i < n; ++i) {
            I.ples[p]->keep_span(slot_ple(plans[i].slot, static_cast<int>(p)), static_cast<uint32_t>(keep_rows[i]));
        }
    }

    // Stage 4: ONE shared commit CB for all n slots (GDN tape replay, PLE conv rollback, DFlash context commit).
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        OnUnwind gpu_unwind([&]() {
            if (use_mtl4) {
                I.mtl4.abort_frame();
                return;
            }
            if (enc != nil) [enc endEncoding];
        });
        if (use_mtl4) {
            I.mtl4.begin_frame();
            enc = I.mtl4.begin_compute_encoder();
        } else {
            cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        }

        for (size_t si = 0; si < I.exec_steps.size(); ++si) {
            const Impl::ExecStep& st = I.exec_steps[si];
            const Impl::Layer& L = I.layers[st.layer_idx];
            if (!L.attn) {
                const q4m::GdnVerify& gv = I.mtp.gv[static_cast<size_t>(st.state)];
                for (int i = 0; i < n; ++i) {
                    I.br.encode_gdn_commit_slice(enc, L.gdn, *slot_gdn(plans[i].slot, st.state), gv,
                                                 static_cast<uint32_t>(plans[i].row_off),
                                                 static_cast<uint32_t>(keep_rows[i]));
                }
            }
        }
        for (size_t p = 0; p < I.ples.size(); ++p) {
            for (int i = 0; i < n; ++i) {
                I.ples[p]->encode_keep_span(enc, slot_ple(plans[i].slot, static_cast<int>(p)),
                                            static_cast<uint32_t>(plans[i].row_off));
            }
        }
        // Commit each slot's accepted rows into its own DFlash 2 KV cache ring (keeping DFlash warm across rounds).
        for (int i = 0; i < n; ++i) {
            const int s = plans[i].slot;
            const bool swapped = (s != I.cur_slot);
            if (swapped) {
                D.k_cache.swap(I.seq_slots_[static_cast<size_t>(s)]->df_k_cache);
                D.v_cache.swap(I.seq_slots_[static_cast<size_t>(s)]->df_v_cache);
            }
            struct DfSwapBack {
                Impl& I; int s; bool swapped;
                ~DfSwapBack() {
                    if (swapped) {
                        I.df.k_cache.swap(I.seq_slots_[static_cast<size_t>(s)]->df_k_cache);
                        I.df.v_cache.swap(I.seq_slots_[static_cast<size_t>(s)]->df_v_cache);
                    }
                }
            } df_guard{I, s, swapped};
            I.encode_df_context_commit(enc, static_cast<uint32_t>(plans[i].row_off),
                                       static_cast<uint32_t>(keep_rows[i]),
                                       static_cast<uint32_t>(plans[i].old_pos));
            q4m::barrier(enc);
        }

        if (use_mtl4) {
            I.mtl4.end_encoder_and_commit(/*record_gpu_time=*/mtl4_want_gpu);
            gpu_ms += I.mtl4.wait_complete(/*low_latency_spin=*/true, /*want_gpu_ms=*/mtl4_want_gpu);
        } else {
            [enc endEncoding];
            enc = nil;
            [cb commit];
            mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
            MetalContext::check_command_buffer(cb, "qwen4 forward_batch_spec commit");
            gpu_ms += q4m::cb_gpu_ms(cb);
        }
    }

    // Commit per-slot host metadata (positions, KV radix commit + truncation, token history, DFlash kv_len).
    int tot_toks = 0, tot_acc = 0, tot_dft = 0, tot_pld = 0;
    for (int i = 0; i < n; ++i) {
        const SlotPlan& sp = plans[i];
        const int keep = keep_rows[i];
        I.select_slot(sp.slot);
        I.pos = sp.old_pos + keep;
        I.push_history(sp.vt.data(), static_cast<size_t>(keep), /*reset_cursor=*/false);
        I.kv_pool.commit_tokens(I.active_kv_pages, sp.old_pos, sp.vt.data(), keep, 0, 0);
        I.kv_pool.truncate_seq(I.active_kv_pages, I.pos);
        I.sync_page_table_gpu(/*is_mtp=*/false, static_cast<size_t>(sp.old_pos >> RadixKvPool::PAGE_SHIFT));
        D.note(sp.vt.data(), static_cast<size_t>(keep));
        D.kv_len = I.pos;
        D.pending_commit = 0;
        tot_toks += keep;
        tot_acc += items[i].accepted;
        tot_dft += items[i].drafted;
        tot_pld += items[i].pld_hits;
    }
    I.select_slot(saved_slot);

    if (stats != nullptr) {
        stats->gpu_ms += gpu_ms;
        stats->tokens_processed += tot_toks;
        stats->mtp_accepted += tot_acc;
        stats->mtp_drafted += tot_dft;
        stats->pld_hits += tot_pld;
    }
    return true;
}

} // namespace mi
