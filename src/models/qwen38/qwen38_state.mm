#include "qwen38_internal.hpp"

namespace mi {

void Qwen38Model::wait_pending_save() {
    if (save_thread_.joinable()) save_thread_.join();
    save_in_flight_.store(false, std::memory_order_release);
}

bool Qwen38Model::alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages) {
    if (slab_idx >= RadixKvPool::MAX_SLABS || num_pages == 0u) return false;
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t slab_kv_sz = (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    const size_t slab_sb_sz = (kv_bits_ < 16)
        ? (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0ull;
    size_t n_full_attn = 0;
    for (int i = 0; i < num_layers_; ++i) {
        if (!layers_[i].is_linear) ++n_full_attn;
    }
    const size_t slab_total_bytes = n_full_attn * (2ull * slab_kv_sz + 2ull * slab_sb_sz);
    (void)MemoryGovernor::instance().ensure_headroom(slab_total_bytes);

    int cur_layer = -1;
    try {
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            cur_layer = i;
            LayerState& st = states_[i];
            st.k_slabs[slab_idx] = ctx_.alloc_private(slab_kv_sz);
            st.v_slabs[slab_idx] = ctx_.alloc_private(slab_kv_sz);
            st.slab_table.k_slab[slab_idx] = [(id<MTLBuffer>)st.k_slabs[slab_idx] gpuAddress];
            st.slab_table.v_slab[slab_idx] = [(id<MTLBuffer>)st.v_slabs[slab_idx] gpuAddress];
            if (slab_sb_sz > 0) {
                st.ks_slabs[slab_idx] = ctx_.alloc_private(slab_sb_sz);
                st.vs_slabs[slab_idx] = ctx_.alloc_private(slab_sb_sz);
                st.slab_table.ks_slab[slab_idx] = [(id<MTLBuffer>)st.ks_slabs[slab_idx] gpuAddress];
                st.slab_table.vs_slab[slab_idx] = [(id<MTLBuffer>)st.vs_slabs[slab_idx] gpuAddress];
            } else {
                st.ks_slabs[slab_idx] = nil;
                st.vs_slabs[slab_idx] = nil;
                st.slab_table.ks_slab[slab_idx] = 0ull;
                st.slab_table.vs_slab[slab_idx] = 0ull;
            }
            std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
        }
        if (ctx_.supports_residency_set()) {
            std::vector<id> slab_allocs;
            slab_allocs.reserve(static_cast<size_t>(num_layers_));
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) continue;
                const LayerState& st = states_[i];
                if (st.k_slabs[slab_idx] != nil)  slab_allocs.push_back(st.k_slabs[slab_idx]);
                if (st.v_slabs[slab_idx] != nil)  slab_allocs.push_back(st.v_slabs[slab_idx]);
                if (st.ks_slabs[slab_idx] != nil) slab_allocs.push_back(st.ks_slabs[slab_idx]);
                if (st.vs_slabs[slab_idx] != nil) slab_allocs.push_back(st.vs_slabs[slab_idx]);
            }
            ctx_.add_resident_allocations(slab_allocs, /*commit_now=*/true);
            resident_slab_bufs_.insert(resident_slab_bufs_.end(), slab_allocs.begin(), slab_allocs.end());
        }
        return true;
    } catch (...) {
        // Roll back a partly allocated slab, so the caller of ensure_writable_range can evict snapshots and retry.
        for (int j = 0; j <= cur_layer; ++j) {
            if (layers_[j].is_linear) continue;
            LayerState& st = states_[j];
            st.k_slabs[slab_idx] = nil;
            st.v_slabs[slab_idx] = nil;
            st.ks_slabs[slab_idx] = nil;
            st.vs_slabs[slab_idx] = nil;
            st.slab_table.k_slab[slab_idx] = 0ull;
            st.slab_table.v_slab[slab_idx] = 0ull;
            st.slab_table.ks_slab[slab_idx] = 0ull;
            st.slab_table.vs_slab[slab_idx] = 0ull;
            if (st.buf_slab_table != nil) {
                std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
            }
        }
        return false;
    }
}

void Qwen38Model::trim_empty_kv_slabs(uint32_t min_keep_slabs) {
    const uint32_t old_slabs = kv_pool_.num_slabs();
    const uint32_t new_slabs = kv_pool_.trim_trailing_empty_slabs(min_keep_slabs);
    if (new_slabs >= old_slabs) return;
    std::vector<id> dead_allocs;
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) continue;
        LayerState& st = states_[i];
        for (uint32_t s = new_slabs; s < old_slabs; ++s) {
            if (st.k_slabs[s] != nil)  dead_allocs.push_back(st.k_slabs[s]);
            if (st.v_slabs[s] != nil)  dead_allocs.push_back(st.v_slabs[s]);
            if (st.ks_slabs[s] != nil) dead_allocs.push_back(st.ks_slabs[s]);
            if (st.vs_slabs[s] != nil) dead_allocs.push_back(st.vs_slabs[s]);
            st.k_slabs[s] = nil;
            st.v_slabs[s] = nil;
            st.ks_slabs[s] = nil;
            st.vs_slabs[s] = nil;
            st.slab_table.k_slab[s] = 0ull;
            st.slab_table.v_slab[s] = 0ull;
            st.slab_table.ks_slab[s] = 0ull;
            st.slab_table.vs_slab[s] = 0ull;
        }
        std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
    }
    if (ctx_.supports_residency_set() && !dead_allocs.empty()) {
        ctx_.remove_resident_allocations(dead_allocs, /*commit_now=*/true);
        std::unordered_set<const void*> dead_ptrs;
        dead_ptrs.reserve(dead_allocs.size());
        for (id b : dead_allocs) dead_ptrs.insert((__bridge const void*)b);
        resident_slab_bufs_.erase(
            std::remove_if(resident_slab_bufs_.begin(), resident_slab_bufs_.end(),
                           [&](id b) { return dead_ptrs.count((__bridge const void*)b) != 0u; }),
            resident_slab_bufs_.end());
    }
}

void Qwen38Model::replace_resident_buffers(const std::vector<id>& old_bufs, const std::vector<id>& new_bufs) {
    std::vector<id> dead;
    dead.reserve(old_bufs.size());
    for (id b : old_bufs) {
        if (b != nil) dead.push_back(b);
    }
    if (!dead.empty()) {
        std::unordered_set<const void*> dead_ptrs;
        dead_ptrs.reserve(dead.size());
        for (id b : dead) dead_ptrs.insert((__bridge const void*)b);
        keep_warm_bufs_.erase(
            std::remove_if(keep_warm_bufs_.begin(), keep_warm_bufs_.end(),
                           [&](id b) { return dead_ptrs.count((__bridge const void*)b) != 0u; }),
            keep_warm_bufs_.end());
    }

    std::vector<id> added;
    added.reserve(new_bufs.size());
    if (!new_bufs.empty()) {
        std::unordered_set<const void*> existing;
        existing.reserve(keep_warm_bufs_.size() + new_bufs.size());
        for (id b : keep_warm_bufs_) existing.insert((__bridge const void*)b);
        for (id b : new_bufs) {
            if (b != nil && existing.insert((__bridge const void*)b).second) {
                keep_warm_bufs_.push_back(b);
                added.push_back(b);
            }
        }
    }

    if (ctx_.supports_residency_set()) {
        if (!dead.empty()) {
            ctx_.remove_resident_allocations(dead, /*commit_now=*/added.empty());
        }
        if (!added.empty()) {
            ctx_.add_resident_allocations(added, /*commit_now=*/true);
        }
    }
}

void Qwen38Model::sync_page_table_gpu(size_t dirty_from) {
    if (buf_kv_page_table_ == nil) return;
    const size_t n = active_kv_pages_.size();
    if (n == 0u) {
        synced_page_table_.clear();
        return;
    }
    uint32_t* pt = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_kv_page_table_ contents]);
    if (synced_page_table_.size() > n) {
        synced_page_table_.resize(n);
    }
    const size_t start = std::min(dirty_from, synced_page_table_.size());
    const size_t old_sz = synced_page_table_.size();
    if (old_sz < n) synced_page_table_.resize(n, RadixKvPool::INVALID_PAGE);
    for (size_t p = start; p < n; ++p) {
        const uint32_t pid = kv_pool_.packed_id(active_kv_pages_[p]);
        if (p >= old_sz || synced_page_table_[p] != pid) {
            pt[p] = pid;
            synced_page_table_[p] = pid;
        }
    }
}

void Qwen38Model::ensure_gdn_wy_scratch(uint32_t num_chunks) {
    if (num_chunks == 0u || (buf_gdn_wy_scratch_ != nil && gdn_wy_cap_chunks_ >= num_chunks)) return;
    const uint32_t cap = std::max<uint32_t>(num_chunks, ceil_div(static_cast<uint32_t>(c_attn_), 64u));
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t Hv = static_cast<size_t>(lin_num_v_heads_);
    const size_t Dk = static_cast<size_t>(lin_head_k_dim_);
    const size_t Dv = static_cast<size_t>(lin_head_v_dim_);
    const size_t sz_W      = align256(static_cast<size_t>(cap) * Hv * 64ull * Dk * sizeof(float));
    const size_t sz_Utilde = align256(static_cast<size_t>(cap) * Hv * 64ull * Dv * sizeof(float));
    const size_t sz_M      = align256(static_cast<size_t>(cap) * Hv * 64ull * 64ull * sizeof(float));
    const size_t sz_decay  = align256(static_cast<size_t>(cap) * Hv * 132ull * sizeof(float));
    gdn_wy_off_W_      = 0u;
    gdn_wy_off_Utilde_ = gdn_wy_off_W_ + sz_W;
    gdn_wy_off_M_      = gdn_wy_off_Utilde_ + sz_Utilde;
    gdn_wy_off_decay_  = gdn_wy_off_M_ + sz_M;
    buf_gdn_wy_scratch_ = ctx_.alloc_private(gdn_wy_off_decay_ + sz_decay);
    gdn_wy_cap_chunks_  = cap;
}

void Qwen38Model::ensure_wide_wy_buffers() {
    if (buf_wide_wy_k_ != nil || num_lin_layers_ <= 0 || lin_head_k_dim_ > 128 || lin_head_v_dim_ != 128) return;
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t Hk = static_cast<size_t>(lin_num_k_heads_);
    const size_t Hv = static_cast<size_t>(lin_num_v_heads_);
    const size_t Dk = static_cast<size_t>(lin_head_k_dim_);
    const size_t Dv = static_cast<size_t>(lin_head_v_dim_);
    const size_t nl = static_cast<size_t>(num_lin_layers_);
    wide_wy_k_stride_     = align256(64ull * Hk * Dk * sizeof(float));
    wide_wy_u_stride_     = align256(64ull * Hv * Dv * sizeof(float));
    wide_wy_gamma_stride_ = align256(64ull * Hv * 2ull * sizeof(float));
    buf_wide_wy_k_        = ctx_.alloc_private(nl * wide_wy_k_stride_);
    buf_wide_wy_u_        = ctx_.alloc_private(nl * wide_wy_u_stride_);
    buf_wide_wy_gamma_    = ctx_.alloc_private(nl * wide_wy_gamma_stride_);
    const size_t sz_W      = align256(Hv * 64ull * Dk * sizeof(float));
    const size_t sz_Utilde = align256(Hv * 64ull * Dv * sizeof(float));
    const size_t sz_M      = align256(Hv * 64ull * 64ull * sizeof(float));
    const size_t sz_dec    = align256(Hv * 64ull * sizeof(float));
    wide_wy_off_W_      = 0u;
    wide_wy_off_Utilde_ = wide_wy_off_W_ + sz_W;
    wide_wy_off_M_      = wide_wy_off_Utilde_ + sz_Utilde;
    wide_wy_off_dec_    = wide_wy_off_M_ + sz_M;
    buf_wide_wy_scratch_ = ctx_.alloc_private(wide_wy_off_dec_ + sz_dec);
}

bool Qwen38Model::evict_lru_ram_snapshot_for_kv() {
    auto has_exclusive_page = [&](const RamSnapshot& s) -> bool {
        for (uint32_t slot : s.page_slots) {
            if (slot < kv_pool_.total_pages() && kv_pool_.page(slot).refcnt == 1u) {
                return true;
            }
        }
        return false;
    };
    const size_t victim = mi::state_bank::select_kv_eviction_victim(
        ram_snapshots_,
        [](const RamSnapshot& s) { return s.kv_valid && !s.page_slots.empty(); },
        has_exclusive_page);
    if (victim == ram_snapshots_.size()) return false;
    if (ram_snapshots_[victim].save_cb != nil) {
        [(id<MTLCommandBuffer>)ram_snapshots_[victim].save_cb waitUntilCompleted];
        ram_snapshots_[victim].save_cb = nil;
    }
    mi::state_bank::discard_and_release_buffer(ram_snapshots_[victim].gdn_buf);
    kv_pool_.release_pages(ram_snapshots_[victim].page_slots);
    ram_snapshots_[victim].kv_valid = false;
    return true;
}

void Qwen38Model::prepare_kv_write(int start_pos, int n_tokens, std::vector<RadixKvPool::CowCopyOp>& out_cow_ops) {
    out_cow_ops.clear();
    if (n_tokens <= 0) return;
    const int needed = start_pos + n_tokens;
    if (needed > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    ensure_kv_capacity(needed);

    // When the pool already has max_seq_len_ tokens of capacity and too few free pages for this range, evict
    // the least recently used RAM snapshots to reclaim pages before any slab is added.
    const uint32_t first_p = static_cast<uint32_t>(start_pos) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t last_p  = static_cast<uint32_t>(needed - 1) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t range_pages = (last_p >= first_p) ? (last_p - first_p + 1u) : 0u;
    const uint32_t cap_limit = static_cast<uint32_t>(max_seq_len_);
    while (kv_pool_.total_token_capacity() >= cap_limit && kv_pool_.free_pages() < range_pages) {
        if (!evict_lru_ram_snapshot_for_kv()) break;
    }

    auto try_ensure = [&](bool allow_over_cap) -> bool {
        out_cow_ops.clear();
        auto slab_cb = [this, allow_over_cap, cap_limit](uint32_t s_idx, uint32_t n_pages) -> bool {
            if (!allow_over_cap &&
                kv_pool_.total_token_capacity() >= cap_limit &&
                kv_pool_.total_token_capacity() + n_pages * RadixKvPool::PAGE_TOK > cap_limit) {
                return false;
            }
            return alloc_kv_slab(s_idx, n_pages);
        };
        auto trim_cb = [this](uint32_t min_keep) {
            trim_empty_kv_slabs(min_keep);
        };
        return kv_pool_.ensure_writable_range(active_kv_pages_, start_pos, n_tokens, out_cow_ops, slab_cb, trim_cb);
    };

    bool ok = try_ensure(/*allow_over_cap=*/false);
    while (!ok && evict_lru_ram_snapshot_for_kv()) {
        ok = try_ensure(/*allow_over_cap=*/false);
    }
    if (!ok) {
        ok = try_ensure(/*allow_over_cap=*/true);
    }
    if (!ok) {
        throw std::runtime_error("Paged COW Radix KV pool exhausted (needed=" + std::to_string(needed) + ")");
    }
    sync_page_table_gpu(static_cast<size_t>(first_p));
}

const float* Qwen38Model::read_private_verify_row(id src_private, uint32_t row) {
    if (src_private == nil || buf_logits_ == nil) return nullptr;
    const size_t row_bytes = static_cast<size_t>(vocab_size_) * sizeof(float);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(id<MTLBuffer>)src_private
                sourceOffset:static_cast<size_t>(row) * row_bytes
                    toBuffer:(id<MTLBuffer>)buf_logits_
           destinationOffset:0
                        size:row_bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return nullptr;
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

const float* Qwen38Model::read_private_verify_rows_tmp(id src_private, uint32_t n_rows, __strong id& tmp_shared_out) {
    if (src_private == nil || n_rows == 0u) return nullptr;
    const size_t total_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(vocab_size_) * sizeof(float);
    tmp_shared_out = ctx_.alloc_shared(total_bytes);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(id<MTLBuffer>)src_private
                sourceOffset:0
                    toBuffer:(id<MTLBuffer>)tmp_shared_out
           destinationOffset:0
                        size:total_bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            tmp_shared_out = nil;
            return nullptr;
        }
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)tmp_shared_out contents]);
}

void Qwen38Model::use_kv_slab_resources(id enc_id, int layer_idx, bool write) const {
    if (ctx_.supports_residency_set()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LayerState& st = states_[layer_idx];
    const MTLResourceUsage u = write ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
    const uint32_t ns = kv_pool_.num_slabs();
    __unsafe_unretained id<MTLResource> res[RadixKvPool::MAX_SLABS * 4u];
    NSUInteger n = 0;
    for (uint32_t s = 0; s < ns; ++s) {
        if (st.k_slabs[s] != nil)  res[n++] = (id<MTLBuffer>)st.k_slabs[s];
        if (st.v_slabs[s] != nil)  res[n++] = (id<MTLBuffer>)st.v_slabs[s];
        if (st.ks_slabs[s] != nil) res[n++] = (id<MTLBuffer>)st.ks_slabs[s];
        if (st.vs_slabs[s] != nil) res[n++] = (id<MTLBuffer>)st.vs_slabs[s];
    }
    if (n > 0) [enc useResources:res count:n usage:u];
}

void Qwen38Model::encode_cow_page_copies(id enc_id, const std::vector<RadixKvPool::CowCopyOp>& cow_ops) {
    if (cow_ops.empty()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    for (const auto& op : cow_ops) {
        if (op.valid_tokens == 0u) continue;
        KvCopyPageParams cp{
            op.src_packed_id, op.dst_packed_id,
            static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
            op.valid_tokens, static_cast<uint32_t>(kv_bits_), 0u, 0u
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_copy_page_];
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            use_kv_slab_resources(enc, i, /*write=*/true);
            [enc setBuffer:(id<MTLBuffer>)states_[i].buf_slab_table offset:0 atIndex:0];
            [enc setBytes:&cp length:sizeof(cp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), op.valid_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::flush_cow_page_copies(std::vector<RadixKvPool::CowCopyOp>& cow_ops) {
    if (cow_ops.empty()) return;
    struct CowRollbackOnThrow {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        bool committed = false;
        ~CowRollbackOnThrow() {
            if (!committed && !ops.empty()) {
                self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                self->sync_page_table_gpu();
            }
        }
    } guard{this, cow_ops, false};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_cow_page_copies(enc, cow_ops);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal COW page copy error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
    kv_pool_.finish_cow_ops(cow_ops);
    guard.committed = true;
}

void Qwen38Model::ensure_kv_capacity(int needed) {
    if (needed <= kv_cap_) return;
    if (needed > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    int new_cap = needed;
    if (needed <= 16384) {
        new_cap = std::max(needed, std::max(kv_cap_ * 2, 1024));
        new_cap = ((new_cap + 1023) / 1024) * 1024;
    } else {
        new_cap = ((needed + 16383) / 16384) * 16384;
    }
    new_cap = std::min(new_cap, max_seq_len_);

    // The target's paged KV grows by adding RadixKvPool slabs, so only the Quest k_bounds and the flat MTP KV
    // are reallocated here. Replaced buffers stay alive in old_res until they leave keep_warm_bufs_ and
    // ctx_.residency_set().
    std::vector<id> old_res;
    std::vector<id> new_res;
    struct ResizeResidencyGuard {
        Qwen38Model* self;
        std::vector<id>& old_r;
        std::vector<id>& new_r;
        ~ResizeResidencyGuard() {
            if (!old_r.empty() || !new_r.empty()) {
                self->replace_resident_buffers(old_r, new_r);
            }
        }
    } resize_res_guard{this, old_res, new_res};

    if (sparse_kv_budget_ > 0) {
        const size_t new_kb_sz = static_cast<size_t>(ceil_div(static_cast<uint32_t>(new_cap), QUEST_PAGE_SIZE)) * num_kv_heads_ * head_dim_ * 4ull;
        const size_t page_kb_bytes = static_cast<size_t>(num_kv_heads_) * head_dim_ * 4ull;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            @autoreleasepool {
                id nkb = ctx_.alloc_private(new_kb_sz);
                if (states_[i].k_bounds != nil && states_[i].quest_built_pages > 0) {
                    size_t copy_kb = static_cast<size_t>(states_[i].quest_built_pages) * page_kb_bytes;
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[i].k_bounds sourceOffset:0 toBuffer:(id<MTLBuffer>)nkb destinationOffset:0 size:copy_kb];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) {
                        throw std::runtime_error(std::string("Metal Quest k_bounds grow blit error: ") +
                                                 [[cb.error localizedDescription] UTF8String]);
                    }
                }
                if (states_[i].k_bounds != nil) old_res.push_back(states_[i].k_bounds);
                states_[i].k_bounds = nkb;
                if (nkb != nil) new_res.push_back(nkb);
            }
        }
    }

    if (mtp_loaded_) {
        const size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
        const size_t mtp_row_kv_bytes = (static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(uint16_t)) / mtp_elem_div;
        const size_t mtp_row_sb_bytes = (mtp_kv_bits_ < 16)
            ? (static_cast<size_t>(num_kv_heads_) * (head_dim_ / 64) * 2 * sizeof(uint16_t))
            : 0;
        const size_t mtp_new_kv_sz = static_cast<size_t>(new_cap) * mtp_row_kv_bytes;
        const size_t mtp_new_sb_sz = static_cast<size_t>(new_cap) * mtp_row_sb_bytes;
        @autoreleasepool {
            id nk = ctx_.alloc_private(mtp_new_kv_sz);
            id nv = ctx_.alloc_private(mtp_new_kv_sz);
            id nksb = (mtp_row_sb_bytes > 0) ? ctx_.alloc_private(mtp_new_sb_sz) : nil;
            id nvsb = (mtp_row_sb_bytes > 0) ? ctx_.alloc_private(mtp_new_sb_sz) : nil;

            if (mtp_pos_ > 0) {
                size_t copy_mtp = static_cast<size_t>(mtp_pos_) * mtp_row_kv_bytes;
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_cache_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nk destinationOffset:0 size:copy_mtp];
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_cache_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nv destinationOffset:0 size:copy_mtp];
                if (mtp_row_sb_bytes > 0) {
                    size_t copy_mtp_sb = static_cast<size_t>(mtp_pos_) * mtp_row_sb_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_sb_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nksb destinationOffset:0 size:copy_mtp_sb];
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_sb_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nvsb destinationOffset:0 size:copy_mtp_sb];
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    throw std::runtime_error(std::string("Metal MTP KV grow blit error: ") +
                                             [[cb.error localizedDescription] UTF8String]);
                }
            }

            if (mtp_k_cache_ != nil) old_res.push_back(mtp_k_cache_);
            if (mtp_v_cache_ != nil) old_res.push_back(mtp_v_cache_);
            mtp_k_cache_ = nk;
            mtp_v_cache_ = nv;
            if (nk != nil) new_res.push_back(nk);
            if (nv != nil) new_res.push_back(nv);
            if (mtp_row_sb_bytes > 0) {
                if (mtp_k_sb_ != nil) old_res.push_back(mtp_k_sb_);
                if (mtp_v_sb_ != nil) old_res.push_back(mtp_v_sb_);
                mtp_k_sb_ = nksb;
                mtp_v_sb_ = nvsb;
                if (nksb != nil) new_res.push_back(nksb);
                if (nvsb != nil) new_res.push_back(nvsb);
            }
        }
    }
    kv_cap_ = new_cap;
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? mtp_pos_ : -1);
}

void Qwen38Model::shrink_kv_capacity(int target_cap) {
    int new_cap = std::min(max_seq_len_, std::max(target_cap, 1024));
    if (new_cap < kv_cap_) {
        // A pinned RAM snapshot (pin_priority >= 2) relies on the flat MTP KV cache up to s.mtp_pos, so the
        // capacity is not reduced while one exists.
        if (mtp_loaded_) {
            for (const auto& s : ram_snapshots_) {
                if (s.kv_valid && s.pin_priority >= 2 && s.mtp_pos > 0) {
                    trim_empty_kv_slabs(1u);
                    return;
                }
            }
        }
        // Invalidate the RAM snapshots before trimming slabs, so the pages they retain can be freed.
        invalidate_ram_snapshots_from(0, 0);
    }
    trim_empty_kv_slabs(1u);
    if (new_cap >= kv_cap_) return;

    // Remove the old buffers from keep_warm_bufs_ and ctx_.residency_set() before releasing them, and release
    // them before allocating the smaller replacements, so the two sets are never resident together.
    {
        std::vector<id> dead_res;
        if (sparse_kv_budget_ > 0) {
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) continue;
                if (states_[i].k_bounds != nil) {
                    dead_res.push_back(states_[i].k_bounds);
                    states_[i].k_bounds = nil;
                }
                states_[i].quest_built_pages = 0;
            }
        }
        if (mtp_loaded_) {
            if (mtp_k_cache_ != nil)  { dead_res.push_back(mtp_k_cache_);  mtp_k_cache_ = nil; }
            if (mtp_v_cache_ != nil)  { dead_res.push_back(mtp_v_cache_);  mtp_v_cache_ = nil; }
            if (mtp_k_sb_ != nil)     { dead_res.push_back(mtp_k_sb_);     mtp_k_sb_ = nil; }
            if (mtp_v_sb_ != nil)     { dead_res.push_back(mtp_v_sb_);     mtp_v_sb_ = nil; }
        }
        if (!dead_res.empty()) {
            replace_resident_buffers(dead_res, {});
        }
    }

    std::vector<id> new_res;
    struct ShrinkResidencyGuard {
        Qwen38Model* self;
        std::vector<id>& new_r;
        ~ShrinkResidencyGuard() {
            if (!new_r.empty()) {
                self->replace_resident_buffers({}, new_r);
            }
        }
    } shrink_res_guard{this, new_res};

    if (sparse_kv_budget_ > 0) {
        const size_t new_kb_sz = static_cast<size_t>(ceil_div(static_cast<uint32_t>(new_cap), QUEST_PAGE_SIZE)) * num_kv_heads_ * head_dim_ * 4ull;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            @autoreleasepool {
                id nkb = ctx_.alloc_private(new_kb_sz);
                states_[i].k_bounds = nkb;
                if (nkb != nil) new_res.push_back(nkb);
                states_[i].quest_built_pages = 0;
            }
        }
    }
    if (mtp_loaded_) {
        const size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
        const size_t mtp_row_kv_bytes = (static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(uint16_t)) / mtp_elem_div;
        const size_t mtp_row_sb_bytes = (mtp_kv_bits_ < 16)
            ? (static_cast<size_t>(num_kv_heads_) * (head_dim_ / 64) * 2 * sizeof(uint16_t))
            : 0;
        const size_t mtp_new_kv_sz = static_cast<size_t>(new_cap) * mtp_row_kv_bytes;
        const size_t mtp_new_sb_sz = static_cast<size_t>(new_cap) * mtp_row_sb_bytes;
        @autoreleasepool {
            mtp_k_cache_ = ctx_.alloc_private(mtp_new_kv_sz);
            mtp_v_cache_ = ctx_.alloc_private(mtp_new_kv_sz);
            if (mtp_k_cache_ != nil) new_res.push_back(mtp_k_cache_);
            if (mtp_v_cache_ != nil) new_res.push_back(mtp_v_cache_);
            if (mtp_row_sb_bytes > 0) {
                mtp_k_sb_ = ctx_.alloc_private(mtp_new_sb_sz);
                mtp_v_sb_ = ctx_.alloc_private(mtp_new_sb_sz);
                if (mtp_k_sb_ != nil) new_res.push_back(mtp_k_sb_);
                if (mtp_v_sb_ != nil) new_res.push_back(mtp_v_sb_);
            }
        }
    }
    kv_cap_ = new_cap;
}

void Qwen38Model::reset() {
    if (ane_ && ane_->ready()) {
        ane_->drain_all_slots();
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) {
                id<MTLBuffer> cs = states_[i].conv_state;
                id<MTLBuffer> ss = states_[i].ssm_state;
                [blit fillBuffer:cs range:NSMakeRange(0, cs.length) value:0];
                [blit fillBuffer:ss range:NSMakeRange(0, ss.length) value:0];
            } else {
                states_[i].quest_built_pages = 0;
            }
        }
        if (dflash_loaded_) {
            for (size_t l = 0; l < df_k_cache_.size(); ++l) {
                id<MTLBuffer> kc = df_k_cache_[l];
                id<MTLBuffer> vc = df_v_cache_[l];
                if (kc != nil) [blit fillBuffer:kc range:NSMakeRange(0, kc.length) value:0];
                if (vc != nil) [blit fillBuffer:vc range:NSMakeRange(0, vc.length) value:0];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal reset blit error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
    kv_pool_.release_pages(active_kv_pages_);
    synced_page_table_.clear();
    active_img_sig_ = 0u;
    active_image_hashes_.clear();
    max_spec_tokens_ = 0;
    pos_ = 0;
    rope_delta_ = 0;
    mtp_pos_ = 0;
    gdn_sr_step_ = 0u;
    df_kv_len_ = 0;
    df_ring_valid_from_ = 0;
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    ++df_ring_epoch_;
    df_ring_max_written_ = 0;
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_ema_acc_ = 0.25f;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    df_zero_streak_ = 0;
    df_throttle_skip_ = 0;
    last_m8_chosen_ = 0;
    last_m8_pad0_ = 1u;
    prefill_cancelled_ = false;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    df_dyn_horizon_.reset_cal();
    last_bonus_entropy_ = -1.0f;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_from_sess_ = true;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    wide_miss_cooldown_ = 0;
    if (kv_cap_ > 8192 || kv_pool_.total_token_capacity() > 8192u) {
        shrink_kv_capacity(1024);
    }
    mtp_seeded_ = false;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;
    rec_slot_ = 0;
    rec_slot_used_wy_[0] = false;
    rec_slot_used_wy_[1] = false;
    cur_tree_ = TreeParams{};
    last_t7_m_ = 0;
    last_t7_tree_ = false;
    cur_mrope_buf_ = nil;
    cur_vis_count_ = 0;
    mtp_alpha_ema_ = 0.72f;
    draft_vocab_size_ = std::min<uint32_t>(dflash_loaded_ ? 98304u : FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
    draft_miss_mask_ = 0u;
    reset_draft_row_map();
    token_history_.clear();
    compactor_.reset_seen();
    suffix_cache_.begin_turn();
}



bool Qwen38Model::rewind_to(int target_pos) {
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (target_pos < 0 || target_pos > pos_) return false;
    if (target_pos == pos_) return true;
    if (target_pos == 0) {
        reset();
        return true;
    }
    if (static_cast<int>(token_history_.size()) >= target_pos) {
        std::vector<int> prefix(token_history_.begin(), token_history_.begin() + target_pos);
        size_t img_count = 0;
        if (!active_image_hashes_.empty() && has_vision()) {
            const int img_tok = image_token_id_;
            bool in_span = false;
            for (int i = 0; i < target_pos; ++i) {
                if (prefix[static_cast<size_t>(i)] == img_tok) {
                    if (!in_span) { ++img_count; in_span = true; }
                } else {
                    in_span = false;
                }
            }
            if (in_span && target_pos < static_cast<int>(token_history_.size()) &&
                token_history_[static_cast<size_t>(target_pos)] == img_tok) {
                return false;
            }
        }
        std::vector<uint64_t> prefix_imgs;
        if (img_count <= active_image_hashes_.size()) {
            prefix_imgs.assign(active_image_hashes_.begin(),
                               active_image_hashes_.begin() + static_cast<ptrdiff_t>(img_count));
        }
        std::vector<int> restored_toks;
        std::vector<uint64_t> restored_imgs;
        const int got = restore_best_ram_snapshot(prefix, restored_toks, prefix_imgs, &restored_imgs);
        if (got == target_pos) return true;
    }
    // Pure-KV models (no GDN layers, no drafter, no multimodal images) can truncate paged KV directly.
    if (num_lin_layers_ == 0 && !mtp_loaded_ && !dflash_loaded_ && active_image_hashes_.empty()) {
        const size_t keep_pages = (static_cast<size_t>(target_pos) + RadixKvPool::PAGE_TOK - 1u) / RadixKvPool::PAGE_TOK;
        if (keep_pages < active_kv_pages_.size()) {
            std::vector<uint32_t> drop(active_kv_pages_.begin() + static_cast<ptrdiff_t>(keep_pages),
                                       active_kv_pages_.end());
            kv_pool_.release_pages(drop);
            active_kv_pages_.resize(keep_pages);
            sync_page_table_gpu(keep_pages);
        }
        pos_ = target_pos;
        if (static_cast<int>(token_history_.size()) > target_pos) {
            token_history_.resize(static_cast<size_t>(target_pos));
        }
        return true;
    }
    return false;
}

bool Qwen38Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                     const std::vector<uint64_t>& image_hashes) {
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    wait_pending_save();

    size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    size_t kv_active = (static_cast<size_t>(pos_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    size_t sb_active = (kv_bits_ < 16)
        ? (static_cast<size_t>(pos_) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
    size_t mtp_kv_active = mtp_loaded_
        ? ((static_cast<size_t>(mtp_pos_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / mtp_elem_div)
        : 0;
    size_t mtp_sb_active = (mtp_loaded_ && mtp_kv_bits_ < 16)
        ? (static_cast<size_t>(mtp_pos_) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    size_t mtp_hid_bytes = mtp_loaded_ ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0;
    size_t df_ring_sz = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0;

    size_t total_state = 0;
    for (int i = 0; i < num_layers_; ++i) {
        total_state += layers_[i].is_linear ? (cs_bytes + ss_bytes) : (2 * kv_active + 2 * sb_active);
    }
    if (mtp_loaded_) total_state += 2 * mtp_kv_active + 2 * mtp_sb_active + mtp_hid_bytes;
    if (dflash_loaded_) total_state += static_cast<size_t>(dflash_->config().num_layers) * 2 * df_ring_sz;

    const size_t staging_cap = state_io::micache_staging_threshold_bytes(ctx_.recommended_max_working_set_size());

    if (total_state > staging_cap) {
        // Bounded <=64 MiB (16 MiB <=24 GiB) F_NOCACHE streaming MICACHE3 save — 100% wire-compatible,
        // eliminates the 4.4 GiB @ 128k monolithic shared staging RAM spike.
        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = compute_model_hash(info_);
        hdr.pos = static_cast<uint32_t>(pos_);
        hdr.reserved = MICACHE_FLAG_ALIGNED16 | (mtp_loaded_
            ? (0x80000000u | (mtp_kv_bits_ < 16 ? 0x40000000u : 0u) | (mtp_kv_bits_ == 4 ? 0x20000000u : 0u) | (static_cast<uint32_t>(mtp_pos_) & 0x0FFFFFFFu))
            : (dflash_loaded_ ? (0x40000000u | (static_cast<uint32_t>(df_kv_len_) & 0x0FFFFFFFu)) : 0u));
        hdr.state_bytes = total_state;
        MultimodalCacheMeta meta{static_cast<int32_t>(rope_delta_), static_cast<uint32_t>(image_hashes.size())};
        MicacheV3Ext v3_ext{};
        v3_ext.df_ring_valid_from = dflash_loaded_ ? static_cast<uint32_t>(std::max(0, df_ring_valid_from_)) : 0u;
        v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

        const uint64_t tmp_seq = save_tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);
        state_io::MicacheStreamWriter writer;
        if (!writer.open(path, tmp_seq)) return false;

        uint64_t v3_ext_off = 0, state_base_off = 0;
        bool ok = writer.write_v3_prefix(hdr, tokens, meta, image_hashes, v3_ext, v3_ext_off, state_base_off);
        if (!ok) return false;

        const size_t per_tok_kv = (static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(uint16_t)) / elem_div;
        const size_t per_tok_sb = (kv_bits_ < 16)
            ? (static_cast<size_t>(num_kv_heads_) * (head_dim_ / 64) * 2 * sizeof(uint16_t))
            : 0u;
        const size_t per_tok_all = 2u * per_tok_kv + 2u * per_tok_sb;
        const size_t min_stage = std::max<size_t>({
            staging_cap,
            cs_bytes + ss_bytes,
            mtp_hid_bytes,
            df_ring_sz,
            per_tok_all * 32u + 64u,
        });
        const size_t stage_sz = std::min<size_t>(min_stage, total_state);

        @autoreleasepool {
            id<MTLBuffer> stage = ctx_.alloc_shared_uninit(stage_sz);
            const uint8_t* sp = static_cast<const uint8_t*>([stage contents]);
            state_io::BlitStreamBatcher batcher(ctx_, stage, sp, stage_sz, writer);

            size_t off = 0;
            for (int i = 0; i < num_layers_ && ok; ++i) {
                if (layers_[i].is_linear) {
                    ok = batcher.enqueue(states_[i].conv_state, cs_bytes, cs_bytes, state_base_off + off);
                    off += cs_bytes;
                    if (ok) ok = batcher.enqueue(states_[i].ssm_state, ss_bytes, ss_bytes, state_base_off + off);
                    off += ss_bytes;
                } else {
                    if (!batcher.flush()) { ok = false; break; }
                    const size_t k_base = state_base_off + off;
                    const size_t v_base = k_base + kv_active;
                    const size_t ks_base = v_base + kv_active;
                    const size_t vs_base = ks_base + sb_active;
                    const uint32_t max_slice = std::max<uint32_t>(
                        32u, static_cast<uint32_t>((stage_sz / std::max<size_t>(per_tok_all, 1u)) & ~31ull));
                    uint32_t t0 = 0;
                    while (t0 < static_cast<uint32_t>(pos_) && ok) {
                        const uint32_t nt = std::min<uint32_t>(max_slice, static_cast<uint32_t>(pos_) - t0);
                        const size_t k_sl = static_cast<size_t>(nt) * per_tok_kv;
                        const size_t sb_sl = static_cast<size_t>(nt) * per_tok_sb;
                        const size_t sk_off = 0;
                        const size_t sv_off = k_sl;
                        const size_t sks_off = 2u * k_sl;
                        const size_t svs_off = 2u * k_sl + sb_sl;

                        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        KvPagedTransferParams tp{
                            t0, nt, static_cast<uint32_t>(num_kv_heads_),
                            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(kv_bits_), 0u, 0u, 0u
                        };
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_paged_transfer_];
                        use_kv_slab_resources(enc, i, /*write=*/false);
                        bind_buffers(enc, {states_[i].buf_slab_table, buf_kv_page_table_, {stage, sk_off}, {stage, sv_off}});
                        [enc setBuffer:(sb_sl > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_sl > 0 ? sks_off : 0u) atIndex:4];
                        [enc setBuffer:(sb_sl > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_sl > 0 ? svs_off : 0u) atIndex:5];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) { ok = false; break; }

                        ok = writer.pwrite_all(sp + sk_off, k_sl, k_base + static_cast<size_t>(t0) * per_tok_kv) &&
                             writer.pwrite_all(sp + sv_off, k_sl, v_base + static_cast<size_t>(t0) * per_tok_kv) &&
                             (sb_sl == 0 || writer.pwrite_all(sp + sks_off, sb_sl, ks_base + static_cast<size_t>(t0) * per_tok_sb)) &&
                             (sb_sl == 0 || writer.pwrite_all(sp + svs_off, sb_sl, vs_base + static_cast<size_t>(t0) * per_tok_sb));
                        t0 += nt;
                    }
                    off += 2 * kv_active + 2 * sb_active;
                }
            }
            if (ok && mtp_loaded_) {
                if (mtp_kv_active > 0) {
                    ok = batcher.enqueue(mtp_k_cache_, mtp_kv_active, mtp_kv_active, state_base_off + off);
                    off += mtp_kv_active;
                    if (ok) ok = batcher.enqueue(mtp_v_cache_, mtp_kv_active, mtp_kv_active, state_base_off + off);
                    off += mtp_kv_active;
                    if (ok && mtp_sb_active > 0) {
                        ok = batcher.enqueue(mtp_k_sb_, mtp_sb_active, mtp_sb_active, state_base_off + off);
                        off += mtp_sb_active;
                        if (ok) ok = batcher.enqueue(mtp_v_sb_, mtp_sb_active, mtp_sb_active, state_base_off + off);
                        off += mtp_sb_active;
                    }
                }
                if (ok) ok = batcher.enqueue(buf_mtp_last_hid_, mtp_hid_bytes, mtp_hid_bytes, state_base_off + off);
                off += mtp_hid_bytes;
            }
            if (ok && dflash_loaded_) {
                for (int l = 0; l < dflash_->config().num_layers && ok; ++l) {
                    ok = batcher.enqueue(df_k_cache_[l], df_ring_sz, df_ring_sz, state_base_off + off);
                    off += df_ring_sz;
                    if (ok) ok = batcher.enqueue(df_v_cache_[l], df_ring_sz, df_ring_sz, state_base_off + off);
                    off += df_ring_sz;
                }
            }
            if (ok) ok = batcher.flush();
        }
        if (!ok) return false;
        return writer.finalize_and_rename(hdr, tokens, meta, image_hashes, v3_ext, v3_ext_off, state_base_off, total_state);
    }

    @autoreleasepool {
        id<MTLBuffer> stage = ctx_.alloc_shared_uninit(total_state);
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        // Step 1: pack the paged full-attention layers into the contiguous .micache layout.
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            KvPagedTransferParams tp{
                0u, static_cast<uint32_t>(pos_), static_cast<uint32_t>(num_kv_heads_),
                static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(kv_bits_), 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_paged_transfer_];
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) {
                    off += cs_bytes + ss_bytes;
                } else {
                    const size_t k_off = off;
                    const size_t v_off = k_off + kv_active;
                    const size_t ks_off = v_off + kv_active;
                    const size_t vs_off = ks_off + sb_active;
                    use_kv_slab_resources(enc, i, /*write=*/false);
                    bind_buffers(enc, {states_[i].buf_slab_table, buf_kv_page_table_, {stage, k_off}, {stage, v_off}});
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? ks_off : 0u) atIndex:4];
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? vs_off : 0u) atIndex:5];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(pos_), 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    off += 2 * kv_active + 2 * sb_active;
                }
            }
            [enc endEncoding];
        }
        // Step 2: blit the linear (GDN) layer states and the MTP or DFlash state into the same stage buffer.
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t off = 0;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) {
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].conv_state sourceOffset:0 toBuffer:stage destinationOffset:off size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].ssm_state sourceOffset:0 toBuffer:stage destinationOffset:off size:ss_bytes];
                off += ss_bytes;
            } else {
                off += 2 * kv_active + 2 * sb_active;
            }
        }
        if (mtp_loaded_) {
            if (mtp_kv_active > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_cache_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_kv_active];
                off += mtp_kv_active;
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_cache_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_kv_active];
                off += mtp_kv_active;
                if (mtp_sb_active > 0) {
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_sb_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_sb_active];
                    off += mtp_sb_active;
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_sb_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_sb_active];
                    off += mtp_sb_active;
                }
            }
            [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_hid_bytes];
            off += mtp_hid_bytes;
        }
        if (dflash_loaded_) {
            for (int l = 0; l < dflash_->config().num_layers; ++l) {
                [blit copyFromBuffer:(id<MTLBuffer>)df_k_cache_[l] sourceOffset:0 toBuffer:stage destinationOffset:off size:df_ring_sz];
                off += df_ring_sz;
                [blit copyFromBuffer:(id<MTLBuffer>)df_v_cache_[l] sourceOffset:0 toBuffer:stage destinationOffset:off size:df_ring_sz];
                off += df_ring_sz;
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            return false;
        }
        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = compute_model_hash(info_);
        hdr.pos = static_cast<uint32_t>(pos_);
        hdr.reserved = MICACHE_FLAG_ALIGNED16 | (mtp_loaded_
            ? (0x80000000u | (mtp_kv_bits_ < 16 ? 0x40000000u : 0u) | (mtp_kv_bits_ == 4 ? 0x20000000u : 0u) | (static_cast<uint32_t>(mtp_pos_) & 0x0FFFFFFFu))
            : (dflash_loaded_ ? (0x40000000u | (static_cast<uint32_t>(df_kv_len_) & 0x0FFFFFFFu)) : 0u));
        hdr.state_bytes = total_state;
        MultimodalCacheMeta meta{static_cast<int32_t>(rope_delta_), static_cast<uint32_t>(image_hashes.size())};
        MicacheV3Ext v3_ext{};
        v3_ext.df_ring_valid_from = dflash_loaded_ ? static_cast<uint32_t>(std::max(0, df_ring_valid_from_)) : 0u;
        v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

        std::shared_ptr<void> stage_owner((void*)CFBridgingRetain(stage), [](void* p) {
            if (p) CFRelease(p);
        });
        const void* stage_ptr = [stage contents];
        std::vector<int> toks_copy = tokens;
        std::vector<uint64_t> imgs_copy = image_hashes;
        std::string path_copy = path;
        const uint64_t tmp_seq = save_tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);

        try {
            save_in_flight_.store(true, std::memory_order_release);
            save_thread_ = std::thread([this, stage_owner = std::move(stage_owner), stage_ptr, hdr, meta, v3_ext,
                                        tmp_seq, toks_copy = std::move(toks_copy),
                                        imgs_copy = std::move(imgs_copy), path_copy = std::move(path_copy),
                                        total_state]() mutable {
                struct SaveFlagGuard {
                    std::atomic<bool>& flag;
                    ~SaveFlagGuard() { flag.store(false, std::memory_order_release); }
                } flag_guard{save_in_flight_};

                (void)state_io::write_micache_v3_atomic(
                    path_copy, tmp_seq, hdr, toks_copy, meta, imgs_copy, v3_ext, stage_ptr, total_state, /*log_errors=*/true);
            });
            return true;
        } catch (const std::exception& ex) {
            save_in_flight_.store(false, std::memory_order_release);
            std::fprintf(stderr, "[prefix_cache] Failed to launch save thread: %s\n", ex.what());
            return false;
        } catch (...) {
            save_in_flight_.store(false, std::memory_order_release);
            return false;
        }
    }
}

void Qwen38Model::service_snapshot_pressure_and_volatility() {
    for (auto& s : ram_snapshots_) {
        if (!s.kv_valid || s.gdn_buf == nil) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status < MTLCommandBufferStatusCompleted) continue;
            const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
            s.save_cb = nil;
            if (!ok) {
                mi::state_bank::discard_and_release_buffer(s.gdn_buf);
                kv_pool_.release_pages(s.page_slots);
                s.kv_valid = false;
                continue;
            }
        }
        mi::state_bank::mark_buffer_volatile(s.gdn_buf);
    }
    const uint8_t lvl = pending_pressure_shed_.exchange(0u, std::memory_order_acq_rel);
    if (lvl >= static_cast<uint8_t>(MemoryPressureLevel::CRITICAL)) {
        for (auto& s : ram_snapshots_) {
            if (!s.kv_valid || s.pin_priority >= 2) continue;
            if (s.save_cb != nil) {
                [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                s.save_cb = nil;
            }
            mi::state_bank::discard_and_release_buffer(s.gdn_buf);
            kv_pool_.release_pages(s.page_slots);
            s.kv_valid = false;
        }
    }
}

void Qwen38Model::invalidate_ram_snapshots_from(int /*write_start_pos*/, int mtp_write_start_pos) {
    // Full-attention layers use reference-counted copy-on-write KV pages, so a target KV write does not
    // overwrite a snapshot's pages. Only the flat MTP KV cache needs invalidation by position.
    if (!mtp_loaded_ || mtp_write_start_pos < 0) return;
    for (auto& s : ram_snapshots_) {
        if (!s.kv_valid) continue;
        if (mtp_write_start_pos < s.mtp_pos) {
            if (s.save_cb != nil) {
                [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                s.save_cb = nil;
            }
            mi::state_bank::discard_and_release_buffer(s.gdn_buf);
            kv_pool_.release_pages(s.page_slots);
            s.kv_valid = false;
        }
    }
}

void Qwen38Model::collect_keep_warm_buffers() {
    keep_warm_bufs_.clear();
    std::unordered_set<const void*> seen;
    auto add_buf = [&](id b) {
        if (b == nil) return;
        const void* ptr = (__bridge const void*)b;
        if (seen.insert(ptr).second) {
            keep_warm_bufs_.push_back(b);
        }
    };
    auto add_tv = [&](const TensorView& tv) { add_buf(tv.buffer); };
    auto add_q4 = [&](const Q4Weight& q) {
        add_tv(q.w); add_tv(q.s); add_tv(q.b); add_tv(q.tile);
    };
    auto add_df_q4 = [&](const DFlashQ4Weight& q) {
        add_tv(q.w); add_tv(q.s); add_tv(q.b); add_tv(q.tile);
    };
    auto add_layer = [&](const LayerWeights& lw) {
        add_tv(lw.input_norm);
        add_tv(lw.post_attn_norm);
        add_tv(lw.post_attn_norm_share);
        if (lw.is_linear) {
            add_q4(lw.in_proj_qkv);
            add_q4(lw.in_proj_z);
            add_q4(lw.in_proj_b);
            add_q4(lw.in_proj_a);
            add_q4(lw.out_proj);
            add_tv(lw.conv1d_w);
            add_tv(lw.A_log);
            add_tv(lw.dt_bias);
            add_tv(lw.gdn_norm);
        } else {
            add_q4(lw.q_proj);
            add_q4(lw.k_proj);
            add_q4(lw.v_proj);
            add_q4(lw.o_proj);
            add_tv(lw.q_norm);
            add_tv(lw.k_norm);
        }
        if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
            const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
            add_buf(sl.hwx_buf);
            add_buf(sl.buf_scales_offs);
            add_buf(sl.buf_folded_norm);
            add_buf(sl.buf_lut16);
        } else {
            add_q4(lw.gate_proj);
            add_q4(lw.up_proj);
            add_q4(lw.down_proj);
        }
    };

    for (const auto& lw : layers_) add_layer(lw);
    add_tv(final_norm_);
    add_q4(lm_head_);
    if (!use_cpu_embed_) {
        add_q4(embed_tokens_);
    }
    if (dflash_loaded_ && dflash_) {
        add_df_q4(dflash_->fc());
        add_tv(dflash_->hidden_norm());
        add_tv(dflash_->norm());
        add_tv(dflash_->selector_hidden_proj());
        if (df_use_1cb_ && dflash_->has_gpu_codebooks()) {
            add_tv(dflash_->pred_codebook());
            add_tv(dflash_->succ_codebook());
        }
        const int df_nl = dflash_->config().num_layers;
        for (int l = 0; l < df_nl; ++l) {
            const DFlashLayerWeights& dl = dflash_->layer(l);
            add_tv(dl.input_layernorm);
            add_tv(dl.post_attention_layernorm);
            add_tv(dl.q_norm);
            add_tv(dl.k_norm);
            add_tv(dl.attn_base_kernel);
            add_tv(dl.mlp_base_kernel);
            add_df_q4(dl.attn_kernel_proj);
            add_df_q4(dl.mlp_kernel_proj);
            add_df_q4(dl.q_proj);
            add_df_q4(dl.k_proj);
            add_df_q4(dl.v_proj);
            add_df_q4(dl.o_proj);
            add_df_q4(dl.gate_proj);
            add_df_q4(dl.up_proj);
            add_df_q4(dl.down_proj);
        }
    }
    if (mtp_loaded_) {
        add_q4(mtp_.fc);
        add_tv(mtp_.pre_fc_norm_embedding);
        add_tv(mtp_.pre_fc_norm_hidden);
        add_tv(mtp_.norm);
        add_layer(mtp_.layer);
        add_buf(mtp_k_cache_);
        add_buf(mtp_v_cache_);
        add_buf(mtp_k_sb_);
        add_buf(mtp_v_sb_);
    }
    if (dflash_loaded_) {
        for (id b : df_k_cache_) add_buf(b);
        for (id b : df_v_cache_) add_buf(b);
    }
    for (const auto& st : states_) {
        add_buf(st.conv_state);
        add_buf(st.ssm_state);
        add_buf(st.buf_slab_table);
        add_buf(st.k_bounds);
    }
    for (int sl = 0; sl < 2; ++sl) {
        add_buf(buf_rec_wy_k_[sl]);
        add_buf(buf_rec_wy_u_[sl]);
        add_buf(buf_rec_wy_gamma_[sl]);
    }
    add_buf(buf_hidden_);
    add_buf(buf_hidden_alt_);
    add_buf(buf_kv_page_table_);
    add_buf(buf_sk_part_sq_);
    if (compactor_.ready()) {
        for (id b : compactor_.buffers()) add_buf(b);
    }
    if (bitscreen_.ready()) {
        for (id b : bitscreen_.buffers()) add_buf(b);
    }
    if (ctx_.supports_residency_set()) {
        std::vector<id> required_allocs;
        if (scratch_arena_.heap() != nil) required_allocs.push_back(scratch_arena_.heap());
        for (const auto& st : states_) {
            if (st.buf_slab_table != nil) required_allocs.push_back(st.buf_slab_table);
        }
        if (buf_kv_page_table_ != nil) required_allocs.push_back(buf_kv_page_table_);
        if (!required_allocs.empty()) {
            ctx_.add_resident_allocations(required_allocs, /*commit_now=*/false, /*required=*/true);
        }
        ctx_.add_resident_allocations(keep_warm_bufs_, /*commit_now=*/true, /*required=*/false);
    }
}

bool Qwen38Model::save_ram_snapshot(const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes,
                                    int pin_priority) {
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    // Service pending memory pressure & mark completed snapshots volatile BEFORE allocating/selecting slots.
    service_snapshot_pressure_and_volatility();
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.gdn_buf);
        kv_pool_.release_pages(s.page_slots);
        s.kv_valid = false;
    };

    const size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    const size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    const size_t mtp_hid_bytes = mtp_loaded_ ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0ull;
    const size_t df_ring_sz = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0ull;
    const size_t df_ring_bytes = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_layers) * 2ull * df_ring_sz)
        : 0ull;
    size_t slot_bytes = mtp_hid_bytes + df_ring_bytes;
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) slot_bytes += cs_bytes + ss_bytes;
    }

    const size_t max_slots_by_budget = mi::state_bank::max_snapshot_slots(
        ctx_.recommended_max_working_set_size(), slot_bytes, MAX_RAM_SNAPSHOTS);
    if (max_slots_by_budget == 0u) return false;

    // An identical snapshot already exists: refresh its priority and LRU sequence, with no GPU blit.
    for (auto& s : ram_snapshots_) {
        if (!s.kv_valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position == pos_ && s.rope_delta == rope_delta_ &&
            s.tokens == tokens && s.image_hashes == image_hashes) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            s.mtp_pos = mtp_loaded_ ? mtp_pos_ : 0;
            if (!s.has_df_ring) {
                s.df_kv_len = dflash_loaded_ ? df_kv_len_ : 0;
                s.df_ring_valid_from = dflash_loaded_ ? df_ring_valid_from_ : 0;
                s.df_ring_epoch = df_ring_epoch_;
            }
            return true;
        }
    }

    const size_t target_idx = mi::state_bank::select_capture_slot(
        ram_snapshots_, max_slots_by_budget, [](const RamSnapshot& s) { return s.kv_valid; });

    RamSnapshot& slot = ram_snapshots_[target_idx];
    if (slot.save_cb != nil) {
        [(id<MTLCommandBuffer>)slot.save_cb waitUntilCompleted];
        slot.save_cb = nil;
    }
    if (slot_bytes > 0) {
        if (slot.gdn_buf != nil &&
            ([(id<MTLBuffer>)slot.gdn_buf length] < slot_bytes ||
             !mi::state_bank::pin_buffer_nonvolatile(slot.gdn_buf))) {
            mi::state_bank::discard_and_release_buffer(slot.gdn_buf);
        }
        if (slot.gdn_buf == nil) {
            slot.gdn_buf = ctx_.alloc_private(slot_bytes);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (!layers_[i].is_linear) continue;
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].conv_state sourceOffset:0
                            toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].ssm_state sourceOffset:0
                            toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:ss_bytes];
                off += ss_bytes;
            }
            if (mtp_loaded_ && mtp_hid_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ sourceOffset:0
                            toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:mtp_hid_bytes];
                off += mtp_hid_bytes;
            }
            if (dflash_loaded_ && df_ring_sz > 0) {
                for (int l = 0; l < dflash_->config().num_layers; ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)df_k_cache_[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:df_ring_sz];
                    off += df_ring_sz;
                    [blit copyFromBuffer:(id<MTLBuffer>)df_v_cache_[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:df_ring_sz];
                    off += df_ring_sz;
                }
            }
            [blit endEncoding];
            // The command queue is serial, so later GPU work runs after this blit without waiting here.
            // Keep cb so restore_best_ram_snapshot can check its status and invalidate the slot if it failed.
            slot.save_cb = cb;
            [cb commit];
        }
    }

    // Release the slot's old pages, then retain the active KV pages; no KV data is copied.
    kv_pool_.release_pages(slot.page_slots);
    slot.page_slots = active_kv_pages_;
    kv_pool_.retain_pages(slot.page_slots);
    slot.img_sig = active_img_sig_;
    slot.tokens = tokens;
    slot.image_hashes = image_hashes;
    slot.position = pos_;
    slot.rope_delta = rope_delta_;
    slot.mtp_pos = mtp_loaded_ ? std::min(mtp_pos_, std::max(0, pos_ - 1)) : 0;
    slot.df_kv_len = dflash_loaded_ ? df_kv_len_ : 0;
    slot.df_ring_valid_from = dflash_loaded_ ? df_ring_valid_from_ : 0;
    slot.df_ring_epoch = df_ring_epoch_;
    slot.has_df_ring = dflash_loaded_ && (df_ring_sz > 0);
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++ram_snap_seq_;
    slot.kv_valid = true;
    return true;
}

int Qwen38Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                           std::vector<int>& out_tokens,
                                           const std::vector<uint64_t>& target_image_hashes,
                                           std::vector<uint64_t>* out_image_hashes) {
    if (target_tokens.size() <= 1 || ram_snapshots_.empty()) return 0;
    service_snapshot_pressure_and_volatility();

    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.gdn_buf);
        kv_pool_.release_pages(s.page_slots);
        s.kv_valid = false;
    };

    std::vector<size_t> cands;
    cands.reserve(ram_snapshots_.size());
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        RamSnapshot& s = ram_snapshots_[i];
        if (!s.kv_valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (mtp_loaded_ && s.mtp_pos > kv_cap_) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (s.page_slots.size() < need_pages) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if ((!target_image_hashes.empty() || !s.image_hashes.empty()) &&
            !mi::state_bank::prefix_image_spans_match(target_tokens, s.position, image_token_id_, s.image_hashes.size())) {
            continue;
        }
        cands.push_back(i);
    }
    if (cands.empty()) return 0;
    mi::state_bank::sort_restore_candidates(ram_snapshots_, cands);

    int best_idx = -1;
    for (size_t idx : cands) {
        RamSnapshot& cand = ram_snapshots_[idx];
        if (!mi::state_bank::wait_and_pin_candidate(cand.save_cb, cand.gdn_buf, [&]() { invalidate_slot(cand); })) {
            continue;
        }
        best_idx = static_cast<int>(idx);
        break;
    }
    if (best_idx < 0) return 0;

    RamSnapshot& best = ram_snapshots_[static_cast<size_t>(best_idx)];
    if (ane_ && ane_->ready()) {
        ane_->drain_all_slots();
    }

    bool df_ring_intact = false;
    if (dflash_loaded_) {
        const int win = dflash_->config().sliding_window;
        const int s_ring_lo = std::max(0, best.df_kv_len - win);
        df_ring_intact = (best.df_ring_epoch == df_ring_epoch_) && (df_ring_max_written_ <= s_ring_lo + win);
    }

    const size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    const size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    const size_t mtp_hid_bytes = mtp_loaded_ ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0ull;
    const size_t df_ring_sz = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0ull;
    const size_t df_ring_bytes = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_layers) * 2ull * df_ring_sz)
        : 0ull;
    size_t df_ring_off = mtp_hid_bytes;
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) df_ring_off += cs_bytes + ss_bytes;
    }
    const bool can_restore_df_ring = dflash_loaded_ && best.has_df_ring && (best.gdn_buf != nil) &&
                                     (df_ring_bytes > 0) &&
                                     ([(id<MTLBuffer>)best.gdn_buf length] >= df_ring_off + df_ring_bytes);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (best.gdn_buf != nil) {
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (!layers_[i].is_linear) continue;
                [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                            toBuffer:(id<MTLBuffer>)states_[i].conv_state destinationOffset:0 size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                            toBuffer:(id<MTLBuffer>)states_[i].ssm_state destinationOffset:0 size:ss_bytes];
                off += ss_bytes;
            }
            if (mtp_loaded_ && mtp_hid_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                            toBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ destinationOffset:0 size:mtp_hid_bytes];
                off += mtp_hid_bytes;
            }
            if (!df_ring_intact && can_restore_df_ring) {
                for (int l = 0; l < dflash_->config().num_layers; ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                                toBuffer:(id<MTLBuffer>)df_k_cache_[l] destinationOffset:0 size:df_ring_sz];
                    off += df_ring_sz;
                    [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                                toBuffer:(id<MTLBuffer>)df_v_cache_[l] destinationOffset:0 size:df_ring_sz];
                    off += df_ring_sz;
                }
            }
        }
        if (dflash_loaded_ && !df_ring_intact && !can_restore_df_ring) {
            for (size_t l = 0; l < df_k_cache_.size(); ++l) {
                id<MTLBuffer> kc = df_k_cache_[l];
                id<MTLBuffer> vc = df_v_cache_[l];
                if (kc != nil) [blit fillBuffer:kc range:NSMakeRange(0, kc.length) value:0];
                if (vc != nil) [blit fillBuffer:vc range:NSMakeRange(0, vc.length) value:0];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            mi::state_bank::mark_buffer_volatile(best.gdn_buf);
            return 0;
        }
    }
    mi::state_bank::mark_buffer_volatile(best.gdn_buf);

    // Keep the Quest min/max bounds of prefix pages that are shared with the current state and unchanged.
    int preserved_quest_pages = 0;
    if (active_img_sig_ == best.img_sig && rope_delta_ == best.rope_delta) {
        size_t common_toks = 0;
        const size_t min_toks = std::min(token_history_.size(), best.tokens.size());
        while (common_toks < min_toks && token_history_[common_toks] == best.tokens[common_toks]) {
            ++common_toks;
        }
        const size_t max_full_pages = std::min({
            active_kv_pages_.size(),
            best.page_slots.size(),
            common_toks / QUEST_PAGE_SIZE,
            static_cast<size_t>(best.position) / QUEST_PAGE_SIZE
        });
        size_t p = 0;
        while (p < max_full_pages && active_kv_pages_[p] == best.page_slots[p]) {
            ++p;
        }
        preserved_quest_pages = static_cast<int>(p);
    }

    best.last_used_seq = ++ram_snap_seq_;
    out_tokens = best.tokens;
    if (out_image_hashes) {
        *out_image_hashes = best.image_hashes;
    }

    // Point the active page table at the snapshot's retained pages; no KV data is copied.
    kv_pool_.release_pages(active_kv_pages_);
    active_kv_pages_ = best.page_slots;
    kv_pool_.retain_pages(active_kv_pages_);
    sync_page_table_gpu();
    active_img_sig_ = best.img_sig;
    active_image_hashes_ = best.image_hashes;
    max_spec_tokens_ = 0;

    pos_ = best.position;
    rope_delta_ = best.rope_delta;
    if (sparse_kv_budget_ > 0) {
        ensure_kv_capacity(pos_);
    }
    for (int i = 0; i < num_layers_; ++i) {
        if (!layers_[i].is_linear) {
            states_[i].quest_built_pages = std::min(states_[i].quest_built_pages, preserved_quest_pages);
        }
    }
    cur_mrope_buf_ = nil;
    cur_vis_count_ = 0;
    mtp_pos_ = mtp_loaded_ ? best.mtp_pos : 0;
    mtp_seeded_ = false;
    if (dflash_loaded_) {
        if (df_ring_intact) {
            df_kv_len_ = best.df_kv_len;
            df_ring_valid_from_ = best.df_ring_valid_from;
            if (best.df_kv_len < df_ring_max_written_) {
                // Rolling back inside the ring window: writes from best.df_kv_len onward will overwrite ring rows
                // that deeper snapshots rely on. Advance df_ring_epoch_ to invalidate those, and move `best` and
                // its prefix snapshots to the new epoch so their ring contents stay usable.
                const uint64_t old_epoch = df_ring_epoch_;
                ++df_ring_epoch_;
                for (auto& snap : ram_snapshots_) {
                    if (snap.kv_valid && snap.df_ring_epoch == old_epoch &&
                        snap.df_kv_len <= best.df_kv_len &&
                        snap.tokens.size() <= best.tokens.size() &&
                        std::equal(snap.tokens.begin(), snap.tokens.end(), best.tokens.begin())) {
                        snap.df_ring_epoch = df_ring_epoch_;
                    }
                }
                df_ring_max_written_ = best.df_kv_len;
            }
        } else if (can_restore_df_ring) {
            df_kv_len_ = best.df_kv_len;
            df_ring_valid_from_ = best.df_ring_valid_from;
            ++df_ring_epoch_;
            best.df_ring_epoch = df_ring_epoch_;
            df_ring_max_written_ = df_kv_len_;
        } else {
            df_kv_len_ = 0;
            df_ring_valid_from_ = best.position;
            ++df_ring_epoch_;
            df_ring_max_written_ = 0;
        }
    } else {
        df_kv_len_ = 0;
        df_ring_valid_from_ = 0;
    }
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_ema_acc_ = 0.25f;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    df_zero_streak_ = 0;
    df_throttle_skip_ = 0;
    prefill_cancelled_ = false;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    df_dyn_horizon_.reset_cal();
    last_bonus_entropy_ = -1.0f;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_from_sess_ = true;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    wide_miss_cooldown_ = 0;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;
    rec_slot_ = 0;
    rec_slot_used_wy_[0] = false;
    rec_slot_used_wy_[1] = false;
    cur_tree_ = TreeParams{};
    last_t7_m_ = 0;
    last_t7_tree_ = false;
    last_m8_chosen_ = 0;
    last_m8_pad0_ = 1u;

    token_history_.clear();
    compactor_.reset_seen();
    suffix_cache_.begin_turn();
    reset_draft_row_map();
    token_history_.reserve(out_tokens.size() + 256);
    push_history_tokens_batch(out_tokens.data(), out_tokens.size(), /*deduplicate_suffix=*/true);
    turn_boundary_pending_ = true;
    draft_miss_mask_ = 0u;
    draft_vocab_size_ = std::min<uint32_t>(dflash_loaded_ ? 98304u : FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
    if (out_tokens.size() >= 16) {
        int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
        for (int tk : out_tokens) {
            if (tk < 0 || static_cast<uint32_t>(tk) >= special_tok_lo_) continue;
            ++n_reg;
            if (tk >= static_cast<int>(FAST_DRAFT_VOCAB)) ++n_gt32;
            if (tk >= static_cast<int>(MED_DRAFT_VOCAB))  ++n_gt64;
            if (tk >= static_cast<int>(HI_DRAFT_VOCAB))   ++n_gt152;
        }
        if (n_reg >= 16) {
            if (n_gt152 * 10 > n_reg) draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
            else if (n_gt64 * 10 > n_reg && draft_vocab_size_ < HI_DRAFT_VOCAB) draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            else if (n_gt32 * 10 > n_reg && draft_vocab_size_ < MED_DRAFT_VOCAB) draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        }
    }
    if (draft_vocab_size_ > draft_vbase_ && draft_vocab_size_ < static_cast<uint32_t>(vocab_size_)) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    return best.position;
}

void Qwen38Model::clear_ram_snapshots() {
    for (auto& s : ram_snapshots_) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
        mi::state_bank::discard_and_release_buffer(s.gdn_buf);
        kv_pool_.release_pages(s.page_slots);
    }
    ram_snapshots_.clear();
    if (kv_pool_.total_token_capacity() > 8192u) {
        trim_empty_kv_slabs(1u);
    }
}

void Qwen38Model::keep_warm() {
    // With an MTLResidencySet (macOS 15+) the weight, state and KV allocations stay wired and no work is needed.
    // Otherwise submit a small command buffer that calls useResources:, because IOGPU unwires idle buffers.
    if (!ctx_.supports_residency_set()) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!keep_warm_bufs_.empty()) {
                std::vector<__unsafe_unretained id<MTLResource>> res;
                res.reserve(keep_warm_bufs_.size());
                for (id b : keep_warm_bufs_) res.push_back((id<MTLBuffer>)b);
                [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
            }
            uint32_t n = 1u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {buf_normed_, buf_qkv_});
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb commit];
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (!has_ane_warm_ || std::chrono::duration<double>(now - last_ane_warm_).count() >= 10.0) {
        if (ane_ && ane_->ready()) {
            ane_->submit(0, 0, 1);
            ane_->wait();
        }
        last_ane_warm_ = now;
        has_ane_warm_ = true;
    }
}

bool Qwen38Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                       std::vector<uint64_t>& out_image_hashes) {
    wait_pending_save();
    state_io::MicacheMmapReader reader;
    state_io::ParsedMicacheFile pf;
    if (!reader.open_and_parse(path, compute_model_hash(info_), static_cast<uint32_t>(max_seq_len_),
                               /*require_v3=*/false, /*allow_images=*/true, /*log_errors=*/true, pf)) {
        return false;
    }
    const uint8_t* base = reader.data();
    void* mapped = reader.raw_mapped();
    const size_t map_len = reader.map_len();
    const PrefixCacheHeader& hdr = pf.hdr;
    const bool is_v2 = pf.is_v2;
    const bool is_v3 = pf.is_v3;
    const bool is_aligned16 = pf.is_aligned16;
    const size_t tok_bytes = pf.tok_bytes;
    const int loaded_rope_delta = is_v2 ? pf.meta.rope_delta : 0;
    const size_t img_off = pf.img_off;
    const size_t img_count = pf.img_count;
    const MicacheV3Ext& loaded_v3 = pf.v3_ext;
    const size_t data_off = pf.data_off;

    // Validate the payload layout and sizes before changing out_tokens, out_image_hashes or KV capacity.
    const size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    const size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t kv_active = (static_cast<size_t>(hdr.pos) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    const size_t sb_active = (kv_bits_ < 16)
        ? (static_cast<size_t>(hdr.pos) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    const bool has_mtp_payload = (hdr.reserved & 0x80000000u) != 0u;
    const bool has_df_payload  = (!has_mtp_payload) && ((hdr.reserved & 0x40000000u) != 0u);
    const bool mtp_is_q        = (hdr.reserved & 0x40000000u) != 0u;
    const bool mtp_is_q4       = (hdr.reserved & 0x20000000u) != 0u;
    const uint32_t saved_mtp_pos = hdr.reserved & (is_aligned16 ? 0x0FFFFFFFu : 0x1FFFFFFFu);
    const int saved_mtp_bits   = mtp_is_q ? (mtp_is_q4 ? 4 : 8) : 16;
    if ((has_mtp_payload || has_df_payload) &&
        (saved_mtp_pos > hdr.pos || saved_mtp_pos > static_cast<uint32_t>(max_seq_len_))) {
        return false;
    }
    if (is_v3 && has_df_payload && loaded_v3.df_ring_valid_from > hdr.pos) {
        return false;
    }
    if (mtp_loaded_ != has_mtp_payload) {
        return false;
    }
    if (has_mtp_payload && (saved_mtp_bits != mtp_kv_bits_)) {
        return false;
    }
    if (dflash_loaded_ != has_df_payload) {
        return false;
    }
    const size_t mtp_elem_div = (saved_mtp_bits == 16) ? 1ull : ((saved_mtp_bits == 8) ? 2ull : 4ull);
    const size_t mtp_kv_active = has_mtp_payload
        ? ((static_cast<size_t>(saved_mtp_pos) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / mtp_elem_div)
        : 0;
    const size_t mtp_sb_active = (has_mtp_payload && mtp_is_q)
        ? (static_cast<size_t>(saved_mtp_pos) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    const size_t mtp_hid_bytes = has_mtp_payload ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0;
    const size_t df_ring_sz = (has_df_payload && dflash_loaded_)
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0;
    size_t expected_state = 0;
    for (int i = 0; i < num_layers_; ++i) {
        expected_state += layers_[i].is_linear ? (cs_bytes + ss_bytes) : (2 * kv_active + 2 * sb_active);
    }
    if (has_mtp_payload) expected_state += 2 * mtp_kv_active + 2 * mtp_sb_active + mtp_hid_bytes;
    if (has_df_payload && dflash_loaded_) expected_state += static_cast<size_t>(dflash_->config().num_layers) * 2 * df_ring_sz;
    if (expected_state != hdr.state_bytes) {
        return false;
    }

    // Grow the MTP and Quest buffers and take exclusive KV pages for the restored hdr.pos tokens.
    const int need_cap = std::max<int>(
        static_cast<int>(hdr.pos),
        (has_mtp_payload && mtp_loaded_) ? static_cast<int>(saved_mtp_pos) : 0
    );
    ensure_kv_capacity(need_cap);
    kv_pool_.release_pages(active_kv_pages_);
    std::vector<RadixKvPool::CowCopyOp> load_cows;
    prepare_kv_write(0, static_cast<int>(hdr.pos), load_cows);
    kv_pool_.finish_cow_ops(load_cows);
    invalidate_ram_snapshots_from(0, 0);

    bool load_cb_error = false;
    @autoreleasepool {
        // Wrap the mapping as an MTLBuffer without a copy when the state is 16-byte aligned (qwen_kv_paged_transfer
        // reads uint4 vectors); otherwise copy it into a shared buffer.
        id<MTLBuffer> stage = (data_off % 16u == 0u)
            ? [(id<MTLDevice>)ctx_.device() newBufferWithBytesNoCopy:mapped
                                                              length:map_len
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil]
            : nil;
        size_t base_off = data_off;
        if (!stage) {
            stage = ctx_.alloc_shared_uninit(hdr.state_bytes);
            std::memcpy([stage contents], base + data_off, hdr.state_bytes);
            base_off = 0;
        }

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        // Step 1: blit the linear (GDN) layer states, the MTP KV and hidden state, and the DFlash rings.
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t off = base_off;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) {
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)states_[i].conv_state destinationOffset:0 size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)states_[i].ssm_state destinationOffset:0 size:ss_bytes];
                off += ss_bytes;
            } else {
                off += 2 * kv_active + 2 * sb_active;
            }
        }
        if (has_mtp_payload && mtp_loaded_) {
            if (mtp_kv_active > 0) {
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_k_cache_ destinationOffset:0 size:mtp_kv_active];
                off += mtp_kv_active;
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_v_cache_ destinationOffset:0 size:mtp_kv_active];
                off += mtp_kv_active;
                if (mtp_sb_active > 0) {
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_k_sb_ destinationOffset:0 size:mtp_sb_active];
                    off += mtp_sb_active;
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_v_sb_ destinationOffset:0 size:mtp_sb_active];
                    off += mtp_sb_active;
                }
            }
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ destinationOffset:0 size:mtp_hid_bytes];
            off += mtp_hid_bytes;
        }
        if (has_df_payload && dflash_loaded_) {
            for (int l = 0; l < dflash_->config().num_layers; ++l) {
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)df_k_cache_[l] destinationOffset:0 size:df_ring_sz];
                off += df_ring_sz;
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)df_v_cache_[l] destinationOffset:0 size:df_ring_sz];
                off += df_ring_sz;
            }
        }
        [blit endEncoding];

        // Step 2: unpack the full-attention layers from the contiguous file layout into the paged KV slabs.
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            KvPagedTransferParams tp{
                0u, hdr.pos, static_cast<uint32_t>(num_kv_heads_),
                static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(kv_bits_), 1u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_paged_transfer_];
            size_t koff = base_off;
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) {
                    koff += cs_bytes + ss_bytes;
                } else {
                    const size_t k_off = koff;
                    const size_t v_off = k_off + kv_active;
                    const size_t ks_off = v_off + kv_active;
                    const size_t vs_off = ks_off + sb_active;
                    use_kv_slab_resources(enc, i, /*write=*/true);
                    bind_buffers(enc, {states_[i].buf_slab_table, buf_kv_page_table_, {stage, k_off}, {stage, v_off}});
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? ks_off : 0u) atIndex:4];
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? vs_off : 0u) atIndex:5];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), hdr.pos, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    koff += 2 * kv_active + 2 * sb_active;
                }
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            load_cb_error = true;
        }
    }
    if (load_cb_error) {
        reset();
        return false;
    }

    out_tokens.resize(hdr.pos);
    std::memcpy(out_tokens.data(), base + sizeof(PrefixCacheHeader), tok_bytes);
    out_image_hashes.resize(img_count);
    if (img_count > 0) {
        std::memcpy(out_image_hashes.data(), base + img_off, img_count * sizeof(uint64_t));
    }

    active_image_hashes_ = out_image_hashes;
    active_img_sig_ = out_image_hashes.empty() ? 0ull : RadixKvPool::hash_image_hashes(out_image_hashes);
    max_spec_tokens_ = 0;
    kv_pool_.commit_tokens(active_kv_pages_, 0, out_tokens.data(), static_cast<int>(hdr.pos), loaded_rope_delta, active_img_sig_);
    sync_page_table_gpu();

    pos_ = static_cast<int>(hdr.pos);
    rope_delta_ = loaded_rope_delta;
    gdn_sr_step_ = 0u;
    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = 0;
    cur_mrope_buf_ = nil;
    cur_vis_count_ = 0;
    mtp_pos_ = (has_mtp_payload && mtp_loaded_) ? static_cast<int>(saved_mtp_pos) : 0;
    mtp_seeded_ = false;
    df_kv_len_ = (has_df_payload && dflash_loaded_) ? static_cast<int>(saved_mtp_pos) : 0;
    if (has_df_payload && dflash_loaded_) {
        const int min_valid = std::max(0, df_kv_len_ - dflash_->config().sliding_window);
        df_ring_valid_from_ = is_v3
            ? std::clamp(static_cast<int>(loaded_v3.df_ring_valid_from), min_valid, static_cast<int>(hdr.pos))
            : min_valid;
    } else {
        df_ring_valid_from_ = static_cast<int>(hdr.pos);
    }
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    ++df_ring_epoch_;
    df_ring_max_written_ = df_kv_len_;
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_ema_acc_ = 0.25f;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    df_zero_streak_ = 0;
    df_throttle_skip_ = 0;
    prefill_cancelled_ = false;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    df_dyn_horizon_.reset_cal();
    last_bonus_entropy_ = -1.0f;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_from_sess_ = true;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    wide_miss_cooldown_ = 0;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;
    rec_slot_ = 0;
    rec_slot_used_wy_[0] = false;
    rec_slot_used_wy_[1] = false;
    cur_tree_ = TreeParams{};
    last_t7_m_ = 0;
    last_t7_tree_ = false;
    last_m8_chosen_ = 0;
    last_m8_pad0_ = 1u;
    token_history_.clear();
    compactor_.reset_seen();
    suffix_cache_.begin_turn();
    reset_draft_row_map();
    token_history_.reserve(out_tokens.size() + 256);
    push_history_tokens_batch(out_tokens.data(), out_tokens.size(), /*deduplicate_suffix=*/true);
    turn_boundary_pending_ = true;
    draft_miss_mask_ = 0u;
    // Size the draft vocabulary from the restored tokens, as forward() does for a prompt.
    draft_vocab_size_ = std::min<uint32_t>(dflash_loaded_ ? 98304u : FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
    if (out_tokens.size() >= 16) {
        int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
        for (int tk : out_tokens) {
            if (tk < 0 || static_cast<uint32_t>(tk) >= special_tok_lo_) continue;
            ++n_reg;
            if (tk >= static_cast<int>(FAST_DRAFT_VOCAB)) ++n_gt32;
            if (tk >= static_cast<int>(MED_DRAFT_VOCAB))  ++n_gt64;
            if (tk >= static_cast<int>(HI_DRAFT_VOCAB))   ++n_gt152;
        }
        if (n_reg >= 16) {
            if (n_gt152 * 10 > n_reg) draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
            else if (n_gt64 * 10 > n_reg && draft_vocab_size_ < HI_DRAFT_VOCAB) draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            else if (n_gt32 * 10 > n_reg && draft_vocab_size_ < MED_DRAFT_VOCAB) draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        }
    }
    if (draft_vocab_size_ > draft_vbase_ && draft_vocab_size_ < static_cast<uint32_t>(vocab_size_)) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    return true;
}

} // namespace mi
