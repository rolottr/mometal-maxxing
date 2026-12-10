#import <Metal/Metal.h>

#include "logit_compact.hpp"
#include "metal_bind.hpp"
#include "mometal_fc.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace mi::spec {

namespace {

inline PenaltyCompactParams make_compact_params(uint32_t V, uint32_t max_cands, uint32_t seen_words,
                                                const Sampler* sampler) {
    PenaltyCompactParams p{};
    p.V = V;
    p.max_cands = max_cands;
    p.seen_words = seen_words;
    if (sampler != nullptr) {
        const SamplerConfig& sc = sampler->config();
        p.repeat_penalty = (std::isfinite(sc.repeat_penalty) && sc.repeat_penalty > 0.0f) ? sc.repeat_penalty : 1.0f;
        p.presence_penalty = std::isfinite(sc.presence_penalty) ? sc.presence_penalty : 0.0f;
        const float t = std::max(sc.temperature, 0.01f);
        p.inv_temp = 1.0f / t;
        // v2_logit_compact_scan already applies presence_penalty to eff_v and subtracts |pp| from rm
        // (cut = (rm - |pp|) - p.margin). For repeat_penalty == 1.0, eff_0[i] >= eff_j[i] - max(0, -pp)
        // and max_t eff_j[t] >= rm - max(0, pp), so eff_j[i] >= M_j - 18.5*T implies
        // eff_0[i] >= rm - |pp| - 18.5*T for all S_j >= S_0. Avoiding Sampler::compact_margin()'s extra
        // 2*|pp| + 2.0 cushion (needed only for raw-logit pre-filtering) keeps compaction 100% lossless
        // while eliminating false candidate-buffer overflows under presence_penalty.
        p.margin = (p.repeat_penalty == 1.0f) ? (18.5f * t + 0.05f) : sampler->compact_margin();
    } else {
        p.margin = 0.0f;
        p.repeat_penalty = 1.0f;
        p.presence_penalty = 0.0f;
        p.inv_temp = 1.0f;
    }
    return p;
}

} // namespace

void LogitCompactor::init(MetalContext& ctx, uint32_t vocab_size, uint32_t max_rows, uint32_t max_cands) {
    if (vocab_size == 0u) {
        throw std::invalid_argument("LogitCompactor::init: vocab_size must be > 0");
    }
    vocab_size_ = vocab_size;
    max_rows_   = std::max<uint32_t>(max_rows, 1u);
    max_cands_  = std::max<uint32_t>(max_cands, 1u);
    seen_words_ = static_cast<uint32_t>(std::max<size_t>(SeenBitsetMirror::word_count_for(vocab_size_), 1u));

    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(ctx.device(), "common_m30.metallib");
        if (lib == nil) {
            throw std::runtime_error("LogitCompactor: failed to load embedded common_m30.metallib");
        }
        const std::vector<std::pair<uint32_t, uint32_t>> no_u32;
        pso_max2_fast_ = MetalContext::pipeline_fc_cached(
            ctx.device(), "common_m30", lib, "logit_max_stage2", no_u32, {{fc::FC_HAS_PENALTIES, false}});
        pso_max2_pen_ = MetalContext::pipeline_fc_cached(
            ctx.device(), "common_m30", lib, "logit_max_stage2", no_u32, {{fc::FC_HAS_PENALTIES, true}});
        pso_prep_fast_ = MetalContext::pipeline_fc_cached(
            ctx.device(), "common_m30", lib, "v2_logit_compact_prep_argmax", no_u32, {{fc::FC_HAS_PENALTIES, false}});
        pso_prep_pen_ = MetalContext::pipeline_fc_cached(
            ctx.device(), "common_m30", lib, "v2_logit_compact_prep_argmax", no_u32, {{fc::FC_HAS_PENALTIES, true}});
        pso_scan_fast_ = MetalContext::pipeline_fc_cached(
            ctx.device(), "common_m30", lib, "v2_logit_compact_scan", no_u32, {{fc::FC_HAS_PENALTIES, false}});
        pso_scan_pen_ = MetalContext::pipeline_fc_cached(
            ctx.device(), "common_m30", lib, "v2_logit_compact_scan", no_u32, {{fc::FC_HAS_PENALTIES, true}});
    }

    const size_t seen_bytes = static_cast<size_t>(seen_words_) * sizeof(uint32_t);
    buf_seen_bitset_ = ctx.alloc_shared(seen_bytes);
    std::memset([(id<MTLBuffer>)buf_seen_bitset_ contents], 0, seen_bytes);

    buf_row_max_ = ctx.alloc_private(static_cast<size_t>(max_rows_) * sizeof(float));
    buf_cands_   = ctx.alloc_shared(static_cast<size_t>(max_rows_) * static_cast<size_t>(max_cands_) * sizeof(LogitCand));
    buf_cnt_     = ctx.alloc_shared(static_cast<size_t>(max_rows_) * sizeof(uint32_t));
    buf_z_lo_    = ctx.alloc_private(static_cast<size_t>(max_rows_) * sizeof(uint32_t));
    buf_z_hi_    = ctx.alloc_private(static_cast<size_t>(max_rows_) * sizeof(uint32_t));
    ready_ = (pso_scan_fast_ != nil && pso_scan_pen_ != nil);
}

void LogitCompactor::sync_seen(const Sampler* sampler) {
    if (!ready_ || sampler == nullptr || buf_seen_bitset_ == nil) return;
    auto* words = static_cast<uint32_t*>([(id<MTLBuffer>)buf_seen_bitset_ contents]);
    seen_mirror_.sync(sampler, words, vocab_size_);
}

void LogitCompactor::reset_seen() noexcept {
    if (buf_seen_bitset_ == nil) return;
    auto* words = static_cast<uint32_t*>([(id<MTLBuffer>)buf_seen_bitset_ contents]);
    seen_mirror_.reset(words, vocab_size_);
}

std::vector<id> LogitCompactor::buffers() const {
    std::vector<id> out;
    for (id b : {buf_seen_bitset_, buf_row_max_, buf_cands_, buf_cnt_, buf_z_lo_, buf_z_hi_}) {
        if (b != nil) out.push_back(b);
    }
    return out;
}

const uint32_t* LogitCompactor::seen_bitset_words() const noexcept {
    return (buf_seen_bitset_ != nil)
        ? static_cast<const uint32_t*>([(id<MTLBuffer>)buf_seen_bitset_ contents])
        : nullptr;
}

const LogitCand* LogitCompactor::cands_host() const noexcept {
    return (buf_cands_ != nil)
        ? static_cast<const LogitCand*>([(id<MTLBuffer>)buf_cands_ contents])
        : nullptr;
}

const uint32_t* LogitCompactor::counts_host() const noexcept {
    return (buf_cnt_ != nil)
        ? static_cast<const uint32_t*>([(id<MTLBuffer>)buf_cnt_ contents])
        : nullptr;
}

void LogitCompactor::encode_from_argmax(id enc_id, id logits_buf, id argmax_ids_buf,
                                        uint32_t M, const Sampler* sampler, uint32_t row_offset) {
    if (!ready_ || M == 0u || sampler == nullptr) return;
    const bool has_pen = sampler->has_penalties();
    if (has_pen) sync_seen(sampler);

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t vm[2] = {vocab_size_, M};
    const size_t r_f_off = static_cast<size_t>(row_offset) * sizeof(float);
    const size_t r_u_off = static_cast<size_t>(row_offset) * sizeof(uint32_t);
    const size_t r_c_off = static_cast<size_t>(row_offset) * static_cast<size_t>(max_cands_) * sizeof(LogitCand);

    [enc setComputePipelineState:(id<MTLComputePipelineState>)(has_pen ? pso_prep_pen_ : pso_prep_fast_)];
    bind_buffers(enc, {logits_buf, argmax_ids_buf, {buf_row_max_, r_f_off}, {buf_cnt_, r_u_off}});
    [enc setBytes:vm length:sizeof(vm) atIndex:4];
    if (has_pen) {
        [enc setBuffer:(id<MTLBuffer>)buf_z_lo_ offset:r_u_off atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_z_hi_ offset:r_u_off atIndex:6];
    }
    [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(M, 32u), 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const PenaltyCompactParams p = make_compact_params(vocab_size_, max_cands_, seen_words_, sampler);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(has_pen ? pso_scan_pen_ : pso_scan_fast_)];
    bind_buffers(enc, {logits_buf, {buf_row_max_, r_f_off}, {buf_cands_, r_c_off}, {buf_cnt_, r_u_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    if (has_pen) {
        [enc setBuffer:(id<MTLBuffer>)buf_seen_bitset_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_z_lo_ offset:r_u_off atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_z_hi_ offset:r_u_off atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(128u, M, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
}

void LogitCompactor::encode_from_argmax_raw(id enc_id, id logits_buf, id argmax_ids_buf,
                                            uint32_t M, float raw_margin, uint32_t row_offset) {
    if (!ready_ || M == 0u || !(raw_margin > 0.0f) || !std::isfinite(raw_margin)) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t vm[2] = {vocab_size_, M};
    const size_t lg_off  = static_cast<size_t>(row_offset) * static_cast<size_t>(vocab_size_) * sizeof(float);
    const size_t am_off  = static_cast<size_t>(row_offset) * sizeof(uint32_t);
    const size_t r_f_off = static_cast<size_t>(row_offset) * sizeof(float);
    const size_t r_u_off = static_cast<size_t>(row_offset) * sizeof(uint32_t);
    const size_t r_c_off = static_cast<size_t>(row_offset) * static_cast<size_t>(max_cands_) * sizeof(LogitCand);

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_prep_fast_];
    bind_buffers(enc, {{logits_buf, lg_off}, {argmax_ids_buf, am_off}, {buf_row_max_, r_f_off}, {buf_cnt_, r_u_off}});
    [enc setBytes:vm length:sizeof(vm) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(M, 32u), 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    PenaltyCompactParams p{};
    p.V = vocab_size_;
    p.max_cands = max_cands_;
    p.seen_words = seen_words_;
    p.margin = raw_margin;
    p.repeat_penalty = 1.0f;
    p.presence_penalty = 0.0f;
    p.inv_temp = 1.0f;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scan_fast_];
    bind_buffers(enc, {{logits_buf, lg_off}, {buf_row_max_, r_f_off}, {buf_cands_, r_c_off}, {buf_cnt_, r_u_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(128u, M, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
}

void LogitCompactor::encode_from_parts(id enc_id, id logits_buf, id argmax_parts_buf, uint32_t n_parts,
                                       uint32_t M, const Sampler* sampler, uint32_t row_offset) {
    encode_from_parts_into(enc_id, logits_buf, argmax_parts_buf, n_parts,
                           buf_row_max_, buf_cands_, buf_cnt_, M, sampler, row_offset);
}

void LogitCompactor::encode_from_parts_into(id enc_id, id logits_buf, id argmax_parts_buf, uint32_t n_parts,
                                            id row_max_buf, id cands_buf, id cnt_buf,
                                            uint32_t M, const Sampler* sampler, uint32_t row_offset) {
    if (!ready_ || M == 0u || sampler == nullptr) return;
    const bool has_pen = sampler->has_penalties();
    if (has_pen) sync_seen(sampler);

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const size_t r_f_off = static_cast<size_t>(row_offset) * sizeof(float);
    const size_t r_u_off = static_cast<size_t>(row_offset) * sizeof(uint32_t);
    const size_t r_c_off = static_cast<size_t>(row_offset) * static_cast<size_t>(max_cands_) * sizeof(LogitCand);
    const uint32_t z_off_rows = (row_offset + M <= max_rows_) ? row_offset : 0u;
    const size_t z_off = static_cast<size_t>(z_off_rows) * sizeof(uint32_t);

    const PenaltyCompactParams p = make_compact_params(vocab_size_, max_cands_, seen_words_, sampler);
    const VerifyCompactParams vcp{vocab_size_, n_parts, max_cands_, p.margin, p.repeat_penalty};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(has_pen ? pso_max2_pen_ : pso_max2_fast_)];
    bind_buffers(enc, {argmax_parts_buf, {row_max_buf, r_f_off}, {cnt_buf, r_u_off}});
    [enc setBytes:&vcp length:sizeof(vcp) atIndex:3];
    if (has_pen) {
        [enc setBuffer:(id<MTLBuffer>)buf_z_lo_ offset:z_off atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_z_hi_ offset:z_off atIndex:5];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1u, M, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)(has_pen ? pso_scan_pen_ : pso_scan_fast_)];
    bind_buffers(enc, {logits_buf, {row_max_buf, r_f_off}, {cands_buf, r_c_off}, {cnt_buf, r_u_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    if (has_pen) {
        [enc setBuffer:(id<MTLBuffer>)buf_seen_bitset_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_z_lo_ offset:z_off atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_z_hi_ offset:z_off atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(128u, M, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
}

} // namespace mi::spec
