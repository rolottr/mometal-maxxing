#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gdn_exec.hpp"
#include "../core/metal_bind.hpp"
#include "mometal_fc.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace mi::blocks {

namespace {

struct GdnPrepRtHost {
    uint32_t M, Hk, Dk, Hv, C;
    float eps;
};

struct GdnConvRtHost {
    uint32_t M, C;
};

struct GdnRecRtHost {
    uint32_t M, Hk, Hv, Dk, Dv, C;
};

struct GdnNormRtHost {
    uint32_t M, Hv, Dv;
    float eps;
};

struct GdnWyRtHost {
    uint32_t M, Hk, Hv, Dk, Dv, nc, sr_salt, flags;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

} // namespace

void GdnExec::init(id dev_id, const GdnExecConfig& cfg) {
    cfg_ = cfg;
    pso_prework_f16_ = nil;
    pso_prework_f32_ = nil;
    pso_conv_upd_ = nil;
    pso_rec_f16_ = nil;
    pso_rec_f32_ = nil;
    pso_norm_f16_ = nil;
    pso_norm_f32_ = nil;
    pso_wy_factor_ = nil;
    pso_wy_rec_ = nil;
    pso_tree_wy_commit_ = nil;
    pso_tree_prework_m32_ = nil;
    pso_tree_wy_factor_m32_ = nil;
    pso_tree_wy_verify_m32_ = nil;

    if (cfg.Hv == 0u) return;
    if (!(cfg.Hk > 0u && cfg.Hv > 0u && (cfg.Hv % cfg.Hk) == 0u &&
          cfg.Dk == 128u && cfg.Dv > 0u && cfg.Dv <= 128u && (cfg.Dv % 32u) == 0u)) {
        throw std::runtime_error("GdnExec: GDN shape unsupported by offline tfc_gdn_m30.metallib");
    }

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)dev_id;
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_gdn_m30.metallib");
        if (lib == nil) {
            throw std::runtime_error("GdnExec: embedded tfc_gdn_m30.metallib unavailable");
        }
        const std::vector<std::pair<uint32_t, uint32_t>> gdn_u32 = {
            {mi::fc::FC_GDN_HK, cfg.Hk}, {mi::fc::FC_GDN_HV, cfg.Hv}, {mi::fc::FC_HEAD_DIM, cfg.Dv}
        };
        const std::vector<std::pair<uint32_t, uint32_t>> norm_u32 = {
            {mi::fc::FC_GDN_HV, cfg.Hv}, {mi::fc::FC_HEAD_DIM, cfg.Dv}
        };
        const std::vector<std::pair<uint32_t, bool>> norm_bool = {
            {mi::fc::FC_GATE_SIGMOID, cfg.gate_sigmoid}
        };

        auto make = [&](const char* fn,
                        const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                        const std::vector<std::pair<uint32_t, bool>>& bs,
                        uint32_t imm, bool mult32) -> id {
            return MetalContext::pipeline_fc_cached(
                dev, cfg.cache_tag, lib, fn, u32s, bs,
                PipelineHints::immutable_buffers(imm, mult32));
        };

        pso_conv_upd_ = make("tfc_gdn_conv_update", gdn_u32, {}, 0x0u, false);

        if (cfg.need_f16_path) {
            pso_prework_f16_ = make("tfc_gdn_prework_prefill_f16", gdn_u32, {}, 0x2u, true);
            pso_rec_f16_     = make("tfc_gdn_recurrence_f16_bf16", gdn_u32, {}, 0x0u, true);
            pso_norm_f16_    = make("tfc_gdn_gated_norm_f16", norm_u32, norm_bool, 0x4u, true);
        }
        if (cfg.need_f32_path) {
            pso_prework_f32_ = make("tfc_gdn_prework_prefill_f32", gdn_u32, {}, 0x2u, true);
            pso_rec_f32_     = make(cfg.state_f32 ? "tfc_gdn_recurrence_f32_f32" : "tfc_gdn_recurrence_f32_bf16",
                                    gdn_u32, {}, 0x0u, true);
            pso_norm_f32_    = make("tfc_gdn_gated_norm_f32", norm_u32, norm_bool, 0x4u, true);
        }
        if (cfg.need_wy) {
            const bool wy_f16 = (!cfg.state_f32 && cfg.need_f16_path);
            pso_wy_factor_ = make(wy_f16 ? "tfc_gdn_wy_factor_f16" : "tfc_gdn_wy_factor_f32",
                                  gdn_u32, {}, 0x0u, true);
            pso_wy_rec_    = make(wy_f16 ? "tfc_gdn_wy_recurrence_f16_bf16" : "tfc_gdn_wy_recurrence_f32_f32",
                                  gdn_u32, {}, 0x0u, true);
            if (cfg.need_tree_commit) {
                pso_tree_wy_commit_ = make("tfc_gdn_tree_wy_commit", gdn_u32, {}, 0x0u, true);
            }
        }
        if (cfg.need_tree_m32 && cfg.state_f32 && cfg.Dv == 128u) {
            pso_tree_prework_m32_      = make("tfc_gdn_tree_prework_m32", gdn_u32, {}, 0xC2u, true);
            pso_tree_wy_verify_m8_f32_ = make("tfc_gdn_tree_wy_verify_m8_f32", gdn_u32, {}, 0x0u, true);
            pso_tree_wy_factor_m16_    = make("tfc_gdn_tree_wy_factor_m16", gdn_u32, {}, 0x0u, true);
            pso_tree_wy_verify_m16_    = make("tfc_gdn_tree_wy_verify_m16", gdn_u32, {}, 0x0u, true);
            pso_tree_wy_factor_m32_    = make("tfc_gdn_tree_wy_factor_m32", gdn_u32, {}, 0x0u, true);
            pso_tree_wy_verify_m32_    = make("tfc_gdn_tree_wy_verify_m32", gdn_u32, {}, 0x0u, true);
        }
    }
}

void GdnExec::encode_prework(id enc_id, id qkv, const TensorView& conv_w, id conv_state,
                             id qkvc, id q, id k, id a, id b,
                             const TensorView& A_log, const TensorView& dt_bias,
                             id g, id beta, uint32_t M, float eps_qknorm,
                             bool use_f16) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnPrepRtHost pp{M, cfg_.Hk, cfg_.Dk, cfg_.Hv, conv_dim(), eps_qknorm};
    id pso = use_f16 ? pso_prework_f16_ : pso_prework_f32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {qkv, conv_w, conv_state});
    bind_buffers(enc, {qkvc, q, k, a, b, A_log, dt_bias, g, beta}, 4);
    [enc setBytes:&pp length:sizeof(pp) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(2u * cfg_.Hk + cfg_.Hv, ceil_div(M, 8u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_conv_update(id enc_id, id qkv, id conv_state, uint32_t M) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t C = conv_dim();
    const GdnConvRtHost cp{M, C};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_upd_];
    bind_buffers(enc, {qkv, conv_state});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GdnExec::encode_recurrence(id enc_id, id q, id k, id qkvc, id g, id beta,
                                id ssm_in, id ssm_out, id y_buf, size_t y_off,
                                uint32_t M, bool use_f16) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnRecRtHost rp{M, cfg_.Hk, cfg_.Hv, cfg_.Dk, cfg_.Dv, conv_dim()};
    id pso = use_f16 ? pso_rec_f16_ : pso_rec_f32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {q, k, qkvc, g, beta, ssm_in, {y_buf, y_off}});
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)ssm_out offset:0 atIndex:8];
    [enc dispatchThreads:MTLSizeMake(32, cfg_.Dv / 4u, cfg_.Hv)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void GdnExec::encode_wy_factor(id enc_id, id q, id k, id v_buf, size_t v_off,
                               id g, id beta, id w_buf, size_t w_off,
                               id u_buf, size_t u_off, id m_buf, size_t m_off,
                               id decay_buf, size_t decay_off,
                               uint32_t M, uint32_t sr_salt, uint32_t flags) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t nc = ceil_div(M, 64u);
    const GdnWyRtHost wp{M, cfg_.Hk, cfg_.Hv, cfg_.Dk, cfg_.Dv, nc, sr_salt, flags};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_wy_factor_];
    bind_buffers(enc, {q, k, {v_buf, v_off}, g, beta,
                       {w_buf, w_off}, {u_buf, u_off}, {m_buf, m_off}, {decay_buf, decay_off}});
    [enc setBytes:&wp length:sizeof(wp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(cfg_.Hv, nc, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_wy_recurrence(id enc_id, id q, id k,
                                   id w_buf, size_t w_off, id u_buf, size_t u_off,
                                   id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                                   id ssm_in, id y_buf, size_t y_off, id ssm_out,
                                   uint32_t M, uint32_t sr_salt, uint32_t flags) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t nc = ceil_div(M, 64u);
    const GdnWyRtHost wp{M, cfg_.Hk, cfg_.Hv, cfg_.Dk, cfg_.Dv, nc, sr_salt, flags};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_wy_rec_];
    bind_buffers(enc, {q, k, {w_buf, w_off}, {u_buf, u_off}, {m_buf, m_off},
                       {decay_buf, decay_off}, ssm_in, {y_buf, y_off}, ssm_out});
    [enc setBytes:&wp length:sizeof(wp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg_.Dv, 32u), cfg_.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_gated_norm(id enc_id, id y_buf, size_t y_off, id z_buf,
                                const TensorView& norm_w, id out_f16,
                                uint32_t M, float eps, bool use_f16) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnNormRtHost np{M, cfg_.Hv, cfg_.Dv, eps};
    id pso = use_f16 ? pso_norm_f16_ : pso_norm_f32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {{y_buf, y_off}, z_buf, norm_w, out_f16});
    [enc setBytes:&np length:sizeof(np) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(cfg_.Hv, M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void GdnExec::encode_tree_prework_m32(id enc_id, id qkv_in, const TensorView& conv_w, id conv_state_in, id conv_state_out,
                                      id a_in, id b_in, const TensorView& A_log, const TensorView& dt_bias,
                                      id qkv_prev, id tape_out, id q_out, const GdnTreeM32RtHost& rt) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t m_grid = ceil_div(std::max(1u, rt.M), 4u);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_tree_prework_m32_];
    bind_buffers(enc, {qkv_in, conv_w, conv_state_in, conv_state_out, a_in, b_in, A_log, dt_bias,
                       qkv_prev, tape_out, q_out});
    [enc setBytes:&rt length:sizeof(rt) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(cfg_.Hv, m_grid, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void GdnExec::encode_tree_wy_verify_m8_f32(id enc_id, id q_in, id tape_in, id state_in, id y_out, id state_out,
                                           id tape_prev, const GdnTreeM32RtHost& rt) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_tree_wy_verify_m8_f32_];
    bind_buffers(enc, {q_in, tape_in, state_in, y_out, state_out, tape_prev});
    [enc setBytes:&rt length:sizeof(rt) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg_.Dv, 32u), cfg_.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_tree_wy_factor_m32(id enc_id, id q_in, id tape_in, id w_buf, size_t w_off, id u_buf, size_t u_off,
                                        id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                                        const GdnTreeM32RtHost& rt) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = (rt.M <= 16u) ? pso_tree_wy_factor_m16_ : pso_tree_wy_factor_m32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {q_in, tape_in, {w_buf, w_off}, {u_buf, u_off}, {m_buf, m_off}, {decay_buf, decay_off}});
    [enc setBytes:&rt length:sizeof(rt) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(cfg_.Hv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_tree_wy_verify_m32(id enc_id, id q_in, id w_buf, size_t w_off, id u_buf, size_t u_off,
                                        id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                                        id state_in, id y_out, id state_out, id tape_prev,
                                        const GdnTreeM32RtHost& rt) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = (rt.M <= 16u) ? pso_tree_wy_verify_m16_ : pso_tree_wy_verify_m32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {q_in, {w_buf, w_off}, {u_buf, u_off}, {m_buf, m_off}, {decay_buf, decay_off},
                       state_in, y_out, state_out, tape_prev});
    [enc setBytes:&rt length:sizeof(rt) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg_.Dv, 32u), cfg_.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

} // namespace mi::blocks
