// Shared GatedDeltaNet (GDN) execution block backed by offline tfc_gdn_m30.metallib.
// Unifies prework, conv update, tokenwise recurrence, chunkwise WY recurrence, gated norm,
// and tree-WY commit across Qwen3.8 (BF16 state / SiLU gate) and Qwen4 (FP32 state / sigmoid gate).
#pragma once

#include "../core/metal_ctx.hpp"
#include "../core/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace mi::blocks {

struct GdnExecConfig {
    uint32_t Hk = 0;
    uint32_t Hv = 0;
    uint32_t Dk = 128;
    uint32_t Dv = 128;
    bool gate_sigmoid = false;
    bool state_f32 = false;      // false = BF16 state (Qwen3.8), true = FP32 state (Qwen4)
    bool need_f16_path = false;  // true = build f16 activation prework/rec/norm/wy PSOs
    bool need_f32_path = true;   // true = build f32 activation prework/rec/norm PSOs
    bool need_wy = true;
    bool need_tree_commit = false;
    bool need_tree_m32 = false;  // true = load FP32-state Tree-WY M<=32 kernels (Qwen4)
    std::string cache_tag = "tfc_gdn";
};

struct GdnTreeM32RtHost {
    float eps_qk = 0.0f;
    float eps_norm = 0.0f;
    uint32_t Dk = 128u;
    uint32_t Dv = 128u;
    uint32_t M = 0u;
    uint32_t flush_keep = 0u;
    uint32_t flags = 0u;
    uint32_t _pad = 0u;
    int32_t  parent[32] = {};
    uint32_t anc_mask[32] = {};
    uint32_t prev_path[32] = {};
};

class GdnExec {
public:
    GdnExec() = default;
    ~GdnExec() = default;

    void init(id dev, const GdnExecConfig& cfg);
    bool initialized() const noexcept { return cfg_.Hv > 0u; }
    const GdnExecConfig& config() const noexcept { return cfg_; }
    uint32_t conv_dim() const noexcept { return 2u * cfg_.Hk * cfg_.Dk + cfg_.Hv * cfg_.Dv; }

    // Shared encoders (work identically for both Qwen3.8 and Qwen4).
    void encode_prework(id enc, id qkv, const TensorView& conv_w, id conv_state,
                        id qkvc, id q, id k, id a, id b,
                        const TensorView& A_log, const TensorView& dt_bias,
                        id g, id beta, uint32_t M, float eps_qknorm,
                        bool use_f16 = false) const;

    void encode_conv_update(id enc, id qkv, id conv_state, uint32_t M) const;

    void encode_recurrence(id enc, id q, id k, id qkvc, id g, id beta,
                           id ssm_in, id ssm_out, id y_buf, size_t y_off,
                           uint32_t M, bool use_f16 = false) const;

    void encode_wy_factor(id enc, id q, id k, id v_buf, size_t v_off,
                          id g, id beta, id w_buf, size_t w_off,
                          id u_buf, size_t u_off, id m_buf, size_t m_off,
                          id decay_buf, size_t decay_off,
                          uint32_t M, uint32_t sr_salt = 0u, uint32_t flags = 0u) const;

    void encode_wy_recurrence(id enc, id q, id k,
                              id w_buf, size_t w_off, id u_buf, size_t u_off,
                              id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                              id ssm_in, id y_buf, size_t y_off, id ssm_out,
                              uint32_t M, uint32_t sr_salt = 0u, uint32_t flags = 0u) const;

    void encode_gated_norm(id enc, id y_buf, size_t y_off, id z_buf,
                           const TensorView& norm_w, id out_f16,
                           uint32_t M, float eps, bool use_f16 = false) const;

    // Tree-WY M<=32 encoders (FP32 state, Qwen4): M<=8 single-dispatch fused, M<=16 BM=16, M<=32 BM=32.
    void encode_tree_prework_m32(id enc, id qkv_in, const TensorView& conv_w, id conv_state_in, id conv_state_out,
                                 id a_in, id b_in, const TensorView& A_log, const TensorView& dt_bias,
                                 id qkv_prev, id tape_out, id q_out, const GdnTreeM32RtHost& rt) const;
    void encode_tree_wy_verify_m8_f32(id enc, id q_in, id tape_in, id state_in, id y_out, id state_out,
                                      id tape_prev, const GdnTreeM32RtHost& rt) const;
    void encode_tree_wy_factor_m32(id enc, id q_in, id tape_in, id w_buf, size_t w_off, id u_buf, size_t u_off,
                                   id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                                   const GdnTreeM32RtHost& rt) const;
    void encode_tree_wy_verify_m32(id enc, id q_in, id w_buf, size_t w_off, id u_buf, size_t u_off,
                                   id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                                   id state_in, id y_out, id state_out, id tape_prev,
                                   const GdnTreeM32RtHost& rt) const;
    bool has_tree_m32() const noexcept {
        return pso_tree_prework_m32_ != nil && pso_tree_wy_verify_m8_f32_ != nil &&
               pso_tree_wy_factor_m16_ != nil && pso_tree_wy_verify_m16_ != nil &&
               pso_tree_wy_factor_m32_ != nil && pso_tree_wy_verify_m32_ != nil;
    }

    // Direct PSO accessors for specialized callers (e.g. Tree-WY commit or custom scratch paths).
    id pso_prework_f16() const noexcept { return pso_prework_f16_; }
    id pso_prework_f32() const noexcept { return pso_prework_f32_; }
    id pso_conv_upd() const noexcept { return pso_conv_upd_; }
    id pso_rec_f16() const noexcept { return pso_rec_f16_; }
    id pso_rec_f32() const noexcept { return pso_rec_f32_; }
    id pso_norm_f16() const noexcept { return pso_norm_f16_; }
    id pso_norm_f32() const noexcept { return pso_norm_f32_; }
    id pso_wy_factor() const noexcept { return pso_wy_factor_; }
    id pso_wy_rec() const noexcept { return pso_wy_rec_; }
    id pso_tree_wy_commit() const noexcept { return pso_tree_wy_commit_; }

private:
    GdnExecConfig cfg_{};
    id pso_prework_f16_    = nil;
    id pso_prework_f32_    = nil;
    id pso_conv_upd_       = nil;
    id pso_rec_f16_        = nil;
    id pso_rec_f32_        = nil;
    id pso_norm_f16_       = nil;
    id pso_norm_f32_       = nil;
    id pso_wy_factor_      = nil;
    id pso_wy_rec_         = nil;
    id pso_tree_wy_commit_ = nil;
    id pso_tree_prework_m32_     = nil;
    id pso_tree_wy_verify_m8_f32_= nil;
    id pso_tree_wy_factor_m16_   = nil;
    id pso_tree_wy_verify_m16_   = nil;
    id pso_tree_wy_factor_m32_   = nil;
    id pso_tree_wy_verify_m32_   = nil;
};

} // namespace mi::blocks
