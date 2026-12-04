// Qwen4-35B-A3B (qwen4_moe): 40 layers, every 4th full attention (3, 7, ..., 39) and the rest Gated DeltaNet, each followed
// by a sparse MoE block; a 4-stream hyper-connection residual (HyperConn), and an n-gram per-layer embedding at the
// layers in ple_layer_ids. The MoE, hyper-connection and PLE parts are behind src/qwen4_parts.hpp; this file holds the
// recurrent and attention branches, the Q4 linear layers, the LM head and the model.
//
// The spec is mlx-lm's qwen4_exp (layers.py, model.py). This version has no QSA indexer: the indexer only changes
// attention once the context exceeds indexer_budget (2048 tokens), so the model refuses any forward past 2048 tokens.
#pragma once

#include "metal_ctx.hpp"
#include "model.hpp"
#include "qwen4_parts.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4m {

// Shapes of the recurrent and attention branches (config.json text_config).
struct BranchDims {
    uint32_t D = 2048;                                     // hidden_size
    uint32_t Hk = 16, Hv = 32, Dk = 128, Dv = 128;         // linear_num_{key,value}_heads, linear_{key,value}_head_dim
    uint32_t conv_kernel = 4;                              // linear_conv_kernel_dim
    uint32_t Hq = 16, Hkv = 2, Dh = 256, rotary_dim = 64;  // attention heads, head_dim, head_dim * partial_rotary_factor
    float rope_theta = 1e7f;
    float eps = 1e-6f;                                     // rms_norm_eps
    bool gate_sigmoid = true;                              // output_gate_type of RMSNormGated: sigmoid, else silu
    uint32_t max_rows = 512;                               // the largest M of any encode call
    uint32_t kv_capacity = 2048;                           // tokens per KV cache
    uint32_t C() const { return 2 * Hk * Dk + Hv * Dv; }   // channels of in_proj_qkv and the conv
};

// GatedDeltaNet weights ("model.layers.<i>.linear_attn").
struct GdnWeights {
    Q4W qkv, z, a, b, out;        // in_proj_qkv [C, D], in_proj_z [Hv Dv, D], in_proj_a / in_proj_b [Hv, D], out_proj [D, Hv Dv]
    mi::TensorView conv_w;        // conv1d.weight bf16 [C, K, 1]
    mi::TensorView A_log, dt_bias;// bf16 [Hv]
    mi::TensorView norm;          // norm.weight bf16 [Dv] (RMSNormGated: used as stored)
};
GdnWeights load_gdn(const mi::SafetensorsStore& st, const std::string& prefix);

// Attention weights ("model.layers.<i>.self_attn"); the QSA indexer weights are not read.
struct AttnWeights {
    Q4W q, k, v, o;               // q_proj [2 Hq Dh, D] (per head: q then gate), k_proj / v_proj [Hkv Dh, D], o_proj [D, Hq Dh]
    mi::TensorView q_norm, k_norm;// bf16 [Dh], folded (1 + w)
};
AttnWeights load_attn(const mi::SafetensorsStore& st, const std::string& prefix);

// State of one recurrent layer: conv taps float32 [K - 1, C] (oldest first) and the delta-rule state float32 [Hv, Dv, Dk].
struct GdnState {
    id conv = nil;
    id ssm = nil;
};
// KV cache of one attention layer: half [kv_capacity, Hkv, Dh] each; K after k_norm and RoPE.
struct KvCache {
    id k = nil;
    id v = nil;
};

// Kernels and scratch of the recurrent and attention branches, the Q4 linear layers and the LM head, generated from the
// kgen templates for the model's shapes. encode_* record into a compute encoder the caller owns (serial or concurrent):
// they put a buffer barrier between their own dispatches but not before the first or after the last one.
class Branches {
public:
    Branches();
    ~Branches();
    Branches(const Branches&) = delete;
    Branches& operator=(const Branches&) = delete;

    // Generates and compiles the kernels: a Q4 linear set for the (out, in, 16-byte alignment) of each weight in `linears`
    // (in % 64 == 0 and out % 64 == 0; smaller out uses the a/b projection kernels), the recurrent and attention
    // branches, and the LM head argmax for `head` (nullptr: none). gpu_cores and bw_gbs tune the KV split count.
    void init(id<MTLDevice> dev, const BranchDims& d, const std::vector<const Q4W*>& linears, const Q4W* head,
              int gpu_cores, double bw_gbs);
    const BranchDims& dims() const;

    // Shared-storage state buffers, zeroed.
    GdnState new_gdn_state();
    KvCache new_kv_cache();
    static void zero(const GdnState& s);   // CPU memset; the GPU must not be using the buffers

    // y (float32 [M, D]) = GatedDeltaNet(x), x half [M, D]; advances the conv and delta-rule state by M tokens.
    void encode_gdn(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, const GdnState& s, id x, id y, uint32_t M);
    // y (float32 [M, D]) = Attention(x) for the M tokens at positions pos..pos+M-1 (causal over the cache); writes their K
    // and V into rows pos..pos+M-1 of the cache. Throws when pos + M > kv_capacity.
    void encode_attn(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                     uint32_t pos);
    // The parts of encode_gdn and encode_attn between the projections, for callers that compute the projections elsewhere
    // (the ANE). They read the projections from proj_buf(): GDN 0 = qkv float32 [M, C], 1 = z [M, Hv Dv]; attention
    // 0 = q_proj [M, 2 Hq Dh], 1 = k_proj, 2 = v_proj [M, Hkv Dh]. encode_gdn_core also reads x (in_proj_a and in_proj_b run
    // here). Both leave the output projection's input, half [M, Hv Dv] or [M, Hq Dh], in core_out().
    void encode_gdn_core(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, const GdnState& s, id x, uint32_t M);
    void encode_attn_core(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, uint32_t M, uint32_t pos);
    id proj_buf(bool attn, int i) const;
    id core_out() const;
    // dst[c * ds + r] = src[r * ss + c] for r < R, c < C (byte offsets src_off, dst_off); src half, dst half or float32.
    void encode_transpose(id<MTLComputeCommandEncoder> enc, bool to_float, id src, size_t src_off, uint32_t ss, id dst, size_t dst_off,
                          uint32_t ds, uint32_t R, uint32_t C);
    // y (float32 [M, out]) = x W^T, x half [M, in] at x_off. One dispatch (two when M > 64 is not a multiple of 64).
    void encode_linear(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, size_t x_off, id y, size_t y_off, uint32_t M);
    // logits (float32 [V] at logits_off) of the one row x (half [D] at x_off), then their argmax into argmax_out (uint32
    // at argmax_off).
    void encode_head_argmax(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits, id argmax_out,
                            size_t logits_off = 0, size_t argmax_off = 0);
    // dst[0..n) = src[0..n) (float32, byte offsets).
    void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t n);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m

namespace mi {

// Prefill on the Neural Engine: the input projections of every layer (Gated DeltaNet in_proj_qkv and in_proj_z,
// attention q_proj, k_proj and v_proj) run as CoreML packs built by build_ane_linear_packs (qwen4_ane_linear_packs), a
// separate copy of those weights, with two prefill chunks in flight so the GPU works on one while the ANE runs the other's
// packs. Decode and everything else stay on the GPU's MLX 4-bit weights.
struct Qwen4AneConfig {
    std::string dir;              // pack directory; empty: GPU only
    std::string format;           // pack format (bundle suffix: f16 or i8); empty: the first of these found in dir
    int min_tokens = 640;         // forward calls run on the ANE while at least this many of their tokens remain
};

class Qwen4Model : public Model {
public:
    // Loads config.json and the weights of model_dir (skipping the vision tower, embed_tokens, which is read on the CPU,
    // and the n-gram tables, which the PLE part opens), and compiles the kernels. The context is at most
    // min(max_seq_len, indexer_budget = 2048) tokens. With ane.dir set, also loads the ANE packs; if they cannot be
    // loaded the model warns and runs on the GPU only.
    Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len = 2048, const Qwen4AneConfig& ane = {});
    ~Qwen4Model() override;

    const ModelInfo& info() const override;
    void reset() override;
    int position() const override;
    // Prefill in chunks of at most 512 tokens; returns the logits of the last token (shared buffer, valid until the
    // next call) and its argmax. Throws when the context would pass the limit or a token id is outside the vocabulary.
    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mi
