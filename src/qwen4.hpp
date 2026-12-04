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
// One recurrent layer's buffers for a speculative verify call (up to kVerifyRows rows), kept until its commit: the conv
// input (in_proj_qkv output) float32 [rows, C], the prework outputs q, k float32 [rows, Hk, Dk], qkvc float32 [rows, C]
// (conv output; the recurrence reads its V channels), g and beta float32 [rows, Hv], and the delta-rule state after
// all rows float32 [Hv, Dv, Dk].
struct GdnVerify {
    id qkv = nil, q = nil, k = nil, qkvc = nil, g = nil, beta = nil;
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
    GdnVerify new_gdn_verify();
    static void zero(const GdnState& s);   // CPU memset; the GPU must not be using the buffers
    static constexpr uint32_t kVerifyRows = 8;   // rows of a speculative verify call (GdnVerify sizing)

    // y (float32 [M, D]) = GatedDeltaNet(x), x half [M, D]; advances the conv and delta-rule state by M tokens.
    // With v (speculative verify, M <= kVerifyRows): s is left unchanged; the conv input and prework outputs go to v and
    // the state after the M rows to v->ssm. Each row's output has the bits of one-row calls in sequence.
    void encode_gdn(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, const GdnState& s, id x, id y, uint32_t M,
                    const GdnVerify* v = nullptr);
    // After a verify call of M rows into v: advances s by the first `keep` of those rows. The conv taps are updated in
    // place; for keep < M the delta-rule state is replayed in place over the kept rows. For keep == M the caller swaps
    // s.ssm and v.ssm instead (nothing is recorded for the state). Bits equal `keep` one-row calls.
    void encode_gdn_commit(id<MTLComputeCommandEncoder> enc, const GdnState& s, const GdnVerify& v, uint32_t keep, uint32_t M);
    // y (float32 [M, D]) = Attention(x) for the M tokens at positions pos..pos+M-1 (causal over the cache); writes their K
    // and V into rows pos..pos+M-1 of the cache. Throws when pos + M > kv_capacity.
    void encode_attn(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                     uint32_t pos);
    // y (float32 [M, out]) = x W^T, x half [M, in] at x_off. One dispatch (two when M > 64 is not a multiple of 64).
    void encode_linear(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, size_t x_off, id y, size_t y_off, uint32_t M);
    // logits (float32 [V] at logits_off) of the one row x (half [D] at x_off), then their argmax into argmax_out (uint32
    // at argmax_off).
    void encode_head_argmax(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits, id argmax_out,
                            size_t logits_off = 0, size_t argmax_off = 0);
    // The same for M <= kVerifyRows rows of x (half [M, D]): logits float32 [M, V], argmax uint32 [M]. Each row gets the
    // bits encode_head_argmax gives it alone. Chunks of kRowsMax rows, each with its own argmax scratch (no barrier
    // between the chunks).
    void encode_head_argmax_rows(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, id logits, id argmax_out, uint32_t M);
    void encode_head_argmax_rows_at(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                    size_t logits_off, id argmax_out, size_t argmax_off, uint32_t M);
    static constexpr uint32_t kRowsMax = 4;   // rows per call of the row-invariant GEMV (encode_linear at 1..8 rows, the head)
    // dst[0..n) = src[0..n) (float32, byte offsets).
    void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t n);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m

namespace mi {

class Qwen4Model : public Model {
public:
    // Loads config.json and the weights of model_dir (skipping the vision tower, embed_tokens, which is read on the CPU,
    // and the n-gram tables, which the PLE part opens), and compiles the kernels. The context is at most
    // min(max_seq_len, indexer_budget = 2048) tokens.
    // mtp_dir: the MTP head (a directory of .safetensors or one file with the mtp.* tensors, 4-bit g64 as the model),
    // "auto" (model_dir/model-mtp.safetensors or model_dir-mtp/, else none) or "" / "off" (none); mtp_depth: draft
    // tokens per round (0: 2).
    Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len = 2048, const std::string& mtp_dir = "",
               int mtp_depth = 0);
    ~Qwen4Model() override;

    const ModelInfo& info() const override;
    void reset() override;
    int position() const override;
    // Prefill in chunks of at most 512 tokens; returns the logits of the last token (shared buffer, valid until the
    // next call) and its argmax. Throws when the context would pass the limit or a token id is outside the vocabulary.
    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;
    // MTP speculative decoding (greedy): drafts from the MTP head, verified in one main-model call whose rows have the
    // bits of one-token steps, so the emitted tokens equal plain greedy decoding.
    bool has_mtp() const override;
    int mtp_depth() const override;
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    // Sampled speculative decoding: the same greedy drafts (a point-mass draft distribution), each verify row accepted
    // with probability p(draft) under the sampler's distribution and otherwise resampled from p without the draft
    // (Sampler::sample_or_accept_draft_dist), so the emitted tokens follow the sampler's distribution exactly.
    bool supports_mtp_sampled() const override;
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    void set_max_spec_tokens(int max_tokens) override;

private:
    // One speculative round; sampler null: greedy acceptance.
    void mtp_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mi
