#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "lfm3.hpp"

#include "json.hpp"
#include "linear_roles.hpp"
#include "memory_governor.hpp"
#include "metal_bind.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "prefix_cache.hpp"
#include "state_bank.hpp"
#include "state_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace mi {

namespace {

struct Lfm3NormParamsHost {
    uint32_t M;
    uint32_t D;
    float    eps;
    uint32_t flags;
};

struct Lfm3ConvParamsHost {
    uint32_t M;
    uint32_t D;
    uint32_t L;
    uint32_t has_bias;
};

struct Lfm3GateProjParamsHost {
    uint32_t M;
    uint32_t Hq;
    uint32_t D;
    uint32_t pad0;
};

struct Lfm3AttnPrepParamsHost {
    uint32_t M;
    uint32_t H;
    uint32_t Dh;
    uint32_t rope_angles;
    uint32_t start_pos;
    uint32_t pad0;
    float    eps;
    float    neg_log2_theta;
};

struct Lfm3HeadGateParamsHost {
    uint32_t M;
    uint32_t Hq;
    uint32_t Dh;
    uint32_t pad0;
};

static_assert(sizeof(Lfm3NormParamsHost)     == 16, "Lfm3NormParamsHost ABI mismatch");
static_assert(sizeof(Lfm3ConvParamsHost)     == 16, "Lfm3ConvParamsHost ABI mismatch");
static_assert(sizeof(Lfm3GateProjParamsHost) == 16, "Lfm3GateProjParamsHost ABI mismatch");
static_assert(sizeof(Lfm3AttnPrepParamsHost) == 32, "Lfm3AttnPrepParamsHost ABI mismatch");
static_assert(sizeof(Lfm3HeadGateParamsHost) == 16, "Lfm3HeadGateParamsHost ABI mismatch");

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline size_t align16_sz(size_t n) noexcept {
    return (n + 15ull) & ~15ull;
}

inline void barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

} // namespace

Lfm3Model::Lfm3Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len, int kv_bits)
    : ctx_(ctx), max_seq_len_(max_seq_len), kv_bits_(kv_bits) {
    if (max_seq_len_ <= 0) {
        max_seq_len_ = kDefaultMaxContext;
    }
    if (kv_bits_ != 16 && kv_bits_ != 8 && kv_bits_ != 4) {
        throw std::runtime_error("lfm3: unsupported --kv-bits value (expected 16, 8, or 4): " + std::to_string(kv_bits_));
    }

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Parse config.json (supporting both flat Lfm3Config and nested text_config).
    const Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;

    hidden_size_         = static_cast<int>(tc["hidden_size"].as_int(2048));
    intermediate_size_   = static_cast<int>(tc["intermediate_size"].as_int(7680));
    num_layers_          = static_cast<int>(tc["num_hidden_layers"].as_int(24));
    vocab_size_          = static_cast<int>(tc["vocab_size"].as_int(128000));
    num_heads_           = static_cast<int>(tc["num_attention_heads"].as_int(16));
    num_kv_heads_        = static_cast<int>(tc["num_key_value_heads"].as_int(4));
    head_dim_            = tc.contains("head_dim")
        ? static_cast<int>(tc["head_dim"].as_int(128))
        : (hidden_size_ / std::max(1, num_heads_));
    norm_eps_            = tc.contains("norm_eps")
        ? static_cast<float>(tc["norm_eps"].as_double(1e-5))
        : static_cast<float>(tc["rms_norm_eps"].as_double(1e-5));
    use_sandwich_norm_   = tc.contains("use_sandwich_norm") ? tc["use_sandwich_norm"].as_bool(true) : true;
    conv_L_cache_        = static_cast<int>(tc["conv_L_cache"].as_int(7));
    conv_bias_           = tc.contains("conv_bias") ? tc["conv_bias"].as_bool(false) : false;
    sliding_window_      = static_cast<int>(tc["sliding_window"].as_int(256));
    tie_word_embeddings_ = tc.contains("tie_word_embeddings")
        ? tc["tie_word_embeddings"].as_bool(true)
        : (cfg.contains("tie_word_embeddings") ? cfg["tie_word_embeddings"].as_bool(true) : true);

    if (hidden_size_ <= 0 || (hidden_size_ % 64) != 0 ||
        intermediate_size_ <= 0 || (intermediate_size_ % 64) != 0 ||
        num_layers_ <= 0 || vocab_size_ <= 0 ||
        num_heads_ <= 0 || num_kv_heads_ <= 0 || (num_heads_ % num_kv_heads_) != 0 ||
        (head_dim_ != 64 && head_dim_ != 128 && head_dim_ != 256)) {
        throw std::runtime_error("lfm3: unsupported model dimensions in config.json");
    }
    if (conv_L_cache_ < 2 || conv_L_cache_ > 16) {
        throw std::runtime_error("lfm3: unsupported conv_L_cache=" + std::to_string(conv_L_cache_) + " (expected 2..16)");
    }

    // Validate MLX 4-bit group_size=64 quantization if declared.
    const Json* qcfg = nullptr;
    if (cfg.contains("quantization") && cfg["quantization"].is_object()) qcfg = &cfg["quantization"];
    else if (tc.contains("quantization") && tc["quantization"].is_object()) qcfg = &tc["quantization"];
    if (qcfg != nullptr) {
        const int bits = static_cast<int>((*qcfg)["bits"].as_int(4));
        const int gs   = static_cast<int>((*qcfg)["group_size"].as_int(64));
        if (bits != 4 || gs != 64) {
            throw std::runtime_error("lfm3: only MLX 4-bit group_size=64 affine checkpoints are supported (got bits=" +
                                     std::to_string(bits) + ", group_size=" + std::to_string(gs) + ")");
        }
    }

    // Parse per-layer types.
    layer_kinds_.resize(static_cast<size_t>(num_layers_), LayerKind::CONV);
    num_conv_layers_ = 0;
    num_attn_layers_ = 0;
    if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
        static_cast<int>(tc["layer_types"].as_array().size()) == num_layers_) {
        const auto& arr = tc["layer_types"].as_array();
        for (int i = 0; i < num_layers_; ++i) {
            const std::string lt = arr[static_cast<size_t>(i)].as_string();
            if (lt == "conv") {
                layer_kinds_[static_cast<size_t>(i)] = LayerKind::CONV;
                ++num_conv_layers_;
            } else if (lt == "full_attention") {
                layer_kinds_[static_cast<size_t>(i)] = LayerKind::FULL_ATTN;
                ++num_attn_layers_;
            } else if (lt == "sliding_attention") {
                layer_kinds_[static_cast<size_t>(i)] = LayerKind::SLIDING_ATTN;
                ++num_attn_layers_;
            } else {
                throw std::runtime_error("lfm3: unknown layer_types[" + std::to_string(i) + "] = " + lt);
            }
        }
    } else {
        throw std::runtime_error("lfm3: config.json missing layer_types array matching num_hidden_layers");
    }

    // Parse per-attention-type RoPE parameters (LFM3 zero-tail partial RoPE).
    double full_prf = 0.5;
    double sliding_prf = 1.0;
    full_rope_theta_ = tc.contains("rope_theta") ? tc["rope_theta"].as_double(1000000.0) : 1000000.0;
    sliding_rope_theta_ = 10000.0;
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const Json& rp = tc["rope_parameters"];
        if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
            const Json& fp = rp["full_attention"];
            if (fp.contains("rope_theta")) full_rope_theta_ = fp["rope_theta"].as_double(1000000.0);
            if (fp.contains("partial_rotary_factor")) full_prf = fp["partial_rotary_factor"].as_double(0.5);
        }
        if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
            const Json& sp = rp["sliding_attention"];
            if (sp.contains("rope_theta")) sliding_rope_theta_ = sp["rope_theta"].as_double(10000.0);
            if (sp.contains("partial_rotary_factor")) sliding_prf = sp["partial_rotary_factor"].as_double(1.0);
        }
    }
    full_rope_angles_ = static_cast<uint32_t>(std::clamp(
        static_cast<int>(full_prf * static_cast<double>(head_dim_)) / 2, 0, head_dim_ / 2));
    sliding_rope_angles_ = static_cast<uint32_t>(std::clamp(
        static_cast<int>(sliding_prf * static_cast<double>(head_dim_)) / 2, 0, head_dim_ / 2));

    // 2. Detect tensor key prefix and initialize TileQ4Cache (Tile288 / Tile576).
    const std::string detected_pfx = TileQ4Cache::detect_key_prefix(
        model_dir, "embedding_norm.weight",
        {"language_model.model.", "model.language_model.", "model."});
    const std::string model_pfx = detected_pfx.empty() ? "model." : detected_pfx;
    const std::string lm_pfx = (model_pfx == "language_model.model.") ? "language_model."
                             : (model_pfx == "model.language_model.") ? "model.language_model."
                             : "";

    // Open CPU read-only mmap for embed_tokens (zero-wire row gather, no duplication when lm_head is tiled).
    if (cpu_embed_.open(model_dir, model_pfx + "embed_tokens") &&
        cpu_embed_.out_dim() == static_cast<uint32_t>(vocab_size_) &&
        cpu_embed_.in_dim() == static_cast<uint32_t>(hidden_size_)) {
        use_cpu_embed_ = true;
    } else {
        cpu_embed_.close();
        use_cpu_embed_ = false;
    }

    std::vector<std::string> skip_prefixes = {
        "vision_tower.",
        "model.visual.",
        "visual.",
        "audio_tower.",
        "multi_modal_projector."
    };

    const bool disable_tile_cache =
        (std::getenv("MOMETAL_NO_TILE_CACHE") != nullptr &&
         std::string(std::getenv("MOMETAL_NO_TILE_CACHE")) == "1");
    if (!disable_tile_cache) {
        std::vector<TileSpec> specs;
        std::vector<std::string> tile_skip;
        const uint32_t D   = static_cast<uint32_t>(hidden_size_);
        const uint32_t I   = static_cast<uint32_t>(intermediate_size_);
        const uint32_t QN  = static_cast<uint32_t>(num_heads_ * head_dim_);
        const uint32_t KVN = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
        const uint32_t V   = static_cast<uint32_t>(vocab_size_);

        auto add_t288 = [&](const std::string& key, const std::string& pfx, uint32_t N, uint32_t K) {
            if (N == 0u || K == 0u || (N % 64u) != 0u || (K % 64u) != 0u) return;
            specs.push_back(TileSpec{key, pfx, "", N, K, TileKind::TILE288});
            tile_skip.push_back(pfx + ".");
        };
        auto add_t576 = [&](const std::string& key, const std::string& pfx0, const std::string& pfx1,
                            uint32_t N, uint32_t K) {
            if (N == 0u || K == 0u || (N % 32u) != 0u || (K % 64u) != 0u) return;
            specs.push_back(TileSpec{key, pfx0, pfx1, N, K, TileKind::TILE576});
            tile_skip.push_back(pfx0 + ".");
            tile_skip.push_back(pfx1 + ".");
        };

        for (int i = 0; i < num_layers_; ++i) {
            const std::string lp = model_pfx + "layers." + std::to_string(i) + ".";
            const std::string kp = "L" + std::to_string(i) + ".";
            if (layer_kinds_[static_cast<size_t>(i)] == LayerKind::CONV) {
                add_t288(kp + "conv.in",  lp + "conv.in_proj",  3u * D, D);
                add_t288(kp + "conv.out", lp + "conv.out_proj", D,      D);
            } else {
                add_t288(kp + "attn.q", lp + "self_attn.q_proj", QN,  D);
                add_t288(kp + "attn.k", lp + "self_attn.k_proj", KVN, D);
                add_t288(kp + "attn.v", lp + "self_attn.v_proj", KVN, D);
                add_t288(kp + "attn.o", lp + "self_attn.o_proj", D,   QN);
            }
            add_t576(kp + "mlp.gu", lp + "feed_forward.w1", lp + "feed_forward.w3", I, D);
            add_t288(kp + "mlp.dn", lp + "feed_forward.w2", D, I);
        }

        // Tile lm_head (or tied embed_tokens when cpu_embed_ handles token embedding lookup).
        const std::string separate_lm_head = TileQ4Cache::detect_key_prefix(
            model_dir, "lm_head.weight", {"language_model.", "model.language_model.", ""});
        if (!tie_word_embeddings_ && !separate_lm_head.empty()) {
            add_t288("lm_head", separate_lm_head + "lm_head", V, D);
            if (use_cpu_embed_) {
                tile_skip.push_back(model_pfx + "embed_tokens.");
            }
        } else if (use_cpu_embed_) {
            add_t288("lm_head", model_pfx + "embed_tokens", V, D);
        }

        if (!specs.empty() && tile_cache_.open_or_build(ctx_.device(), model_dir, specs, /*prefetch_now=*/true)) {
            skip_prefixes.insert(skip_prefixes.end(), tile_skip.begin(), tile_skip.end());
        }
    }

    // 3. Map remaining weights (norms, conv weights, small gate_proj, and raw fallback weights).
    store_.load_dir(ctx_.device(), model_dir, skip_prefixes, /*prefetch_now=*/true,
                    /*allow_unaligned_q4=*/true, /*allow_unaligned_bf16=*/false);

    const std::string resolved_model_pfx =
        store_.has("language_model.model.embedding_norm.weight") ? "language_model.model."
        : (store_.has("model.language_model.embedding_norm.weight") ? "model.language_model."
                                                                    : "model.");
    const std::string resolved_lm_pfx =
        (resolved_model_pfx == "language_model.model.") ? "language_model."
        : (resolved_model_pfx == "model.language_model.") ? "model.language_model."
                                                          : "";
    (void)lm_pfx;

    embedding_norm_ = store_.get(resolved_model_pfx + "embedding_norm.weight");

    // Load LM head (and GPU embed_tokens if cpu_embed_ wasn't used).
    const bool has_sep_lm_head = store_.has(resolved_lm_pfx + "lm_head.weight") ||
                                 (!tie_word_embeddings_ && tile_cache_.ready() && tile_cache_.has("lm_head"));
    if (has_sep_lm_head) {
        lm_head_ = load_q4_or_tile("lm_head", resolved_lm_pfx + "lm_head", vocab_size_, hidden_size_);
        if (!use_cpu_embed_) {
            embed_tokens_ = load_q4(resolved_model_pfx + "embed_tokens", vocab_size_, hidden_size_);
        }
    } else {
        lm_head_ = load_q4_or_tile("lm_head", resolved_model_pfx + "embed_tokens", vocab_size_, hidden_size_);
        if (!use_cpu_embed_) {
            embed_tokens_ = lm_head_;
        }
    }

    // 4. Load per-layer weights & allocate persistent state.
    layers_.resize(static_cast<size_t>(num_layers_));
    states_.resize(static_cast<size_t>(num_layers_));
    size_t state_bytes = 0;

    // Guard residency registrations if anything throws later in constructor.
    struct CtorResidencyGuard {
        Lfm3Model* self;
        bool committed = false;
        ~CtorResidencyGuard() {
            if (!committed && self->ctx_.supports_residency_set()) {
                std::vector<id> dead = self->resident_slab_bufs_;
                dead.insert(dead.end(), self->keep_warm_bufs_.begin(), self->keep_warm_bufs_.end());
                if (self->scratch_arena_.heap() != nil) dead.push_back(self->scratch_arena_.heap());
                for (const auto& st : self->states_) {
                    if (st.buf_slab_table != nil) dead.push_back(st.buf_slab_table);
                }
                if (self->buf_kv_page_table_ != nil) dead.push_back(self->buf_kv_page_table_);
                if (!dead.empty()) {
                    self->ctx_.remove_resident_allocations(dead, /*commit_now=*/true);
                }
                self->resident_slab_bufs_.clear();
                self->keep_warm_bufs_.clear();
            }
        }
    } ctor_res_guard{this, false};

    const size_t conv_state_bytes =
        static_cast<size_t>(conv_L_cache_ - 1) * static_cast<size_t>(hidden_size_) * sizeof(float);

    for (int i = 0; i < num_layers_; ++i) {
        const std::string lp = resolved_model_pfx + "layers." + std::to_string(i) + ".";
        const std::string kp = "L" + std::to_string(i) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(i)];
        LayerState& st = states_[static_cast<size_t>(i)];
        lw.kind = layer_kinds_[static_cast<size_t>(i)];

        lw.operator_norm = store_.get(lp + "operator_norm.weight");
        lw.ffn_norm      = store_.get(lp + "ffn_norm.weight");
        if (use_sandwich_norm_) {
            lw.post_operator_norm = store_.get(lp + "post_operator_norm.weight");
            lw.post_ffn_norm      = store_.get(lp + "post_ffn_norm.weight");
        } else {
            lw.post_operator_norm = lw.operator_norm;
            lw.post_ffn_norm      = lw.ffn_norm;
        }

        if (lw.kind == LayerKind::CONV) {
            lw.conv_in_proj  = load_q4_or_tile(kp + "conv.in",  lp + "conv.in_proj",  3 * hidden_size_, hidden_size_);
            lw.conv_out_proj = load_q4_or_tile(kp + "conv.out", lp + "conv.out_proj", hidden_size_,     hidden_size_);
            lw.conv_weight   = store_.get(lp + "conv.conv.weight");
            if (lw.conv_weight.numel() != static_cast<int64_t>(hidden_size_) * conv_L_cache_) {
                throw std::runtime_error("lfm3: unexpected conv.conv.weight numel at layer " + std::to_string(i));
            }
            if (conv_bias_ && store_.has(lp + "conv.conv.bias")) {
                lw.conv_bias = store_.get(lp + "conv.conv.bias");
            }
            st.conv_state = ctx_.alloc_private(conv_state_bytes);
            state_bytes += conv_state_bytes;
        } else {
            const int q_dim  = num_heads_ * head_dim_;
            const int kv_dim = num_kv_heads_ * head_dim_;
            lw.q_proj    = load_q4_or_tile(kp + "attn.q", lp + "self_attn.q_proj", q_dim,        hidden_size_);
            lw.k_proj    = load_q4_or_tile(kp + "attn.k", lp + "self_attn.k_proj", kv_dim,       hidden_size_);
            lw.v_proj    = load_q4_or_tile(kp + "attn.v", lp + "self_attn.v_proj", kv_dim,       hidden_size_);
            lw.o_proj    = load_q4_or_tile(kp + "attn.o", lp + "self_attn.o_proj", hidden_size_, q_dim);
            lw.gate_proj = load_q4(lp + "self_attn.gate_proj", num_heads_, hidden_size_);
            lw.q_norm    = store_.get(lp + "self_attn.q_norm.weight");
            lw.k_norm    = store_.get(lp + "self_attn.k_norm.weight");

            st.buf_slab_table = ctx_.alloc_shared(sizeof(KvSlabTableHost));
            std::memset([(id<MTLBuffer>)st.buf_slab_table contents], 0, sizeof(KvSlabTableHost));
        }

        lw.w1_gate = load_q4_or_tile(kp + "mlp.gu", lp + "feed_forward.w1", intermediate_size_, hidden_size_);
        if (lw.w1_gate.has_tile576()) {
            lw.w3_up.out_dim = static_cast<uint32_t>(intermediate_size_);
            lw.w3_up.in_dim  = static_cast<uint32_t>(hidden_size_);
        } else {
            lw.w3_up = load_q4(lp + "feed_forward.w3", intermediate_size_, hidden_size_);
        }
        lw.w2_down = load_q4_or_tile(kp + "mlp.dn", lp + "feed_forward.w2", hidden_size_, intermediate_size_);
    }

    // 5. Initialize paged COW RadixKvPool (slab 0 = 32 pages = 1024 tokens).
    if (num_attn_layers_ > 0) {
        const uint32_t max_pages = std::max<uint32_t>(
            1024u, ceil_div(static_cast<uint32_t>(max_seq_len_), RadixKvPool::PAGE_TOK));
        buf_kv_page_table_ = ctx_.alloc_shared(static_cast<size_t>(max_pages) * sizeof(uint32_t));
        std::memset([(id<MTLBuffer>)buf_kv_page_table_ contents], 0, static_cast<size_t>(max_pages) * sizeof(uint32_t));

        const uint32_t slab0_pages = RadixKvPool::SLAB_SCHEDULE[0];
        if (!alloc_kv_slab(0u, slab0_pages)) {
            throw std::runtime_error("lfm3: failed to allocate initial KV slab 0");
        }
        kv_pool_.register_slab(0u, slab0_pages);

        const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
        const size_t slab0_kv_sz =
            (static_cast<size_t>(slab0_pages) * RadixKvPool::PAGE_TOK *
             static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_) * sizeof(uint16_t)) / elem_div;
        const size_t slab0_sb_sz = (kv_bits_ < 16)
            ? (static_cast<size_t>(slab0_pages) * RadixKvPool::PAGE_TOK *
               static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_ / 64) * 2ull * sizeof(uint16_t))
            : 0ull;
        state_bytes += static_cast<size_t>(num_attn_layers_) * (2ull * slab0_kv_sz + 2ull * slab0_sb_sz);
    }

    // 6. Initialize Metal pipelines (LFM3 offline library + LinearExec + AttnExec + shared head/util).
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();

        id<MTLLibrary> lfm3_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "lfm3_m30.metallib");
        if (lfm3_lib == nil) {
            throw std::runtime_error("lfm3: embedded lfm3_m30.metallib unavailable");
        }
        id<MTLLibrary> common_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "common_m30.metallib");
        if (common_lib == nil) {
            throw std::runtime_error("lfm3: embedded common_m30.metallib unavailable");
        }
        id<MTLLibrary> head_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
        if (head_lib == nil) {
            throw std::runtime_error("lfm3: embedded tfc_head_m30.metallib unavailable");
        }
        id<MTLLibrary> lin_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (lin_lib == nil) {
            throw std::runtime_error("lfm3: embedded tfc_linear_m30.metallib unavailable");
        }

        const PipelineHints h_tg32 = PipelineHints::immutable_buffers(0x0u, true);
        const std::string tag = "lfm3";

        pso_embed_norm_f16_  = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_embed_norm_f16", {}, {}, h_tg32);
        pso_sandwich_norm_   = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_sandwich_norm_f16", {}, {}, h_tg32);
        pso_conv_seq_        = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_short_conv_seq", {}, {}, h_tg32);
        pso_conv_prefill_    = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_short_conv_prefill", {}, {}, h_tg32);
        pso_conv_state_tail_ = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_short_conv_state_tail", {}, {}, h_tg32);
        pso_gate_gemv_       = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_gate_proj_gemv", {}, {},
                                                                PipelineHints::q4_weights(true));
        pso_gate_smalln_     = MetalContext::pipeline_fc_cached(dev, tag, common_lib, "qmm_q4_g64_smalln_f16x", {}, {},
                                                                PipelineHints::q4_weights(true));
        pso_q_prep_          = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_q_prep", {}, {}, h_tg32);
        pso_kv_prep_paged_   = MetalContext::pipeline_fc_cached(
            dev, tag, lfm3_lib, "lfm3_kv_prep_paged",
            {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)}}, {}, h_tg32);
        pso_apply_head_gate_ = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_apply_head_gate_f16", {}, {}, h_tg32);
        pso_kv_copy_page_    = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_kv_copy_page", {}, {}, h_tg32);
        pso_kv_transfer_     = MetalContext::pipeline_fc_cached(dev, tag, lfm3_lib, "lfm3_kv_paged_transfer", {}, {}, h_tg32);
        pso_copy_            = MetalContext::pipeline_fc_cached(dev, tag, common_lib, "vec_copy_f32", {}, {});

        if (!use_cpu_embed_) {
            pso_embed_gpu_ = MetalContext::pipeline_fc_cached(dev, tag, common_lib, "embed_q4_g64_f32", {}, {},
                                                              PipelineHints::q4_weights(false));
        }

        if (lm_head_.has_tile288()) {
            pso_head_t288_max_ = MetalContext::pipeline_fc_cached(
                dev, tag, lfm3_lib, "lfm3_head_t288_gemv1_argmax",
                {{mi::fc::FC_DIM_N, static_cast<uint32_t>(vocab_size_)},
                 {mi::fc::FC_DIM_K, static_cast<uint32_t>(hidden_size_)}},
                {}, PipelineHints::immutable_buffers(0x1u, true));
        } else {
            pso_head_raw_max_ = MetalContext::pipeline_fc_cached(
                dev, tag, lin_lib, "tfc_lin_gemv1_argmax",
                {{mi::fc::FC_DIM_K, static_cast<uint32_t>(hidden_size_)}},
                {}, PipelineHints::q4_weights(true));
        }
        pso_argmax2_ = MetalContext::pipeline_fc_cached(dev, tag, head_lib, "tfc_argmax2", {}, {}, h_tg32);
    }

    // Shared LinearExec (all Q4 linear projections + SwiGLU MLP + Tile288/Tile576 + Metal 4 NAX).
    {
        constexpr uint32_t kStoreRoles =
            (1u << mi::LIN1_ST)  | (1u << mi::LIN2_ST)  | (1u << mi::LIN3_ST) |
            (1u << mi::LIN8_ST)  | (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) |
            (1u << mi::LINT_ST);
        constexpr uint32_t kSplitKRoles =
            (1u << mi::LIN1_P) | (1u << mi::LIN2_P) | (1u << mi::LIN3_P) |
            (1u << mi::LIN8_P) | (1u << mi::LIN_RED1) | (1u << mi::LIN_RED);

        std::vector<mi::LinearShape> lin_shapes;
        auto add_lin = [&](const blocks::Q4MatRef& w, bool want_sk) {
            if (!w.valid()) return;
            const bool a16 = w.aligned16();
            const uint32_t roles = kStoreRoles | (want_sk ? kSplitKRoles : 0u);
            for (auto& ls : lin_shapes) {
                if (ls.N == w.out_dim && ls.K == w.in_dim && ls.a16 == a16) {
                    ls.roles |= roles;
                    return;
                }
            }
            lin_shapes.push_back(mi::LinearShape{w.out_dim, w.in_dim, a16, roles});
        };

        for (const auto& lw : layers_) {
            if (lw.kind == LayerKind::CONV) {
                add_lin(lw.conv_in_proj, false);
                add_lin(lw.conv_out_proj, false);
            } else {
                add_lin(lw.q_proj, false);
                add_lin(lw.k_proj, false);
                add_lin(lw.v_proj, false);
                add_lin(lw.o_proj, false);
            }
            const bool sk_down = (lw.w2_down.in_dim >= 6144u &&
                                  lw.w2_down.out_dim == static_cast<uint32_t>(hidden_size_));
            add_lin(lw.w2_down, sk_down);
        }

        std::vector<std::pair<uint32_t, uint32_t>> sw_shapes = {
            {static_cast<uint32_t>(intermediate_size_), static_cast<uint32_t>(hidden_size_)}
        };

        blocks::LinearExecConfig lcfg;
        lcfg.cache_tag = "lfm3_lin";
        lcfg.enable_metal4_nax = true;
        lcfg.enable_smalln_fallback = false;
        lcfg.enable_q4d_gemv1 = false;
        lcfg.enable_tile_q4 = tile_cache_.ready();
        lin_exec_.init(ctx_, lin_shapes, sw_shapes, lcfg);
    }

    // Shared AttnExec (unified_attn_m30.metallib, HEAD_DIM=128, GQA=4, KV16/KV8/KV4, sliding+full).
    if (num_attn_layers_ > 0) {
        blocks::AttnExecConfig acfg;
        acfg.Hq = static_cast<uint32_t>(num_heads_);
        acfg.Hkv = static_cast<uint32_t>(num_kv_heads_);
        acfg.Dh = static_cast<uint32_t>(head_dim_);
        acfg.kv_bits = static_cast<uint32_t>(kv_bits_);
        acfg.enable_p1_scalar = true;
        acfg.enable_p1_2d = (head_dim_ == 256);
        acfg.enable_prep = false;
        acfg.paged_kv = true;
        acfg.cache_tag = "lfm3_attn";
        attn_exec_.init(ctx_.device(), acfg);
    }

    // 7. Allocate scratch arena + shared I/O buffers.
    {
        const size_t C = static_cast<size_t>(chunk_size_);
        const size_t D = static_cast<size_t>(hidden_size_);
        const size_t I = static_cast<size_t>(intermediate_size_);
        const size_t QN = static_cast<size_t>(num_heads_ * head_dim_);
        const size_t KVN = static_cast<size_t>(num_kv_heads_ * head_dim_);
        const size_t V = static_cast<size_t>(vocab_size_);

        constexpr uint64_t PHASE_CONV = 1ull << 0;
        constexpr uint64_t PHASE_ATTN = 1ull << 1;
        constexpr uint64_t PHASE_MLP  = 1ull << 2;
        constexpr uint64_t PHASE_HEAD = 1ull << 3;
        constexpr uint64_t PHASE_PERM = PHASE_CONV | PHASE_ATTN | PHASE_MLP | PHASE_HEAD;

        const uint32_t h_hidden     = scratch_arena_.declare("hidden",     C * D * sizeof(float),                PHASE_PERM);
        const uint32_t h_normed     = scratch_arena_.declare("normed",     C * D * sizeof(uint16_t),             PHASE_PERM);
        const uint32_t h_branch_out = scratch_arena_.declare("branch_out", C * D * sizeof(float),                PHASE_PERM);
        const uint32_t h_dummy      = scratch_arena_.declare("dummy",      256u,                                 PHASE_PERM);

        const uint32_t h_bcx        = scratch_arena_.declare("bcx",        C * 3u * D * sizeof(float),           PHASE_CONV);
        const uint32_t h_conv_out   = scratch_arena_.declare("conv_out",   C * D * sizeof(uint16_t),             PHASE_CONV);

        const uint32_t h_q          = scratch_arena_.declare("q_f32",      C * QN * sizeof(float),               PHASE_ATTN);
        const uint32_t h_k          = scratch_arena_.declare("k_f32",      C * KVN * sizeof(float),              PHASE_ATTN);
        const uint32_t h_v          = scratch_arena_.declare("v_f32",      C * KVN * sizeof(float),              PHASE_ATTN);
        const uint32_t h_gate       = scratch_arena_.declare("gate_f32",   C * static_cast<size_t>(num_heads_) * sizeof(float), PHASE_ATTN);
        const uint32_t h_attn_out   = scratch_arena_.declare("attn_out",   C * QN * sizeof(uint16_t),            PHASE_ATTN);
        const uint32_t h_split_o    = scratch_arena_.declare("split_o",    max_split_slots_ * static_cast<size_t>(head_dim_) * sizeof(uint16_t), PHASE_ATTN);
        const uint32_t h_split_lse  = scratch_arena_.declare("split_lse",  max_split_slots_ * sizeof(float),     PHASE_ATTN);

        const uint32_t h_mlp_mid    = scratch_arena_.declare("mlp_mid",    C * I * sizeof(uint16_t),             PHASE_MLP);
        const uint32_t h_sk_part    = scratch_arena_.declare("sk_part",    4u * 8u * D * sizeof(float),          PHASE_MLP);

        const size_t n_am_parts     = static_cast<size_t>(ceil_div(static_cast<uint32_t>(V), 8u));
        const uint32_t h_am_parts   = scratch_arena_.declare("am_parts",   n_am_parts * sizeof(ArgmaxOut),       PHASE_HEAD);

        scratch_arena_.finalize((id<MTLDevice>)ctx_.device(), /*untracked=*/false);

        buf_hidden_       = scratch_arena_.buffer(h_hidden);
        buf_normed_       = scratch_arena_.buffer(h_normed);
        buf_branch_out_   = scratch_arena_.buffer(h_branch_out);
        buf_dummy_        = scratch_arena_.buffer(h_dummy);
        buf_bcx_          = scratch_arena_.buffer(h_bcx);
        buf_conv_out_f16_ = scratch_arena_.buffer(h_conv_out);
        buf_q_f32_        = scratch_arena_.buffer(h_q);
        buf_k_f32_        = scratch_arena_.buffer(h_k);
        buf_v_f32_        = scratch_arena_.buffer(h_v);
        buf_gate_f32_     = scratch_arena_.buffer(h_gate);
        buf_attn_out_f16_ = scratch_arena_.buffer(h_attn_out);
        buf_split_o_      = scratch_arena_.buffer(h_split_o);
        buf_split_lse_    = scratch_arena_.buffer(h_split_lse);
        buf_mlp_mid_f16_  = scratch_arena_.buffer(h_mlp_mid);
        buf_sk_part_      = scratch_arena_.buffer(h_sk_part);
        buf_argmax_parts_ = scratch_arena_.buffer(h_am_parts);

        buf_embed_stage_ = ctx_.alloc_shared(C * D * sizeof(float));
        if (!use_cpu_embed_) {
            buf_token_ids_ = ctx_.alloc_shared(C * sizeof(uint32_t));
        }
        buf_logits_     = ctx_.alloc_shared(V * sizeof(float));
        buf_argmax_out_ = ctx_.alloc_shared(4u * sizeof(uint32_t));
    }

    // 8. Fill ModelInfo & EOS IDs.
    info_.arch = "lfm3";
    info_.model_dir = model_dir;
    info_.vocab_size = vocab_size_;
    info_.hidden_size = hidden_size_;
    info_.num_layers = num_layers_;
    info_.num_visits = num_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.mapped_weight_bytes = store_.total_mapped_bytes() + tile_cache_.mapped_bytes();
    info_.kv_cache_bytes = state_bytes;
    info_.quant_desc = std::string("MLX-Q4_g64")
                     + (tile_cache_.ready() ? " + TileQ4" : "")
                     + " + KV" + std::to_string(kv_bits_);

    auto add_eos_from = [&](const Json& obj) {
        if (!obj.is_object() || !obj.contains("eos_token_id")) return;
        const Json& ev = obj["eos_token_id"];
        auto push_unique = [&](int id_v) {
            if (id_v < 0 || id_v >= vocab_size_) return;
            if (std::find(info_.eos_token_ids.begin(), info_.eos_token_ids.end(), id_v) == info_.eos_token_ids.end()) {
                info_.eos_token_ids.push_back(id_v);
            }
        };
        if (ev.is_int()) {
            push_unique(static_cast<int>(ev.as_int()));
        } else if (ev.is_array()) {
            for (const auto& item : ev.as_array()) {
                if (item.is_int()) push_unique(static_cast<int>(item.as_int()));
            }
        }
    };
    add_eos_from(tc);
    add_eos_from(cfg);
    try {
        const std::string gc_str = read_file_to_string(model_dir + "/generation_config.json");
        if (!gc_str.empty()) add_eos_from(parse_json(gc_str));
    } catch (...) {}
    if (info_.eos_token_ids.empty()) {
        info_.eos_token_ids.push_back(124900); // <|im_end|>
    }

    // Register MemoryGovernor pressure shedder for RAM snapshot eviction under OS pressure.
    mem_shedder_id_ = MemoryGovernor::instance().register_shedder([this](MemoryPressureLevel lvl) -> size_t {
        const uint8_t v = (lvl >= MemoryPressureLevel::CRITICAL) ? 2u : 1u;
        uint8_t prev = pending_pressure_shed_.load(std::memory_order_relaxed);
        while (v > prev && !pending_pressure_shed_.compare_exchange_weak(prev, v, std::memory_order_release)) {}
        return 0;
    });

    reset();
    collect_keep_warm_buffers();
    ctx_.flush_pso_cache();

    const auto t1 = std::chrono::steady_clock::now();
    info_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ctor_res_guard.committed = true;
}

Lfm3Model::~Lfm3Model() {
    if (mem_shedder_id_ != 0) {
        MemoryGovernor::instance().unregister_shedder(mem_shedder_id_);
        mem_shedder_id_ = 0;
    }
    clear_ram_snapshots();
    if (ctx_.supports_residency_set()) {
        std::vector<id> dead = resident_slab_bufs_;
        dead.insert(dead.end(), keep_warm_bufs_.begin(), keep_warm_bufs_.end());
        if (scratch_arena_.heap() != nil) dead.push_back(scratch_arena_.heap());
        for (const auto& st : states_) {
            if (st.buf_slab_table != nil) dead.push_back(st.buf_slab_table);
        }
        if (buf_kv_page_table_ != nil) dead.push_back(buf_kv_page_table_);
        if (!dead.empty()) {
            ctx_.remove_resident_allocations(dead, /*commit_now=*/true);
        }
        resident_slab_bufs_.clear();
        keep_warm_bufs_.clear();
    }
}

blocks::Q4MatRef Lfm3Model::load_q4(const std::string& prefix, int expect_out, int expect_in) const {
    blocks::Q4MatRef q;
    q.w = store_.get(prefix + ".weight");
    q.s = store_.get(prefix + ".scales");
    q.b = store_.get(prefix + ".biases");
    if (q.w.shape.size() != 2 || q.w.dtype != DType::U32) {
        throw std::runtime_error("lfm3: " + prefix + ".weight must be a 2-D U32 packed Q4 weight");
    }
    q.out_dim = static_cast<uint32_t>(q.w.shape[0]);
    q.in_dim  = static_cast<uint32_t>(q.w.shape[1] * 8);
    if ((expect_out > 0 && q.out_dim != static_cast<uint32_t>(expect_out)) ||
        (expect_in > 0 && q.in_dim != static_cast<uint32_t>(expect_in))) {
        throw std::runtime_error("lfm3: " + prefix + " shape mismatch (" +
                                 std::to_string(q.out_dim) + "x" + std::to_string(q.in_dim) + ")");
    }
    return q;
}

blocks::Q4MatRef Lfm3Model::load_q4_or_tile(const std::string& tkey, const std::string& prefix,
                                            int expect_out, int expect_in) const {
    if (tile_cache_.ready() && tile_cache_.has(tkey)) {
        blocks::Q4MatRef q;
        q.tile    = tile_cache_.get(tkey);
        q.out_dim = static_cast<uint32_t>(expect_out);
        q.in_dim  = static_cast<uint32_t>(expect_in);
        return q;
    }
    return load_q4(prefix, expect_out, expect_in);
}

bool Lfm3Model::alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages) {
    if (slab_idx >= RadixKvPool::MAX_SLABS || num_pages == 0u || num_attn_layers_ == 0) return false;
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t slab_kv_sz =
        (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK *
         static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_) * sizeof(uint16_t)) / elem_div;
    const size_t slab_sb_sz = (kv_bits_ < 16)
        ? (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK *
           static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_ / 64) * 2ull * sizeof(uint16_t))
        : 0ull;
    const size_t slab_total_bytes = static_cast<size_t>(num_attn_layers_) * (2ull * slab_kv_sz + 2ull * slab_sb_sz);
    (void)MemoryGovernor::instance().ensure_headroom(slab_total_bytes);

    int cur_layer = -1;
    try {
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[static_cast<size_t>(i)].kind == LayerKind::CONV) continue;
            cur_layer = i;
            LayerState& st = states_[static_cast<size_t>(i)];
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
            slab_allocs.reserve(static_cast<size_t>(num_attn_layers_) * 4u);
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[static_cast<size_t>(i)].kind == LayerKind::CONV) continue;
                const LayerState& st = states_[static_cast<size_t>(i)];
                if (st.k_slabs[slab_idx] != nil)  slab_allocs.push_back(st.k_slabs[slab_idx]);
                if (st.v_slabs[slab_idx] != nil)  slab_allocs.push_back(st.v_slabs[slab_idx]);
                if (st.ks_slabs[slab_idx] != nil) slab_allocs.push_back(st.ks_slabs[slab_idx]);
                if (st.vs_slabs[slab_idx] != nil) slab_allocs.push_back(st.vs_slabs[slab_idx]);
            }
            ctx_.add_resident_allocations(slab_allocs, /*commit_now=*/true, /*required=*/true);
            resident_slab_bufs_.insert(resident_slab_bufs_.end(), slab_allocs.begin(), slab_allocs.end());
        }
        return true;
    } catch (...) {
        for (int j = 0; j <= cur_layer; ++j) {
            if (layers_[static_cast<size_t>(j)].kind == LayerKind::CONV) continue;
            LayerState& st = states_[static_cast<size_t>(j)];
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

void Lfm3Model::trim_empty_kv_slabs(uint32_t min_keep_slabs) {
    const uint32_t old_slabs = kv_pool_.num_slabs();
    const uint32_t new_slabs = kv_pool_.trim_trailing_empty_slabs(min_keep_slabs);
    if (new_slabs >= old_slabs) return;
    std::vector<id> dead_allocs;
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[static_cast<size_t>(i)].kind == LayerKind::CONV) continue;
        LayerState& st = states_[static_cast<size_t>(i)];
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

void Lfm3Model::sync_page_table_gpu(size_t dirty_from) {
    if (buf_kv_page_table_ == nil) return;
    const size_t n = active_kv_pages_.size();
    if (n == 0u) {
        synced_page_table_.clear();
        return;
    }
    uint32_t* pt = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_kv_page_table_ contents]);
    if (synced_page_table_.size() > n) synced_page_table_.resize(n);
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

void Lfm3Model::use_kv_slab_resources(id enc_id, int layer_idx, bool write) const {
    if (ctx_.supports_residency_set()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LayerState& st = states_[static_cast<size_t>(layer_idx)];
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

bool Lfm3Model::evict_lru_ram_snapshot_for_kv() {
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
        [](const RamSnapshot& s) { return s.valid && !s.page_slots.empty(); },
        has_exclusive_page);
    if (victim == ram_snapshots_.size()) return false;
    if (ram_snapshots_[victim].save_cb != nil) {
        [(id<MTLCommandBuffer>)ram_snapshots_[victim].save_cb waitUntilCompleted];
        ram_snapshots_[victim].save_cb = nil;
    }
    mi::state_bank::discard_and_release_buffer(ram_snapshots_[victim].conv_buf);
    kv_pool_.release_pages(ram_snapshots_[victim].page_slots);
    ram_snapshots_[victim].valid = false;
    return true;
}

void Lfm3Model::prepare_kv_write(int start_pos, int n_tokens, std::vector<RadixKvPool::CowCopyOp>& out_cow_ops) {
    out_cow_ops.clear();
    if (n_tokens <= 0 || num_attn_layers_ == 0) return;
    const int needed = start_pos + n_tokens;
    if (needed > max_seq_len_) {
        throw std::runtime_error("lfm3: sequence length " + std::to_string(needed) +
                                 " exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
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
        throw std::runtime_error("lfm3: paged COW Radix KV pool exhausted (needed=" + std::to_string(needed) + ")");
    }
    sync_page_table_gpu(static_cast<size_t>(first_p));
}

void Lfm3Model::encode_cow_page_copies(id enc_id, const std::vector<RadixKvPool::CowCopyOp>& cow_ops) {
    if (cow_ops.empty() || num_attn_layers_ == 0) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_copy_page_];
    for (const auto& op : cow_ops) {
        if (op.valid_tokens == 0u) continue;
        const KvCopyPageParams cp{
            op.src_packed_id, op.dst_packed_id,
            static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
            op.valid_tokens, static_cast<uint32_t>(kv_bits_), 0u, 0u
        };
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[static_cast<size_t>(i)].kind == LayerKind::CONV) continue;
            use_kv_slab_resources(enc, i, /*write=*/true);
            [enc setBuffer:(id<MTLBuffer>)states_[static_cast<size_t>(i)].buf_slab_table offset:0 atIndex:0];
            [enc setBytes:&cp length:sizeof(cp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), op.valid_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    barrier(enc);
}

void Lfm3Model::collect_keep_warm_buffers() {
    keep_warm_bufs_.clear();
    std::unordered_set<const void*> seen;
    auto add_buf = [&](id b) {
        if (b != nil && seen.insert((__bridge const void*)b).second) {
            keep_warm_bufs_.push_back(b);
        }
    };
    for (id b : store_.mtl_buffers()) add_buf(b);
    for (id b : tile_cache_.mtl_buffers()) add_buf(b);
    for (const auto& st : states_) {
        add_buf(st.conv_state);
        add_buf(st.buf_slab_table);
    }
    add_buf(buf_kv_page_table_);
    add_buf(buf_hidden_);
    add_buf(buf_logits_);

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

void Lfm3Model::reset() {
    pos_ = 0;
    prefill_cancelled_ = false;
    kv_pool_.release_pages(active_kv_pages_);
    synced_page_table_.clear();

    if (num_conv_layers_ > 0) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < num_layers_; ++i) {
                id cs = states_[static_cast<size_t>(i)].conv_state;
                if (cs != nil) {
                    [blit fillBuffer:(id<MTLBuffer>)cs range:NSMakeRange(0, [(id<MTLBuffer>)cs length]) value:0];
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "lfm3 reset");
        }
    }
    if (kv_pool_.total_token_capacity() > 8192u && ram_snapshots_.empty()) {
        trim_empty_kv_slabs(1u);
    }
}

bool Lfm3Model::rewind_to(int target_pos) {
    if (target_pos == pos_) return true;
    if (target_pos == 0) {
        reset();
        return true;
    }
    // Conv layers hold only a rolling window of (L - 1) states; arbitrary rewind requires a snapshot.
    return false;
}

void Lfm3Model::encode_gate_proj(id enc_id, const blocks::Q4MatRef& w, id x_buf, id y_buf, uint32_t M) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (M <= 8u) {
        const Lfm3GateProjParamsHost gp{M, w.out_dim, w.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gate_gemv_];
        bind_buffers(enc, {w.w, w.s, w.b, x_buf, y_buf});
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 4u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const QmmParams qp{M, w.out_dim, w.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gate_smalln_];
        bind_buffers(enc, {w.w, w.s, w.b, x_buf, y_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), ceil_div(M, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

void Lfm3Model::encode_chunk(id enc_id, uint32_t M, uint32_t start_pos,
                             bool compute_logits, bool compute_argmax, bool skip_logits) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D   = static_cast<uint32_t>(hidden_size_);
    const uint32_t Hq  = static_cast<uint32_t>(num_heads_);
    const uint32_t Hkv = static_cast<uint32_t>(num_kv_heads_);
    const uint32_t Dh  = static_cast<uint32_t>(head_dim_);
    const uint32_t V   = static_cast<uint32_t>(vocab_size_);
    const uint32_t gqa = Hq / Hkv;
    const uint32_t qm  = blocks::kv_bits_to_quant_mode(static_cast<uint32_t>(kv_bits_));
    const float scale_log2 = (1.0f / std::sqrt(static_cast<float>(Dh))) * 1.4426950408889634f;
    const float full_neg_log2_theta    = static_cast<float>(-std::log2(full_rope_theta_));
    const float sliding_neg_log2_theta = static_cast<float>(-std::log2(sliding_rope_theta_));

    // 1. Embeddings -> buf_hidden_ (FP32) + L0 operator_norm -> buf_normed_ (FP16).
    if (use_cpu_embed_) {
        const Lfm3NormParamsHost np{M, D, norm_eps_, 1u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
        bind_buffers(enc, {buf_embed_stage_, buf_hidden_, layers_[0].operator_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    } else {
        const EmbedParams ep{M, D, V};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_gpu_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_token_ids_, buf_hidden_});
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D / 8u), 1, 1)];
        barrier(enc);

        const Lfm3NormParamsHost np{M, D, norm_eps_, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
        bind_buffers(enc, {buf_hidden_, buf_hidden_, layers_[0].operator_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    }

    // 2. Transformer / ShortConv decoder layers.
    for (int l = 0; l < num_layers_; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const LayerState& st   = states_[static_cast<size_t>(l)];

        if (lw.kind == LayerKind::CONV) {
            lin_exec_.encode_linear(enc, lw.conv_in_proj, buf_normed_, 0, buf_bcx_, 0, M, /*add_res=*/false);
            barrier(enc);

            const Lfm3ConvParamsHost cp{M, D, static_cast<uint32_t>(conv_L_cache_), lw.conv_bias.valid() ? 1u : 0u};
            const BufferBinding bias_bind = lw.conv_bias.valid() ? BufferBinding(lw.conv_bias) : BufferBinding(buf_dummy_);
            if (M <= 64u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_seq_];
                bind_buffers(enc, {buf_bcx_, lw.conv_weight, bias_bind, st.conv_state, buf_conv_out_f16_});
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);

                lin_exec_.encode_linear(enc, lw.conv_out_proj, buf_conv_out_f16_, 0, buf_branch_out_, 0, M, /*add_res=*/false);
                barrier(enc);
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_prefill_];
                bind_buffers(enc, {buf_bcx_, lw.conv_weight, bias_bind, st.conv_state, buf_conv_out_f16_});
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 64u), ceil_div(M, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier(enc);

                // Update conv_state concurrently with conv_out_proj (disjoint outputs; synced by barrier below).
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_state_tail_];
                bind_buffers(enc, {buf_bcx_, st.conv_state});
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                lin_exec_.encode_linear(enc, lw.conv_out_proj, buf_conv_out_f16_, 0, buf_branch_out_, 0, M, /*add_res=*/false);
                barrier(enc);
            }
        } else {
            const bool is_sliding = (lw.kind == LayerKind::SLIDING_ATTN);
            // Concurrent Q, K, V, and per-head scalar gate projections (all read buf_normed_).
            lin_exec_.encode_linear(enc, lw.q_proj, buf_normed_, 0, buf_q_f32_, 0, M, /*add_res=*/false);
            lin_exec_.encode_linear(enc, lw.k_proj, buf_normed_, 0, buf_k_f32_, 0, M, /*add_res=*/false);
            lin_exec_.encode_linear(enc, lw.v_proj, buf_normed_, 0, buf_v_f32_, 0, M, /*add_res=*/false);
            encode_gate_proj(enc, lw.gate_proj, buf_normed_, buf_gate_f32_, M);
            barrier(enc);

            // Concurrent Q prep (q_norm + LFM3 RoPE) and KV prep (k_norm + LFM3 RoPE + paged KV write).
            const uint32_t rope_angles = is_sliding ? sliding_rope_angles_ : full_rope_angles_;
            const float neg_log2_theta = is_sliding ? sliding_neg_log2_theta : full_neg_log2_theta;

            const Lfm3AttnPrepParamsHost qp{M, Hq, Dh, rope_angles, start_pos, 0u, norm_eps_, neg_log2_theta};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q_prep_];
            bind_buffers(enc, {buf_q_f32_, lw.q_norm});
            [enc setBytes:&qp length:sizeof(qp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            use_kv_slab_resources(enc, l, /*write=*/true);
            const Lfm3AttnPrepParamsHost kvp{M, Hkv, Dh, rope_angles, start_pos, 0u, norm_eps_, neg_log2_theta};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_prep_paged_];
            bind_buffers(enc, {buf_k_f32_, buf_v_f32_, lw.k_norm, st.buf_slab_table, buf_kv_page_table_});
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier(enc);

            // Unified FlashAttention / FlashDecoding (full causal or sliding_window=256).
            const uint32_t kv_len = start_pos + M;
            const uint32_t win_sz = is_sliding ? static_cast<uint32_t>(sliding_window_) : 0u;
            const uint32_t eff_kv = is_sliding ? std::min(kv_len, win_sz + M) : kv_len;
            const uint32_t bq = (Dh == 256u) ? ((M * gqa <= 8u) ? 8u : 24u) : 16u;
            const uint32_t bk = (Dh == 256u) ? 16u : 32u;
            const uint32_t splits = blocks::choose_split_kv(
                eff_kv, M, Hq, Hkv, Dh, qm,
                static_cast<uint32_t>(ctx_.estimated_gpu_cores()),
                ctx_.estimated_bandwidth_gbs(),
                static_cast<uint32_t>(max_split_slots_), bq, bk);

            UnifiedAttnParams up{};
            up.Q_batch           = M;
            up.kv_len            = kv_len;
            up.q_start_pos       = start_pos;
            up.num_splits        = splits;
            up.scale_log2        = scale_log2;
            up.window_size       = win_sz;
            up.sink_tokens       = 0u;
            up.ring_capacity     = 0u;
            up.mask_mode         = 0u;
            up.mask_base_pos     = 0u;
            up.min_q_pos         = start_pos;
            up.max_q_pos         = start_pos + M - 1u;
            up.use_page_table    = 2u; // dense 32-slab paged KV
            up.num_active_pages  = 0u;
            up.page_table_stride = 0u;
            up.num_q_heads       = Hq;
            up.num_kv_heads      = Hkv;
            up.head_dim          = Dh;
            up.flags             = blocks::UATTN_FLAG_OUT_F16;
            up.pad0              = 0u;

            use_kv_slab_resources(enc, l, /*write=*/false);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)attn_exec_.pso_p1()];
            bind_buffers(enc, {
                buf_q_f32_,
                st.buf_slab_table,
                buf_kv_page_table_,
                buf_dummy_,
                buf_dummy_,
                buf_dummy_,
                (splits == 1u) ? buf_attn_out_f16_ : buf_split_o_,
                (splits == 1u) ? buf_dummy_ : buf_split_lse_
            });
            [enc setBytes:&up length:sizeof(up) atIndex:8];
            bind_buffers(enc, {buf_dummy_, buf_dummy_, buf_dummy_, buf_dummy_, buf_dummy_}, 9);
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(M * gqa, bq), Hkv, splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);

            if (splits > 1u) {
                attn_exec_.encode_combine(enc, buf_split_o_, buf_split_lse_, buf_dummy_, buf_attn_out_f16_, up);
                barrier(enc);
            }

            // Per-head scalar sigmoid output gate: attn_out[m, h, :] *= sigmoid(gate[m, h]).
            const Lfm3HeadGateParamsHost hgp{M, Hq, Dh, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_apply_head_gate_];
            bind_buffers(enc, {buf_attn_out_f16_, buf_gate_f32_});
            [enc setBytes:&hgp length:sizeof(hgp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier(enc);

            lin_exec_.encode_linear(enc, lw.o_proj, buf_attn_out_f16_, 0, buf_branch_out_, 0, M, /*add_res=*/false);
            barrier(enc);
        }

        // Sandwich post_operator_norm + residual add + ffn_norm -> buf_normed_.
        {
            const uint32_t flags = (use_sandwich_norm_ ? 2u : 0u) | 4u;
            const Lfm3NormParamsHost np{M, D, norm_eps_, flags};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sandwich_norm_];
            bind_buffers(enc, {buf_branch_out_, buf_hidden_, lw.post_operator_norm, lw.ffn_norm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        }

        // SwiGLU MLP: silu(w1(x)) * w3(x) -> w2.
        lin_exec_.encode_swiglu(enc, lw.w1_gate, lw.w3_up, buf_normed_, 0, buf_mlp_mid_f16_, M);
        barrier(enc);

        const bool used_sk = (M <= 8u && lw.w2_down.in_dim >= 6144u && lw.w2_down.out_dim == D);
        lin_exec_.encode_linear(enc, lw.w2_down, buf_mlp_mid_f16_, 0, buf_branch_out_, 0, M,
                                /*add_res=*/false, buf_sk_part_, D);
        if (!used_sk) {
            barrier(enc);
        }

        // Sandwich post_ffn_norm + residual add + next layer's operator_norm (or final embedding_norm_).
        {
            const bool has_next = (l + 1 < num_layers_);
            const bool do_next  = has_next || compute_logits;
            const TensorView& next_w = has_next ? layers_[static_cast<size_t>(l + 1)].operator_norm : embedding_norm_;
            const uint32_t flags = (use_sandwich_norm_ ? 2u : 0u) | (do_next ? 4u : 0u);
            const Lfm3NormParamsHost np{M, D, norm_eps_, flags};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sandwich_norm_];
            bind_buffers(enc, {buf_branch_out_, buf_hidden_, lw.post_ffn_norm, next_w, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (do_next) {
                barrier(enc);
            }
        }
    }

    // 3. Tied LM head on the last token row (M - 1).
    if (compute_logits) {
        const size_t last_x_off = static_cast<size_t>(M - 1u) * static_cast<size_t>(D) * sizeof(uint16_t);
        const QmmParams hp{1u, V, D, skip_logits ? 1u : 0u};
        uint32_t n_parts = 0u;

        if (lm_head_.has_tile288() && pso_head_t288_max_ != nil) {
            n_parts = ceil_div(V, 32u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_head_t288_max_];
            bind_buffers(enc, {lm_head_.tile, {buf_normed_, last_x_off}, buf_logits_, buf_argmax_parts_});
            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            n_parts = ceil_div(V, 8u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_head_raw_max_];
            bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, {buf_normed_, last_x_off}, buf_logits_, buf_argmax_parts_});
            [enc setBytes:&hp length:sizeof(hp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        if (compute_argmax) {
            barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
            [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
}

void Lfm3Model::run_forward_range(const int* tokens, int n_tokens,
                                  bool want_logits, int* out_argmax, StepStats* stats) {
    if (!tokens || n_tokens <= 0) {
        throw std::invalid_argument("lfm3: forward requires at least one token");
    }
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("lfm3: context would reach " + std::to_string(pos_ + n_tokens) +
                                 " tokens (max_seq_len=" + std::to_string(max_seq_len_) + ")");
    }
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab_size_) {
            throw std::invalid_argument("lfm3: token id " + std::to_string(tokens[i]) + " outside vocabulary");
        }
    }

    prefill_cancelled_ = false;
    service_snapshot_pressure_and_volatility();
    invalidate_ram_snapshots_from(pos_);

    double total_gpu_ms = 0.0;
    int offset = 0;
    while (offset < n_tokens) {
        if (offset > 0 && prefill_cancel_fn_ && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            break;
        }
        const int M = std::min(chunk_size_, n_tokens - offset);
        const bool is_last = (offset + M == n_tokens);
        const bool do_logits = is_last;
        const bool do_argmax = is_last && (out_argmax != nullptr || !want_logits);
        const bool skip_logits = !want_logits;

        std::vector<RadixKvPool::CowCopyOp> cow_ops;
        prepare_kv_write(pos_, M, cow_ops);

        if (use_cpu_embed_) {
            float* dst = reinterpret_cast<float*>([(id<MTLBuffer>)buf_embed_stage_ contents]);
            cpu_embed_.gather_f32(tokens + offset, M, dst);
        } else {
            uint32_t* dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int k = 0; k < M; ++k) dst[k] = static_cast<uint32_t>(tokens[offset + k]);
        }

        const auto tc0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!cow_ops.empty()) {
                encode_cow_page_copies(enc, cow_ops);
            }
            encode_chunk(enc, static_cast<uint32_t>(M), static_cast<uint32_t>(pos_),
                         do_logits, do_argmax, skip_logits);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
                sync_page_table_gpu();
                MetalContext::check_command_buffer(cb, "lfm3 forward");
            }
            const double gpu_dur = (cb.GPUEndTime > cb.GPUStartTime)
                ? ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0)
                : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            total_gpu_ms += gpu_dur;
        }

        kv_pool_.finish_cow_ops(cow_ops);
        if (num_attn_layers_ > 0) {
            kv_pool_.commit_tokens(active_kv_pages_, pos_, tokens + offset, M);
        }
        pos_ += M;
        offset += M;
    }

    if (out_argmax != nullptr && !prefill_cancelled_) {
        const uint32_t* am = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
        *out_argmax = static_cast<int>(am[0]);
    }
    if (stats != nullptr) {
        stats->gpu_ms = total_gpu_ms;
        stats->tokens_processed = offset;
    }
}

const float* Lfm3Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    run_forward_range(tokens, n_tokens, /*want_logits=*/true, out_argmax, stats);
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int Lfm3Model::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    run_forward_range(&token, 1, /*want_logits=*/false, &next_tok, stats);
    return next_tok;
}

void Lfm3Model::service_snapshot_pressure_and_volatility() {
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };
    const uint8_t shed = pending_pressure_shed_.exchange(0u, std::memory_order_acq_rel);
    if (shed >= 2u) {
        clear_ram_snapshots();
        return;
    }
    if (shed == 1u) {
        size_t victim = ram_snapshots_.size();
        for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
            if (!ram_snapshots_[i].valid) continue;
            if (victim == ram_snapshots_.size() ||
                ram_snapshots_[i].pin_priority < ram_snapshots_[victim].pin_priority ||
                (ram_snapshots_[i].pin_priority == ram_snapshots_[victim].pin_priority &&
                 ram_snapshots_[i].last_used_seq < ram_snapshots_[victim].last_used_seq)) {
                victim = i;
            }
        }
        if (victim < ram_snapshots_.size()) {
            if (ram_snapshots_[victim].save_cb != nil) {
                [(id<MTLCommandBuffer>)ram_snapshots_[victim].save_cb waitUntilCompleted];
                ram_snapshots_[victim].save_cb = nil;
            }
            invalidate_slot(ram_snapshots_[victim]);
        }
    }
    for (auto& s : ram_snapshots_) {
        if (!s.valid || s.save_cb == nil) continue;
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
        if (scb.status >= MTLCommandBufferStatusCompleted) {
            if (mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) {
                mi::state_bank::mark_buffer_volatile(s.conv_buf);
            }
        }
    }
}

void Lfm3Model::invalidate_ram_snapshots_from(int write_start_pos) {
    (void)write_start_pos;
    // COW RadixKvPool preserves retained pages untouched; conv_buf is already an independent copy.
}

bool Lfm3Model::save_ram_snapshot(const std::vector<int>& tokens,
                                  const std::vector<uint64_t>& image_hashes,
                                  int pin_priority) {
    if (!image_hashes.empty()) return false;
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    service_snapshot_pressure_and_volatility();
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };

    const size_t cs_bytes = static_cast<size_t>(conv_L_cache_ - 1) * static_cast<size_t>(hidden_size_) * sizeof(float);
    const size_t slot_bytes = static_cast<size_t>(num_conv_layers_) * cs_bytes;
    const size_t max_slots = mi::state_bank::max_snapshot_slots(
        ctx_.recommended_max_working_set_size(), slot_bytes, MAX_RAM_SNAPSHOTS);
    if (max_slots == 0u) return false;

    for (auto& s : ram_snapshots_) {
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position == pos_ && s.tokens == tokens) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            return true;
        }
    }

    const size_t target_idx = mi::state_bank::select_capture_slot(
        ram_snapshots_, max_slots, [](const RamSnapshot& s) { return s.valid; });
    RamSnapshot& slot = ram_snapshots_[target_idx];
    if (slot.save_cb != nil) {
        [(id<MTLCommandBuffer>)slot.save_cb waitUntilCompleted];
        slot.save_cb = nil;
    }

    if (slot_bytes > 0) {
        if (slot.conv_buf != nil &&
            ([(id<MTLBuffer>)slot.conv_buf length] < slot_bytes ||
             !mi::state_bank::pin_buffer_nonvolatile(slot.conv_buf))) {
            mi::state_bank::discard_and_release_buffer(slot.conv_buf);
        }
        if (slot.conv_buf == nil) {
            slot.conv_buf = ctx_.alloc_private(slot_bytes);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[static_cast<size_t>(i)].kind != LayerKind::CONV) continue;
                [blit copyFromBuffer:(id<MTLBuffer>)states_[static_cast<size_t>(i)].conv_state
                        sourceOffset:0
                            toBuffer:(id<MTLBuffer>)slot.conv_buf
                   destinationOffset:off
                                size:cs_bytes];
                off += cs_bytes;
            }
            [blit endEncoding];
            slot.save_cb = cb;
            [cb commit];
        }
    }

    kv_pool_.release_pages(slot.page_slots);
    slot.page_slots = active_kv_pages_;
    kv_pool_.retain_pages(slot.page_slots);
    slot.tokens = tokens;
    slot.position = pos_;
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++ram_snap_seq_;
    slot.valid = true;
    return true;
}

int Lfm3Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                         std::vector<int>& out_tokens,
                                         const std::vector<uint64_t>& target_image_hashes,
                                         std::vector<uint64_t>* out_image_hashes) {
    if (out_image_hashes) out_image_hashes->clear();
    if (!target_image_hashes.empty() || target_tokens.size() <= 1 || ram_snapshots_.empty()) return 0;

    service_snapshot_pressure_and_volatility();
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };

    std::vector<size_t> cands;
    cands.reserve(ram_snapshots_.size());
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        RamSnapshot& s = ram_snapshots_[i];
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (num_attn_layers_ > 0)
            ? ((static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT)
            : 0u;
        if (s.page_slots.size() < need_pages) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        cands.push_back(i);
    }
    if (cands.empty()) return 0;
    mi::state_bank::sort_restore_candidates(ram_snapshots_, cands);

    int best_idx = -1;
    for (size_t idx : cands) {
        RamSnapshot& cand = ram_snapshots_[idx];
        if (!mi::state_bank::wait_and_pin_candidate(cand.save_cb, cand.conv_buf, [&]() { invalidate_slot(cand); })) {
            continue;
        }
        best_idx = static_cast<int>(idx);
        break;
    }
    if (best_idx < 0) return 0;

    RamSnapshot& best = ram_snapshots_[static_cast<size_t>(best_idx)];
    const size_t cs_bytes = static_cast<size_t>(conv_L_cache_ - 1) * static_cast<size_t>(hidden_size_) * sizeof(float);

    if (num_conv_layers_ > 0 && best.conv_buf != nil) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[static_cast<size_t>(i)].kind != LayerKind::CONV) continue;
                [blit copyFromBuffer:(id<MTLBuffer>)best.conv_buf
                        sourceOffset:off
                            toBuffer:(id<MTLBuffer>)states_[static_cast<size_t>(i)].conv_state
                   destinationOffset:0
                                size:cs_bytes];
                off += cs_bytes;
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                mi::state_bank::mark_buffer_volatile(best.conv_buf);
                return 0;
            }
        }
        mi::state_bank::mark_buffer_volatile(best.conv_buf);
    }

    best.last_used_seq = ++ram_snap_seq_;
    out_tokens = best.tokens;

    kv_pool_.release_pages(active_kv_pages_);
    active_kv_pages_ = best.page_slots;
    kv_pool_.retain_pages(active_kv_pages_);
    sync_page_table_gpu();

    pos_ = best.position;
    prefill_cancelled_ = false;
    return best.position;
}

void Lfm3Model::clear_ram_snapshots() {
    for (auto& s : ram_snapshots_) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
    }
    ram_snapshots_.clear();
    if (kv_pool_.total_token_capacity() > 8192u) {
        trim_empty_kv_slabs(1u);
    }
}

void Lfm3Model::keep_warm() {
    if (ctx_.supports_residency_set()) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!keep_warm_bufs_.empty()) {
            std::vector<__unsafe_unretained id<MTLResource>> res;
            res.reserve(keep_warm_bufs_.size());
            for (id b : keep_warm_bufs_) res.push_back((id<MTLBuffer>)b);
            [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
        }
        const uint32_t n = 1u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
        bind_buffers(enc, {buf_hidden_, buf_branch_out_});
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
    }
}

bool Lfm3Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    const size_t cs_bytes  = static_cast<size_t>(conv_L_cache_ - 1) * static_cast<size_t>(hidden_size_) * sizeof(float);
    const size_t cs_pad    = align16_sz(cs_bytes);
    const size_t row_bytes = (kv_bits_ == 16)
        ? (static_cast<size_t>(head_dim_) * 2ull)
        : ((kv_bits_ == 8) ? static_cast<size_t>(head_dim_) : (static_cast<size_t>(head_dim_) >> 1u));
    const size_t kv_tok_bytes = static_cast<size_t>(num_kv_heads_) * row_bytes;
    const size_t sb_tok_bytes = (kv_bits_ < 16)
        ? (static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_ / 64) * 2ull * sizeof(uint16_t))
        : 0ull;

    const size_t kv_plane_bytes = static_cast<size_t>(pos_) * kv_tok_bytes;
    const size_t kv_plane_pad   = align16_sz(kv_plane_bytes);
    const size_t sb_plane_bytes = static_cast<size_t>(pos_) * sb_tok_bytes;
    const size_t sb_plane_pad   = align16_sz(sb_plane_bytes);

    const size_t per_attn_bytes = 2ull * kv_plane_pad + ((kv_bits_ < 16) ? (2ull * sb_plane_pad) : 0ull);
    const size_t total_state = static_cast<size_t>(num_conv_layers_) * cs_pad +
                               static_cast<size_t>(num_attn_layers_) * per_attn_bytes;

    PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE3", 8);
    hdr.model_hash  = compute_model_hash(info_);
    hdr.pos         = static_cast<uint32_t>(pos_);
    hdr.reserved    = MICACHE_FLAG_ALIGNED16;
    hdr.state_bytes = static_cast<uint64_t>(total_state);

    MultimodalCacheMeta meta{0, 0u};
    MicacheV3Ext v3_ext{};
    v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;
    const std::vector<uint64_t> no_imgs;

    state_io::MicacheStreamWriter writer;
    const uint64_t seq = save_tmp_seq_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (!writer.open(path, seq)) return false;

    uint64_t v3_ext_off = 0, state_base_off = 0;
    if (!writer.write_v3_prefix(hdr, tokens, meta, no_imgs, v3_ext, v3_ext_off, state_base_off)) {
        return false;
    }

    const size_t staging_cap = std::max<size_t>(
        4ull << 20,
        std::min<size_t>(state_io::micache_staging_threshold_bytes(ctx_.recommended_max_working_set_size()), 32ull << 20));
    uint64_t file_cursor = state_base_off;

    // 1. Stream all conv_state buffers sequentially via BlitStreamBatcher.
    if (num_conv_layers_ > 0) {
        const size_t conv_stage_sz = std::min(staging_cap, std::max<size_t>(cs_pad, static_cast<size_t>(num_conv_layers_) * cs_pad));
        id conv_stage = ctx_.alloc_shared(conv_stage_sz);
        const uint8_t* sp = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)conv_stage contents]);
        state_io::BlitStreamBatcher batcher(ctx_, (id<MTLBuffer>)conv_stage, sp, conv_stage_sz, writer);
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[static_cast<size_t>(i)].kind != LayerKind::CONV) continue;
            if (!batcher.enqueue(states_[static_cast<size_t>(i)].conv_state, cs_bytes, cs_pad, file_cursor)) {
                return false;
            }
            file_cursor += cs_pad;
        }
        if (!batcher.flush()) return false;
    }

    // 2. Stream paged KV layers in bounded token strips.
    if (num_attn_layers_ > 0) {
        const size_t bytes_per_tok = 2ull * kv_tok_bytes + 2ull * sb_tok_bytes;
        const uint32_t strip_toks = std::max<uint32_t>(
            32u, static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(pos_), staging_cap / std::max<size_t>(1ull, bytes_per_tok))));
        id stage_k  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_v  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_ks = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;
        id stage_vs = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;

        const uint8_t* pk_ptr  = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_k contents]);
        const uint8_t* pv_ptr  = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_v contents]);
        const uint8_t* pks_ptr = (kv_bits_ < 16) ? reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_ks contents]) : nullptr;
        const uint8_t* pvs_ptr = (kv_bits_ < 16) ? reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_vs contents]) : nullptr;

        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[static_cast<size_t>(i)].kind == LayerKind::CONV) continue;
            const uint64_t layer_base = file_cursor;
            const uint64_t off_k  = layer_base;
            const uint64_t off_v  = off_k + kv_plane_pad;
            const uint64_t off_ks = off_v + kv_plane_pad;
            const uint64_t off_vs = off_ks + sb_plane_pad;

            uint32_t done = 0u;
            while (done < static_cast<uint32_t>(pos_)) {
                const uint32_t take = std::min(strip_toks, static_cast<uint32_t>(pos_) - done);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    use_kv_slab_resources(enc, i, /*write=*/false);
                    const KvPagedTransferParams tp{
                        done, take, static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
                        static_cast<uint32_t>(kv_bits_), /*dir=*/0u, /*flat_offset=*/0u, 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_transfer_];
                    bind_buffers(enc, {states_[static_cast<size_t>(i)].buf_slab_table, buf_kv_page_table_,
                                       stage_k, stage_v, stage_ks, stage_vs});
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), take, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;
                }
                const size_t k_chunk = static_cast<size_t>(take) * kv_tok_bytes;
                if (!writer.pwrite_all(pk_ptr, k_chunk, off_k + static_cast<uint64_t>(done) * kv_tok_bytes)) return false;
                if (!writer.pwrite_all(pv_ptr, k_chunk, off_v + static_cast<uint64_t>(done) * kv_tok_bytes)) return false;
                if (kv_bits_ < 16) {
                    const size_t s_chunk = static_cast<size_t>(take) * sb_tok_bytes;
                    if (!writer.pwrite_all(pks_ptr, s_chunk, off_ks + static_cast<uint64_t>(done) * sb_tok_bytes)) return false;
                    if (!writer.pwrite_all(pvs_ptr, s_chunk, off_vs + static_cast<uint64_t>(done) * sb_tok_bytes)) return false;
                }
                done += take;
            }
            if (kv_plane_pad > kv_plane_bytes) {
                const size_t pad = kv_plane_pad - kv_plane_bytes;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_k + kv_plane_bytes)) return false;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_v + kv_plane_bytes)) return false;
            }
            if (kv_bits_ < 16 && sb_plane_pad > sb_plane_bytes) {
                const size_t pad = sb_plane_pad - sb_plane_bytes;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_ks + sb_plane_bytes)) return false;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_vs + sb_plane_bytes)) return false;
            }
            file_cursor += per_attn_bytes;
        }
    }

    return writer.finalize_and_rename(hdr, tokens, meta, no_imgs, v3_ext, v3_ext_off, state_base_off, total_state);
}

bool Lfm3Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    state_io::MicacheMmapReader reader;
    state_io::ParsedMicacheFile pf;
    if (!reader.open_and_parse(path, compute_model_hash(info_), static_cast<uint32_t>(max_seq_len_),
                               /*require_v3=*/true, /*allow_images=*/false, /*log_errors=*/true, pf)) {
        return false;
    }

    const int load_pos = static_cast<int>(pf.hdr.pos);
    const size_t cs_bytes  = static_cast<size_t>(conv_L_cache_ - 1) * static_cast<size_t>(hidden_size_) * sizeof(float);
    const size_t cs_pad    = align16_sz(cs_bytes);
    const size_t row_bytes = (kv_bits_ == 16)
        ? (static_cast<size_t>(head_dim_) * 2ull)
        : ((kv_bits_ == 8) ? static_cast<size_t>(head_dim_) : (static_cast<size_t>(head_dim_) >> 1u));
    const size_t kv_tok_bytes = static_cast<size_t>(num_kv_heads_) * row_bytes;
    const size_t sb_tok_bytes = (kv_bits_ < 16)
        ? (static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_ / 64) * 2ull * sizeof(uint16_t))
        : 0ull;

    const size_t kv_plane_bytes = static_cast<size_t>(load_pos) * kv_tok_bytes;
    const size_t kv_plane_pad   = align16_sz(kv_plane_bytes);
    const size_t sb_plane_bytes = static_cast<size_t>(load_pos) * sb_tok_bytes;
    const size_t sb_plane_pad   = align16_sz(sb_plane_bytes);
    const size_t per_attn_bytes = 2ull * kv_plane_pad + ((kv_bits_ < 16) ? (2ull * sb_plane_pad) : 0ull);
    const size_t expected_state = static_cast<size_t>(num_conv_layers_) * cs_pad +
                                  static_cast<size_t>(num_attn_layers_) * per_attn_bytes;
    if (pf.hdr.state_bytes != expected_state) return false;

    std::vector<int> loaded_tokens(static_cast<size_t>(load_pos));
    std::memcpy(loaded_tokens.data(), reader.data() + sizeof(PrefixCacheHeader), pf.tok_bytes);

    reset();
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    try {
        prepare_kv_write(0, load_pos, cow_ops);
    } catch (...) {
        reset();
        return false;
    }

    const uint8_t* state_ptr = reader.data() + pf.data_off;
    size_t cursor = 0;

    // 1. Restore conv_state buffers.
    if (num_conv_layers_ > 0) {
        const size_t conv_total = static_cast<size_t>(num_conv_layers_) * cs_bytes;
        id stage = ctx_.alloc_shared(conv_total);
        uint8_t* sp = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage contents]);
        size_t s_off = 0;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[static_cast<size_t>(i)].kind != LayerKind::CONV) continue;
            std::memcpy(sp + s_off, state_ptr + cursor, cs_bytes);
            s_off += cs_bytes;
            cursor += cs_pad;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t b_off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[static_cast<size_t>(i)].kind != LayerKind::CONV) continue;
                [blit copyFromBuffer:(id<MTLBuffer>)stage
                        sourceOffset:b_off
                            toBuffer:(id<MTLBuffer>)states_[static_cast<size_t>(i)].conv_state
                   destinationOffset:0
                                size:cs_bytes];
                b_off += cs_bytes;
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                reset();
                return false;
            }
        }
    }

    // 2. Restore paged KV layers in bounded token strips.
    if (num_attn_layers_ > 0) {
        const size_t staging_cap = 16ull << 20;
        const size_t bytes_per_tok = 2ull * kv_tok_bytes + 2ull * sb_tok_bytes;
        const uint32_t strip_toks = std::max<uint32_t>(
            32u, static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(load_pos), staging_cap / std::max<size_t>(1ull, bytes_per_tok))));
        id stage_k  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_v  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_ks = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;
        id stage_vs = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;

        uint8_t* pk_ptr  = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_k contents]);
        uint8_t* pv_ptr  = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_v contents]);
        uint8_t* pks_ptr = (kv_bits_ < 16) ? reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_ks contents]) : nullptr;
        uint8_t* pvs_ptr = (kv_bits_ < 16) ? reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_vs contents]) : nullptr;

        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[static_cast<size_t>(i)].kind == LayerKind::CONV) continue;
            const uint8_t* fk_base  = state_ptr + cursor;
            const uint8_t* fv_base  = fk_base + kv_plane_pad;
            const uint8_t* fks_base = fv_base + kv_plane_pad;
            const uint8_t* fvs_base = fks_base + sb_plane_pad;

            uint32_t done = 0u;
            while (done < static_cast<uint32_t>(load_pos)) {
                const uint32_t take = std::min(strip_toks, static_cast<uint32_t>(load_pos) - done);
                const size_t k_chunk = static_cast<size_t>(take) * kv_tok_bytes;
                std::memcpy(pk_ptr, fk_base + static_cast<size_t>(done) * kv_tok_bytes, k_chunk);
                std::memcpy(pv_ptr, fv_base + static_cast<size_t>(done) * kv_tok_bytes, k_chunk);
                if (kv_bits_ < 16) {
                    const size_t s_chunk = static_cast<size_t>(take) * sb_tok_bytes;
                    std::memcpy(pks_ptr, fks_base + static_cast<size_t>(done) * sb_tok_bytes, s_chunk);
                    std::memcpy(pvs_ptr, fvs_base + static_cast<size_t>(done) * sb_tok_bytes, s_chunk);
                }
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    use_kv_slab_resources(enc, i, /*write=*/true);
                    const KvPagedTransferParams tp{
                        done, take, static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
                        static_cast<uint32_t>(kv_bits_), /*dir=*/1u, /*flat_offset=*/0u, 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_transfer_];
                    bind_buffers(enc, {states_[static_cast<size_t>(i)].buf_slab_table, buf_kv_page_table_,
                                       stage_k, stage_v, stage_ks, stage_vs});
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), take, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                        reset();
                        return false;
                    }
                }
                done += take;
            }
            cursor += per_attn_bytes;
        }
        kv_pool_.finish_cow_ops(cow_ops);
        kv_pool_.commit_tokens(active_kv_pages_, 0, loaded_tokens.data(), load_pos);
    }

    pos_ = load_pos;
    prefill_cancelled_ = false;
    out_tokens = std::move(loaded_tokens);
    return true;
}

} // namespace mi
