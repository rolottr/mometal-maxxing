#pragma once

#include "attn_exec.hpp"
#include "linear_exec.hpp"
#include "metal_arena.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "radix_kv.hpp"
#include "safetensors.hpp"
#include "tile_cache.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mi {

class Lfm3Model final : public Model {
public:
    static constexpr int kDefaultMaxContext = 32768;

    Lfm3Model(MetalContext& ctx, const std::string& model_dir,
              int max_seq_len = kDefaultMaxContext, int kv_bits = 16);
    ~Lfm3Model() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    bool rewind_to(int target_pos) override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr,
                         StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override;

    bool save_ram_snapshot(const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes = {},
                           int pin_priority = 0) override;
    int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                  std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& target_image_hashes = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override;
    void clear_ram_snapshots() override;

    void keep_warm() override;
    void set_prefill_cancel_check(std::function<bool()> fn) override { prefill_cancel_fn_ = std::move(fn); }
    bool was_prefill_cancelled() const override { return prefill_cancelled_; }

private:
    enum class LayerKind : uint8_t {
        CONV = 0,
        FULL_ATTN = 1,
        SLIDING_ATTN = 2
    };

    struct LayerWeights {
        LayerKind kind = LayerKind::CONV;

        TensorView operator_norm;
        TensorView post_operator_norm;
        TensorView ffn_norm;
        TensorView post_ffn_norm;

        // Short depthwise conv1d
        blocks::Q4MatRef conv_in_proj;
        blocks::Q4MatRef conv_out_proj;
        TensorView conv_weight; // BF16 [D, L, 1] or [D, 1, L]
        TensorView conv_bias;   // optional BF16 [D]

        // GQA attention (full or sliding)
        blocks::Q4MatRef q_proj;
        blocks::Q4MatRef k_proj;
        blocks::Q4MatRef v_proj;
        blocks::Q4MatRef o_proj;
        blocks::Q4MatRef gate_proj; // [Hq, D] per-head scalar sigmoid gate
        TensorView q_norm;
        TensorView k_norm;

        // SwiGLU MLP
        blocks::Q4MatRef w1_gate;
        blocks::Q4MatRef w3_up;
        blocks::Q4MatRef w2_down;
    };

    struct alignas(8) KvSlabTableHost {
        uint64_t k_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t v_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t ks_slab[RadixKvPool::MAX_SLABS] = {};
        uint64_t vs_slab[RadixKvPool::MAX_SLABS] = {};
    };

    struct LayerState {
        id conv_state = nil; // private f32 [conv_L - 1, D] (conv layers only)

        // 32-slab paged COW KV cache (attention layers only)
        id k_slabs[RadixKvPool::MAX_SLABS]  = {};
        id v_slabs[RadixKvPool::MAX_SLABS]  = {};
        id ks_slabs[RadixKvPool::MAX_SLABS] = {};
        id vs_slabs[RadixKvPool::MAX_SLABS] = {};
        KvSlabTableHost slab_table{};
        id buf_slab_table = nil;
    };

    struct RamSnapshot {
        std::vector<int> tokens;
        std::vector<uint32_t> page_slots;
        int position = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        bool valid = false;
        id conv_buf = nil; // private buffer storing all conv layers' conv_state
        id save_cb = nil;
    };

    MetalContext& ctx_;
    SafetensorsStore store_;
    TileQ4Cache tile_cache_;
    CpuMmapQ4Weight cpu_embed_;
    bool use_cpu_embed_ = false;
    ModelInfo info_;

    // Hyperparameters
    int hidden_size_ = 2048;
    int intermediate_size_ = 7680;
    int num_layers_ = 24;
    int vocab_size_ = 128000;
    int num_heads_ = 16;
    int num_kv_heads_ = 4;
    int head_dim_ = 128;
    float norm_eps_ = 1e-5f;
    bool use_sandwich_norm_ = true;
    int conv_L_cache_ = 7;
    bool conv_bias_ = false;
    int sliding_window_ = 256;
    bool tie_word_embeddings_ = true;

    double full_rope_theta_ = 1000000.0;
    uint32_t full_rope_angles_ = 32u;
    double sliding_rope_theta_ = 10000.0;
    uint32_t sliding_rope_angles_ = 64u;

    int max_seq_len_ = kDefaultMaxContext;
    int kv_bits_ = 16;
    int chunk_size_ = 512;
    size_t max_split_slots_ = 32768u;
    int pos_ = 0;
    int num_conv_layers_ = 0;
    int num_attn_layers_ = 0;
    std::vector<LayerKind> layer_kinds_;

    // Weights & per-layer state
    blocks::Q4MatRef embed_tokens_;
    TensorView embedding_norm_;
    blocks::Q4MatRef lm_head_;
    std::vector<LayerWeights> layers_;
    std::vector<LayerState> states_;

    // Paged COW KV pool
    RadixKvPool kv_pool_;
    std::vector<uint32_t> active_kv_pages_;
    std::vector<uint32_t> synced_page_table_;
    id buf_kv_page_table_ = nil;

    // Shared execution blocks
    blocks::LinearExec lin_exec_;
    blocks::AttnExec attn_exec_;

    // LFM3 + shared utility pipelines
    id pso_embed_gpu_       = nil;
    id pso_embed_norm_f16_  = nil;
    id pso_sandwich_norm_   = nil;
    id pso_conv_seq_        = nil;
    id pso_conv_prefill_    = nil;
    id pso_conv_state_tail_ = nil;
    id pso_gate_gemv_       = nil;
    id pso_gate_smalln_     = nil;
    id pso_q_prep_          = nil;
    id pso_kv_prep_paged_   = nil;
    id pso_apply_head_gate_ = nil;
    id pso_head_t288_max_   = nil;
    id pso_head_raw_max_    = nil;
    id pso_argmax2_         = nil;
    id pso_kv_copy_page_    = nil;
    id pso_kv_transfer_     = nil;
    id pso_copy_            = nil;

    // Scratch buffers
    PlacementArena scratch_arena_;
    id buf_hidden_        = nil;
    id buf_normed_        = nil;
    id buf_branch_out_    = nil;
    id buf_bcx_           = nil;
    id buf_conv_out_f16_  = nil;
    id buf_q_f32_         = nil;
    id buf_k_f32_         = nil;
    id buf_v_f32_         = nil;
    id buf_gate_f32_      = nil;
    id buf_attn_out_f16_  = nil;
    id buf_split_o_       = nil;
    id buf_split_lse_     = nil;
    id buf_mlp_mid_f16_   = nil;
    id buf_sk_part_       = nil;
    id buf_argmax_parts_  = nil;
    id buf_dummy_         = nil;

    id buf_embed_stage_   = nil;
    id buf_token_ids_     = nil;
    id buf_logits_        = nil;
    id buf_argmax_out_    = nil;

    // Residency & RAM snapshot ring
    std::vector<id> keep_warm_bufs_;
    std::vector<id> resident_slab_bufs_;
    static constexpr size_t MAX_RAM_SNAPSHOTS = 6u;
    std::vector<RamSnapshot> ram_snapshots_;
    uint64_t ram_snap_seq_ = 0;
    uint64_t mem_shedder_id_ = 0;
    std::atomic<uint8_t> pending_pressure_shed_{0};
    std::atomic<uint64_t> save_tmp_seq_{0};
    std::function<bool()> prefill_cancel_fn_;
    bool prefill_cancelled_ = false;

    blocks::Q4MatRef load_q4(const std::string& prefix, int expect_out = 0, int expect_in = 0) const;
    blocks::Q4MatRef load_q4_or_tile(const std::string& tkey, const std::string& prefix,
                                     int expect_out = 0, int expect_in = 0) const;

    bool alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages);
    void trim_empty_kv_slabs(uint32_t min_keep_slabs = 1u);
    void sync_page_table_gpu(size_t dirty_from = 0);
    void use_kv_slab_resources(id enc, int layer_idx, bool write) const;
    void prepare_kv_write(int start_pos, int n_tokens, std::vector<RadixKvPool::CowCopyOp>& out_cow_ops);
    void encode_cow_page_copies(id enc, const std::vector<RadixKvPool::CowCopyOp>& cow_ops);
    bool evict_lru_ram_snapshot_for_kv();
    void service_snapshot_pressure_and_volatility();
    void invalidate_ram_snapshots_from(int write_start_pos);
    void collect_keep_warm_buffers();

    void encode_gate_proj(id enc, const blocks::Q4MatRef& w, id x_buf, id y_buf, uint32_t M) const;
    void encode_chunk(id enc, uint32_t M, uint32_t start_pos,
                      bool compute_logits, bool compute_argmax, bool skip_logits) const;
    void run_forward_range(const int* tokens, int n_tokens,
                           bool want_logits, int* out_argmax, StepStats* stats);
};

} // namespace mi
