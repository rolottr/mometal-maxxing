#pragma once

#include "kgen.hpp"
#include "kgen_attn_rest.hpp"
#include "kgen_dflash.hpp"

#include "ane_mlp.hpp"
#include "ane_share.hpp"
#include "dflash.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "radix_kv.hpp"
#include "safetensors.hpp"
#include "suffix_cache.hpp"
#include "vision.hpp"
#include "wide_dag.hpp"

#include <atomic>
#include <chrono>
#include <climits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace mi {

struct FullAttnParams;
struct Json;
struct QuestParams;

class Qwen38Model : public Model {
public:
    Qwen38Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len = 8192,
                const std::string& mtp_dir = "", int mtp_depth = 5, bool enable_pld = true,
                const std::string& ane_models_dir = "auto", const std::string& ane_tag = "auto",
                int kv_bits = 8, int ane_share_layers = 0, int sparse_kv_budget = 0,
                const std::string& dflash_dir = "", int ane_rows = 256,
                bool ane_conv4d = true, bool ane_share_explicit = false);
    ~Qwen38Model() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool has_mtp() const override { return mtp_loaded_ || dflash_loaded_; }
    bool has_dflash() const override { return dflash_loaded_; }
    spec::SpecCapabilities spec_capabilities() const override {
        return spec::SpecCapabilities::qwen38(dflash_loaded_, mtp_loaded_);
    }
    int mtp_depth() const override {
        return dflash_loaded_ ? (dflash_->config().block_size - 1) : (mtp_loaded_ ? mtp_depth_ : 0);
    }
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    bool supports_mtp_sampled() const override { return mtp_loaded_ || dflash_loaded_; }
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;

    bool has_vision() const override { return vision_ && vision_->ready(); }
    int image_token_id() const override { return image_token_id_; }
    EncodedImage encode_image_url(const std::string& url) override;
    int count_image_tokens_url(const std::string& url) const override;
    const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr
    ) override;

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override {
        return save_state_to_file(path, tokens, {});
    }
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override {
        std::vector<uint64_t> ignored;
        return load_state_from_file(path, out_tokens, ignored);
    }
    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                            const std::vector<uint64_t>& image_hashes) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                              std::vector<uint64_t>& out_image_hashes) override;
    bool save_ram_snapshot(const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes = {},
                           int pin_priority = 0) override;
    int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                  std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& target_image_hashes = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override;
    void clear_ram_snapshots() override;
    void wait_pending_save() override;
    bool has_pending_save() const override { return save_in_flight_.load(std::memory_order_acquire); }
    void keep_warm() override;
    void set_prefill_cancel_check(std::function<bool()> fn) override { prefill_cancel_fn_ = std::move(fn); }
    bool was_prefill_cancelled() const override { return prefill_cancelled_; }
    void set_max_spec_tokens(int max_tokens) override { max_spec_tokens_ = max_tokens; }
    void add_suffix_corpus(const int* tokens, int n_tokens) override;
    // Estimated target verification latency T(M) in milliseconds, used by the tree planners.
    double estimate_verify_ms(int M, bool is_wide = true) const;

private:
    struct Q4Weight {
        TensorView w;
        TensorView s;
        TensorView b;
        uint32_t out_dim = 0;
        uint32_t in_dim = 0;
    };

    struct LayerWeights {
        bool is_linear = true;
        TensorView input_norm;
        TensorView post_attn_norm;

        // Linear attention (GatedDeltaNet)
        Q4Weight in_proj_qkv;
        Q4Weight in_proj_z;
        Q4Weight in_proj_b;
        Q4Weight in_proj_a;
        Q4Weight out_proj;
        TensorView conv1d_w;
        TensorView A_log;
        TensorView dt_bias;
        TensorView gdn_norm;

        // Full attention (GQA + gate + partial RoPE)
        Q4Weight q_proj;
        Q4Weight k_proj;
        Q4Weight v_proj;
        Q4Weight o_proj;
        TensorView q_norm;
        TensorView k_norm;

        // Dense SwiGLU MLP
        Q4Weight gate_proj;
        Q4Weight up_proj;
        Q4Weight down_proj;
        int ane_share_idx = -1;
        TensorView post_attn_norm_share;
    };

    struct alignas(8) KvSlabTableHost {
        uint64_t k_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t v_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t ks_slab[RadixKvPool::MAX_SLABS] = {};
        uint64_t vs_slab[RadixKvPool::MAX_SLABS] = {};
    };

    struct LayerState {
        // Linear attention state
        id conv_state = nil; // f32 [3, conv_dim]
        id ssm_state = nil;  // bf16 [Hv, Dv, Dk]
        // Paged copy-on-write KV slabs, at most RadixKvPool::MAX_SLABS. Growth adds a slab and copies no pages.
        id k_slabs[RadixKvPool::MAX_SLABS]  = {};
        id v_slabs[RadixKvPool::MAX_SLABS]  = {};
        id ks_slabs[RadixKvPool::MAX_SLABS] = {};
        id vs_slabs[RadixKvPool::MAX_SLABS] = {};
        KvSlabTableHost slab_table{};
        id buf_slab_table = nil; // shared KvSlabTableHost buffer, 512 bytes
        // Quest block-sparse K min/max bounds, allocated only when sparse_kv_budget_ > 0.
        id k_bounds = nil;   // half2 [max_pages, Hkv, D] (k_min, k_max) per logical 32-token page
        int quest_built_pages = 0;
    };

    struct MtpWeights {
        Q4Weight fc;
        TensorView pre_fc_norm_embedding;
        TensorView pre_fc_norm_hidden;
        LayerWeights layer; // 1 full-attention decoder layer
        TensorView norm;
    };

    MetalContext& ctx_;
    SafetensorsStore store_;
    SafetensorsStore mtp_store_;
    SafetensorsStore embed_store_; // Separate store for embed_tokens, used when the table must be a Metal buffer
    CpuMmapQ4Weight cpu_embed_;    // CPU lookup in the mmapped Q4 table, used when no GPU path needs embed_tokens
    bool use_cpu_embed_ = false;
    ModelInfo info_;

    // Hyperparameters
    int hidden_size_ = 5120;
    int intermediate_size_ = 17408;
    int num_layers_ = 64;
    int vocab_size_ = 248320;
    int full_attn_interval_ = 4;
    int num_heads_ = 24;
    int num_kv_heads_ = 4;
    int head_dim_ = 256;
    int rotary_dim_ = 64;
    float rope_theta_ = 10000000.0f;
    float rms_eps_ = 1e-6f;
    int lin_num_k_heads_ = 16;
    int lin_num_v_heads_ = 48;
    int lin_head_k_dim_ = 128;
    int lin_head_v_dim_ = 128;
    int lin_conv_dim_ = 10240;
    int max_seq_len_ = 8192;
    int kv_cap_ = 0; // KV capacity in tokens, grown on demand up to max_seq_len_
    int kv_bits_ = 8; // 16 (FP16), 8 (Q8_G64), or 4 (Q4_G64)
    int mtp_kv_bits_ = 4; // KV bits of the 1-layer MTP drafter, independent of kv_bits_
    int sparse_kv_budget_ = 0; // Quest block-sparse decode budget in tokens (0 = dense attention)
    static constexpr uint32_t QUEST_PAGE_SIZE = 32u;
    static constexpr uint32_t QUEST_SINK_PAGES = 4u;        // 128 sink tokens
    static constexpr uint32_t QUEST_RECENT_PAGES = 64u;     // 2048 recent tokens, always attended
    static constexpr uint32_t QUEST_MAX_ACTIVE_PAGES = 1024u;
    static constexpr uint32_t QUEST_SCORE_STRIDE = 8192u;   // pages per score row: 262k tokens of context
    int chunk_size_ = 512;
    int ane_min_ = 176;
    int pos_ = 0;
    int rope_delta_ = 0;
    int image_token_id_ = 248056;
    uint32_t special_tok_lo_ = 248000u;
    std::vector<uint32_t> special_tok_ids_;

    // Model weights and state
    Q4Weight embed_tokens_;
    TensorView final_norm_;
    Q4Weight lm_head_;
    std::vector<LayerWeights> layers_;
    std::vector<LayerState> states_;

    // MTP drafter state and prompt-lookup drafting (PLD)
    static constexpr int MAX_VERIFY = 8;
    static constexpr uint32_t FAST_DRAFT_VOCAB = 32768u;
    static constexpr uint32_t MED_DRAFT_VOCAB  = 65536u;
    static constexpr uint32_t HI_DRAFT_VOCAB   = 151936u;
    static constexpr uint32_t MAX_DRAFT_ROW_MAP = 160128u;
    uint32_t draft_row_map_cap_ = MAX_DRAFT_ROW_MAP;
    bool mtp_loaded_ = false;
    bool pld_enabled_ = true;
    int mtp_depth_ = 5;           // base draft depth (1..7)
    float mtp_alpha_ema_ = 0.72f; // EMA of the MTP acceptance rate
    uint32_t draft_vocab_size_ = FAST_DRAFT_VOCAB;
    uint32_t draft_miss_mask_ = 0u; // 16-bit sliding window of out-of-range bonus tokens
    // Row map that restricts the draft lm_head to a subset of vocabulary rows; no weights are duplicated.
    uint32_t draft_vbase_ = 24576u;
    uint32_t draft_base_count_ = 0u;
    uint32_t draft_row_count_ = 0u;
    id buf_draft_row_map_ = nil; // shared uint32 [draft_row_map_cap_]
    std::vector<uint8_t> draft_in_map_;
    // BitScreen draft lm_head: a 1-bit sign(W) x 3-bitplane(X) pre-filter, then a Q4 rescore of the top 256.
    bool     bs_enabled_ = false;
    uint32_t bs_vocab_ = 0u;
    uint32_t bs_extra_base_ = 0u;
    uint32_t bs_extra_count_ = 0u;
    std::vector<uint8_t> bs_in_extra_;
    id buf_bs_w_        = nil; // private uint [bs_vocab, hidden_size/32], rows interleaved with stride 2048
    id buf_bs_meta_     = nil; // private float2 [bs_vocab]
    id buf_bs_xbp_      = nil; // private uint [8, 3, hidden_size/32]
    id buf_bs_xpc_      = nil; // private float [8]
    id buf_bs_top2_     = nil; // private ArgmaxOut [8, 4096]: top-2 of each of 2048 simdgroups per row
    id buf_bs_cands_    = nil; // private uint [8, 256]
    id buf_bs_cand_cnt_ = nil; // private uint [8]
    id buf_bs_extra_    = nil; // shared uint [128]: special and session token IDs >= bs_vocab
    int mtp_pos_ = 0;
    bool mtp_seeded_ = false;
    std::vector<int> token_history_;
    std::vector<uint8_t> seen_tok_mask_;
    id buf_seen_tok_mask_ = nil; // shared uint8 [vocab_size], mirrors seen_tok_mask_ for the GPU DFlash selector
    static constexpr uint32_t HIER_MIN_M = 256u;
    size_t max_split_slots_ = 49152ull;
    SuffixCache suffix_cache_;
    MtpWeights mtp_;
    id mtp_k_cache_ = nil;        // [kv_cap_, Hkv, head_dim] at mtp_kv_bits_ per element
    id mtp_v_cache_ = nil;        // [kv_cap_, Hkv, head_dim] at mtp_kv_bits_ per element
    id mtp_k_sb_ = nil;           // half2 [kv_cap_, Hkv, head_dim/64] when mtp_kv_bits_ < 16
    id mtp_v_sb_ = nil;           // half2 [kv_cap_, Hkv, head_dim/64] when mtp_kv_bits_ < 16
    id buf_mtp_seed_hid_ = nil;   // private f32 [16, hidden]
    id buf_mtp_last_hid_ = nil;   // private f32 [hidden]: last final-normed target hidden
    id buf_mtp_verify_hid_ = nil; // private f32 [16, hidden]
    id buf_mtp_in_hid_ = nil;     // private f32 [c_attn_ + 1, hidden]
    id buf_mtp_logits_ = nil;     // shared f32 [16, vocab_size]: verify batch logits
    id buf_mtp_argmax_ = nil;     // shared uint32 [16]
    id buf_mtp_sync_ids_ = nil;   // shared int [MAX_VERIFY + 10]: token ids for the deferred sync
    // GPU verify candidate compaction and sampled MTP draft distributions
    static constexpr uint32_t MAX_VERIFY_CANDS = 4096u;
    id buf_verify_row_max_ = nil; // private f32 [16]
    id buf_verify_cands_ = nil;   // shared LogitCand [16, MAX_VERIFY_CANDS]
    id buf_verify_cnt_ = nil;     // shared uint32 [16]
    id buf_draft_dists_ = nil;    // shared DraftDist [16]
    // Deferred MTP sync state: a round's sync is encoded into the next round's command buffer.
    bool pending_sync_ = false;
    int  pending_replay_m_ = 0;
    bool pending_seed_first_ = false;
    int  pending_mtp_pos_ = 0;
    int  pending_feed_count_ = 0;
    int  pending_feed_off_ = 0;
    int  pending_feed_tokens_[MAX_VERIFY + 10] = {};
    // Speculative tree: up to 16 nodes and 4 simultaneous GDN fork checkpoints.
    struct TreeParams {
        uint32_t is_tree = 0;
        uint32_t n_nodes = 0;
        uint32_t mask_base_pos = 0;
        uint32_t pad0 = 0;
        uint32_t mask[16] = {};
        uint32_t depth[16] = {};
        int32_t  parent[16] = {};
        int32_t  gdn_load[16] = {};
        int32_t  gdn_save[16] = {};
    };
    bool     pending_path_noncontig_ = false;
    int      pending_kv_pre_pos_ = 0;
    uint32_t pending_path_len_ = 0;
    uint32_t pending_path_[16] = {};
    int      pending_win_tokens_[16] = {};
    TreeParams cur_tree_{};
    id buf_tree_params_        = nil; // shared TreeParams buffer, filled after the verify pass that reads it is encoded
    id buf_gdn_tree_wy_params_ = nil; // shared GdnTreeWyParams buffer (112 bytes), same use for the Tree-WY verify
    id buf_dag_masks_          = nil; // shared uint32 [192, 8]: one mask row per DAG node, for the attention kernels
    float ema_cb2_ms_   = 0.0f;  // EMA of GPU ms of the non-attention part of MTP tree verify
    int last_t7_m_ = 0;
    bool last_t7_tree_ = false;
    static TreeParams make_tree_params(const int* parents, int n_nodes, uint32_t mask_base_pos = 0);
    // Two alternating sets of record buffers, read by the deferred GDN replay and the Tree-WY rank-L commit.
    std::vector<int> lin_layer_index_; // layer_idx -> compact linear layer index [0..num_lin_layers_-1] (or -1)
    int num_lin_layers_ = 0;
    std::vector<id> rec_qkv_[2]; // f32 [16, conv_dim] per linear layer
    std::vector<id> rec_a_[2];   // f32 [16, Hv] per linear layer
    std::vector<id> rec_b_[2];   // f32 [16, Hv] per linear layer
    id buf_rec_wy_k_[2]     = {nil, nil}; // packed private f32 [num_lin, 8, Hk, Dk] for the Tree-WY rank-L commit
    id buf_rec_wy_u_[2]     = {nil, nil}; // packed private f32 [num_lin, 8, Hv, Dv] for the Tree-WY rank-L commit
    id buf_rec_wy_gamma_[2] = {nil, nil}; // packed private float2 [num_lin, 8, Hv] for the Tree-WY rank-L commit
    size_t rec_wy_k_stride_     = 0;
    size_t rec_wy_u_stride_     = 0;
    size_t rec_wy_gamma_stride_ = 0;
    bool rec_slot_used_wy_[2]   = {false, false};
    int rec_slot_ = 0;           // slot holding the last recorded verify round's projections
    uint32_t gdn_sr_step_ = 0u;  // monotonic salt for stochastic rounding of BF16 state in WY commits

    // Scratch for the chunkwise WY GDN prefill, allocated on the first prefill with M >= 128.
    id buf_gdn_wy_scratch_ = nil;
    uint32_t gdn_wy_cap_chunks_ = 0u;
    size_t gdn_wy_off_W_      = 0;
    size_t gdn_wy_off_Utilde_ = 0;
    size_t gdn_wy_off_M_      = 0;
    size_t gdn_wy_off_decay_  = 0;

    // DFlash 2 block-diffusion speculative drafter, active when --dflash <dir> is given.
    std::unique_ptr<DFlashEngine> dflash_;
    bool dflash_loaded_ = false;
    bool df_use_1cb_ = false;    // draft, candidate selection and verify run in one command buffer
    uint32_t df_sel_top_k_ = 32u; // K of the streaming lm_head top-K
    int df_kv_len_ = 0;
    int df_ring_valid_from_ = 0; // lowest position with valid K/V in the DFlash rings (sink_tokens when mask_mode == 2)
    int df_pending_commit_ = 0;
    int df_pending_pos_ = 0;
    size_t c_attn_ = 512;
    size_t df_cap_rows_ = 0;
    std::vector<id> df_k_cache_; // private half [Hkv, sliding_window, D] per DFlash layer
    std::vector<id> df_v_cache_; // private half [Hkv, sliding_window, D] per DFlash layer
    id buf_df_capture_   = nil;  // private half [df_cap_rows_, num_targets * hidden_size]
    id buf_df_ids_       = nil;  // shared int [block_size]
    id buf_df_h_         = nil;  // shared float [block_size, hidden_size]
    id buf_df_x_         = nil;  // private half [block_size, hidden_size]
    id buf_df_x2_        = nil;  // private half [block_size, hidden_size]
    id buf_df_dyn_       = nil;  // private float [block_size, 2 * kernel_size * (H / group_size)]
    id buf_df_o_         = nil;  // private float [block_size, hidden_size]
    id buf_df_q_h_       = nil;  // private half [Hq, 8, D]
    id buf_df_kn_        = nil;  // private half [Hkv, block_size, D]
    id buf_df_vn_        = nil;  // private half [Hkv, block_size, D]
    id buf_df_attn_out_  = nil;  // private half [block_size, Hq * D]
    id buf_df_topk_part_ = nil;  // private LogitCand [P, num_chunks, K]
    id buf_df_topk_out_  = nil;  // shared LogitCand [P * K]
    id buf_df_sel_h_     = nil;  // shared half [P * selector_rank]
    std::vector<float> df_mask_embed_; // MASK token embedding, gathered once when use_cpu_embed_ is set

    // Copy-on-write pool of 32-token KV pages, and the RAM snapshot list (at most MAX_RAM_SNAPSHOTS).
    RadixKvPool kv_pool_;
    std::vector<uint32_t> active_kv_pages_;   // logical page -> RadixKvPool slot
    std::vector<uint32_t> synced_page_table_; // packed ids last synced to buf_kv_page_table_; only changes are written
    id buf_kv_page_table_ = nil;              // shared uint32 [max_pages] packed (slab<<16 | page_in_slab)
    uint64_t active_img_sig_ = 0u;
    std::vector<uint64_t> active_image_hashes_;

    static constexpr size_t MAX_RAM_SNAPSHOTS = 6u;
    struct RamSnapshot {
        std::vector<int> tokens;
        std::vector<uint64_t> image_hashes;
        std::vector<uint32_t> page_slots; // retained RadixKvPool page slots: references only, no KV copy
        uint64_t img_sig = 0u;
        int position = 0;
        int rope_delta = 0;
        int mtp_pos = 0;
        int df_kv_len = 0;
        int df_ring_valid_from = 0;
        bool has_df_ring = false;
        uint64_t df_ring_epoch = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        bool kv_valid = false;
        id gdn_buf = nil; // private buffer: all linear layers' conv_state and ssm_state (+ mtp_last_hid, DFlash rings)
        id save_cb = nil; // command buffer of the save blit; restore checks it and a failed blit invalidates the slot
    };
    std::vector<RamSnapshot> ram_snapshots_;
    uint64_t ram_snap_seq_ = 0;
    uint64_t mem_shedder_id_ = 0;
    std::atomic<uint8_t> pending_pressure_shed_{0};
    void service_snapshot_pressure_and_volatility();
    uint64_t df_ring_epoch_ = 1;
    int df_ring_max_written_ = 0;

    // Time of the last ANE warm-up, used to throttle keep_warm().
    std::chrono::steady_clock::time_point last_ane_warm_{};
    bool has_ane_warm_ = false;

    // Suffix-cache continuation carried across rounds, DFlash throttle state and GPU time EMAs.
    int   df_suffix_buf_[SuffixBranch::MAX_CONT] = {};
    int   df_suffix_pos_ = 0;
    int   df_suffix_len_ = 0;
    int   df_suffix_expect_anchor_ = -1;
    float df_ema_acc_ = 0.25f;
    float df_ema_d0_hit_  = 0.65f; // EMA of the depth-0 top-1 hit rate, used to calibrate the tree temperature
    float df_ema_d0_pred_ = 0.65f; // EMA of the depth-0 top-1 probability predicted by the drafter
    float df_round_ms_ = 0.0f;
    float df_m1_ms_ = 0.0f;
    float ema_df_cb1_ms_ = 0.0f;             // EMA of GPU ms of the DFlash draft command buffer
    float ema_df_base_ms_[2] = {0.0f, 0.0f}; // EMA of non-attention GPU ms: [0] for M <= 4, [1] for M = 5..8
    float ema_wide_scale_ = 1.0f;            // EMA of measured / estimated wide-DAG verify time
    int   df_zero_streak_ = 0;
    int   df_throttle_skip_ = 0;
    int   last_m8_chosen_ = 0;
    uint32_t last_m8_pad0_ = 1u;
    int   max_spec_tokens_ = 0; // <= 0 means unlimited
    uint64_t last_suffix_compact_epoch_ = 0u;

    // Prefill cancellation and wide-DAG (M <= 192) state
    std::function<bool()> prefill_cancel_fn_;
    bool prefill_cancelled_ = false;
    BetaGeomHazardEstimator wide_hazard_est_{BetaGeomHazardEstimator::Config{
        /*init_fails=*/1.0f, /*init_trials=*/40.0f, /*decay=*/0.90f,
        /*min_trials=*/20.0f, /*lcb_z=*/0.40f, /*min_hazard=*/0.002f, /*max_hazard=*/0.15f
    }};
    BayesRiskM1Gate m1_gate_;
    OnlineTempCalibrator temp_cal_;
    float last_bonus_entropy_ = -1.0f;
    std::vector<int> cal_p_ids_;
    std::vector<double> cal_p_probs_;
    bool turn_boundary_pending_ = false;
    int32_t last_suffix_src_pos_ = -1;
    bool    last_suffix_from_sess_ = true;
    int     last_suffix_stale_steps_ = 0;
    int     wide_last_acc_ = 0;
    int     wide_miss_cooldown_ = 0;
    static constexpr uint32_t WIDE_LM_STRIPE = 64u;
    uint32_t wide_rec_cap_ = 0u;
    std::vector<id> wide_rec_qkv_; // lazy private f32 [wide_rec_cap_, lin_conv_dim_] per linear layer
    std::vector<id> wide_rec_a_;   // lazy private f32 [wide_rec_cap_, Hv] per linear layer
    std::vector<id> wide_rec_b_;   // lazy private f32 [wide_rec_cap_, Hv] per linear layer
    // Wide-DAG Tree-WY (M <= 64) buffers for verify and the rank-L commit, allocated on first use.
    id buf_wide_wy_k_       = nil; // packed private f32 [num_lin, 64, Hk, Dk]
    id buf_wide_wy_u_       = nil; // packed private f32 [num_lin, 64, Hv, Dv]
    id buf_wide_wy_gamma_   = nil; // packed private float2 [num_lin, 64, Hv]
    id buf_wide_wy_scratch_ = nil; // private scratch for one layer's W, Utilde, M and decay; every layer reuses it
    size_t wide_wy_k_stride_     = 0;
    size_t wide_wy_u_stride_     = 0;
    size_t wide_wy_gamma_stride_ = 0;
    size_t wide_wy_off_W_        = 0;
    size_t wide_wy_off_Utilde_   = 0;
    size_t wide_wy_off_M_        = 0;
    size_t wide_wy_off_dec_      = 0;
    id buf_wide_logits_       = nil; // lazy shared f32 [WIDE_LM_STRIPE, vocab_size]
    id buf_wide_am_parts_     = nil; // lazy private ArgmaxOut [192, n_parts]
    id buf_wide_argmax_       = nil; // lazy shared uint32 [192]
    id buf_wide_row_max_      = nil; // lazy private f32 [192]
    id buf_wide_cands_        = nil; // lazy shared LogitCand [192, MAX_VERIFY_CANDS]
    id buf_wide_cnt_          = nil; // lazy shared uint32 [192]
    id buf_wide_quest_scores_ = nil; // lazy private f32 [24 * Hkv * 7, QUEST_SCORE_STRIDE]
    id buf_wide_quest_pages_  = nil; // lazy private uint32 [24 * Hkv, QUEST_MAX_ACTIVE_PAGES]
    id buf_wide_quest_counts_ = nil; // lazy private uint32 [24 * Hkv]

    // ANE MLP engine for prefill (CoreML with IOSurface I/O). ane_share_ lets GPU kernels read the ANE's weight copy.
    std::unique_ptr<AneMlpEngine> ane_;
    std::unique_ptr<AneShareManager> ane_share_;
    bool metal4_nax_active_ = false; // Metal 4 mpp::tensor_ops::matmul2d backend (Apple10/M5 NAX)
    id buf_hidden_alt_     = nil; // hidden buffer of the second half when a chunk runs as two halves on GPU and ANE
    id buf_gdn_cancel_bak_ = nil; // GDN state backup for rolling back a cancelled ANE chunk, allocated on first use

    // Background thread that writes disk checkpoints
    std::thread save_thread_;
    std::atomic<bool> save_in_flight_{false};
    std::atomic<uint64_t> save_tmp_seq_{0};

    // Vision tower, and the M-RoPE and embedding-scatter scratch buffers (allocated on first use).
    std::unique_ptr<QwenVisionTower> vision_;
    // Buffers for keep_warm() and the MTLResidencySet; destroyed before ane_share_, dflash_ and vision_.
    std::vector<id> keep_warm_bufs_;
    std::vector<id> resident_slab_bufs_; // KV slab buffers registered with ctx_.residency_set()
    id buf_mrope_pos_ = nil;    // shared int [rows + 1, 3]: 3D positions after one prefix row
    id buf_vis_embeds_ = nil;   // shared float [rows, hidden_size]
    id buf_vis_rows_ = nil;     // shared uint32 [rows]
    // Active per-chunk multimodal bindings (non-nil only during an image chunk)
    id cur_mrope_buf_ = nil;
    size_t cur_mrope_off_ = 0;
    id cur_vis_emb_buf_ = nil;
    size_t cur_vis_emb_off_ = 0;
    id cur_vis_rows_buf_ = nil;
    size_t cur_vis_rows_off_ = 0;
    uint32_t cur_vis_count_ = 0;
    int cur_chunk_end_rope_delta_ = 0;

    // GPU scratch arena. A placement heap aliases attention/GDN, MLP and MTP scratch that is never live together.
    id scratch_heap_ = nil;
    id buf_token_ids_ = nil;
    id buf_hidden_ = nil;
    id buf_normed_ = nil;
    id buf_qkv_ = nil;
    id buf_qkv_conv_ = nil;
    id buf_z_ = nil;
    id buf_a_ = nil;
    id buf_b_ = nil;
    id buf_g_ = nil;
    id buf_beta_ = nil;
    id buf_q_ = nil;
    id buf_k_ = nil;
    id buf_v_ = nil;
    id buf_attn_out_ = nil;
    id buf_gdn_normed_ = nil;
    id buf_mlp_gate_ = nil;
    id buf_mlp_up_ = nil;
    id buf_split_o_ = nil;
    id buf_mtp_concat_ = nil;     // heap-placed private f32 [c_attn_, 2*hidden]
    id buf_mtp_emb_ = nil;        // heap-placed private f32 [c_attn_, hidden]
    id buf_split_m_ = nil;
    id buf_dummy_ = nil;        // 256-byte private placeholder for optional buffer slots, needed under the debug layer
    id buf_quest_scores_ = nil; // private float [Hkv*7, QUEST_SCORE_STRIDE] when sparse_kv_budget_ > 0
    id buf_quest_pages_ = nil;  // private uint32 [Hkv, QUEST_MAX_ACTIVE_PAGES]
    id buf_quest_counts_ = nil; // private uint32 [Hkv]
    id buf_sk_part_ = nil; // Split-K partial sums for decode down_proj and out_proj
    id buf_sk_part_sq_ = nil; // partial sums of squares for the multi-threadgroup Split-K reduce, [M * n_tiles]
    id buf_logits_ = nil;
    id buf_argmax_parts_ = nil;
    id buf_argmax_out_ = nil;

    // Cached pipelines
    id pso_embed_ = nil;
    id pso_mma_sk_reduce_ = nil;
    id pso_mma_sk_reduce_norm_f16_ = nil;
    id pso_mma_sk_reduce_dual_norm_f16_ = nil;
    id pso_mma_sk_reduce_rmsnorm_mt_p1_ = nil;
    id pso_mma_sk_reduce_rmsnorm_mt_p2_ = nil;
    id pso_mma_sk_reduce_dual_norm_mt_p2_ = nil;
    id pso_mma_lmhead_max_f16x_ = nil;
    id pso_mma_lmhead_max_f16x_a16_ = nil;
    id pso_mma_lmhead_max_f16x_indexed_ = nil;
    id pso_qmv_q4_f16x_max_ = nil;
    id pso_qmv_q4_f16x_max_a16_ = nil;
    id pso_qmv_q4_f16x_indexed_max_ = nil;
    // Generated MLP kernels (init_kgen_mlp, src/kgen/kgen.cpp). 8 rows: 0 gate/up/SwiGLU, 1 split-K down,
    // 2 reduce + residual + sum of squares, 3 RMSNorm apply.
    id pso_gen_mlp_[6] = {nil, nil, nil, nil, nil, nil};  // 4, 5: gate/up and down for unaligned weights
    uint32_t gen_mlp_sk_ = 0;
    uint64_t gen_mlp_uses_ = 0;
    // 64-row tiles on Metal 4 matmul2d (m4_matmul.metal), used when metal4_nax_active_.
    id pso_qmm_q4_tiled_f16x_m4_ = nil;
    id pso_qmm_q4_tiled_f16x_m4_a16_ = nil;
    id pso_qmm_q4_tiled_lmhead_max_f16x_ = nil;
    id pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = nil;
    // Prefill gate/up + SwiGLU on Metal 4 matmul2d (m4_matmul.metal), used for 64-row tiles when metal4_nax_active_.
    id pso_qmm_q4_swiglu_f16x_m4_ = nil;
    id pso_qmm_q4_swiglu_f16x_m4_a16_ = nil;
    id pso_qmm_q4_smalln_f16x_ = nil;
    id pso_qmm_q4_in_proj_ab16_f16x_ = nil;
    id pso_mma_in_proj_ab_f16x_ = nil;
    // Multi-row QMV pipelines (FC_COMMON_MR): 2 or 3 rows for linear and Split-K, 2 to 4 rows for SwiGLU.
    id pso_mtp_embed_concat_f16_ = nil;
    id pso_rmsnorm_ = nil;
    id pso_rmsnorm_f16_ = nil;
    id pso_rmsnorm_dual_ = nil;
    id pso_swiglu_f16_ = nil;
    id pso_copy_ = nil;
    id pso_gdn_conv_qknorm_gates_pf_ = nil;
    id pso_gdn_conv_qknorm_gates_pf_f16_ = nil;
    id pso_gdn_conv_upd_ = nil;
    id pso_gdn_prework_fused_ = nil;
    id pso_gdn_prework_tree_ = nil;
    id pso_gdn_prework_replay_path_ = nil;
    id pso_gdn_prework_lazy_ = nil;
    id pso_gdn_rec_ = nil;
    id pso_gdn_rec_f16_ = nil;
    id pso_gdn_rec_tree_ = nil;
    id pso_gdn_rec_lazy_ = nil;
    id pso_gdn_rec_tree_lazy_ = nil;
    id pso_gdn_rec_tree_lazy_s1_ = nil;
    id pso_gdn_rec_tree_lazy_s2_ = nil;
    id pso_gdn_wy_chunk_factor_ = nil;
    id pso_gdn_wy_chunk_recurrence_ = nil;
    id pso_gdn_tree_wy_verify_m8_ = nil;
    id pso_gdn_tree_wy_commit_ = nil;
    id pso_gdn_tree_wy_factor_m64_ = nil;
    id pso_gdn_tree_wy_verify_m64_ = nil;
    id pso_gdn_norm_f16_ = nil;
    id pso_gdn_norm_f16_in_ = nil;
    // Q-prep, indexed [is_hier 0..1][pos_mode 0=seq, 1=mrope, 2=tree, 3=wide]
    id pso_fa_q_prep_[2][4] = {};
    // KV-prep: paged target [pos_mode 0..3], flat MTP [pos_mode 0..2]
    id pso_fa_kv_prep_paged_[4] = {};
    id pso_fa_kv_prep_mtp_[3] = {};
    id pso_scatter_embeds_ = nil;
    // Hierarchical flash-attention prefill (paged target, flat MTP)
    id pso_fa_prefill_hier_paged_ = nil;
    id pso_fa_prefill_hier_mtp_ = nil;
    // Paged KV utilities
    id pso_kv_copy_page_ = nil;
    id pso_kv_compact_paged_ = nil;
    id pso_kv_paged_transfer_ = nil;
    // Quest bounds builders (paged target, flat MTP)
    id pso_quest_build_bounds_paged_ = nil;
    id pso_quest_build_bounds_flat_ = nil;
    // Attention pipelines, specialized by function constants on head dim, GQA ratio and KV quantization
    id pso_unified_attn_p1_ = nil;
    id pso_unified_attn_p1_2d_ = nil;
    id pso_unified_attn_p1_2d_bq48_ = nil;
    id pso_unified_attn_p1_m1_reg_ = nil;
    // Register-direct paged decode attention (D=256, threadgroup 128), indexed by Q tile rows:
    // [0]=8, [1]=16, [2]=24. Batches of 25..48 Q rows use two tiles of [1] or [2].
    id pso_unified_attn_p1_reg4d_[3] = {};
    id pso_unified_attn_p2_ = nil;
    id pso_mtp_unified_attn_p1_ = nil;
    id pso_mtp_unified_attn_p1_2d_ = nil;
    id pso_mtp_unified_attn_p1_2d_bq48_ = nil;
    id pso_mtp_unified_attn_p1_m1_reg_ = nil;
    id pso_mtp_unified_attn_p2_ = nil;
    id pso_df_unified_attn_p1_ = nil;
    id pso_df_unified_attn_p2_ = nil;
    // Quest block-sparse decode pipelines, loaded only when sparse_kv_budget_ > 0
    id pso_quest_score_pages_ = nil;
    id pso_quest_select_topk_ = nil;
    id pso_copy_hid_path_ = nil;
    id pso_argmax1_ = nil;
    id pso_argmax2_ = nil;
    id pso_logit_max2_ = nil;
    id pso_logit_compact_ = nil;
    id pso_mtp_sample_draft_ = nil;
    id pso_mtp_sample_draft_batch_ = nil;
    id pso_mtp_embed_concat_gather_f16_ = nil;
    id pso_rmsnorm_dual_scatter_f16_ = nil;
    id pso_ane_pack_ = nil;
    id pso_ane_add_ = nil;
    id pso_ane_add_norm_f16_ = nil;
    id pso_ane_prep_f16_ = nil;
    id pso_ane_transpose_pack_ = nil;
    id pso_ane_add_tiled32_ = nil;
    id pso_ane_add_rmsnorm_conv4d_buf_ = nil;
    id pso_ane_prep_buf_f16_ = nil;
    id pso_ane_pack_conv4d_buf_ = nil;
    id pso_ane_hf4_swiglu_bf16_ = nil;
    id pso_ane_hf4_swiglu_m1_ = nil;
    id pso_ane_hf4_down_sk4_bf16_ = nil;
    id pso_ane_hf4_down_m1_sk_ = nil;
    id pso_ane_hf4_tiled_gateup_ = nil;
    id pso_ane_hf4_tiled_down_ = nil;
    id pso_ane_hf4_swiglu_tiled32_ = nil;
    id pso_ane_hf4_down_tiled32_sk_ = nil;
    id pso_ane_hf4_swiglu_m16_bf16_ = nil;
    id pso_ane_hf4_down_m16_sk4_bf16_ = nil;
    id pso_ane_hf4_swiglu_m24_bf16_ = nil;
    id pso_ane_hf4_down_m24_sk4_bf16_ = nil;
    id pso_lmh_build_bitscreen_ = nil;
    id pso_bs_quant_x_ = nil;
    id pso_bs_score_b1_ = nil;
    id pso_bs_score_b2_ = nil;
    id pso_bs_score_b3_ = nil;
    id pso_bs_select_cands_ = nil;
    id pso_bs_rescore_q4_ = nil;
    // DFlash 2 drafter pipelines, loaded only when the drafter is active
    id pso_df_rmsnorm_f16_ = nil;
    id pso_df_sk_reduce_rmsnorm_f16_ = nil;
    id pso_df_conv_prep_f16_ = nil;
    id pso_df_conv_fin_norm_f16_ = nil;
    id pso_df_sk_reduce_conv_fin_norm_f16_ = nil;
    id pso_df_kp_conv_prep_ = nil;
    id pso_df_qkv_fused_ = nil;
    id pso_df_oproj_conv_fin_add_ = nil;
    id pso_df_sk_conv_fin_add_p1_ = nil;
    id pso_df_sk_reduce_sq_p1_ = nil;
    id pso_df_rmsnorm_apply_f16_ = nil;
    id pso_df_kv_write_ = nil;
    id pso_df_qkv_prep_ = nil;
    id pso_df_topk16_p2_ = nil;
    id pso_df_lmhead_q4_ = nil;
    id pso_df_lmhead_q4_topk16_p1_ = nil;
    id pso_df_topk16_p1_idx_ = nil;
    id pso_df_cand_select_ = nil;
    id pso_df_capture_hidden_ = nil;
    id pso_df_hidden_proj_f16_ = nil;
    // Wide-DAG (M <= 192): heavy-light tree GDN, wide replay and compaction, Quest per block of 8 rows
    id pso_gdn_prework_tree_wide_ = nil;
    id pso_gdn_rec_tree_hl_bf16_s4_ = nil;
    id pso_gdn_rec_tree_hl_bf16_ = nil;
    id pso_gdn_prework_replay_wide_ = nil;
    id pso_kv_compact_paged_wide_ = nil;
    id pso_quest_score_pages_mblock8_ = nil;
    id pso_quest_select_topk_mblock8_ = nil;

    void encode_fa_q_prep(id enc, const TensorView& q_norm, const FullAttnParams& fp,
                          bool is_hier, uint32_t pos_mode, bool use_tree_buf = false,
                          const void* wide_rope_params = nullptr);
    void encode_fa_kv_prep(id enc, const TensorView& k_norm, const FullAttnParams& fp,
                           bool is_paged, int paged_layer_idx, id k_cache, id v_cache,
                           id k_sb, id v_sb, uint32_t pos_mode, bool use_tree_buf = false,
                           const void* wide_rope_params = nullptr);
    void encode_fa_prefill_hier(id enc, const FullAttnParams& fp, bool is_paged, int paged_layer_idx,
                                id k_cache, id v_cache, id k_sb, id v_sb);
    void encode_quest_build_bounds(id enc, const QuestParams& qp, bool is_paged,
                                   int paged_layer_idx, id k_cache, id k_sb, id k_bounds);

    id encode_draft_lm_head(id enc, uint32_t B, uint32_t& out_V, uint32_t& out_n_parts);

    static Q4Weight as_q4(const DFlashQ4Weight& w) { return Q4Weight{w.w, w.s, w.b, w.out_dim, w.in_dim}; }
    // expect_out / expect_in are the sizes config.json implies; 0 leaves that side unchecked.
    Q4Weight load_q4(const SafetensorsStore& st, const std::string& prefix, int expect_out = 0, int expect_in = 0);

    // Pipeline factories of the constructor phases. Each returns one function-constant variant of a kernel in the
    // "common" or "qwen38" shader file, so load_base_pipelines loads both files before the first call.
    id pso_q4_a16(const std::string& fn, bool is_swiglu = false);   // "common" kernel fn for 16-byte-aligned weights
    id make_lmh_max(const std::string& fn, bool indexed, bool a16); // lm_head max kernel fn of "common"
    id make_q_prep(bool hier, uint32_t pos_mode);                   // qwen_full_attn_q_prep_unified
    id make_kv_prep(uint32_t bits, uint32_t pos_mode, bool paged);  // qwen_full_attn_kv_prep_unified
    id make_hier_prefill(uint32_t bits, bool paged);                // qwen_gqa_prefill_flash_hier_unified
    id make_quest_bounds(uint32_t bits, bool paged);                // qwen_quest_build_bounds_unified

    // Constructor phases, in call order. Each one reads members that the earlier ones set.
    struct AneCtorState; // ANE arguments and the resolved pack; defined in qwen38.mm
    // Loads the common, unified_attn and qwen38 shader files and compiles the pipelines that every model uses.
    void load_base_pipelines(const std::string& shader_dir);
    // Reads the hyperparameters from config.json (cfg) and its text_config (tc). Sets ane_min_ from the GPU core count.
    void read_config(const Json& cfg, const Json& tc);
    // Compiles the target attention pipelines. Runs after read_config, which sets head_dim_ and the head counts.
    void compile_attn_pipelines();
    // Loads the m4_matmul library where the Metal 4 backend is usable and sets metal4_nax_active_, which
    // resolve_ane_pack and compile_weight_pipelines read.
    void probe_metal4_backend();
    // Fills st.resolved_ane and st.effective_tag from the ANE arguments, and builds a pack when no valid one
    // exists. An empty directory selects GPU-only. Runs after read_config and probe_metal4_backend.
    void resolve_ane_pack(const std::string& model_dir, AneCtorState& st);
    // Creates the ANE engine and, for ane_share_layers > 0, the share manager, compiles their pipelines and starts
    // the warm-up. Runs before load_weight_store: when every layer is shared it adds the MLP prefixes to skip_prefixes.
    void init_ane(const std::string& resolved_ane, const std::string& effective_tag, int ane_share_layers,
                  const std::string& shader_dir, std::vector<std::string>& skip_prefixes);
    // Maps the main weight store without skip_prefixes and loads final_norm_, lm_head_ and, for a weight-tied
    // model, embed_tokens_. Returns the tensor name prefix of the language model.
    std::string load_weight_store(const std::string& model_dir, const std::vector<std::string>& skip_prefixes,
                                  bool tie_word_embeddings);
    // Loads the weights of every layer and allocates its GDN state or KV slab table. Runs after init_ane: a layer
    // that ane_share_ covers loads no MLP weights. Returns the bytes of state allocated.
    size_t load_layers(const std::string& model_pfx);
    // Allocates the KV page table and slab 0. alloc_kv_slab registers the slab with the residency set, so the
    // constructor declares its residency guard before this call.
    void init_kv_pool(size_t& kv_bytes);
    // Loads the DFlash 2 drafter with its pipelines and buffers when want_dflash is set. A failure is logged and
    // leaves the drafter off. Runs before load_mtp, which loads nothing when dflash_loaded_ is set.
    void load_dflash(bool want_dflash, const std::string& resolved_dflash, const std::string& shader_dir,
                     size_t C_attn, size_t& kv_bytes);
    // Loads the MTP drafter with its pipelines, flat KV cache and buffers, unless DFlash is loaded. Runs after
    // compile_attn_pipelines, whose pipelines it reuses.
    void load_mtp(const std::string& model_dir, const std::string& mtp_dir, size_t C_attn, size_t& kv_bytes);
    // Compiles the Q4, SwiGLU, GDN-WY and wide-DAG pipelines that the loaded model uses. Runs after load_layers,
    // load_dflash and load_mtp, because it scans the alignment of their weights.
    void compile_weight_pipelines();
    // Allocates the verification and GDN replay buffers when a drafter is loaded, so it runs after both drafter phases.
    void alloc_verify_buffers(size_t& kv_bytes);
    // Opens the embedding table unless load_weight_store loaded embed_tokens_: cpu_embed_ on the CPU, or
    // embed_tokens_ as a Metal buffer. Runs after load_dflash and load_mtp, which decide between the two.
    void load_embed_tokens(const std::string& model_dir, const std::string& model_pfx);
    // Allocates scratch_heap_, the scratch buffers and the logit and argmax buffers. Runs after load_embed_tokens
    // and both drafter phases: it reads use_cpu_embed_, mtp_loaded_ and dflash_loaded_.
    void alloc_scratch_buffers(size_t C_mlp, size_t C_attn);
    // Compiles the BitScreen pipelines and builds the sign table of lm_head_ on the GPU, when the MTP drafter is
    // loaded and the vocabulary and hidden sizes allow it. Runs before init_draft_row_map, which reads bs_enabled_.
    void init_bitscreen(size_t& kv_bytes);
    // Reads the EOS ids into info_ and collects special_tok_ids_ and special_tok_lo_ from config.json and
    // tokenizer_config.json. Runs before init_draft_row_map, which maps the special ids.
    void load_special_tokens(const Json& cfg, const Json& tc, const std::string& model_dir);
    // Waits for the ANE warm-up, then fills the rest of info_ except load_time_ms. Runs after every phase that adds
    // to kv_bytes.
    void fill_model_info(const std::string& model_dir, size_t kv_bytes);

    void ensure_kv_capacity(int needed);
    void shrink_kv_capacity(int target_cap);
    bool alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages);
    void trim_empty_kv_slabs(uint32_t min_keep_slabs = 1u);
    void replace_resident_buffers(const std::vector<id>& old_bufs, const std::vector<id>& new_bufs);
    void sync_page_table_gpu(size_t dirty_from = 0);
    void ensure_gdn_wy_scratch(uint32_t num_chunks);
    void ensure_wide_wy_buffers();
    void encode_sk_reduce_norm_mt(id enc, id part_y_buf, id hid_buf, size_t hid_off,
                                  const TensorView& next_norm, id dual_out_f32, id out_f16_buf,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t sk);
    void prepare_kv_write(int start_pos, int n_tokens, std::vector<RadixKvPool::CowCopyOp>& out_cow_ops);
    void use_kv_slab_resources(id enc, int layer_idx, bool write) const;
    const float* read_private_verify_row(id src_private, uint32_t row);
    const float* read_private_verify_rows_tmp(id src_private, uint32_t n_rows, __strong id& tmp_shared_out);
    void encode_cow_page_copies(id enc, const std::vector<RadixKvPool::CowCopyOp>& cow_ops);
    void flush_cow_page_copies(std::vector<RadixKvPool::CowCopyOp>& cow_ops);
    void invalidate_ram_snapshots_from(int write_start_pos, int mtp_write_start_pos = -1);
    void collect_keep_warm_buffers();
    void encode_ane_tail_mlp(id enc, const LayerWeights& lw, id hid_buf, size_t tail_hid_off, uint32_t gm);
    void init_draft_row_map();
    void reset_draft_row_map();
    void rebuild_draft_row_map_for_vocab(uint32_t new_vbase);
    void add_draft_token(int tok);
    void maybe_widen_draft_vocab(int tok);
    void push_history_token(int tok);
    void push_history_tokens_batch(const int* tokens, size_t n, bool deduplicate_suffix = false);
    bool evict_lru_ram_snapshot_for_kv();
    void update_mtp_depth_ema(int accepted, int K);
    void encode_qmm_q4_f16x(id enc, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res);
    void encode_qmm_q4_f16x_and_norm(id enc, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
                                     uint32_t M, const TensorView& next_norm, id normed_buf);
    void encode_qmm_q4_f16x_and_dual_norm(id enc, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
                                          uint32_t M, const TensorView& next_norm, id out_f32_buf, id out_f16_buf);
    void init_kgen_mlp();
    // Generated gate/up + SwiGLU kernels (kgen::SwigluRole order), one set per (N, K) the loaded weights use: target,
    // MTP head and DFlash drafter. encode_swiglu dispatches them for any row count.
    struct GenSwiglu { uint32_t n = 0, k = 0; id pso[12] = {}; };
    GenSwiglu gen_sw_[4];
    // Generated Q4 linear sets (kgen::LinearRole order), one per (N, K, alignment) of the loaded weights except the
    // vocabulary head. encode_qmm_q4_f16x and its norm variants dispatch them; gen_linear() finds the set for a weight.
    struct GenLinear { uint32_t n = 0, k = 0; bool a16 = false; id pso[kgen::LIN_COUNT] = {}; };
    static constexpr int kGenLinMax = 24;
    GenLinear gen_lin_[kGenLinMax];
    int gen_lin_count_ = 0;
    const GenLinear* gen_linear(const Q4Weight& w) const;
    // The generated kernel for this weight and role.
    id lin_pso(const Q4Weight& w, int role) const;   // throws when the load generated no kernel for this role
    void encode_qmm_partials(id enc, const Q4Weight& w, id x_buf, size_t x_off, uint32_t M, uint32_t sk);
    // The linear roles encode_qmm_q4_f16x and its norm variants can pick for this weight (store or residual add).
    uint32_t qmm_roles(const Q4Weight& w, bool residual) const;
    int gen_sw_count_ = 0;
    uint64_t gen_sw_uses_[12] = {};
    // rows8: 2..8 rows take the 8-row kernel (the DFlash drafter and the ANE tail), otherwise 2..4 rows take the GEMV.
    void encode_swiglu(id enc, const Q4Weight& g, const Q4Weight& u, id x_buf, size_t x_off, id y_buf, uint32_t M, bool rows8 = false);
    // Experiment: per-stage GPU time of the 8-row verify (MOMETAL_STAGE_PROF=1). Each stage runs in its own encoder with
    // start and end timestamps; a fence keeps the stages in order.
    bool prof_on_ = false;
    id prof_cb_ = nil;
    id prof_cur_enc_ = nil;
    id prof_fence_ = nil;
    id prof_samples_ = nil;
    uint32_t prof_n_ = 0;
    std::vector<std::string> prof_names_;
    std::vector<std::pair<std::string, double>> prof_acc_;   // stage name, total ms over the profiled rounds
    int prof_rounds_ = 0;
    double prof_cb_ms_ = 0.0, prof_sum_ms_ = 0.0;
    void init_stage_prof();
    // Experiment: generated recurrent layer for the 8-row tree verify (MOMETAL_GEN_GDN=<gen_gdn.metal>).
    // 0 qkv+z, 1 a/b, 2 tree prework, 3 Tree-WY verify, 4 gated norm, 5 out_proj split-K, 6 reduce + residual, 7 norm.
    id pso_gen_gdn_[8] = {nil, nil, nil, nil, nil, nil, nil, nil};
    uint64_t gen_gdn_uses_ = 0;
    void init_gen_gdn();
    // Experiment: generated attention layers and vocabulary projection (MOMETAL_GEN_ATTN=<dir> with gen_attn.metal and
    // gen_attn_core.metal). 0 q/k/v, 1 vocabulary projection + max, 2 argmax pass 2, 3/4 Q prep seq/tree, 5/6 KV prep seq/tree,
    // 7 attention (BQ 24), 8 split combine.
    id pso_gen_attn_[9] = {nil, nil, nil, nil, nil, nil, nil, nil, nil};
    bool gen_fa_active_ = false;
    uint64_t gen_attn_uses_ = 0, gen_head_uses_ = 0;
    void init_gen_attn();
    // Generated prefill (hierarchical Q prep, hierarchical pass, 48-row tiles) and 2..7-row (16/24-row tiles) attention.
    id pso_gen_ar_[kgen::AR_COUNT] = {};
    uint64_t gen_ar_uses_[kgen::AR_COUNT] = {};
    void init_gen_attn_rest();
    bool need_gdn_wy_ = false;
    void init_gen_gdn_rest();
    // Generated DFlash drafter kernels (kgen::DflashRole order); pso_df_kv_fused_gen_ is the K+V-only form of the fused QKV.
    id pso_gen_df_[kgen::DF_COUNT] = {};
    id pso_df_kv_fused_gen_ = nil;
    void init_gen_dflash();
    // Generated MLP kernels for 1..4 rows.
    // 0/1 one-row gate+up and split-K down, 2 one-row reduce + norm; 3..5 gate+up for 2, 3, 4 rows; 6/7 split-K down for 2, 3
    // rows; 8/9 reduce + sum of squares for 2, 3 rows; 10 reduce + sum of squares for the 8-row layout; 11 norm apply;
    // 12 split-K down on 8-row tiles (used at 4 rows).
    id pso_gen_gemv_[13] = {nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
    uint64_t gen_gemv_uses_[5] = {0, 0, 0, 0, 0};
    // Generated 64-row tiled MLP kernels for prefill: 0 gate+up+SwiGLU (unused),
    // 1 down with residual add.
    id pso_gen_tiled_[2] = {nil, nil};
    uint64_t gen_tiled_uses_[2] = {0, 0};
    // Generated 16/24-row MLP kernels: 0/1 gate+up+SwiGLU for 16/24-row tiles,
    // 2/3/4 down with residual add for 8/16/24-row tiles.
    id pso_gen_nb_[5] = {nil, nil, nil, nil, nil};
    uint64_t gen_nb_uses_ = 0;
    // Generated prefill projections: per (N, K, residual, aligned) the 64-row tiled and 8/16/24-row kernels.
    id pso_gen_ab16_ = nil;
    void init_gen_proj();
    // Generated kernels for a 1-row decode step outside the MLP:
    // 0..3 stores for qkv/z/q/kv, 4 a/b, 5 split-K output projection, 6 one-row reduce + norm, 7 vocabulary + max,
    // 8 argmax pass 2, 9 prework, 10 recurrence, 11 gated norm, 12 attention (one 8-row query tile).
    id pso_gen_d1_[13] = {nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
    uint64_t gen_d1_uses_[3] = {0, 0, 0};
    uint32_t gen_out_k_ = 0;   // K of the generated split-K output projections (recurrent value heads x value dim)
    void init_gen_d1();
    void encode_gen_d1_outproj(id enc, const Q4Weight& w, id x_buf, const TensorView& norm);
    bool encode_gen_down_big(id enc, const LayerWeights& lw, uint32_t M, size_t hid_off);
    bool encode_gen_mlp_small(id enc, const LayerWeights& lw, uint32_t M, const TensorView& next_norm, size_t hid_off);
    id prof_begin(id cb, const char* name);
    id prof_new_enc(const char* name);
    id prof_mark(id enc, const char* name);
    void prof_finish_round(double cb_ms);
    void encode_gen_mlp(id enc, const LayerWeights& lw, uint32_t M, const TensorView& next_norm, size_t hid_off);
    void encode_mlp_q4(id enc, const LayerWeights& lw, uint32_t M, const TensorView* next_norm = nullptr,
                       id dual_out_f32 = nil, size_t hid_off = 0);
    void encode_layer_attn_only(id enc, int layer_idx, id hid_buf, uint32_t M, int start_pos, bool record_gdn = false, bool skip_input_norm = false);
    void encode_full_attn_layer(id enc, const LayerWeights& lw, id k_cache, id v_cache,
                                uint32_t M, int start_pos, id k_sb = nil, id v_sb = nil,
                                bool skip_input_norm = false, const TensorView* next_norm = nullptr,
                                id dual_out_f32 = nil, id k_bounds = nil, int* quest_built_pages = nullptr,
                                bool is_mtp = false, bool use_tree_buf = false, int paged_layer_idx = -1);
    void encode_unified_attn(id enc, id q_buf, id k_cache, id v_cache, id k_sb, id v_sb,
                             id z_gate, id out_buf, uint32_t Q_batch, int start_pos, uint32_t kv_len,
                             bool is_mtp = false, bool is_tree = false, bool use_tree_buf = false,
                             bool use_quest = false, uint32_t quest_budget_pages = 0u,
                             uint32_t win_sink = 0u, uint32_t win_size = 0u, bool out_f16 = true,
                             int paged_layer_idx = -1);
    struct DraftSampleSpec {
        float temp = 0.0f;
        uint64_t seed = 0;
        id dist_buf = nil;
        size_t dist_off = 0;
        int top_k = 0;
        float top_p = 1.0f;
    };

    void encode_chunk(id enc, int M, int start_pos, bool compute_logits, bool compute_argmax,
                      bool verify_all_logits = false, bool record_gdn = false, float compact_margin = 0.0f,
                      bool use_tree_buf = false, int df_cap_src_row = -1, int df_cap_n_rows = 0,
                      float repeat_penalty = 1.0f);
    void encode_final_norm_and_mtp(id enc, id hid_buf, id tok_buf, size_t tok_off, uint32_t M, int start_pos,
                                   bool compute_logits, bool compute_argmax);
    void forward_ane_chunk(const int* tokens, int n_chunk, bool is_last, bool compute_argmax,
                           const int* pos3d = nullptr, const float* const* vis_ptrs = nullptr,
                           int df_capture_from_pos = INT_MAX, const int* prev_pos3d = nullptr,
                           bool allow_mid_chunk_cancel = true, int end_rope_delta = INT_MIN);
    void encode_dflash_capture(id enc, id src_hid_buf, int src_row_off, int dst_row_off, int n_rows, int slot_idx);
    void encode_dflash_context_commit(id enc, int cap_row_off, int n_rows, int pos_start,
                                      int rope_offset_override = INT_MIN);
    void encode_dflash_context_commit_mrope(id enc, int cap_row_off, int n_rows, int pos_start,
                                            const int* pos3d_cap, int end_rope_delta);
    void encode_dflash_draft_step(id enc, int start_pos);
    void begin_decode_turn_if_needed();
    void forward_dflash_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    void ensure_wide_dag_buffers(uint32_t cap_m, bool need_cands, bool need_logits = true);
    void encode_wide_dag_attn_gdn(id enc, int layer_idx, id hid_buf, const WideDag& dag,
                                  const HlDfsPlan& hl_plan, int pre_pos, uint32_t min_q_pos, uint32_t max_kv_pos);
    void encode_wide_dag_lmhead_verify(id enc, id hid_buf, uint32_t M,
                                       bool is_greedy, float compact_margin, float repeat_penalty = 1.0f);
    bool try_forward_wide_dag(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats,
                              SuffixResult* out_sr = nullptr);
    void encode_mtp_kv_prime(id enc, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off, int M, int start_pos);
    void encode_mtp_steps(id enc, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off, int M, int start_pos,
                          bool compute_argmax_last, id argmax_dst_buf = nil, size_t argmax_dst_off = 0,
                          const DraftSampleSpec* sample_spec = nullptr);
    void encode_mtp_tree_expand(id enc, const int* parents, int n_nodes, int pre_draft_mtp_pos,
                                bool is_greedy, float draft_temp, int top_k, float top_p,
                                uint64_t seed_base, const int* prefilled_mask = nullptr,
                                int start_depth = 1, int max_expand_depth = 16,
                                int init_kv_cursor = 0, const int* init_kv_slot = nullptr,
                                const uint32_t* init_kv_mask = nullptr, bool need_greedy_dist = false,
                                const int* init_hid_alias = nullptr);
    void forward_mtp_tree_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    void encode_gdn_replay_compute(id enc, int accepted_plus_one, const uint32_t* path = nullptr);
    void encode_kv_compact_path(id enc, int pre_pos, const uint32_t* path, int len);
    void flush_pending_mtp();
};

} // namespace mi
