#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen38.hpp"
#include "kgen.hpp"
#include "kgen_attn.hpp"
#include "kgen_attn_rest.hpp"
#include "kgen_dflash.hpp"
#include "kgen_gdn.hpp"
#include "kgen_gdn_rest.hpp"
#include "metal_bind.hpp"
#include "mometal_abi.h"
#include "ane_builder.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "state_bank.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <unordered_set>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mi {

namespace {

static inline bool mometal_profile_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("MOMETAL_PROFILE");
        return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

static inline uint32_t clamp_tg_width(id pso_id, uint32_t desired) {
    const uint32_t max_tg = static_cast<uint32_t>([(id<MTLComputePipelineState>)pso_id maxTotalThreadsPerThreadgroup]);
    return std::max<uint32_t>(32u, std::min<uint32_t>(desired, max_tg & ~31u));
}

static inline uint64_t query_physical_ram_bytes() {
    if (const char* sim = std::getenv("MOMETAL_SIMULATE_RAM_GB"); sim && sim[0] != '\0') {
        char* endp = nullptr;
        const double gb = std::strtod(sim, &endp);
        if (endp != sim && gb > 0.0 && std::isfinite(gb)) {
            return static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
        }
    }
    uint64_t mem_bytes = 0;
    size_t len = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 && len == sizeof(mem_bytes)) {
        return mem_bytes;
    }
    return 0;
}

static inline uint64_t estimate_model_safetensors_bytes(const std::string& model_dir) {
    if (model_dir.empty()) return 0;
    std::error_code ec;
    uint64_t total = 0;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (entry.is_regular_file(fec) && !fec && entry.path().extension() == ".safetensors") {
            const uint64_t sz = entry.file_size(fec);
            if (!fec) total += sz;
        }
    }
    return total;
}

static inline bool can_access_aned_cache(int* out_errno = nullptr) {
    if (const char* sim = std::getenv("MOMETAL_SIMULATE_SIP"); sim && std::strcmp(sim, "1") == 0) {
        if (out_errno) *out_errno = EPERM;
        return false;
    }
    if (access("/Library/Caches/com.apple.aned", R_OK | X_OK) == 0) {
        if (out_errno) *out_errno = 0;
        return true;
    }
    if (out_errno) *out_errno = errno;
    return false;
}

// The parameter structs shared with the shaders (QmmParams, QmmSkParams, QmmSkNormParams, EmbedParams,
// NormParams, FullAttnParams, QuestParams, KvCopyPageParams, KvPagedTransferParams, VerifyCompactParams,
// DraftSampleParams, DraftBatchParams, UnifiedAttnParams, AneShareParams, BitScreenParams) are defined in
// shaders/mometal_abi.h, which the host code and the Metal shaders both include.
struct GdnConvParams { uint32_t M, C; };
struct GdnPrepParams { uint32_t M, Hk, Dk, Hv, C; float eps; };
struct GdnRecParams { uint32_t M, Hk, Hv, Dk, Dv, C; };
struct GdnNormParams { uint32_t M, Hv, Dv; float eps; };
struct ScatterEmbedParams { uint32_t count, D; };
struct MtpConcatParams { uint32_t M, D; float eps; uint32_t V; };
struct AnePackParams { uint32_t M, block_rows, D, PW, has_inv1; float eps; };
struct AneAddParams { uint32_t M, D, num_pieces; };
struct AneAddNormParams { uint32_t M, D, num_pieces; float eps; };
struct WideTreeRoPEParams {
    uint32_t depth_base_pos;
    uint32_t pad[3];
    uint16_t depth[192];
};
static_assert(sizeof(WideTreeRoPEParams) == 400, "WideTreeRoPEParams ABI must be 400 bytes");
struct MtpGatherParams {
    uint32_t B, D;
    float    eps;
    uint32_t V;
    uint32_t in_tok_idx[8];
    uint32_t in_hid_idx[8];
    uint32_t out_hid_idx[8];
};
static constexpr uint32_t GDN_REPLAY_FLAG_SKIP_Q_OUT      = 1u << 0;
static constexpr uint32_t GDN_REPLAY_FLAG_CONV_STATE_ONLY = 1u << 1;
struct PathReplayParams { uint32_t len, pre_pos, Hkv, D, kv_bits, pad0, pad1, pad2; uint32_t path[16]; };
struct GdnWyParams {
    uint32_t M, Hk, Hv, Dk, Dv, num_chunks, sr_salt, flags;
};
static_assert(sizeof(GdnWyParams) == 32, "GdnWyParams ABI must be 32 bytes");
struct GdnTreeWyParams {
    uint32_t M, Hk, Hv, Dk, Dv, v_stride, v_offset, slot_base, out_base, pad0, pad1, pad2;
    int32_t  parent[8];
    uint32_t mask[8];
};
static_assert(sizeof(GdnTreeWyParams) == 112, "GdnTreeWyParams ABI must be 112 bytes");
struct GdnTreeWyCommitParams {
    uint32_t len, Hk, Hv, Dk, Dv, k_slot_base, u_slot_base, sr_salt;
    uint16_t path[192];
};
static_assert(sizeof(GdnTreeWyCommitParams) == 416, "GdnTreeWyCommitParams ABI must be 416 bytes");
struct GdnTreeWy64Params {
    uint32_t M, Hk, Hv, Dk, Dv, v_stride, v_offset, slot_base, out_base, pad0, pad1, pad2;
    int16_t  parent[64];
    uint64_t mask64[64];
};
static_assert(sizeof(GdnTreeWy64Params) == 688, "GdnTreeWy64Params ABI must be 688 bytes");
struct AneBufAddNormParams {
    uint32_t M, D, num_pieces, stride_half0, stride_half1;
    float    eps;
    uint32_t tok_offset, pad0;
};
static_assert(sizeof(AneBufAddNormParams) == 32, "AneBufAddNormParams ABI must be 32 bytes");
struct AneBufPackParams {
    uint32_t M, D, PW, block_rows, stride_half, has_inv1;
    float    eps;
    uint32_t tok_offset;
};
static_assert(sizeof(AneBufPackParams) == 32, "AneBufPackParams ABI must be 32 bytes");
struct DFlashNormParams { uint32_t M, D; float eps; };
struct DFlashConvParams { uint32_t M, D, group_size, stage; };
struct DFlashConvNormParams { uint32_t M, D, group_size, stage, norm_row_start; float eps; };
struct DFlashSkNormParams { uint32_t M, D, sk; float eps; };
struct DFlashSkConvNormParams { uint32_t M, D, group_size, stage, norm_row_start, sk; float eps; };
struct DFlashKvWriteParams { uint32_t M, Hkv, D, pos_start, window; float rope_theta, eps; int32_t rope_offset; };
struct DFlashQkvPrepParams { uint32_t M, Hq, Hkv, D, pos_start; float rope_theta, eps; int32_t rope_offset; };
struct DFlashTopKParams { uint32_t M, V, K, num_chunks; };
struct DFlashCaptureParams { uint32_t M, D, num_targets, slot_idx, src_row_off, dst_row_off; };
struct DFlashHiddenProjParams { uint32_t M, R, D; };

enum UnifiedAttnFlags : uint32_t {
    UATTN_FLAG_HAS_GATE    = 1u << 0,
    UATTN_FLAG_OUT_F16     = 1u << 1,
    UATTN_FLAG_Q_HALF_H8   = 1u << 2,
    UATTN_FLAG_PAGE_COUNTS = 1u << 3,
    UATTN_FLAG_Q_F16       = 1u << 4
};

static inline uint32_t kv_bits_to_quant_mode(int bits) {
    return (bits == 16) ? 0u : ((bits == 8) ? 1u : 2u);
}

// Chooses the number of KV splits for attention with a roofline cost model: memory bandwidth against
// compute, plus the cost of the combine pass. Returns 1 when splitting does not pay off.
static inline uint32_t choose_split_kv(
    uint32_t effective_kv_len,
    uint32_t Q_batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t kv_quant_mode,
    uint32_t gpu_cores,
    double   bw_gbs,
    uint32_t max_split_slots,
    uint32_t bq_override = 0u
) {
    const uint32_t BQ  = (bq_override > 0u) ? bq_override : ((head_dim == 256u) ? 24u : 16u);
    const uint32_t BK  = (head_dim == 256u) ? 16u : 32u;
    const uint32_t gqa = std::max(1u, num_q_heads / std::max(1u, num_kv_heads));
    const uint32_t G_q = num_kv_heads * ((Q_batch * gqa + BQ - 1u) / BQ);

    const uint32_t T = (effective_kv_len + BK - 1u) / BK;
    if (T <= 4u) return 1u;

    const uint32_t S_ws_max   = std::max(1u, max_split_slots / std::max(1u, Q_batch * num_q_heads));
    const uint32_t S_tile_max = (T + 2u) / 4u;
    const uint32_t S_hard_max = std::min({128u, S_ws_max, S_tile_max});
    if (S_hard_max <= 1u) return 1u;

    // Target occupancy: 4 threadgroups per GPU core, chosen by measurement for both BQ = 24 and BQ = 48.
    const uint32_t target_slots = 4u * std::max(1u, gpu_cores);
    if (G_q >= 2u * target_slots) return 1u;

    const double bytes_per_elem = (kv_quant_mode == 0u) ? 2.0 : ((kv_quant_mode == 1u) ? 1.0625 : 0.5625);
    const double bytes_kv_total = 2.0 * double(num_kv_heads) * double(effective_kv_len) * double(head_dim) * bytes_per_elem;
    const double flops_total    = 4.0 * double(Q_batch) * double(num_q_heads) * double(effective_kv_len) * double(head_dim);

    const double bw_bytes_per_us  = std::max(50.0, bw_gbs) * 820.0; // 1 GB/s = 1000 bytes/us, 82% sustained
    const double alu_flops_per_us = double(std::max(1u, gpu_cores)) * 410.0e3 * 0.55;
    const double T_ideal_us       = std::max(bytes_kv_total / bw_bytes_per_us, flops_total / alu_flops_per_us);

    const double bytes_combine_per_s   = double(Q_batch) * double(num_q_heads) * (double(head_dim) * 2.0 + 4.0);
    const double bytes_q_per_s         = double(Q_batch) * double(num_q_heads) * double(head_dim) * 4.0;
    const double tau_combine_launch_us = 5.5;
    const uint32_t p2_waves            = (Q_batch * num_q_heads + target_slots - 1u) / target_slots;

    uint32_t best_S     = 1u;
    double best_cost_us = 1e30;
    double min_ratio    = 1e30;

    for (uint32_t S = 1u; S <= S_hard_max; ++S) {
        const uint32_t total_tgs = G_q * S;
        const uint32_t waves     = (total_tgs + target_slots - 1u) / target_slots;
        const double eff_waves   = double(waves) + 0.06;
        const double ratio       = eff_waves / double(S);
        if (S > 1u && ratio >= min_ratio - 1e-12) continue;
        min_ratio = ratio;

        const double eff_parallel = (double(total_tgs) / eff_waves) / double(target_slots);
        const double T_p1_us      = T_ideal_us / std::max(0.05, eff_parallel);
        const double split_dram   = double(S) * (2.0 * bytes_combine_per_s + bytes_q_per_s);
        const double T_p2_us      = (S == 1u)
            ? 0.0
            : (tau_combine_launch_us + split_dram / bw_bytes_per_us + double(S) * (0.25 + 0.50 * double(p2_waves)));
        const double total_us = T_p1_us + T_p2_us;
        if (total_us < best_cost_us) {
            best_cost_us = total_us;
            best_S = S;
        }
    }
    return best_S;
}

template<typename TreeT>
static inline void fill_dag_masks_from_tree(
    const TreeT& tp, uint32_t* dst, uint32_t& out_min_q_pos, uint32_t& out_max_kv_pos
) {
    const uint32_t n = std::min<uint32_t>(tp.n_nodes, 16u);
    uint32_t mn_qp = (n > 0u) ? UINT32_MAX : tp.mask_base_pos;
    uint32_t mx_kv = (tp.mask_base_pos > 0u) ? (tp.mask_base_pos - 1u) : 0u;
    for (uint32_t qt = 0u; qt < n; ++qt) {
        const uint32_t m = tp.mask[qt];
        uint32_t max_kv = (tp.mask_base_pos > 0u) ? (tp.mask_base_pos - 1u) : 0u;
        if (m != 0u) {
            const uint32_t highest_bit = 31u - static_cast<uint32_t>(__builtin_clz(m));
            max_kv = tp.mask_base_pos + highest_bit;
        }
        const uint32_t seq_qp = tp.mask_base_pos + tp.depth[qt];
        mn_qp = std::min(mn_qp, seq_qp);
        mx_kv = std::max(mx_kv, max_kv);
        uint32_t* row = dst + static_cast<size_t>(qt) * 8u;
        row[0] = max_kv;
        row[1] = seq_qp;
        row[2] = m;
        row[3] = 0u;
        row[4] = 0u;
        row[5] = 0u;
        row[6] = 0u;
        row[7] = 0u;
    }
    out_min_q_pos  = mn_qp;
    out_max_kv_pos = mx_kv;
}

static inline AneShareParams make_ane_share_params(const AneShareLayer& sl, uint32_t M) {
    AneShareParams ap{};
    ap.M = M;
    ap.HID = sl.hidden_size;
    ap.INTER = sl.intermediate_size;
    ap.SUB = sl.sub_size;
    ap.DK = sl.dk_size;
    ap.n_subblocks = sl.n_subblocks;
    std::memcpy(ap.lin_base_w, sl.lin_base_w, sizeof(ap.lin_base_w));
    std::memcpy(ap.lin_chunk_w, sl.lin_chunk_w, sizeof(ap.lin_chunk_w));
    std::memcpy(ap.lin_hdr_w, sl.lin_hdr_w, sizeof(ap.lin_hdr_w));
    return ap;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

static std::string resolve_auto_dflash_dir(const std::string& model_dir, int hidden_size, int vocab_size, int num_layers) {
    namespace fs = std::filesystem;

    auto is_valid_dflash_dir = [&](const fs::path& dir) -> bool {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return false;
        fs::path cfg_path = dir / "config.json";
        if (!fs::is_regular_file(cfg_path, ec)) return false;

        bool has_safetensors = false;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (entry.path().extension() == ".safetensors") {
                std::error_code e2;
                if (fs::is_regular_file(entry.path(), e2)) {
                    has_safetensors = true;
                    break;
                }
            }
        }
        if (!has_safetensors) return false;

        try {
            Json j = parse_json(read_file_to_string(cfg_path.string()));
            if (!j.is_object()) return false;
            bool saw_hidden = false, saw_vocab = false;
            auto check_dims = [&](const Json& obj) -> bool {
                if (obj.contains("hidden_size") && obj["hidden_size"].is_number()) {
                    saw_hidden = true;
                    if (static_cast<int>(obj["hidden_size"].as_int(-1)) != hidden_size) return false;
                }
                if (obj.contains("vocab_size") && obj["vocab_size"].is_number()) {
                    saw_vocab = true;
                    if (static_cast<int>(obj["vocab_size"].as_int(-1)) != vocab_size) return false;
                }
                if (obj.contains("dflash_config") && obj["dflash_config"].is_object()) {
                    const Json& dc = obj["dflash_config"];
                    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
                        for (const auto& idv : dc["target_layer_ids"].as_array()) {
                            int lid = static_cast<int>(idv.as_int(-1));
                            if (lid < 0 || lid >= num_layers) return false;
                        }
                    }
                }
                return true;
            };
            if (!check_dims(j)) return false;
            if (j.contains("text_config") && j["text_config"].is_object()) {
                if (!check_dims(j["text_config"])) return false;
            }
            return saw_hidden && saw_vocab;
        } catch (...) {
            return false;
        }
    };

    auto scan_hf_snapshots = [&](const fs::path& snaps_dir) -> std::string {
        std::error_code ec;
        if (!fs::is_directory(snaps_dir, ec)) return "";
        std::vector<std::pair<fs::file_time_type, fs::path>> snaps;
        for (const auto& entry : fs::directory_iterator(snaps_dir, ec)) {
            if (ec) break;
            std::error_code e2;
            if (!fs::is_directory(entry.path(), e2)) continue;
            auto mtime = fs::last_write_time(entry.path(), e2);
            if (e2) mtime = fs::file_time_type::min();
            snaps.emplace_back(mtime, entry.path());
        }
        std::sort(snaps.begin(), snaps.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first; // newest mtime first
            return a.second.string() > b.second.string();
        });
        for (const auto& sp : snaps) {
            if (is_valid_dflash_dir(sp.second)) return sp.second.string();
        }
        return "";
    };

    std::string base = model_dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();

    // 1. <model_dir>/dflash
    fs::path c1 = fs::path(base) / "dflash";
    if (is_valid_dflash_dir(c1)) return c1.string();

    // 2. <model_dir>-dflash
    fs::path c2(base + "-dflash");
    if (is_valid_dflash_dir(c2)) return c2.string();

    const char* home_env = std::getenv("HOME");
    if (home_env && home_env[0] != '\0') {
        fs::path home(home_env);

        // 3. $HOME/models/Qwen3.8-27B-DFlash2
        fs::path c3 = home / "models" / "Qwen3.8-27B-DFlash2";
        if (is_valid_dflash_dir(c3)) return c3.string();

        // 4. $HOME/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/
        std::string c4 = scan_hf_snapshots(
            home / ".cache" / "huggingface" / "hub" / "models--incoai--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!c4.empty()) return c4;

        // 5. $HOME/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/
        std::string c5 = scan_hf_snapshots(
            home / ".cache" / "huggingface" / "hub" / "models--z-lab--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!c5.empty()) return c5;
    }

    return "";
}

} // namespace

template <typename W>
static inline bool q4_is_aligned16(const W& w) {
    return ((w.w.offset & 15u) == 0u) && ((w.s.offset & 1u) == 0u) && ((w.b.offset & 1u) == 0u) &&
           ((w.in_dim & 31u) == 0u);
}

template <typename W>
static inline bool q4_pair_aligned16(const W& a, const W& b) {
    return q4_is_aligned16(a) && q4_is_aligned16(b);
}

Qwen38Model::Q4Weight Qwen38Model::load_q4(const SafetensorsStore& st, const std::string& prefix,
                                           int expect_out, int expect_in) {
    Q4Weight q;
    q.w = st.get(prefix + ".weight");
    q.s = st.get(prefix + ".scales");
    q.b = st.get(prefix + ".biases");
    if (q.w.shape.size() != 2) {
        throw std::runtime_error(prefix + ".weight: expected a 2-D packed 4-bit weight");
    }
    q.out_dim = static_cast<uint32_t>(q.w.shape[0]);
    q.in_dim = static_cast<uint32_t>(q.w.shape[1] * 8);
    // Kernels size their buffers from config.json, so a weight of another size would read and write past them.
    if ((expect_out > 0 && q.out_dim != static_cast<uint32_t>(expect_out)) ||
        (expect_in > 0 && q.in_dim != static_cast<uint32_t>(expect_in))) {
        throw std::runtime_error(prefix + ".weight is " + std::to_string(q.out_dim) + " x " + std::to_string(q.in_dim) +
                                 " but config.json implies " + (expect_out > 0 ? std::to_string(expect_out) : "any") +
                                 " x " + (expect_in > 0 ? std::to_string(expect_in) : "any"));
    }
    return q;
}

// ANE arguments of the constructor, and the pack directory and tag that resolve_ane_pack derives from them.
// ane_share_layers refers to the constructor argument, which resolve_ane_pack sets to 0 for the CoreML-only path.
struct Qwen38Model::AneCtorState {
    const std::string& ane_models_dir;
    const std::string& ane_tag;
    int& ane_share_layers;
    int ane_rows;
    bool ane_conv4d;
    bool ane_share_explicit;
    std::string resolved_ane{};  // empty selects the GPU-only path
    std::string effective_tag{};
};

Qwen38Model::Qwen38Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len,
                         const std::string& mtp_dir, int mtp_depth, bool enable_pld,
                         const std::string& ane_models_dir, const std::string& ane_tag,
                         int kv_bits, int ane_share_layers, int sparse_kv_budget,
                         const std::string& dflash_dir, int ane_rows,
                         bool ane_conv4d, bool ane_share_explicit)
    : ctx_(ctx), max_seq_len_(max_seq_len), kv_bits_(kv_bits), sparse_kv_budget_(sparse_kv_budget),
      pld_enabled_(enable_pld),
      mtp_depth_(std::clamp(mtp_depth, 1, MAX_VERIFY - 1)) {
    if (kv_bits_ != 16 && kv_bits_ != 8 && kv_bits_ != 4) {
        throw std::runtime_error("Unsupported --kv-bits value (expected 16, 8, or 4): " + std::to_string(kv_bits_));
    }
    auto t0 = std::chrono::steady_clock::now();

    std::string shader_dir = MOMETAL_SHADER_DIR;
    load_base_pipelines(shader_dir);
    // The Q4, GDN-WY, wide-DAG, ANE, MTP, flat-KV and BitScreen pipelines are compiled further down, only
    // for the features and weight alignments of the loaded model.

    Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    read_config(cfg, tc);
    compile_attn_pipelines();
    probe_metal4_backend();

    AneCtorState ane_st{ane_models_dir, ane_tag, ane_share_layers, ane_rows, ane_conv4d, ane_share_explicit};
    resolve_ane_pack(model_dir, ane_st);
    // The main store skips the vision weights: the vision tower loads them on the first image. It also skips
    // an untied embed_tokens, which is loaded later through CpuMmapQ4Weight or embed_store_ (see below).
    const bool tie_word_embeddings = tc.contains("tie_word_embeddings")
        ? tc["tie_word_embeddings"].as_bool(false)
        : (cfg.contains("tie_word_embeddings") ? cfg["tie_word_embeddings"].as_bool(false) : false);
    std::vector<std::string> skip_prefixes = {
        "vision_tower.",
        "model.visual.",
        "visual."
    };
    if (!tie_word_embeddings) {
        skip_prefixes.push_back("language_model.model.embed_tokens.");
        skip_prefixes.push_back("model.language_model.embed_tokens.");
        skip_prefixes.push_back("model.embed_tokens.");
    }
    std::string resolved_dflash;
    if (!dflash_dir.empty() && dflash_dir != "off" && dflash_dir != "none") {
        if (dflash_dir == "auto") {
            resolved_dflash = resolve_auto_dflash_dir(model_dir, hidden_size_, vocab_size_, num_layers_);
        } else {
            resolved_dflash = dflash_dir;
        }
    }
    const bool want_dflash = !resolved_dflash.empty();
    if (want_dflash || mtp_dir == "off" || mtp_dir == "none") {
        skip_prefixes.push_back("mtp.");
    }
    init_ane(ane_st.resolved_ane, ane_st.effective_tag, ane_share_layers, shader_dir, skip_prefixes);

    std::string model_pfx = load_weight_store(model_dir, skip_prefixes, tie_word_embeddings);
    size_t kv_bytes = load_layers(model_pfx);

    // Residency registrations made in the constructor (for example KV slab 0) are removed from
    // ctx_.residency_set() if the constructor throws, before the member buffers are destroyed.
    struct CtorResidencyGuard {
        Qwen38Model* self;
        bool committed = false;
        ~CtorResidencyGuard() {
            if (!committed && self->ctx_.supports_residency_set()) {
                std::vector<id> dead = self->resident_slab_bufs_;
                dead.insert(dead.end(), self->keep_warm_bufs_.begin(), self->keep_warm_bufs_.end());
                if (self->scratch_heap_ != nil) dead.push_back(self->scratch_heap_);
                if (!dead.empty()) {
                    self->ctx_.remove_resident_allocations(dead, /*commit_now=*/true);
                }
                self->resident_slab_bufs_.clear();
                self->keep_warm_bufs_.clear();
            }
        }
    } ctor_res_guard{this, false};

    init_kv_pool(kv_bytes);

    // Scratch row capacities, computed before the MTP buffers, which are sized by C_attn. With the ANE,
    // attention and MTP scratch hold one half plus a 64-row GPU tail (512 + 64 rows with the defaults).
    // MLP scratch stays at chunk_size_ rows.
    size_t C_mlp  = static_cast<size_t>(chunk_size_);
    size_t C_attn = (ane_ && ane_->ready())
        ? std::max(std::max<size_t>(C_mlp, 512u),
                   static_cast<size_t>(ane_->active_subs() * ane_->block_rows() + 64))
        : std::max<size_t>(C_mlp, 512u);
    c_attn_ = C_attn;

    load_dflash(want_dflash, resolved_dflash, shader_dir, C_attn, kv_bytes);
    load_mtp(model_dir, mtp_dir, C_attn, kv_bytes);
    compile_weight_pipelines();
    init_kgen_mlp();
    init_stage_prof();
    init_gen_gdn();
    init_gen_attn();
    init_gen_attn_rest();
    init_gen_gdn_rest();
    init_gen_dflash();
    init_gen_proj();
    init_gen_d1();
    alloc_verify_buffers(kv_bytes);
    load_embed_tokens(model_dir, model_pfx);

    // Vision tower, created lazily: no vision memory or shader compilation until the first image.
    vision_ = QwenVisionTower::create_lazy(ctx_, model_dir);

    alloc_scratch_buffers(C_mlp, C_attn);
    init_bitscreen(kv_bytes);
    load_special_tokens(cfg, tc, model_dir);

    if (mtp_loaded_ || dflash_loaded_) {
        init_draft_row_map();
    }

    fill_model_info(model_dir, kv_bytes);

    reset();

    collect_keep_warm_buffers();
    ctx_.flush_pso_cache();
    last_ane_warm_ = std::chrono::steady_clock::now();
    has_ane_warm_ = true;

    auto t1 = std::chrono::steady_clock::now();
    info_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ctor_res_guard.committed = true;
}

id Qwen38Model::pso_q4_a16(const std::string& fn, bool is_swiglu) {
    PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true)
                                : PipelineHints::q4_weights(/*tg_mult32=*/true);
    return ctx_.pipeline_u32_constants("common", fn, fn + "_a16", {}, {{30u, true}}, h);
}

id Qwen38Model::make_lmh_max(const std::string& fn, bool indexed, bool a16) {
    std::vector<std::pair<uint32_t, bool>> bc = {{5u, indexed}};
    if (a16) bc.push_back({30u, true});
    PipelineHints h = PipelineHints::q4_weights(/*tg_mult32=*/true);
    return ctx_.pipeline_u32_constants("common", fn, "", {}, bc, h);
}

id Qwen38Model::make_q_prep(bool hier, uint32_t pos_mode) {
    std::string key = "h" + std::to_string(hier ? 1 : 0) + "_p" + std::to_string(pos_mode);
    return ctx_.pipeline_u32_constants("qwen38", "qwen_full_attn_q_prep_unified", key,
                                       {{1u, pos_mode}}, {{3u, hier}});
}

id Qwen38Model::make_kv_prep(uint32_t bits, uint32_t pos_mode, bool paged) {
    std::string key = "b" + std::to_string(bits) + "_p" + std::to_string(pos_mode) + (paged ? "_pg" : "_fl");
    return ctx_.pipeline_u32_constants("qwen38", "qwen_full_attn_kv_prep_unified", key,
                                       {{0u, bits}, {1u, pos_mode}}, {{2u, paged}});
}

id Qwen38Model::make_hier_prefill(uint32_t bits, bool paged) {
    std::string key = "b" + std::to_string(bits) + (paged ? "_pg" : "_fl");
    return ctx_.pipeline_u32_constants("qwen38", "qwen_gqa_prefill_flash_hier_unified", key,
                                       {{0u, bits}}, {{2u, paged}});
}

id Qwen38Model::make_quest_bounds(uint32_t bits, bool paged) {
    std::string key = "b" + std::to_string(bits) + (paged ? "_pg" : "_fl");
    return ctx_.pipeline_u32_constants("qwen38", "qwen_quest_build_bounds_unified", key,
                                       {{0u, bits}}, {{2u, paged}});
}

void Qwen38Model::load_base_pipelines(const std::string& shader_dir) {
    ctx_.load_shader_file("common", shader_dir + "/common.metal");
    ctx_.load_shader_file("unified_attn", shader_dir + "/unified_attn.metal");
    ctx_.load_shader_file("qwen38", shader_dir + "/qwen38.metal");

    pso_embed_           = ctx_.pipeline("common", "embed_q4_g64_f32");
    pso_mma_sk_reduce_   = ctx_.pipeline("common", "mma_qmm8_sk_reduce");
    pso_mma_sk_reduce_norm_f16_      = ctx_.pipeline_u32_constants("common", "mma_qmm8_sk_reduce_rmsnorm_f16_unified", "", {}, {{4u, false}});
    pso_mma_sk_reduce_dual_norm_f16_ = ctx_.pipeline_u32_constants("common", "mma_qmm8_sk_reduce_rmsnorm_f16_unified", "", {}, {{4u, true}});
    pso_mma_sk_reduce_rmsnorm_mt_p1_ = ctx_.pipeline("common", "mma_sk_reduce_rmsnorm_mt_p1");
    pso_mma_sk_reduce_rmsnorm_mt_p2_ = ctx_.pipeline_u32_constants("common", "mma_sk_reduce_rmsnorm_mt_p2_unified", "", {}, {{4u, false}});
    pso_mma_sk_reduce_dual_norm_mt_p2_ = ctx_.pipeline_u32_constants("common", "mma_sk_reduce_rmsnorm_mt_p2_unified", "", {}, {{4u, true}});
    pso_qmm_q4_smalln_f16x_    = ctx_.pipeline("common", "qmm_q4_g64_smalln_f16x");
    pso_qmm_q4_in_proj_ab16_f16x_ = ctx_.pipeline("common", "qmm_q4_g64_in_proj_ab16_f16x");
    pso_mma_in_proj_ab_f16x_   = ctx_.pipeline("common", "mma_qmm8_in_proj_ab_f16x");
    pso_rmsnorm_         = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, false}, {4u, false}});
    pso_rmsnorm_f16_     = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, true},  {4u, false}});
    pso_rmsnorm_dual_    = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, true},  {4u, true}});
    pso_swiglu_f16_      = ctx_.pipeline_u32_constants("common", "swiglu_f32_unified", "", {}, {{3u, true}});
    pso_copy_            = ctx_.pipeline("common", "vec_copy_f32");
    pso_argmax1_         = ctx_.pipeline("common", "argmax_stage1");
    pso_argmax2_         = ctx_.pipeline("common", "argmax_stage2");
    pso_logit_max2_      = ctx_.pipeline("common", "logit_max_stage2");
    pso_logit_compact_   = ctx_.pipeline("common", "logit_compact_scan");

    pso_gdn_prework_fused_            = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_unified", "dec_f32", {}, {{5u, false}, {6u, false}});
    pso_gdn_prework_tree_             = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_tree_unified",   "narrow", {}, {{7u, false}});
    pso_gdn_prework_replay_path_      = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_replay_unified", "narrow", {}, {{7u, false}});
    pso_gdn_rec_tree_                 = ctx_.pipeline("qwen38", "qwen_gdn_recurrence_tree");

    pso_fa_q_prep_[0][0]  = make_q_prep(false, 0u);
    pso_fa_q_prep_[1][0]  = make_q_prep(true,  0u);
    pso_fa_q_prep_[0][1]  = make_q_prep(false, 1u);
    pso_fa_q_prep_[1][1]  = make_q_prep(true,  1u);
    pso_fa_q_prep_[0][2]  = make_q_prep(false, 2u);
    pso_scatter_embeds_   = ctx_.pipeline("qwen38", "qwen_scatter_embeds");
    pso_kv_copy_page_     = ctx_.pipeline("qwen38", "qwen_kv_copy_page");
    pso_kv_compact_paged_ = ctx_.pipeline_u32_constants("qwen38", "qwen_kv_compact_paged_unified", "narrow", {}, {{7u, false}});
    pso_kv_paged_transfer_ = ctx_.pipeline("qwen38", "qwen_kv_paged_transfer");
    pso_copy_hid_path_    = ctx_.pipeline("qwen38", "qwen_copy_hid_path");

    {
        const uint32_t kb = static_cast<uint32_t>(kv_bits_);
        pso_fa_kv_prep_paged_[0]   = make_kv_prep(kb, 0u, true);
        pso_fa_kv_prep_paged_[1]   = make_kv_prep(kb, 1u, true);
        pso_fa_kv_prep_paged_[2]   = make_kv_prep(kb, 2u, true);
        pso_fa_prefill_hier_paged_ = make_hier_prefill(kb, true);
        if (sparse_kv_budget_ > 0) {
            pso_quest_build_bounds_paged_ = make_quest_bounds(kb, true);
        }
    }
    if (sparse_kv_budget_ > 0) {
        pso_quest_score_pages_          = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_score_pages_unified", "s1",  {}, {{10u, false}});
        pso_quest_select_topk_          = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_select_topk_unified", "s1",  {}, {{10u, false}});
        pso_quest_score_pages_mblock8_  = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_score_pages_unified", "mb8", {}, {{10u, true}});
        pso_quest_select_topk_mblock8_  = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_select_topk_unified", "mb8", {}, {{10u, true}});
    }
}

void Qwen38Model::read_config(const Json& cfg, const Json& tc) {
    hidden_size_        = static_cast<int>(tc["hidden_size"].as_int(5120));
    intermediate_size_  = static_cast<int>(tc["intermediate_size"].as_int(17408));
    num_layers_         = static_cast<int>(tc["num_hidden_layers"].as_int(64));
    vocab_size_         = static_cast<int>(tc["vocab_size"].as_int(248320));
    full_attn_interval_ = static_cast<int>(tc["full_attention_interval"].as_int(4));
    num_heads_          = static_cast<int>(tc["num_attention_heads"].as_int(24));
    num_kv_heads_       = static_cast<int>(tc["num_key_value_heads"].as_int(4));
    head_dim_           = static_cast<int>(tc["head_dim"].as_int(256));
    rms_eps_            = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    lin_num_k_heads_    = static_cast<int>(tc["linear_num_key_heads"].as_int(16));
    lin_num_v_heads_    = static_cast<int>(tc["linear_num_value_heads"].as_int(48));
    lin_head_k_dim_     = static_cast<int>(tc["linear_key_head_dim"].as_int(128));
    lin_head_v_dim_     = static_cast<int>(tc["linear_value_head_dim"].as_int(128));
    lin_conv_dim_       = 2 * lin_num_k_heads_ * lin_head_k_dim_ + lin_num_v_heads_ * lin_head_v_dim_;

    double partial_rot = tc["partial_rotary_factor"].as_double(0.25);
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const auto& rp = tc["rope_parameters"];
        if (rp.contains("partial_rotary_factor")) partial_rot = rp["partial_rotary_factor"].as_double(0.25);
        if (rp.contains("rope_theta")) rope_theta_ = static_cast<float>(rp["rope_theta"].as_double(10000000.0));
    }
    rotary_dim_ = static_cast<int>(std::round(head_dim_ * partial_rot));
    image_token_id_ = static_cast<int>(cfg["image_token_id"].as_int(248056));

    // ane_min_ is the shortest prefill chunk sent to the ANE. It rises with the GPU core count.
    const int est_gpu_cores = ctx_.estimated_gpu_cores();
    ane_min_ = (est_gpu_cores <= 12) ? 64
             : ((est_gpu_cores <= 20) ? 96
             : ((est_gpu_cores <= 32) ? 128
             : ((est_gpu_cores >= 60) ? 320 : 176)));
}

void Qwen38Model::compile_attn_pipelines() {
    // Attention pipelines, specialized on FC_HEAD_DIM (20), FC_GQA_RATIO (21) and FC_KV_QUANT_MODE (22).
    const uint32_t gqa = static_cast<uint32_t>(num_heads_ / std::max(1, num_kv_heads_));
    const uint32_t qm  = kv_bits_to_quant_mode(kv_bits_);
    const std::string key = "d" + std::to_string(head_dim_) + "_g" + std::to_string(gqa) + "_q" + std::to_string(qm);
    pso_unified_attn_p1_ = ctx_.pipeline_u32_constants(
        "unified_attn", "mometal_unified_attn_p1", key,
        {{20u, static_cast<uint32_t>(head_dim_)}, {21u, gqa}, {22u, qm}});
    if (head_dim_ == 256) {
        pso_unified_attn_p1_2d_ = ctx_.pipeline_u32_constants(
            "unified_attn", "mometal_unified_attn_p1_2d", key,
            {{20u, 256u}, {21u, gqa}, {22u, qm}});
        pso_unified_attn_p1_2d_bq48_ = ctx_.pipeline_u32_constants(
            "unified_attn", "mometal_unified_attn_p1_2d_bq48", key,
            {{20u, 256u}, {21u, gqa}, {22u, qm}});
        pso_unified_attn_p1_m1_reg_ = ctx_.pipeline_u32_constants(
            "unified_attn", "mometal_unified_attn_p1_m1_reg", key,
            {{20u, 256u}, {21u, gqa}, {22u, qm}});
        // Register-direct paged decode attention: threadgroup 128, specialized on FC_REG4D_NQ8 (23).
        const PipelineHints reg4d_h{true, 128u, 0u};
        const uint32_t reg4d_nq8[3] = {
            1u, // [0]: one tile of 8 Q rows
            2u, // [1]: tiles of 16 Q rows; one tile for 9..16 rows, two for 25..32
            3u, // [2]: tiles of 24 Q rows; one tile for 17..24 rows, two for 33..48
        };
        for (int ri = 0; ri < 3; ++ri) {
            const uint32_t nq8 = reg4d_nq8[ri];
            const std::string rkey = key + "_nq" + std::to_string(nq8);
            pso_unified_attn_p1_reg4d_[ri] = ctx_.pipeline_u32_constants(
                "unified_attn", "mometal_unified_attn_p1_reg4d", rkey,
                {{20u, 256u}, {21u, gqa}, {22u, qm}, {23u, nq8}},
                {}, reg4d_h);
        }
    }
    pso_unified_attn_p2_ = ctx_.pipeline_u32_constants(
        "unified_attn", "mometal_unified_attn_combine_p2", "d" + std::to_string(head_dim_),
        {{20u, static_cast<uint32_t>(head_dim_)}});
}

void Qwen38Model::probe_metal4_backend() {
    // Metal 4 matmul backend (mpp::tensor_ops::matmul2d). Enabled on Apple10 GPUs with Metal 4 support.
    // MOMETAL_FORCE_METAL4=1 drops the Apple10 requirement; MOMETAL_DISABLE_METAL4=1 turns the backend off.
    const char* f_m4 = std::getenv("MOMETAL_FORCE_METAL4");
    const char* d_m4 = std::getenv("MOMETAL_DISABLE_METAL4");
    const bool force_m4   = (f_m4 && std::string(f_m4) == "1");
    const bool disable_m4 = (d_m4 && std::string(d_m4) == "1");
    if (ctx_.supports_metal4() && !disable_m4 && (ctx_.supports_apple10() || force_m4)) {
        metal4_nax_active_ = ctx_.load_library_metal4("m4_matmul", std::string(MOMETAL_SHADER_DIR) + "/m4_matmul.metal");
    }
}

void Qwen38Model::resolve_ane_pack(const std::string& model_dir, AneCtorState& st) {
    const std::string& ane_models_dir = st.ane_models_dir;
    const std::string& ane_tag = st.ane_tag;
    int& ane_share_layers = st.ane_share_layers;
    const int ane_rows = st.ane_rows;
    const bool ane_conv4d = st.ane_conv4d;
    const bool ane_share_explicit = st.ane_share_explicit;

    // ANE MLP accelerator over CoreML and IOSurfaces. With ane_share_layers > 0 the GPU reads the ANE's
    // compiled model.hwx, so the MLP weights exist once. With ane_share_layers == 0 (--no-ane-share) the ANE
    // is loaded through CoreML only and /Library/Caches/com.apple.aned is not probed.
    std::string resolved_ane = ane_models_dir;
    std::string auto_fmt = resolve_ane_build_format("auto");
    std::string effective_tag = ane_tag;
    if (resolved_ane.empty() || resolved_ane == "off" || resolved_ane == "none") {
        resolved_ane.clear();
    } else if (ane_share_layers > 0) {
        int aned_err = 0;
        if (!can_access_aned_cache(&aned_err)) {
            const bool prefer_m4_gpu = metal4_nax_active_ && ctx_.supports_apple10();
            uint64_t base_bytes = estimate_model_safetensors_bytes(model_dir);
            if (base_bytes == 0) {
                base_bytes = static_cast<uint64_t>(num_layers_) *
                    (3ull * static_cast<uint64_t>(hidden_size_) * static_cast<uint64_t>(intermediate_size_) +
                     4ull * static_cast<uint64_t>(hidden_size_) * static_cast<uint64_t>(hidden_size_)) *
                    55ull / 100ull;
            }
            const uint64_t ane_extra_bytes =
                static_cast<uint64_t>(num_layers_) * 3ull * static_cast<uint64_t>(hidden_size_) *
                static_cast<uint64_t>(intermediate_size_) * 60ull / 100ull + (512ull << 20);
            const uint64_t reserve_bytes = (base_bytes >= (4ull << 30)) ? (4ull << 30) : (2ull << 30);
            const uint64_t total_ram = query_physical_ram_bytes();
            const uint64_t needed_bytes = base_bytes + ane_extra_bytes + reserve_bytes;
            const bool ram_ok = (total_ram > 0) && (needed_bytes <= (total_ram * 85ull / 100ull));
            const double extra_gib = static_cast<double>(ane_extra_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double needed_gib = static_cast<double>(needed_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double ram_gib = static_cast<double>(total_ram) / (1024.0 * 1024.0 * 1024.0);

            if (ane_share_explicit) {
                std::fprintf(stderr,
                             "[ane-share] Explicit --ane-share requires readable /Library/Caches/com.apple.aned (%s); "
                             "refusing silent 2-copy CoreML fallback (+%.1f GiB RAM) and falling back to GPU-only.\n"
                             "[ane-share] (Pass --no-ane-share to explicitly opt into 2-copy CoreML ANE.)\n",
                             std::strerror(aned_err), extra_gib);
                resolved_ane.clear();
            } else if (!prefer_m4_gpu && ram_ok) {
                // Continue as with --no-ane-share: CoreML ANE with a second copy of the MLP weights.
                ane_share_layers = 0;
                std::fprintf(stderr,
                             "[ane] SIP restricts /Library/Caches/com.apple.aned; auto-enabling SIP-safe CoreML ANE prefill (--no-ane-share, ~+%.1f GiB RAM on %.0f GiB Mac).\n"
                             "[ane] (Pass --ane-models off for GPU-only, or disable SIP + read ACL for single-copy --ane-share.)\n",
                             extra_gib, ram_gib);
            } else if (prefer_m4_gpu) {
                std::fprintf(stderr,
                             "[ane-share] SIP restricts /Library/Caches/com.apple.aned; keeping M5 Metal 4 GPU-only prefill (0 B extra RAM; pass --no-ane-share to force CoreML ANE).\n");
                resolved_ane.clear();
            } else {
                std::fprintf(stderr,
                             "[ane-share] Cannot read /Library/Caches/com.apple.aned (%s); RAM headroom tight for 2-copy CoreML ANE (~%.1f GiB needed on %.0f GiB Mac), falling back to GPU-only.\n"
                             "[ane-share] (Pass --no-ane-share to force 2-copy CoreML ANE ~+%.1f GiB RAM, or disable SIP + read ACL for single-copy --ane-share.)\n",
                             std::strerror(aned_err), needed_gib, ram_gib, extra_gib);
                resolved_ane.clear();
            }
        }
    }

    auto pack_valid = [&](const std::string& p, const std::string& tag_chk, bool require_meta,
                          int exp_rows = 0, int exp_c4d = -1, bool log_reject = false) {
        std::string reason;
        if (verify_ane_pack_matches_model(model_dir, p, tag_chk, require_meta, exp_rows, exp_c4d, &reason)) {
            return true;
        }
        std::error_code ec;
        if (log_reject && std::filesystem::is_directory(p, ec) && !ec) {
            std::fprintf(stderr, "[ane] Ignoring stale/incomplete ANE pack %s (%s)\n", p.c_str(), reason.c_str());
        }
        return false;
    };
    if (resolved_ane == "auto") {
        std::string want_fmt = (ane_tag == "lut4" || ane_tag == "hf4" || ane_tag == "nf4") ? ane_tag : auto_fmt;
        std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
        std::string c1 = model_dir + "/ane-models";
        std::string c2 = model_dir + "-ane";
        std::string c3_pref = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/ane_conv4d);
        std::string c3_alt  = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/!ane_conv4d);
        if (ane_share_layers == 0) {
            std::string c3_r256 = default_ane_cache_dir(model_dir, want_fmt, 256, /*conv4d=*/ane_conv4d);
            if (pack_valid(c3_pref, want_tag, true, ane_rows, ane_conv4d ? 1 : 0, true)) resolved_ane = c3_pref;
            else if (pack_valid(c3_r256, want_tag, true, 256, ane_conv4d ? 1 : 0)) resolved_ane = c3_r256;
            else if (ane_conv4d && pack_valid(c3_alt, want_tag, true, ane_rows, 0)) resolved_ane = c3_alt;
            else if (pack_valid(c1, want_tag, false, 0, -1, true)) resolved_ane = c1;
            else if (pack_valid(c2, want_tag, false, 0, -1, true)) resolved_ane = c2;
            else resolved_ane.clear();
        } else {
            if (ane_rows == 256 && pack_valid(c1, want_tag, false, 0, -1, true)) resolved_ane = c1;
            else if (ane_rows == 256 && pack_valid(c2, want_tag, false, 0, -1, true)) resolved_ane = c2;
            else if (pack_valid(c3_pref, want_tag, true, ane_rows, ane_conv4d ? 1 : 0, true)) resolved_ane = c3_pref;
            else if (ane_conv4d && pack_valid(c3_alt, want_tag, true, ane_rows, 0)) resolved_ane = c3_alt;
            else resolved_ane.clear();
        }
        if (resolved_ane.empty()) {
            // No valid pack found: build the ANE MLP models into the cache directory (build_ane_mlps_native).
            AneBuildOptions bopt;
            bopt.model_dir = model_dir;
            bopt.out_dir = c3_pref;
            bopt.format = want_fmt;
            bopt.tag = (ane_tag == "auto" || ane_tag.empty()) ? "auto" : ane_tag;
            bopt.rows = ane_rows;
            bopt.conv4d = ane_conv4d;
            auto bres = build_ane_mlps_native(bopt);
            if (bres.ok) {
                resolved_ane = bres.out_dir;
                effective_tag = bres.tag;
            } else {
                std::fprintf(stderr, "[ane-build] Auto-build failed (%s); falling back to GPU-only\n", bres.error.c_str());
                resolved_ane.clear();
            }
        }
    } else if (!resolved_ane.empty()) {
        // Explicit --ane-models <dir>: validate the pack before using it, and build into the directory if invalid.
        std::string want_fmt = (ane_tag == "lut4" || ane_tag == "hf4" || ane_tag == "nf4") ? ane_tag : auto_fmt;
        std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
        if (!pack_valid(resolved_ane, want_tag, /*require_meta=*/false, 0, -1, true)) {
            AneBuildOptions bopt;
            bopt.model_dir = model_dir;
            bopt.out_dir = resolved_ane;
            bopt.format = want_fmt;
            bopt.tag = want_tag;
            bopt.rows = ane_rows;
            bopt.conv4d = ane_conv4d;
            auto bres = build_ane_mlps_native(bopt);
            if (bres.ok) {
                effective_tag = bres.tag;
            } else {
                std::fprintf(stderr, "[ane-build] Build into %s failed (%s); falling back to GPU-only\n",
                             resolved_ane.c_str(), bres.error.c_str());
                resolved_ane.clear();
            }
        }
    }
    st.resolved_ane = resolved_ane;
    st.effective_tag = effective_tag;
}

void Qwen38Model::init_ane(const std::string& resolved_ane, const std::string& effective_tag, int ane_share_layers,
                           const std::string& shader_dir, std::vector<std::string>& skip_prefixes) {
    if (!resolved_ane.empty()) {
        try {
            ane_ = std::make_unique<AneMlpEngine>(ctx_, resolved_ane, num_layers_, hidden_size_, effective_tag, /*defer_warmup=*/true);
            if (ane_ && ane_->ready() && ane_->block_rows() < 96) {
                std::fprintf(stderr,
                             "[ane] Pack %s was built for %d rows; packs below 96 rows are no longer supported. "
                             "Rebuild with `mometal build-ane` (default 256 rows). Continuing GPU-only.\n",
                             resolved_ane.c_str(), ane_->block_rows());
                ane_.reset();
            }
            if (ane_ && ane_->ready()) {
                if (ane_->is_conv4d()) {
                    // Pack and add kernels for the 4D conv1x1 layout (planar R16Float IOSurfaces).
                    pso_ane_prep_f16_       = ctx_.pipeline_u32_constants("qwen38", "qwen_rmsnorm_ane_prep_f16_unified", "tex", {}, {{8u, false}});
                    pso_ane_transpose_pack_ = ctx_.pipeline_u32_constants("qwen38", "qwen_ane_pack_conv4d_unified",      "tex", {}, {{8u, false}});
                    pso_ane_add_tiled32_    = ctx_.pipeline("qwen38", "qwen_ane_add_conv4d_tiled32");
                    if (ane_->has_mtl_buffers()) {
                        pso_ane_add_rmsnorm_conv4d_buf_ = ctx_.pipeline("qwen38", "qwen_ane_add_rmsnorm_conv4d_buf");
                        pso_ane_prep_buf_f16_           = ctx_.pipeline_u32_constants("qwen38", "qwen_rmsnorm_ane_prep_f16_unified", "buf", {}, {{8u, true}});
                        pso_ane_pack_conv4d_buf_        = ctx_.pipeline_u32_constants("qwen38", "qwen_ane_pack_conv4d_unified",      "buf", {}, {{8u, true}});
                    }
                } else {
                    pso_ane_pack_         = ctx_.pipeline("qwen38", "qwen_rmsnorm_ane_pack");
                    pso_ane_add_          = ctx_.pipeline("qwen38", "qwen_ane_add_output");
                    pso_ane_add_norm_f16_ = ctx_.pipeline("qwen38", "qwen_ane_add_and_rmsnorm_f16");
                }
                if (ane_share_layers <= 0) {
                    // --no-ane-share: ANE prefill through CoreML, without sharing model.hwx with the GPU.
                    ane_->start_warmup_async();
                } else {
                    // Check the manifest first. When it covers every layer, the warm-up runs in the background
                    // during weight loading. Otherwise warm up the ANE first, so `aned` compiles the active
                    // model.hwx before the full scan; without it the GPU would load a second copy of the weights.
                    ane_share_ = std::make_unique<AneShareManager>(
                        ctx_, resolved_ane, ane_->tag(), num_layers_,
                        static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_),
                        /*manifest_only=*/true);
                    if (ane_share_->shared_count() < num_layers_) {
                        ane_->start_warmup_async();
                        ane_->wait_warmup();
                        ane_share_ = std::make_unique<AneShareManager>(
                            ctx_, resolved_ane, ane_->tag(), num_layers_,
                            static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_),
                            /*manifest_only=*/false);
                    } else {
                        ane_->start_warmup_async();
                    }
                    if (ane_share_->shared_count() == num_layers_ && ane_share_->group_rows() == 8u) {
                        const bool is_nonuniform_lut = ane_share_->is_nonuniform_lut();
                        const AneShareLayer& sl0 = ane_share_->layer(0);
                        uint32_t hdr0 = sl0.lin_hdr_w[0];
                        bool uniform_hdr = true;
                        for (int li_layer = 0; li_layer < num_layers_ && uniform_hdr; ++li_layer) {
                            const AneShareLayer& sl = ane_share_->layer(li_layer);
                            uint32_t n_lin = sl.n_subblocks * 4u;
                            for (uint32_t li = 0; li < n_lin; ++li) {
                                if (sl.lin_hdr_w[li] != hdr0) { uniform_hdr = false; break; }
                            }
                        }
                        std::vector<std::pair<uint32_t, uint32_t>> ane_fc = {
                            {0u, sl0.hidden_size},
                            {1u, sl0.intermediate_size},
                            {2u, sl0.sub_size},
                            {3u, sl0.dk_size},
                            {4u, sl0.n_subblocks}
                        };
                        std::string ane_sfx = "_h" + std::to_string(sl0.hidden_size)
                                            + "_i" + std::to_string(sl0.intermediate_size)
                                            + "_s" + std::to_string(sl0.sub_size)
                                            + "_n" + std::to_string(sl0.n_subblocks);
                        if (uniform_hdr) {
                            ane_fc.push_back({5u, hdr0});
                            ane_sfx += "_w" + std::to_string(hdr0);
                        }
                        ctx_.load_shader_file("ane_mlp", shader_dir + "/ane_mlp.metal");
                        const std::vector<std::pair<uint32_t, bool>> ane_bool_fc = {
                            {6u, is_nonuniform_lut}
                        };
                        const std::string pfx = is_nonuniform_lut ? "lut4_g8_" : "hf4_g8_";
                        auto make_ane_pso = [&](const std::string& fn) {
                            return ctx_.pipeline_u32_constants("ane_mlp", "ane_mlp_" + fn,
                                                               pfx + fn + ane_sfx, ane_fc, ane_bool_fc);
                        };
                        pso_ane_hf4_swiglu_bf16_       = make_ane_pso("swiglu_bf16");
                        pso_ane_hf4_down_sk4_bf16_     = make_ane_pso("down_sk4_bf16");
                        pso_ane_hf4_swiglu_m1_         = make_ane_pso("swiglu_m1");
                        pso_ane_hf4_down_m1_sk_        = make_ane_pso("down_m1_sk");
                        pso_ane_hf4_tiled_gateup_      = make_ane_pso("tiled_gateup");
                        pso_ane_hf4_tiled_down_        = make_ane_pso("tiled_down");
                        pso_ane_hf4_swiglu_tiled32_    = make_ane_pso("swiglu_tiled32");
                        pso_ane_hf4_down_tiled32_sk_   = make_ane_pso("down_tiled32_sk");
                        pso_ane_hf4_swiglu_m16_bf16_   = make_ane_pso("swiglu_m16_bf16");
                        pso_ane_hf4_down_m16_sk4_bf16_ = make_ane_pso("down_m16_sk4_bf16");
                        pso_ane_hf4_swiglu_m24_bf16_   = make_ane_pso("swiglu_m24_bf16");
                        pso_ane_hf4_down_m24_sk4_bf16_ = make_ane_pso("down_m24_sk4_bf16");
                        for (int i = 0; i < num_layers_; ++i) {
                            std::string ls = "layers." + std::to_string(i) + ".mlp.";
                            skip_prefixes.push_back("model.language_model." + ls);
                            skip_prefixes.push_back("language_model.model." + ls);
                            skip_prefixes.push_back("model." + ls);
                        }
                    } else if (ane_share_->shared_count() == num_layers_) {
                        std::fprintf(stderr,
                                     "[ane-share] Verified %d/%d layers, but this chip stores the weights in %u-row groups and the GPU kernels "
                                     "read only the 8-row layout; unloading ANE and falling back to GPU-only (no 2-copy duplication).\n"
                                     "[ane-share] (Pass --no-ane-share for ANE prefill with a second weight copy.)\n",
                                     ane_share_->shared_count(), num_layers_, ane_share_->group_rows());
                        ane_share_.reset();
                        ane_.reset();
                    } else {
                        std::fprintf(stderr,
                                     "[ane-share] Only %d/%d layers verified single-copy; "
                                     "unloading ANE and falling back to GPU-only (no 2-copy duplication)\n",
                                     ane_share_->shared_count(), num_layers_);
                        ane_share_.reset();
                        ane_.reset();
                    }
                }
            } else {
                ane_.reset();
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ane-share] ANE init failed (%s); falling back to GPU-only\n", e.what());
            ane_share_.reset();
            ane_.reset();
        }
    }
}

std::string Qwen38Model::load_weight_store(const std::string& model_dir,
                                           const std::vector<std::string>& skip_prefixes,
                                           bool tie_word_embeddings) {
    store_.load_dir(ctx_.device(), model_dir, skip_prefixes, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);

    std::string lm_pfx = store_.has("language_model.model.norm.weight")
        ? "language_model."
        : (store_.has("model.language_model.norm.weight") ? "model.language_model." : "");
    std::string model_pfx = (lm_pfx == "language_model.") ? "language_model.model."
                          : (lm_pfx == "model.language_model.") ? "model.language_model." : "model.";

    final_norm_ = store_.get(model_pfx + "norm.weight");
    std::string head_key = store_.has("language_model.lm_head.weight") ? "language_model.lm_head"
                         : (store_.has("lm_head.weight") ? "lm_head" : "");
    if (!head_key.empty()) {
        lm_head_ = load_q4(store_, head_key, 0, hidden_size_);
        if (tie_word_embeddings && store_.has(model_pfx + "embed_tokens.weight")) {
            embed_tokens_ = load_q4(store_, model_pfx + "embed_tokens", 0, hidden_size_);
        }
    } else {
        // Weight-tied model with no lm_head.weight: embed_tokens is loaded as a Metal buffer and serves as lm_head.
        if (store_.has(model_pfx + "embed_tokens.weight")) {
            embed_tokens_ = load_q4(store_, model_pfx + "embed_tokens", 0, hidden_size_);
        } else {
            embed_store_.load_dir_only(ctx_.device(), model_dir, {model_pfx + "embed_tokens."}, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
            embed_tokens_ = load_q4(embed_store_, model_pfx + "embed_tokens", 0, hidden_size_);
        }
        lm_head_ = embed_tokens_;
    }
    return model_pfx;
}

size_t Qwen38Model::load_layers(const std::string& model_pfx) {
    layers_.resize(num_layers_);
    states_.resize(num_layers_);
    lin_layer_index_.assign(static_cast<size_t>(num_layers_), -1);
    num_lin_layers_ = 0;
    kv_cap_ = std::min(max_seq_len_, 1024);
    size_t kv_bytes = 0;

    for (int i = 0; i < num_layers_; ++i) {
        std::string lp = model_pfx + "layers." + std::to_string(i) + ".";
        LayerWeights& lw = layers_[i];
        lw.is_linear = ((i + 1) % full_attn_interval_) != 0;
        lw.input_norm     = store_.get(lp + "input_layernorm.weight");
        lw.post_attn_norm = store_.get(lp + "post_attention_layernorm.weight");

        if (lw.is_linear) {
            lin_layer_index_[static_cast<size_t>(i)] = num_lin_layers_++;
            lw.in_proj_qkv = load_q4(store_, lp + "linear_attn.in_proj_qkv", 0, hidden_size_);
            lw.in_proj_z   = load_q4(store_, lp + "linear_attn.in_proj_z", 0, hidden_size_);
            lw.in_proj_b   = load_q4(store_, lp + "linear_attn.in_proj_b", 0, hidden_size_);
            lw.in_proj_a   = load_q4(store_, lp + "linear_attn.in_proj_a", 0, hidden_size_);
            lw.out_proj    = load_q4(store_, lp + "linear_attn.out_proj", hidden_size_, 0);
            lw.conv1d_w    = store_.get(lp + "linear_attn.conv1d.weight");
            lw.A_log       = store_.get(lp + "linear_attn.A_log");
            lw.dt_bias     = store_.get(lp + "linear_attn.dt_bias");
            lw.gdn_norm    = store_.get(lp + "linear_attn.norm.weight");

            size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
            size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
            states_[i].conv_state = ctx_.alloc_private(cs_bytes);
            states_[i].ssm_state  = ctx_.alloc_private(ss_bytes);
            kv_bytes += cs_bytes + ss_bytes;
        } else {
            lw.q_proj = load_q4(store_, lp + "self_attn.q_proj", 0, hidden_size_);
            lw.k_proj = load_q4(store_, lp + "self_attn.k_proj", 0, hidden_size_);
            lw.v_proj = load_q4(store_, lp + "self_attn.v_proj", 0, hidden_size_);
            lw.o_proj = load_q4(store_, lp + "self_attn.o_proj", hidden_size_, 0);
            lw.q_norm = store_.get(lp + "self_attn.q_norm.weight");
            lw.k_norm = store_.get(lp + "self_attn.k_norm.weight");

            states_[i].buf_slab_table = ctx_.alloc_shared(sizeof(KvSlabTableHost));
            std::memset([(id<MTLBuffer>)states_[i].buf_slab_table contents], 0, sizeof(KvSlabTableHost));
            if (sparse_kv_budget_ > 0) {
                size_t kb_sz = static_cast<size_t>(ceil_div(static_cast<uint32_t>(kv_cap_), QUEST_PAGE_SIZE)) * num_kv_heads_ * head_dim_ * 4ull;
                states_[i].k_bounds = ctx_.alloc_private(kb_sz);
                states_[i].quest_built_pages = 0;
                kv_bytes += kb_sz;
            }
        }

        if (ane_share_ && ane_share_->has_layer(i)) {
            lw.ane_share_idx = i;
            id inv1_buf = ane_->inv1_buffer(i);
            if (inv1_buf != nil && lw.post_attn_norm.host_ptr != nullptr) {
                const uint16_t* nw = reinterpret_cast<const uint16_t*>(lw.post_attn_norm.host_ptr);
                const float* iv = reinterpret_cast<const float*>([(id<MTLBuffer>)inv1_buf contents]);
                id<MTLBuffer> fbuf = ctx_.alloc_shared(static_cast<size_t>(hidden_size_) * sizeof(uint16_t));
                uint16_t* dst = reinterpret_cast<uint16_t*>([fbuf contents]);
                for (int j = 0; j < hidden_size_; ++j) {
                    uint32_t u = static_cast<uint32_t>(nw[j]) << 16;
                    float w = 0.0f;
                    std::memcpy(&w, &u, 4);
                    float v = w * iv[j];
                    uint32_t vu = 0;
                    std::memcpy(&vu, &v, 4);
                    uint32_t r = vu + 0x7FFFu + ((vu >> 16) & 1u);
                    dst[j] = static_cast<uint16_t>(r >> 16);
                }
                ane_share_->layer_mut(i).buf_folded_norm = fbuf;
                lw.post_attn_norm_share = TensorView{fbuf, 0, static_cast<size_t>(hidden_size_) * 2u,
                                                     reinterpret_cast<const uint8_t*>(dst), DType::BF16,
                                                     {hidden_size_}};
            } else {
                lw.post_attn_norm_share = lw.post_attn_norm;
            }
        } else {
            lw.gate_proj = load_q4(store_, lp + "mlp.gate_proj", intermediate_size_, hidden_size_);
            lw.up_proj   = load_q4(store_, lp + "mlp.up_proj", intermediate_size_, hidden_size_);
            lw.down_proj = load_q4(store_, lp + "mlp.down_proj", hidden_size_, intermediate_size_);
        }
    }
    return kv_bytes;
}

void Qwen38Model::init_kv_pool(size_t& kv_bytes) {
    // Paged copy-on-write KV pool with 32-token pages. Slab 0 holds 32 pages, 1,024 tokens.
    const size_t max_pt_entries = static_cast<size_t>(ceil_div(static_cast<uint32_t>(max_seq_len_), RadixKvPool::PAGE_TOK)) + 4ull;
    buf_kv_page_table_ = ctx_.alloc_shared(max_pt_entries * sizeof(uint32_t));
    std::memset([(id<MTLBuffer>)buf_kv_page_table_ contents], 0, max_pt_entries * sizeof(uint32_t));
    const uint32_t s0_pages = RadixKvPool::SLAB_SCHEDULE[0];
    if (!alloc_kv_slab(0u, s0_pages)) {
        throw std::runtime_error("Failed to allocate initial Paged COW KV Slab 0");
    }
    kv_pool_.register_slab(0u, s0_pages);
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t slab0_kv = (static_cast<size_t>(s0_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    const size_t slab0_sb = (kv_bits_ < 16)
        ? (static_cast<size_t>(s0_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0ull;
    int n_fa = 0;
    for (int i = 0; i < num_layers_; ++i) {
        if (!layers_[i].is_linear) ++n_fa;
    }
    kv_bytes += static_cast<size_t>(n_fa) * (2 * slab0_kv + 2 * slab0_sb);
}

void Qwen38Model::load_dflash(bool want_dflash, const std::string& resolved_dflash, const std::string& shader_dir,
                              size_t C_attn, size_t& kv_bytes) {
    // DFlash 2 block-diffusion drafter. When it loads, the MTP drafter and BitScreen are not loaded.
    if (want_dflash) {
        try {
            dflash_ = std::make_unique<DFlashEngine>(ctx_, resolved_dflash);
            const DFlashConfig& dcfg = dflash_->config();
            if (!dflash_->ready()) {
                throw std::runtime_error("Failed to initialize DFlash 2 engine from " + resolved_dflash);
            }
            if (dcfg.hidden_size != hidden_size_ || dcfg.vocab_size != vocab_size_) {
                throw std::runtime_error("DFlash 2 hidden_size/vocab_size mismatch with target Qwen3.8 model");
            }
            const int max_df_block = std::min(MAX_VERIFY, 8);
            if (dcfg.block_size < 2 || dcfg.block_size > max_df_block) {
                throw std::runtime_error("Unsupported DFlash 2 block_size (expected 2.." + std::to_string(max_df_block) + ")");
            }
            if (dcfg.head_dim != 128) {
                throw std::runtime_error("Unsupported DFlash 2 head_dim=" + std::to_string(dcfg.head_dim) + " (expected 128)");
            }
            if (dcfg.num_heads <= 0 || dcfg.num_kv_heads <= 0 || (dcfg.num_heads % dcfg.num_kv_heads) != 0) {
                throw std::runtime_error("Invalid DFlash 2 head counts (num_heads must be divisible by num_kv_heads)");
            }
            if (dcfg.conv_kernel_size != 2) {
                throw std::runtime_error("Unsupported DFlash 2 conv_kernel_size=" + std::to_string(dcfg.conv_kernel_size) + " (expected 2)");
            }
            const size_t target_kv_dim = static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_);
            const size_t target_q_cap = std::max<size_t>(
                static_cast<size_t>(lin_num_k_heads_) * static_cast<size_t>(lin_head_k_dim_),
                static_cast<size_t>(num_heads_) * static_cast<size_t>(head_dim_));
            if (static_cast<size_t>(dcfg.num_kv_heads) * static_cast<size_t>(dcfg.head_dim) > target_kv_dim) {
                throw std::runtime_error("DFlash 2 KV dim exceeds target scratch capacity");
            }
            if (static_cast<size_t>(dcfg.num_heads) * static_cast<size_t>(dcfg.head_dim) > target_q_cap) {
                throw std::runtime_error("DFlash 2 Q dim exceeds target scratch capacity");
            }
            if (dcfg.selector_top_k <= 0 || dcfg.selector_top_k > 256) {
                throw std::runtime_error("DFlash 2 selector_top_k out of valid range (1..256)");
            }
            // Always 32: the top-K reducer keeps at most 32, and smaller configured values are raised to 32.
            df_sel_top_k_ = std::clamp<uint32_t>(std::max<uint32_t>(32u, static_cast<uint32_t>(dcfg.selector_top_k)), 1u, 32u);
            for (int tid : dcfg.target_layer_ids) {
                if (tid < 0 || tid >= num_layers_) {
                    throw std::runtime_error("DFlash 2 target_layer_id=" + std::to_string(tid) +
                                             " out of range for target num_layers=" + std::to_string(num_layers_));
                }
            }
            if (dflash_->fc().out_dim != static_cast<uint32_t>(hidden_size_) ||
                dflash_->fc().in_dim != static_cast<uint32_t>(dcfg.target_layer_ids.size()) * static_cast<uint32_t>(hidden_size_)) {
                throw std::runtime_error("DFlash 2 fc.weight shape mismatch with target_layer_ids x hidden_size");
            }

            ctx_.load_shader_file("dflash", shader_dir + "/dflash.metal");
            {
                const uint32_t df_gqa = static_cast<uint32_t>(dcfg.num_heads / std::max(1, dcfg.num_kv_heads));
                const std::string df_key = "d" + std::to_string(dcfg.head_dim) + "_g" + std::to_string(df_gqa) + "_q0";
                pso_df_unified_attn_p1_ = ctx_.pipeline_u32_constants(
                    "unified_attn", "mometal_unified_attn_p1", df_key,
                    {{20u, static_cast<uint32_t>(dcfg.head_dim)}, {21u, df_gqa}, {22u, 0u}});
                pso_df_unified_attn_p2_ = ctx_.pipeline_u32_constants(
                    "unified_attn", "mometal_unified_attn_combine_p2", "d" + std::to_string(dcfg.head_dim),
                    {{20u, static_cast<uint32_t>(dcfg.head_dim)}});
            }
            pso_df_lmhead_q4_          = ctx_.pipeline("dflash", "dflash_lmhead_q4_f16x");
            pso_df_topk16_p1_idx_      = ctx_.pipeline("dflash", "dflash_lmhead_topk16_p1_indexed");
            pso_df_cand_select_        = ctx_.pipeline("dflash", "dflash_candidate_select");

            // Sliding-window ring KV cache: FP16 [Hkv, sliding_window, D] for K and for V, per layer.
            df_k_cache_.resize(static_cast<size_t>(dcfg.num_layers), nil);
            df_v_cache_.resize(static_cast<size_t>(dcfg.num_layers), nil);
            const size_t ring_sz = static_cast<size_t>(dcfg.num_kv_heads) * dcfg.sliding_window * dcfg.head_dim * sizeof(uint16_t);
            for (int l = 0; l < dcfg.num_layers; ++l) {
                df_k_cache_[l] = ctx_.alloc_private(ring_sz);
                df_v_cache_[l] = ctx_.alloc_private(ring_sz);
                kv_bytes += 2 * ring_sz;
            }

            // Capture buffer for the target hiddens, sized per chunk (df_cap_rows_), and the draft scratch.
            const size_t n_tgt = dcfg.target_layer_ids.size();
            const size_t B = static_cast<size_t>(dcfg.block_size);
            const size_t P = B - 1u;
            const size_t H = static_cast<size_t>(dcfg.hidden_size);
            const size_t G_dyn = 2u * static_cast<size_t>(dcfg.conv_kernel_size) * (H / static_cast<size_t>(dcfg.conv_group_size));
            const size_t num_chunks = std::max<size_t>(256u, ceil_div(static_cast<uint32_t>(vocab_size_), 2048u));

            df_cap_rows_      = (ane_ && ane_->ready()) ? (2 * C_attn) : C_attn;
            buf_df_capture_   = ctx_.alloc_private(df_cap_rows_ * n_tgt * H * sizeof(uint16_t));
            buf_df_ids_       = ctx_.alloc_shared(B * sizeof(int));
            buf_df_h_         = ctx_.alloc_shared(B * H * sizeof(float));
            buf_df_x_         = ctx_.alloc_private(B * H * sizeof(uint16_t));
            buf_df_x2_        = ctx_.alloc_private(B * H * sizeof(uint16_t));
            buf_df_dyn_       = ctx_.alloc_private(B * G_dyn * sizeof(float));
            buf_df_o_         = ctx_.alloc_private(B * H * sizeof(float));
            buf_df_q_h_       = ctx_.alloc_private(static_cast<size_t>(dcfg.num_heads) * 8u * dcfg.head_dim * sizeof(uint16_t));
            buf_df_kn_        = ctx_.alloc_private(static_cast<size_t>(dcfg.num_kv_heads) * B * dcfg.head_dim * sizeof(uint16_t));
            buf_df_vn_        = ctx_.alloc_private(static_cast<size_t>(dcfg.num_kv_heads) * B * dcfg.head_dim * sizeof(uint16_t));
            buf_df_attn_out_  = ctx_.alloc_private(B * static_cast<size_t>(dcfg.num_heads) * dcfg.head_dim * sizeof(uint16_t));
            buf_df_topk_part_ = ctx_.alloc_private(P * num_chunks * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
            buf_df_topk_out_  = ctx_.alloc_shared(P * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
            buf_df_sel_h_     = ctx_.alloc_shared(P * static_cast<size_t>(dcfg.selector_rank) * sizeof(uint16_t));
            dflash_loaded_ = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[dflash] Disabling DFlash drafter (%s)\n", e.what());
            df_k_cache_.clear();
            df_v_cache_.clear();
            dflash_.reset();
            dflash_loaded_ = false;
        }
    }
}

void Qwen38Model::load_mtp(const std::string& model_dir, const std::string& mtp_dir, size_t C_attn,
                           size_t& kv_bytes) {
    // MTP drafter, loaded only when DFlash is not. "auto" looks in the bundled store_ first.
    std::string resolved_mtp = dflash_loaded_ ? std::string() : mtp_dir;
    if (resolved_mtp == "off" || resolved_mtp == "none") {
        resolved_mtp.clear();
    } else if (resolved_mtp == "auto") {
        std::string cand_dir = model_dir + "-mtp";
        std::string cand_file = model_dir + "/model-mtp.safetensors";
        std::string cand_sibling = std::filesystem::path(model_dir).parent_path().string() + "/awq4-mtp";
        if (store_.has("mtp.fc.weight")) resolved_mtp = "__bundled__";
        else if (std::filesystem::is_directory(cand_dir)) resolved_mtp = cand_dir;
        else if (std::filesystem::is_regular_file(cand_file)) resolved_mtp = cand_file;
        else if (model_dir.find("rowq4") != std::string::npos && std::filesystem::is_directory(cand_sibling)) resolved_mtp = cand_sibling;
        else resolved_mtp.clear();
    }

    if (!resolved_mtp.empty()) {
        const SafetensorsStore* ms = &store_;
        std::string mp = "mtp.";
        if (resolved_mtp != "__bundled__") {
            if (std::filesystem::is_directory(resolved_mtp)) {
                for (const auto& entry : std::filesystem::directory_iterator(resolved_mtp)) {
                    if (entry.path().extension() == ".safetensors") {
                        mtp_store_.load_file(ctx_.device(), entry.path().string(), /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
                    }
                }
            } else {
                mtp_store_.load_file(ctx_.device(), resolved_mtp, /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
            }
            ms = &mtp_store_;
            mp = mtp_store_.has("mtp.fc.weight") ? "mtp." : "";
        }

        mtp_.fc                    = load_q4(*ms, mp + "fc", hidden_size_, 0);
        mtp_.pre_fc_norm_embedding = ms->get(mp + "pre_fc_norm_embedding.weight");
        mtp_.pre_fc_norm_hidden    = ms->get(mp + "pre_fc_norm_hidden.weight");
        mtp_.norm                  = ms->get(mp + "norm.weight");

        std::string lp = mp + "layers.0.";
        mtp_.layer.is_linear      = false;
        mtp_.layer.input_norm     = ms->get(lp + "input_layernorm.weight");
        mtp_.layer.post_attn_norm = ms->get(lp + "post_attention_layernorm.weight");
        mtp_.layer.q_proj         = load_q4(*ms, lp + "self_attn.q_proj", 0, hidden_size_);
        mtp_.layer.k_proj         = load_q4(*ms, lp + "self_attn.k_proj", 0, hidden_size_);
        mtp_.layer.v_proj         = load_q4(*ms, lp + "self_attn.v_proj", 0, hidden_size_);
        mtp_.layer.o_proj         = load_q4(*ms, lp + "self_attn.o_proj", hidden_size_, 0);
        mtp_.layer.q_norm         = ms->get(lp + "self_attn.q_norm.weight");
        mtp_.layer.k_norm         = ms->get(lp + "self_attn.k_norm.weight");
        mtp_.layer.gate_proj      = load_q4(*ms, lp + "mlp.gate_proj", 0, hidden_size_);
        mtp_.layer.up_proj        = load_q4(*ms, lp + "mlp.up_proj", 0, hidden_size_);
        mtp_.layer.down_proj      = load_q4(*ms, lp + "mlp.down_proj", hidden_size_, 0);

        // Pipelines that only the MTP drafter and its flat KV cache use.
        pso_mma_lmhead_max_f16x_indexed_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", true, false);
        pso_qmv_q4_f16x_indexed_max_     = make_lmh_max("qmv_q4_g64_f16x_max_unified",      true, false);
        pso_mtp_sample_draft_            = ctx_.pipeline("common", "mtp_sample_draft_gpu");
        pso_mtp_sample_draft_batch_      = ctx_.pipeline("common", "mtp_sample_draft_batch_gpu");
        pso_mtp_embed_concat_f16_        = ctx_.pipeline_u32_constants("qwen38", "qwen_mtp_embed_concat_f16_unified", "seq",    {}, {{9u, false}});
        pso_mtp_embed_concat_gather_f16_ = ctx_.pipeline_u32_constants("qwen38", "qwen_mtp_embed_concat_f16_unified", "gather", {}, {{9u, true}});
        pso_rmsnorm_dual_scatter_f16_    = ctx_.pipeline("qwen38", "qwen_rmsnorm_dual_scatter_f16");

        // The MTP drafter stores its KV in 4 bits when head_dim_ is 256, whatever the target's kv_bits_.
        mtp_kv_bits_ = (head_dim_ == 256) ? 4 : kv_bits_;
        const uint32_t mkb = static_cast<uint32_t>(mtp_kv_bits_);
        pso_fa_kv_prep_mtp_[0]    = make_kv_prep(mkb, 0u, false);
        pso_fa_kv_prep_mtp_[1]    = make_kv_prep(mkb, 1u, false);
        pso_fa_kv_prep_mtp_[2]    = make_kv_prep(mkb, 2u, false);
        pso_fa_prefill_hier_mtp_  = make_hier_prefill(mkb, false);
        if (mtp_kv_bits_ < 16) {
            if (mtp_kv_bits_ == kv_bits_) {
                pso_mtp_unified_attn_p1_        = pso_unified_attn_p1_;
                pso_mtp_unified_attn_p1_2d_     = pso_unified_attn_p1_2d_;
                pso_mtp_unified_attn_p1_2d_bq48_ = pso_unified_attn_p1_2d_bq48_;
                pso_mtp_unified_attn_p1_m1_reg_ = pso_unified_attn_p1_m1_reg_;
                pso_mtp_unified_attn_p2_        = pso_unified_attn_p2_;
            } else {
                const uint32_t gqa = static_cast<uint32_t>(num_heads_ / std::max(1, num_kv_heads_));
                const uint32_t mqm = kv_bits_to_quant_mode(mtp_kv_bits_);
                const std::string mkey = "d" + std::to_string(head_dim_) + "_g" + std::to_string(gqa) + "_q" + std::to_string(mqm);
                pso_mtp_unified_attn_p1_ = ctx_.pipeline_u32_constants(
                    "unified_attn", "mometal_unified_attn_p1", mkey,
                    {{20u, static_cast<uint32_t>(head_dim_)}, {21u, gqa}, {22u, mqm}});
                if (head_dim_ == 256 && pso_unified_attn_p1_2d_ != nil) {
                    pso_mtp_unified_attn_p1_2d_ = ctx_.pipeline_u32_constants(
                        "unified_attn", "mometal_unified_attn_p1_2d", mkey,
                        {{20u, 256u}, {21u, gqa}, {22u, mqm}});
                    pso_mtp_unified_attn_p1_2d_bq48_ = ctx_.pipeline_u32_constants(
                        "unified_attn", "mometal_unified_attn_p1_2d_bq48", mkey,
                        {{20u, 256u}, {21u, gqa}, {22u, mqm}});
                    pso_mtp_unified_attn_p1_m1_reg_ = ctx_.pipeline_u32_constants(
                        "unified_attn", "mometal_unified_attn_p1_m1_reg", mkey,
                        {{20u, 256u}, {21u, gqa}, {22u, mqm}});
                }
                pso_mtp_unified_attn_p2_ = pso_unified_attn_p2_;
            }
        } else {
            pso_mtp_unified_attn_p1_        = pso_unified_attn_p1_;
            pso_mtp_unified_attn_p1_2d_     = pso_unified_attn_p1_2d_;
            pso_mtp_unified_attn_p1_2d_bq48_ = pso_unified_attn_p1_2d_bq48_;
            pso_mtp_unified_attn_p1_m1_reg_ = pso_unified_attn_p1_m1_reg_;
            pso_mtp_unified_attn_p2_        = pso_unified_attn_p2_;
        }
        if (sparse_kv_budget_ > 0) {
            pso_quest_build_bounds_flat_ = make_quest_bounds(mkb, false);
        }

        size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
        size_t kv_sz = (static_cast<size_t>(kv_cap_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / mtp_elem_div;
        mtp_k_cache_ = ctx_.alloc_private(kv_sz);
        mtp_v_cache_ = ctx_.alloc_private(kv_sz);
        kv_bytes += 2 * kv_sz;
        if (mtp_kv_bits_ < 16) {
            size_t sb_sz = static_cast<size_t>(kv_cap_) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t);
            mtp_k_sb_ = ctx_.alloc_private(sb_sz);
            mtp_v_sb_ = ctx_.alloc_private(sb_sz);
            kv_bytes += 2 * sb_sz;
        }

        buf_mtp_seed_hid_   = ctx_.alloc_private(16ull * hidden_size_ * sizeof(float));
        buf_mtp_last_hid_   = ctx_.alloc_private(hidden_size_ * sizeof(float));
        buf_mtp_verify_hid_ = ctx_.alloc_private(16ull * hidden_size_ * sizeof(float));
        buf_mtp_in_hid_     = ctx_.alloc_private((C_attn + 1) * hidden_size_ * sizeof(float));
        buf_mtp_sync_ids_   = ctx_.alloc_shared(static_cast<size_t>(MAX_VERIFY + 10) * sizeof(int));
        mtp_loaded_ = true;
    }
}

void Qwen38Model::compile_weight_pipelines() {
    // Compile the Q4, SwiGLU, GDN-WY and wide-DAG pipelines that this model needs: the 16-byte-aligned or
    // unaligned variants are chosen from the alignment of the loaded target, DFlash and MTP weights, and
    // feature pipelines are compiled only for active features.
    bool need_q4_a16 = false, need_q4_base = false;
    bool need_sw_a16 = false, need_sw_base = false;   // the Metal 4 prefill SwiGLU only; every other SwiGLU is generated
    auto scan_q4 = [&](const Q4Weight& w) {
        if (w.w.buffer == nil) return;
        if (q4_is_aligned16(w)) need_q4_a16 = true;
        else                    need_q4_base = true;
    };
    auto scan_sw_all = [&](const Q4Weight& g, const Q4Weight& u) {
        if (g.w.buffer == nil || u.w.buffer == nil) return;
        if (q4_pair_aligned16(g, u)) need_sw_a16 = true;
        else                         need_sw_base = true;
    };

    scan_q4(lm_head_);
    for (int i = 0; i < num_layers_; ++i) {
        const LayerWeights& lw = layers_[i];
        if (lw.is_linear) {
            scan_q4(lw.in_proj_qkv);
            scan_q4(lw.in_proj_z);
            scan_q4(lw.in_proj_a);
            scan_q4(lw.in_proj_b);
            scan_q4(lw.out_proj);
        } else {
            scan_q4(lw.q_proj);
            scan_q4(lw.k_proj);
            scan_q4(lw.v_proj);
            scan_q4(lw.o_proj);
        }
        if (lw.ane_share_idx < 0) {
            scan_q4(lw.down_proj);
            scan_sw_all(lw.gate_proj, lw.up_proj);
        }
    }
    if (dflash_loaded_) {
        scan_q4(as_q4(dflash_->fc()));
        const int df_nl = dflash_->config().num_layers;
        for (int l = 0; l < df_nl; ++l) {
            const DFlashLayerWeights& dl = dflash_->layer(l);
            scan_q4(as_q4(dl.attn_kernel_proj));
            scan_q4(as_q4(dl.mlp_kernel_proj));
            scan_q4(as_q4(dl.q_proj));
            scan_q4(as_q4(dl.k_proj));
            scan_q4(as_q4(dl.v_proj));
            scan_q4(as_q4(dl.o_proj));
            scan_q4(as_q4(dl.down_proj));
        }
    }
    if (mtp_loaded_) {
        scan_q4(mtp_.fc);
        scan_q4(mtp_.layer.q_proj);
        scan_q4(mtp_.layer.k_proj);
        scan_q4(mtp_.layer.v_proj);
        scan_q4(mtp_.layer.o_proj);
        scan_q4(mtp_.layer.down_proj);
        scan_sw_all(mtp_.layer.gate_proj, mtp_.layer.up_proj);
    }

    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    auto pso_m4_a16 = [&](const std::string& fn, bool is_swiglu = false) -> id {
        PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true)
                                    : PipelineHints::q4_weights(/*tg_mult32=*/true);
        return ctx_.pipeline_u32_constants("m4_matmul", fn, fn + "_a16", {}, {{30u, true}}, h);
    };
    if (metal4_nax_active_) {
        try {
            const bool need_lmh_base = (dflash_loaded_ && pld_enabled_ && !lmh_a16);
            const bool need_lmh_a16  = (dflash_loaded_ && pld_enabled_ && lmh_a16);
            id m4_tiled_base = need_q4_base       ? ctx_.pipeline("m4_matmul", "qmm_q4_g64_tiled_f16x_m4") : nil;
            id m4_tiled_a16  = need_q4_a16        ? pso_m4_a16("qmm_q4_g64_tiled_f16x_m4") : nil;
            id m4_sw_base    = need_sw_base ? ctx_.pipeline("m4_matmul", "qmm_q4_g64_swiglu_f16x_m4") : nil;
            id m4_sw_a16     = need_sw_a16  ? pso_m4_a16("qmm_q4_g64_swiglu_f16x_m4", /*is_swiglu=*/true) : nil;
            id m4_lmh_base   = need_lmh_base      ? ctx_.pipeline("m4_matmul", "qmm_q4_g64_tiled_lmhead_max_f16x_m4") : nil;
            id m4_lmh_a16    = need_lmh_a16       ? pso_m4_a16("qmm_q4_g64_tiled_lmhead_max_f16x_m4") : nil;
            const bool ok =
                (!need_q4_base       || m4_tiled_base != nil) &&
                (!need_q4_a16        || m4_tiled_a16  != nil) &&
                (!need_sw_base       || m4_sw_base    != nil) &&
                (!need_sw_a16        || m4_sw_a16     != nil) &&
                (!need_lmh_base      || m4_lmh_base   != nil) &&
                (!need_lmh_a16       || m4_lmh_a16    != nil);
            if (ok) {
                if (need_q4_base)       pso_qmm_q4_tiled_f16x_m4_             = m4_tiled_base;
                if (need_q4_a16)        pso_qmm_q4_tiled_f16x_m4_a16_         = m4_tiled_a16;
                if (need_sw_base)       pso_qmm_q4_swiglu_f16x_m4_            = m4_sw_base;
                if (need_sw_a16)        pso_qmm_q4_swiglu_f16x_m4_a16_        = m4_sw_a16;
                if (need_lmh_base)      pso_qmm_q4_tiled_lmhead_max_f16x_     = m4_lmh_base;
                if (need_lmh_a16)       pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = m4_lmh_a16;
            } else {
                std::fprintf(stderr, "[metal4] Failed to resolve m4_matmul PSO(s); falling back to Metal 3.0\n");
                metal4_nax_active_ = false;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[metal4] m4_matmul PSO init failed (%s); falling back to Metal 3.0\n", e.what());
            metal4_nax_active_ = false;
        } catch (...) {
            std::fprintf(stderr, "[metal4] m4_matmul PSO init failed; falling back to Metal 3.0\n");
            metal4_nax_active_ = false;
        }
    }

    if (lmh_a16) {
        pso_qmv_q4_f16x_max_a16_ = make_lmh_max("qmv_q4_g64_f16x_max_unified", false, true);
        if (mtp_loaded_ || dflash_loaded_) {
            pso_mma_lmhead_max_f16x_a16_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", false, true);
        }
        if (dflash_loaded_ && pld_enabled_ && !metal4_nax_active_) {
            pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = pso_q4_a16("qmm_q4_g64_tiled_lmhead_max_f16x");
        }
    } else {
        pso_qmv_q4_f16x_max_ = make_lmh_max("qmv_q4_g64_f16x_max_unified", false, false);
        if (mtp_loaded_ || dflash_loaded_) {
            pso_mma_lmhead_max_f16x_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", false, false);
        }
        if (dflash_loaded_ && pld_enabled_ && !metal4_nax_active_) {
            pso_qmm_q4_tiled_lmhead_max_f16x_ = ctx_.pipeline("common", "qmm_q4_g64_tiled_lmhead_max_f16x");
        }
    }

    const bool need_gdn_wy = (num_lin_layers_ > 0 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128);
    need_gdn_wy_ = need_gdn_wy;   // the WY prefill kernels and the tree-WY commit are generated (init_gen_gdn_rest)
    if (need_gdn_wy) {
        if (mtp_loaded_ || dflash_loaded_) {
            pso_gdn_tree_wy_verify_m8_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_verify_m8");
        }
    }
    if ((mtp_loaded_ || dflash_loaded_) && !(need_gdn_wy && !mtp_loaded_)) {
        pso_gdn_prework_lazy_     = ctx_.pipeline("qwen38", "qwen_gdn_prework_lazy");
        pso_gdn_rec_lazy_         = ctx_.pipeline("qwen38", "qwen_gdn_recurrence_lazy");
        pso_gdn_rec_tree_lazy_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s4", {{4u, 4u}});
        pso_gdn_rec_tree_lazy_s1_ = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s1", {{4u, 1u}});
        pso_gdn_rec_tree_lazy_s2_ = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s2", {{4u, 2u}});
    }
    if (dflash_loaded_ && pld_enabled_) {
        pso_gdn_prework_tree_wide_      = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_tree_unified", "wide", {}, {{7u, true}});
        pso_gdn_rec_tree_hl_bf16_s4_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_hl_bf16_unified", "s4", {{4u, 4u}});
        pso_gdn_rec_tree_hl_bf16_       = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_hl_bf16_unified", "s7", {{4u, 7u}});
        pso_gdn_prework_replay_wide_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_replay_unified", "wide", {}, {{7u, true}});
        pso_fa_q_prep_[0][3]            = make_q_prep(false, 3u);
        pso_fa_kv_prep_paged_[3]        = make_kv_prep(static_cast<uint32_t>(kv_bits_), 3u, true);
        pso_kv_compact_paged_wide_      = ctx_.pipeline_u32_constants("qwen38", "qwen_kv_compact_paged_unified", "wide", {}, {{7u, true}});
        if (need_gdn_wy) {
            pso_gdn_tree_wy_factor_m64_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_factor_m64");
            pso_gdn_tree_wy_verify_m64_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_verify_m64");
        }
    }
}

void Qwen38Model::alloc_verify_buffers(size_t& kv_bytes) {
    // Verification and GDN replay buffers, shared by the MTP and DFlash paths. Each holds 16 rows.
    if (mtp_loaded_ || dflash_loaded_) {
        for (int sl = 0; sl < 2; ++sl) {
            rec_qkv_[sl].resize(num_layers_, nil);
            rec_a_[sl].resize(num_layers_, nil);
            rec_b_[sl].resize(num_layers_, nil);
        }
        rec_slot_ = 0;
        rec_slot_used_wy_[0] = false;
        rec_slot_used_wy_[1] = false;
        for (int i = 0; i < num_layers_; ++i) {
            if (!layers_[i].is_linear) continue;
            for (int sl = 0; sl < 2; ++sl) {
                rec_qkv_[sl][i] = ctx_.alloc_private(16ull * lin_conv_dim_ * sizeof(float));
                rec_a_[sl][i]   = ctx_.alloc_private(16ull * lin_num_v_heads_ * sizeof(float));
                rec_b_[sl][i]   = ctx_.alloc_private(16ull * lin_num_v_heads_ * sizeof(float));
                kv_bytes += 16ull * (lin_conv_dim_ + 2 * lin_num_v_heads_) * sizeof(float);
            }
        }
        // Tree-WY rank-L commit buffers: each packs all linear layers, and there are 2 alternating slots.
        if (num_lin_layers_ > 0 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) {
            auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
            rec_wy_k_stride_     = align256(8ull * static_cast<size_t>(lin_num_k_heads_) * lin_head_k_dim_ * sizeof(float));
            rec_wy_u_stride_     = align256(8ull * static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * sizeof(float));
            rec_wy_gamma_stride_ = align256(8ull * static_cast<size_t>(lin_num_v_heads_) * 2ull * sizeof(float));
            const size_t nl = static_cast<size_t>(num_lin_layers_);
            for (int sl = 0; sl < 2; ++sl) {
                buf_rec_wy_k_[sl]     = ctx_.alloc_private(nl * rec_wy_k_stride_);
                buf_rec_wy_u_[sl]     = ctx_.alloc_private(nl * rec_wy_u_stride_);
                buf_rec_wy_gamma_[sl] = ctx_.alloc_private(nl * rec_wy_gamma_stride_);
                kv_bytes += nl * (rec_wy_k_stride_ + rec_wy_u_stride_ + rec_wy_gamma_stride_);
            }
        }
        buf_mtp_logits_     = ctx_.alloc_private(16ull * vocab_size_ * sizeof(float));
        buf_mtp_argmax_     = ctx_.alloc_shared(16ull * sizeof(uint32_t));
        buf_verify_row_max_ = ctx_.alloc_private(16ull * sizeof(float));
        buf_verify_cands_   = ctx_.alloc_shared(16ull * MAX_VERIFY_CANDS * sizeof(LogitCand));
        buf_verify_cnt_     = ctx_.alloc_shared(16ull * sizeof(uint32_t));
        buf_draft_dists_    = ctx_.alloc_shared(16ull * sizeof(DraftDist));
    }
}

void Qwen38Model::load_embed_tokens(const std::string& model_dir, const std::string& model_pfx) {
    // embed_tokens is loaded last, because the choice depends on the drafter:
    // - With MTP, or DFlash with GPU codebooks: a Metal buffer over the mmapped embed_store_, so the draft
    //   and the target verify embed on the GPU inside one command buffer.
    // - Otherwise: CpuMmapQ4Weight, which wires no Metal memory.
    const bool want_df_1cb = dflash_loaded_ && dflash_->has_gpu_codebooks();
    if (!embed_tokens_.w.valid()) {
        if (!mtp_loaded_ && !want_df_1cb && cpu_embed_.open(model_dir, model_pfx + "embed_tokens")) {
            if (cpu_embed_.in_dim() != static_cast<uint32_t>(hidden_size_)) {
                throw std::runtime_error("embed_tokens.weight is " + std::to_string(cpu_embed_.in_dim()) +
                                         " wide but config.json hidden_size is " + std::to_string(hidden_size_));
            }
            use_cpu_embed_ = true;
            if (dflash_loaded_) {
                df_mask_embed_.resize(static_cast<size_t>(hidden_size_));
                int mask_id = dflash_->config().mask_token_id;
                cpu_embed_.gather_f32(&mask_id, 1, df_mask_embed_.data());
            }
        } else {
            embed_store_.load_dir_only(ctx_.device(), model_dir, {model_pfx + "embed_tokens."}, /*prefetch_now=*/false, /*allow_unaligned_q4=*/true);
            embed_tokens_ = load_q4(embed_store_, model_pfx + "embed_tokens", 0, hidden_size_);
        }
    }
    df_use_1cb_ = dflash_loaded_ && dflash_->has_gpu_codebooks() && !use_cpu_embed_;
}

void Qwen38Model::alloc_scratch_buffers(size_t C_mlp, size_t C_attn) {
    // Scratch buffers. Those that are never live together share byte ranges of one tracked
    // MTLHeapTypePlacement heap (scratch_heap_), which is smaller than the sum of their sizes.
    size_t val_dim = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_;
    size_t q_full_dim = static_cast<size_t>(num_heads_) * head_dim_;
    size_t kv_full_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;

    buf_token_ids_    = ctx_.alloc_shared(2 * C_attn * sizeof(int));
    buf_hidden_       = use_cpu_embed_
        ? ctx_.alloc_shared(C_attn * hidden_size_ * sizeof(float))
        : ctx_.alloc_private(C_attn * hidden_size_ * sizeof(float));
    if (ane_ && ane_->ready()) {
        buf_hidden_alt_ = use_cpu_embed_
            ? ctx_.alloc_shared(C_attn * hidden_size_ * sizeof(float))
            : ctx_.alloc_private(C_attn * hidden_size_ * sizeof(float));
    }
    // Only the ANE-share MLP path writes FP16 SwiGLU output into buf_normed_ (C_mlp * intermediate_size_
    // halves). Without shared layers buf_normed_ holds hidden rows only, and buf_mlp_gate_ holds FP16.
    const bool has_ane_share_any = (ane_share_ && ane_share_->shared_count() > 0);
    const size_t sz_normed = has_ane_share_any
        ? std::max(C_attn * static_cast<size_t>(hidden_size_) * sizeof(float),
                   C_mlp  * static_cast<size_t>(intermediate_size_) * sizeof(uint16_t))
        : (C_attn * static_cast<size_t>(hidden_size_) * sizeof(float));
    buf_a_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_b_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_g_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_beta_         = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));

    const size_t sz_qkv        = C_attn * std::max<size_t>(lin_conv_dim_, 2 * q_full_dim) * sizeof(float);
    const size_t sz_qkv_conv   = C_attn * lin_conv_dim_ * sizeof(float);
    const size_t sz_z          = C_attn * std::max(val_dim, q_full_dim) * sizeof(float);
    const size_t sz_q          = C_attn * std::max<size_t>(lin_num_k_heads_ * lin_head_k_dim_, q_full_dim) * sizeof(float);
    const size_t sz_k          = C_attn * std::max<size_t>(lin_num_k_heads_ * lin_head_k_dim_, kv_full_dim) * sizeof(float);
    const size_t sz_v          = C_attn * kv_full_dim * sizeof(float);
    const size_t sz_attn_out   = C_attn * std::max(val_dim, q_full_dim) * sizeof(float);
    const size_t sz_gdn_normed = C_attn * val_dim * sizeof(float);
    const size_t sz_mlp_gate   = has_ane_share_any
        ? (C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(float))
        : std::max<size_t>(C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(uint16_t),
                           static_cast<size_t>(24u) * static_cast<size_t>(intermediate_size_) * sizeof(float));
    const size_t sz_mlp_up     = has_ane_share_any
        ? (C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(float))
        : (static_cast<size_t>(24u) * static_cast<size_t>(intermediate_size_) * sizeof(float));
    max_split_slots_ = std::max<size_t>(
        16ull * static_cast<size_t>(num_heads_) * 128ull,
        dflash_loaded_ ? (static_cast<size_t>(dflash_->config().block_size) * static_cast<size_t>(dflash_->config().num_heads) * 128ull) : 0ull
    );
    const size_t split_o_half_bytes = max_split_slots_ * static_cast<size_t>(head_dim_) * sizeof(uint16_t);
    const size_t hier_o_f32_bytes   = C_attn * static_cast<size_t>(num_heads_) * head_dim_ * sizeof(float);
    const size_t sz_split_o    = std::max(split_o_half_bytes, hier_o_f32_bytes);
    const size_t sz_mtp_emb    = mtp_loaded_ ? (C_attn * hidden_size_ * sizeof(float)) : 0u;
    const size_t sz_mtp_concat = mtp_loaded_ ? (C_attn * 2 * hidden_size_ * sizeof(float)) : 0u;
    const size_t sz_sk_part    = 8ull * 16ull * hidden_size_ * sizeof(float);
    draft_row_map_cap_ = std::max<uint32_t>(static_cast<uint32_t>(vocab_size_), 1024u);
    const size_t max_am_parts  = std::max<size_t>(128u, ceil_div(static_cast<uint32_t>(vocab_size_), 32u));
    const size_t min_draft_parts = mtp_loaded_ ? ceil_div(draft_row_map_cap_, 8u) : 0u;
    const size_t m1_am_parts   = ceil_div(static_cast<uint32_t>(vocab_size_), 8u);
    const size_t sz_argmax_parts = std::max({static_cast<size_t>(16u) * max_am_parts, min_draft_parts, m1_am_parts}) * 8u;

    const MTLResourceOptions heap_buf_opts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked;
    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    auto align_up = [](size_t v, size_t a) -> size_t {
        return (a > 1u) ? ((v + a - 1u) & ~(a - 1u)) : v;
    };
    auto sa = [&](size_t len) -> MTLSizeAndAlign {
        return (len > 0u) ? [dev heapBufferSizeAndAlignWithLength:len options:heap_buf_opts]
                          : MTLSizeAndAlign{0u, 1u};
    };

    MTLSizeAndAlign sa_qkv        = sa(sz_qkv);
    MTLSizeAndAlign sa_qkv_conv   = sa(sz_qkv_conv);
    MTLSizeAndAlign sa_z          = sa(sz_z);
    MTLSizeAndAlign sa_q          = sa(sz_q);
    MTLSizeAndAlign sa_k          = sa(sz_k);
    MTLSizeAndAlign sa_v          = sa(sz_v);
    MTLSizeAndAlign sa_attn_out   = sa(sz_attn_out);
    MTLSizeAndAlign sa_gdn_normed = sa(sz_gdn_normed);
    MTLSizeAndAlign sa_split_o    = sa(sz_split_o);
    MTLSizeAndAlign sa_mlp_gate   = sa(sz_mlp_gate);
    MTLSizeAndAlign sa_mlp_up     = sa(sz_mlp_up);
    MTLSizeAndAlign sa_normed     = sa(sz_normed);
    MTLSizeAndAlign sa_sk_part    = sa(sz_sk_part);
    MTLSizeAndAlign sa_am_parts   = sa(sz_argmax_parts);
    MTLSizeAndAlign sa_mtp_emb    = sa(sz_mtp_emb);
    MTLSizeAndAlign sa_mtp_concat = sa(sz_mtp_concat);

    // Attention and GDN buffers:
    //   Offset 0: buf_qkv_. It is dead after the conv1d or q_prep barrier; buf_attn_out_, followed by
    //   buf_gdn_normed_ or buf_split_o_, reuses its range.
    //   buf_z_, buf_k_, buf_v_ follow. They are written from buf_normed_, so they lie below off_normed.
    //   buf_qkv_conv_ and buf_q_ follow. buf_normed_ may overlap them: they must be dead while it is live.
    const size_t off_qkv        = 0u;
    const size_t off_attn_out   = 0u;
    const size_t off_gdn_normed = align_up(off_attn_out + sa_attn_out.size, sa_gdn_normed.align);
    const size_t off_split_o    = align_up(off_attn_out + sa_attn_out.size, sa_split_o.align);
    const size_t slot0_end      = std::max(off_qkv + sa_qkv.size,
                                           std::max(off_gdn_normed + sa_gdn_normed.size,
                                                    off_split_o + sa_split_o.size));
    const size_t off_z          = align_up(slot0_end, sa_z.align);
    const size_t off_k          = align_up(off_z + sa_z.size, sa_k.align);
    const size_t off_v          = align_up(off_k + sa_k.size, sa_v.align);
    const size_t kv_proj_end    = off_v + sa_v.size;
    const size_t off_qkv_conv   = align_up(kv_proj_end, sa_qkv_conv.align);
    const size_t off_q          = align_up(off_qkv_conv + sa_qkv_conv.size, sa_q.align);
    const size_t attn_gdn_end   = off_q + sa_q.size;

    // MLP buffers: buf_mlp_gate_ and buf_mlp_up_ do not overlap. buf_mlp_up_ also holds split-K partials.
    const size_t off_mlp_gate   = 0u;
    const size_t off_mlp_up     = align_up(off_mlp_gate + sa_mlp_gate.size, sa_mlp_up.align);
    const size_t mlp_end        = off_mlp_up + sa_mlp_up.size;

    // MTP pre-fc buffers: buf_mtp_emb_ and buf_mtp_concat_ do not overlap each other.
    const size_t off_mtp_emb    = 0u;
    const size_t off_mtp_concat = mtp_loaded_ ? align_up(off_mtp_emb + sa_mtp_emb.size, sa_mtp_concat.align) : 0u;
    const size_t mtp_end        = mtp_loaded_ ? (off_mtp_concat + sa_mtp_concat.size) : 0u;

    // buf_sk_part_ lies above buf_z_/buf_k_/buf_v_ (kv_proj_end), buf_mlp_gate_ and buf_mtp_concat_ (mtp_end).
    // buf_normed_ lies above kv_proj_end, mlp_end, sk_part_end and buf_argmax_parts_.
    const size_t off_sk_part    = align_up(std::max({kv_proj_end, off_mlp_gate + sa_mlp_gate.size, mtp_end}), sa_sk_part.align);
    const size_t sk_part_end    = off_sk_part + sa_sk_part.size;
    const size_t off_am_parts   = 0u; // used by the lm_head only; does not overlap buf_normed_
    const size_t off_normed     = align_up(std::max({kv_proj_end, mlp_end, sk_part_end, off_am_parts + sa_am_parts.size}), sa_normed.align);
    const size_t normed_end     = off_normed + sa_normed.size;

    const size_t heap_bytes = align_up(std::max({attn_gdn_end, mlp_end, normed_end, mtp_end}), 16384u);
    MTLHeapDescriptor* hdesc = [[MTLHeapDescriptor alloc] init];
    hdesc.type = MTLHeapTypePlacement;
    hdesc.storageMode = MTLStorageModePrivate;
    hdesc.hazardTrackingMode = MTLHazardTrackingModeTracked;
    hdesc.size = heap_bytes;
    id<MTLHeap> sheap = [dev newHeapWithDescriptor:hdesc];
    scratch_heap_ = sheap;

    auto alloc_in_heap = [&](size_t len, size_t off) -> id {
        if (sheap) {
            id<MTLBuffer> b = [sheap newBufferWithLength:len options:heap_buf_opts offset:off];
            if (b) return b;
        }
        return ctx_.alloc_private(len);
    };

    buf_qkv_          = alloc_in_heap(sz_qkv,          off_qkv);
    buf_qkv_conv_     = alloc_in_heap(sz_qkv_conv,     off_qkv_conv);
    buf_z_            = alloc_in_heap(sz_z,            off_z);
    buf_q_            = alloc_in_heap(sz_q,            off_q);
    buf_k_            = alloc_in_heap(sz_k,            off_k);
    buf_v_            = alloc_in_heap(sz_v,            off_v);
    buf_attn_out_     = alloc_in_heap(sz_attn_out,     off_attn_out);
    buf_gdn_normed_   = alloc_in_heap(sz_gdn_normed,   off_gdn_normed);
    buf_split_o_      = alloc_in_heap(sz_split_o,      off_split_o);
    buf_mlp_gate_     = alloc_in_heap(sz_mlp_gate,     off_mlp_gate);
    buf_mlp_up_       = alloc_in_heap(sz_mlp_up,       off_mlp_up);
    buf_normed_       = alloc_in_heap(sz_normed,       off_normed);
    buf_sk_part_      = alloc_in_heap(sz_sk_part,      off_sk_part);
    buf_argmax_parts_ = alloc_in_heap(sz_argmax_parts, off_am_parts);
    if (mtp_loaded_) {
        buf_mtp_emb_    = alloc_in_heap(sz_mtp_emb,    off_mtp_emb);
        buf_mtp_concat_ = alloc_in_heap(sz_mtp_concat, off_mtp_concat);
    }
    buf_split_m_      = ctx_.alloc_private(max_split_slots_ * sizeof(float));
    buf_sk_part_sq_   = ctx_.alloc_private(16ull * std::max<size_t>(64u, ceil_div(static_cast<uint32_t>(hidden_size_), 128u)) * sizeof(float));
    buf_dummy_        = ctx_.alloc_private(256ull);
    buf_tree_params_        = ctx_.alloc_shared(sizeof(TreeParams));
    buf_gdn_tree_wy_params_ = ctx_.alloc_shared(sizeof(GdnTreeWyParams));
    buf_dag_masks_          = ctx_.alloc_shared(192ull * 8ull * sizeof(uint32_t));
    seen_tok_mask_.assign(static_cast<size_t>(vocab_size_), 0u);
    if (dflash_loaded_) {
        buf_seen_tok_mask_ = ctx_.alloc_shared(static_cast<size_t>(vocab_size_));
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    if (sparse_kv_budget_ > 0) {
        buf_quest_scores_ = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * 7ull * QUEST_SCORE_STRIDE * sizeof(float));
        buf_quest_pages_  = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * QUEST_MAX_ACTIVE_PAGES * sizeof(uint32_t));
        buf_quest_counts_ = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * sizeof(uint32_t));
    }
    buf_logits_       = ctx_.alloc_shared(static_cast<size_t>(vocab_size_) * sizeof(float));
    buf_argmax_out_   = ctx_.alloc_shared(16ull * sizeof(uint32_t));
    if (mtp_loaded_ || dflash_loaded_) {
        buf_draft_row_map_ = ctx_.alloc_shared(static_cast<size_t>(draft_row_map_cap_) * sizeof(uint32_t));
    }
}

void Qwen38Model::init_bitscreen(size_t& kv_bytes) {
    // BitScreen: a 1-bit sign(W) by 3-bitplane(X) pre-filter for the MTP draft lm_head, specialized on
    // hidden_size_ through FC_BS_D. vocab_size_ >= 4096 keeps R = bs_vocab_ >> 11 at 2 or more; with R == 1
    // a top-2 slot would stay at -INF.
    bool want_bs = mtp_loaded_ && (vocab_size_ >= 4096) &&
                   (hidden_size_ > 0 && (hidden_size_ % 64) == 0 && hidden_size_ <= 8192);
    if (want_bs) {
        const std::vector<std::pair<uint32_t, uint32_t>> bs_fc = {{10u, static_cast<uint32_t>(hidden_size_)}};
        const std::string bs_sfx = "_d" + std::to_string(hidden_size_);
        pso_lmh_build_bitscreen_ = ctx_.pipeline_u32_constants("common", "lmh_build_bitscreen", "lmh_build_bitscreen" + bs_sfx, bs_fc);
        pso_bs_quant_x_          = ctx_.pipeline_u32_constants("common", "bitscreen_quant_x",   "bitscreen_quant_x" + bs_sfx,   bs_fc);
        pso_bs_score_b1_         = ctx_.pipeline_u32_constants("common", "bitscreen_score_unified", "", {{10u, static_cast<uint32_t>(hidden_size_)}, {6u, 1u}});
        pso_bs_score_b2_         = ctx_.pipeline_u32_constants("common", "bitscreen_score_unified", "", {{10u, static_cast<uint32_t>(hidden_size_)}, {6u, 2u}});
        pso_bs_score_b3_         = ctx_.pipeline_u32_constants("common", "bitscreen_score_unified", "", {{10u, static_cast<uint32_t>(hidden_size_)}, {6u, 3u}});
        pso_bs_select_cands_     = ctx_.pipeline("common", "bitscreen_select_cands");
        pso_bs_rescore_q4_       = ctx_.pipeline("common", "bitscreen_rescore_q4");

        const uint32_t max_v = static_cast<uint32_t>(vocab_size_);
        const uint32_t min_v = std::min<uint32_t>(32768u, max_v);
        bs_vocab_ = std::clamp(98304u, min_v, max_v);
        bs_vocab_ = (bs_vocab_ / 2048u) * 2048u; // a multiple of the bucket stride, 2,048
        const size_t bs_kw = static_cast<size_t>(hidden_size_) / 32ull;
        buf_bs_w_        = ctx_.alloc_private(static_cast<size_t>(bs_vocab_) * bs_kw * sizeof(uint32_t));
        buf_bs_meta_     = ctx_.alloc_private(static_cast<size_t>(bs_vocab_) * 2ull * sizeof(float));
        buf_bs_xbp_      = ctx_.alloc_private(8ull * 3ull * bs_kw * sizeof(uint32_t));
        buf_bs_xpc_      = ctx_.alloc_private(8ull * sizeof(float));
        buf_bs_top2_     = ctx_.alloc_private(8ull * 4096ull * 8ull); // ArgmaxOut [8, 4096]
        buf_bs_cands_    = ctx_.alloc_private(8ull * 256ull * sizeof(uint32_t));
        buf_bs_cand_cnt_ = ctx_.alloc_private(8ull * sizeof(uint32_t));
        buf_bs_extra_    = ctx_.alloc_shared(128ull * sizeof(uint32_t));
        kv_bytes += static_cast<size_t>(bs_vocab_) * (bs_kw * 4ull + 8ull);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_lmh_build_bitscreen_];
            bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_bs_w_, buf_bs_meta_});
            [enc setBytes:&bs_vocab_ length:sizeof(bs_vocab_) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(bs_vocab_, 4u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal BitScreen build error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        bs_enabled_ = true;
    }
}

void Qwen38Model::load_special_tokens(const Json& cfg, const Json& tc, const std::string& model_dir) {
    if (cfg.contains("eos_token_id")) {
        const auto& e = cfg["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    } else if (tc.contains("eos_token_id")) {
        const auto& e = tc["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    }
    if (info_.eos_token_ids.empty()) info_.eos_token_ids = {248046, 248044};

    // Collect the special and added token ids from config.json and tokenizer_config.json.
    auto add_special_id = [&](int64_t tid) {
        if (tid >= 0 && tid < vocab_size_) {
            special_tok_ids_.push_back(static_cast<uint32_t>(tid));
        }
    };
    for (int eid : info_.eos_token_ids) add_special_id(eid);
    add_special_id(image_token_id_);
    for (const char* k : {"bos_token_id", "pad_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"}) {
        if (cfg.contains(k) && cfg[k].is_int()) add_special_id(cfg[k].as_int());
        if (tc.contains(k) && tc[k].is_int()) add_special_id(tc[k].as_int());
    }
    std::string tok_cfg_path = model_dir + "/tokenizer_config.json";
    if (std::filesystem::is_regular_file(tok_cfg_path)) {
        try {
            Json tcfg = parse_json(read_file_to_string(tok_cfg_path));
            if (tcfg.contains("added_tokens_decoder") && tcfg["added_tokens_decoder"].is_object()) {
                for (const auto& kv : tcfg["added_tokens_decoder"].as_object()) {
                    char* endp = nullptr;
                    long long val = std::strtoll(kv.first.c_str(), &endp, 10);
                    if (endp && *endp == '\0') add_special_id(static_cast<int64_t>(val));
                }
            }
        } catch (...) {
            // Not fatal: the ids from config.json are used.
        }
    }
    std::sort(special_tok_ids_.begin(), special_tok_ids_.end());
    special_tok_ids_.erase(std::unique(special_tok_ids_.begin(), special_tok_ids_.end()), special_tok_ids_.end());
    const uint32_t tail_floor = (vocab_size_ > 4096) ? static_cast<uint32_t>(vocab_size_ - 4096) : FAST_DRAFT_VOCAB;
    bool has_tail_special = false;
    for (uint32_t sid : special_tok_ids_) {
        if (sid >= tail_floor) { has_tail_special = true; break; }
    }
    if (!has_tail_special && vocab_size_ >= 248077) {
        for (uint32_t sid = 248044u; sid < 248077u; ++sid) special_tok_ids_.push_back(sid);
    }
    special_tok_lo_ = static_cast<uint32_t>(vocab_size_);
    for (uint32_t sid : special_tok_ids_) {
        if (sid >= tail_floor) {
            special_tok_lo_ = sid;
            break;
        }
    }
}

void Qwen38Model::fill_model_info(const std::string& model_dir, size_t kv_bytes) {
    info_.arch = "qwen38";
    info_.model_dir = model_dir;
    info_.quant_desc = metal4_nax_active_ ? "Q4_AFFINE_G64 (Metal4-NAX) + GDN-BF16"
                                          : "Q4_AFFINE_G64 (MMA) + GDN-BF16";
    if (kv_bits_ < 16) {
        info_.quant_desc += " + KV" + std::to_string(kv_bits_);
    }
    if (sparse_kv_budget_ > 0) {
        info_.quant_desc += " + Quest(" + std::to_string(sparse_kv_budget_) + ")";
    }
    // Wait for the ANE warm-up before the ANE part of info_.quant_desc is written. A warm-up failure drops
    // the ANE and prefill falls back to the GPU; it does not abort the load.
    if (ane_ && ane_->ready()) {
        try {
            ane_->wait_warmup();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ane] Async ANE warmup failed (%s); falling back to GPU prefill\n", e.what());
            ane_.reset();
        }
    }
    if (ane_ && ane_->ready()) {
        info_.quant_desc += " + ANE(" + ane_->tag() + ")";
        if (ane_share_ && ane_share_->shared_count() > 0) {
            info_.quant_desc += " + ANE-Share(" + std::to_string(ane_share_->shared_count()) + "/" + std::to_string(num_layers_) + ")";
        }
    } else if (ane_share_ && ane_share_->shared_count() > 0) {
        info_.quant_desc += " + ANE-Share-GPU(" + std::to_string(ane_share_->shared_count()) + "/" + std::to_string(num_layers_) + ")";
    }
    if (vision_ && vision_->ready()) {
        info_.quant_desc += " + Vision";
    }
    if (mtp_loaded_) {
        info_.quant_desc += " + MTP depth " + std::to_string(mtp_depth_) + (pld_enabled_ ? " + PLD" : "");
    }
    if (dflash_loaded_) {
        const DFlashConfig& dcfg = dflash_->config();
        char fp_buf[24];
        std::snprintf(fp_buf, sizeof(fp_buf), "%016llx",
                      static_cast<unsigned long long>(dflash_->fingerprint()));
        info_.quant_desc += " + DFlash2(b" + std::to_string(dcfg.block_size) + ", " +
                            std::to_string(dcfg.num_layers) + "L, " + fp_buf + ")";
    }
    info_.vocab_size = vocab_size_;
    info_.hidden_size = hidden_size_;
    info_.num_layers = num_layers_;
    info_.num_visits = num_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.mapped_weight_bytes = store_.total_mapped_bytes() + mtp_store_.total_mapped_bytes() + embed_store_.total_mapped_bytes()
                              + (dflash_loaded_ ? dflash_->gpu_weight_bytes() : 0ull);
    info_.kv_cache_bytes = kv_bytes;
    mem_shedder_id_ = MemoryGovernor::instance().register_shedder([this](MemoryPressureLevel lvl) -> size_t {
        const uint8_t v = static_cast<uint8_t>(lvl);
        uint8_t prev = pending_pressure_shed_.load(std::memory_order_relaxed);
        while (v > prev && !pending_pressure_shed_.compare_exchange_weak(prev, v, std::memory_order_release)) {}
        return 0u;
    });
}

Qwen38Model::~Qwen38Model() {
    if (mem_shedder_id_ != 0) {
        MemoryGovernor::instance().unregister_shedder(mem_shedder_id_);
        mem_shedder_id_ = 0;
    }
    wait_pending_save();
    // Wait for GPU work still in flight (keep_warm pings, snapshot blits) before any no-copy buffer is unmapped.
    @autoreleasepool {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx_.queue();
        if (q) {
            id<MTLCommandBuffer> drain_cb = [q commandBuffer];
            if (drain_cb) {
                [drain_cb commit];
                [drain_cb waitUntilCompleted];
            }
        }
    }
    for (auto& s : ram_snapshots_) {
        s.save_cb = nil;
        mi::state_bank::discard_and_release_buffer(s.gdn_buf);
        kv_pool_.release_pages(s.page_slots);
    }
    // Release every Metal buffer reference before the backing memory is unmapped. That includes
    // keep_warm_bufs_, which retains the ANE-share hwx buffers, and the tensor views over the no-copy mmaps.
    @autoreleasepool {
        if (ctx_.supports_residency_set()) {
            std::vector<id> to_remove;
            to_remove.reserve(keep_warm_bufs_.size() + resident_slab_bufs_.size() + 16u);
            to_remove.insert(to_remove.end(), keep_warm_bufs_.begin(), keep_warm_bufs_.end());
            to_remove.insert(to_remove.end(), resident_slab_bufs_.begin(), resident_slab_bufs_.end());
            if (scratch_heap_ != nil) to_remove.push_back(scratch_heap_);
            ctx_.remove_resident_allocations(to_remove, /*commit_now=*/true);
        }
        resident_slab_bufs_.clear();
        ram_snapshots_.clear();
        kv_pool_.release_pages(active_kv_pages_);
        keep_warm_bufs_.clear();
        layers_.clear();
        states_.clear();
        mtp_ = MtpWeights{};
        embed_tokens_ = Q4Weight{};
        final_norm_ = TensorView{};
        lm_head_ = Q4Weight{};
        buf_gdn_wy_scratch_ = nil;
        buf_wide_wy_k_ = nil;
        buf_wide_wy_u_ = nil;
        buf_wide_wy_gamma_ = nil;
        buf_wide_wy_scratch_ = nil;
        buf_gdn_cancel_bak_ = nil;
        buf_rec_wy_k_[0] = buf_rec_wy_k_[1] = nil;
        buf_rec_wy_u_[0] = buf_rec_wy_u_[1] = nil;
        buf_rec_wy_gamma_[0] = buf_rec_wy_gamma_[1] = nil;
        ane_share_.reset();
        dflash_.reset();
        ane_.reset();
        vision_.reset();
    }
}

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
    size_t victim = ram_snapshots_.size();
    bool victim_reclaimable = false;
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        const auto& s = ram_snapshots_[i];
        if (!s.kv_valid || s.page_slots.empty()) continue;
        const bool excl = has_exclusive_page(s);
        if (victim == ram_snapshots_.size() ||
            (excl != victim_reclaimable && excl) ||
            (excl == victim_reclaimable &&
             (s.pin_priority < ram_snapshots_[victim].pin_priority ||
              (s.pin_priority == ram_snapshots_[victim].pin_priority &&
               s.last_used_seq < ram_snapshots_[victim].last_used_seq)))) {
            victim = i;
            victim_reclaimable = excl;
        }
    }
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
        return kv_pool_.ensure_writable_range(active_kv_pages_, start_pos, n_tokens, out_cow_ops, slab_cb);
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
    draft_vocab_size_ = std::min<uint32_t>(FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
    draft_miss_mask_ = 0u;
    reset_draft_row_map();
    token_history_.clear();
    if (!seen_tok_mask_.empty()) {
        std::fill(seen_tok_mask_.begin(), seen_tok_mask_.end(), uint8_t(0));
    }
    if (buf_seen_tok_mask_ != nil) {
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    suffix_cache_.begin_turn();
}

void Qwen38Model::add_suffix_corpus(const int* tokens, int n_tokens) {
    suffix_cache_.add_repo_doc(tokens, n_tokens);
}

void Qwen38Model::init_draft_row_map() {
    if (!buf_draft_row_map_) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    const uint32_t lo = std::min<uint32_t>(1024u, hi);
    draft_vbase_ = std::clamp(32768u, lo, hi);
    draft_in_map_.assign(static_cast<size_t>(vocab_size_), 0u);
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    uint32_t n = 0u;
    for (uint32_t id = 0u; id < draft_vbase_; ++id) {
        rm[n++] = id;
        draft_in_map_[id] = 1u;
    }
    // The special and control tokens found at load time (for example <|im_end|>, <think>) are always mapped.
    for (uint32_t id : special_tok_ids_) {
        if (id < static_cast<uint32_t>(vocab_size_) && !draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_base_count_ = n;
    draft_row_count_ = n;

    if (bs_enabled_ && buf_bs_extra_) {
        bs_in_extra_.assign(static_cast<size_t>(vocab_size_), 0u);
        uint32_t* ex = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]);
        uint32_t ne = 0u;
        for (uint32_t id : special_tok_ids_) {
            if (id < static_cast<uint32_t>(vocab_size_) && id >= bs_vocab_ && !bs_in_extra_[id] && ne < 128u) {
                ex[ne++] = id;
                bs_in_extra_[id] = 1u;
            }
        }
        bs_extra_base_ = ne;
        bs_extra_count_ = ne;
    }
}

void Qwen38Model::reset_draft_row_map() {
    if (!buf_draft_row_map_ || draft_in_map_.empty()) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    if (draft_vbase_ != std::clamp(32768u, std::min<uint32_t>(1024u, hi), hi)) {
        init_draft_row_map();
        return;
    }
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    for (uint32_t i = draft_base_count_; i < draft_row_count_; ++i) {
        uint32_t id = rm[i];
        if (id < draft_in_map_.size()) draft_in_map_[id] = 0u;
    }
    draft_row_count_ = draft_base_count_;
    if (bs_enabled_ && buf_bs_extra_ && !bs_in_extra_.empty()) {
        uint32_t* ex = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]);
        for (uint32_t i = bs_extra_base_; i < bs_extra_count_; ++i) {
            uint32_t id = ex[i];
            if (id < bs_in_extra_.size()) bs_in_extra_[id] = 0u;
        }
        bs_extra_count_ = bs_extra_base_;
    }
}

void Qwen38Model::rebuild_draft_row_map_for_vocab(uint32_t new_vbase) {
    if (!buf_draft_row_map_) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    const uint32_t clamped = std::min(new_vbase, hi);
    if (clamped <= draft_vbase_) return;

    // Keep the extra tokens with id >= clamped while the contiguous base range grows to [0..clamped-1].
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    std::vector<uint32_t> extras;
    extras.reserve(draft_row_count_ > draft_base_count_ ? (draft_row_count_ - draft_base_count_) : 0u);
    for (uint32_t i = draft_base_count_; i < draft_row_count_; ++i) {
        if (rm[i] >= clamped && rm[i] < static_cast<uint32_t>(vocab_size_)) {
            extras.push_back(rm[i]);
        }
    }
    draft_vbase_ = clamped;
    draft_in_map_.assign(static_cast<size_t>(vocab_size_), 0u);
    uint32_t n = 0u;
    for (uint32_t id = 0u; id < draft_vbase_; ++id) {
        rm[n++] = id;
        draft_in_map_[id] = 1u;
    }
    for (uint32_t id : special_tok_ids_) {
        if (id < static_cast<uint32_t>(vocab_size_) && !draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_base_count_ = n;
    for (uint32_t id : extras) {
        if (!draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_row_count_ = n;
}

void Qwen38Model::add_draft_token(int tok) {
    if (tok < 0) return;
    if (buf_draft_row_map_ && static_cast<uint32_t>(tok) < draft_in_map_.size() &&
        !draft_in_map_[tok] && draft_row_count_ < draft_row_map_cap_) {
        uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
        draft_in_map_[tok] = 1u;
        rm[draft_row_count_++] = static_cast<uint32_t>(tok);
    }
    if (bs_enabled_ && static_cast<uint32_t>(tok) >= bs_vocab_ &&
        static_cast<uint32_t>(tok) < bs_in_extra_.size() &&
        buf_bs_extra_ && !bs_in_extra_[tok] && bs_extra_count_ < 128u) {
        uint32_t* ex = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]);
        bs_in_extra_[tok] = 1u;
        ex[bs_extra_count_++] = static_cast<uint32_t>(tok);
    }
}

id Qwen38Model::encode_draft_lm_head(id enc_id, uint32_t B, uint32_t& out_V, uint32_t& out_n_parts) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    // BitScreen covers bs_vocab_ tokens. Once draft_vocab_size_ grows past that, the Q4 path below is used.
    if (bs_enabled_ && B >= 1u && B <= 3u && draft_vocab_size_ <= bs_vocab_) {
        // 1. Quantize buf_normed_[0..B-1] (FP16) into 3 bitplanes.
        const uint32_t bs_kw = static_cast<uint32_t>(hidden_size_) / 32u;
        const uint32_t quant_tg = (bs_kw + 31u) & ~31u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bs_quant_x_];
        bind_buffers(enc, {buf_normed_, buf_bs_xbp_, buf_bs_xpc_});
        [enc setBytes:&B length:sizeof(B) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(quant_tg, 1, 1)];
        barrier();

        // 2. Popcount screen of sign(W) against the bitplanes. Each simdgroup keeps its top 2.
        BitScreenParams bsp{bs_vocab_, B, bs_extra_count_, bs_vocab_ >> 11};
        id score_pso = (B == 1u) ? pso_bs_score_b1_ : ((B == 2u) ? pso_bs_score_b2_ : pso_bs_score_b3_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)score_pso];
        bind_buffers(enc, {buf_bs_w_, buf_bs_meta_, buf_bs_xbp_, buf_bs_xpc_, buf_bs_top2_});
        [enc setBytes:&bsp length:sizeof(bsp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();

        // 3. Select the candidates from the 4,096 simdgroup results of each row.
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bs_select_cands_];
        bind_buffers(enc, {buf_bs_top2_, buf_bs_extra_, buf_bs_cands_, buf_bs_cand_cnt_});
        [enc setBytes:&bsp length:sizeof(bsp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // 4. Rescore up to 256 candidates per row with the Q4 lm_head weights.
        QmmParams qp{B, 256u, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bs_rescore_q4_];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_bs_cands_, buf_bs_cand_cnt_,
                           buf_mtp_logits_, buf_argmax_parts_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(64u, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();

        out_V = 256u;
        out_n_parts = 64u;
        return buf_bs_cands_;
    }

    if (buf_draft_row_map_ != nil && draft_vocab_size_ > draft_vbase_) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    const uint32_t V = draft_row_count_;
    out_V = V;
    if (B >= 2u) {
        uint32_t n_tg_am = ceil_div(V, 32u);
        out_n_parts = n_tg_am;
        QmmParams qp{B, V, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_lmhead_max_f16x_indexed_];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_mtp_logits_, buf_argmax_parts_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_draft_row_map_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t n_tg_am = ceil_div(V, 8u);
        out_n_parts = n_tg_am;
        QmmParams qp{1u, V, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x_indexed_max_];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_mtp_logits_, buf_argmax_parts_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_draft_row_map_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    barrier();
    return buf_draft_row_map_;
}

void Qwen38Model::maybe_widen_draft_vocab(int tok) {
    if (draft_vocab_size_ >= static_cast<uint32_t>(vocab_size_)) return;
    if (tok < 0 || static_cast<uint32_t>(tok) >= special_tok_lo_) return; // special and control tokens do not count
    const uint32_t utok = static_cast<uint32_t>(tok);
    bool missed = (utok >= draft_vocab_size_);
    if (missed) {
        // Do not widen for a repeated token already mapped in row_map (and in BitScreen when BitScreen is active).
        const bool in_rmap = (buf_draft_row_map_ != nil && utok < draft_in_map_.size() && draft_in_map_[utok] != 0u);
        const bool bs_active = bs_enabled_ && (draft_vocab_size_ <= bs_vocab_);
        const bool in_bs = (!bs_active) || (utok < bs_vocab_) ||
                           (utok < bs_in_extra_.size() && bs_in_extra_[utok] != 0u);
        if (in_rmap && in_bs) missed = false;
    }
    draft_miss_mask_ = ((draft_miss_mask_ << 1) | (missed ? 1u : 0u)) & 0xFFFFu;
    if (!missed) return;
    // Widen only when at least 2 of the last 16 bonus tokens missed the current tier, so a single rare word
    // does not enlarge the draft head.
    if (__builtin_popcount(draft_miss_mask_) >= 2) {
        if (draft_vocab_size_ < MED_DRAFT_VOCAB) {
            draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        } else if (draft_vocab_size_ < HI_DRAFT_VOCAB) {
            draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        } else {
            draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
        }
        draft_miss_mask_ = 0u;
    }
}

void Qwen38Model::encode_qmm_q4_f16x(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    // Generated kernels for this weight's (N, K) at every row count (init_kgen_mlp, src/kgen/kgen.cpp).
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = w.out_dim, K = w.in_dim, H = static_cast<uint32_t>(hidden_size_);
    const int st = add_res ? 1 : 0;   // LINx_ST + 1 == LINx_RES
    const QmmParams p{M, N, K, add_res ? 1u : 0u};
    auto reduce = [&](int role, uint32_t sk) {   // y = (add_res ? y : 0) + the sk partials in buf_sk_part_
        const QmmSkParams sp{M, N, K, add_res ? 1u : 0u, sk};
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)lin_pso(w, role)];
        bind_buffers(enc, {buf_sk_part_, {y_buf, y_off}});
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(M * N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    if (M <= 8u && ((M == 1u && N <= H) || N == H) && K >= 6144u) {
        // Long K: split-K partials into buf_sk_part_ (2 splits at 1 row, sk(K) at 2..8 rows), then the reducer.
        const uint32_t sk = (M == 1u) ? 2u : kgen::linear_sk(K);
        encode_qmm_partials(enc, w, x_buf, x_off, M, sk);
        reduce(M == 1u ? kgen::LIN_RED1 : kgen::LIN_RED, sk);
        return;
    }
    if (M <= 8u) {
        int role;
        MTLSize grid, tg;
        if (M == 1u) {
            role = kgen::LIN1_ST + st; grid = MTLSizeMake(ceil_div(N, 8u), 1, 1); tg = MTLSizeMake(32, 4, 1);
        } else if ((M == 2u || M == 3u) && (K & 63u) == 0u && (x_off & 15u) == 0u) {   // GEMV loads X as uint4
            role = (M == 2u ? kgen::LIN2_ST : kgen::LIN3_ST) + st; grid = MTLSizeMake(ceil_div(N, 16u), 1, 1); tg = MTLSizeMake(128, 1, 1);
        } else {
            role = kgen::LIN8_ST + st; grid = MTLSizeMake(ceil_div(N, 32u), 1, 1); tg = MTLSizeMake(256, 1, 1);
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)lin_pso(w, role)];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        return;
    }
    if (N <= 64u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_smalln_f16x_];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 16u), ceil_div(M, 32u), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    // 64-row tiles: Metal 4 matmul2d on GPUs with neural accelerators, the generated kernel elsewhere.
    const bool a16 = q4_is_aligned16(w);
    id m4 = metal4_nax_active_ ? (a16 ? pso_qmm_q4_tiled_f16x_m4_a16_ : pso_qmm_q4_tiled_f16x_m4_) : nil;
    id tiled = (m4 != nil) ? m4 : lin_pso(w, kgen::LINT_ST + st);
    auto block = [&](uint32_t m, size_t xo, size_t yo) {   // 8/16/24-row blocks, the engine's tile choice for m rows
        const QmmParams pb{m, N, K, add_res ? 1u : 0u};
        int role;
        MTLSize grid;
        if (m <= 8u) { role = kgen::LIN8_ST + st; grid = MTLSizeMake(ceil_div(N, 32u), 1, 1); }
        else if (m <= 16u || (m >= 25u && m <= 32u)) { role = kgen::LIN16_ST + st; grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(m, 16u), 1); }
        else { role = kgen::LIN24_ST + st; grid = MTLSizeMake(ceil_div(N, 16u), ceil_div(m, 24u), 1); }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)lin_pso(w, role)];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, xo}, {y_buf, yo}});
        [enc setBytes:&pb length:sizeof(pb) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    // M > 64 with a remainder of 1..48 rows: the tiles take main_m = M & ~63 rows and a block kernel takes the rest.
    // They write disjoint rows, so no barrier separates them.
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {
        const uint32_t main_m = M & ~63u;
        const QmmParams pm{main_m, N, K, add_res ? 1u : 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)tiled];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&pm length:sizeof(pm) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), main_m / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        block(M - main_m, x_off + static_cast<size_t>(main_m) * K * sizeof(uint16_t), y_off + static_cast<size_t>(main_m) * N * sizeof(float));
        return;
    }
    // For M in 49..64, matrices of at least 32M elements use the tiles; smaller ones, and M <= 48, use the blocks.
    const bool large_w = (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) >= 32ull * 1024ull * 1024ull);
    if (M <= 48u || (M <= 64u && !large_w)) {
        block(M, x_off, y_off);
        return;
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)tiled];
    bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Split-K partial sums of x W^T for M <= 8 rows into buf_sk_part_ (split s at offset s * M * N floats).
void Qwen38Model::encode_qmm_partials(id enc_id, const Q4Weight& w, id x_buf, size_t x_off, uint32_t M, uint32_t sk) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = w.out_dim, K = w.in_dim;
    const QmmSkParams sp{M, N, K, 1u, sk};
    int role;
    MTLSize grid, tg;
    if (M == 1u) {
        role = kgen::LIN1_P; grid = MTLSizeMake(ceil_div(N, 8u), 1, sk); tg = MTLSizeMake(32, 4, 1);
    } else if ((M == 2u || M == 3u) && (K & 63u) == 0u && (x_off & 15u) == 0u) {
        role = (M == 2u) ? kgen::LIN2_P : kgen::LIN3_P; grid = MTLSizeMake(ceil_div(N, 16u), 1, sk); tg = MTLSizeMake(128, 1, 1);
    } else {
        role = (sk == 8u) ? kgen::LIN8_P8 : kgen::LIN8_P; grid = MTLSizeMake(ceil_div(N, 32u), 1, sk); tg = MTLSizeMake(256, 1, 1);
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)lin_pso(w, role)];
    bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, buf_sk_part_});
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void Qwen38Model::encode_qmm_q4_f16x_and_norm(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
    uint32_t M, const TensorView& next_norm, id normed_buf
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t sk = (M == 1u) ? 2u : kgen::linear_sk(w.in_dim);
    encode_qmm_partials(enc, w, x_buf, x_off, M, sk);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_sk_reduce_norm_mt(enc, buf_sk_part_, y_buf, y_off, next_norm, nil, normed_buf, M, w.out_dim, w.in_dim, sk);
}

void Qwen38Model::encode_qmm_q4_f16x_and_dual_norm(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
    uint32_t M, const TensorView& next_norm, id out_f32_buf, id out_f16_buf
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t sk = (M == 1u) ? 2u : kgen::linear_sk(w.in_dim);
    encode_qmm_partials(enc, w, x_buf, x_off, M, sk);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_sk_reduce_norm_mt(enc, buf_sk_part_, y_buf, y_off, next_norm, out_f32_buf, out_f16_buf, M, w.out_dim, w.in_dim, sk);
}

void Qwen38Model::encode_sk_reduce_norm_mt(
    id enc_id, id part_y_buf, id hid_buf, size_t hid_off,
    const TensorView& next_norm, id dual_out_f32, id out_f16_buf,
    uint32_t M, uint32_t N, uint32_t K, uint32_t sk
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const QmmSkNormParams sp{M, N, K, 1u, sk, rms_eps_};
    const uint32_t n_tiles = ((N & 3u) == 0u) ? ceil_div(N, 512u) : ceil_div(N, 128u);
    // The two-pass reducer is used for M >= 2 only. At M == 1 the single-pass reducer needs one dispatch
    // and one barrier fewer per call.
    const bool use_mt = (M >= 2u) &&
                        (pso_mma_sk_reduce_rmsnorm_mt_p1_ != nil) &&
                        (dual_out_f32 != nil ? pso_mma_sk_reduce_dual_norm_mt_p2_ != nil
                                             : pso_mma_sk_reduce_rmsnorm_mt_p2_ != nil) &&
                        (buf_sk_part_sq_ != nil) &&
                        (static_cast<size_t>(M) * n_tiles * sizeof(float) <= [(id<MTLBuffer>)buf_sk_part_sq_ length]);
    if (use_mt) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_rmsnorm_mt_p1_];
        bind_buffers(enc, {part_y_buf, {hid_buf, hid_off}, buf_sk_part_sq_});
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        id p2_pso = (dual_out_f32 != nil) ? pso_mma_sk_reduce_dual_norm_mt_p2_ : pso_mma_sk_reduce_rmsnorm_mt_p2_;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)p2_pso];
        bind_buffers(enc, {{hid_buf, hid_off}, next_norm, buf_sk_part_sq_, out_f16_buf});
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        if (dual_out_f32 != nil) [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }

    id reduce_pso = (dual_out_f32 != nil) ? pso_mma_sk_reduce_dual_norm_f16_ : pso_mma_sk_reduce_norm_f16_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)reduce_pso];
    bind_buffers(enc, {part_y_buf, {hid_buf, hid_off}, next_norm, out_f16_buf});
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    if (dual_out_f32 != nil) [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(reduce_pso, 1024u), 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// The MLP kernels, generated at load for the shapes the loaded weights use (src/kgen/kgen.cpp) and compiled with the
// engine's math options: gate/up + SwiGLU for the target, MTP head and DFlash drafter at every row count, and the
// fused down + reduce + norm paths for the target when the shape fits. MOMETAL_HAND_MLP=1 skips the fused paths.
void Qwen38Model::init_kgen_mlp() {
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_);
    std::vector<std::pair<uint32_t, uint32_t>> shapes;
    auto want = [&](const Q4Weight& g) {
        if (g.w.buffer == nil) return;
        const std::pair<uint32_t, uint32_t> nk{g.out_dim, g.in_dim};
        if (std::find(shapes.begin(), shapes.end(), nk) == shapes.end()) shapes.push_back(nk);
    };
    for (int l = 0; l < num_layers_; ++l)
        if (layers_[l].ane_share_idx < 0) want(layers_[l].gate_proj);
    if (mtp_loaded_) want(mtp_.layer.gate_proj);
    if (dflash_loaded_)
        for (int l = 0; l < dflash_->config().num_layers; ++l) want(as_q4(dflash_->layer(l).gate_proj));
    if (shapes.size() > 4u) throw std::runtime_error("kgen: more than 4 SwiGLU shapes");
    const bool fused = (std::getenv("MOMETAL_HAND_MLP") == nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    bool mlp_ok = false;
    std::string why;
    // Linear sets: one per (N, K, alignment), with the roles its weights' call sites can pick.
    std::vector<kgen::LinearShape> lin;
    auto want_lin = [&](const Q4Weight& w, uint32_t roles) {
        if (w.w.buffer == nil || !kgen::linear_supported(w.out_dim, w.in_dim)) return;
        const bool a16 = q4_is_aligned16(w);
        for (auto& x : lin) if (x.N == w.out_dim && x.K == w.in_dim && x.a16 == a16) { x.roles |= roles; return; }
        lin.push_back(kgen::LinearShape{w.out_dim, w.in_dim, a16, roles});
    };
    want_lin(lm_head_, qmm_roles(lm_head_, false));   // full logits (sampling); argmax paths use their own kernels
    for (int l = 0; l < num_layers_; ++l) {
        const LayerWeights& lw = layers_[l];
        if (lw.is_linear) {
            for (const Q4Weight* w : {&lw.in_proj_qkv, &lw.in_proj_z, &lw.in_proj_a, &lw.in_proj_b}) want_lin(*w, qmm_roles(*w, false));
            want_lin(lw.out_proj, qmm_roles(lw.out_proj, true));
        } else {
            for (const Q4Weight* w : {&lw.q_proj, &lw.k_proj, &lw.v_proj}) want_lin(*w, qmm_roles(*w, false));
            want_lin(lw.o_proj, qmm_roles(lw.o_proj, true));
        }
        if (lw.ane_share_idx < 0) want_lin(lw.down_proj, qmm_roles(lw.down_proj, true));
    }
    if (mtp_loaded_) {
        for (const Q4Weight* w : {&mtp_.fc, &mtp_.layer.q_proj, &mtp_.layer.k_proj, &mtp_.layer.v_proj}) want_lin(*w, qmm_roles(*w, false));
        for (const Q4Weight* w : {&mtp_.layer.o_proj, &mtp_.layer.down_proj}) want_lin(*w, qmm_roles(*w, true));
    }
    if (dflash_loaded_) {   // drafter weights: either epilogue, plus the split-K partials its own steps dispatch directly
        auto df = [&](const Q4Weight& w) {
            uint32_t r = qmm_roles(w, false) | qmm_roles(w, true) | (1u << kgen::LIN1_P) | (1u << kgen::LIN8_P);
            if (w.in_dim >= 12288u) r |= (1u << kgen::LIN8_P8);
            want_lin(w, r);
        };
        df(as_q4(dflash_->fc()));
        for (int l = 0; l < dflash_->config().num_layers; ++l) {
            const DFlashLayerWeights& dl = dflash_->layer(l);
            for (const auto* t : {&dl.attn_kernel_proj, &dl.mlp_kernel_proj, &dl.q_proj, &dl.k_proj, &dl.v_proj, &dl.o_proj, &dl.down_proj})
                df(as_q4(*t));
        }
    }
    if (lin.size() > static_cast<size_t>(kGenLinMax)) throw std::runtime_error("kgen: too many linear shapes");
    const kgen::Library gen = kgen::engine_library(shapes, lin, H,
                                                   fused ? I : 0u, &mlp_ok, &why);
    const auto t1 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::compile_source_cached(dev, "qwen38_kgen_main", gen.source);
        auto make = [&](const std::string& name) -> id {
            return MetalContext::pipeline_cached(dev, "qwen38_kgen_main", lib, name);
        };
        gen_sw_count_ = 0;
        for (const auto& [N, K] : shapes) {
            GenSwiglu& g = gen_sw_[gen_sw_count_++];
            g.n = N; g.k = K;
            for (int r = 0; r < kgen::SW_COUNT; ++r) g.pso[r] = make(kgen::swiglu_name(r, N, K));
        }
        gen_lin_count_ = 0;
        {
            for (const auto& ls : lin) {
                GenLinear& L = gen_lin_[gen_lin_count_++];
                L.n = ls.N; L.k = ls.K; L.a16 = ls.a16;
                for (int r = 0; r < kgen::LIN_COUNT; ++r)
                    if ((ls.roles >> r) & 1u) L.pso[r] = make(kgen::linear_name(r, ls.N, ls.K, ls.a16));
            }
        }
        const GenSwiglu* tsw = nullptr;
        for (int s = 0; s < gen_sw_count_; ++s) if (gen_sw_[s].n == I && gen_sw_[s].k == H) tsw = &gen_sw_[s];
        if (mlp_ok && tsw != nullptr) {
            const uint32_t sk = (I >= 12288u) ? 4u : 2u;
            const std::string h = std::to_string(H), i = std::to_string(I), s = std::to_string(sk);
            const std::string dn = "g_q4mm_part_n" + h + "_k" + i + "_sk" + s;
            const std::string sumsq8 = "g_add_sumsq_n" + h + "_sk" + s, apply = "g_rms_apply_n" + h;
            pso_gen_mlp_[0] = tsw->pso[kgen::SW8_A16]; pso_gen_mlp_[4] = tsw->pso[kgen::SW8_U];
            pso_gen_mlp_[1] = make(dn + "_a16"); pso_gen_mlp_[5] = make(dn + "_u");
            pso_gen_mlp_[2] = make(sumsq8); pso_gen_mlp_[3] = make(apply);
            pso_gen_gemv_[0] = tsw->pso[kgen::SW1];
            pso_gen_gemv_[1] = make("g_gemv1_part_n" + h + "_k" + i + "_sk2");
            pso_gen_gemv_[2] = make("g_reduce1_norm_n" + h + "_sk2");
            pso_gen_gemv_[3] = tsw->pso[kgen::SW2]; pso_gen_gemv_[4] = tsw->pso[kgen::SW3]; pso_gen_gemv_[5] = tsw->pso[kgen::SW4];
            pso_gen_gemv_[6] = make("g_gemv2_part_n" + h + "_k" + i + "_sk" + s);
            pso_gen_gemv_[7] = make("g_gemv3_part_n" + h + "_k" + i + "_sk" + s);
            pso_gen_gemv_[8] = make("g_add_sumsq_m2_n" + h + "_sk" + s);
            pso_gen_gemv_[9] = make("g_add_sumsq_m3_n" + h + "_sk" + s);
            pso_gen_gemv_[10] = pso_gen_mlp_[2]; pso_gen_gemv_[11] = pso_gen_mlp_[3]; pso_gen_gemv_[12] = pso_gen_mlp_[5];
            pso_gen_tiled_[0] = tsw->pso[kgen::SWT_U];
            pso_gen_tiled_[1] = make("g_tiled_res_n" + h + "_k" + i + "_u");
            pso_gen_nb_[0] = tsw->pso[kgen::SW16_U]; pso_gen_nb_[1] = tsw->pso[kgen::SW24_U];
            pso_gen_nb_[2] = make("g_nb1_res_n" + h + "_k" + i + "_u");
            pso_gen_nb_[3] = make("g_nb2_res_n" + h + "_k" + i + "_u");
            pso_gen_nb_[4] = make("g_nb3_res_n" + h + "_k" + i + "_u");
            gen_mlp_sk_ = sk;
            if (clamp_tg_width(pso_gen_gemv_[2], 1024u) != 1024u || clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u) != 1024u) {
                std::fprintf(stderr, "[kgen] one-row reduce width differs from the engine's; 1..4 rows use the unfused path\n");
                for (auto& x : pso_gen_gemv_) x = nil;
            }
        } else if (fused) {
            std::fprintf(stderr, "[kgen] fused MLP paths off for H=%u I=%u: %s\n", H, I, why.c_str());
        }
    }
    const auto t2 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[kgen] %zu kernels (%d SwiGLU shape%s, %d linear shape%s%s, fused MLP %s), %zu bytes of Metal, generated in %.1f ms, compiled in %.0f ms\n",
                 gen.kernels.size(), gen_sw_count_, gen_sw_count_ == 1 ? "" : "s", gen_lin_count_, gen_lin_count_ == 1 ? "" : "s",
                 "", mlp_ok ? "on" : "off", gen.source.size(),
                 std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());
}

// The generated linear set for this weight's (N, K, alignment), or nullptr for a shape the templates do not cover.
const Qwen38Model::GenLinear* Qwen38Model::gen_linear(const Q4Weight& w) const {
    const bool a16 = q4_is_aligned16(w);
    for (int i = 0; i < gen_lin_count_; ++i)
        if (gen_lin_[i].n == w.out_dim && gen_lin_[i].k == w.in_dim && gen_lin_[i].a16 == a16) return &gen_lin_[i];
    return nullptr;
}

id Qwen38Model::lin_pso(const Q4Weight& w, int role) const {
    const GenLinear* g = gen_linear(w);
    if (g == nullptr || g->pso[role] == nil) {
        // Printed here as well: the throw unwinds through an open command encoder, which Metal reports first.
        const std::string msg = "kgen: no generated linear kernel " + kgen::linear_name(role, w.out_dim, w.in_dim, q4_is_aligned16(w));
        std::fprintf(stderr, "[kgen] fatal: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
    return g->pso[role];
}

uint32_t Qwen38Model::qmm_roles(const Q4Weight& w, bool residual) const {
    const uint32_t H = static_cast<uint32_t>(hidden_size_), N = w.out_dim, K = w.in_dim;
    const int s = residual ? 1 : 0;
    auto b = [](int r) { return 1u << r; };
    uint32_t m = b(kgen::LIN8_ST + s) | b(kgen::LIN16_ST + s) | b(kgen::LIN24_ST + s) | b(kgen::LINT_ST + s);
    if (N <= H && K >= 6144u) m |= b(kgen::LIN1_P) | b(kgen::LIN_RED1);
    else                      m |= b(kgen::LIN1_ST + s);
    if (N == H && K >= 6144u) m |= b(kgen::LIN2_P) | b(kgen::LIN3_P) | b(kgen::LIN8_P) | b(kgen::LIN_RED);
    else                      m |= b(kgen::LIN2_ST + s) | b(kgen::LIN3_ST + s);
    return m;
}

// Gate and up projections with SwiGLU for M rows into y_buf (half), from the generated set for this (N, K).
void Qwen38Model::encode_swiglu(id enc_id, const Q4Weight& g, const Q4Weight& u, id x_buf, size_t x_off, id y_buf, uint32_t M,
                                bool rows8) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GenSwiglu* set = nullptr;
    for (int s = 0; s < gen_sw_count_; ++s) if (gen_sw_[s].n == g.out_dim && gen_sw_[s].k == g.in_dim) set = &gen_sw_[s];
    if (set == nullptr)
        throw std::runtime_error("kgen: no SwiGLU kernels for N=" + std::to_string(g.out_dim) + " K=" + std::to_string(g.in_dim));
    const bool a16 = q4_pair_aligned16(g, u);
    const uint32_t N = g.out_dim;
    int role;
    MTLSize grid, tg;
    if (M == 1u) {
        role = kgen::SW1; grid = MTLSizeMake(ceil_div(N, 8u), 1, 1); tg = MTLSizeMake(32, 4, 1);
    } else if (M <= 3u && !rows8) {
        role = kgen::SW1 + static_cast<int>(M) - 1; grid = MTLSizeMake(ceil_div(N, 4u), 1, 1); tg = MTLSizeMake(128, 1, 1);
    } else if (M == 4u && !rows8) {
        role = kgen::SW4; grid = MTLSizeMake(ceil_div(N, 8u), 1, 1); tg = MTLSizeMake(128, 1, 1);
    } else if (M <= 8u) {
        role = a16 ? kgen::SW8_A16 : kgen::SW8_U; grid = MTLSizeMake(ceil_div(N, 16u), 1, 1); tg = MTLSizeMake(256, 1, 1);
    } else if (M <= 16u || (M >= 25u && M <= 32u)) {
        role = a16 ? kgen::SW16_A16 : kgen::SW16_U; grid = MTLSizeMake(ceil_div(N, 8u), ceil_div(M, 16u), 1); tg = MTLSizeMake(256, 1, 1);
    } else if (M <= 48u) {
        role = a16 ? kgen::SW24_A16 : kgen::SW24_U; grid = MTLSizeMake(ceil_div(N, 8u), ceil_div(M, 24u), 1); tg = MTLSizeMake(256, 1, 1);
    } else {
        role = a16 ? kgen::SWT_A16 : kgen::SWT_U; grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 64u), 1); tg = MTLSizeMake(128, 1, 1);
    }
    id pso = set->pso[role];
    if ((role == kgen::SWT_A16 || role == kgen::SWT_U) && metal4_nax_active_) {
        id m4 = a16 ? pso_qmm_q4_swiglu_f16x_m4_a16_ : pso_qmm_q4_swiglu_f16x_m4_;
        if (m4 != nil) pso = m4;
    } else if (gen_sw_uses_[role]++ == 0) {
        std::fprintf(stderr, "[kgen] first use of %s (M=%u)\n", kgen::swiglu_name(role, N, g.in_dim).c_str(), M);
    }
    const QmmParams qp{M, N, g.in_dim, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, {x_buf, x_off}, y_buf});
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void Qwen38Model::init_stage_prof() {
    if (std::getenv("MOMETAL_STAGE_PROF") == nullptr) return;
    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> cs in dev.counterSets) if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
    if (ts == nil || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        std::fprintf(stderr, "[stage_prof] no stage-boundary timestamps on this GPU\n");
        return;
    }
    MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts;
    d.storageMode = MTLStorageModeShared;
    d.sampleCount = 4096;
    NSError* err = nil;
    prof_samples_ = [dev newCounterSampleBufferWithDescriptor:d error:&err];
    prof_fence_ = [dev newFence];
    prof_on_ = (prof_samples_ != nil);
    std::fprintf(stderr, "[stage_prof] on: %d\n", prof_on_ ? 1 : 0);
}

id Qwen38Model::prof_new_enc(const char* name) {
    MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
    d.dispatchType = MTLDispatchTypeConcurrent;
    d.sampleBufferAttachments[0].sampleBuffer = (id<MTLCounterSampleBuffer>)prof_samples_;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2u * prof_n_;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2u * prof_n_ + 1u;
    id<MTLComputeCommandEncoder> e = [(id<MTLCommandBuffer>)prof_cb_ computeCommandEncoderWithDescriptor:d];
    if (prof_n_ > 0) [e waitForFence:(id<MTLFence>)prof_fence_];
    prof_names_.emplace_back(name);
    ++prof_n_;
    prof_cur_enc_ = e;
    return e;
}

id Qwen38Model::prof_begin(id cb, const char* name) {
    prof_cb_ = cb;
    prof_n_ = 0;
    prof_names_.clear();
    return prof_new_enc(name);
}

id Qwen38Model::prof_mark(id enc_id, const char* name) {
    if (prof_cb_ == nil || prof_n_ >= 2040u) return enc_id;
    id<MTLComputeCommandEncoder> e = enc_id;
    [e updateFence:(id<MTLFence>)prof_fence_];
    [e endEncoding];
    return prof_new_enc(name);
}

void Qwen38Model::prof_finish_round(double cb_ms) {
    NSData* data = [(id<MTLCounterSampleBuffer>)prof_samples_ resolveCounterRange:NSMakeRange(0, 2u * prof_n_)];
    if (data == nil) return;
    const MTLCounterResultTimestamp* r = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
    const uint64_t t0 = r[0].timestamp, t1 = r[2u * prof_n_ - 1u].timestamp;
    if (t1 <= t0 || r[0].timestamp == MTLCounterErrorValue) return;
    const double ms_per_tick = cb_ms / static_cast<double>(t1 - t0);   // the first start to the last end spans the CB
    double sum = 0.0;
    for (uint32_t i = 0; i < prof_n_; ++i) {
        const uint64_t a = r[2u * i].timestamp, b = r[2u * i + 1u].timestamp;
        if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
        const double ms = static_cast<double>(b - a) * ms_per_tick;
        sum += ms;
        auto it = std::find_if(prof_acc_.begin(), prof_acc_.end(), [&](const auto& x) { return x.first == prof_names_[i]; });
        if (it == prof_acc_.end()) prof_acc_.emplace_back(prof_names_[i], ms);
        else it->second += ms;
    }
    ++prof_rounds_;
    prof_cb_ms_ += cb_ms;
    prof_sum_ms_ += sum;
    if (prof_rounds_ % 50 == 0) {
        std::string line;
        char buf[96];
        for (const auto& [n, v] : prof_acc_) {
            std::snprintf(buf, sizeof(buf), " %s=%.2f", n.c_str(), v / prof_rounds_);
            line += buf;
        }
        std::fprintf(stderr, "[stage_prof] rounds=%d stages=%u cb=%.2f sum=%.2f |%s\n", prof_rounds_, prof_n_,
                     prof_cb_ms_ / prof_rounds_, prof_sum_ms_ / prof_rounds_, line.c_str());
    }
}

// Compiles generated Metal source through the process-wide flock()-safe MTLBinaryArchive cache.
static id<MTLLibrary> kgen_compile(id<MTLDevice> dev, const std::string& src, const char* what) {
    return (id<MTLLibrary>)MetalContext::compile_source_cached(
        dev, std::string("qwen38_kgen_") + (what ? what : "gen"), src);
}

static id kgen_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name) {
    return MetalContext::pipeline_cached(dev, "qwen38_kgen", lib, name);
}

void Qwen38Model::init_gen_gdn() {
    // Generated 8-row recurrent layer (verify rounds): qkv/z, a/b, tree prework, WY verify, gated norm, out-projection.
    if (std::getenv("MOMETAL_HAND_GDN") != nullptr) return;
    if (num_lin_layers_ <= 0) return;
    const kgen::GdnShape d{static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                           static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_)};
    const auto t0 = std::chrono::steady_clock::now();
    kgen::Library gen;
    try {
        gen = kgen::gdn_library(d, /*aligned=*/false);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "[kgen] 8-row recurrent layer: %s; using the hand-written path\n", e.what());
        return;
    }
    gen_out_k_ = d.Hv * d.Dv;
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lib = kgen_compile(dev, gen.source, "recurrent layer");
        for (int i = 0; i < 8; ++i) pso_gen_gdn_[i] = kgen_pipeline(dev, lib, gen.kernels[i]);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[kgen] 8-row recurrent layer: %zu kernels in %.0f ms\n", gen.kernels.size(), ms);
}

// Generated recurrent-layer kernels for prefill and the 1..8-row non-recording paths: they take the hand-written kernels'
// bindings, parameters and geometry (bitwise-equal under strict math), so they replace those pipelines in place.
void Qwen38Model::init_gen_gdn_rest() {
    if (num_lin_layers_ <= 0) return;
    const kgen::GdnRestShape g{static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                               static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_), 4u};
    std::string why;
    const kgen::Library gen = kgen::gdn_rest_library(g, true, &why);
    if (gen.source.empty()) throw std::runtime_error("kgen: recurrent-layer shape not supported by the generator: " + why);
    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lib = kgen_compile(dev, gen.source, "recurrent layer (prefill)");
        auto pso = [&](int role) { return kgen_pipeline(dev, lib, gen.kernels[role]); };
        pso_gdn_conv_qknorm_gates_pf_f16_ = pso(kgen::GR_PREWORK_F16);
        pso_gdn_conv_qknorm_gates_pf_ = pso(kgen::GR_PREWORK_F32);
        pso_gdn_conv_upd_ = pso(kgen::GR_CONV_UPDATE);
        pso_gdn_rec_f16_ = pso(kgen::GR_REC_F16);
        pso_gdn_rec_ = pso(kgen::GR_REC_F32);
        pso_gdn_norm_f16_in_ = pso(kgen::GR_NORM_F16);
        pso_gdn_norm_f16_ = pso(kgen::GR_NORM_F32);
        if (need_gdn_wy_) {
            pso_gdn_wy_chunk_factor_ = pso(kgen::GR_WY_FACTOR);
            pso_gdn_wy_chunk_recurrence_ = pso(kgen::GR_WY_REC);
            if (mtp_loaded_ || dflash_loaded_) pso_gdn_tree_wy_commit_ = pso(kgen::GR_COMMIT);
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[kgen] recurrent layer (prefill, 1..8-row, commit): %zu kernels in %.0f ms\n", gen.kernels.size(), ms);
}

// Generated DFlash drafter kernels (bitwise-equal to dflash.metal under strict math). Kernels with one form replace the
// hand-written pipelines in place; split-K and weight-layout variants are picked here from the loaded drafter, and the
// two split factors of the fc reduce are chosen at their call site.
void Qwen38Model::init_gen_dflash() {
    if (!dflash_loaded_) return;
    const DFlashConfig& c = dflash_->config();
    kgen::DflashShapes s;
    s.H = static_cast<uint32_t>(c.hidden_size); s.I = static_cast<uint32_t>(c.intermediate_size);
    s.Hq = static_cast<uint32_t>(c.num_heads); s.Hkv = static_cast<uint32_t>(c.num_kv_heads); s.Dh = static_cast<uint32_t>(c.head_dim);
    s.gs = static_cast<uint32_t>(c.conv_group_size); s.window = static_cast<uint32_t>(c.sliding_window);
    s.n_targets = static_cast<uint32_t>(c.target_layer_ids.size()); s.R = static_cast<uint32_t>(c.selector_rank); s.top_k = df_sel_top_k_;
    std::string why;
    const kgen::Library gen = kgen::dflash_library(s, &why);
    if (gen.source.empty()) throw std::runtime_error("kgen: DFlash drafter shape not supported by the generator: " + why);
    auto aligned = [](const DFlashQ4Weight& w) { return (w.w.offset & 7u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u; };
    bool kp_a16 = true, qkv_a16 = true, kv_a16 = true, o_a16 = true;
    for (int l = 0; l < c.num_layers; ++l) {
        const DFlashLayerWeights& dl = dflash_->layer(l);
        kp_a16 = kp_a16 && aligned(dl.attn_kernel_proj) && aligned(dl.mlp_kernel_proj);
        kv_a16 = kv_a16 && aligned(dl.k_proj) && aligned(dl.v_proj);
        qkv_a16 = qkv_a16 && aligned(dl.q_proj) && aligned(dl.k_proj) && aligned(dl.v_proj);
        o_a16 = o_a16 && aligned(dl.o_proj);
    }
    const bool lmh_a16 = (lm_head_.w.offset & 7u) == 0u && (lm_head_.s.offset & 1u) == 0u && (lm_head_.b.offset & 1u) == 0u;
    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lib = kgen_compile(dev, gen.source, "drafter");
        for (int r = 0; r < kgen::DF_COUNT; ++r) pso_gen_df_[r] = kgen_pipeline(dev, lib, gen.kernels[r]);
        auto swap = [&](__strong id& slot, int role) { slot = pso_gen_df_[role]; };
        swap(pso_df_rmsnorm_f16_, kgen::DF_RMSNORM);
        swap(pso_df_rmsnorm_apply_f16_, kgen::DF_RMS_APPLY);
        swap(pso_df_conv_prep_f16_, kgen::DF_CONV_PREP);
        swap(pso_df_conv_fin_norm_f16_, kgen::DF_CONV_FIN_NORM);
        swap(pso_df_qkv_prep_, kgen::DF_QKV_PREP);
        swap(pso_df_kv_write_, kgen::DF_KV_WRITE);
        swap(pso_df_capture_hidden_, kgen::DF_CAPTURE);
        swap(pso_df_hidden_proj_f16_, kgen::DF_HIDDEN_PROJ);
        swap(pso_df_topk16_p2_, kgen::DF_TOPK_P2);
        swap(pso_df_sk_conv_fin_add_p1_, kgen::DF_SK_CONV_ADD);              // down_proj split factor, from I
        swap(pso_df_sk_reduce_conv_fin_norm_f16_, kgen::DF_SK_CONV_FIN_NORM);
        // Byte-wise (U) kernels read any layout and give the same values, so they cover mixed layouts.
        swap(pso_df_kp_conv_prep_, kp_a16 ? kgen::DF_KP_CONV_A16 : kgen::DF_KP_CONV_U);
        swap(pso_df_oproj_conv_fin_add_, o_a16 ? kgen::DF_OPROJ_A16 : kgen::DF_OPROJ_U);
        swap(pso_df_lmhead_q4_topk16_p1_, lmh_a16 ? kgen::DF_LMH_TOPK_A16 : kgen::DF_LMH_TOPK_U);
        pso_df_kv_fused_gen_ = pso_gen_df_[kv_a16 ? kgen::DF_KV_A16 : kgen::DF_KV_U];   // K+V only (context commit)
        pso_df_qkv_fused_ = pso_gen_df_[qkv_a16 ? kgen::DF_QKV_A16 : kgen::DF_QKV_U];      // Q+K+V (draft step)
        swap(pso_df_sk_reduce_sq_p1_, kgen::DF_SK_SQ_FC);          // the fc call site picks the 2-split form for 1 row
        swap(pso_df_sk_reduce_rmsnorm_f16_, kgen::DF_SK_RMSNORM_FC);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[kgen] drafter: %zu kernels in %.0f ms\n", gen.kernels.size(), ms);
}

void Qwen38Model::init_gen_attn_rest() {
    if (std::getenv("MOMETAL_HAND_ATTN_REST") != nullptr || kv_bits_ != 8) return;
    std::string why;
    const kgen::Library gen = kgen::attn_rest_library(static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
                                                      static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_), &why);
    if (gen.source.empty()) {
        std::fprintf(stderr, "[kgen] prefill attention: %s; using the hand-written kernels\n", why.c_str());
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lib = kgen_compile(dev, gen.source, "prefill attention");
        for (int r = 0; r < kgen::AR_COUNT; ++r) pso_gen_ar_[r] = kgen_pipeline(dev, lib, gen.kernels[r]);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[kgen] prefill and 2..7-row attention: %zu kernels in %.0f ms\n", gen.kernels.size(), ms);
}

void Qwen38Model::init_gen_attn() {
    // Generated attention for verify rounds and decode: fused q/k/v (8 rows), vocabulary head with maxima, argmax,
    // Q/KV prep (sequential and tree positions, paged KV8), the 24-query-row attention pass and the combine.
    if (std::getenv("MOMETAL_HAND_ATTN") != nullptr) return;
    if (num_heads_ <= 0 || (rotary_dim_ % 64) != 0) return;
    const kgen::AttnShapes a{static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
                             static_cast<uint32_t>(head_dim_), lm_head_.out_dim};
    const auto t0 = std::chrono::steady_clock::now();
    std::string why;
    const kgen::Library proj = kgen::attn_library(a, /*aligned=*/false, &why);
    const kgen::Library core = kgen::attn_core_library(a, 3, &why);
    if (proj.source.empty() || core.source.empty()) {
        std::fprintf(stderr, "[kgen] attention: %s; using the hand-written path\n", why.c_str());
        return;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> libs[2] = {kgen_compile(dev, proj.source, "attention projections"), kgen_compile(dev, core.source, "attention core")};
        for (int i = 0; i < 9; ++i) pso_gen_attn_[i] = kgen_pipeline(dev, libs[i < 3 ? 0 : 1], i < 3 ? proj.kernels[i] : core.kernels[i - 3]);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[kgen] attention: 9 kernels in %.0f ms\n", ms);
}

// The MLP block for 1..4 rows with the generated kernels. Returns false when the layer does not match them.
bool Qwen38Model::encode_gen_mlp_small(id enc_id, const LayerWeights& lw, uint32_t M, const TensorView& next_norm, size_t hid_off) {
    if (pso_gen_gemv_[0] == nil || M < 1u || M > 4u) return false;
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_), sk = gen_mlp_sk_;
    if (lw.gate_proj.out_dim != I || lw.gate_proj.in_dim != H || lw.down_proj.out_dim != H || lw.down_proj.in_dim != I) return false;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t tiles = H / 512u;
    if (gen_gemv_uses_[M]++ == 0) std::fprintf(stderr, "[gen-gemv] first use, M=%u\n", M);
    const auto& g = lw.gate_proj; const auto& u = lw.up_proj; const auto& dn = lw.down_proj;
    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[0]];
        bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, buf_normed_, buf_mlp_gate_});
        [enc dispatchThreadgroups:MTLSizeMake(I / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[1]];
        bind_buffers(enc, {dn.w, dn.s, dn.b, buf_mlp_gate_, buf_sk_part_});
        [enc dispatchThreadgroups:MTLSizeMake(H / 8u, 1, 2) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[2]];
        bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}, next_norm, buf_normed_});
        { const struct { uint32_t N; float eps; } nr{H, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        barrier();
        return true;
    }
    QmmParams qp{M, I, H, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[1 + M]];
    bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, buf_normed_, buf_mlp_gate_});
    if (M == 4u) [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(I / (M == 4u ? 8u : 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    if (M < 4u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[4 + M]];
        bind_buffers(enc, {dn.w, dn.s, dn.b, buf_mlp_gate_, buf_sk_part_});
        [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[12]];
        bind_buffers(enc, {dn.w, dn.s, dn.b, buf_mlp_gate_, buf_sk_part_});
        { QmmSkParams sp{M, H, I, 1u, sk}; [enc setBytes:&sp length:sizeof(sp) atIndex:6]; }
        [enc dispatchThreadgroups:MTLSizeMake(H / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[M < 4u ? 6 + M : 10]];
    bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}, buf_sk_part_sq_});
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gemv_[11]];
    bind_buffers(enc, {{buf_hidden_, hid_off}, next_norm, buf_sk_part_sq_, buf_normed_});
    { const struct { uint32_t N; float eps; } nr{H, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    return true;
}

void Qwen38Model::init_gen_proj() {
    // The fused a/b projection of the recurrent layer for 16-row blocks (prefill): one kernel over both matrices.
    if (std::getenv("MOMETAL_HAND_AB16") != nullptr || lin_num_v_heads_ <= 0 || (hidden_size_ % 64) != 0 || (lin_num_v_heads_ % 8) != 0) return;
    kgen::GemmNb g;
    g.name = "g_ab16_n" + std::to_string(lin_num_v_heads_) + "_k" + std::to_string(hidden_size_) + "_u";
    g.K = static_cast<uint32_t>(hidden_size_); g.NW = 1; g.TN = 1; g.NB = 2; g.epi = "store"; g.aligned = false; g.KS = 4;
    g.segs = {static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_num_v_heads_)}; g.red_sum = "direct"; g.pidx = 9;
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        pso_gen_ab16_ = kgen_pipeline(dev, kgen_compile(dev, kgen::prelude() + "\n\n" + kgen::gemm_q4_nb(g) + "\n", "a/b"), g.name);
    }
}


// The down projection with residual add for M > 8, with the engine's tile choice. Returns false when not covered.
bool Qwen38Model::encode_gen_down_big(id enc_id, const LayerWeights& lw, uint32_t M, size_t hid_off) {
    if (pso_gen_nb_[2] == nil || pso_gen_tiled_[1] == nil || M <= 8u) return false;
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_);
    if (lw.down_proj.out_dim != H || lw.down_proj.in_dim != I) return false;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto small = [&](uint32_t m, uint32_t row0) {
        const uint32_t nb = (m <= 8u) ? 1u : ((m <= 16u || (m >= 25u && m <= 32u)) ? 2u : 3u);
        QmmParams qp{m, H, I, 1u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_nb_[1 + nb]];
        bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, {buf_mlp_gate_, static_cast<size_t>(row0) * I * 2u},
                           {buf_hidden_, hid_off + static_cast<size_t>(row0) * H * 4u}});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H / (nb < 3u ? 32u : 16u), ceil_div(m, 8u * nb), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto tiled = [&](uint32_t m) {
        QmmParams qp{m, H, I, 1u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_tiled_[1]];
        bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, buf_mlp_gate_, {buf_hidden_, hid_off}});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H / 64u, ceil_div(m, 64u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    if (gen_nb_uses_++ == 0) std::fprintf(stderr, "[gen-nb] first use (down, M=%u)\n", M);
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {   // tiled rows, then the remainder; they write disjoint rows
        const uint32_t main_m = M & ~63u;
        tiled(main_m);
        small(M - main_m, main_m);
    } else if (M >= 49u) {
        tiled(M);
    } else {
        small(M, 0u);
    }
    return true;
}

void Qwen38Model::init_gen_d1() {
    // Generated 1-row decode step outside the MLP: projections, a/b (row-guarded), output projection with reduce + norm,
    // vocabulary head, recurrent prework/recurrence/gated norm, and the 8-query-row attention pass.
    if (std::getenv("MOMETAL_HAND_D1") != nullptr) return;
    if (num_lin_layers_ <= 0 || num_heads_ <= 0) return;
    const kgen::GdnShape d{static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                           static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_)};
    const kgen::AttnShapes a{static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
                             static_cast<uint32_t>(head_dim_), lm_head_.out_dim};
    // Stores for N = qkv/conv channels, value heads x value dim, q projection (with its gate) and k/v projections.
    const std::string H = std::to_string(d.hidden), Z = std::to_string(d.Hv * d.Dv);
    const std::string names[13] = {"g_d1_store_n" + std::to_string(d.C()), "g_d1_store_n" + Z,
                                   "g_d1_store_n" + std::to_string(2u * a.Hq * a.D), "g_d1_store_n" + std::to_string(a.Hkv * a.D), "g_d1_ab",
                                   "g_d1_part_n" + H + "_k" + Z + "_sk2", "g_d1_reduce_norm_n" + H + "_sk2", "g_d1_lmhead_max", "g_d1_argmax2",
                                   "g_d1_prework", "g_d1_recurrence", "g_d1_gnorm", "g_d1_attn_bq8"};
    const auto t0 = std::chrono::steady_clock::now();
    std::string why;
    auto build_d1 = [&](const kgen::GdnShape& g, const kgen::AttnShapes& at, std::string* why_not) -> kgen::Library {
        const uint32_t H0 = g.hidden;
        const char* bad = nullptr;
        if (H0 == 0 || g.Hk == 0 || g.Hv == 0 || at.Hq == 0 || at.Hkv == 0 || at.vocab == 0) bad = "zero shape";
        else if (at.hidden != H0) bad = "recurrent and attention layers have different hidden sizes";
        else if (g.Dk != 128 || g.Dv != 128) bad = "recurrent heads need Dk == Dv == 128";
        else if (g.Hv % g.Hk != 0) bad = "value heads must be a multiple of key heads";
        else if (g.Hv % 8 != 0) bad = "value heads must be a multiple of 8 (a/b projection)";
        else if (at.D != 256) bad = "attention needs head_dim 256";
        else if (at.Hq % at.Hkv != 0) bad = "query heads must be a multiple of KV heads";
        else if (H0 % 64 != 0) bad = "hidden size must be a multiple of 64";
        else if (H0 > 8192) bad = "hidden size above 8192 (one-row reduce)";
        else if (at.vocab % 8 != 0) bad = "vocabulary size must be a multiple of 8";
        if (bad != nullptr) { if (why_not) *why_not = bad; return {}; }
        const uint32_t Z0 = g.Hv * g.Dv;
        std::string att = kgen::attn_structs();
        if (size_t pos = att.find("struct TreeParams {"); pos != std::string::npos)
            att.replace(pos, std::strlen("struct TreeParams {"), "struct TreeParams_att {");
        kgen::Library out;
        std::vector<std::string> parts = {kgen::prelude(), kgen::gemv_helpers(), kgen::gdn_structs(), att};
        std::unordered_set<std::string> seen;
        auto add = [&](const std::string& nm, std::string code) {
            if (!seen.insert(nm).second) return;
            parts.push_back(std::move(code));
            out.kernels.push_back(nm);
        };
        for (uint32_t N : {g.C(), Z0, 2u * at.Hq * at.D, at.Hkv * at.D}) {
            const std::string nm = "g_d1_store_n" + std::to_string(N);
            add(nm, kgen::gemv1(nm, N, H0, 1, 1, "store"));
        }
        kgen::GemmQ4 ab;
        ab.name = "g_d1_ab"; ab.M = 8; ab.K = H0; ab.NW = 1; ab.TN = 1; ab.KS = 4; ab.SK = 1; ab.epi = "store"; ab.aligned = false;
        ab.segs = {g.Hv, g.Hv}; ab.red_sum = "direct"; ab.row_guard = 9;
        add(ab.name, kgen::gemm_q4(ab));
        const std::string pn = "g_d1_part_n" + std::to_string(H0) + "_k" + std::to_string(Z0) + "_sk2";
        add(pn, kgen::gemv1(pn, H0, Z0, 1, 2, "partial"));
        const std::string rn = "g_d1_reduce_norm_n" + std::to_string(H0) + "_sk2";
        add(rn, kgen::reduce1_norm(rn, H0, 2, 1024));
        add("g_d1_lmhead_max", kgen::gemv1("g_d1_lmhead_max", at.vocab, H0, 1, 1, "argmax"));
        add("g_d1_argmax2", kgen::argmax2("g_d1_argmax2"));
        add("g_d1_prework", kgen::prework_linear("g_d1_prework", g));
        add("g_d1_recurrence", kgen::recurrence_seq("g_d1_recurrence", g));
        add("g_d1_gnorm", kgen::gated_norm("g_d1_gnorm", g));
        add("g_d1_attn_bq8", kgen::attn_bq("g_d1_attn_bq8", at.D, at.Hq / at.Hkv, 1));
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i > 0) out.source += "\n\n";
            out.source += parts[i];
        }
        out.source += "\n";
        return out;
    };
    const kgen::Library gen = build_d1(d, a, &why);
    if (gen.source.empty()) {
        std::fprintf(stderr, "[kgen] 1-row decode: %s; using the hand-written path\n", why.c_str());
        return;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lib = kgen_compile(dev, gen.source, "1-row decode");
        for (int i = 0; i < 13; ++i) pso_gen_d1_[i] = kgen_pipeline(dev, lib, names[i]);
        if (clamp_tg_width(pso_gen_d1_[6], 1024u) != 1024u) {
            std::fprintf(stderr, "[kgen] 1-row decode: one-row reduce width differs; using the hand-written path\n");
            for (auto& x : pso_gen_d1_) x = nil;
            return;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[kgen] 1-row decode: 13 kernels in %.0f ms\n", ms);
}

// One-row output projection (K = value heads x value dim) with split-K, then reduce + residual + the next RMSNorm.
void Qwen38Model::encode_gen_d1_outproj(id enc_id, const Q4Weight& w, id x_buf, const TensorView& norm) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[5]];
    bind_buffers(enc, {w.w, w.s, w.b, x_buf, buf_sk_part_});
    [enc dispatchThreadgroups:MTLSizeMake(w.out_dim / 8u, 1, 2) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const struct { uint32_t N; float eps; } nr{w.out_dim, rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[6]];
    bind_buffers(enc, {buf_sk_part_, buf_hidden_, norm, buf_normed_});
    [enc setBytes:&nr length:sizeof(nr) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::encode_gen_mlp(id enc_id, const LayerWeights& lw, uint32_t M, const TensorView& next_norm, size_t hid_off) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_);
    const uint32_t tiles = H / 512u;
    const int sw_i = q4_pair_aligned16(lw.gate_proj, lw.up_proj) ? 0 : 4;
    const int dn_i = q4_is_aligned16(lw.down_proj) ? 1 : 5;
    if (gen_mlp_uses_++ == 0) std::fprintf(stderr, "[gen-mlp] first use, M=%u, gate/up %s, down %s\n", M,
                                           sw_i == 0 ? "aligned" : "unaligned", dn_i == 1 ? "aligned" : "unaligned");
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[sw_i]];
    bind_buffers(enc, {lw.gate_proj.w, lw.gate_proj.s, lw.gate_proj.b, lw.up_proj.w, lw.up_proj.s, lw.up_proj.b,
                       buf_normed_, buf_mlp_gate_});
    { QmmParams qp{M, I, H, 0u}; [enc setBytes:&qp length:sizeof(qp) atIndex:8]; }
    [enc dispatchThreadgroups:MTLSizeMake(I / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[dn_i]];
    bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, buf_mlp_gate_, buf_sk_part_});
    { QmmSkParams sp{M, H, I, 1u, gen_mlp_sk_}; [enc setBytes:&sp length:sizeof(sp) atIndex:6]; }
    [enc dispatchThreadgroups:MTLSizeMake(H / 32u, 1, gen_mlp_sk_) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[2]];
    bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}, buf_sk_part_sq_});
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_mlp_[3]];
    bind_buffers(enc, {{buf_hidden_, hid_off}, next_norm, buf_sk_part_sq_, buf_normed_});
    { const struct { uint32_t N; float eps; } nr{H, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
    [enc dispatchThreadgroups:MTLSizeMake(tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier();
}

void Qwen38Model::encode_mlp_q4(id enc_id, const LayerWeights& lw, uint32_t M,
                                const TensorView* next_norm, id dual_out_f32, size_t hid_off) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // MLP that reads the ANE's 4-bit weights in model.hwx directly, so the GPU keeps no second copy of them.
    if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
        const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
        const uint32_t tgx_gu_m1 = ceil_div(sl.intermediate_size / 8u, 4u);
        const uint32_t tgx_gu_m8 = sl.intermediate_size / 16u;
        const uint32_t tgx_dn_sk = 16u * ceil_div(sl.hidden_size / 128u, 4u);
        const uint32_t n_q_down  = 2u * sl.n_subblocks;
        const uint32_t sk_down   = (M == 1u) ? n_q_down : std::min<uint32_t>(n_q_down, 4u);

        if (M == 1u) {
            AneShareParams ap = make_ane_share_params(sl, 1u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_m1_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_m1_sk_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (next_norm != nullptr) {
                encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, *next_norm, dual_out_f32, buf_normed_,
                                         1u, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), sk_down);
                return;
            } else {
                QmmSkParams sp{1u, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        if (M <= 8u) {
            AneShareParams ap = make_ane_share_params(sl, M);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_bf16_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_sk4_bf16_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (next_norm != nullptr) {
                encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, *next_norm, dual_out_f32, buf_normed_,
                                         M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), sk_down);
                return;
            } else {
                QmmSkParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_sk_part_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        // M = 9..48: 16-row or 24-row tiles, chosen by the cost estimate in use_m16. M = 49..160 uses the
        // 32-row tiles below.
        if (M <= 48u && pso_ane_hf4_swiglu_m16_bf16_ != nil && pso_ane_hf4_down_m16_sk4_bf16_ != nil &&
            static_cast<size_t>(sk_down) * M * hidden_size_ * sizeof(float) <= [(id<MTLBuffer>)buf_mlp_up_ length]) {
            AneShareParams ap = make_ane_share_params(sl, M);
            const bool use_m16 = (ceil_div(M, 16u) * 403u < ceil_div(M, 24u) * 595u);
            const uint32_t bm  = use_m16 ? 16u : 24u;
            const uint32_t m_tiles = ceil_div(M, bm);
            id pso_gu = use_m16 ? pso_ane_hf4_swiglu_m16_bf16_   : pso_ane_hf4_swiglu_m24_bf16_;
            id pso_dn = use_m16 ? pso_ane_hf4_down_m16_sk4_bf16_ : pso_ane_hf4_down_m24_sk4_bf16_;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, m_tiles, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkNormParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down, rms_eps_};
            if (next_norm != nullptr) {
                if (dual_out_f32 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_dual_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_dual_norm_f16_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u), 1, 1)];
                }
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        // M <= 160: 32-row tiled SwiGLU, then split-K down_proj. The input is buf_normed_, already written in
        // FP16 by the preceding RMSNorm.
        if (M <= 160u && pso_ane_hf4_swiglu_tiled32_ != nil && pso_ane_hf4_down_tiled32_sk_ != nil) {
            AneShareParams ap = make_ane_share_params(sl, M);
            const uint32_t m_tiles  = ceil_div(M, 32u);
            const uint32_t tgx_gu32 = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 4u);
            const uint32_t tgx_dn32 = 16u * ceil_div(sl.hidden_size / 128u, 4u);
            const uint32_t n_q      = 2u * sl.n_subblocks;
            const uint32_t want_sk  = (M <= 64u) ? 4u : 2u;
            const size_t part_cap   = [(id<MTLBuffer>)buf_mlp_up_ length];
            uint32_t sk = 1u;
            for (uint32_t cand : {want_sk, 2u, 1u}) {
                if (cand <= n_q && (n_q % cand == 0u) &&
                    static_cast<size_t>(cand) * M * hidden_size_ * sizeof(float) <= part_cap) {
                    sk = cand;
                    break;
                }
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_tiled32_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu32, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_tiled32_sk_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn32, m_tiles, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkNormParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk, rms_eps_};
            if (next_norm != nullptr) {
                if (dual_out_f32 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_dual_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_dual_norm_f16_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_norm_f16_];
                    bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}, {next_norm->buffer, next_norm->offset},
                                       buf_normed_});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u), 1, 1)];
                }
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                bind_buffers(enc, {buf_mlp_up_, {buf_hidden_, hid_off}});
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }
        // M > 160: 64-row tiled kernels over model.hwx.
        AneShareParams ap = make_ane_share_params(sl, M);
        const uint32_t m_tiles = ceil_div(M, 64u);
        const uint32_t tgx_tiled_gu = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 8u);
        const uint32_t tgx_tiled_dn = 16u * ceil_div(sl.hidden_size / 128u, 8u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_gateup_];
        bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_, buf_mlp_up_});
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_gu, m_tiles, 2u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        // SwiGLU writes FP16 into buf_normed_, which is free here and does not overlap the FP32 buf_mlp_gate_.
        uint32_t n_elem = M * static_cast<uint32_t>(intermediate_size_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_f16_];
        bind_buffers(enc, {buf_mlp_gate_, buf_mlp_up_, buf_normed_});
        [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_down_];
        bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, {buf_hidden_, hid_off}});
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_dn, m_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
        return;
    }

    if (M <= 4u && next_norm != nullptr && dual_out_f32 == nil && encode_gen_mlp_small(enc, lw, M, *next_norm, hid_off)) return;
    if (M == 1u) {
        // M = 1: QMV SwiGLU, then down_proj, fused with the split-K reduce and the next RMSNorm when it qualifies.
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, 1u);
        barrier();
        if (next_norm != nullptr && lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim >= 6144u) {
            if (dual_out_f32 != nil) {
                encode_qmm_q4_f16x_and_dual_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u,
                                                 *next_norm, dual_out_f32, buf_normed_);
            } else {
                encode_qmm_q4_f16x_and_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u, *next_norm, buf_normed_);
            }
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u, true);
            barrier();
        }
        return;
    } else if (M <= 8u) {
        if (pso_gen_mlp_[0] != nil && M >= 5u && next_norm != nullptr && dual_out_f32 == nil && (hidden_size_ % 512) == 0 &&
            lw.gate_proj.out_dim == static_cast<uint32_t>(intermediate_size_) && lw.gate_proj.in_dim == static_cast<uint32_t>(hidden_size_) &&
            lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim == static_cast<uint32_t>(intermediate_size_)) {
            encode_gen_mlp(enc, lw, M, *next_norm, hid_off);
            return;
        }
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, M);
        barrier();
        if (next_norm != nullptr && lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim >= 6144u) {
            if (dual_out_f32 != nil) {
                encode_qmm_q4_f16x_and_dual_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M,
                                                 *next_norm, dual_out_f32, buf_normed_);
            } else {
                encode_qmm_q4_f16x_and_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, *next_norm, buf_normed_);
            }
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, true);
            barrier();
        }
        return;
    } else {
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, M);
        const uint32_t gH = static_cast<uint32_t>(hidden_size_), gI = static_cast<uint32_t>(intermediate_size_);
        const bool gen_tiled_shape = (pso_gen_tiled_[1] != nil) && lw.gate_proj.out_dim == gI && lw.gate_proj.in_dim == gH &&
                                     lw.down_proj.out_dim == gH && lw.down_proj.in_dim == gI;
        barrier();

        // The generated down kernel replaces the engine's plain 64-row tiled kernel; chunks it splits into a tiled
        // part and a small remainder (M > 64 with 1..48 extra rows) stay hand-written.
        if (gen_tiled_shape && encode_gen_down_big(enc, lw, M, hid_off)) {
        } else if (gen_tiled_shape && M >= 49u && !(M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u)) {
            if (gen_tiled_uses_[1]++ == 0) std::fprintf(stderr, "[gen-tiled] first use (down, M=%u)\n", M);
            QmmParams dp{M, gH, gI, 1u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_tiled_[1]];
            bind_buffers(enc, {lw.down_proj.w, lw.down_proj.s, lw.down_proj.b, buf_mlp_gate_, {buf_hidden_, hid_off}});
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(gH / 64u, ceil_div(M, 64u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, true);
        }
        barrier();
        return;
    }
}

void Qwen38Model::encode_unified_attn(
    id enc_id, id q_buf, id k_cache, id v_cache, id k_sb, id v_sb,
    id z_gate, id out_buf, uint32_t Q_batch, int start_pos, uint32_t kv_len,
    bool is_mtp, bool is_tree, bool use_tree_buf,
    bool use_quest, uint32_t quest_budget_pages,
    uint32_t win_sink, uint32_t win_size, bool out_f16,
    int paged_layer_idx
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool is_paged = (paged_layer_idx >= 0);
    const uint32_t Hq  = static_cast<uint32_t>(num_heads_);
    const uint32_t Hkv = static_cast<uint32_t>(num_kv_heads_);
    const uint32_t D   = static_cast<uint32_t>(head_dim_);
    const uint32_t gqa = Hq / std::max(1u, Hkv);
    const uint32_t q_rows = Q_batch * gqa;
    // Register-direct paged attention (D = 256, threadgroup 128). It takes every target decode and verify
    // batch of up to 8 rows with q_rows <= 48 and no window.
    const bool use_reg4d  = (!is_mtp && is_paged && D == 256u && win_size == 0u &&
                             Q_batch <= 8u && q_rows <= 48u && pso_unified_attn_p1_reg4d_[0] != nil);
    id pso_reg4d = nil;
    uint32_t bq_reg4d = 24u;
    if (use_reg4d) {
        if (q_rows <= 8u)       { pso_reg4d = pso_unified_attn_p1_reg4d_[0]; bq_reg4d = 8u;  }
        else if (q_rows <= 16u) { pso_reg4d = pso_unified_attn_p1_reg4d_[1]; bq_reg4d = 16u; }
        else if (q_rows <= 24u) { pso_reg4d = pso_unified_attn_p1_reg4d_[2]; bq_reg4d = 24u; }
        else if (q_rows <= 32u) { pso_reg4d = pso_unified_attn_p1_reg4d_[1]; bq_reg4d = 16u; } // two tiles of 16
        else                    { pso_reg4d = pso_unified_attn_p1_reg4d_[2]; bq_reg4d = 24u; } // two tiles of 24
    }
    id pso_p1_bq48   = is_mtp ? pso_mtp_unified_attn_p1_2d_bq48_ : pso_unified_attn_p1_2d_bq48_;
    id pso_p1_2d     = is_mtp ? pso_mtp_unified_attn_p1_2d_      : pso_unified_attn_p1_2d_;
    id pso_p1_m1_reg = is_mtp ? pso_mtp_unified_attn_p1_m1_reg_  : pso_unified_attn_p1_m1_reg_;
    const bool use_bq48   = (!use_reg4d && D == 256u && q_rows > 24u && pso_p1_bq48 != nil &&
                             [(id<MTLComputePipelineState>)pso_p1_bq48 maxTotalThreadsPerThreadgroup] >= 384u);
    const bool use_m1_reg = (!use_reg4d && !use_bq48 && D == 256u && Q_batch == 1u && pso_p1_m1_reg != nil);
    const bool use_2d     = (!use_reg4d && !use_bq48 && !use_m1_reg && D == 256u && q_rows > 8u && pso_p1_2d != nil);
    const uint32_t BQ     = use_reg4d ? bq_reg4d : (use_bq48 ? 48u : (use_m1_reg ? 8u : ((D == 256u) ? 24u : 16u)));
    const uint32_t tg_p1  = use_reg4d ? 128u : (use_bq48 ? 384u : (use_2d ? 192u : 128u));
    const uint32_t qm     = kv_bits_to_quant_mode(is_mtp ? mtp_kv_bits_ : kv_bits_);

    uint32_t eff_kv_for_split = use_quest
        ? std::min(kv_len, quest_budget_pages * QUEST_PAGE_SIZE)
        : ((win_size > 0u) ? std::min(kv_len, win_sink + win_size + Q_batch) : kv_len);
    const uint32_t splits = choose_split_kv(
        eff_kv_for_split, Q_batch, Hq, Hkv, D, qm,
        static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
        ctx_.estimated_bandwidth_gbs(),
        static_cast<uint32_t>(max_split_slots_),
        BQ);

    uint32_t dag_local[16 * 8] = {};
    uint32_t min_qp = static_cast<uint32_t>(start_pos);
    uint32_t max_qp = (kv_len > 0u) ? (kv_len - 1u) : 0u;
    if (is_tree) {
        if (use_tree_buf) {
            min_qp = cur_tree_.mask_base_pos;
            max_qp = (kv_len > 0u) ? (kv_len - 1u) : 0u;
        } else {
            fill_dag_masks_from_tree(cur_tree_, dag_local, min_qp, max_qp);
        }
    } else {
        min_qp = static_cast<uint32_t>(start_pos);
        max_qp = static_cast<uint32_t>(start_pos) + Q_batch - 1u;
    }

    uint32_t flags = 0u;
    if (z_gate != nil) flags |= UATTN_FLAG_HAS_GATE;
    if (out_f16)       flags |= UATTN_FLAG_OUT_F16;
    if (use_quest)     flags |= UATTN_FLAG_PAGE_COUNTS;

    UnifiedAttnParams up{};
    up.Q_batch           = Q_batch;
    up.kv_len            = kv_len;
    up.q_start_pos       = static_cast<uint32_t>(start_pos);
    up.num_splits        = splits;
    up.scale_log2        = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;
    up.window_size       = win_size;
    up.sink_tokens       = win_sink;
    up.ring_capacity     = 0u;
    up.mask_mode         = is_tree ? 1u : 0u;
    up.mask_base_pos     = is_tree ? cur_tree_.mask_base_pos : static_cast<uint32_t>(start_pos);
    up.min_q_pos         = min_qp;
    up.max_q_pos         = max_qp;
    up.use_page_table    = is_paged ? (use_quest ? 3u : 2u) : (use_quest ? 1u : 0u);
    up.num_active_pages  = use_quest ? quest_budget_pages : 0u;
    up.page_table_stride = use_quest ? QUEST_MAX_ACTIVE_PAGES : 0u;
    up.num_q_heads       = Hq;
    up.num_kv_heads      = Hkv;
    up.head_dim          = D;
    up.flags             = flags;
    up.pad0              = 0u;

    id pso_p1 = use_reg4d ? pso_reg4d
              : (use_bq48 ? pso_p1_bq48
                          : (use_m1_reg ? pso_p1_m1_reg
                                        : (use_2d ? pso_p1_2d : (is_mtp ? pso_mtp_unified_attn_p1_ : pso_unified_attn_p1_))));
    id pso_p2 = is_mtp ? pso_mtp_unified_attn_p2_ : pso_unified_attn_p2_;
    // Generated passes for the default configuration (paged KV8, gate, half output, no Quest, no window).
    const bool ar_ok = !is_mtp && is_paged && !use_quest && win_size == 0u && out_f16 && z_gate != nil;
    int ar_role = -1;
    if (ar_ok && use_bq48) ar_role = kgen::AR_BQ48;
    if (ar_ok && use_reg4d && bq_reg4d == 16u) ar_role = kgen::AR_BQ16;
    if (ar_ok && use_reg4d && bq_reg4d == 24u) ar_role = kgen::AR_BQ24;
    if (ar_role >= 0 && pso_gen_ar_[ar_role] != nil) {
        pso_p1 = pso_gen_ar_[ar_role];
        if (gen_ar_uses_[ar_role]++ == 0) std::fprintf(stderr, "[kgen] first use of %s (M=%u, %s)\n",
            kgen::attn_rest_name(ar_role, num_heads_, num_kv_heads_, head_dim_).c_str(), Q_batch, is_tree ? "tree" : "causal");
    }
    if (gen_fa_active_ && use_reg4d && bq_reg4d == 8u && pso_gen_d1_[12] != nil && !use_quest && win_size == 0u && splits <= 128u && out_f16 && z_gate != nil) {
        pso_p1 = pso_gen_d1_[12];
        pso_p2 = pso_gen_attn_[8];
    }
    if (gen_fa_active_ && use_reg4d && bq_reg4d == 24u && !use_quest && win_size == 0u && splits <= 128u && out_f16 && z_gate != nil) {
        pso_p1 = pso_gen_attn_[7];
        pso_p2 = pso_gen_attn_[8];
        if (gen_attn_uses_++ == 0) std::fprintf(stderr, "[gen-attn] first use (attention, %s, %u splits)\n", is_tree ? "tree" : "causal", splits);
    }

    if (is_paged) {
        use_kv_slab_resources(enc, paged_layer_idx, /*write=*/false);
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_p1];
    [enc setBuffer:(id<MTLBuffer>)q_buf offset:0 atIndex:0];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_, buf_dummy_, buf_dummy_}, 1);
    } else {
        bind_buffers(enc, {k_cache, v_cache}, 1);
        [enc setBuffer:(id<MTLBuffer>)(k_sb ? k_sb : buf_dummy_) offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)(v_sb ? v_sb : buf_dummy_) offset:0 atIndex:4];
    }
    [enc setBuffer:(id<MTLBuffer>)(z_gate ? z_gate : buf_dummy_) offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? out_buf : buf_split_o_) offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
    [enc setBytes:&up length:sizeof(up) atIndex:8];
    if (is_tree) {
        if (use_tree_buf) {
            [enc setBuffer:(id<MTLBuffer>)buf_dag_masks_ offset:0 atIndex:9];
        } else {
            [enc setBytes:dag_local length:std::min<uint32_t>(Q_batch, 16u) * 8u * sizeof(uint32_t) atIndex:9];
        }
    } else {
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:9];
    }
    [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_quest_pages_ : buf_dummy_) offset:0 atIndex:10];
    [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_quest_counts_ : buf_dummy_) offset:0 atIndex:11];
    bind_buffers(enc, {buf_dummy_, buf_dummy_}, 12);

    const uint32_t n_qtiles = ceil_div(Q_batch * gqa, BQ);
    [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, splits)
        threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];

    if (splits > 1u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_p2];
        bind_buffers(enc, {buf_split_o_, buf_split_m_});
        [enc setBuffer:(id<MTLBuffer>)(z_gate ? z_gate : buf_dummy_) offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:3];
        [enc setBytes:&up length:sizeof(up) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, Q_batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void Qwen38Model::encode_layer_attn_only(
    id enc_id, int layer_idx, id hid_buf, uint32_t M, int start_pos, bool record_gdn, bool skip_input_norm
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const LayerWeights& lw = layers_[layer_idx];
    const LayerState& st = states_[layer_idx];
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // Input RMSNorm from hid_buf into buf_normed_ (FP16), unless qwen_ane_add_and_rmsnorm_f16 already applied it.
    if (!skip_input_norm) {
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {hid_buf, lw.input_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    if (!lw.is_linear) {
        qmm(lw.q_proj, buf_normed_, 0, buf_qkv_, 0, false);
        qmm(lw.k_proj, buf_normed_, 0, buf_k_,   0, false);
        qmm(lw.v_proj, buf_normed_, 0, buf_v_,   0, false);
        barrier();

        uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
        FullAttnParams fp{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };

        const uint32_t M_pad = (M + 63u) & ~63u;
        const bool use_hier = (M >= HIER_MIN_M) &&
                              (M <= 1024u) &&
                              (head_dim_ == 256) && (start_pos >= 1024) && (num_heads_ % num_kv_heads_ == 0) &&
                              (static_cast<size_t>(M_pad) * num_heads_ * head_dim_ * 2u <= [(id<MTLBuffer>)buf_qkv_conv_ length]) &&
                              (static_cast<size_t>(M) * num_heads_ * head_dim_ * 4u <= [(id<MTLBuffer>)buf_split_o_ length]);
        use_kv_slab_resources(enc, layer_idx, /*write=*/true);
        const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : 0u;
        encode_fa_q_prep(enc, lw.q_norm, fp, use_hier, pos_mode);
        encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil, pos_mode);
        barrier();

        if (use_hier) {
            encode_fa_prefill_hier(enc, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil);
        } else {
            encode_unified_attn(enc, buf_q_, nil, nil, nil, nil,
                                buf_z_, buf_attn_out_, M, start_pos, kv_len,
                                /*is_mtp=*/false, /*is_tree=*/false, /*use_tree_buf=*/false,
                                /*use_quest=*/false, 0u, 0u, 0u, /*out_f16=*/true, /*paged_layer_idx=*/layer_idx);
        }
        barrier();

        qmm(lw.o_proj, buf_attn_out_, 0, hid_buf, 0, true);
        barrier();
        return;
    }

    // Linear attention (GatedDeltaNet). This path runs during prefill only, so record_gdn is ignored.
    (void)record_gdn;
    id qkv_dst = buf_qkv_;
    id a_dst   = buf_a_;
    id b_dst   = buf_b_;

    qmm(lw.in_proj_qkv, buf_normed_, 0, qkv_dst, 0, false);
    qmm(lw.in_proj_z,   buf_normed_, 0, buf_z_,  0, false);
    if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_in_proj_ab16_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        qmm(lw.in_proj_b,   buf_normed_, 0, b_dst,   0, false);
        qmm(lw.in_proj_a,   buf_normed_, 0, a_dst,   0, false);
    }
    barrier();

    const size_t val_f16_bytes = static_cast<size_t>(M) * lin_num_v_heads_ * lin_head_v_dim_ * sizeof(uint16_t);
    const size_t y_f16_off     = (val_f16_bytes + 255ull) & ~255ull;
    const bool use_gdn_f16     = (M > 8u) &&
                                 (lin_head_k_dim_ == 128 && lin_head_v_dim_ == 128) &&
                                 (y_f16_off + val_f16_bytes <= [(id<MTLBuffer>)buf_qkv_conv_ length]);

    {
        id cs_out = st.conv_state;
        GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                         static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        if (M <= 8u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_fused_];
            bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, cs_out, buf_qkv_conv_, buf_q_, buf_k_, a_dst, b_dst,
                               lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            // Prefill prework (qwen_gdn_prework_unified): conv1d with SiLU, Q/K RMSNorm and gates, FP16 or FP32.
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_gdn_f16 ? pso_gdn_conv_qknorm_gates_pf_f16_ : pso_gdn_conv_qknorm_gates_pf_)];
            bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state});
            bind_buffers(enc, {buf_qkv_conv_, buf_q_, buf_k_, a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_,
                               buf_beta_}, 4);
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, ceil_div(M, 8u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            GdnConvParams cp{M, static_cast<uint32_t>(lin_conv_dim_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_conv_upd_];
            bind_buffers(enc, {qkv_dst, cs_out});
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(lin_conv_dim_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!use_gdn_f16) {
                // The FP32 recurrence writes buf_attn_out_, which aliases buf_qkv_ at heap offset 0.
                barrier();
            }
        }
    }

    {
        const bool use_wy_prefill = use_gdn_f16 && (M >= 128u) &&
                                    (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) &&
                                    (pso_gdn_wy_chunk_factor_ != nil && pso_gdn_wy_chunk_recurrence_ != nil);
        if (use_wy_prefill) {
            const uint32_t num_chunks = ceil_div(M, 64u);
            ensure_gdn_wy_scratch(num_chunks);
            const uint32_t sr_salt = (++gdn_sr_step_) * 0x9E3779B9u ^ (static_cast<uint32_t>(layer_idx) * 0x85EBCA6Bu);
            const GdnWyParams wp{
                M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                num_chunks, sr_salt, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_factor_];
            bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, {buf_gdn_wy_scratch_, gdn_wy_off_W_},
                               {buf_gdn_wy_scratch_, gdn_wy_off_Utilde_}, {buf_gdn_wy_scratch_, gdn_wy_off_M_},
                               {buf_gdn_wy_scratch_, gdn_wy_off_decay_}});
            [enc setBytes:&wp length:sizeof(wp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(lin_num_v_heads_), num_chunks, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_recurrence_];
            bind_buffers(enc, {buf_q_, buf_k_, {buf_gdn_wy_scratch_, gdn_wy_off_W_},
                               {buf_gdn_wy_scratch_, gdn_wy_off_Utilde_}, {buf_gdn_wy_scratch_, gdn_wy_off_M_},
                               {buf_gdn_wy_scratch_, gdn_wy_off_decay_}, st.ssm_state, {buf_qkv_conv_, y_f16_off},
                               st.ssm_state});
            [enc setBytes:&wp length:sizeof(wp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                  static_cast<uint32_t>(lin_num_v_heads_), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            id ss_out = st.ssm_state;
            GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                            static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                            static_cast<uint32_t>(lin_conv_dim_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_gdn_f16 ? pso_gdn_rec_f16_ : pso_gdn_rec_)];
            bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, st.ssm_state});
            if (use_gdn_f16) [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:6];
            else             [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
            [enc setBytes:&rp length:sizeof(rp) atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)ss_out offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();
        }
    }

    {
        GdnNormParams np{M, static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_head_v_dim_), rms_eps_};
        if (use_gdn_f16) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_in_];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:0];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
        }
        bind_buffers(enc, {buf_z_, lw.gdn_norm, buf_gdn_normed_}, 1);
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(lin_num_v_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    }

    qmm(lw.out_proj, buf_gdn_normed_, 0, hid_buf, 0, true);
    barrier();
}

void Qwen38Model::encode_final_norm_and_mtp(
    id enc_id, id hid_buf, id tok_buf, size_t tok_off, uint32_t M, int start_pos,
    bool compute_logits, bool compute_argmax
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    if (mtp_loaded_) {
        size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(float);
        size_t dst_off = (start_pos > 0) ? row_bytes : 0;
        if (start_pos > 0) {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {buf_mtp_last_hid_, buf_mtp_in_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
            bind_buffers(enc, {hid_buf, final_norm_, {buf_mtp_in_hid_, dst_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        size_t last_hid_off = dst_off + static_cast<size_t>(M - 1u) * row_bytes;
        {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {{buf_mtp_in_hid_, last_hid_off}, buf_mtp_last_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (compute_logits) {
            // At the end of prefill the lm_head runs on the last row only.
            size_t last_off = static_cast<size_t>(M - 1u) * row_bytes;
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{hid_buf, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (compute_argmax) {
                QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
                uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
                bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
            }
            barrier();
        }
        uint32_t mtp_total = (start_pos == 0) ? (M > 1u ? M - 1u : 0u) : M;
        size_t mtp_tok_base = tok_off + ((start_pos == 0) ? sizeof(int) : 0);
        int mtp_pos_base = (start_pos == 0) ? 0 : (start_pos - 1);
        const size_t base_mrope_off = cur_mrope_off_;
        uint32_t done = 0;
        while (done < mtp_total) {
            uint32_t sub = std::min<uint32_t>(static_cast<uint32_t>(chunk_size_), mtp_total - done);
            if (cur_mrope_buf_ != nil) {
                cur_mrope_off_ = base_mrope_off + static_cast<size_t>(done) * 3u * sizeof(int);
            }
            encode_mtp_kv_prime(enc, tok_buf, mtp_tok_base + static_cast<size_t>(done) * sizeof(int),
                                buf_mtp_in_hid_, static_cast<size_t>(done) * row_bytes,
                                static_cast<int>(sub), mtp_pos_base + static_cast<int>(done));
            barrier();
            done += sub;
        }
        cur_mrope_off_ = base_mrope_off;
        return;
    }

    if (compute_logits) {
        size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        {
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{hid_buf, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (compute_argmax) {
            QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
            uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
            bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
        }
    }
}

void Qwen38Model::encode_ane_tail_mlp(id enc_id, const LayerWeights& lw, id hid_buf, size_t tail_hid_off, uint32_t gm) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
    NormParams np{gm, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {{hid_buf, tail_hid_off}, pan, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
        const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
        const uint32_t tgx_gu_m1 = ceil_div(sl.intermediate_size / 8u, 4u);
        const uint32_t tgx_gu_m8 = sl.intermediate_size / 16u;
        const uint32_t tgx_dn_sk = 16u * ceil_div(sl.hidden_size / 128u, 4u);
        const uint32_t n_q_down  = 2u * sl.n_subblocks;
        const uint32_t sk_down   = (gm == 1u) ? n_q_down : std::min<uint32_t>(n_q_down, 4u);
        if (gm <= 8u) {
            // Tails of 1..8 rows use the micro-batch kernels; 9..48 use the m16/m24 kernels, 49..160 the 32-row tiles.
            AneShareParams ap = make_ane_share_params(sl, gm);
            if (gm == 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_m1_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_m1_sk_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_bf16_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_sk4_bf16_];
                bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_sk_part_});
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            }
            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            bind_buffers(enc, {buf_sk_part_, {hid_buf, tail_hid_off}});
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (gm <= 48u &&
                   pso_ane_hf4_swiglu_m16_bf16_ != nil && pso_ane_hf4_down_m16_sk4_bf16_ != nil &&
                   static_cast<size_t>(sk_down) * gm * hidden_size_ * sizeof(float) <= [(id<MTLBuffer>)buf_mlp_up_ length]) {
            AneShareParams ap = make_ane_share_params(sl, gm);
            const bool use_m16 = (ceil_div(gm, 16u) * 403u < ceil_div(gm, 24u) * 595u);
            const uint32_t bm  = use_m16 ? 16u : 24u;
            const uint32_t m_tiles = ceil_div(gm, bm);
            id pso_gu = use_m16 ? pso_ane_hf4_swiglu_m16_bf16_   : pso_ane_hf4_swiglu_m24_bf16_;
            id pso_dn = use_m16 ? pso_ane_hf4_down_m16_sk4_bf16_ : pso_ane_hf4_down_m24_sk4_bf16_;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, m_tiles, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            bind_buffers(enc, {buf_mlp_up_, {hid_buf, tail_hid_off}});
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (gm <= 160u && pso_ane_hf4_swiglu_tiled32_ != nil && pso_ane_hf4_down_tiled32_sk_ != nil) {
            // Up to 160 rows: 32-row tiled SwiGLU, then split-K down_proj. The split-K partials go to
            // buf_mlp_up_, which the fused SwiGLU leaves unused. buf_sk_part_ is too small for this many rows.
            AneShareParams ap = make_ane_share_params(sl, gm);
            const uint32_t m_tiles  = ceil_div(gm, 32u);
            const uint32_t tgx_gu32 = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 4u);
            const uint32_t tgx_dn32 = 16u * ceil_div(sl.hidden_size / 128u, 4u);
            const uint32_t n_q      = 2u * sl.n_subblocks;
            const uint32_t want_sk  = (gm <= 64u) ? 4u : 2u;
            const size_t part_cap   = [(id<MTLBuffer>)buf_mlp_up_ length];
            uint32_t sk = 1u;
            for (uint32_t cand : {want_sk, 2u, 1u}) {
                if (cand <= n_q && (n_q % cand == 0u) &&
                    static_cast<size_t>(cand) * gm * hidden_size_ * sizeof(float) <= part_cap) {
                    sk = cand;
                    break;
                }
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_tiled32_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu32, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_tiled32_sk_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn32, m_tiles, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            bind_buffers(enc, {buf_mlp_up_, {hid_buf, tail_hid_off}});
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            AneShareParams ap = make_ane_share_params(sl, gm);
            const uint32_t m_tiles = ceil_div(gm, 64u);
            const uint32_t tgx_tiled_gu = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 8u);
            const uint32_t tgx_tiled_dn = 16u * ceil_div(sl.hidden_size / 128u, 8u);

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_gateup_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, buf_mlp_gate_, buf_mlp_up_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_gu, m_tiles, 2u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            // SwiGLU writes FP16 into buf_normed_, which is free here and does not overlap the FP32 buf_mlp_gate_.
            uint32_t n_elem = gm * static_cast<uint32_t>(intermediate_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_f16_];
            bind_buffers(enc, {buf_mlp_gate_, buf_mlp_up_, buf_normed_});
            [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_down_];
            bind_buffers(enc, {sl.hwx_buf, sl.buf_scales_offs, buf_normed_, {hid_buf, tail_hid_off}});
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_dn, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        encode_swiglu(enc, lw.gate_proj, lw.up_proj, buf_normed_, 0, buf_mlp_gate_, gm, /*rows8=*/true);
        barrier();
        encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, hid_buf, tail_hid_off, gm, true);
    }
}

void Qwen38Model::forward_ane_chunk(const int* tokens, int n_chunk, bool is_last, bool compute_argmax,
                                    const int* pos3d, const float* const* vis_ptrs, int df_capture_from_pos,
                                    const int* prev_pos3d, bool allow_mid_chunk_cancel, int end_rope_delta) {
    // Two-half prefill that overlaps the GPU and the ANE. Half A is slot 0 (buf_hidden_), half B is slot 1
    // (buf_hidden_alt_). While the GPU runs attention or GDN and packs the IOSurface for half s, the ANE
    // runs the MLP of half 1 - s.
    const int blk = ane_->block_rows(); // 256 by default
    const int ane_max_half = ane_->active_subs() * blk; // 512 with the defaults
    const int n_pieces = ane_->num_pieces();
    const int single_tail_max = 64; // GPU tail rows that half B alone may take; half A stays whole blocks
    const int gpu_cores = ctx_.estimated_gpu_cores();
    int mA = 0, mB = 0;
    int ane_m[2] = { 0, 0 };
    int gpu_m[2] = { 0, 0 };
    if (gpu_cores >= 32 && ((blk >= 256 && n_chunk <= blk + 128) || (blk < 256 && n_chunk <= blk + 64))) {
        // Short chunk on a GPU with 32 or more cores: half A runs its MLP on the ANE, half B stays on the GPU.
        if (n_chunk <= blk + 64) {
            mB = std::min(64, n_chunk / 2);
            mA = n_chunk - mB;
        } else {
            mA = blk;
            mB = n_chunk - blk;
        }
        ane_m[0] = mA; ane_m[1] = 0;
        gpu_m[0] = 0;  gpu_m[1] = mB;
    } else if (gpu_cores >= 16 && gpu_cores < 32 && n_chunk <= blk + 64) {
        // The same split for 16..31 GPU cores, up to blk + 64 tokens.
        mB = std::min(64, n_chunk / 2);
        mA = n_chunk - mB;
        ane_m[0] = mA; ane_m[1] = 0;
        gpu_m[0] = 0;  gpu_m[1] = mB;
    } else if (n_chunk <= 2 * blk) {
        // Up to 2 * blk: an even split, one block per half, no GPU tail.
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (n_chunk <= 2 * blk + single_tail_max) {
        // Up to 64 more: half A is exactly blk and half B takes the tail of 1..64 rows on the GPU.
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = blk; ane_m[1] = blk;
        gpu_m[0] = 0;   gpu_m[1] = mB - blk;
    } else if (2 * blk <= ane_max_half && n_chunk <= 3 * blk) {
        // Up to 3 * blk, when a half can hold two blocks: one block in half A, the rest in half B.
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (2 * blk <= ane_max_half && n_chunk <= 3 * blk + single_tail_max) {
        // Up to 64 more: the same split, with a GPU tail of 1..64 rows on half B.
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = blk;
        ane_m[1] = 2 * blk;
        gpu_m[0] = 0;
        gpu_m[1] = mB - 2 * blk;
    } else if (n_chunk <= 2 * ane_max_half) {
        // Up to 2 * ane_max_half: an even split, no GPU tail.
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (n_chunk <= 2 * ane_max_half + single_tail_max) {
        // Up to 64 more: half A is exactly ane_max_half and half B takes the tail of 1..64 rows on the GPU.
        // mB <= ane_max_half + 64 fits C_attn.
        mA = ane_max_half;
        mB = n_chunk - ane_max_half;
        ane_m[0] = ane_max_half; ane_m[1] = ane_max_half;
        gpu_m[0] = 0;            gpu_m[1] = mB - ane_max_half;
    } else {
        // Larger: ane_max_half rows per half on the ANE, and the tail split across both halves on the GPU.
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = std::min(mA, ane_max_half);
        ane_m[1] = std::min(mB, ane_max_half);
        gpu_m[0] = mA - ane_m[0];
        gpu_m[1] = mB - ane_m[1];
    }
    const int ms[2] = { mA, mB };
    const int qs[2] = { (ane_m[0] > 0) ? ((ane_m[0] + blk - 1) / blk) : 0,
                             (ane_m[1] > 0) ? ((ane_m[1] + blk - 1) / blk) : 0 };
    if (mA > ane_max_half + single_tail_max || mB > ane_max_half + single_tail_max ||
        qs[0] > ane_->active_subs() || qs[1] > ane_->active_subs()) {
        throw std::runtime_error("ANE chunk split exceeded buffer capacity: n_chunk=" + std::to_string(n_chunk) +
                                 " mA=" + std::to_string(mA) + " mB=" + std::to_string(mB) +
                                 " blk=" + std::to_string(blk) + " max_half=" + std::to_string(ane_max_half));
    }
    const int pos_off[2] = { pos_, pos_ + mA };
    const size_t tok_off[2] = { 0, static_cast<size_t>(mA) * sizeof(int) };
    id hid_bufs[2] = { buf_hidden_, buf_hidden_alt_ };

    // DFlash capture range of each half: its rows at or after df_capture_from_pos. Early chunks capture nothing.
    int df_cap_src[2] = { 0, 0 };
    int df_cap_n[2]   = { 0, 0 };
    int df_cap_dst[2] = { 0, 0 };
    int df_cap_pos[2] = { 0, 0 };
    if (dflash_loaded_) {
        for (int s = 0; s < 2; ++s) {
            int c0 = std::max(pos_off[s], df_capture_from_pos);
            int c1 = pos_off[s] + ms[s];
            if (c1 > c0) {
                df_cap_src[s] = c0 - pos_off[s];
                df_cap_n[s]   = c1 - c0;
                df_cap_pos[s] = c0;
            }
        }
        df_cap_dst[0] = 0;
        df_cap_dst[1] = df_cap_n[0];
    }

    std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens, static_cast<size_t>(n_chunk) * sizeof(int));
    if (use_cpu_embed_) {
        cpu_embed_.gather_f32(tokens, ms[0], reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        if (ms[1] > 0) {
            cpu_embed_.gather_f32(tokens + mA, ms[1], reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_alt_ contents]));
        }
    }

    // M-RoPE positions and vision-embedding scatter for multimodal chunks. Entry 0 of buf_mrope_pos_ holds the
    // position of token pos_ - 1, which MTP priming reads.
    constexpr size_t kMropePrefixBytes = 3u * sizeof(int);
    size_t mrope_off[2] = { kMropePrefixBytes, kMropePrefixBytes + static_cast<size_t>(mA) * 3u * sizeof(int) };
    uint32_t vis_count[2] = { 0, 0 };
    size_t vis_emb_off[2] = { 0, 0 };
    size_t vis_rows_off[2] = { 0, 0 };
    if (pos3d != nullptr || vis_ptrs != nullptr) {
        size_t max_c = 2ull * (static_cast<size_t>(ane_max_half) + 64ull) + 1ull;
        if (!buf_mrope_pos_ || [(id<MTLBuffer>)buf_mrope_pos_ length] < max_c * 3u * sizeof(int)) {
            buf_mrope_pos_ = ctx_.alloc_shared(max_c * 3u * sizeof(int));
        }
        if (!buf_vis_embeds_) buf_vis_embeds_ = ctx_.alloc_shared(max_c * hidden_size_ * sizeof(float));
        if (!buf_vis_rows_)   buf_vis_rows_   = ctx_.alloc_shared(max_c * sizeof(uint32_t));
        if (pos3d != nullptr) {
            int* mr_dst = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mrope_pos_ contents]);
            if (prev_pos3d != nullptr) {
                mr_dst[0] = prev_pos3d[0]; mr_dst[1] = prev_pos3d[1]; mr_dst[2] = prev_pos3d[2];
            } else {
                const int prev_r = (pos_ > 0) ? (pos_ - 1 + rope_delta_) : 0;
                mr_dst[0] = prev_r; mr_dst[1] = prev_r; mr_dst[2] = prev_r;
            }
            std::memcpy(mr_dst + 3, pos3d, static_cast<size_t>(n_chunk) * 3u * sizeof(int));
        }
        if (vis_ptrs != nullptr) {
            float* dst_emb = reinterpret_cast<float*>([(id<MTLBuffer>)buf_vis_embeds_ contents]);
            uint32_t* dst_rows = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_vis_rows_ contents]);
            uint32_t k = 0;
            for (int s = 0; s < 2; ++s) {
                vis_emb_off[s]  = static_cast<size_t>(k) * hidden_size_ * sizeof(float);
                vis_rows_off[s] = static_cast<size_t>(k) * sizeof(uint32_t);
                int base = (s == 0) ? 0 : mA;
                for (int r = 0; r < ms[s]; ++r) {
                    const float* vp = vis_ptrs[base + r];
                    if (vp != nullptr) {
                        std::memcpy(dst_emb + static_cast<size_t>(k) * hidden_size_, vp,
                                    static_cast<size_t>(hidden_size_) * sizeof(float));
                        dst_rows[k] = static_cast<uint32_t>(r);
                        ++k;
                        ++vis_count[s];
                    }
                }
            }
        }
    }

    const bool is_c4d = ane_->is_conv4d();
    const bool use_buf_io = is_c4d && ane_->has_mtl_buffers() &&
                            pso_ane_add_rmsnorm_conv4d_buf_ != nil &&
                            pso_ane_prep_buf_f16_ != nil &&
                            pso_ane_pack_conv4d_buf_ != nil;
    auto encode_ane_add = [&](id<MTLComputeCommandEncoder> enc, int s) {
        int m_tot = ane_m[s];
        for (int sub = 0; sub < qs[s]; ++sub) {
            int row0 = sub * blk;
            uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
            size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
            AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
            [enc setBytes:&ap length:sizeof(ap) atIndex:1];
            if (is_c4d) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, sub_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    };

    auto encode_ane_add_and_norm = [&](id<MTLComputeCommandEncoder> enc, int s, int L) {
        const LayerWeights& lw = layers_[L];
        int m_tot = ane_m[s];
        if (use_buf_io) {
            // Add and RMSNorm read the ANE output through MTLBuffers over the IOSurfaces, not through textures.
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                const int p1 = (n_pieces > 1) ? 1 : 0;
                AneBufAddNormParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces),
                    static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, 0)),
                    static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, p1)),
                    rms_eps_, 0u, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_rmsnorm_conv4d_buf_];
                [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, 0)  offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, p1) offset:0 atIndex:1];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}}, 2);
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(sub_m, 8u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (gpu_m[s] > 0) {
                size_t hid_off  = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(uint16_t);
                NormParams np{static_cast<uint32_t>(gpu_m[s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}});
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(gpu_m[s]), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return;
        }
        if (is_c4d) {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBytes:&ap length:sizeof(ap) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (qs[s] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            NormParams np{static_cast<uint32_t>(ms[s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {hid_bufs[s], lw.input_norm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(ms[s]), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        for (int sub = 0; sub < qs[s]; ++sub) {
            int row0 = sub * blk;
            uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
            size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
            size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
            AneAddNormParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_norm_f16_];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
            bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}});
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // The GPU tail rows already have the layer L-1 MLP added in place, so they only need the RMSNorm.
        if (gpu_m[s] > 0) {
            size_t hid_off  = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
            size_t norm_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(uint16_t);
            NormParams np{static_cast<uint32_t>(gpu_m[s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.input_norm, {buf_normed_, norm_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(gpu_m[s]), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    };

    const bool prof = mometal_profile_enabled();
    double gpu_wait_ms = 0.0, ane_wait_ms = 0.0;
    double gdn_gpu_ms = 0.0, fa_gpu_ms = 0.0, gdn_ane_ms = 0.0, fa_ane_ms = 0.0;
    bool slot_inflight[2] = { false, false };

    auto encode_step_cb = [&](int L, int s, id<MTLSharedEvent> wait_ev = nil, uint64_t wait_val = 0ull) -> id<MTLCommandBuffer> {
        const LayerWeights& lw = layers_[L];
        id inv1_buf = ane_->inv1_buffer(L);
        uint32_t has_inv1 = (inv1_buf != nil) ? 1u : 0u;
        id inv1_bind = (inv1_buf != nil) ? inv1_buf : buf_normed_;

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        if (wait_ev != nil && wait_val > 0ull) {
            [cb encodeWaitForEvent:wait_ev value:wait_val];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        bool skip_norm = false;
        if (L == 0) {
            if (!use_cpu_embed_) {
                EmbedParams ep{static_cast<uint32_t>(ms[s]), static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
                bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, {buf_token_ids_, tok_off[s]},
                                   hid_bufs[s]});
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, ms[s], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            if (vis_count[s] > 0) {
                ScatterEmbedParams sp{vis_count[s], static_cast<uint32_t>(hidden_size_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scatter_embeds_];
                bind_buffers(enc, {{buf_vis_embeds_, vis_emb_off[s]}, {buf_vis_rows_, vis_rows_off[s]}, hid_bufs[s]});
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, vis_count[s], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            // Add the ANE MLP output of layer L-1 and compute the input RMSNorm of layer L in one pass.
            encode_ane_add_and_norm(enc, s, L);
            barrier();
            if (dflash_loaded_ && df_cap_n[s] > 0) {
                int df_slot = dflash_->target_capture_slot(L - 1);
                if (df_slot >= 0) {
                    // No barrier follows: the capture only reads hid_bufs[s], as layer L's input projections do.
                    encode_dflash_capture(enc, hid_bufs[s], df_cap_src[s], df_cap_dst[s], df_cap_n[s], df_slot);
                }
            }
            skip_norm = true;
        }

        // Attention or GatedDeltaNet of layer L for half s, on the GPU. The ANE works on half 1 - s meanwhile.
        cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
        cur_mrope_off_ = mrope_off[s];
        encode_layer_attn_only(enc, L, hid_bufs[s], static_cast<uint32_t>(ms[s]), pos_off[s], false, skip_norm);
        cur_mrope_buf_ = nil;
        cur_mrope_off_ = 0;

        // Post-attention RMSNorm, then pack [x'/r | r | 0] as FP16 into the ANE input IOSurface.
        int m_tot = ane_m[s];
        if (use_buf_io && qs[s] > 0) {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AneBufPackParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                    static_cast<uint32_t>(blk), static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                    has_inv1, rms_eps_, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_buf_f16_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.post_attn_norm, inv1_bind, {buf_normed_, norm_off}});
                [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:4];
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
            const uint32_t tgy_tp = ceil_div(static_cast<uint32_t>(blk), 32u);
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AneBufPackParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                    static_cast<uint32_t>(blk), static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                    has_inv1, rms_eps_, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_conv4d_buf_];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:1];
                [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (is_c4d && qs[s] > 0) {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_f16_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.post_attn_norm, inv1_bind, {buf_normed_, norm_off}});
                [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
            const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
            const uint32_t tgy_tp = ceil_div(static_cast<uint32_t>(blk), 32u);
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_transpose_pack_];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            for (int sub = 0; sub < qs[s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_];
                bind_buffers(enc, {{hid_bufs[s], hid_off}, lw.post_attn_norm, inv1_bind});
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(blk, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // The trailing gpu_m[s] rows run their MLP on the GPU, reading the same model.hwx weights as the ANE.
        if (gpu_m[s] > 0) {
            if (qs[s] > 0) barrier();
            uint32_t gm = static_cast<uint32_t>(gpu_m[s]);
            size_t tail_hid_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
            encode_ane_tail_mlp(enc, lw, hid_bufs[s], tail_hid_off, gm);
        }

        // On the last prefill chunk, the last 16 layers each mark a few model.hwx buffers with useResource:.
        // macOS unwires no-copy MTLBuffers that no command buffer has used for about a second; touching
        // them here spreads the re-wiring over the prefill instead of paying it in the first decode round.
        if (is_last && ane_share_ && ane_share_->shared_count() > 0) {
            const int warm_start_L = std::max(0, num_layers_ - 16);
            if (L >= warm_start_L) {
                const int warm_steps = (num_layers_ - warm_start_L) * 2;
                const int step_idx   = (L - warm_start_L) * 2 + s;
                const int k_lo       = (step_idx * num_layers_) / warm_steps;
                const int k_hi       = ((step_idx + 1) * num_layers_) / warm_steps;
                for (int k = k_lo; k < k_hi; ++k) {
                    if (layers_[k].ane_share_idx >= 0 && ane_share_->has_layer(layers_[k].ane_share_idx)) {
                        id hwx_b = ane_share_->layer(layers_[k].ane_share_idx).hwx_buf;
                        if (hwx_b != nil) {
                            [enc useResource:(id<MTLBuffer>)hwx_b usage:MTLResourceUsageRead];
                        }
                    }
                }
            }
        }
        [enc endEncoding];
        return cb;
    };

    // Pipeline ordering across CPU, GPU and ANE:
    //   - The CPU encodes the next command buffer while the GPU runs cur_cb.
    //   - When the ANE is the bottleneck, slot s is submitted before waiting on slot 1 - s.
    //   - When the GPU is the bottleneck (slot 1 - s is done), the next GPU step is committed before slot s.
    struct AneSlotDrainGuard {
        AneMlpEngine* ane;
        bool* inflight;
        id<MTLCommandBuffer> gpu_cb = nil;
        id<MTLCommandBuffer> ring_cbs[4] = {nil, nil, nil, nil};
        bool active = true;
        ~AneSlotDrainGuard() {
            if (active) {
                // Cancel the pending ANE event waits first, so a GPU command buffer blocked on one can finish.
                if (ane && (inflight[0] || inflight[1])) {
                    ane->cancel_and_drain_slots();
                    inflight[0] = false;
                    inflight[1] = false;
                }
                if (gpu_cb != nil) {
                    if (gpu_cb.status >= MTLCommandBufferStatusCommitted &&
                        gpu_cb.status < MTLCommandBufferStatusCompleted) {
                        [gpu_cb waitUntilCompleted];
                    }
                    gpu_cb = nil;
                }
                for (int k = 0; k < 4; ++k) {
                    if (ring_cbs[k] != nil) {
                        if (ring_cbs[k].status >= MTLCommandBufferStatusCommitted &&
                            ring_cbs[k].status < MTLCommandBufferStatusCompleted) {
                            [ring_cbs[k] waitUntilCompleted];
                        }
                        ring_cbs[k] = nil;
                    }
                }
            }
        }
    } ane_drain_guard{ane_.get(), slot_inflight};

    const bool has_cancel = allow_mid_chunk_cancel && static_cast<bool>(prefill_cancel_fn_);
    id<MTLBuffer> gdn_cancel_bak = nil;
    if (has_cancel && pos_ > 0) {
        size_t tot_gdn_bytes = 0;
        for (int k = 0; k < num_layers_; ++k) {
            if (!layers_[k].is_linear) continue;
            tot_gdn_bytes += [(id<MTLBuffer>)states_[k].conv_state length];
            tot_gdn_bytes += [(id<MTLBuffer>)states_[k].ssm_state length];
        }
        if (tot_gdn_bytes > 0) {
            if (buf_gdn_cancel_bak_ == nil || [(id<MTLBuffer>)buf_gdn_cancel_bak_ length] < tot_gdn_bytes) {
                buf_gdn_cancel_bak_ = ctx_.alloc_private(tot_gdn_bytes);
            }
            gdn_cancel_bak = (id<MTLBuffer>)buf_gdn_cancel_bak_;
            @autoreleasepool {
                id<MTLCommandBuffer> bcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                size_t boff = 0;
                for (int k = 0; k < num_layers_; ++k) {
                    if (!layers_[k].is_linear) continue;
                    size_t cs_sz = [(id<MTLBuffer>)states_[k].conv_state length];
                    size_t ss_sz = [(id<MTLBuffer>)states_[k].ssm_state length];
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[k].conv_state sourceOffset:0
                                toBuffer:gdn_cancel_bak destinationOffset:boff size:cs_sz];
                    boff += cs_sz;
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[k].ssm_state sourceOffset:0
                                toBuffer:gdn_cancel_bak destinationOffset:boff size:ss_sz];
                    boff += ss_sz;
                }
                [blit endEncoding];
                [bcb commit];
                [bcb waitUntilCompleted];
                if (bcb.error) {
                    throw std::runtime_error(std::string("Metal ANE GDN backup blit error: ") +
                                             [[bcb.error localizedDescription] UTF8String]);
                }
            }
        }
    }

    auto restore_gdn_from_bak = [&]() -> bool {
        if (gdn_cancel_bak == nil && pos_ > 0) return false;
        @autoreleasepool {
            id<MTLCommandBuffer> rcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [rcb blitCommandEncoder];
            size_t boff = 0;
            for (int k = 0; k < num_layers_; ++k) {
                if (!layers_[k].is_linear) continue;
                size_t cs_sz = [(id<MTLBuffer>)states_[k].conv_state length];
                size_t ss_sz = [(id<MTLBuffer>)states_[k].ssm_state length];
                if (gdn_cancel_bak != nil) {
                    [blit copyFromBuffer:gdn_cancel_bak sourceOffset:boff
                                toBuffer:(id<MTLBuffer>)states_[k].conv_state destinationOffset:0 size:cs_sz];
                    boff += cs_sz;
                    [blit copyFromBuffer:gdn_cancel_bak sourceOffset:boff
                                toBuffer:(id<MTLBuffer>)states_[k].ssm_state destinationOffset:0 size:ss_sz];
                    boff += ss_sz;
                } else {
                    [blit fillBuffer:(id<MTLBuffer>)states_[k].conv_state range:NSMakeRange(0, cs_sz) value:0];
                    [blit fillBuffer:(id<MTLBuffer>)states_[k].ssm_state range:NSMakeRange(0, ss_sz) value:0];
                }
            }
            [blit endEncoding];
            [rcb commit];
            [rcb waitUntilCompleted];
            return (rcb.error == nil);
        }
    };

    // With shared events the GPU command buffers wait for the ANE on the GPU, so the CPU does not block per layer.
    const bool use_async_ev = (!prof && ane_->shared_event(0) != nil && ane_->shared_event(1) != nil);
    id<MTLSharedEvent> slot_ev[2] = {
        use_async_ev ? (id<MTLSharedEvent>)ane_->shared_event(0) : nil,
        use_async_ev ? (id<MTLSharedEvent>)ane_->shared_event(1) : nil
    };
    uint64_t slot_ev_val[2]   = { slot_ev[0] ? slot_ev[0].signaledValue : 0ull,
                                  slot_ev[1] ? slot_ev[1].signaledValue : 0ull };
    uint64_t slot_wait_val[2] = { 0ull, 0ull };

    auto drain_async_ring_and_cancel = [&]() {
        ane_->cancel_and_drain_slots();
        slot_inflight[0] = false;
        slot_inflight[1] = false;
        for (int k = 0; k < 4; ++k) {
            if (ane_drain_guard.ring_cbs[k] != nil) {
                [ane_drain_guard.ring_cbs[k] waitUntilCompleted];
                ane_drain_guard.ring_cbs[k] = nil;
            }
        }
        ane_drain_guard.active = false;
    };

    if (use_async_ev) {
        @autoreleasepool {
            const int total_steps = num_layers_ * 2;
            for (int step = 0; step < total_steps; ++step) {
                const int L = step >> 1;
                const int s = step & 1;
                const int ridx = step & 3;

                if (ane_drain_guard.ring_cbs[ridx] != nil) {
                    id<MTLCommandBuffer> old_cb = ane_drain_guard.ring_cbs[ridx];
                    [old_cb waitUntilCompleted];
                    ane_drain_guard.ring_cbs[ridx] = nil;
                    if (old_cb.error || ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                        std::string err_msg = old_cb.error
                            ? (std::string("Metal ANE-async GPU error: ") + [[old_cb.error localizedDescription] UTF8String])
                            : (std::string("ANE async slot error: ") +
                               (ane_->has_slot_error(0) ? ane_->take_slot_error(0) : ane_->take_slot_error(1)));
                        drain_async_ring_and_cancel();
                        restore_gdn_from_bak();
                        throw std::runtime_error(err_msg);
                    }
                }

                if (has_cancel && prefill_cancel_fn_()) {
                    drain_async_ring_and_cancel();
                    if (!restore_gdn_from_bak()) {
                        throw std::runtime_error("Metal ANE GDN cancel-restore blit error");
                    }
                    prefill_cancelled_ = true;
                    return;
                }

                id<MTLCommandBuffer> cb = encode_step_cb(L, s, slot_wait_val[s] > 0ull ? slot_ev[s] : nil, slot_wait_val[s]);
                if (qs[s] > 0) {
                    const uint64_t gpu_sig = ++slot_ev_val[s];
                    const uint64_t ane_sig = ++slot_ev_val[s];
                    [cb encodeSignalEvent:slot_ev[s] value:gpu_sig];
                    [cb commit];
                    ane_drain_guard.ring_cbs[ridx] = cb;
                    ane_->submit_slot_async_event(L, s, qs[s], slot_ev[s], gpu_sig, ane_sig);
                    slot_inflight[s] = true;
                    slot_wait_val[s] = ane_sig;
                } else {
                    [cb commit];
                    ane_drain_guard.ring_cbs[ridx] = cb;
                    slot_wait_val[s] = 0ull;
                }
            }

            // Encode and commit the finalize command buffers of both halves. Each waits for its ANE event on the GPU.
            id<MTLCommandBuffer> cb_fin0 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (slot_wait_val[0] > 0ull) [cb_fin0 encodeWaitForEvent:slot_ev[0] value:slot_wait_val[0]];
            {
                id<MTLComputeCommandEncoder> enc = [cb_fin0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                const int qs_fin0 = qs[0];
                if (qs_fin0 > 0) encode_ane_add(enc, 0);
                if (mtp_loaded_) {
                    if (qs_fin0 > 0) barrier();
                    cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
                    cur_mrope_off_ = (pos_ == 0) ? kMropePrefixBytes : 0;
                    encode_final_norm_and_mtp(enc, buf_hidden_, buf_token_ids_, 0,
                                              static_cast<uint32_t>(mA), pos_, false, false);
                    cur_mrope_buf_ = nil;
                    cur_mrope_off_ = 0;
                }
                if (dflash_loaded_ && df_cap_n[0] > 0) {
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        if (qs_fin0 > 0) barrier();
                        encode_dflash_capture(enc, buf_hidden_, df_cap_src[0], df_cap_dst[0], df_cap_n[0], slot_last);
                    }
                    barrier();
                    if (pos3d != nullptr) {
                        const int h0_end_delta = (mA < n_chunk)
                            ? (pos3d[static_cast<size_t>(mA) * 3 + 0] - (pos_ + mA))
                            : ((end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_);
                        encode_dflash_context_commit_mrope(
                            enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0],
                            pos3d + static_cast<size_t>(df_cap_src[0]) * 3, h0_end_delta);
                    } else {
                        encode_dflash_context_commit(enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0]);
                    }
                }
                [enc endEncoding];
            }
            [cb_fin0 commit];

            id<MTLCommandBuffer> cb_fin1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (slot_wait_val[1] > 0ull) [cb_fin1 encodeWaitForEvent:slot_ev[1] value:slot_wait_val[1]];
            {
                id<MTLComputeCommandEncoder> enc = [cb_fin1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                const int qs_fin1 = qs[1];
                if (qs_fin1 > 0) encode_ane_add(enc, 1);
                if (mtp_loaded_ || is_last) {
                    if (qs_fin1 > 0) barrier();
                    cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
                    cur_mrope_off_ = static_cast<size_t>(mA) * 3u * sizeof(int);
                    encode_final_norm_and_mtp(enc, buf_hidden_alt_, buf_token_ids_, tok_off[1],
                                              static_cast<uint32_t>(mB), pos_ + mA, is_last, is_last && compute_argmax);
                    cur_mrope_buf_ = nil;
                    cur_mrope_off_ = 0;
                }
                if (dflash_loaded_ && df_cap_n[1] > 0) {
                    barrier();
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        encode_dflash_capture(enc, buf_hidden_alt_, df_cap_src[1], df_cap_dst[1], df_cap_n[1], slot_last);
                        barrier();
                    }
                    if (pos3d != nullptr) {
                        const int h1_end_delta = (end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_;
                        encode_dflash_context_commit_mrope(
                            enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1],
                            pos3d + static_cast<size_t>(mA + df_cap_src[1]) * 3, h1_end_delta);
                    } else {
                        encode_dflash_context_commit(enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1]);
                    }
                }
                [enc endEncoding];
            }
            [cb_fin1 commit];

            // Wait for the remaining ring command buffers and for cb_fin0 and cb_fin1. On a GPU or ANE error,
            // cancel the ANE before waiting on later command buffers: an event that is never signalled would
            // block them forever.
            NSError* first_cb_err = nil;
            std::string ane_err_str;
            bool canceled_ane = false;
            auto abort_ane_early = [&]() {
                if (!canceled_ane) {
                    if (ane_err_str.empty()) {
                        if (ane_->has_slot_error(0)) ane_err_str = ane_->take_slot_error(0);
                        else if (ane_->has_slot_error(1)) ane_err_str = ane_->take_slot_error(1);
                    }
                    canceled_ane = true;
                    ane_->cancel_and_drain_slots();
                    slot_inflight[0] = false;
                    slot_inflight[1] = false;
                }
            };
            for (int k = 0; k < 4; ++k) {
                if (ane_drain_guard.ring_cbs[k] != nil) {
                    id<MTLCommandBuffer> rcb = ane_drain_guard.ring_cbs[k];
                    [rcb waitUntilCompleted];
                    ane_drain_guard.ring_cbs[k] = nil;
                    if (rcb.error) {
                        if (!first_cb_err) first_cb_err = rcb.error;
                        abort_ane_early();
                    } else if (ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                        abort_ane_early();
                    }
                }
            }
            [cb_fin0 waitUntilCompleted];
            if (cb_fin0.error) {
                if (!first_cb_err) first_cb_err = cb_fin0.error;
                abort_ane_early();
            } else if (ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                abort_ane_early();
            }
            [cb_fin1 waitUntilCompleted];
            if (cb_fin1.error) {
                if (!first_cb_err) first_cb_err = cb_fin1.error;
                abort_ane_early();
            }

            // Wait for the ANE slots and collect their errors. After a GPU error wait_slot is skipped.
            if (first_cb_err || !ane_err_str.empty()) {
                abort_ane_early();
            } else {
                for (int s = 0; s < 2; ++s) {
                    if (slot_inflight[s]) {
                        try {
                            ane_->wait_slot(s);
                        } catch (const std::exception& e) {
                            if (ane_err_str.empty()) ane_err_str = e.what();
                        }
                        slot_inflight[s] = false;
                    }
                }
            }
            ane_drain_guard.active = false;
            if (first_cb_err || !ane_err_str.empty()) {
                restore_gdn_from_bak();
                mtp_seeded_ = false;
                if (dflash_loaded_ && (df_cap_n[0] > 0 || df_cap_n[1] > 0)) ++df_ring_epoch_;
                if (first_cb_err) {
                    throw std::runtime_error(std::string("Metal ANE async finalize error: ") +
                                             [[first_cb_err localizedDescription] UTF8String]);
                }
                throw std::runtime_error(ane_err_str);
            }
        }
        pos_ += n_chunk;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_cap_n[0] > 0 || df_cap_n[1] > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        return;
    }

    @autoreleasepool {
        const int total_steps = num_layers_ * 2;
        id<MTLCommandBuffer> cur_cb = encode_step_cb(0, 0);
        auto tg0 = std::chrono::steady_clock::now();
        [cur_cb commit];
        ane_drain_guard.gpu_cb = cur_cb;

        for (int step = 0; step < total_steps; ++step) {
            int L = step >> 1;
            int s = step & 1;
            int other = 1 - s;

            bool cancelled_now = (has_cancel && prefill_cancel_fn_());
            // Encode the next step on the CPU while the GPU runs cur_cb.
            id<MTLCommandBuffer> next_cb = nil;
            if (!cancelled_now && step + 1 < total_steps) {
                next_cb = encode_step_cb((step + 1) >> 1, (step + 1) & 1);
            }

            [cur_cb waitUntilCompleted];
            ane_drain_guard.gpu_cb = nil;
            if (cur_cb.error) {
                ane_->drain_all_slots();
                slot_inflight[0] = false;
                slot_inflight[1] = false;
                ane_drain_guard.active = false;
                restore_gdn_from_bak();
                throw std::runtime_error(std::string("Metal ANE-pipeline GPU error: ") +
                                         [[cur_cb.error localizedDescription] UTF8String]);
            }
            if (cancelled_now || (has_cancel && prefill_cancel_fn_())) {
                if (slot_inflight[0] || slot_inflight[1]) {
                    ane_->drain_all_slots();
                    slot_inflight[0] = false;
                    slot_inflight[1] = false;
                }
                ane_drain_guard.active = false;
                if (!restore_gdn_from_bak()) {
                    throw std::runtime_error("Metal ANE GDN cancel-restore blit error");
                }
                prefill_cancelled_ = true;
                return;
            }
            auto tg1 = std::chrono::steady_clock::now();
            if (prof) {
                double dt = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
                gpu_wait_ms += dt;
                if (layers_[L].is_linear) gdn_gpu_ms += dt; else fa_gpu_ms += dt;
            }

            if (slot_inflight[other] && ane_->is_slot_done(other)) {
                // The GPU is the bottleneck: slot `other` is already done, so commit the next GPU step first,
                // then submit slot s.
                ane_->wait_slot(other);
                slot_inflight[other] = false;
                if (next_cb != nil) {
                    tg0 = std::chrono::steady_clock::now();
                    [next_cb commit];
                    cur_cb = next_cb;
                    ane_drain_guard.gpu_cb = cur_cb;
                }
                if (qs[s] > 0) {
                    ane_->submit_slot(L, s, qs[s]);
                    slot_inflight[s] = true;
                }
            } else {
                // The ANE is the bottleneck (or this is step 0): submit slot s first, so the ANE is never idle,
                // then wait for slot `other`.
                if (qs[s] > 0) {
                    ane_->submit_slot(L, s, qs[s]);
                    slot_inflight[s] = true;
                }
                if (slot_inflight[other]) {
                    auto ta0 = std::chrono::steady_clock::now();
                    ane_->wait_slot(other);
                    slot_inflight[other] = false;
                    if (prof) {
                        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
                        ane_wait_ms += dt;
                        if (layers_[L].is_linear) gdn_ane_ms += dt; else fa_ane_ms += dt;
                    }
                }
                if (next_cb != nil) {
                    tg0 = std::chrono::steady_clock::now();
                    [next_cb commit];
                    cur_cb = next_cb;
                    ane_drain_guard.gpu_cb = cur_cb;
                }
            }
        }
    }

    // Finalize half 0 (last-layer MLP add and MTP priming) on the GPU while the ANE still runs the last layer
    // of half 1. The buffers of half 0 (buf_hidden_, output_texture(0, *)) are not shared with half 1.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        const int qs_fin0 = qs[0];
        if (qs_fin0 > 0) {
            encode_ane_add(enc, 0);
        }
        if (mtp_loaded_) {
            if (qs_fin0 > 0) barrier();
            cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
            cur_mrope_off_ = (pos_ == 0) ? kMropePrefixBytes : 0;
            encode_final_norm_and_mtp(enc, buf_hidden_, buf_token_ids_, 0,
                                      static_cast<uint32_t>(mA), pos_, false, false);
            cur_mrope_buf_ = nil;
            cur_mrope_off_ = 0;
        }
        if (dflash_loaded_ && df_cap_n[0] > 0) {
            int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
            if (slot_last >= 0) {
                if (qs_fin0 > 0) barrier();
                encode_dflash_capture(enc, buf_hidden_, df_cap_src[0], df_cap_dst[0], df_cap_n[0], slot_last);
            }
            barrier();
            if (pos3d != nullptr) {
                const int h0_end_delta = (mA < n_chunk)
                    ? (pos3d[static_cast<size_t>(mA) * 3 + 0] - (pos_ + mA))
                    : ((end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_);
                encode_dflash_context_commit_mrope(
                    enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0],
                    pos3d + static_cast<size_t>(df_cap_src[0]) * 3, h0_end_delta);
            } else {
                encode_dflash_context_commit(enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0]);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            ane_->drain_all_slots();
            slot_inflight[0] = false;
            slot_inflight[1] = false;
            ane_drain_guard.active = false;
            restore_gdn_from_bak();
            throw std::runtime_error(std::string("Metal ANE finalize half0 error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    if (slot_inflight[1]) {
        auto ta0 = std::chrono::steady_clock::now();
        ane_->wait_slot(1);
        slot_inflight[1] = false;
        if (prof) ane_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    }
    ane_drain_guard.active = false;
    if (prof) {
        std::fprintf(stderr, "[ane_prof] chunk=%d (mA=%d[ane:%d,gpu:%d],mB=%d[ane:%d,gpu:%d]): gpu_cb=%.1f ms (gdn=%.1f fa=%.1f) | ane_extra_wait=%.1f ms (gdn=%.1f fa=%.1f)\n",
                     n_chunk, mA, ane_m[0], gpu_m[0], mB, ane_m[1], gpu_m[1],
                     gpu_wait_ms, gdn_gpu_ms, fa_gpu_ms, ane_wait_ms, gdn_ane_ms, fa_ane_ms);
    }

    // Finalize half 1: last-layer MLP add, final RMSNorm, lm_head, and the MTP and DFlash commits of half 1.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        const int qs_fin1 = qs[1];
        if (qs_fin1 > 0) {
            encode_ane_add(enc, 1);
        }
        if (mtp_loaded_ || is_last) {
            if (qs_fin1 > 0) barrier();
            cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
            cur_mrope_off_ = static_cast<size_t>(mA) * 3u * sizeof(int);
            encode_final_norm_and_mtp(enc, buf_hidden_alt_, buf_token_ids_, tok_off[1],
                                      static_cast<uint32_t>(mB), pos_ + mA, is_last, is_last && compute_argmax);
            cur_mrope_buf_ = nil;
            cur_mrope_off_ = 0;
        }
        if (dflash_loaded_ && df_cap_n[1] > 0) {
            barrier();
            int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
            if (slot_last >= 0) {
                encode_dflash_capture(enc, buf_hidden_alt_, df_cap_src[1], df_cap_dst[1], df_cap_n[1], slot_last);
                barrier();
            }
            if (pos3d != nullptr) {
                const int h1_end_delta = (end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_;
                encode_dflash_context_commit_mrope(
                    enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1],
                    pos3d + static_cast<size_t>(mA + df_cap_src[1]) * 3, h1_end_delta);
            } else {
                encode_dflash_context_commit(enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1]);
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            restore_gdn_from_bak();
            mtp_seeded_ = false;
            if (dflash_loaded_ && (df_cap_n[0] > 0 || df_cap_n[1] > 0)) ++df_ring_epoch_;
            throw std::runtime_error(std::string("Metal ANE finalize half1 error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    pos_ += n_chunk;
    if (dflash_loaded_) {
        df_kv_len_ = pos_;
        if (df_cap_n[0] > 0 || df_cap_n[1] > 0) {
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        }
    }
}

void Qwen38Model::encode_fa_q_prep(
    id enc_id, const TensorView& q_norm, const FullAttnParams& fp,
    bool is_hier, uint32_t pos_mode, bool use_tree_buf, const void* wide_rope_params
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = (gen_fa_active_ && !is_hier && (pos_mode == 0u || pos_mode == 2u)) ? pso_gen_attn_[pos_mode == 0u ? 3 : 4]
           : ((is_hier && pos_mode == 0u && pso_gen_ar_[kgen::AR_Q_PREP_HIER] != nil) ? pso_gen_ar_[kgen::AR_Q_PREP_HIER]
                                                                                  : pso_fa_q_prep_[is_hier ? 1 : 0][pos_mode]);
    if (pso == pso_gen_ar_[kgen::AR_Q_PREP_HIER] && gen_ar_uses_[kgen::AR_Q_PREP_HIER]++ == 0)
        std::fprintf(stderr, "[kgen] first use of the hierarchical Q prep (M=%u)\n", fp.M);
    const uint32_t rows = is_hier ? ((fp.M + 63u) & ~63u) : fp.M;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {buf_qkv_, q_norm});
    [enc setBuffer:(id<MTLBuffer>)(is_hier ? buf_qkv_conv_ : buf_q_) offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    if (pos_mode == 1u) {
        [enc setBuffer:(id<MTLBuffer>)cur_mrope_buf_ offset:cur_mrope_off_ atIndex:5];
    } else if (pos_mode == 2u) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:6];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:6];
    } else if (pos_mode == 3u) {
        [enc setBytes:wide_rope_params length:sizeof(WideTreeRoPEParams) atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_heads_, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Qwen38Model::encode_fa_kv_prep(
    id enc_id, const TensorView& k_norm, const FullAttnParams& fp,
    bool is_paged, int paged_layer_idx, id k_cache, id v_cache,
    id k_sb, id v_sb, uint32_t pos_mode, bool use_tree_buf, const void* wide_rope_params
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = (gen_fa_active_ && is_paged && (pos_mode == 0u || pos_mode == 2u)) ? pso_gen_attn_[pos_mode == 0u ? 5 : 6]
             : (is_paged ? pso_fa_kv_prep_paged_[pos_mode] : pso_fa_kv_prep_mtp_[pos_mode]);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {buf_k_, buf_v_, k_norm});
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_}, 8);
    } else {
        bind_buffers(enc, {k_cache, v_cache}, 4);
        if (k_sb != nil) {
            bind_buffers(enc, {k_sb, v_sb}, 6);
        }
    }
    if (pos_mode == 1u) {
        [enc setBuffer:(id<MTLBuffer>)cur_mrope_buf_ offset:cur_mrope_off_ atIndex:10];
    } else if (pos_mode == 2u) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:11];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:11];
    } else if (pos_mode == 3u) {
        [enc setBytes:wide_rope_params length:sizeof(WideTreeRoPEParams) atIndex:12];
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, fp.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Qwen38Model::encode_fa_prefill_hier(
    id enc_id, const FullAttnParams& fp, bool is_paged, int paged_layer_idx,
    id k_cache, id v_cache, id k_sb, id v_sb
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t gqa = static_cast<uint32_t>(num_heads_ / num_kv_heads_);
    const uint32_t M_pad = (fp.M + 63u) & ~63u;
    id pso = is_paged ? ((pso_gen_ar_[kgen::AR_PREFILL_HIER] != nil) ? pso_gen_ar_[kgen::AR_PREFILL_HIER] : pso_fa_prefill_hier_paged_)
                      : pso_fa_prefill_hier_mtp_;
    if (pso == pso_gen_ar_[kgen::AR_PREFILL_HIER] && gen_ar_uses_[kgen::AR_PREFILL_HIER]++ == 0)
        std::fprintf(stderr, "[kgen] first use of the hierarchical prefill pass (M=%u)\n", fp.M);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {buf_qkv_conv_, buf_z_, buf_attn_out_, buf_split_o_});
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_}, 9);
    } else {
        bind_buffers(enc, {k_cache, v_cache}, 5);
        if (k_sb != nil) {
            bind_buffers(enc, {k_sb, v_sb}, 7);
        }
    }
    [enc dispatchThreadgroups:MTLSizeMake(gqa, static_cast<uint32_t>(num_kv_heads_) * (M_pad / 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_quest_build_bounds(
    id enc_id, const QuestParams& qp, bool is_paged, int paged_layer_idx,
    id k_cache, id k_sb, id k_bounds
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = is_paged ? pso_quest_build_bounds_paged_ : pso_quest_build_bounds_flat_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)k_bounds offset:0 atIndex:0];
    [enc setBytes:&qp length:sizeof(qp) atIndex:1];
    if (is_paged) {
        bind_buffers(enc, {states_[paged_layer_idx].buf_slab_table, buf_kv_page_table_}, 4);
    } else {
        [enc setBuffer:(id<MTLBuffer>)k_cache offset:0 atIndex:2];
        if (k_sb != nil) {
            [enc setBuffer:(id<MTLBuffer>)k_sb offset:0 atIndex:3];
        }
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, qp.end_page - qp.start_page, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_full_attn_layer(
    id enc_id, const LayerWeights& lw, id k_cache, id v_cache, uint32_t M, int start_pos,
    id k_sb, id v_sb, bool skip_input_norm, const TensorView* next_norm, id dual_out_f32,
    id k_bounds, int* quest_built_pages, bool is_mtp, bool use_tree_buf, int paged_layer_idx
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool is_paged = (paged_layer_idx >= 0);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // Input RMSNorm, unless the previous layer's down_proj reduce already applied it.
    if (!skip_input_norm) {
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const bool gen_fa = (pso_gen_attn_[0] != nil) && (M == 8u) && !is_mtp && is_paged && (kv_bits_ == 8) &&
                        (cur_mrope_buf_ == nil) && (sparse_kv_budget_ == 0) && (pso_gen_gdn_[5] != nil) && (next_norm != nullptr) &&
                        (lw.o_proj.in_dim == gen_out_k_) && (lw.o_proj.out_dim == static_cast<uint32_t>(hidden_size_));
    const bool gen_fa1 = (pso_gen_d1_[0] != nil) && (pso_gen_attn_[3] != nil) && (M == 1u) && !is_mtp && is_paged && (kv_bits_ == 8) &&
                         (cur_mrope_buf_ == nil) && (sparse_kv_budget_ == 0) && (next_norm != nullptr) &&
                         (lw.o_proj.in_dim == gen_out_k_) && (lw.o_proj.out_dim == static_cast<uint32_t>(hidden_size_));
    gen_fa_active_ = gen_fa || gen_fa1;
    if (gen_fa1 && gen_d1_uses_[1]++ == 0) std::fprintf(stderr, "[gen-d1] first use (attention layer)\n");
    // Q with gate, K and V projections, dispatched together.
    if (gen_fa) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_attn_[0]];
        bind_buffers(enc, {lw.q_proj.w, lw.q_proj.s, lw.q_proj.b, lw.k_proj.w, lw.k_proj.s, lw.k_proj.b, lw.v_proj.w, lw.v_proj.s,
                           lw.v_proj.b, buf_normed_, buf_qkv_, buf_k_, buf_v_});
        [enc dispatchThreadgroups:MTLSizeMake((lw.q_proj.out_dim + lw.k_proj.out_dim + lw.v_proj.out_dim) / 32u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (gen_fa1) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[2]];
        bind_buffers(enc, {lw.q_proj.w, lw.q_proj.s, lw.q_proj.b, buf_normed_, buf_qkv_});
        [enc dispatchThreadgroups:MTLSizeMake(lw.q_proj.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[3]];
        bind_buffers(enc, {lw.k_proj.w, lw.k_proj.s, lw.k_proj.b, buf_normed_, buf_k_});
        [enc dispatchThreadgroups:MTLSizeMake(lw.k_proj.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        bind_buffers(enc, {lw.v_proj.w, lw.v_proj.s, lw.v_proj.b, buf_normed_, buf_v_});
        [enc dispatchThreadgroups:MTLSizeMake(lw.v_proj.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
    qmm(lw.q_proj, buf_normed_, 0, buf_qkv_, 0, false);
    qmm(lw.k_proj, buf_normed_, 0, buf_k_,   0, false);
    qmm(lw.v_proj, buf_normed_, 0, buf_v_,   0, false);
    }
    barrier();
    enc = prof_mark(enc, "fa.attn");

    uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
    bool use_vsplit = ((M <= 8u || (cur_tree_.is_tree != 0u && M <= 16u)) && kv_len >= 128u && head_dim_ == 256 && (num_heads_ % num_kv_heads_ == 0));
    bool use_gqa6 = use_vsplit && (num_heads_ == num_kv_heads_ * 6) && (kv_len >= 1024u);
    // Past 2560 tokens the MTP drafter attends to 128 sink tokens and the 2048 most recent. This affects
    // drafts only: the target layers stay dense or use the configured Quest budget.
    uint32_t win_sink   = (is_mtp && kv_len > 2560u) ? 128u : 0u;
    uint32_t win_recent = (is_mtp && kv_len > 2560u) ? 2048u : 0u;
    uint32_t total_pages = ceil_div(kv_len, QUEST_PAGE_SIZE);
    uint32_t budget_pages = (sparse_kv_budget_ > 0)
        ? std::clamp<uint32_t>(static_cast<uint32_t>(sparse_kv_budget_) / QUEST_PAGE_SIZE,
                               QUEST_SINK_PAGES + QUEST_RECENT_PAGES + 16u, QUEST_MAX_ACTIVE_PAGES)
        : 0u;
    bool use_quest = (!is_mtp) && use_gqa6 && (sparse_kv_budget_ > 0) && (k_bounds != nil) && (quest_built_pages != nullptr) &&
                     (total_pages > budget_pages + 64u) && (total_pages <= QUEST_SCORE_STRIDE);
    FullAttnParams fp{
        M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
        static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
        static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
        1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
        win_sink, win_recent
    };

    const bool is_tree = (cur_tree_.is_tree != 0u);
    const uint32_t M_pad = (M + 63u) & ~63u;
    const bool use_hier = (!is_tree) &&
                          (M >= HIER_MIN_M) &&
                          (M <= 1024u) &&
                          (head_dim_ == 256) && (start_pos >= 1024) && (num_heads_ % num_kv_heads_ == 0) &&
                          (static_cast<size_t>(M_pad) * num_heads_ * head_dim_ * 2u <= [(id<MTLBuffer>)buf_qkv_conv_ length]) &&
                          (static_cast<size_t>(M) * num_heads_ * head_dim_ * 4u <= [(id<MTLBuffer>)buf_split_o_ length]);
    if (is_paged) {
        use_kv_slab_resources(enc, paged_layer_idx, /*write=*/true);
    }
    const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : (is_tree ? 2u : 0u);
    encode_fa_q_prep(enc, lw.q_norm, fp, use_hier, pos_mode, use_tree_buf);
    encode_fa_kv_prep(enc, lw.k_norm, fp, is_paged, paged_layer_idx, k_cache, v_cache, k_sb, v_sb, pos_mode, use_tree_buf);
    barrier();

    if (use_hier) {
        encode_fa_prefill_hier(enc, fp, is_paged, paged_layer_idx, k_cache, v_cache, k_sb, v_sb);
    } else {
        if (use_quest) {
            uint32_t recent_start_page = total_pages - QUEST_RECENT_PAGES;
            QuestParams qp{
                kv_len, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_), M,
                static_cast<uint32_t>(*quest_built_pages), recent_start_page, total_pages,
                QUEST_SINK_PAGES, recent_start_page, budget_pages, QUEST_MAX_ACTIVE_PAGES, QUEST_SCORE_STRIDE
            };
            if (qp.end_page > qp.start_page) {
                encode_quest_build_bounds(enc, qp, is_paged, paged_layer_idx, k_cache, k_sb, k_bounds);
                barrier();
                *quest_built_pages = static_cast<int>(qp.end_page);
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_score_pages_];
            bind_buffers(enc, {buf_q_, k_bounds, buf_quest_scores_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 16, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_select_topk_];
            bind_buffers(enc, {buf_quest_scores_, buf_quest_pages_, buf_quest_counts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        const uint32_t win_sz = (win_recent > 0u) ? win_recent : 0u;
        encode_unified_attn(enc, buf_q_, k_cache, v_cache, k_sb, v_sb,
                            buf_z_, buf_attn_out_, M, start_pos, kv_len,
                            is_mtp, is_tree, use_tree_buf,
                            use_quest, budget_pages, win_sink, win_sz, /*out_f16=*/true, paged_layer_idx);
    }
    barrier();

    enc = prof_mark(enc, "fa.out");
    const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
    gen_fa_active_ = false;
    if (gen_fa1) {
        encode_gen_d1_outproj(enc, lw.o_proj, buf_attn_out_, pan);
    } else if (gen_fa) {
        const uint32_t Hh = static_cast<uint32_t>(hidden_size_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[5]];
        bind_buffers(enc, {lw.o_proj.w, lw.o_proj.s, lw.o_proj.b, buf_attn_out_, buf_sk_part_});
        { QmmSkParams sp{M, Hh, lw.o_proj.in_dim, 1u, 2u}; [enc setBytes:&sp length:sizeof(sp) atIndex:6]; }
        [enc dispatchThreadgroups:MTLSizeMake(Hh / 32u, 1, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[6]];
        bind_buffers(enc, {buf_sk_part_, buf_hidden_, buf_sk_part_sq_});
        [enc dispatchThreadgroups:MTLSizeMake(Hh / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[7]];
        bind_buffers(enc, {buf_hidden_, pan, buf_sk_part_sq_, buf_normed_});
        { const struct { uint32_t N; float eps; } nr{Hh, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
        [enc dispatchThreadgroups:MTLSizeMake(Hh / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
    } else if (M >= 1u && M <= 8u && lw.o_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.o_proj.in_dim >= 6144u) {
        // o_proj with its split-K reduce, residual add and the post-attention norm in one pass.
        encode_qmm_q4_f16x_and_norm(enc, lw.o_proj, buf_attn_out_, 0, buf_hidden_, 0, M, pan, buf_normed_);
    } else {
        qmm(lw.o_proj, buf_attn_out_, 0, buf_hidden_, 0, true);
        barrier();

        // Post-attention RMSNorm
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {buf_hidden_, pan, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    enc = prof_mark(enc, "fa.mlp");
    encode_mlp_q4(enc, lw, M, next_norm, dual_out_f32);
    if (prof_cb_ != nil) prof_cur_enc_ = enc;
}

void Qwen38Model::encode_chunk(
    id enc_id, int M_int, int start_pos, bool compute_logits, bool compute_argmax,
    bool verify_all_logits, bool record_gdn, float compact_margin, bool use_tree_buf,
    int df_cap_src_row, int df_cap_n_rows, float repeat_penalty
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    struct ProfExit { Qwen38Model* m; id<MTLComputeCommandEncoder> __strong* e; ~ProfExit() { if (m->prof_cb_ != nil) m->prof_cur_enc_ = *e; } } prof_exit{this, &enc};
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto bind_tree = [&](uint32_t idx) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:idx];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:idx];
    };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // 1. Embedding lookup
    {
        if (!use_cpu_embed_) {
            EmbedParams ep{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
            bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_token_ids_, buf_hidden_});
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (cur_vis_count_ > 0 && cur_vis_emb_buf_ != nil && cur_vis_rows_buf_ != nil) {
            ScatterEmbedParams sp{cur_vis_count_, static_cast<uint32_t>(hidden_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scatter_embeds_];
            bind_buffers(enc, {{cur_vis_emb_buf_, cur_vis_emb_off_}, {cur_vis_rows_buf_, cur_vis_rows_off_},
                               buf_hidden_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, cur_vis_count_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    // 2. Layers. For M = 1..8 each split-K reduce also applies the residual add and the next RMSNorm.
    const bool mlp_can_fuse_norm = (ane_share_ && ane_share_->shared_count() == num_layers_) ||
                                   (intermediate_size_ >= 6144);
    const bool fuse_decode_norms = (M >= 1u && M <= 8u) && mlp_can_fuse_norm;
    const bool fuse_final_dual   = (verify_all_logits && M >= 2u && M <= 8u && fuse_decode_norms);
    const bool fuse_final_m1     = (M == 1u && !verify_all_logits && !mtp_loaded_ && compute_logits && fuse_decode_norms);
    const bool use_r7 = (M <= 8u);
    const int prev_rec_slot = rec_slot_;
    const int cur_rec_slot  = 1 - rec_slot_;
    const bool use_tree_wy_m8 = record_gdn && (M >= 1u && M <= 8u) &&
                                (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) &&
                                (buf_rec_wy_k_[cur_rec_slot] != nil) &&
                                (!use_tree_buf || buf_gdn_tree_wy_params_ != nil) &&
                                (pso_gdn_tree_wy_verify_m8_ != nil) && (pso_gdn_tree_wy_commit_ != nil);
    PathReplayParams lazy_pr{};
    if (record_gdn && pending_replay_m_ > 0) {
        if (use_tree_wy_m8 || rec_slot_used_wy_[prev_rec_slot]) {
            // Commit the pending tokens here when this round or the previous one uses Tree-WY. Otherwise the
            // replay is folded into this round's GDN kernels through lazy_pr.
            encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
        } else {
            lazy_pr.len = static_cast<uint32_t>(pending_replay_m_);
            for (uint32_t j = 0; j < lazy_pr.len; ++j) lazy_pr.path[j] = pending_path_[j];
        }
    }
    TreeParams lin_tp{};
    GdnTreeWyParams wy_lin_p{};
    if (use_tree_wy_m8) {
        lin_tp.is_tree = 0u;
        lin_tp.n_nodes = M;
        for (uint32_t t = 0; t < 16u; ++t) lin_tp.parent[t] = static_cast<int32_t>(t) - 1;
        wy_lin_p.M        = M;
        wy_lin_p.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
        wy_lin_p.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
        wy_lin_p.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
        wy_lin_p.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
        wy_lin_p.v_stride = static_cast<uint32_t>(lin_conv_dim_);
        wy_lin_p.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
        wy_lin_p.slot_base = 0u;
        wy_lin_p.out_base  = 0u;
        for (uint32_t t = 0; t < 8u; ++t) {
            wy_lin_p.parent[t] = (cur_tree_.is_tree != 0u) ? cur_tree_.parent[t] : (static_cast<int32_t>(t) - 1);
            wy_lin_p.mask[t]   = 0u; // the kernel builds the masks from parent[]
        }
    }
    for (int i = 0; i < num_layers_; ++i) {
        const LayerWeights& lw = layers_[i];
        LayerState& st = states_[i];
        const bool skip_in_norm = fuse_decode_norms && (i > 0);
        const bool is_last_layer = (i + 1 == num_layers_);
        const TensorView* next_in_norm = fuse_decode_norms
            ? (!is_last_layer ? &layers_[i + 1].input_norm
                              : ((fuse_final_dual || fuse_final_m1) ? &final_norm_ : nullptr))
            : nullptr;
        id dual_f32 = (is_last_layer && fuse_final_dual && mtp_loaded_) ? buf_mtp_verify_hid_ : nil;

        if (!lw.is_linear) {
            enc = prof_mark(enc, "fa.proj");
            encode_full_attn_layer(enc, lw, nil, nil, M, start_pos, nil, nil,
                                   skip_in_norm, next_in_norm, dual_f32, st.k_bounds, &st.quest_built_pages,
                                   /*is_mtp=*/false, use_tree_buf, /*paged_layer_idx=*/i);
            if (prof_cb_ != nil) enc = prof_cur_enc_;
            if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
                int df_slot = dflash_->target_capture_slot(i);
                if (df_slot >= 0) {
                    enc = prof_mark(enc, "dfcap");
                    encode_dflash_capture(enc, buf_hidden_, df_cap_src_row, 0, df_cap_n_rows, df_slot);
                    if (is_last_layer) barrier();
                }
            }
            continue;
        }

        enc = prof_mark(enc, "gdn.proj");
        // Input RMSNorm, unless the previous layer's down_proj reduce already applied it.
        if (!skip_in_norm) {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        id qkv_dst = record_gdn ? rec_qkv_[cur_rec_slot][i] : buf_qkv_;
        const bool gen_gdn = (pso_gen_gdn_[0] != nil) && use_tree_wy_m8 && (M == 8u) && fuse_decode_norms;
        const bool gen_d1 = (pso_gen_d1_[0] != nil) && (M == 1u) && !record_gdn && (cur_tree_.is_tree == 0u) && use_r7 && fuse_decode_norms;
        if (gen_d1 && gen_d1_uses_[0]++ == 0) std::fprintf(stderr, "[gen-d1] first use (recurrent layer)\n");
        if (gen_gdn && gen_gdn_uses_++ == 0) std::fprintf(stderr, "[gen-gdn] first use\n");
        id a_dst   = record_gdn ? rec_a_[cur_rec_slot][i]   : buf_a_;
        id b_dst   = record_gdn ? rec_b_[cur_rec_slot][i]   : buf_b_;

        if (gen_d1) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[0]];
            bind_buffers(enc, {lw.in_proj_qkv.w, lw.in_proj_qkv.s, lw.in_proj_qkv.b, buf_normed_, qkv_dst});
            [enc dispatchThreadgroups:MTLSizeMake(lw.in_proj_qkv.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[1]];
            bind_buffers(enc, {lw.in_proj_z.w, lw.in_proj_z.s, lw.in_proj_z.b, buf_normed_, buf_z_});
            [enc dispatchThreadgroups:MTLSizeMake(lw.in_proj_z.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_d1_[4]];
            bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s, lw.in_proj_b.b,
                               buf_normed_, a_dst, b_dst});
            { QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u}; [enc setBytes:&qp length:sizeof(qp) atIndex:9]; }
            [enc dispatchThreadgroups:MTLSizeMake(2u * lw.in_proj_a.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (gen_gdn) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[0]];
            bind_buffers(enc, {lw.in_proj_qkv.w, lw.in_proj_qkv.s, lw.in_proj_qkv.b, lw.in_proj_z.w, lw.in_proj_z.s, lw.in_proj_z.b,
                               buf_normed_, qkv_dst, buf_z_});
            [enc dispatchThreadgroups:MTLSizeMake((lw.in_proj_qkv.out_dim + lw.in_proj_z.out_dim) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[1]];
            bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s, lw.in_proj_b.b,
                               buf_normed_, a_dst, b_dst});
            [enc dispatchThreadgroups:MTLSizeMake(2u * lw.in_proj_a.out_dim / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
        qmm(lw.in_proj_qkv, buf_normed_, 0, qkv_dst, 0, false);
        qmm(lw.in_proj_z,   buf_normed_, 0, buf_z_,  0, false);
        if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
            QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
            bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                               lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
            QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(pso_gen_ab16_ != nil ? pso_gen_ab16_ : pso_qmm_q4_in_proj_ab16_f16x_)];
            bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                               lw.in_proj_b.b, buf_normed_, a_dst, b_dst});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            qmm(lw.in_proj_b,   buf_normed_, 0, b_dst,   0, false);
            qmm(lw.in_proj_a,   buf_normed_, 0, a_dst,   0, false);
        }
        }
        barrier();

        const bool is_tree = (cur_tree_.is_tree != 0u);
        const size_t val_f16_bytes = static_cast<size_t>(M) * lin_num_v_heads_ * lin_head_v_dim_ * sizeof(uint16_t);
        const size_t y_f16_off     = (val_f16_bytes + 255ull) & ~255ull;
        const bool use_gdn_f16     = !record_gdn && !is_tree && !use_r7 && (M > 8u) &&
                                     (lin_head_k_dim_ == 128 && lin_head_v_dim_ == 128) &&
                                     (y_f16_off + val_f16_bytes <= [(id<MTLBuffer>)buf_qkv_conv_ length]);

        const int lin_idx = lin_layer_index_[static_cast<size_t>(i)];
        enc = prof_mark(enc, "gdn.prework");
        {
            GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                             static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
            if (use_tree_wy_m8) {
                // Tree-WY prework: does not modify st.conv_state; writes K into buf_rec_wy_k_[cur_rec_slot].
                const size_t wy_k_off = static_cast<size_t>(lin_idx) * rec_wy_k_stride_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(gen_gdn ? pso_gen_gdn_[2] : pso_gdn_prework_tree_)];
                bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_,
                                   {buf_rec_wy_k_[cur_rec_slot], wy_k_off}, a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_,
                                   buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                if (is_tree) bind_tree(14u);
                else         [enc setBytes:&lin_tp length:sizeof(lin_tp) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (record_gdn) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_lazy_];
                bind_buffers(enc, {rec_qkv_[prev_rec_slot][i], qkv_dst, lw.conv1d_w, st.conv_state, buf_qkv_conv_,
                                   buf_q_, buf_k_, rec_a_[prev_rec_slot][i], rec_b_[prev_rec_slot][i], a_dst, b_dst,
                                   lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:15];
                [enc setBytes:&lazy_pr length:sizeof(lazy_pr) atIndex:16];
                if (use_tree_buf && is_tree) bind_tree(17u);
                else                         [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (is_tree) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_];
                bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_, buf_k_,
                                   a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                bind_tree(14u);
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (use_r7) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(gen_d1 ? pso_gen_d1_[9] : pso_gdn_prework_fused_)];
                bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_, buf_k_,
                                   a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_, buf_beta_});
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                // Prefill prework (qwen_gdn_prework_unified): conv1d with SiLU, Q/K RMSNorm and gates, FP16 or FP32.
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_gdn_f16 ? pso_gdn_conv_qknorm_gates_pf_f16_ : pso_gdn_conv_qknorm_gates_pf_)];
                bind_buffers(enc, {qkv_dst, lw.conv1d_w, st.conv_state});
                bind_buffers(enc, {buf_qkv_conv_, buf_q_, buf_k_, a_dst, b_dst, lw.A_log, lw.dt_bias, buf_g_,
                                   buf_beta_}, 4);
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, ceil_div(M, 8u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                GdnConvParams cp{M, static_cast<uint32_t>(lin_conv_dim_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_conv_upd_];
                bind_buffers(enc, {qkv_dst, st.conv_state});
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(lin_conv_dim_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (!use_gdn_f16) {
                    // The FP32 recurrence writes buf_attn_out_, which aliases buf_qkv_ at heap offset 0.
                    barrier();
                }
            }
        }

        enc = prof_mark(enc, "gdn.rec");
        {
            const bool use_wy_prefill = (!record_gdn && !is_tree && use_gdn_f16 && M >= 128u &&
                                         lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                         pso_gdn_wy_chunk_factor_ != nil && pso_gdn_wy_chunk_recurrence_ != nil);
            if (use_tree_wy_m8) {
                const size_t wy_k_off = static_cast<size_t>(lin_idx) * rec_wy_k_stride_;
                const size_t wy_u_off = static_cast<size_t>(lin_idx) * rec_wy_u_stride_;
                const size_t wy_g_off = static_cast<size_t>(lin_idx) * rec_wy_gamma_stride_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(gen_gdn ? pso_gen_gdn_[3] : pso_gdn_tree_wy_verify_m8_)];
                bind_buffers(enc, {buf_q_, {buf_rec_wy_k_[cur_rec_slot], wy_k_off}, buf_qkv_conv_, buf_g_, buf_beta_,
                                   st.ssm_state, buf_attn_out_, {buf_rec_wy_u_[cur_rec_slot], wy_u_off},
                                   {buf_rec_wy_gamma_[cur_rec_slot], wy_g_off}});
                if (use_tree_buf && is_tree) {
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_tree_wy_params_ offset:0 atIndex:9];
                } else {
                    [enc setBytes:&wy_lin_p length:sizeof(wy_lin_p) atIndex:9];
                }
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                      static_cast<uint32_t>(lin_num_v_heads_), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (use_wy_prefill) {
                const uint32_t num_chunks = ceil_div(M, 64u);
                ensure_gdn_wy_scratch(num_chunks);
                const uint32_t sr_salt = (++gdn_sr_step_) * 0x9E3779B9u ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
                const GdnWyParams wp{
                    M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                    static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                    num_chunks, sr_salt, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_factor_];
                bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_,
                                   {buf_gdn_wy_scratch_, gdn_wy_off_W_}, {buf_gdn_wy_scratch_, gdn_wy_off_Utilde_},
                                   {buf_gdn_wy_scratch_, gdn_wy_off_M_}, {buf_gdn_wy_scratch_, gdn_wy_off_decay_}});
                [enc setBytes:&wp length:sizeof(wp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(lin_num_v_heads_), num_chunks, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_recurrence_];
                bind_buffers(enc, {buf_q_, buf_k_, {buf_gdn_wy_scratch_, gdn_wy_off_W_},
                                   {buf_gdn_wy_scratch_, gdn_wy_off_Utilde_}, {buf_gdn_wy_scratch_, gdn_wy_off_M_},
                                   {buf_gdn_wy_scratch_, gdn_wy_off_decay_}, st.ssm_state, {buf_qkv_conv_, y_f16_off},
                                   st.ssm_state});
                [enc setBytes:&wp length:sizeof(wp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                      static_cast<uint32_t>(lin_num_v_heads_), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                                static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                                static_cast<uint32_t>(lin_conv_dim_)};
                if (record_gdn) {
                    id rec_pso = is_tree
                        ? ((cur_tree_.pad0 <= 1u) ? pso_gdn_rec_tree_lazy_s1_
                                                  : ((cur_tree_.pad0 == 2u) ? pso_gdn_rec_tree_lazy_s2_ : pso_gdn_rec_tree_lazy_))
                        : pso_gdn_rec_lazy_;
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)rec_pso];
                    bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, st.ssm_state, buf_attn_out_});
                    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                    [enc setBytes:&lazy_pr length:sizeof(lazy_pr) atIndex:8];
                    if (is_tree) bind_tree(9u);
                } else {
                    id rec_pso = gen_d1 ? pso_gen_d1_[10] : (use_gdn_f16 ? pso_gdn_rec_f16_ : (is_tree ? pso_gdn_rec_tree_ : pso_gdn_rec_));
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)rec_pso];
                    bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, st.ssm_state});
                    if (use_gdn_f16) [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:6];
                    else             [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
                    if (is_tree) bind_tree(9u);
                }
                [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();
            }
        }

        enc = prof_mark(enc, "gdn.norm");
        {
            GdnNormParams np{M, static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_head_v_dim_), rms_eps_};
            if (use_gdn_f16) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_in_];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:0];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(gen_d1 ? pso_gen_d1_[11] : (gen_gdn ? pso_gen_gdn_[4] : pso_gdn_norm_f16_))];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
            }
            bind_buffers(enc, {buf_z_, lw.gdn_norm, buf_gdn_normed_}, 1);
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(lin_num_v_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier();
        }

        enc = prof_mark(enc, "gdn.out");
        const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
        if (gen_d1) {
            encode_gen_d1_outproj(enc, lw.out_proj, buf_gdn_normed_, pan);
        } else if (gen_gdn) {
            const uint32_t Hh = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[5]];
            bind_buffers(enc, {lw.out_proj.w, lw.out_proj.s, lw.out_proj.b, buf_gdn_normed_, buf_sk_part_});
            { QmmSkParams sp{M, Hh, lw.out_proj.in_dim, 1u, 2u}; [enc setBytes:&sp length:sizeof(sp) atIndex:6]; }
            [enc dispatchThreadgroups:MTLSizeMake(Hh / 32u, 1, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[6]];
            bind_buffers(enc, {buf_sk_part_, buf_hidden_, buf_sk_part_sq_});
            [enc dispatchThreadgroups:MTLSizeMake(Hh / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_gdn_[7]];
            bind_buffers(enc, {buf_hidden_, pan, buf_sk_part_sq_, buf_normed_});
            { const struct { uint32_t N; float eps; } nr{Hh, rms_eps_}; [enc setBytes:&nr length:sizeof(nr) atIndex:4]; }
            [enc dispatchThreadgroups:MTLSizeMake(Hh / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else if (fuse_decode_norms && lw.out_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.out_proj.in_dim >= 6144u) {
            // out_proj with its split-K reduce, residual add and the post-attention norm in one pass.
            encode_qmm_q4_f16x_and_norm(enc, lw.out_proj, buf_gdn_normed_, 0, buf_hidden_, 0, M, pan, buf_normed_);
        } else {
            qmm(lw.out_proj, buf_gdn_normed_, 0, buf_hidden_, 0, true);
            barrier();

            // Post-attention RMSNorm
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {buf_hidden_, pan, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        enc = prof_mark(enc, "mlp");
        encode_mlp_q4(enc, lw, M, next_in_norm, dual_f32);
        if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
            int df_slot = dflash_->target_capture_slot(i);
            if (df_slot >= 0) {
                enc = prof_mark(enc, "dfcap");
                encode_dflash_capture(enc, buf_hidden_, df_cap_src_row, 0, df_cap_n_rows, df_slot);
                if (is_last_layer) barrier();
            }
        }
    }
    if (record_gdn) {
        rec_slot_used_wy_[cur_rec_slot] = use_tree_wy_m8;
        rec_slot_ = cur_rec_slot;
        pending_replay_m_ = 0;
    }

    enc = prof_mark(enc, "head");
    // 3. Final RMSNorm and lm_head.
    if (verify_all_logits) {
        const uint32_t V = static_cast<uint32_t>(vocab_size_);
        uint32_t n_tg_am = 128u;
        bool fused_lmh_max = false;
        bool gen_head = false;
        if (M >= 2u && M <= 8u) {
            if (!fuse_final_dual) {
                NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
                if (mtp_loaded_) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
                    bind_buffers(enc, {buf_hidden_, final_norm_, buf_mtp_verify_hid_});
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                    bind_buffers(enc, {buf_hidden_, final_norm_, buf_normed_});
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            }
            // buf_normed_ (FP16) is valid here, and buf_mtp_verify_hid_ (FP32) when mtp_loaded_.
            if (compute_argmax || compact_margin > 0.0f) {
                const uint32_t skip_logits = (compute_argmax && compact_margin == 0.0f) ? 1u : 0u;
                QmmParams qp{M, lm_head_.out_dim, lm_head_.in_dim, skip_logits};
                n_tg_am = ceil_div(lm_head_.out_dim, 32u);
                const bool lmh_a16 = q4_is_aligned16(lm_head_);
                gen_head = (pso_gen_attn_[1] != nil) && (M == 8u) && compute_argmax && (compact_margin == 0.0f);
                if (gen_head && gen_head_uses_++ == 0) std::fprintf(stderr, "[gen-attn] first use (vocabulary projection)\n");
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(gen_head ? pso_gen_attn_[1]
                    : (lmh_a16 ? pso_mma_lmhead_max_f16x_a16_ : pso_mma_lmhead_max_f16x_))];
                bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_mtp_logits_,
                                   buf_argmax_parts_});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                fused_lmh_max = true;
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_mtp_logits_, 0, M, false);
            }
        } else {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            if (mtp_loaded_) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
                bind_buffers(enc, {buf_hidden_, final_norm_, buf_mtp_verify_hid_});
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                bind_buffers(enc, {buf_hidden_, final_norm_, buf_normed_});
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_mtp_logits_, 0, M, false);
        }
        if (compute_argmax) {
            barrier();
            if (!fused_lmh_max) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
                bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_});
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(gen_head ? pso_gen_attn_[2] : pso_argmax2_)];
            bind_buffers(enc, {buf_argmax_parts_, buf_mtp_argmax_});
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (compact_margin > 0.0f) {
            // Compact the candidates within compact_margin of each row's maximum, on the GPU.
            barrier();
            if (!fused_lmh_max) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
                bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_});
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            VerifyCompactParams vcp{V, n_tg_am, MAX_VERIFY_CANDS, compact_margin, repeat_penalty};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_max2_];
            bind_buffers(enc, {buf_argmax_parts_, buf_verify_row_max_, buf_verify_cnt_});
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            uint32_t n_tg_comp = 128u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_compact_];
            bind_buffers(enc, {buf_mtp_logits_, buf_verify_row_max_, buf_verify_cands_, buf_verify_cnt_});
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_comp, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    if (mtp_loaded_) {
        // Final-norm all M target rows into buf_mtp_in_hid_. When start_pos > 0 they start at row 1 and row 0
        // holds the previous chunk's buf_mtp_last_hid_, the hidden that MTP KV priming pairs with token 0.
        size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(float);
        size_t dst_off = (start_pos > 0) ? row_bytes : 0;
        if (start_pos > 0) {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {buf_mtp_last_hid_, buf_mtp_in_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
            bind_buffers(enc, {buf_hidden_, final_norm_, {buf_mtp_in_hid_, dst_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        // Save the last row in buf_mtp_last_hid_ for the next chunk or the first MTP seed.
        size_t last_hid_off = dst_off + static_cast<size_t>(M - 1u) * row_bytes;
        {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {{buf_mtp_in_hid_, last_hid_off}, buf_mtp_last_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        if (compute_logits) {
            // At the end of prefill the lm_head runs on the last row only.
            size_t last_off = static_cast<size_t>(M - 1u) * row_bytes;
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{buf_hidden_, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (compute_argmax) {
                QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
                uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)((pso_gen_d1_[7] != nil) ? pso_gen_d1_[7] : (q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_))];
                bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)((pso_gen_d1_[8] != nil) ? pso_gen_d1_[8] : pso_argmax2_)];
                bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
            }
            barrier();
        }

        // Fill the MTP KV cache: each token is paired with the target hidden of the token before it.
        if (start_pos == 0 && M > 1u) {
            encode_mtp_kv_prime(enc, buf_token_ids_, sizeof(int), buf_mtp_in_hid_, 0, static_cast<int>(M - 1u), 0);
        } else if (start_pos > 0) {
            const size_t saved_off = cur_mrope_off_;
            if (cur_mrope_buf_ != nil && cur_mrope_off_ >= 3u * sizeof(int)) {
                cur_mrope_off_ -= 3u * sizeof(int);
            }
            encode_mtp_kv_prime(enc, buf_token_ids_, 0, buf_mtp_in_hid_, 0, static_cast<int>(M), start_pos - 1);
            cur_mrope_off_ = saved_off;
        }
        return;
    }

    if (compute_logits) {
        if (!fuse_final_m1) {
            size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {{buf_hidden_, last_off}, final_norm_, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        if (compute_argmax) {
            QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
            uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)((pso_gen_d1_[7] != nil) ? pso_gen_d1_[7] : (q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_))];
            bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_logits_, buf_argmax_parts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)((pso_gen_d1_[8] != nil) ? pso_gen_d1_[8] : pso_argmax2_)];
            bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
        }
    }

    if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
        barrier();
        if (cur_mrope_buf_ != nil) {
            const int* chunk_pos3d = reinterpret_cast<const int*>(
                static_cast<const uint8_t*>([(id<MTLBuffer>)cur_mrope_buf_ contents]) + cur_mrope_off_);
            encode_dflash_context_commit_mrope(
                enc, 0, df_cap_n_rows, start_pos + df_cap_src_row,
                chunk_pos3d + static_cast<size_t>(df_cap_src_row) * 3,
                cur_chunk_end_rope_delta_);
        } else {
            encode_dflash_context_commit(enc, 0, df_cap_n_rows, start_pos + df_cap_src_row);
        }
    }
}

void Qwen38Model::encode_mtp_kv_prime(
    id enc_id, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off, int M_int, int start_pos
) {
    // Fills the MTP KV cache for prefilled tokens. The MTP has one layer and forward() resets mtp_seeded_, so
    // these rows only need mtp_k_cache_ and mtp_v_cache_ (fc, input_norm, k_proj, v_proj, fa_kv_prep).
    // q_proj, attention, o_proj and the MLP are not run.
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    {
        MtpConcatParams cp{M, static_cast<uint32_t>(hidden_size_), rms_eps_, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_f16_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, {tok_buf, tok_off}, {hid_buf, hid_off},
                           mtp_.pre_fc_norm_embedding, mtp_.pre_fc_norm_hidden, buf_mtp_concat_});
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, M, false);
        barrier();
    }

    const LayerWeights& lw = mtp_.layer;
    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    qmm(lw.k_proj, buf_normed_, 0, buf_k_, 0, false);
    qmm(lw.v_proj, buf_normed_, 0, buf_v_, 0, false);
    barrier();

    uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
    FullAttnParams fp{
        M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
        static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
        static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
        1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
        0u, 0u
    };
    const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : 0u;
    encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/false, -1,
                      mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_, pos_mode);
    barrier();
}

void Qwen38Model::encode_mtp_steps(
    id enc_id, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off,
    int M_int, int start_pos, bool compute_argmax_last,
    id argmax_dst_buf, size_t argmax_dst_off,
    const DraftSampleSpec* sample_spec
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // Q4 embedding and the two pre-fc norms into buf_mtp_concat_ (FP16), then mtp.fc.
    {
        MtpConcatParams cp{M, static_cast<uint32_t>(hidden_size_), rms_eps_, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_f16_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, {tok_buf, tok_off}, {hid_buf, hid_off},
                           mtp_.pre_fc_norm_embedding, mtp_.pre_fc_norm_hidden, buf_mtp_concat_});
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, M, false);
        barrier();
    }

    // The MTP full-attention layer over the MTP KV cache. For M = 2..8 without a tree, rows 0..M-2 only need
    // k_proj, v_proj and KV prep, because the MTP has one layer: q_proj, attention, o_proj and the MLP run on
    // row M-1 only. The general path clears the M-RoPE binding, because the MTP uses scalar positions.
    if (M >= 2u && M <= 8u && cur_tree_.is_tree == 0u) {
        const LayerWeights& lw = mtp_.layer;
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {buf_hidden_, lw.input_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        const size_t last_norm_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(uint16_t);
        const size_t last_hid_off  = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        encode_qmm_q4_f16x(enc, lw.q_proj, buf_normed_, last_norm_off, buf_qkv_, 0, 1u, false);
        encode_qmm_q4_f16x(enc, lw.k_proj, buf_normed_, 0, buf_k_, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.v_proj, buf_normed_, 0, buf_v_, 0, M, false);
        barrier();

        const uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
        const uint32_t q_pos  = kv_len - 1u;

        // fa_kv_prep covers all M rows [start_pos..q_pos]; fa_q_prep covers row M-1 at q_pos. One barrier follows both.
        FullAttnParams fp_kv{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };
        encode_fa_kv_prep(enc, lw.k_norm, fp_kv, /*is_paged=*/false, -1,
                          mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_, 0u);

        FullAttnParams fp{
            1u, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            q_pos, kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };
        encode_fa_q_prep(enc, lw.q_norm, fp, /*is_hier=*/false, 0u);
        barrier();

        encode_unified_attn(enc, buf_q_, mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_,
                            buf_z_, buf_attn_out_, 1u, static_cast<int>(q_pos), kv_len,
                            /*is_mtp=*/true, /*is_tree=*/false, /*use_tree_buf=*/false,
                            /*use_quest=*/false, 0u, 0u, 0u, /*out_f16=*/true);
        barrier();

        encode_qmm_q4_f16x(enc, lw.o_proj, buf_attn_out_, 0, buf_hidden_, last_hid_off, 1u, true);
        barrier();

        NormParams np1{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        bind_buffers(enc, {{buf_hidden_, last_hid_off}, lw.post_attn_norm, buf_normed_});
        [enc setBytes:&np1 length:sizeof(np1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_mlp_q4(enc, lw, 1u, nullptr, nil, last_hid_off);
    } else {
        id saved_mrope = cur_mrope_buf_;
        cur_mrope_buf_ = nil;
        encode_full_attn_layer(enc, mtp_.layer, mtp_k_cache_, mtp_v_cache_, M, start_pos, mtp_k_sb_, mtp_v_sb_,
                               false, nullptr, nil, nil, nullptr, /*is_mtp=*/true, /*use_tree_buf=*/false);
        cur_mrope_buf_ = saved_mrope;
    }

    // Final MTP norm of the last row: FP32 into buf_mtp_seed_hid_, FP16 into buf_normed_ for the draft lm_head.
    {
        size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
        bind_buffers(enc, {{buf_hidden_, last_off}, mtp_.norm, buf_mtp_seed_hid_});
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
        barrier();
    }

    if (compute_argmax_last) {
        Q4Weight draft_head = lm_head_;
        uint32_t V = draft_vocab_size_;
        draft_head.out_dim = V;
        encode_qmm_q4_f16x(enc, draft_head, buf_normed_, 0, buf_logits_, 0, 1u, false);
        barrier();
        uint32_t n_tg = 128u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
        bind_buffers(enc, {buf_logits_, buf_argmax_parts_});
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        id dst_b = (argmax_dst_buf != nil) ? argmax_dst_buf : buf_argmax_out_;
        size_t dst_o = (argmax_dst_buf != nil) ? argmax_dst_off : 0;
        if (sample_spec != nullptr && sample_spec->temp > 0.0f && sample_spec->dist_buf != nil) {
            // Sample the draft token on the GPU, with top-k and top-p truncation.
            DraftSampleParams dsp{
                V, n_tg, 1.0f / sample_spec->temp, 14.0f * sample_spec->temp,
                static_cast<uint32_t>(sample_spec->seed & 0xFFFFFFFFull),
                static_cast<uint32_t>(sample_spec->seed >> 32),
                static_cast<uint32_t>(std::max(0, sample_spec->top_k)),
                sample_spec->top_p
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_];
            bind_buffers(enc, {buf_logits_, buf_argmax_parts_, {dst_b, dst_o},
                               {sample_spec->dist_buf, sample_spec->dist_off}});
            [enc setBytes:&dsp length:sizeof(dsp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_, {dst_b, dst_o}});
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
    }
}

Qwen38Model::TreeParams Qwen38Model::make_tree_params(const int* parents, int n_nodes, uint32_t mask_base_pos) {
    TreeParams tp{};
    if (n_nodes <= 0 || n_nodes > 16) {
        throw std::runtime_error("make_tree_params: n_nodes out of range [1..16]");
    }
    tp.is_tree = 1u;
    tp.n_nodes = static_cast<uint32_t>(n_nodes);
    tp.mask_base_pos = mask_base_pos;
    int rem_child[16] = {};
    bool needs_save[16] = {};
    for (int t = 0; t < n_nodes; ++t) {
        tp.parent[t] = parents[t];
        tp.gdn_load[t] = -1;
        tp.gdn_save[t] = -1;
        if (parents[t] < 0) {
            tp.depth[t] = 0u;
            tp.mask[t] = (1u << t);
        } else {
            int p = parents[t];
            if (p >= t) {
                throw std::runtime_error("make_tree_params: non-topological parent index");
            }
            tp.depth[t] = tp.depth[p] + 1u;
            tp.mask[t] = tp.mask[p] | (1u << t);
            rem_child[p]++;
            // A parent needs a GDN checkpoint when a child does not directly follow it (forks, non-DFS order).
            if (p != t - 1) {
                needs_save[p] = true;
            }
        }
    }
    bool slot_used[4] = {};
    int slot_of[16];
    uint32_t max_slot = 0u;
    for (int t = 0; t < 16; ++t) slot_of[t] = -1;
    for (int t = 0; t < n_nodes; ++t) {
        if (t > 0) {
            int p = parents[t];
            if (p != t - 1) {
                if (slot_of[p] < 0) {
                    throw std::runtime_error("make_tree_params: missing GDN checkpoint slot for parent");
                }
                tp.gdn_load[t] = slot_of[p];
            }
            rem_child[p]--;
            if (rem_child[p] == 0 && slot_of[p] >= 0) {
                slot_used[slot_of[p]] = false;
                slot_of[p] = -1;
            }
        }
        if (needs_save[t]) {
            int s = -1;
            for (int k = 0; k < 4; ++k) {
                if (!slot_used[k]) { s = k; break; }
            }
            if (s < 0) throw std::runtime_error("Tree exceeds 4 simultaneous GDN fork checkpoints");
            slot_used[s] = true;
            slot_of[t] = s;
            tp.gdn_save[t] = s;
            max_slot = std::max(max_slot, static_cast<uint32_t>(s + 1));
        }
    }
    tp.pad0 = max_slot;
    return tp;
}

void Qwen38Model::encode_kv_compact_path(id enc_id, int pre_pos, const uint32_t* path, int len) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    PathReplayParams pr{};
    pr.len = static_cast<uint32_t>(len);
    pr.pre_pos = static_cast<uint32_t>(pre_pos);
    pr.Hkv = static_cast<uint32_t>(num_kv_heads_);
    pr.D = static_cast<uint32_t>(head_dim_);
    pr.kv_bits = static_cast<uint32_t>(kv_bits_);
    for (int j = 0; j < len; ++j) pr.path[j] = path[j];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_compact_paged_];
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) continue;
        use_kv_slab_resources(enc, i, /*write=*/true);
        bind_buffers(enc, {states_[i].buf_slab_table, buf_kv_page_table_});
        [enc setBytes:&pr length:sizeof(pr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::encode_gdn_replay_compute(id enc_id, int accepted_plus_one, const uint32_t* path) {
    if (accepted_plus_one <= 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(accepted_plus_one);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    PathReplayParams pr{};
    pr.len = M;
    for (uint32_t j = 0; j < M; ++j) pr.path[j] = (path != nullptr) ? path[j] : j;

    // The linear layers do not depend on each other here, so they are dispatched together.
    std::vector<int> lin_layers;
    lin_layers.reserve(static_cast<size_t>(num_layers_));
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) lin_layers.push_back(i);
    }
    if (lin_layers.empty()) return;

    const GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                           static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};

    // Tree-WY rank-L commit: when the verify pass kept its WY factors, the state is committed from them with
    // no recurrence replay. All linear layers are dispatched before one barrier.
    if (rec_slot_used_wy_[rec_slot_] && buf_rec_wy_k_[rec_slot_] != nil && pso_gdn_tree_wy_commit_ != nil && M <= 8u) {
        pr.pad0 = GDN_REPLAY_FLAG_CONV_STATE_ONLY;
        GdnTreeWyCommitParams cp{};
        cp.len         = M;
        cp.Hk          = static_cast<uint32_t>(lin_num_k_heads_);
        cp.Hv          = static_cast<uint32_t>(lin_num_v_heads_);
        cp.Dk          = static_cast<uint32_t>(lin_head_k_dim_);
        cp.Dv          = static_cast<uint32_t>(lin_head_v_dim_);
        cp.k_slot_base = 0u;
        cp.u_slot_base = 0u;
        const uint32_t salt_base = (++gdn_sr_step_) * 0x9E3779B9u;
        for (uint32_t j = 0; j < M; ++j) cp.path[j] = static_cast<uint16_t>(pr.path[j]);

        // conv_state update only (GDN_REPLAY_FLAG_CONV_STATE_ONLY): reads rec_qkv_, writes st.conv_state.
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_path_];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&pr length:sizeof(pr) atIndex:14];
        for (int i : lin_layers) {
            const LayerWeights& lw = layers_[i];
            const LayerState& st = states_[i];
            bind_buffers(enc, {rec_qkv_[rec_slot_][i], lw.conv1d_w, st.conv_state, st.conv_state, buf_dummy_,
                               buf_dummy_, buf_dummy_, rec_a_[rec_slot_][i], rec_b_[rec_slot_][i], lw.A_log, lw.dt_bias,
                               buf_dummy_, buf_dummy_});
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Rank-L commit: updates st.ssm_state in place, rounding stochastically to BF16 (sr_salt).
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_commit_];
        const MTLSize commit_grid = MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                static_cast<uint32_t>(lin_num_v_heads_), 1);
        for (int i : lin_layers) {
            const int lin_idx = lin_layer_index_[static_cast<size_t>(i)];
            const LayerState& st = states_[i];
            cp.sr_salt = salt_base ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
            bind_buffers(enc, {{buf_rec_wy_k_[rec_slot_], static_cast<size_t>(lin_idx) * rec_wy_k_stride_},
                               {buf_rec_wy_u_[rec_slot_], static_cast<size_t>(lin_idx) * rec_wy_u_stride_},
                               {buf_rec_wy_gamma_[rec_slot_], static_cast<size_t>(lin_idx) * rec_wy_gamma_stride_},
                               st.ssm_state, st.ssm_state});
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreadgroups:commit_grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
        return;
    }

    // Otherwise replay the recurrence, in batches of layers. GDN_REPLAY_FLAG_SKIP_Q_OUT skips the unused Q outputs.
    pr.pad0 = GDN_REPLAY_FLAG_SKIP_Q_OUT;
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t st_conv = align256(static_cast<size_t>(M) * lin_conv_dim_ * sizeof(float));
    const size_t st_q    = align256(static_cast<size_t>(M) * lin_num_k_heads_ * lin_head_k_dim_ * sizeof(float));
    const size_t st_k    = st_q;
    const size_t st_gb   = align256(static_cast<size_t>(M) * lin_num_v_heads_ * sizeof(float));
    size_t max_b = lin_layers.size();
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_qkv_conv_ length]) / std::max<size_t>(1u, st_conv));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_q_ length])        / std::max<size_t>(1u, st_q));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_k_ length])        / std::max<size_t>(1u, st_k));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_g_ length])        / std::max<size_t>(1u, st_gb));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_beta_ length])     / std::max<size_t>(1u, st_gb));
    const size_t batch_n = std::max<size_t>(1u, max_b);

    // Bit 31 of rp.C selects state-only replay: the recurrence does not write buf_attn_out_.
    const GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                          static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                          static_cast<uint32_t>(lin_conv_dim_) | 0x80000000u};

    for (size_t b0 = 0; b0 < lin_layers.size(); b0 += batch_n) {
        const size_t b1 = std::min(lin_layers.size(), b0 + batch_n);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_path_];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&pr length:sizeof(pr) atIndex:14];
        for (size_t bi = b0; bi < b1; ++bi) {
            const int i = lin_layers[bi];
            const size_t slot = bi - b0;
            const LayerWeights& lw = layers_[i];
            const LayerState& st = states_[i];
            bind_buffers(enc, {rec_qkv_[rec_slot_][i], lw.conv1d_w, st.conv_state, st.conv_state,
                               {buf_qkv_conv_, slot * st_conv}, {buf_q_, slot * st_q}, {buf_k_, slot * st_k},
                               rec_a_[rec_slot_][i], rec_b_[rec_slot_][i], lw.A_log, lw.dt_bias, {buf_g_, slot * st_gb},
                               {buf_beta_, slot * st_gb}});
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_rec_];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        for (size_t bi = b0; bi < b1; ++bi) {
            const int i = lin_layers[bi];
            const size_t slot = bi - b0;
            const LayerState& st = states_[i];
            bind_buffers(enc, {{buf_q_, slot * st_q}, {buf_k_, slot * st_k}, {buf_qkv_conv_, slot * st_conv},
                               {buf_g_, slot * st_gb}, {buf_beta_, slot * st_gb}, st.ssm_state, buf_attn_out_});
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        barrier();
    }
}

void Qwen38Model::push_history_tokens_batch(const int* tokens, size_t n, bool deduplicate_suffix) {
    if (!tokens || n == 0) return;
    token_history_.reserve(token_history_.size() + n);
    uint8_t* gpu_seen = (buf_seen_tok_mask_ != nil)
        ? reinterpret_cast<uint8_t*>([(id<MTLBuffer>)buf_seen_tok_mask_ contents]) : nullptr;
    const size_t seen_sz = seen_tok_mask_.size();
    uint32_t* rm = buf_draft_row_map_
        ? reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]) : nullptr;
    const size_t rm_sz = draft_in_map_.size();
    uint32_t* ex = (bs_enabled_ && buf_bs_extra_)
        ? reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]) : nullptr;
    const size_t ex_sz = bs_in_extra_.size();

    for (size_t i = 0; i < n; ++i) {
        const int tok = tokens[i];
        token_history_.push_back(tok);
        if (tok < 0) continue;
        const uint32_t utok = static_cast<uint32_t>(tok);
        if (utok < seen_sz) {
            seen_tok_mask_[utok] = 1u;
            if (gpu_seen) gpu_seen[utok] = 1u;
        }
        if (rm && utok < rm_sz && !draft_in_map_[utok] && draft_row_count_ < draft_row_map_cap_) {
            draft_in_map_[utok] = 1u;
            rm[draft_row_count_++] = utok;
        }
        if (ex && utok >= bs_vocab_ && utok < ex_sz && !bs_in_extra_[utok] && bs_extra_count_ < 128u) {
            bs_in_extra_[utok] = 1u;
            ex[bs_extra_count_++] = utok;
        }
    }
    if (deduplicate_suffix) {
        suffix_cache_.ingest_restored_prefix(tokens, n);
    } else {
        suffix_cache_.push_session_tokens(tokens, n);
    }
    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }
}

void Qwen38Model::push_history_token(int tok) {
    add_draft_token(tok);
    suffix_cache_.push_session_token(tok);
    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }
    if (tok >= 0 && static_cast<size_t>(tok) < seen_tok_mask_.size()) {
        seen_tok_mask_[static_cast<size_t>(tok)] = 1u;
        if (buf_seen_tok_mask_ != nil) {
            reinterpret_cast<uint8_t*>([(id<MTLBuffer>)buf_seen_tok_mask_ contents])[tok] = 1u;
        }
    }
    token_history_.push_back(tok);
}

void Qwen38Model::update_mtp_depth_ema(int accepted, int K) {
    // EMA of the per-token acceptance probability. Rounds of depth K <= 1 are skipped: they say nothing
    // about acceptance at depth 2 and beyond.
    if (K >= 2) {
        float trials = static_cast<float>(accepted) + ((accepted < K) ? 1.0f : 0.5f);
        float obs_p  = (accepted == K)
            ? std::min(0.95f, (static_cast<float>(accepted) + 0.5f) / (static_cast<float>(K) + 1.0f))
            : (static_cast<float>(accepted) / trials);
        mtp_alpha_ema_ = 0.82f * mtp_alpha_ema_ + 0.18f * obs_p;
    }
}

const float* Qwen38Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    prefill_cancelled_ = false;
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const int orig_pos = pos_;
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pos_, n_tokens, cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? std::max(0, pos_ - 1) : -1);

    auto t0 = std::chrono::steady_clock::now();
    int offset = 0;
    const int ane_base_chunk = (ane_ && ane_->ready()) ? (2 * ane_->active_subs() * ane_->block_rows()) : 0;
    const int ane_max_chunk = ane_base_chunk;
    // forward_ane_chunk() checks for cancellation at every half-layer step and restores the GDN state, so
    // chunks keep their full size when a cancel callback is set.
    const bool has_cancel = static_cast<bool>(prefill_cancel_fn_);
    const int ane_min = ane_min_;
    const int df_cap_from = dflash_loaded_ ? std::max(0, (pos_ + n_tokens) - dflash_->config().sliding_window) : INT_MAX;
    bool used_ane = false;
    while (offset < n_tokens) {
        if (has_cancel && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            break;
        }
        int rem = n_tokens - offset;
        if (ane_max_chunk > 0 && rem >= ane_min) {
            int m = std::min(ane_max_chunk, rem);
            // A tail of at most 128 tokens joins this ANE pass; forward_ane_chunk runs it on the GPU.
            if (rem > ane_max_chunk && rem <= ane_base_chunk + 128) {
                m = rem;
            } else if (rem > ane_max_chunk && rem - m < ane_min && rem <= 2 * ane_max_chunk) {
                // The tail would be shorter than ane_min: split evenly across two ANE chunks instead.
                m = rem / 2;
            }
            bool is_last = (offset + m == n_tokens);
            forward_ane_chunk(tokens + offset, m, is_last, is_last && (out_argmax != nullptr), nullptr, nullptr, df_cap_from);
            if (prefill_cancelled_) break;
            used_ane = true;
            offset += m;
            continue;
        }
        (void)used_ane;

        int m = std::min(chunk_size_, rem);
        bool is_last = (offset + m == n_tokens);
        int df_src = -1, df_n = 0;
        if (dflash_loaded_) {
            int c0 = std::max(pos_, df_cap_from);
            int c1 = pos_ + m;
            if (c1 > c0) { df_src = c0 - pos_; df_n = c1 - c0; }
        }
        std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens + offset, static_cast<size_t>(m) * sizeof(int));
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tokens + offset, m, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, 0.0f, false, df_src, df_n);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal command buffer error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        pos_ += m;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_n > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        offset += m;
    }

    if (prefill_cancelled_) {
        kv_pool_.truncate_seq(active_kv_pages_, pos_);
        if (dflash_loaded_ && offset > 0 && df_cap_from > orig_pos) {
            df_ring_valid_from_ = std::max(df_ring_valid_from_, std::min(pos_, df_cap_from));
        }
    }
    if (offset > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, orig_pos, tokens, offset, rope_delta_, active_img_sig_);
    }
    sync_page_table_gpu();
    if (offset > 0) push_history_tokens_batch(tokens, static_cast<size_t>(offset), false);
    if (offset >= 2) {
        // A prefill starts a turn: reset the suffix cursor and the per-turn calibration.
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
        wide_last_acc_ = 0;
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
        turn_boundary_pending_ = true;
    }
    // Size the draft vocabulary from the prompt: widen to a tier when more than 10% of the regular tokens lie
    // above the tier below it. A few rare ids do not widen it.
    if (draft_vocab_size_ < static_cast<uint32_t>(vocab_size_) && offset >= 16) {
        int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
        for (int i = 0; i < offset; ++i) {
            int tk = tokens[i];
            if (tk < 0 || static_cast<uint32_t>(tk) >= special_tok_lo_) continue;
            ++n_reg;
            if (tk >= static_cast<int>(FAST_DRAFT_VOCAB)) ++n_gt32;
            if (tk >= static_cast<int>(MED_DRAFT_VOCAB))  ++n_gt64;
            if (tk >= static_cast<int>(HI_DRAFT_VOCAB))   ++n_gt152;
        }
        if (n_reg >= 16) {
            if (n_gt152 * 10 > n_reg) {
                draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
            } else if (n_gt64 * 10 > n_reg && draft_vocab_size_ < HI_DRAFT_VOCAB) {
                draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            } else if (n_gt32 * 10 > n_reg && draft_vocab_size_ < MED_DRAFT_VOCAB) {
                draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            }
        }
    }

    // forward() advanced the target directly, so the MTP seed is stale. The first MTP round seeds again.
    if (offset > 0) {
        mtp_seeded_ = false;
        mtp_pos_ = pos_ - 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = offset;
    }
    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

EncodedImage Qwen38Model::encode_image_url(const std::string& url) {
    if (!has_vision()) {
        throw std::runtime_error("Model does not have vision tower weights loaded");
    }
    return vision_->encode_url(url);
}

int Qwen38Model::count_image_tokens_url(const std::string& url) const {
    if (!has_vision()) {
        throw std::runtime_error("Model does not have vision tower weights loaded");
    }
    return vision_->count_image_tokens_url(url);
}

const float* Qwen38Model::forward_multimodal(
    const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
    int* out_argmax, StepStats* stats
) {
    if (images.empty()) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }
    prefill_cancelled_ = false;
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const int orig_pos = pos_;
    const uint64_t orig_img_sig = active_img_sig_;
    auto hash_single_image = [](const EncodedImage& img) -> uint64_t {
        if (img.content_hash != 0ull) return img.content_hash;
        uint64_t h = RadixKvPool::splitmix64(
            (static_cast<uint64_t>(img.grid_h) << 32) ^ static_cast<uint64_t>(img.grid_w) ^ 0x9E3779B97F4A7C15ull);
        if (!img.embeddings_empty()) {
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, img.embeddings_data(), sizeof(b0));
            std::memcpy(&b1, img.embeddings_data() + (img.embeddings_size() - 1u), sizeof(b1));
            h = RadixKvPool::splitmix64(h ^ (static_cast<uint64_t>(b0) << 32) ^ static_cast<uint64_t>(b1));
        }
        return h ? h : 1ull;
    };
    auto compute_img_sig = [&](size_t n_imgs) -> uint64_t {
        if (n_imgs == 0u) return orig_img_sig;
        std::vector<uint64_t> all_hashes = active_image_hashes_;
        all_hashes.reserve(all_hashes.size() + n_imgs);
        for (size_t k = 0; k < n_imgs; ++k) {
            all_hashes.push_back(hash_single_image(images[k]));
        }
        uint64_t h = RadixKvPool::hash_image_hashes(all_hashes);
        return h ? h : 1ull;
    };

    // 1. Validate every image span and embedding before any KV page changes, and build the 3D M-RoPE positions.
    std::vector<int> all_pos3d(static_cast<size_t>(n_tokens) * 3);
    std::vector<const float*> all_vis_ptrs(static_cast<size_t>(n_tokens), nullptr);
    std::vector<int> img_end_off(images.size(), INT_MAX);
    int cur_rope = pos_ + rope_delta_;
    size_t img_idx = 0;

    for (int i = 0; i < n_tokens; ) {
        if (tokens[i] == image_token_id_) {
            if (img_idx >= images.size()) {
                throw std::runtime_error("Multimodal prompt has more image_pad spans than provided images");
            }
            const EncodedImage& img = images[img_idx++];
            if (img.grid_h <= 0 || img.grid_w <= 0 || (img.grid_h % 2) != 0 || (img.grid_w % 2) != 0) {
                throw std::runtime_error("Multimodal encoded image has invalid grid dimensions");
            }
            int llm_gh = img.grid_h / 2;
            int llm_gw = img.grid_w / 2;
            int n_img = img.num_tokens();
            if (n_img <= 0 || n_img != llm_gh * llm_gw || i + n_img > n_tokens) {
                throw std::runtime_error("Multimodal image_pad token count mismatch with encoded image");
            }
            const size_t expected_emb = static_cast<size_t>(n_img) * static_cast<size_t>(hidden_size_);
            if (img.embeddings_size() != expected_emb) {
                throw std::runtime_error("Multimodal encoded image embedding size mismatch with model hidden_size");
            }
            for (int k = 0; k < n_img; ++k) {
                if (tokens[i + k] != image_token_id_) {
                    throw std::runtime_error("Multimodal image_pad span interrupted by non-image token");
                }
            }
            for (int r = 0; r < llm_gh; ++r) {
                for (int c = 0; c < llm_gw; ++c) {
                    int k = r * llm_gw + c;
                    int idx = i + k;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 0] = cur_rope;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 1] = cur_rope + r;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 2] = cur_rope + c;
                    all_vis_ptrs[static_cast<size_t>(idx)] =
                        img.embeddings_data() + static_cast<size_t>(k) * hidden_size_;
                }
            }
            cur_rope += std::max(llm_gh, llm_gw);
            i += n_img;
            img_end_off[img_idx - 1] = i;
        } else {
            all_pos3d[static_cast<size_t>(i) * 3 + 0] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3 + 1] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3 + 2] = cur_rope;
            cur_rope += 1;
            ++i;
        }
    }
    if (img_idx != images.size()) {
        throw std::runtime_error("Multimodal prompt has fewer image_pad spans than provided images");
    }

    active_img_sig_ = compute_img_sig(images.size());
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pos_, n_tokens, cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? std::max(0, pos_ - 1) : -1);

    auto t0 = std::chrono::steady_clock::now();

    // 2. Process in ANE or GPU chunks, with M-RoPE positions and the vision embeddings scattered in.
    int offset = 0;
    const int ane_base_chunk = (ane_ && ane_->ready()) ? (2 * ane_->active_subs() * ane_->block_rows()) : 0;
    const int ane_max_chunk = ane_base_chunk;
    const bool has_cancel = static_cast<bool>(prefill_cancel_fn_);
    const size_t max_vis_c = std::max<size_t>(
        static_cast<size_t>(chunk_size_),
        ane_base_chunk > 0 ? static_cast<size_t>(ane_base_chunk + 128) : static_cast<size_t>(chunk_size_)
    );

    auto align_end_outside_image = [&](int m_cand) -> int {
        if (m_cand <= 0 || offset + m_cand >= n_tokens) return m_cand;
        if (all_vis_ptrs[offset + m_cand] == nullptr || all_vis_ptrs[offset + m_cand - 1] == nullptr) return m_cand;
        int cut = offset + m_cand - 1;
        while (cut > offset && all_vis_ptrs[cut - 1] != nullptr) --cut;
        return (cut > offset) ? (cut - offset) : m_cand;
    };

    const int ane_min = ane_min_;
    const int df_cap_from = dflash_loaded_ ? std::max(0, (pos_ + n_tokens) - dflash_->config().sliding_window) : INT_MAX;
    while (offset < n_tokens) {
        // No cancellation inside an image span, so rope_delta_ and the kept prefix end on an image boundary.
        const bool in_image_span = (offset > 0 && all_vis_ptrs[offset] != nullptr && all_vis_ptrs[offset - 1] != nullptr);
        if (has_cancel && !in_image_span && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            break;
        }
        int rem = n_tokens - offset;
        if (ane_max_chunk > 0 && rem >= ane_min) {
            int m = std::min(ane_max_chunk, rem);
            if (rem > ane_max_chunk && rem <= ane_base_chunk + 128) {
                m = rem;
            } else if (rem > ane_max_chunk && rem - m < ane_min && rem <= 2 * ane_max_chunk) {
                m = rem / 2;
            }
            m = align_end_outside_image(m);
            if (m >= ane_min) {
                bool is_last = (offset + m == n_tokens);
                const int* prev_p3d = (offset > 0)
                    ? (all_pos3d.data() + static_cast<size_t>(offset - 1) * 3)
                    : nullptr;
                const int chunk_end_delta = (offset + m < n_tokens)
                    ? (all_pos3d[static_cast<size_t>(offset + m) * 3 + 0] - (pos_ + m))
                    : (cur_rope - (pos_ + m));
                forward_ane_chunk(tokens + offset, m, is_last, is_last && (out_argmax != nullptr),
                                  all_pos3d.data() + static_cast<size_t>(offset) * 3,
                                  all_vis_ptrs.data() + offset, df_cap_from, prev_p3d,
                                  /*allow_mid_chunk_cancel=*/!in_image_span, chunk_end_delta);
                if (prefill_cancelled_) break;
                offset += m;
                rope_delta_ = chunk_end_delta;
                continue;
            }
        }

        int m = align_end_outside_image(std::min(chunk_size_, rem));
        bool is_last = (offset + m == n_tokens);
        int df_src = -1, df_n = 0;
        if (dflash_loaded_) {
            int c0 = std::max(pos_, df_cap_from);
            int c1 = pos_ + m;
            if (c1 > c0) { df_src = c0 - pos_; df_n = c1 - c0; }
        }
        std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens + offset, static_cast<size_t>(m) * sizeof(int));
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tokens + offset, m, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }

        if (!buf_mrope_pos_ || [(id<MTLBuffer>)buf_mrope_pos_ length] < (max_vis_c + 1ull) * 3u * sizeof(int)) {
            buf_mrope_pos_ = ctx_.alloc_shared((max_vis_c + 1ull) * 3u * sizeof(int));
        }
        if (!buf_vis_embeds_) buf_vis_embeds_ = ctx_.alloc_shared(max_vis_c * hidden_size_ * sizeof(float));
        if (!buf_vis_rows_)   buf_vis_rows_   = ctx_.alloc_shared(max_vis_c * sizeof(uint32_t));

        {
            int* mr_dst = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mrope_pos_ contents]);
            if (offset > 0) {
                const int* prev_p3d = all_pos3d.data() + static_cast<size_t>(offset - 1) * 3;
                mr_dst[0] = prev_p3d[0]; mr_dst[1] = prev_p3d[1]; mr_dst[2] = prev_p3d[2];
            } else {
                const int prev_r = (pos_ > 0) ? (pos_ - 1 + rope_delta_) : 0;
                mr_dst[0] = prev_r; mr_dst[1] = prev_r; mr_dst[2] = prev_r;
            }
            std::memcpy(mr_dst + 3,
                        all_pos3d.data() + static_cast<size_t>(offset) * 3,
                        static_cast<size_t>(m) * 3u * sizeof(int));
        }

        float* dst_emb = reinterpret_cast<float*>([(id<MTLBuffer>)buf_vis_embeds_ contents]);
        uint32_t* dst_rows = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_vis_rows_ contents]);
        uint32_t vcnt = 0;
        for (int r = 0; r < m; ++r) {
            const float* vp = all_vis_ptrs[offset + r];
            if (vp != nullptr) {
                std::memcpy(dst_emb + static_cast<size_t>(vcnt) * hidden_size_, vp,
                            static_cast<size_t>(hidden_size_) * sizeof(float));
                dst_rows[vcnt] = static_cast<uint32_t>(r);
                ++vcnt;
            }
        }

        cur_mrope_buf_    = buf_mrope_pos_;
        cur_mrope_off_    = 3u * sizeof(int);
        cur_vis_emb_buf_  = (vcnt > 0) ? buf_vis_embeds_ : nil;
        cur_vis_emb_off_  = 0;
        cur_vis_rows_buf_ = (vcnt > 0) ? buf_vis_rows_ : nil;
        cur_vis_rows_off_ = 0;
        cur_vis_count_    = vcnt;
        cur_chunk_end_rope_delta_ = (offset + m < n_tokens)
            ? (all_pos3d[static_cast<size_t>(offset + m) * 3 + 0] - (pos_ + m))
            : (cur_rope - (pos_ + m));

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, 0.0f, false, df_src, df_n);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                cur_mrope_buf_ = nil;
                cur_vis_count_ = 0;
                throw std::runtime_error(std::string("Metal multimodal command buffer error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        cur_mrope_buf_ = nil;
        cur_vis_count_ = 0;
        pos_ += m;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_n > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        offset += m;
        rope_delta_ = cur_chunk_end_rope_delta_;
    }

    // Decode steps after this use the RoPE position pos + rope_delta_.
    if (!prefill_cancelled_) {
        rope_delta_ = cur_rope - pos_;
        for (size_t k = 0; k < images.size(); ++k) {
            active_image_hashes_.push_back(hash_single_image(images[k]));
        }
    } else {
        size_t done_imgs = 0;
        while (done_imgs < img_end_off.size() && img_end_off[done_imgs] <= offset) ++done_imgs;
        active_img_sig_ = compute_img_sig(done_imgs);
        for (size_t k = 0; k < done_imgs; ++k) {
            active_image_hashes_.push_back(hash_single_image(images[k]));
        }
        kv_pool_.truncate_seq(active_kv_pages_, pos_);
        if (dflash_loaded_ && offset > 0 && df_cap_from > orig_pos) {
            df_ring_valid_from_ = std::max(df_ring_valid_from_, std::min(pos_, df_cap_from));
        }
    }

    if (offset > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, orig_pos, tokens, offset, rope_delta_, active_img_sig_);
    }
    sync_page_table_gpu();
    if (offset > 0) push_history_tokens_batch(tokens, static_cast<size_t>(offset), false);
    if (offset >= 2) {
        // A prefill starts a turn: reset the suffix cursor and the per-turn calibration.
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
        wide_last_acc_ = 0;
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
        turn_boundary_pending_ = true;
    }
    if (offset > 0) {
        mtp_seeded_ = false;
        mtp_pos_ = pos_ - 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = offset;
    }
    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int Qwen38Model::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    forward(&token, 1, &next_tok, stats);
    return next_tok;
}

void Qwen38Model::flush_pending_mtp() {
    if (!pending_sync_ && !(dflash_loaded_ && df_pending_commit_ > 0)) return;
    if (dflash_loaded_) {
        const int orig_df_commit = df_pending_commit_;
        const int orig_df_pos = df_pending_pos_;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (pending_path_noncontig_ && pending_path_len_ > 0) {
                encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
            }
            if (pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
            }
            if (orig_df_commit > 0) {
                encode_dflash_context_commit(enc, 0, orig_df_commit, orig_df_pos);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal DFlash flush sync error: ") + [[cb.error localizedDescription] UTF8String]);
            }
        }
        pending_replay_m_ = 0;
        if (orig_df_commit > 0) {
            df_kv_len_ = orig_df_pos + orig_df_commit;
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            df_pending_commit_ = 0;
        }
        pending_sync_ = false;
        pending_path_noncontig_ = false;
        return;
    }
    int* sync_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mtp_sync_ids_ contents]);
    std::memcpy(sync_ptr, pending_feed_tokens_,
                static_cast<size_t>(pending_feed_off_ + pending_feed_count_) * sizeof(int));

    int next_mtp_pos = mtp_pos_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        if (pending_path_noncontig_ && pending_path_len_ > 0) {
            invalidate_ram_snapshots_from(pending_kv_pre_pos_);
            encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
        }
        if (pending_replay_m_ > 0) {
            encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
        }

        id feed_hid_buf = buf_mtp_verify_hid_;
        if (pending_path_noncontig_ && pending_path_len_ > 0) {
            PathReplayParams pr{};
            pr.len = pending_path_len_;
            pr.D = static_cast<uint32_t>(hidden_size_);
            for (uint32_t j = 0; j < pending_path_len_; ++j) pr.path[j] = pending_path_[j];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_hid_path_];
            bind_buffers(enc, {buf_mtp_verify_hid_, buf_mtp_in_hid_});
            [enc setBytes:&pr length:sizeof(pr) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, pending_path_len_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            feed_hid_buf = buf_mtp_in_hid_;
        }

        // Keeps the committed MTP invariant (mtp_pos_ == pos_ - 1, mtp_seeded_ == false): only the
        // pending_feed_count_ - 1 committed tokens enter the MTP KV, not the uncommitted bonus token, and
        // feed_hid_buf[pending_feed_count_ - 1] is stored in buf_mtp_last_hid_.
        int cur_pos = pending_mtp_pos_;
        if (pending_seed_first_) {
            encode_mtp_steps(enc, buf_mtp_sync_ids_, 0, buf_mtp_last_hid_, 0, 1, cur_pos, false);
            cur_pos += 1;
        }
        const int commit_feed = std::max(0, pending_feed_count_ - 1);
        if (commit_feed > 0) {
            encode_mtp_steps(enc, buf_mtp_sync_ids_, static_cast<size_t>(pending_feed_off_) * sizeof(int),
                             feed_hid_buf, 0, commit_feed, cur_pos, false);
        }
        next_mtp_pos = cur_pos + commit_feed;

        // buf_mtp_last_hid_ must hold the last committed hidden: save_state, forward() and the next seed read it.
        if (pending_feed_count_ > 0) {
            size_t last_off = static_cast<size_t>(pending_feed_count_ - 1) * hidden_size_ * sizeof(float);
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {{feed_hid_buf, last_off}, buf_mtp_last_hid_});
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal flush sync error: ") + [[cb.error localizedDescription] UTF8String]);
        }
    }
    pending_replay_m_ = 0;
    mtp_pos_ = next_mtp_pos;
    if (pending_feed_count_ > 0 || pending_seed_first_) {
        mtp_seeded_ = false;
    }
    if (pending_path_noncontig_ && pending_path_len_ > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, pending_kv_pre_pos_, pending_win_tokens_,
                               static_cast<int>(pending_path_len_), rope_delta_, active_img_sig_);
        sync_page_table_gpu();
    }
    pending_sync_ = false;
    pending_path_noncontig_ = false;
}

void Qwen38Model::encode_mtp_tree_expand(
    id enc_id, const int* parents, int n_nodes, int pre_draft_mtp_pos,
    bool is_greedy, float draft_temp, int top_k, float top_p,
    uint64_t seed_base, const int* prefilled_mask,
    int start_depth, int max_expand_depth,
    int init_kv_cursor, const int* init_kv_slot, const uint32_t* init_kv_mask,
    bool need_greedy_dist, const int* init_hid_alias
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    int depth[16] = {};
    int children[16][4];
    int n_child[16] = {};
    int max_d = 0;
    for (int t = 0; t < n_nodes; ++t) {
        if (parents[t] >= 0) {
            int p = parents[t];
            depth[t] = depth[p] + 1;
            if (depth[t] > max_d) max_d = depth[t];
            if (n_child[p] < 4) children[p][n_child[p]++] = t;
        }
    }

    int kv_slot[16];
    uint32_t kv_mask[16] = {};
    for (int t = 0; t < 16; ++t) {
        kv_slot[t] = init_kv_slot ? init_kv_slot[t] : -1;
        kv_mask[t] = init_kv_mask ? init_kv_mask[t] : 0u;
    }
    int kv_cursor = init_kv_cursor;

    Q4Weight draft_head = lm_head_;
    const uint32_t V = draft_row_count_;
    draft_head.out_dim = V;
    const float inv_t = is_greedy ? 1.0f : (1.0f / std::max(draft_temp, 1e-4f));
    const float margin = is_greedy ? 12.0f : (14.0f * std::max(draft_temp, 0.01f));

    int d_lim = std::min(max_d, max_expand_depth);
    bool expanded[16] = {};
    bool tok_known[16] = {};
    expanded[0] = true;
    tok_known[0] = true;
    for (int u = 1; u < n_nodes; ++u) {
        if (kv_slot[u] >= 0) expanded[u] = true;
    }
    for (int u = 1; u < n_nodes; ++u) {
        int p = parents[u];
        if (depth[u] == 1 || (prefilled_mask && prefilled_mask[u] != 0) || (p >= 0 && expanded[p])) {
            tok_known[u] = true;
        }
    }

    // Wavefront expansion: each wave batches every node that is ready (up to 8), across branches and depths,
    // so a forked tree needs fewer MTP steps than one step per depth.
    for (int wave = 0; wave < 16; ++wave) {
        int batch[8];
        int B = 0;
        for (int u = 1; u < n_nodes; ++u) {
            if (expanded[u] || depth[u] < start_depth || depth[u] >= d_lim || n_child[u] == 0) continue;
            int p = parents[u];
            if (!tok_known[u] || (p > 0 && !expanded[p])) continue;
            bool need = false;
            for (int c = 0; c < n_child[u]; ++c) {
                if (!prefilled_mask || prefilled_mask[children[u][c]] == 0) { need = true; break; }
            }
            if (need && B < 8) batch[B++] = u;
        }
        if (B == 0) break;

        int step_kv_pos = pre_draft_mtp_pos + kv_cursor;
        MtpGatherParams gp{};
        gp.B = static_cast<uint32_t>(B);
        gp.D = static_cast<uint32_t>(hidden_size_);
        gp.eps = rms_eps_;
        gp.V = static_cast<uint32_t>(vocab_size_);

        TreeParams mtp_tp{};
        mtp_tp.is_tree = 1u;
        mtp_tp.n_nodes = static_cast<uint32_t>(B);
        mtp_tp.mask_base_pos = static_cast<uint32_t>(pre_draft_mtp_pos);

        DraftBatchParams dbp{};
        dbp.B = static_cast<uint32_t>(B);
        dbp.V = V;
        dbp.inv_temp = inv_t;
        dbp.margin = margin;
        // The seed mixes seed_base, the wave, the first node, start_depth and B, so each step has its own stream.
        const uint64_t step_seed = RadixKvPool::splitmix64(
            seed_base ^
            (static_cast<uint64_t>(wave) * 0x9E3779B97F4A7C15ull) ^
            (static_cast<uint64_t>(batch[0]) << 16) ^
            (static_cast<uint64_t>(start_depth) << 32) ^
            static_cast<uint64_t>(B));
        dbp.seed_lo = static_cast<uint32_t>(step_seed & 0xFFFFFFFFull);
        dbp.seed_hi = static_cast<uint32_t>(step_seed >> 32);
        dbp.top_k = is_greedy ? 0u : static_cast<uint32_t>(std::max(0, top_k));
        dbp.top_p = is_greedy ? 1.0f : top_p;
        dbp.greedy = is_greedy ? 1u : 0u;

        for (int r = 0; r < B; ++r) {
            int u = batch[r];
            int p = parents[u];
            gp.in_tok_idx[r] = static_cast<uint32_t>(u);
            gp.in_hid_idx[r] = (init_hid_alias && init_hid_alias[p] >= 0)
                ? static_cast<uint32_t>(init_hid_alias[p])
                : static_cast<uint32_t>(p);
            gp.out_hid_idx[r] = static_cast<uint32_t>(u);

            int slot = kv_cursor++;
            kv_slot[u] = slot;
            uint32_t m = (1u << slot);
            if (p > 0 && kv_slot[p] >= 0) m |= kv_mask[p];
            kv_mask[u] = m;

            mtp_tp.mask[r] = m;
            mtp_tp.depth[r] = static_cast<uint32_t>(depth[u] - 1);
            mtp_tp.parent[r] = -1;
            mtp_tp.gdn_load[r] = -1;
            mtp_tp.gdn_save[r] = -1;

            // The children that are not prefilled, in node order (at most 3).
            int dsts[3] = {-1, -1, -1};
            int nd = 0;
            for (int c = 0; c < n_child[u] && nd < 3; ++c) {
                int ch = children[u][c];
                if (!prefilled_mask || prefilled_mask[ch] == 0) dsts[nd++] = ch;
            }
            dbp.out_tok_idx[r] = static_cast<uint32_t>(dsts[0]);
            dbp.out_alt0_idx[r] = (nd >= 2) ? dsts[1] : -1;
            dbp.out_alt1_idx[r] = (nd >= 3) ? dsts[2] : -1;
            dbp.out_dist_idx[r] = static_cast<uint32_t>(u);
        }

        // 1. Gather the Q4 embeddings and the parent hiddens, norm both, into buf_mtp_concat_ (FP16 [B, 2*D]).
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_gather_f16_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_token_ids_, buf_mtp_seed_hid_,
                           mtp_.pre_fc_norm_embedding, mtp_.pre_fc_norm_hidden, buf_mtp_concat_});
        [enc setBytes:&gp length:sizeof(gp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // 2. mtp.fc into buf_hidden_ [B, D].
        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, static_cast<uint32_t>(B), false);
        barrier();

        // 3. The MTP full-attention layer. A single node on a contiguous prefix needs no tree mask.
        id saved_mrope = cur_mrope_buf_;
        TreeParams saved_tree = cur_tree_;
        cur_mrope_buf_ = nil;
        bool is_linear_step = (B == 1 && kv_slot[batch[0]] == depth[batch[0]] - 1 &&
                               kv_mask[batch[0]] == ((1u << depth[batch[0]]) - 1u));
        cur_tree_ = is_linear_step ? TreeParams{} : mtp_tp;
        encode_full_attn_layer(enc, mtp_.layer, mtp_k_cache_, mtp_v_cache_, static_cast<uint32_t>(B), step_kv_pos,
                               mtp_k_sb_, mtp_v_sb_, false, nullptr, nil, nil, nullptr, /*is_mtp=*/true, /*use_tree_buf=*/false);
        cur_tree_ = saved_tree;
        cur_mrope_buf_ = saved_mrope;

        for (int r = 0; r < B; ++r) {
            int u = batch[r];
            expanded[u] = true;
            for (int c = 0; c < n_child[u]; ++c) tok_known[children[u][c]] = true;
        }

        // 4. Dual norm: FP32 rows scattered to buf_mtp_seed_hid_[out_hid_idx[r]], FP16 rows to buf_normed_[r].
        if (B == 1) {
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            size_t dst_off = static_cast<size_t>(gp.out_hid_idx[0]) * hidden_size_ * sizeof(float);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
            bind_buffers(enc, {buf_hidden_, mtp_.norm, {buf_mtp_seed_hid_, dst_off}});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_scatter_f16_];
            bind_buffers(enc, {buf_hidden_, mtp_.norm, buf_mtp_seed_hid_, buf_normed_});
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        // 5. Draft lm_head (encode_draft_lm_head): BitScreen with Q4 rescore, or the Q4 row-map path.
        uint32_t dV = 0u, d_nparts = 0u;
        id d_rmap = encode_draft_lm_head(enc, static_cast<uint32_t>(B), dV, d_nparts);
        dbp.V = dV;
        dbp.n_parts = d_nparts;

        // 6. Draft sampling (top-k, top-p) and extraction of alternatives; the tokens go to buf_token_ids_.
        if (is_greedy && !need_greedy_dist && B == 1 && dbp.out_alt0_idx[0] < 0) {
            uint32_t n_tg_am = dbp.n_parts;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_argmax_parts_,
                               {buf_token_ids_, static_cast<size_t>(dbp.out_tok_idx[0]) * sizeof(uint32_t)}});
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_batch_];
            bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_, buf_token_ids_, buf_draft_dists_});
            [enc setBytes:&dbp length:sizeof(dbp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)(d_rmap ? d_rmap : buf_dummy_) offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }
}

void Qwen38Model::forward_mtp_tree_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const int pre_pos = pos_;
    const int max_emit = (max_spec_tokens_ > 0)
        ? std::min(MAX_VERIFY, std::max(2, max_spec_tokens_))
        : MAX_VERIFY;
    const int max_depth = max_emit - 1;
    if (pending_sync_ && pending_path_noncontig_ && pending_path_len_ > 0) {
        // Run the non-contiguous KV compaction, the GDN replay and the hidden-state gather before the KV pages
        // are committed, so a later command-buffer error cannot rerun encode_kv_compact_path on released slots.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
            if (pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_);
            }
            PathReplayParams pr{};
            pr.len = pending_path_len_;
            pr.D = static_cast<uint32_t>(hidden_size_);
            for (uint32_t j = 0; j < pending_path_len_; ++j) pr.path[j] = pending_path_[j];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_hid_path_];
            bind_buffers(enc, {buf_mtp_verify_hid_, buf_mtp_in_hid_});
            [enc setBytes:&pr length:sizeof(pr) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, pending_path_len_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            uint32_t total_f = pending_path_len_ * static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            bind_buffers(enc, {buf_mtp_in_hid_, buf_mtp_verify_hid_});
            [enc setBytes:&total_f length:sizeof(total_f) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total_f, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal paged tree compact error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        kv_pool_.commit_tokens(active_kv_pages_, pending_kv_pre_pos_, pending_win_tokens_,
                               static_cast<int>(pending_path_len_), rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        pending_replay_m_ = 0;
        pending_path_noncontig_ = false;
    }
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, std::min(16, max_seq_len_ - pre_pos), cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pre_pos, pending_sync_ ? std::min(mtp_pos_, pending_mtp_pos_) : mtp_pos_);

    auto t0 = std::chrono::steady_clock::now();
    int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
    tid_ptr[0] = anchor_token;

    const float scfg_temp = is_greedy ? 0.0f : sampler->config().temperature;
    const int   scfg_topk = is_greedy ? 0    : sampler->config().top_k;
    const float scfg_topp = is_greedy ? 1.0f : sampler->config().top_p;
    const float draft_temp = is_greedy ? 1.0f : (scfg_temp * 0.85f);
    const float draft_top_p = scfg_topp;
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp = is_greedy ? 1.0f : sampler->config().repeat_penalty;
    const uint64_t round_seed = is_greedy ? 0x123456789ABCDEF0ull : sampler->next_seed();
    const uint64_t cb1_seed   = is_greedy ? (round_seed ^ 0x55AA55AA55AA55AAull) : sampler->next_seed();
    const uint64_t cb2a_seed  = is_greedy ? (round_seed ^ 0xA5A5A5A55A5A5A5Aull) : sampler->next_seed();

    const int saved_mtp_pos_round = mtp_pos_;
    const bool saved_mtp_seeded_round = mtp_seeded_;
    const bool saved_pending_sync_round = pending_sync_;

    // Encodes the MTP sync and the root draft: writes buf_mtp_seed_hid_[0], buf_draft_dists_[0] and the root children.
    auto encode_root_sync = [&](id<MTLComputeCommandEncoder> enc, int out_c0, int out_a0, int out_a1, bool run_lm_head, bool need_dist = true) {
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        if (pending_sync_) {
            // A non-contiguous path is compacted above, before this point. A contiguous GDN replay
            // (pending_replay_m_) runs inside the verify pass, in encode_chunk().
            int cur_pos = pending_mtp_pos_;
            if (pending_seed_first_) {
                encode_mtp_steps(enc, buf_mtp_sync_ids_, 0, buf_mtp_last_hid_, 0, 1, cur_pos, false);
                cur_pos += 1;
            }
            if (pending_feed_count_ > 0) {
                encode_mtp_steps(enc, buf_mtp_sync_ids_, static_cast<size_t>(pending_feed_off_) * sizeof(int),
                                 buf_mtp_verify_hid_, 0, pending_feed_count_, cur_pos, false);
                cur_pos += pending_feed_count_;
            }
            mtp_pos_ = cur_pos;
            mtp_seeded_ = true;
            pending_sync_ = false;
            pending_path_noncontig_ = false;
        } else if (!mtp_seeded_) {
            encode_mtp_steps(enc, buf_token_ids_, 0, buf_mtp_last_hid_, 0, 1, mtp_pos_, false);
            mtp_pos_ += 1;
            mtp_seeded_ = true;
        }

        if (run_lm_head) {
            // buf_normed_ already holds the normed root MTP hidden (FP16), written by pso_rmsnorm_dual_.
            uint32_t V = 0u, n_tg = 0u;
            id rmap = encode_draft_lm_head(enc, 1u, V, n_tg);

            if (is_greedy && !need_dist && out_a0 < 0 && out_a1 < 0) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                bind_buffers(enc, {buf_argmax_parts_,
                                   {buf_token_ids_, static_cast<size_t>(out_c0) * sizeof(uint32_t)}});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
                return;
            }

            DraftBatchParams dbp{};
            dbp.B = 1u;
            dbp.V = V;
            dbp.n_parts = n_tg;
            dbp.inv_temp = is_greedy ? 1.0f : (1.0f / std::max(draft_temp, 1e-4f));
            dbp.margin = is_greedy ? 12.0f : (14.0f * std::max(draft_temp, 0.01f));
            dbp.seed_lo = static_cast<uint32_t>(round_seed & 0xFFFFFFFFull);
            dbp.seed_hi = static_cast<uint32_t>(round_seed >> 32);
            dbp.top_k = is_greedy ? 0u : static_cast<uint32_t>(std::max(0, scfg_topk));
            dbp.top_p = is_greedy ? 1.0f : draft_top_p;
            dbp.greedy = is_greedy ? 1u : 0u;
            dbp.out_tok_idx[0] = static_cast<uint32_t>(out_c0);
            dbp.out_alt0_idx[0] = out_a0;
            dbp.out_alt1_idx[0] = out_a1;
            dbp.out_dist_idx[0] = 0u;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_batch_];
            bind_buffers(enc, {buf_mtp_logits_, buf_argmax_parts_, buf_token_ids_, buf_draft_dists_});
            [enc setBytes:&dbp length:sizeof(dbp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)rmap offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    };

    if (pending_sync_) {
        int* sync_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mtp_sync_ids_ contents]);
        std::memcpy(sync_ptr, pending_feed_tokens_,
                    static_cast<size_t>(pending_feed_off_ + pending_feed_count_) * sizeof(int));
    }

    int parents[16] = {};
    int prefilled[16] = {};
    int M = 8;
    bool used_pld = false;
    bool linear_fast = false;
    int pre_draft_mtp_pos = mtp_pos_;

    // Suffix fast path: a long suffix-cache match is verified as a linear draft without running the MTP drafter.
    SuffixResult sr0 = pld_enabled_ ? suffix_cache_.lookup(token_history_, anchor_token) : SuffixResult{};
    bool pre_cb1_suffix = (sr0.n_branches >= 1 && sr0.b[0].cont_len >= 5 && sr0.b[0].from_session &&
                           (is_greedy ? (sr0.b[0].match_len >= 5 || (sr0.b[0].match_len >= 4 && sr0.b[0].count >= 2))
                                      : (sr0.b[0].match_len >= 6)));
    if (pre_cb1_suffix) {
        used_pld = true;
        linear_fast = true;
        M = std::min({MAX_VERIFY, max_emit, sr0.b[0].cont_len + 1});
        for (int d = 0; d < M - 1; ++d) { tid_ptr[d + 1] = sr0.b[0].cont[d]; prefilled[d + 1] = 1; }
        for (int i = 0; i < M; ++i) parents[i] = i - 1;

        @autoreleasepool {
            const int saved_rec_slot = rec_slot_;
            const int saved_pending_replay_m = pending_replay_m_;
            const bool saved_rec_wy0 = rec_slot_used_wy_[0];
            const bool saved_rec_wy1 = rec_slot_used_wy_[1];
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_root_sync(enc, 1, -1, -1, false);
            pre_draft_mtp_pos = mtp_pos_;
            encode_chunk(enc, M, pre_pos, true, is_greedy, true, true, v_margin, false, -1, 0, v_rp);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                mtp_pos_ = saved_mtp_pos_round;
                mtp_seeded_ = saved_mtp_seeded_round;
                pending_sync_ = saved_pending_sync_round;
                pending_path_noncontig_ = false;
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal MTP suffix-fast error: ") + [[cb.error localizedDescription] UTF8String]);
            }
        }
    } else {
        // cb1 drafts depths 0 and 1. With tri_probe it also expands the two alternative root children.
        const bool tri_probe = (bs_enabled_ ? (mtp_alpha_ema_ < 0.78f)
                                            : (mtp_alpha_ema_ < 0.78f && pre_pos >= 8192));
        const int probe1_p[3] = {-1, 0, 1};
        const int probe3_p[8] = {-1, 0, 1, 1, 0, 4, 0, 6};
        @autoreleasepool {
            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_root_sync(enc1, 1, tri_probe ? 4 : -1, tri_probe ? 6 : -1, true);
            pre_draft_mtp_pos = mtp_pos_;
            encode_mtp_tree_expand(enc1, tri_probe ? probe3_p : probe1_p, tri_probe ? 8 : 3,
                                   pre_draft_mtp_pos, is_greedy, draft_temp,
                                   scfg_topk, draft_top_p, cb1_seed, nullptr, 1, 2, 0, nullptr, nullptr, true);
            [enc1 endEncoding];
            [cb1 commit];

            // Encode the verify command buffer for the predicted (M, tree) while the GPU runs cb1.
            const bool allow_pre_cb2 = (sparse_kv_budget_ == 0) && (max_emit >= 8);
            const int pre_M = (last_t7_m_ > 0) ? last_t7_m_ : ((pre_pos >= 32768) ? 4 : 8);
            const bool pre_tree = (last_t7_m_ > 0) ? last_t7_tree_ : true;
            const int saved_rec_slot = rec_slot_;
            const int saved_pending_replay_m = pending_replay_m_;
            const bool saved_rec_wy0 = rec_slot_used_wy_[0];
            const bool saved_rec_wy1 = rec_slot_used_wy_[1];
            id<MTLCommandBuffer> cb2_pre = nil;
            if (allow_pre_cb2) {
                cb2_pre = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc_pre = [cb2_pre computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (pre_tree) {
                    TreeParams dummy_tp{};
                    dummy_tp.is_tree = 1u;
                    dummy_tp.n_nodes = static_cast<uint32_t>(pre_M);
                    dummy_tp.mask_base_pos = static_cast<uint32_t>(pre_pos);
                    dummy_tp.pad0 = 2u;
                    cur_tree_ = dummy_tp;
                }
                encode_chunk(enc_pre, pre_M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/pre_tree,
                             -1, 0, v_rp);
                cur_tree_ = TreeParams{};
                [enc_pre endEncoding];
            }

            [cb1 waitUntilCompleted];
            if (cb1.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                mtp_pos_ = saved_mtp_pos_round;
                mtp_seeded_ = saved_mtp_seeded_round;
                pending_sync_ = saved_pending_sync_round;
                pending_path_noncontig_ = false;
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal MTP cb1 error: ") + [[cb1.error localizedDescription] UTF8String]);
            }

            DraftDist* all_dd_mut = reinterpret_cast<DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
            const DraftDist& d0 = all_dd_mut[0];
            const DraftDist& d1 = all_dd_mut[1];
            const float q0 = d0.q_top1;
            const float q1 = d1.q_top1;
            const int c0 = static_cast<int>(d0.sampled_id);
            const int c1 = static_cast<int>(d1.sampled_id);
            const int a0 = static_cast<int>(d0.alt_id[0]);
            const int a1 = static_cast<int>(d0.alt_id[1]);
            const int a2 = static_cast<int>(d0.alt_id[2]);
            const uint32_t ac0 = d0.alt_count;
            const int a1_0 = static_cast<int>(d1.alt_id[0]);
            const uint32_t ac1 = d1.alt_count;
            const float a = std::clamp(mtp_alpha_ema_, 0.25f, 0.92f);
            const float q1_a0 = (tri_probe && ac0 >= 1u) ? all_dd_mut[4].q_top1 : a;
            const int a0_c1   = (tri_probe && ac0 >= 1u) ? static_cast<int>(all_dd_mut[4].sampled_id) : -1;
            const float q1_a1 = (tri_probe && ac0 >= 2u) ? all_dd_mut[6].q_top1 : a;
            const int a1_c1   = (tri_probe && ac0 >= 2u) ? static_cast<int>(all_dd_mut[6].sampled_id) : -1;

            constexpr float fork_bias = 1.12f;
            auto lookup_prob = [](const DraftDist& dd, int tok) -> float {
                for (uint32_t i = 0; i < dd.count && i < 256u; ++i) {
                    if (static_cast<int>(dd.cands[i].id) == tok) return dd.cands[i].val;
                }
                return 0.0f;
            };
            // Under sampling, the planning probabilities are read from the sorted distribution cands[] and not
            // from alt_id[], which depends on the draws c0 and c1. Planning on the draws would bias which
            // drafts are kept.
            const float p0_a0 = is_greedy ? ((ac0 >= 1u) ? lookup_prob(d0, a0) : 0.0f)
                                          : ((d0.count >= 2u) ? d0.cands[1].val : 0.0f);
            const float p0_a1 = is_greedy ? ((ac0 >= 2u) ? lookup_prob(d0, a1) : 0.0f)
                                          : ((d0.count >= 3u) ? d0.cands[2].val : 0.0f);
            const float p0_a2 = is_greedy ? ((ac0 >= 3u) ? lookup_prob(d0, a2) : 0.0f)
                                          : ((d0.count >= 4u) ? d0.cands[3].val : 0.0f);
            const float p1_a0 = is_greedy ? ((ac1 >= 1u) ? lookup_prob(d1, a1_0) : 0.0f)
                                          : ((d1.count >= 2u) ? d1.cands[1].val : 0.0f);

            SuffixResult sr = pld_enabled_ ? suffix_cache_.lookup(token_history_, anchor_token, c0) : SuffixResult{};

            int skip_expand[16] = {};
            int exp_start_d = 1;
            int exp_kv_cur = tri_probe ? 3 : 1;
            int exp_kv_slot[16];
            int exp_hid_alias[16];
            uint32_t exp_kv_mask[16] = {};
            for (int i = 0; i < 16; ++i) { exp_kv_slot[i] = -1; exp_hid_alias[i] = -1; }
            exp_kv_slot[1] = 0;
            exp_kv_mask[1] = 1u;
            skip_expand[1] = 1;
            skip_expand[2] = 1;

            bool do_hybrid_pld = false;
            // Under sampling, s1_hit does not depend on the draw c1, and the suffix node 2 is verified as a
            // deterministic draft (prefilled[2] = 1, dd0 = nullptr), so acceptance is not counted twice.
            bool s1_hit = (sr.n_branches >= 1 && sr.b[0].cont_len >= 3 && sr.b[0].cont[0] == c0 &&
                           (is_greedy
                               ? (sr.b[0].match_len >= 4 || (sr.b[0].match_len == 3 && sr.b[0].cont_len >= 4 && sr.b[0].cont[1] == c1))
                               : ((sr.b[0].from_session && sr.b[0].match_len >= 4 && q0 >= 0.85f) ||
                                  (!sr.b[0].from_session && sr.b[0].match_len >= 6 && sr.b[0].cont_len >= 4 && q0 >= 0.85f))));
            if (s1_hit && max_depth >= 4 && sr.n_branches >= 2 && sr.b[0].match_len >= 4 && sr.b[0].cont_len >= 4 &&
                sr.b[1].match_len >= 4 && sr.b[1].cont_len >= 3 && q0 < 0.88f) {
                used_pld = true;
                const int t43[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                std::memcpy(parents, t43, sizeof(t43));
                for (int j = 0; j < 4; ++j) {
                    tid_ptr[1 + j] = sr.b[0].cont[j];
                    prefilled[1 + j] = (j == 0) ? 0 : 1;
                }
                for (int j = 0; j < 3; ++j) { tid_ptr[5 + j] = sr.b[1].cont[j]; prefilled[5 + j] = 1; }
            } else if (s1_hit) {
                used_pld = true;
                linear_fast = true;
                M = std::min({MAX_VERIFY, max_emit, sr.b[0].cont_len + 1});
                for (int d = 0; d < M - 1; ++d) {
                    tid_ptr[d + 1] = sr.b[0].cont[d];
                    prefilled[d + 1] = (d == 0) ? 0 : 1;
                }
                for (int i = 0; i < M; ++i) parents[i] = i - 1;
            } else if (max_depth >= 4 && sr.n_branches >= 1 && sr.b[0].cont_len >= 3 && sr.b[0].cont[0] != c0 &&
                       ((sr.b[0].match_len >= 4 && q0 < 0.985f) ||
                        (sr.b[0].from_session && sr.b[0].match_len == 3 && q0 < 0.95f))) {
                const int t_hyb[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                std::memcpy(parents, t_hyb, sizeof(t_hyb));
                tid_ptr[5] = sr.b[0].cont[0]; prefilled[5] = 1; skip_expand[5] = 1;
                tid_ptr[6] = sr.b[0].cont[1]; prefilled[6] = 1; skip_expand[6] = 1;
                tid_ptr[7] = sr.b[0].cont[2]; prefilled[7] = 1; skip_expand[7] = 1;
                exp_start_d = 2;
                do_hybrid_pld = true;
                used_pld = true;
            } else {
                // Score each topology by expected accepted tokens per millisecond. The cost comes from
                // estimate_verify_ms(M) and ema_cb2_ms_.
                const float bw_scale = 546.0f / std::clamp(static_cast<float>(ctx_.estimated_bandwidth_gbs()), 60.0f, 1200.0f);
                const float model_scale = std::clamp(
                    (static_cast<float>(num_layers_) / 64.0f) *
                    (static_cast<float>(hidden_size_) * static_cast<float>(intermediate_size_) / (5120.0f * 17408.0f)),
                    0.05f, 4.0f);
                const int eff_kv = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_ + 2048)
                    ? sparse_kv_budget_
                    : pre_pos;
                const float ctx_frac = static_cast<float>(eff_kv) / 126976.0f;
                const float kv_scale = (kv_bits_ == 16) ? 1.75f : ((kv_bits_ == 4) ? 0.62f : 1.0f);
                const float mtp_frac = ctx_frac;
                const float mtp_kv_scale = (mtp_kv_bits_ == 4) ? 0.62f : kv_scale;
                const float mtp_cb1  = (1.9f * bw_scale) + ((eff_kv >= 1024) ? ((tri_probe ? 2.4f : 2.0f) * mtp_frac * mtp_kv_scale * bw_scale) : (tri_probe ? 0.13f : 0.0f));
                const float prior_m8 = 42.9f * model_scale * bw_scale;
                const float ema_ratio = (ema_cb2_ms_ > 0.0f) ? std::clamp(ema_cb2_ms_ / std::max(prior_m8, 1.0f), 0.72f, 1.38f) : 1.0f;
                const float quest_ovh = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_ + 2048) ? (0.5f * static_cast<float>(pre_pos) / 126976.0f) : 0.0f;
                auto verify_m_ms = [&](int m) -> float {
                    const float base_only = ((m == 2) ? 34.4f : ((m == 3) ? 38.0f : ((m <= 4) ? 39.9f : 41.9f))) * model_scale * bw_scale;
                    const float prior_bm  = ((m == 2) ? 35.3f : ((m == 3) ? 38.9f : ((m <= 4) ? 40.8f : 42.9f))) * model_scale * bw_scale;
                    const float est_tot   = static_cast<float>(estimate_verify_ms(m, /*is_wide=*/false));
                    const float est_attn  = std::max(0.0f, est_tot - base_only);
                    return prior_bm * ema_ratio + est_attn + quest_ovh + mtp_cb1;
                };
                const float verify_m2 = verify_m_ms(2);
                const float verify_m3 = verify_m_ms(3);
                const float verify_m4 = verify_m_ms(4);
                const float verify_m5 = verify_m_ms(5);
                const float verify_m8 = verify_m_ms(8);
                const float wave_b1  = (bs_enabled_ ? 0.80f : 0.85f) * bw_scale + ((eff_kv >= 1024) ? (1.15f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                const float wave_b2  = (bs_enabled_ ? 0.92f : 1.05f) * bw_scale + ((eff_kv >= 1024) ? (1.35f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                const float wave_b3  = (bs_enabled_ ? 0.95f : 1.15f) * bw_scale + ((eff_kv >= 1024) ? (1.55f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                auto ovl_for = [&](int m) -> float { return (allow_pre_cb2 && m == pre_M) ? 0.05f : 0.65f; };
                auto m2_cost = [&](float w_ms) { return verify_m2 + std::max(ovl_for(2), w_ms); };
                auto m3_cost = [&](float w_ms) { return verify_m3 + std::max(ovl_for(3), w_ms); };
                auto m4_cost = [&](float w_ms) { return verify_m4 + std::max(ovl_for(4), w_ms); };
                auto m5_cost = [&](float w_ms) { return verify_m5 + std::max(ovl_for(5), w_ms); };
                auto m8_cost = [&](float w_ms) { return verify_m8 + std::max(ovl_for(8), w_ms); };

                // Depth-1 logits come from the MTP's own hidden state and are flatter than the target's, so q1 is
                // floored at 0.28 * a. Without the floor a low q1 cuts rounds to M=2 while acceptance is high.
                const float q1_eff = std::max(q1, 0.28f * a);
                const float p01 = q0 * q1_eff;
                // Acceptance probability at depths 2..6: each hop multiplies by a smaller factor, because the
                // 1-layer MTP drafts from its own output.
                const float d2 = a * 0.88f;
                const float d3 = d2 * (a * 0.84f);
                const float d4 = d3 * (a * 0.80f);
                const float d5 = d4 * (a * 0.76f);
                const float d6 = d5 * (a * 0.72f);

                float e_lin7 = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4 + d5 + d6);
                float r_lin7 = e_lin7 / m8_cost(5.0f * wave_b1);
                float e_lin5 = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4);
                float r_lin5 = e_lin5 / m8_cost(3.0f * wave_b1);
                float e_f1   = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * q0 * p1_a0 * (1.0f + d2 + d3);
                float r_f1   = (ac1 >= 1u && p1_a0 > 0.03f) ? (e_f1 / m8_cost(2.0f * wave_b2)) : -1.0f;
                float e_r52  = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4) + fork_bias * p0_a0 * (1.0f + q1_a0);
                float c_r52  = tri_probe ? m8_cost(3.0f * wave_b1) : m8_cost(wave_b2 + 2.0f * wave_b1);
                float r_r52  = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_r52 / c_r52) : -1.0f;
                float e_r43  = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * p0_a0 * (1.0f + q1_a0 * (1.0f + d2));
                float c_r43  = tri_probe ? m8_cost(wave_b2 + wave_b1) : m8_cost(2.0f * wave_b2);
                float r_r43  = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_r43 / c_r43) : -1.0f;
                float e_df   = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * (q0 * p1_a0 + p0_a0 * (1.0f + q1_a0));
                float c_df   = tri_probe ? m8_cost(2.0f * wave_b1) : m8_cost(wave_b2 + wave_b1);
                float r_df   = (ac0 >= 1u && ac1 >= 1u && p0_a0 > 0.03f && p1_a0 > 0.03f) ? (e_df / c_df) : -1.0f;
                float e_r3w  = 1.0f + q0 + p01 * (1.0f + d2) + fork_bias * (p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1));
                float c_r3w  = tri_probe ? m8_cost(wave_b1) : m8_cost(wave_b3);
                float r_r3w  = (ac0 >= 2u && p0_a1 > 0.03f) ? (e_r3w / c_r3w) : -1.0f;
                float e_t3z  = 1.0f + q0 + p01 + fork_bias * (q0 * p1_a0 + p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1));
                float r_t3z  = (tri_probe && ac0 >= 2u && ac1 >= 1u && p0_a1 > 0.03f && p1_a0 > 0.03f) ? (e_t3z / m8_cost(0.0f)) : -1.0f;
                float e_r4w  = 1.0f + q0 + p01 + fork_bias * (p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1) + p0_a2);
                float r_r4w  = (tri_probe && ac0 >= 3u && p0_a2 > 0.03f) ? (e_r4w / m8_cost(0.0f)) : -1.0f;

                // M = 4 topologies
                float e_m4_l3   = 1.0f + q0 + p01 * (1.0f + d2);
                float r_m4_l3   = e_m4_l3 / m4_cost(wave_b1);
                float e_m4_rf21 = 1.0f + q0 + p01 + fork_bias * p0_a0;
                float r_m4_rf21 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m4_rf21 / m4_cost(0.0f)) : -1.0f;
                float e_m4_df1  = 1.0f + q0 + p01 + fork_bias * q0 * p1_a0;
                float r_m4_df1  = (ac1 >= 1u && p1_a0 > 0.03f) ? (e_m4_df1 / m4_cost(0.0f)) : -1.0f;
                float e_m4_r3w  = 1.0f + q0 + fork_bias * (p0_a0 + p0_a1);
                float r_m4_r3w  = (ac0 >= 2u && p0_a1 > 0.03f) ? (e_m4_r3w / m4_cost(0.0f)) : -1.0f;
                float e_m4_rf12 = 1.0f + q0 + fork_bias * p0_a0 * (1.0f + q1_a0);
                float r_m4_rf12 = (tri_probe && ac0 >= 1u && p0_a0 > 0.03f) ? (e_m4_rf12 / m4_cost(0.0f)) : -1.0f;

                // M = 2, 3, 5 topologies
                float e_m2_l1   = 1.0f + q0;
                float r_m2_l1   = e_m2_l1 / m2_cost(0.0f);
                float e_m3_l2   = 1.0f + q0 + p01;
                float r_m3_l2   = e_m3_l2 / m3_cost(0.0f);
                float e_m3_rf   = 1.0f + q0 + fork_bias * p0_a0;
                float r_m3_rf   = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m3_rf / m3_cost(0.0f)) : -1.0f;
                float e_m5_l4   = 1.0f + q0 + p01 * (1.0f + d2 + d3);
                float r_m5_l4   = e_m5_l4 / m5_cost(2.0f * wave_b1);
                float e_m5_rf31 = 1.0f + q0 + p01 * (1.0f + d2) + fork_bias * p0_a0;
                float r_m5_rf31 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m5_rf31 / m5_cost(wave_b1)) : -1.0f;
                float e_m5_rf22 = 1.0f + q0 + p01 + fork_bias * p0_a0 * (1.0f + q1_a0);
                float r_m5_rf22 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m5_rf22 / m5_cost(tri_probe ? 0.0f : wave_b1)) : -1.0f;

                float scores[20] = {r_lin7, r_lin5, r_f1, r_r52, r_r43, r_df, r_r3w, r_t3z, r_r4w,
                                    r_m4_l3, r_m4_rf21, r_m4_df1, r_m4_r3w, r_m4_rf12,
                                    r_m2_l1, r_m3_l2, r_m3_rf, r_m5_l4, r_m5_rf31, r_m5_rf22};
                constexpr int kTopoMaxDepth[20] = {7, 5, 4, 5, 4, 4, 3, 2, 2,
                                                   3, 2, 2, 1, 2,
                                                   1, 2, 1, 4, 3, 2};
                for (int k = 0; k < 20; ++k) {
                    if (kTopoMaxDepth[k] > max_depth) scores[k] = -1.0f;
                }
                int best = 0;
                for (int k = 1; k < 20; ++k) if (scores[k] > scores[best]) best = k;

                if (scores[best] < 0.0f) {
                    // No topology fits max_depth (a small max_spec_tokens_): build one within the limit.
                    if (max_depth == 1 && ac0 >= 1u) {
                        M = (ac0 >= 2u) ? 4 : 3;
                        parents[0] = -1; parents[1] = 0; parents[2] = 0; parents[3] = 0;
                        tid_ptr[2] = a0; skip_expand[2] = 1;
                        if (M == 4) { tid_ptr[3] = a1; skip_expand[3] = 1; }
                        exp_start_d = 16;
                    } else {
                        linear_fast = true;
                        M = std::clamp(max_emit, 2, 8);
                        for (int i = 0; i < M; ++i) parents[i] = i - 1;
                        exp_start_d = (M > 3) ? 2 : 16;
                    }
                } else if (best == 0) {
                    linear_fast = true; M = 8;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 1) {
                    linear_fast = true; M = 6;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 2) {
                    const int tf1[8] = {-1, 0, 1, 2, 3, 1, 5, 6};
                    std::memcpy(parents, tf1, sizeof(tf1));
                    tid_ptr[5] = a1_0; skip_expand[5] = 1;
                    exp_start_d = 2;
                } else if (best == 3) {
                    const int t52[8] = {-1, 0, 1, 2, 3, 4, 0, 6};
                    std::memcpy(parents, t52, sizeof(t52));
                    tid_ptr[6] = a0; skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[7] = a0_c1; skip_expand[7] = 1;
                        all_dd_mut[6] = all_dd_mut[4];
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 4) {
                    const int t43[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                    std::memcpy(parents, t43, sizeof(t43));
                    tid_ptr[5] = a0; skip_expand[5] = 1;
                    if (tri_probe) {
                        tid_ptr[6] = a0_c1; skip_expand[6] = 1;
                        all_dd_mut[5] = all_dd_mut[4];
                        exp_kv_slot[5] = 1;
                        exp_kv_mask[5] = 2u;
                        exp_hid_alias[5] = 4;
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 5) {
                    const int tdf[8] = {-1, 0, 1, 2, 3, 1, 0, 6};
                    std::memcpy(parents, tdf, sizeof(tdf));
                    tid_ptr[5] = a1_0; skip_expand[5] = 1;
                    tid_ptr[6] = a0;   skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[7] = a0_c1; skip_expand[7] = 1;
                        all_dd_mut[6] = all_dd_mut[4];
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 6) {
                    const int t3w[8] = {-1, 0, 1, 2, 0, 4, 0, 6};
                    std::memcpy(parents, t3w, sizeof(t3w));
                    tid_ptr[4] = a0; skip_expand[4] = 1;
                    tid_ptr[6] = a1; skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[5] = a0_c1; skip_expand[5] = 1;
                        tid_ptr[7] = a1_c1; skip_expand[7] = 1;
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 7) {
                    std::memcpy(parents, probe3_p, sizeof(probe3_p));
                    exp_start_d = 16;
                } else if (best == 8) {
                    const int tr4w[8] = {-1, 0, 1, 0, 3, 0, 5, 0};
                    std::memcpy(parents, tr4w, sizeof(tr4w));
                    DraftDist dd_a0 = all_dd_mut[4];
                    DraftDist dd_a1 = all_dd_mut[6];
                    tid_ptr[3] = a0;    skip_expand[3] = 1;
                    tid_ptr[4] = a0_c1; skip_expand[4] = 1;
                    tid_ptr[5] = a1;    skip_expand[5] = 1;
                    tid_ptr[6] = a1_c1; skip_expand[6] = 1;
                    tid_ptr[7] = a2;    skip_expand[7] = 1;
                    all_dd_mut[3] = dd_a0;
                    all_dd_mut[5] = dd_a1;
                    exp_start_d = 16;
                } else if (best == 9) {
                    linear_fast = true; M = 4;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 10) {
                    M = 4;
                    const int tm4rf[4] = {-1, 0, 1, 0};
                    std::memcpy(parents, tm4rf, sizeof(tm4rf));
                    tid_ptr[3] = a0; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 11) {
                    M = 4;
                    const int tm4df[4] = {-1, 0, 1, 1};
                    std::memcpy(parents, tm4df, sizeof(tm4df));
                    tid_ptr[3] = a1_0; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 12) {
                    M = 4;
                    const int tm4w[4] = {-1, 0, 0, 0};
                    std::memcpy(parents, tm4w, sizeof(tm4w));
                    tid_ptr[2] = a0; skip_expand[2] = 1;
                    tid_ptr[3] = a1; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 13) {
                    M = 4;
                    const int tm4rf12[4] = {-1, 0, 0, 2};
                    std::memcpy(parents, tm4rf12, sizeof(tm4rf12));
                    tid_ptr[2] = a0;    skip_expand[2] = 1;
                    tid_ptr[3] = a0_c1; skip_expand[3] = 1;
                    all_dd_mut[2] = all_dd_mut[4];
                    exp_start_d = 16;
                } else if (best == 14) {
                    linear_fast = true; M = 2;
                    parents[0] = -1; parents[1] = 0;
                    exp_start_d = 16;
                } else if (best == 15) {
                    linear_fast = true; M = 3;
                    parents[0] = -1; parents[1] = 0; parents[2] = 1;
                    exp_start_d = 16;
                } else if (best == 16) {
                    M = 3;
                    parents[0] = -1; parents[1] = 0; parents[2] = 0;
                    tid_ptr[2] = a0; skip_expand[2] = 1;
                    exp_start_d = 16;
                } else if (best == 17) {
                    linear_fast = true; M = 5;
                    for (int i = 0; i < 5; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 18) {
                    M = 5;
                    const int tm5rf31[5] = {-1, 0, 1, 2, 0};
                    std::memcpy(parents, tm5rf31, sizeof(tm5rf31));
                    tid_ptr[4] = a0; skip_expand[4] = 1;
                    exp_start_d = 2;
                } else {
                    M = 5;
                    const int tm5rf22[5] = {-1, 0, 1, 0, 3};
                    std::memcpy(parents, tm5rf22, sizeof(tm5rf22));
                    tid_ptr[3] = a0; skip_expand[3] = 1;
                    if (tri_probe) {
                        tid_ptr[4] = a0_c1; skip_expand[4] = 1;
                        all_dd_mut[3] = all_dd_mut[4];
                        exp_start_d = 16;
                    } else {
                        exp_start_d = 1;
                    }
                }
            }

            // Verify stage. The remaining tree expansion goes in cb2a. cb2_pre is committed as cb2 when its M and
            // tree flag match the chosen topology; otherwise cb2 is encoded here.
            double prof_cb2a_gpu = 0.0, prof_cb2b_gpu = 0.0;
            const bool need_expand = (!used_pld || do_hybrid_pld) && (exp_start_d < 16);
            id<MTLCommandBuffer> cb2a = nil;
            if (need_expand) {
                cb2a = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2a = [cb2a computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_mtp_tree_expand(enc2a, parents, M, pre_draft_mtp_pos, is_greedy, draft_temp, scfg_topk, draft_top_p,
                                       cb2a_seed, skip_expand, exp_start_d, 16, exp_kv_cur, exp_kv_slot, exp_kv_mask, false, exp_hid_alias);
                [enc2a endEncoding];
                [cb2a commit];
            }
            TreeParams final_tp{};
            if (!linear_fast) {
                final_tp = make_tree_params(parents, M, static_cast<uint32_t>(pre_pos));
            }
            const bool pre_uses_wy = (pre_M <= 8 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                      buf_rec_wy_k_[0] != nil && buf_gdn_tree_wy_params_ != nil &&
                                      pso_gdn_tree_wy_verify_m8_ != nil && pso_gdn_tree_wy_commit_ != nil);
            const bool pre_hit = (cb2_pre != nil) && (M == pre_M) && ((!linear_fast) == pre_tree) &&
                                 (!pre_tree || pre_uses_wy || final_tp.pad0 <= 2u);
            id<MTLCommandBuffer> cb2 = nil;
            if (pre_hit) {
                if (pre_tree) {
                    std::memcpy([(id<MTLBuffer>)buf_tree_params_ contents], &final_tp, sizeof(final_tp));
                    if (pre_uses_wy && buf_gdn_tree_wy_params_ != nil) {
                        GdnTreeWyParams wy_p{};
                        wy_p.M        = static_cast<uint32_t>(M);
                        wy_p.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
                        wy_p.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
                        wy_p.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
                        wy_p.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
                        wy_p.v_stride = static_cast<uint32_t>(lin_conv_dim_);
                        wy_p.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
                        for (int t = 0; t < 8; ++t) {
                            wy_p.parent[t] = final_tp.parent[t];
                            wy_p.mask[t]   = 0u;
                        }
                        std::memcpy([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], &wy_p, sizeof(wy_p));
                    }
                    uint32_t mn_qp = 0u, mx_kv = 0u;
                    fill_dag_masks_from_tree(final_tp, reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]), mn_qp, mx_kv);
                }
                cb2 = cb2_pre;
                [cb2 commit];
            } else {
                if (cb2_pre != nil) {
                    rec_slot_ = saved_rec_slot;
                    pending_replay_m_ = saved_pending_replay_m;
                    rec_slot_used_wy_[0] = saved_rec_wy0;
                    rec_slot_used_wy_[1] = saved_rec_wy1;
                }
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!linear_fast) cur_tree_ = final_tp;
                encode_chunk(enc2, M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             -1, 0, v_rp);
                cur_tree_ = TreeParams{};
                [enc2 endEncoding];
                [cb2 commit];
            }
            last_t7_m_ = M;
            last_t7_tree_ = !linear_fast;
            [cb2 waitUntilCompleted];
            if ((cb2a && cb2a.error) || cb2.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                if (saved_pending_replay_m > 0) {
                    // cb1 already synced the MTP KV and compacted the path; only the GDN replay is still pending.
                    pending_sync_ = true;
                    pending_seed_first_ = false;
                    pending_feed_count_ = 0;
                    pending_mtp_pos_ = mtp_pos_;
                    pending_path_noncontig_ = false;
                }
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                if (cb2a && cb2a.error) throw std::runtime_error(std::string("Metal MTP expand error: ") + [[cb2a.error localizedDescription] UTF8String]);
                throw std::runtime_error(std::string("Metal MTP verify error: ") + [[cb2.error localizedDescription] UTF8String]);
            }

            // Update ema_cb2_ms_, the non-attention time of the verify command buffer, normalised to M=8.
            const double cb2_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
            if (cb2_ms > 2.0 && cb2_ms < 500.0 && M >= 2 && M <= 8) {
                const float bw_s = 546.0f / std::clamp(static_cast<float>(ctx_.estimated_bandwidth_gbs()), 60.0f, 1200.0f);
                const float ms_s = std::clamp(
                    (static_cast<float>(num_layers_) / 64.0f) *
                    (static_cast<float>(hidden_size_) * static_cast<float>(intermediate_size_) / (5120.0f * 17408.0f)),
                    0.05f, 4.0f);
                const float base_only = ((M == 2) ? 34.4f : ((M == 3) ? 38.0f : ((M <= 4) ? 39.9f : 41.9f))) * ms_s * bw_s;
                const float prior_bm  = ((M == 2) ? 35.3f : ((M == 3) ? 38.9f : ((M <= 4) ? 40.8f : 42.9f))) * ms_s * bw_s;
                const float prior_m8  = 42.9f * ms_s * bw_s;
                const float est_tot   = static_cast<float>(estimate_verify_ms(M, /*is_wide=*/false));
                const float est_a     = std::max(0.0f, est_tot - base_only);
                const float obs_raw   = (static_cast<float>(cb2_ms) - est_a) * (prior_m8 / std::max(prior_bm, 1.0f));
                const float obs = std::clamp(obs_raw, 0.70f * prior_m8, 1.50f * prior_m8);
                const float cur = (ema_cb2_ms_ > 0.0f) ? ema_cb2_ms_ : prior_m8;
                ema_cb2_ms_ = 0.85f * cur + 0.15f * obs;
            }

            if (mometal_profile_enabled()) {
                if (cb2a) prof_cb2a_gpu = (cb2a.GPUEndTime - cb2a.GPUStartTime) * 1000.0;
                prof_cb2b_gpu = cb2_ms;
                const uint32_t* pr0 = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
                int tgt0 = static_cast<int>(pr0[0]);
                int hit_rank = (tgt0 == c0) ? 0 : ((ac0 >= 1u && tgt0 == a0) ? 1 : ((ac0 >= 2u && tgt0 == a1) ? 2 : ((ac0 >= 3u && tgt0 == static_cast<int>(d0.alt_id[2])) ? 3 : -1)));
                std::fprintf(stderr, "[mtp_prof] pos=%d M=%d lin=%d pld=%d pre=%d q0=%.3f p0a0=%.3f p0a1=%.3f q1=%.3f ema=%.3f hit0=%d cb2a=%.2f cb2b=%.2f\n",
                             pre_pos, M, linear_fast ? 1 : 0, used_pld ? 1 : 0, pre_hit ? 1 : 0, q0, p0_a0, p0_a1, q1, mtp_alpha_ema_, hit_rank, prof_cb2a_gpu, prof_cb2b_gpu);
            }
        }
    }

    // Tree verification. Greedy accepts the child equal to the target argmax; sampling uses verify_tree_node_dist.
    int children[16][4];
    int n_child[16] = {};
    for (int t = 1; t < M; ++t) {
        int p = parents[t];
        if (p >= 0 && n_child[p] < 4) children[p][n_child[p]++] = t;
    }

    const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
    const LogitCand* all_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]);
    const uint32_t* cand_cnts = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]);
    const DraftDist* draft_dists = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
    auto lazy_row_logits = [&](int row_idx) -> const float* {
        if (v_margin > 0.0f && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= MAX_VERIFY_CANDS) return nullptr;
        return read_private_verify_row(buf_mtp_logits_, static_cast<uint32_t>(row_idx));
    };

    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    uint32_t win_path[16];
    int win_len = 0;
    win_path[win_len++] = 0u;
    int cur = 0;
    int accepted = 0;
    int bonus_tok = 0;

    while (true) {
        int nc = n_child[cur];
        if (nc == 0) {
            if (is_greedy) {
                bonus_tok = static_cast<int>(preds[cur]);
            } else {
                const float* row_lg = lazy_row_logits(cur);
                const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
                bonus_tok = sampler->sample_from_cands(row_cands, cand_cnts[cur], MAX_VERIFY_CANDS, row_lg, vocab_size_);
            }
            out_tokens.push_back(bonus_tok);
            break;
        }

        int ch_toks[4];
        for (int b = 0; b < nc; ++b) ch_toks[b] = tid_ptr[children[cur][b]];

        if (is_greedy) {
            int target_tok = static_cast<int>(preds[cur]);
            int hit = -1;
            for (int b = 0; b < nc; ++b) {
                if (ch_toks[b] == target_tok) { hit = b; break; }
            }
            if (hit >= 0) {
                if (is_eos_token(target_tok)) {
                    // EOS inside the batch: emit it as the final, uncommitted token, so no state follows EOS.
                    bonus_tok = target_tok;
                    out_tokens.push_back(bonus_tok);
                    break;
                }
                int nxt = children[cur][hit];
                out_tokens.push_back(target_tok);
                win_path[win_len++] = static_cast<uint32_t>(nxt);
                ++accepted;
                cur = nxt;
            } else {
                bonus_tok = target_tok;
                out_tokens.push_back(bonus_tok);
                break;
            }
        } else {
            const float* row_lg = lazy_row_logits(cur);
            const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
            const DraftDist* dd0 = (prefilled[children[cur][0]] == 0) ? &draft_dists[cur] : nullptr;
            int chosen_b = -1;
            int tok = sampler->verify_tree_node_dist(
                row_cands, cand_cnts[cur], MAX_VERIFY_CANDS, row_lg, vocab_size_,
                ch_toks, nc, dd0, chosen_b
            );
            if (chosen_b >= 0) {
                if (is_eos_token(ch_toks[chosen_b])) {
                    bonus_tok = ch_toks[chosen_b];
                    out_tokens.push_back(bonus_tok);
                    break;
                }
                int nxt = children[cur][chosen_b];
                out_tokens.push_back(ch_toks[chosen_b]);
                sampler->observe(ch_toks[chosen_b]);
                win_path[win_len++] = static_cast<uint32_t>(nxt);
                ++accepted;
                cur = nxt;
            } else {
                bonus_tok = tok;
                out_tokens.push_back(bonus_tok);
                break;
            }
        }
    }

    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);
    if (!used_pld) {
        int ndepth[16] = {};
        int max_d = 1;
        for (int t = 1; t < M; ++t) {
            ndepth[t] = (parents[t] >= 0) ? (ndepth[parents[t]] + 1) : 1;
            if (ndepth[t] > max_d) max_d = ndepth[t];
        }
        update_mtp_depth_ema(accepted, max_d);
    }

    pos_ = pre_pos + win_len;
    int win_toks[16] = {};
    for (int j = 0; j < win_len; ++j) {
        win_toks[j] = tid_ptr[win_path[j]];
        push_history_token(win_toks[j]);
    }

    bool is_contig = true;
    for (int j = 0; j < win_len; ++j) {
        if (win_path[j] != static_cast<uint32_t>(j)) { is_contig = false; break; }
    }
    if (is_contig) {
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, win_toks, win_len, rope_delta_, active_img_sig_);
        sync_page_table_gpu();
    } else {
        for (int j = 0; j < win_len; ++j) pending_win_tokens_[j] = win_toks[j];
    }

    // The GDN state of the win_len accepted tokens is replayed inside the next round's verify pass.
    pending_replay_m_ = win_len;

    pending_sync_ = true;
    pending_path_noncontig_ = !is_contig;
    pending_kv_pre_pos_ = pre_pos;
    pending_path_len_ = static_cast<uint32_t>(win_len);
    for (int j = 0; j < win_len; ++j) pending_path_[j] = win_path[j];
    pending_seed_first_ = false;
    pending_mtp_pos_ = pre_draft_mtp_pos;
    pending_feed_count_ = win_len;
    pending_feed_off_ = 0;
    for (int j = 0; j < accepted; ++j) pending_feed_tokens_[j] = tid_ptr[win_path[j + 1]];
    pending_feed_tokens_[accepted] = bonus_tok;

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = accepted + 1;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = M - 1;
        stats->pld_hits = used_pld ? 1 : 0;
    }
}

void Qwen38Model::encode_dflash_capture(
    id enc_id, id src_hid_buf, int src_row_off, int dst_row_off, int n_rows, int slot_idx
) {
    if (n_rows <= 0 || slot_idx < 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const DFlashConfig& dcfg = dflash_->config();
    DFlashCaptureParams cp{
        static_cast<uint32_t>(n_rows),
        static_cast<uint32_t>(hidden_size_),
        static_cast<uint32_t>(dcfg.target_layer_ids.size()),
        static_cast<uint32_t>(slot_idx),
        static_cast<uint32_t>(src_row_off),
        static_cast<uint32_t>(dst_row_off)
    };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_capture_hidden_];
    bind_buffers(enc, {src_hid_buf, buf_df_capture_});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(ceil_div(cp.D, 4u), cp.M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_dflash_context_commit(id enc_id, int cap_row_off, int n_rows, int pos_start,
                                               int rope_offset_override) {
    if (n_rows <= 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const DFlashConfig& dcfg = dflash_->config();
    const uint32_t H = static_cast<uint32_t>(dcfg.hidden_size);
    const uint32_t Hkv = static_cast<uint32_t>(dcfg.num_kv_heads);
    const uint32_t D_h = static_cast<uint32_t>(dcfg.head_dim);
    const uint32_t win = static_cast<uint32_t>(dcfg.sliding_window);
    const int eff_rope_offset = (rope_offset_override == INT_MIN) ? rope_delta_ : rope_offset_override;
    const size_t n_tgt = dcfg.target_layer_ids.size();
    const Q4Weight fc_w = as_q4(dflash_->fc());
    const TensorView& hnorm = dflash_->hidden_norm();

    int done = 0;
    while (done < n_rows) {
        const int sub = std::min(n_rows - done, static_cast<int>(c_attn_));
        const uint32_t sub_u = static_cast<uint32_t>(sub);
        const size_t cap_off = static_cast<size_t>(cap_row_off + done) * n_tgt * hidden_size_ * sizeof(uint16_t);

        // fc over the captured target-layer hiddens, then RMSNorm into buf_normed_ (FP16 [sub, hidden]).
        // For sub <= 8 the fc runs split-K. Its reduce and norm (dflash_sk_reduce_sq_p1 and
        // dflash_rmsnorm_apply_f16) use buf_qkv_ and buf_df_o_ as scratch and leave buf_df_h_ untouched.
        const bool can_df_sk_mt =
            (pso_df_sk_reduce_sq_p1_ != nil && pso_df_rmsnorm_apply_f16_ != nil &&
             [(id<MTLBuffer>)buf_qkv_ length] >= static_cast<size_t>(sub_u) * H * sizeof(float) &&
             [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(sub_u, H));
        if (sub_u <= 8u && fc_w.out_dim == static_cast<uint32_t>(hidden_size_) && fc_w.in_dim >= 6144u &&
            (can_df_sk_mt || pso_df_sk_reduce_rmsnorm_f16_ != nil)) {
            const uint32_t sk = (sub_u == 1u) ? 2u : ((fc_w.in_dim >= 12288u) ? 8u : 2u);
            QmmSkParams sp{sub_u, fc_w.out_dim, fc_w.in_dim, 0u, sk};
            if (sub_u == 1u) {
                id sk_pso = lin_pso(fc_w, kgen::LIN1_P);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)sk_pso];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {buf_df_capture_, cap_off}, buf_sk_part_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(fc_w.out_dim, 8u), 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                id sk_pso = lin_pso(fc_w, sk == 8u ? kgen::LIN8_P8 : kgen::LIN8_P);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)sk_pso];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {buf_df_capture_, cap_off}, buf_sk_part_});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(fc_w.out_dim, 32u), 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            if (can_df_sk_mt) {
                dflash_->encode_sk_reduce_rmsnorm(
                    enc, pso_gen_df_[sk == 2u ? kgen::DF_SK_SQ_2 : kgen::DF_SK_SQ_FC],
                    pso_df_rmsnorm_apply_f16_,
                    hnorm, buf_sk_part_, 0, buf_qkv_, 0, buf_df_o_, 0, buf_normed_, 0, sub_u, sk);
            } else {
                DFlashSkNormParams snp{sub_u, H, sk, dcfg.rms_eps};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gen_df_[sk == 2u ? kgen::DF_SK_RMSNORM_2 : kgen::DF_SK_RMSNORM_FC]];
                bind_buffers(enc, {buf_sk_part_, hnorm, buf_normed_});
                [enc setBytes:&snp length:sizeof(snp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(sub_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            encode_qmm_q4_f16x(enc, fc_w, buf_df_capture_, cap_off, buf_qkv_, 0, sub_u, false);
            barrier();

            DFlashNormParams np{sub_u, H, dcfg.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_rmsnorm_f16_];
            bind_buffers(enc, {buf_qkv_, hnorm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // Project the context K/V of every DFlash layer, apply k_norm and RoPE, and write the FP16 ring. When
        // they fit, all layers go into disjoint slices of buf_qkv_ (K) and buf_z_ (V), so one barrier follows
        // the projections and one the ring writes. Neither buffer overlaps buf_normed_ in scratch_heap_.
        DFlashKvWriteParams kp{
            sub_u, Hkv, D_h, static_cast<uint32_t>(pos_start + done), win, dcfg.rope_theta, dcfg.rms_eps, eff_rope_offset
        };
        const size_t kv_slice_bytes = static_cast<size_t>(sub_u) * Hkv * D_h * sizeof(float);
        const size_t total_kv_bytes = kv_slice_bytes * static_cast<size_t>(dcfg.num_layers);
        const bool can_batch_kv =
            (H < 6144u) &&
            (total_kv_bytes <= [(id<MTLBuffer>)buf_qkv_ length]) &&
            (total_kv_bytes <= [(id<MTLBuffer>)buf_z_ length]);
        if (can_batch_kv) {
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                const size_t off = static_cast<size_t>(l) * kv_slice_bytes;
                encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_normed_, 0, buf_qkv_, off, sub_u, false);
                encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_normed_, 0, buf_z_,   off, sub_u, false);
            }
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_kv_write_];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                const size_t off = static_cast<size_t>(l) * kv_slice_bytes;
                bind_buffers(enc, {{buf_qkv_, off}, {buf_z_, off}, dl.k_norm, df_k_cache_[l], df_v_cache_[l]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub_u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            barrier();
        } else {
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                if (sub_u <= 8u && pso_df_qkv_fused_ != nil &&
                    dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u && dl.v_proj.in_dim == dl.k_proj.in_dim) {
                    dflash_->encode_qkv_fused(enc, pso_df_kv_fused_gen_, nullptr, dl.k_proj, dl.v_proj,
                                              buf_normed_, 0, nil, 0, buf_k_, 0, buf_v_, 0, sub_u);
                } else {
                    encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_normed_, 0, buf_k_, 0, sub_u, false);
                    encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_normed_, 0, buf_v_, 0, sub_u, false);
                    barrier();
                }

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_kv_write_];
                bind_buffers(enc, {buf_k_, buf_v_, dl.k_norm, df_k_cache_[l], df_v_cache_[l]});
                [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub_u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            }
        }
        done += sub;
    }
}

void Qwen38Model::encode_dflash_context_commit_mrope(
    id enc_id, int cap_row_off, int n_rows, int pos_start, const int* pos3d_cap, int end_rope_delta
) {
    if (n_rows <= 0) return;
    if (!pos3d_cap) {
        encode_dflash_context_commit(enc_id, cap_row_off, n_rows, pos_start);
        return;
    }
    // Splits the captured rows into runs with a constant rope_offset = pos3d_t - pos. Text tokens get the
    // M-RoPE temporal position that decode uses (pos + rope_delta_). An image span takes the offset of the
    // text run after it, so its positions keep increasing.
    int r = 0;
    while (r < n_rows) {
        const int t_r = pos3d_cap[static_cast<size_t>(r) * 3 + 0];
        const int d_r = t_r - (pos_start + r);
        // An image span is a run of tokens that share the temporal coordinate t_r.
        if (r + 1 < n_rows && pos3d_cap[static_cast<size_t>(r + 1) * 3 + 0] == t_r) {
            int end_img = r + 1;
            while (end_img < n_rows && pos3d_cap[static_cast<size_t>(end_img) * 3 + 0] == t_r) {
                ++end_img;
            }
            const int img_delta = (end_img < n_rows)
                ? (pos3d_cap[static_cast<size_t>(end_img) * 3 + 0] - (pos_start + end_img))
                : end_rope_delta;
            // Fold the following text run that has the same img_delta into this commit call.
            int end_run = end_img;
            while (end_run < n_rows) {
                const int tr = pos3d_cap[static_cast<size_t>(end_run) * 3 + 0];
                if (end_run + 1 < n_rows && pos3d_cap[static_cast<size_t>(end_run + 1) * 3 + 0] == tr) break;
                if (tr - (pos_start + end_run) != img_delta) break;
                ++end_run;
            }
            encode_dflash_context_commit(enc_id, cap_row_off + r, end_run - r, pos_start + r, img_delta);
            r = end_run;
        } else {
            int end_txt = r + 1;
            while (end_txt < n_rows) {
                const int tr = pos3d_cap[static_cast<size_t>(end_txt) * 3 + 0];
                if (end_txt + 1 < n_rows && pos3d_cap[static_cast<size_t>(end_txt + 1) * 3 + 0] == tr) break;
                if (tr - (pos_start + end_txt) != d_r) break;
                ++end_txt;
            }
            encode_dflash_context_commit(enc_id, cap_row_off + r, end_txt - r, pos_start + r, d_r);
            r = end_txt;
        }
    }
}

void Qwen38Model::encode_dflash_draft_step(id enc_id, int start_pos) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const DFlashConfig& dcfg = dflash_->config();
    const uint32_t B   = static_cast<uint32_t>(dcfg.block_size);
    const uint32_t P   = B - 1u;
    const uint32_t H   = static_cast<uint32_t>(dcfg.hidden_size);
    const uint32_t Hq  = static_cast<uint32_t>(dcfg.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(dcfg.num_kv_heads);
    const uint32_t D_h = static_cast<uint32_t>(dcfg.head_dim);
    const uint32_t gs  = static_cast<uint32_t>(dcfg.conv_group_size);
    const uint32_t win = static_cast<uint32_t>(dcfg.sliding_window);
    const float eps    = dcfg.rms_eps;

    // 0. Commit the context rows deferred from the previous step, in this command buffer.
    if (df_pending_commit_ > 0) {
        encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
        df_kv_len_ = df_pending_pos_ + df_pending_commit_;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
    }

    // 1. Embed [anchor_id, MASK ...] with the target's embed_tokens_ into buf_df_h_ (FP32 [B, H]).
    if (!use_cpu_embed_) {
        EmbedParams ep{B, H, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
        bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_df_ids_, buf_df_h_});
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const int valid_ctx    = std::max(0, df_kv_len_ - df_ring_valid_from_);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, dcfg.sliding_window));
    const uint32_t df_gqa  = Hq / std::max(1u, Hkv);
    const uint32_t num_splits = choose_split_kv(
        eff_ctx + B, B, Hq, Hkv, D_h, 0u,
        static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
        ctx_.estimated_bandwidth_gbs(),
        static_cast<uint32_t>(max_split_slots_));
    const DFlashNormParams np_b{B, H, eps};
    const DFlashConvParams cp_prep{B, H, gs, 0u};
    const uint32_t conv_prep_x = ((H & 3u) == 0u && (gs & 3u) == 0u) ? (H >> 2u) : H;
    const DFlashConvNormParams cnp_mid{B, H, gs, 1u, 0u, eps};
    const DFlashConvNormParams cnp_fin{B, H, gs, 1u, 1u, eps};
    const DFlashQkvPrepParams qkvp{B, Hq, Hkv, D_h, static_cast<uint32_t>(start_pos), dcfg.rope_theta, eps, rope_delta_};
    UnifiedAttnParams df_up{};
    df_up.Q_batch       = B;
    df_up.kv_len        = static_cast<uint32_t>(df_kv_len_);
    df_up.q_start_pos   = static_cast<uint32_t>(start_pos);
    df_up.num_splits    = num_splits;
    df_up.scale_log2    = (1.0f / std::sqrt(static_cast<float>(dcfg.head_dim))) * 1.4426950408889634f;
    df_up.window_size   = win;
    // With mask_mode == 2, sink_tokens carries df_ring_valid_from_, so ring slots that were not written
    // (for example after a restore) are not attended.
    df_up.sink_tokens   = static_cast<uint32_t>(std::max(0, df_ring_valid_from_));
    df_up.ring_capacity = win;
    df_up.mask_mode     = 2u;
    df_up.mask_base_pos = static_cast<uint32_t>(start_pos);
    df_up.min_q_pos     = static_cast<uint32_t>(start_pos);
    df_up.max_q_pos     = static_cast<uint32_t>(start_pos) + B - 1u;
    df_up.num_q_heads   = Hq;
    df_up.num_kv_heads  = Hkv;
    df_up.head_dim      = D_h;
    df_up.flags         = UATTN_FLAG_OUT_F16 | UATTN_FLAG_Q_HALF_H8;

    // 2. DFlash decoder layers. Only the layer-0 input norm is a separate dispatch: the post-attention norms,
    //    the later input norms and the final norm are fused into the conv-finish kernels.
    if (dcfg.num_layers > 0) {
        const DFlashLayerWeights& dl0 = dflash_->layer(0);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_rmsnorm_f16_];
        bind_buffers(enc, {buf_df_h_, dl0.input_layernorm, buf_df_x_});
        [enc setBytes:&np_b length:sizeof(np_b) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const uint32_t conv_G = (gs > 0u) ? (H / gs) : 0u;
    const bool can_df_kp_conv =
        (pso_df_kp_conv_prep_ != nil && B >= 1u && B <= 8u &&
         dcfg.conv_kernel_size == 2 && conv_G > 0u && (H % gs) == 0u);
    const bool can_df_qkv = (pso_df_qkv_fused_ != nil);
    const bool can_df_oproj_conv =
        (pso_df_oproj_conv_fin_add_ != nil && pso_df_rmsnorm_apply_f16_ != nil &&
         B >= 1u && B <= 8u && dcfg.conv_kernel_size == 2 &&
         [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(B, H));
    const bool can_df_sk_conv =
        (pso_df_sk_conv_fin_add_p1_ != nil && pso_df_rmsnorm_apply_f16_ != nil &&
         B >= 1u && B <= 8u && dcfg.conv_kernel_size == 2 &&
         [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(B, H));

    for (int l = 0; l < dcfg.num_layers; ++l) {
        const DFlashLayerWeights& dl = dflash_->layer(l);

        // 2a. attn_conv kernel projection and conv prepare, into buf_df_dyn_ and buf_df_x2_.
        if (can_df_kp_conv && dl.attn_kernel_proj.out_dim == 4u * conv_G && dl.attn_kernel_proj.in_dim == H) {
            dflash_->encode_kernel_proj_conv_prep(
                enc, pso_df_kp_conv_prep_, dl.attn_kernel_proj, dl.attn_base_kernel,
                buf_df_x_, 0, buf_df_dyn_, 0, buf_df_x2_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.attn_kernel_proj), buf_df_x_, 0, buf_df_dyn_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_prep_f16_];
            bind_buffers(enc, {buf_df_x_, buf_df_dyn_, dl.attn_base_kernel, buf_df_x2_});
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(conv_prep_x, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2b. Q, K and V projections, then q_norm, k_norm and RoPE over the full head dimension.
        if (can_df_qkv && dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u &&
            dl.q_proj.in_dim == dl.k_proj.in_dim && dl.v_proj.in_dim == dl.k_proj.in_dim) {
            dflash_->encode_qkv_fused(
                enc, pso_df_qkv_fused_, &dl.q_proj, dl.k_proj, dl.v_proj,
                buf_df_x2_, 0, buf_q_, 0, buf_k_, 0, buf_v_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.q_proj), buf_df_x2_, 0, buf_q_, 0, B, false);
            encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_df_x2_, 0, buf_k_, 0, B, false);
            encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_df_x2_, 0, buf_v_, 0, B, false);
            barrier();
        }

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_qkv_prep_];
        bind_buffers(enc, {buf_q_, buf_k_, buf_v_, dl.q_norm, dl.k_norm, buf_df_q_h_, buf_df_kn_, buf_df_vn_});
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        // 2c. Bidirectional sliding-window attention over the ring and the block rows. The block rows are read
        //     from buf_df_kn_ and buf_df_vn_ and are not written to the ring.
        {
            const uint32_t df_n_qtiles = ceil_div(B * df_gqa, 16u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_unified_attn_p1_];
            bind_buffers(enc, {buf_df_q_h_, df_k_cache_[l], df_v_cache_[l], buf_dummy_, buf_dummy_, buf_dummy_});
            [enc setBuffer:(id<MTLBuffer>)((num_splits == 1u) ? buf_df_attn_out_ : buf_split_o_) offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)((num_splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
            [enc setBytes:&df_up length:sizeof(df_up) atIndex:8];
            bind_buffers(enc, {buf_dummy_, buf_dummy_, buf_dummy_, buf_df_kn_, buf_df_vn_}, 9);
            [enc dispatchThreadgroups:MTLSizeMake(df_n_qtiles, Hkv, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (num_splits > 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_unified_attn_p2_];
                bind_buffers(enc, {buf_split_o_, buf_split_m_, buf_dummy_, buf_df_attn_out_});
                [enc setBytes:&df_up length:sizeof(df_up) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            }
        }

        // 2d. o_proj, attn_conv finish, residual add into buf_df_h_, then post_attention_layernorm into buf_df_x_.
        if (can_df_oproj_conv && dl.o_proj.out_dim == H && dl.o_proj.in_dim > 0u && (dl.o_proj.in_dim & 63u) == 0u) {
            dflash_->encode_o_proj_conv_fin_norm(
                enc, pso_df_oproj_conv_fin_add_, pso_df_rmsnorm_apply_f16_,
                dl.o_proj, dl.attn_base_kernel, dl.post_attention_layernorm,
                buf_df_attn_out_, 0, buf_df_dyn_, 0, buf_df_h_, 0,
                buf_df_o_, 0, buf_df_x_, 0, B, 0u);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.o_proj), buf_df_attn_out_, 0, buf_df_o_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_fin_norm_f16_];
            bind_buffers(enc, {buf_df_o_, buf_df_dyn_, dl.attn_base_kernel, buf_df_h_, dl.post_attention_layernorm,
                               buf_df_x_});
            [enc setBytes:&cnp_mid length:sizeof(cnp_mid) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2e. mlp_conv kernel projection and conv prepare, into buf_df_dyn_ and buf_df_x2_.
        if (can_df_kp_conv && dl.mlp_kernel_proj.out_dim == 4u * conv_G && dl.mlp_kernel_proj.in_dim == H) {
            dflash_->encode_kernel_proj_conv_prep(
                enc, pso_df_kp_conv_prep_, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                buf_df_x_, 0, buf_df_dyn_, 0, buf_df_x2_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.mlp_kernel_proj), buf_df_x_, 0, buf_df_dyn_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_prep_f16_];
            bind_buffers(enc, {buf_df_x_, buf_df_dyn_, dl.mlp_base_kernel, buf_df_x2_});
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(conv_prep_x, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2f. SwiGLU, down_proj (split-K when it fits), then mlp_conv finish, residual add and the next norm.
        encode_swiglu(enc, as_q4(dl.gate_proj), as_q4(dl.up_proj), buf_df_x2_, 0, buf_mlp_gate_, B, /*rows8=*/true);
        barrier();

        const bool is_last_df = (l + 1 == dcfg.num_layers);
        const TensorView& next_norm_w = is_last_df ? dflash_->norm() : dflash_->layer(l + 1).input_layernorm;
        if (B >= 2u && B <= 8u && dl.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) &&
            dl.down_proj.in_dim >= 6144u && (can_df_sk_conv || pso_df_sk_reduce_conv_fin_norm_f16_ != nil)) {
            const uint32_t sk = (dl.down_proj.in_dim >= 12288u) ? 8u : 2u;
            QmmSkParams sp{B, dl.down_proj.out_dim, dl.down_proj.in_dim, 0u, sk};
            id dn_sk_pso = lin_pso(as_q4(dl.down_proj), sk == 8u ? kgen::LIN8_P8 : kgen::LIN8_P);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)dn_sk_pso];
            bind_buffers(enc, {dl.down_proj.w, dl.down_proj.s, dl.down_proj.b, buf_mlp_gate_, buf_sk_part_});
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(dl.down_proj.out_dim, 32u), 1, sk)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (can_df_sk_conv) {
                dflash_->encode_sk_reduce_conv_fin_norm(
                    enc, pso_df_sk_conv_fin_add_p1_, pso_df_rmsnorm_apply_f16_,
                    dl.mlp_base_kernel, next_norm_w,
                    buf_sk_part_, 0, buf_df_dyn_, 0, buf_df_h_, 0,
                    buf_df_o_, 0, buf_df_x_, 0, B, sk, is_last_df ? 1u : 0u);
            } else {
                DFlashSkConvNormParams scnp{B, H, gs, 1u, is_last_df ? 1u : 0u, sk, eps};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_sk_reduce_conv_fin_norm_f16_];
                bind_buffers(enc, {buf_sk_part_, buf_df_dyn_, dl.mlp_base_kernel, buf_df_h_, next_norm_w, buf_df_x_});
                [enc setBytes:&scnp length:sizeof(scnp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.down_proj), buf_mlp_gate_, 0, buf_df_o_, 0, B, false);
            barrier();

            const DFlashConvNormParams& cnp_use = is_last_df ? cnp_fin : cnp_mid;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_fin_norm_f16_];
            bind_buffers(enc, {buf_df_o_, buf_df_dyn_, dl.mlp_base_kernel, buf_df_h_, next_norm_w, buf_df_x_});
            [enc setBytes:&cnp_use length:sizeof(cnp_use) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    // 3. Selector hidden_proj, then the Q4 lm_head over the draft vocabulary with top-k selection (df_sel_top_k_).
    if (dcfg.num_layers == 0) {
        const TensorView& fnorm = dflash_->norm();
        DFlashNormParams np_p{P, H, eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_rmsnorm_f16_];
        bind_buffers(enc, {{buf_df_h_, static_cast<size_t>(H) * sizeof(float)}, fnorm, buf_df_x_});
        [enc setBytes:&np_p length:sizeof(np_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    {
        const TensorView& hp = dflash_->selector_hidden_proj();
        DFlashHiddenProjParams hpp{P, static_cast<uint32_t>(dcfg.selector_rank), H};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_hidden_proj_f16_];
        bind_buffers(enc, {buf_df_x_, hp, buf_df_sel_h_});
        [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(hpp.R, 4u), ceil_div(P, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // A draft vocabulary smaller than the full one goes through the row map; the full vocabulary needs no map.
    const uint32_t v_full = static_cast<uint32_t>(vocab_size_);
    const uint32_t rmap_cap_base = std::min<uint32_t>(draft_row_map_cap_, v_full);
    if (buf_draft_row_map_ != nil && draft_vocab_size_ < v_full &&
        draft_vocab_size_ <= rmap_cap_base && draft_vocab_size_ > draft_vbase_) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    const bool use_rmap = (buf_draft_row_map_ != nil &&
                           draft_vocab_size_ < v_full &&
                           draft_vocab_size_ <= draft_vbase_ && draft_row_count_ > 0u);
    DFlashGpuLmHeadArgs lha{};
    lha.x_f16_buf       = buf_df_x_;
    lha.row_map_buf     = use_rmap ? buf_draft_row_map_ : nil;
    lha.logits_buf      = buf_mtp_logits_;
    lha.part_cands_buf  = buf_df_topk_part_;
    lha.out_cands_buf   = buf_df_topk_out_;
    lha.num_rows        = P;
    lha.v_eff           = use_rmap
        ? draft_row_count_
        : std::min<uint32_t>(draft_vocab_size_, static_cast<uint32_t>(vocab_size_));
    lha.max_part_chunks = std::max<uint32_t>(256u, ceil_div(static_cast<uint32_t>(vocab_size_), 2048u));
    lha.top_k           = df_sel_top_k_;
    if (pso_df_lmhead_q4_topk16_p1_ != nil) {
        dflash_->encode_lmhead_topk(enc, pso_df_lmhead_q4_topk16_p1_, pso_df_topk16_p2_,
                                    lm_head_.w, lm_head_.s, lm_head_.b, lha, ctx_.estimated_gpu_cores());
    } else {
        dflash_->encode_lmhead_topk_fast(enc, pso_df_lmhead_q4_, pso_df_topk16_p1_idx_, pso_df_topk16_p2_,
                                         lm_head_.w, lm_head_.s, lm_head_.b, lha);
    }
}

// ============================================================================
// Wide-DAG (M <= 192) verification, with Quest page selection per block of 8 rows
// ============================================================================
void Qwen38Model::ensure_wide_dag_buffers(uint32_t cap_m, bool need_cands, bool need_logits) {
    const uint32_t target_cap = (cap_m <= 64u) ? 64u : ((cap_m <= 128u) ? 128u : WIDE_DAG_MAX_NODES);
    if (wide_rec_cap_ < target_cap) {
        wide_rec_qkv_.resize(static_cast<size_t>(num_layers_), nil);
        wide_rec_a_.resize(static_cast<size_t>(num_layers_), nil);
        wide_rec_b_.resize(static_cast<size_t>(num_layers_), nil);
        for (int i = 0; i < num_layers_; ++i) {
            if (!layers_[i].is_linear) continue;
            wide_rec_qkv_[i] = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_conv_dim_ * sizeof(float));
            wide_rec_a_[i]   = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_num_v_heads_ * sizeof(float));
            wide_rec_b_[i]   = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_num_v_heads_ * sizeof(float));
        }
        wide_rec_cap_ = target_cap;
    }
    if (need_logits && buf_wide_logits_ == nil) {
        buf_wide_logits_ = ctx_.alloc_private(static_cast<size_t>(WIDE_LM_STRIPE) * vocab_size_ * sizeof(float));
    }
    if (buf_wide_am_parts_ == nil) {
        const size_t n_parts_max = std::max<size_t>(128u, ceil_div(static_cast<uint32_t>(vocab_size_), 64u));
        buf_wide_am_parts_ = ctx_.alloc_private(static_cast<size_t>(WIDE_DAG_MAX_NODES) * n_parts_max * 8ull);
    }
    if (buf_wide_argmax_ == nil) {
        buf_wide_argmax_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(uint32_t));
    }
    if (buf_wide_row_max_ == nil) {
        buf_wide_row_max_ = ctx_.alloc_private(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(float));
    }
    if (buf_wide_cnt_ == nil) {
        buf_wide_cnt_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(uint32_t));
    }
    if (need_cands && buf_wide_cands_ == nil) {
        buf_wide_cands_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * MAX_VERIFY_CANDS * sizeof(LogitCand));
    }
    if (sparse_kv_budget_ > 0 && buf_wide_quest_scores_ == nil) {
        constexpr uint32_t MAX_QB = 24u; // ceil_div(192, 8)
        buf_wide_quest_scores_ = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * 7ull * QUEST_SCORE_STRIDE * sizeof(float));
        buf_wide_quest_pages_  = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * QUEST_MAX_ACTIVE_PAGES * sizeof(uint32_t));
        buf_wide_quest_counts_ = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * sizeof(uint32_t));
    }
}

void Qwen38Model::encode_wide_dag_attn_gdn(
    id enc_id, int layer_idx, id hid_buf, const WideDag& dag,
    const HlDfsPlan& hl_plan, int pre_pos, uint32_t min_q_pos, uint32_t max_kv_pos
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const LayerWeights& lw = layers_[layer_idx];
    LayerState& st = states_[layer_idx];
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t M = dag.n_nodes;

    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {hid_buf, lw.input_norm, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    if (!lw.is_linear) {
        // Full-attention layer: Q/K/V projections, tree-RoPE Q and KV prep, Quest when enabled, attention, o_proj.
        encode_qmm_q4_f16x(enc, lw.q_proj, buf_normed_, 0, buf_qkv_, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.k_proj, buf_normed_, 0, buf_k_,   0, M, false);
        encode_qmm_q4_f16x(enc, lw.v_proj, buf_normed_, 0, buf_v_,   0, M, false);
        barrier();

        const uint32_t kv_len = static_cast<uint32_t>(pre_pos + static_cast<int>(M));
        FullAttnParams fp{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(pre_pos), kv_len,
            rope_theta_, rms_eps_, 1.0f / std::sqrt(static_cast<float>(head_dim_)),
            1u, rope_delta_, 0u, 0u
        };
        WideTreeRoPEParams rp{};
        rp.depth_base_pos = static_cast<uint32_t>(pre_pos);
        std::memcpy(rp.depth, dag.depth, sizeof(rp.depth));

        use_kv_slab_resources(enc, layer_idx, /*write=*/true);
        encode_fa_q_prep(enc, lw.q_norm, fp, /*is_hier=*/false, 3u, /*use_tree_buf=*/false, &rp);
        encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil, 3u, /*use_tree_buf=*/false, &rp);
        barrier();

        // Quest block-sparse page scoring, done per block of 8 query rows.
        const uint32_t total_pages  = ceil_div(kv_len, QUEST_PAGE_SIZE);
        const uint32_t budget_pages = (sparse_kv_budget_ > 0)
            ? std::min<uint32_t>(QUEST_MAX_ACTIVE_PAGES,
                                 std::max<uint32_t>(QUEST_SINK_PAGES + QUEST_RECENT_PAGES + 16u,
                                                    static_cast<uint32_t>(sparse_kv_budget_) / QUEST_PAGE_SIZE))
            : 0u;
        const bool use_quest = (sparse_kv_budget_ > 0 && st.k_bounds != nil &&
                                buf_wide_quest_scores_ != nil && total_pages > budget_pages + 64u &&
                                total_pages > QUEST_SINK_PAGES + QUEST_RECENT_PAGES &&
                                total_pages <= QUEST_SCORE_STRIDE &&
                                head_dim_ == 256 && num_heads_ == num_kv_heads_ * 6);
        if (use_quest) {
            const uint32_t recent_start_page = total_pages - QUEST_RECENT_PAGES;
            const uint32_t num_qb = ceil_div(M, 8u);
            QuestParams qp{
                kv_len, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_), M,
                static_cast<uint32_t>(st.quest_built_pages), recent_start_page, total_pages,
                QUEST_SINK_PAGES, recent_start_page, budget_pages, QUEST_MAX_ACTIVE_PAGES, QUEST_SCORE_STRIDE
            };
            if (qp.end_page > qp.start_page) {
                use_kv_slab_resources(enc, layer_idx, /*write=*/false);
                encode_quest_build_bounds(enc, qp, /*is_paged=*/true, layer_idx, nil, nil, st.k_bounds);
                barrier();
                st.quest_built_pages = static_cast<int>(qp.end_page);
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_score_pages_mblock8_];
            bind_buffers(enc, {buf_q_, st.k_bounds, buf_wide_quest_scores_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 16, ceil_div(num_qb, 4u))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_select_topk_mblock8_];
            bind_buffers(enc, {buf_wide_quest_scores_, buf_wide_quest_pages_, buf_wide_quest_counts_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, num_qb, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // Attention with the DAG masks (mask_mode == 1), over the Quest-selected pages when Quest is active.
        const uint32_t Hq  = static_cast<uint32_t>(num_heads_);
        const uint32_t Hkv = static_cast<uint32_t>(num_kv_heads_);
        const uint32_t D   = static_cast<uint32_t>(head_dim_);
        const uint32_t gqa = Hq / std::max(1u, Hkv);
        const bool use_bq48 = (D == 256u && M * gqa > 24u && pso_unified_attn_p1_2d_bq48_ != nil &&
                               [(id<MTLComputePipelineState>)pso_unified_attn_p1_2d_bq48_ maxTotalThreadsPerThreadgroup] >= 384u);
        const bool use_2d   = (!use_bq48 && D == 256u && M * gqa > 8u && pso_unified_attn_p1_2d_ != nil);
        const uint32_t BQ   = use_bq48 ? 48u : ((D == 256u) ? 24u : 16u);
        const uint32_t tg_p1 = use_bq48 ? 384u : (use_2d ? 192u : 128u);
        const uint32_t qm  = kv_bits_to_quant_mode(kv_bits_);
        const uint32_t eff_kv = use_quest ? std::min(kv_len, budget_pages * QUEST_PAGE_SIZE) : kv_len;
        const uint32_t splits = choose_split_kv(
            eff_kv, M, Hq, Hkv, D, qm,
            static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
            ctx_.estimated_bandwidth_gbs(),
            static_cast<uint32_t>(max_split_slots_),
            BQ);

        UnifiedAttnParams up{};
        up.Q_batch           = M;
        up.kv_len            = kv_len;
        up.q_start_pos       = static_cast<uint32_t>(pre_pos);
        up.num_splits        = splits;
        up.scale_log2        = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;
        up.window_size       = 0u;
        up.sink_tokens       = 0u;
        up.ring_capacity     = 0u;
        up.mask_mode         = 1u;
        up.mask_base_pos     = static_cast<uint32_t>(pre_pos);
        up.min_q_pos         = min_q_pos;
        up.max_q_pos         = max_kv_pos;
        up.use_page_table    = use_quest ? 3u : 2u;
        up.num_active_pages  = use_quest ? budget_pages : 0u;
        up.page_table_stride = use_quest ? QUEST_MAX_ACTIVE_PAGES : 0u;
        up.num_q_heads       = Hq;
        up.num_kv_heads      = Hkv;
        up.head_dim          = D;
        up.flags             = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16 |
                               (use_quest ? (UATTN_FLAG_PAGE_COUNTS | WIDE_UATTN_FLAG_QUEST_PER_QBLOCK) : 0u);
        up.pad0              = 0u;

        use_kv_slab_resources(enc, layer_idx, /*write=*/false);
        id pso_wide_p1 = use_bq48 ? pso_unified_attn_p1_2d_bq48_
                                  : (use_2d ? pso_unified_attn_p1_2d_ : pso_unified_attn_p1_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_wide_p1];
        bind_buffers(enc, {buf_q_, st.buf_slab_table, buf_kv_page_table_, buf_dummy_, buf_dummy_, buf_z_});
        [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_attn_out_ : buf_split_o_) offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)buf_dag_masks_ offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_wide_quest_pages_ : buf_dummy_) offset:0 atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_wide_quest_counts_ : buf_dummy_) offset:0 atIndex:11];
        bind_buffers(enc, {buf_dummy_, buf_dummy_}, 12);
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(M * gqa, BQ), Hkv, splits)
            threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];

        if (splits > 1u) {
            barrier();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_unified_attn_p2_];
            bind_buffers(enc, {buf_split_o_, buf_split_m_, buf_z_, buf_attn_out_});
            [enc setBytes:&up length:sizeof(up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();

        encode_qmm_q4_f16x(enc, lw.o_proj, buf_attn_out_, 0, hid_buf, 0, M, true);
        barrier();
        return;
    }

    // Linear (GatedDeltaNet) layer: the projections are written into wide_rec_{qkv,a,b}_[layer_idx].
    id qkv_buf = wide_rec_qkv_[layer_idx];
    id a_buf   = wide_rec_a_[layer_idx];
    id b_buf   = wide_rec_b_[layer_idx];

    encode_qmm_q4_f16x(enc, lw.in_proj_qkv, buf_normed_, 0, qkv_buf, 0, M, false);
    encode_qmm_q4_f16x(enc, lw.in_proj_z,   buf_normed_, 0, buf_z_,  0,       M, false);
    if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_buf, b_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_in_proj_ab16_f16x_];
        bind_buffers(enc, {lw.in_proj_a.w, lw.in_proj_a.s, lw.in_proj_a.b, lw.in_proj_b.w, lw.in_proj_b.s,
                           lw.in_proj_b.b, buf_normed_, a_buf, b_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_qmm_q4_f16x(enc, lw.in_proj_b, buf_normed_, 0, b_buf, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.in_proj_a, buf_normed_, 0, a_buf, 0, M, false);
    }
    barrier();

    // Tree GDN prework over wide_rec_qkv_[layer_idx], with the parent links taken from the DAG.
    const bool use_wide_wy64 = (M <= 64u &&
                                lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                pso_gdn_tree_wy_factor_m64_ != nil &&
                                pso_gdn_tree_wy_verify_m64_ != nil &&
                                pso_gdn_tree_wy_commit_ != nil);
    const int lin_idx = lin_layer_index_[static_cast<size_t>(layer_idx)];
    if (use_wide_wy64) ensure_wide_wy_buffers();
    const bool run_wide_wy64 = use_wide_wy64 && (buf_wide_wy_k_ != nil) && (lin_idx >= 0);
    {
        GdnPrepParams pp{dag.n_nodes, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                         static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        WideTreePreworkParams wp = dag.build_prework_params();
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_wide_];
        bind_buffers(enc, {qkv_buf, lw.conv1d_w, st.conv_state, st.conv_state, buf_qkv_conv_, buf_q_});
        if (run_wide_wy64) {
            [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_k_ offset:static_cast<size_t>(lin_idx) * wide_wy_k_stride_ atIndex:6];
        } else {
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
        }
        bind_buffers(enc, {a_buf, b_buf, lw.A_log, lw.dt_bias, buf_g_, buf_beta_}, 7);
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&wp length:sizeof(wp) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, ceil_div(M, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
    }

    if (run_wide_wy64) {
        // Tree-WY verify for M <= 64, in FP32. The rank-L commit reuses its factors, so no replay is needed.
        const size_t wy_k_off = static_cast<size_t>(lin_idx) * wide_wy_k_stride_;
        const size_t wy_u_off = static_cast<size_t>(lin_idx) * wide_wy_u_stride_;
        const size_t wy_g_off = static_cast<size_t>(lin_idx) * wide_wy_gamma_stride_;
        GdnTreeWy64Params w64{};
        w64.M        = M;
        w64.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
        w64.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
        w64.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
        w64.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
        w64.v_stride = static_cast<uint32_t>(lin_conv_dim_);
        w64.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
        w64.slot_base = 0u;
        w64.out_base  = 0u;
        for (uint32_t t = 0u; t < M; ++t) {
            w64.parent[t] = dag.parent[t];
            w64.mask64[t] = dag.mask64[t][0];
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_factor_m64_];
        bind_buffers(enc, {buf_q_, {buf_wide_wy_k_, wy_k_off}, buf_qkv_conv_, buf_g_, buf_beta_,
                           {buf_wide_wy_scratch_, wide_wy_off_W_}, {buf_wide_wy_scratch_, wide_wy_off_Utilde_},
                           {buf_wide_wy_scratch_, wide_wy_off_M_}, {buf_wide_wy_gamma_, wy_g_off},
                           {buf_wide_wy_scratch_, wide_wy_off_dec_}});
        [enc setBytes:&w64 length:sizeof(w64) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(lin_num_v_heads_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_verify_m64_];
        bind_buffers(enc, {buf_q_, {buf_wide_wy_scratch_, wide_wy_off_W_}, {buf_wide_wy_scratch_, wide_wy_off_Utilde_},
                           {buf_wide_wy_scratch_, wide_wy_off_M_}, {buf_wide_wy_scratch_, wide_wy_off_dec_},
                           st.ssm_state, buf_attn_out_, {buf_wide_wy_u_, wy_u_off}});
        [enc setBytes:&w64 length:sizeof(w64) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                              static_cast<uint32_t>(lin_num_v_heads_), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
    } else {
        // Heavy-light tree GDN recurrence with up to 7 state slots; the 4-slot kernel is used when the plan fits it.
        const bool use_s4 = hl_plan.fits_s4_kernel();
        id pso_hl = use_s4 ? pso_gdn_rec_tree_hl_bf16_s4_ : pso_gdn_rec_tree_hl_bf16_;
        const uint32_t tg_y = use_s4 ? 4u : 2u;
        GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                        static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                        static_cast<uint32_t>(lin_conv_dim_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_hl];
        bind_buffers(enc, {buf_q_, buf_k_, buf_qkv_conv_, buf_g_, buf_beta_, st.ssm_state, buf_attn_out_});
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc setBytes:&hl_plan.params length:sizeof(hl_plan.params) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
            threadsPerThreadgroup:MTLSizeMake(32, tg_y, 1)];
        barrier();
    }

    // Gated RMSNorm, then out_proj with residual add into hid_buf.
    {
        GdnNormParams np{M, static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_head_v_dim_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_];
        bind_buffers(enc, {buf_attn_out_, buf_z_, lw.gdn_norm, buf_gdn_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(lin_num_v_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    }
    encode_qmm_q4_f16x(enc, lw.out_proj, buf_gdn_normed_, 0, hid_buf, 0, M, true);
    barrier();
}

void Qwen38Model::encode_wide_dag_lmhead_verify(
    id enc_id, id hid_buf, uint32_t M, bool is_greedy, float compact_margin, float repeat_penalty
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t V = static_cast<uint32_t>(vocab_size_);

    // Final RMSNorm into buf_normed_[0 .. M-1] (FP16).
    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    bind_buffers(enc, {hid_buf, final_norm_, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    // Greedy path: tiled Q4 lm_head fused with a per-tile maximum, then argmax. No logits are stored.
    // Used when M nearly fills its 64-row tiles (M mod 64 is 0 or at least 49).
    const uint32_t m_rem64 = M & 63u;
    const bool aligned_for_fused64 = (M >= 49u) && (m_rem64 == 0u || m_rem64 >= 49u);
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    id lmh_tiled_pso = lmh_a16 ? pso_qmm_q4_tiled_lmhead_max_f16x_a16_ : pso_qmm_q4_tiled_lmhead_max_f16x_;
    if (is_greedy && lmh_tiled_pso != nil && aligned_for_fused64) {
        const uint32_t n_tiles = ceil_div(V, 64u);
        const uint32_t m_tiles = ceil_div(M, 64u);
        QmmParams qp{M, lm_head_.out_dim, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)lmh_tiled_pso];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_wide_am_parts_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, m_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
        bind_buffers(enc, {buf_wide_am_parts_, buf_wide_argmax_});
        [enc setBytes:&n_tiles length:sizeof(n_tiles) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // Otherwise run the lm_head in stripes of WIDE_LM_STRIPE rows, each followed by argmax or candidate
    // compaction; buf_wide_logits_ holds one stripe. For sampled decoding with compact_margin <= 0 and
    // M > WIDE_LM_STRIPE nothing runs here: buf_normed_ stays valid and try_forward_wide_dag computes rows on demand.
    if (!is_greedy && compact_margin <= 0.0f && M > WIDE_LM_STRIPE) {
        return;
    }
    // buf_wide_logits_ is allocated only when the striped lm_head runs.
    if (buf_wide_logits_ == nil) {
        buf_wide_logits_ = ctx_.alloc_private(static_cast<size_t>(WIDE_LM_STRIPE) * vocab_size_ * sizeof(float));
    }
    const uint32_t n_tg_am = 128u;
    for (uint32_t r0 = 0u; r0 < M; r0 += WIDE_LM_STRIPE) {
        const uint32_t rm = std::min(WIDE_LM_STRIPE, M - r0);
        const size_t x_off = static_cast<size_t>(r0) * hidden_size_ * sizeof(uint16_t);
        encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, x_off, buf_wide_logits_, 0, rm, false);
        barrier();

        if (is_greedy) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
            bind_buffers(enc, {buf_wide_logits_, buf_wide_am_parts_});
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            bind_buffers(enc, {buf_wide_am_parts_, {buf_wide_argmax_, static_cast<size_t>(r0) * sizeof(uint32_t)}});
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r0 + rm < M) barrier();
        } else if (compact_margin > 0.0f) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
            bind_buffers(enc, {buf_wide_logits_, buf_wide_am_parts_});
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            VerifyCompactParams vcp{V, n_tg_am, MAX_VERIFY_CANDS, compact_margin, repeat_penalty};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_max2_];
            bind_buffers(enc, {buf_wide_am_parts_, {buf_wide_row_max_, static_cast<size_t>(r0) * sizeof(float)},
                               {buf_wide_cnt_, static_cast<size_t>(r0) * sizeof(uint32_t)}});
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_compact_];
            bind_buffers(enc, {buf_wide_logits_, {buf_wide_row_max_, static_cast<size_t>(r0) * sizeof(float)},
                               {buf_wide_cands_, static_cast<size_t>(r0) * MAX_VERIFY_CANDS * sizeof(LogitCand)},
                               {buf_wide_cnt_, static_cast<size_t>(r0) * sizeof(uint32_t)}});
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r0 + rm < M) barrier();
        }
    }
}

double Qwen38Model::estimate_verify_ms(int M, bool is_wide) const {
    // Latency model T(M) in milliseconds. The constants are priors for a 40-core GPU at 546 GB/s and the
    // 64-layer reference model. They are scaled by bandwidth, core count, model size and KV precision, and
    // replaced by measured GPU-time EMAs once those exist.
    if (M <= 0) return 0.0;
    const int eff_ctx = (sparse_kv_budget_ > 0 && pos_ > sparse_kv_budget_) ? sparse_kv_budget_ : pos_;
    const double ctx_k = static_cast<double>(eff_ctx) * 1e-3;

    const double bw_scale = 546.0 / std::clamp(ctx_.estimated_bandwidth_gbs(), 60.0, 1200.0);
    const double core_scale = 40.0 / std::clamp(static_cast<double>(ctx_.estimated_gpu_cores()), 7.0, 128.0);
    const double model_scale = std::clamp(
        (static_cast<double>(num_layers_) / 64.0) *
        (static_cast<double>(hidden_size_) * static_cast<double>(intermediate_size_) / (5120.0 * 17408.0)),
        0.05, 4.0);
    const double kv_byte_scale = (kv_bits_ == 16) ? 1.75 : ((kv_bits_ == 4) ? 0.62 : 1.0);
    const int num_fa_layers = num_layers_ / std::max(1, full_attn_interval_);
    const double fa_geom_scale =
        (static_cast<double>(num_fa_layers) / 16.0) *
        (static_cast<double>(num_kv_heads_) * static_cast<double>(head_dim_) / (4.0 * 256.0));
    const double attn_hw_scale  = fa_geom_scale * kv_byte_scale * bw_scale;
    const double mem_hw_scale   = model_scale * bw_scale;
    const double comp_hw_scale  = model_scale * core_scale;
    const double mixed_hw_scale = 0.5 * mem_hw_scale + 0.5 * comp_hw_scale;

    if (!is_wide && M <= 8) {
        const bool reg4d_on   = (head_dim_ == 256 && pso_unified_attn_p1_reg4d_[0] != nil);
        const bool attn_2d_on = (pso_unified_attn_p1_2d_ != nil);
        const int gqa_est     = num_heads_ / std::max(1, num_kv_heads_);
        const bool bq48_on    = (head_dim_ == 256 && M * gqa_est > 24 && pso_unified_attn_p1_2d_bq48_ != nil);
        // With the reg4d kernels the matrix multiply dominates, not KV bytes, so KV4 scales by 0.96, not 0.62.
        const double reg4d_kv_scale = (kv_bits_ == 16) ? 1.50 : ((kv_bits_ == 4) ? 0.96 : 1.0);
        const double reg4d_attn_hw  = fa_geom_scale * reg4d_kv_scale * bw_scale;
        if (M == 1) {
            const double base1 = (ema_df_base_ms_[0] > 0.1f)
                ? (static_cast<double>(ema_df_base_ms_[0]) * (33.4 / 39.9))
                : ((ema_df_base_ms_[1] > 0.1f)
                    ? (static_cast<double>(ema_df_base_ms_[1]) * (33.4 / 41.9))
                    : (33.4 * mem_hw_scale));
            const double m1_slope = reg4d_on ? (0.072 * reg4d_attn_hw) : (0.091 * attn_hw_scale);
            return base1 + m1_slope * ctx_k;
        }
        // base4 does not fall back to ema_df_base_ms_[1], so slow M=5..8 rounds do not raise the M=2..4 estimate.
        const double prior_b4 = (M == 2) ? 34.4 : ((M == 3) ? 38.0 : 39.9);
        const double base4 = (ema_df_base_ms_[0] > 0.1f)
            ? (static_cast<double>(ema_df_base_ms_[0]) * (prior_b4 / 39.9))
            : (prior_b4 * mem_hw_scale);
        const double base8 = (ema_df_base_ms_[1] > 0.1f)
            ? static_cast<double>(ema_df_base_ms_[1])
            : ((ema_df_base_ms_[0] > 0.1f)
                ? (static_cast<double>(ema_df_base_ms_[0]) * (41.9 / 39.9))
                : (41.9 * mem_hw_scale));
        if (reg4d_on) {
            const double slope = (M == 2) ? 0.105
                               : ((M <= 4) ? 0.146
                               : ((M == 5) ? 0.184 : 0.275));
            return ((M <= 4) ? base4 : base8) + slope * reg4d_attn_hw * ctx_k;
        }
        if (M <= 4) {
            return base4 + (attn_2d_on ? 0.175 : 0.193) * attn_hw_scale * ctx_k;
        }
        const double m8_slope = bq48_on ? 0.310 : (attn_2d_on ? 0.334 : 0.365);
        return base8 + m8_slope * attn_hw_scale * ctx_k;
    }

    const double kv_attn_extra = (ctx_k > 1.0)
        ? (ctx_k * (0.30 + 0.008 * static_cast<double>(M)) * attn_hw_scale)
        : 0.0;

    auto gpu_mlp_ms = [&](int g) -> double {
        if (g <= 0) return 0.0;
        if (g == 1) return 18.8 * mem_hw_scale;
        if (g <= 8) return 24.0 * mem_hw_scale;
        if (g <= 56 || (g >= 65 && g <= 72)) {
            const double t16 = static_cast<double>((g + 15) / 16) * 40.3;
            const double t24 = static_cast<double>((g + 23) / 24) * 59.5;
            return (std::min(t16, t24) + 2.0) * comp_hw_scale;
        }
        return static_cast<double>((g + 31) / 32) * 84.5 * comp_hw_scale;
    };
    auto wide_nonmlp_half = [&](int m) -> double {
        if (m <= 0) return 0.0;
        if (m <= 16) return 40.0 * mem_hw_scale;
        if (m <= 32) return 58.0 * mixed_hw_scale;
        if (m <= 48) return 82.0 * mixed_hw_scale;
        if (m <= 64) return 109.0 * comp_hw_scale;
        return (109.0 + 1.60 * static_cast<double>(m - 64)) * comp_hw_scale;
    };
    const double lm_ms = ((M <= 32) ? 7.0 : (11.5 * static_cast<double>((M + 63) / 64))) * mem_hw_scale;
    const double raw_wide_ms = wide_nonmlp_half(M) + gpu_mlp_ms(M) + lm_ms + kv_attn_extra;
    return raw_wide_ms * static_cast<double>(ema_wide_scale_);
}

// ============================================================================
// Helpers: spine-first DAG reorder (M <= 16) and the NEON bigram scorer
// ============================================================================
static inline void reorder_dag_spine_first(WideDag& dag) {
    const uint32_t M = dag.n_nodes;
    if (M <= 2u || M > 16u) return;

    uint8_t placed[16]{};
    uint16_t order[16]{};
    uint32_t ord_n = 0u;

    // 1. Walk the primary spine (branch_id == 0) from root 0. It takes positions [0..L_spine].
    int32_t cur = 0;
    while (cur >= 0 && ord_n < M) {
        order[ord_n++] = static_cast<uint16_t>(cur);
        placed[cur] = 1u;
        int32_t next_sp = -1;
        for (uint32_t u = static_cast<uint32_t>(cur) + 1u; u < M; ++u) {
            if (dag.parent[u] == cur && dag.branch_id[u] == 0u) {
                next_sp = static_cast<int32_t>(u);
                break;
            }
        }
        cur = next_sp;
    }
    // 2. Append the off-spine subtrees in DFS pre-order, so that a single child directly follows its
    //    parent (parent == t - 1) and needs no GDN fork checkpoint.
    auto dfs_emit = [&](auto& self, uint32_t node) -> void {
        if (placed[node] || ord_n >= M) return;
        order[ord_n++] = static_cast<uint16_t>(node);
        placed[node] = 1u;
        for (uint32_t c = node + 1u; c < M; ++c) {
            if (!placed[c] && dag.parent[c] == static_cast<int16_t>(node)) {
                self(self, c);
            }
        }
    };
    for (uint32_t u = 0u; u < M; ++u) {
        if (!placed[u]) dfs_emit(dfs_emit, u);
    }
    if (ord_n != M) return;

    bool already_id = true;
    for (uint32_t i = 0u; i < M; ++i) {
        if (order[i] != i) { already_id = false; break; }
    }
    if (already_id) return;

    uint16_t old_to_new[16]{};
    for (uint32_t i = 0u; i < M; ++i) old_to_new[order[i]] = static_cast<uint16_t>(i);

    WideDag reordered;
    reordered.reset(dag.mask_base_pos);
    for (uint32_t i = 0u; i < M; ++i) {
        const uint16_t u = order[i];
        const int16_t np = (dag.parent[u] < 0) ? static_cast<int16_t>(-1)
                                               : static_cast<int16_t>(old_to_new[dag.parent[u]]);
        reordered.add_node(
            dag.token_id[u], np, dag.draft_dist_idx[u],
            dag.branch_id[u], dag.node_priority[u], dag.draft_node_kind[u], dag.wor_rank[u]
        );
    }
    dag = reordered;
}

static inline float df_bf16_u16_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float df_f16_u16_to_f32(uint16_t bits) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#else
    const uint32_t sign = (bits >> 15u) & 1u;
    const uint32_t exp  = (bits >> 10u) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) u = (sign << 31u);
    else if (exp == 31u) u = (sign << 31u) | 0x7F800000u | (mant << 13u);
    else u = (sign << 31u) | ((exp + 112u) << 23u) | (mant << 13u);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

// Scores the DFlash candidates of position `pos` given the previous token `pred_tok`:
//   score(k) = topk_cands[pos * K + k].val + dot(pred_cb[pred_tok] * sel_h[pos], succ_cb[cand_id]).
// Writes the valid candidates to out_sorted in descending order and returns their count.
static inline uint32_t dflash_score_bigram_row(
    int pred_tok,
    int pos,
    uint32_t K,
    uint32_t R,
    uint32_t V,
    const LogitCand* topk_cands,
    const uint16_t* sel_h_f16,
    const uint8_t* pred_cb_bytes,
    const uint8_t* succ_cb_bytes,
    LogitCand* out_sorted
) {
    if (!topk_cands || K == 0u || K > 32u) return 0u;
    const LogitCand* row_c = topk_cands + static_cast<size_t>(pos) * K;
    const bool has_cb = (pred_cb_bytes && succ_cb_bytes && sel_h_f16 &&
                         pred_tok >= 0 && static_cast<uint32_t>(pred_tok) < V && R > 0u && R <= 1024u);

    float v_buf[1024];
    if (has_cb) {
        const uint8_t* pr_b = pred_cb_bytes + static_cast<size_t>(pred_tok) * R * 2u;
        const uint16_t* sh_p = sel_h_f16 + static_cast<size_t>(pos) * R;
        uint32_t r = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
        for (; r + 4u <= R; r += 4u) {
            uint16_t pb_raw[4];
            std::memcpy(pb_raw, pr_b + static_cast<size_t>(r) * 2u, 8u);
            float32x4_t pf = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pb_raw), 16));
            float16x4_t sh = vld1_f16(reinterpret_cast<const __fp16*>(sh_p + r));
            vst1q_f32(v_buf + r, vmulq_f32(pf, vcvt_f32_f16(sh)));
        }
#endif
        for (; r < R; ++r) {
            uint16_t pb_u16 = 0u;
            std::memcpy(&pb_u16, pr_b + static_cast<size_t>(r) * 2u, 2u);
            v_buf[r] = df_bf16_u16_to_f32(pb_u16) * df_f16_u16_to_f32(sh_p[r]);
        }
    }

    uint32_t n_valid = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t cid = row_c[k].id;
        const float uval = row_c[k].val;
        if (cid >= V || !std::isfinite(uval)) continue;
        float dot = 0.0f;
        if (has_cb) {
            const uint8_t* sc_b = succ_cb_bytes + static_cast<size_t>(cid) * R * 2u;
            uint32_t r = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (; r + 8u <= R; r += 8u) {
                uint16_t s_raw[8];
                std::memcpy(s_raw, sc_b + static_cast<size_t>(r) * 2u, 16u);
                float32x4_t sf0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_raw), 16));
                float32x4_t sf1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_raw + 4), 16));
                acc0 = vfmaq_f32(acc0, vld1q_f32(v_buf + r), sf0);
                acc1 = vfmaq_f32(acc1, vld1q_f32(v_buf + r + 4u), sf1);
            }
            dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
            for (; r < R; ++r) {
                uint16_t sc_u16 = 0u;
                std::memcpy(&sc_u16, sc_b + static_cast<size_t>(r) * 2u, 2u);
                dot += v_buf[r] * df_bf16_u16_to_f32(sc_u16);
            }
        }
        const float total = uval + dot;
        if (!std::isfinite(total)) continue;
        out_sorted[n_valid++] = LogitCand{total, cid};
    }

    std::sort(out_sorted, out_sorted + n_valid, [](const LogitCand& a, const LogitCand& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    });
    return n_valid;
}

static inline void dflash_softmax_topW(const LogitCand* sorted, uint32_t n, float temp, float* out_p, int* out_id, int W) {
    for (int i = 0; i < W; ++i) { out_p[i] = 0.0f; out_id[i] = -1; }
    if (!sorted || n == 0u || W <= 0) return;
    const float inv_t = 1.0f / std::max(temp, 1e-4f);
    const float top_s = sorted[0].val;
    float w[32];
    const uint32_t m = std::min(n, 32u);
    float sum = 0.0f;
    for (uint32_t i = 0u; i < m; ++i) {
        float wi = std::exp((sorted[i].val - top_s) * inv_t);
        if (!std::isfinite(wi) || wi < 0.0f) wi = 0.0f;
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0f)) {
        out_p[0] = 1.0f;
        out_id[0] = static_cast<int>(sorted[0].id);
        return;
    }
    const float inv_s = 1.0f / sum;
    for (uint32_t i = 0u; i < m && i < static_cast<uint32_t>(W); ++i) {
        out_p[i] = w[i] * inv_s;
        out_id[i] = static_cast<int>(sorted[i].id);
    }
}

void Qwen38Model::begin_decode_turn_if_needed() {
    if (!turn_boundary_pending_) return;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    last_bonus_entropy_ = -1.0f;
}

bool Qwen38Model::try_forward_wide_dag(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens,
                                       StepStats* stats, SuffixResult* out_sr) {
    const bool kWideProf = mometal_profile_enabled();
    if (!pld_enabled_) return false;
    if (pos_ + 16 > max_seq_len_) return false;
    if (max_spec_tokens_ > 0 && max_spec_tokens_ < 16) return false;

    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp     = sampler ? sampler->config().repeat_penalty : 1.0f;

    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }

    // Look up the suffix cache, preferring a match next to the previous cursor position.
    const uint64_t sr_epoch = suffix_cache_.compact_epoch();
    SuffixResult sr = suffix_cache_.lookup(
        token_history_, anchor_token, -1, SuffixBranch::MAX_CONT,
        last_suffix_src_pos_, last_suffix_from_sess_);
    if (out_sr) *out_sr = sr;

    // Cooling down after a low-acceptance round. The lookup above still ran, so out_sr is filled for the caller.
    if (wide_miss_cooldown_ > 0) {
        wide_last_acc_ = 0;
        return false;
    }

    const bool exact_short = (sr.n_branches == 0 || sr.b[0].cont_len < 16 || sr.b[0].match_len < 4);

    const bool cursor_locked = (last_suffix_src_pos_ >= 0 && sr.n_branches >= 1 &&
                                sr.b[0].from_session == last_suffix_from_sess_ &&
                                sr.b[0].best_pos >= last_suffix_src_pos_ - 4 &&
                                sr.b[0].best_pos <= last_suffix_src_pos_ + 32);

    const int suffix_match_len = (sr.n_branches >= 1) ? sr.b[0].match_len : 0;
    const int suffix_cont_len  = (sr.n_branches >= 1) ? sr.b[0].cont_len  : 0;

    uint32_t M_cap = 128u;
    M_cap = std::min<uint32_t>(M_cap, static_cast<uint32_t>(max_seq_len_ - pos_));
    if (max_spec_tokens_ > 0) {
        M_cap = std::min<uint32_t>(M_cap, static_cast<uint32_t>(max_spec_tokens_));
    }
    if (!is_greedy && v_margin <= 0.0f) {
        M_cap = std::min<uint32_t>(M_cap, WIDE_LM_STRIPE);
    }
    if (M_cap < 16u) {
        wide_last_acc_ = 0;
        return false;
    }

    const bool ambiguous_unlocked = (sr.n_branches >= 1 && sr.b[0].count > 1 && !cursor_locked);
    const int min_match = (wide_last_acc_ >= 24) ? 10 : 16;
    if (exact_short || suffix_match_len < min_match || suffix_cont_len < 32 || ambiguous_unlocked) {
        wide_last_acc_ = 0;
        return false;
    }

    // Choose the node budget and topology with SubmodularTreeDP, with estimate_verify_ms as the cost.
    WideDag dag;
    int planned_spine_len = 0;
    float T_ms[WIDE_DAG_MAX_NODES + 1] = {};
    for (uint32_t m = 1u; m <= M_cap; ++m) {
        T_ms[m] = static_cast<float>(estimate_verify_ms(static_cast<int>(m), /*is_wide=*/(m > 8u)));
    }

    // Per-step survival probability from the hazard estimator, raised for long confirmed matches.
    const float p_hz = wide_hazard_est_.step_survival_prob();
    const bool clean_window = (wide_hazard_est_.hazard_mean() <= 0.032f);

    SubmodularTreeDP dp;
    dp.reset(anchor_token, 0u);

    float p_step = p_hz;
    if (wide_last_acc_ >= 30 && suffix_match_len >= 20 && suffix_cont_len >= 112 && clean_window) {
        p_step = std::max(p_step, 0.996f);
    } else if (((wide_last_acc_ >= 7 || cursor_locked) || wide_last_acc_ >= 24) &&
               suffix_match_len >= 12 && suffix_cont_len >= 64 && clean_window) {
        p_step = std::max(p_step, 0.986f);
    }
    const bool solo_primary = (sr.n_branches == 1) || cursor_locked ||
                              (sr.b[0].match_len >= sr.b[1].match_len + 4 &&
                               suffix_cont_len >= static_cast<int>(M_cap - 1u));
    DpBranchSpec b0{};
    b0.toks = sr.b[0].cont;
    b0.len = sr.b[0].cont_len;
    b0.p_first = solo_primary ? std::min(0.996f, p_step) : 0.80f;
    b0.p_step = p_step;
    b0.branch_id = 0u;
    dp.attach_branch(0, b0, static_cast<int>(M_cap - 1u));
    if (!solo_primary && sr.n_branches >= 2 && sr.b[1].cont_len > 0) {
        DpBranchSpec b1{};
        b1.toks = sr.b[1].cont;
        b1.len = sr.b[1].cont_len;
        b1.p_first = 0.18f;
        b1.p_step = std::min(p_step, 0.96f);
        b1.branch_id = 1u;
        dp.attach_branch(0, b1, static_cast<int>(M_cap - 1u));
    }

    const DpSolveResult sol = dp.solve(T_ms, M_cap, 1u);
    if (sol.best_m < 16u) {
        // The planner prefers fewer than 16 nodes: leave this round to the narrow path.
        wide_last_acc_ = 0;
        return false;
    }
    dp.materialize(sol, dag, static_cast<uint32_t>(pos_));
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        if (dag.branch_id[u] == 0u) ++planned_spine_len;
    }
    if (planned_spine_len <= 0) planned_spine_len = static_cast<int>(dag.n_nodes - 1u);

    if (dag.n_nodes < 12u) return false;

    auto t0 = std::chrono::steady_clock::now();

    // Flush a deferred GDN replay or DFlash KV commit from a narrow round before the wide verify.
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) {
        flush_pending_mtp();
    }
    const int pre_pos = pos_;
    dag.mask_base_pos = static_cast<uint32_t>(pre_pos);

    const HlDfsPlan full_plan = compile_heavy_light_dfs(dag);
    if (!full_plan.valid) return false;

    const uint32_t M = dag.n_nodes;
    const uint32_t m_rem64 = M & 63u;
    const bool aligned_for_fused64 = (M >= 49u) && (m_rem64 == 0u || m_rem64 >= 49u);
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    id lmh_tiled_pso = lmh_a16 ? pso_qmm_q4_tiled_lmhead_max_f16x_a16_ : pso_qmm_q4_tiled_lmhead_max_f16x_;
    const bool uses_fused64_greedy = is_greedy && (lmh_tiled_pso != nil) && aligned_for_fused64;
    const bool skip_wide_logits = uses_fused64_greedy || (!is_greedy && v_margin <= 0.0f && M > WIDE_LM_STRIPE);
    ensure_wide_dag_buffers(M, (!is_greedy && v_margin > 0.0f), /*need_logits=*/!skip_wide_logits);

    // Make the KV pages for [pre_pos, pre_pos + M) writable. The copy-on-write page copies are encoded into
    // the verify command buffer.
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, static_cast<int>(M), cow_ops);
    struct WideCowGuard {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        int pre_pos;
        bool committed = false;
        ~WideCowGuard() {
            if (!committed) {
                if (!ops.empty()) {
                    self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                }
                self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                self->sync_page_table_gpu();
            }
        }
    } wide_cow_guard{this, cow_ops, pre_pos, false};
    invalidate_ram_snapshots_from(pre_pos);

    // Fill buf_token_ids_ and buf_dag_masks_.
    {
        int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        for (uint32_t i = 0; i < M; ++i) tid_ptr[i] = dag.token_id[i];
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tid_ptr, static_cast<int>(M),
                                  reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }
    }

    uint32_t* dag_masks_ptr = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]);
    uint32_t mn_all = 0u, mx_all = 0u;
    dag.fill_unified_dag_masks(dag_masks_ptr, mn_all, mx_all, 0u, M);

    // Save the Quest page counts so that a Metal error can roll them back.
    std::vector<int> saved_quest_pages;
    if (sparse_kv_budget_ > 0) {
        saved_quest_pages.resize(static_cast<size_t>(num_layers_));
        for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
    }
    auto rollback_wide_error = [&]() {
        if (!saved_quest_pages.empty()) {
            for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
        }
        if (!wide_cow_guard.committed && !cow_ops.empty()) {
            kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
            wide_cow_guard.committed = true;
        }
        kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
        sync_page_table_gpu();
    };

    // Run the wide-DAG verify and the final lm_head in one command buffer.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        if (!cow_ops.empty()) {
            encode_cow_page_copies(enc, cow_ops);
        }

        if (!use_cpu_embed_) {
            EmbedParams ep{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
            bind_buffers(enc, {embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, buf_token_ids_, buf_hidden_});
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        for (int L = 0; L < num_layers_; ++L) {
            const LayerWeights& lw = layers_[L];
            encode_wide_dag_attn_gdn(enc, L, buf_hidden_, dag, full_plan, pre_pos, mn_all, mx_all);
            // Post-attention RMSNorm + MLP
            const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            bind_buffers(enc, {buf_hidden_, pan, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            encode_mlp_q4(enc, lw, M);
            if (dflash_loaded_) {
                int df_slot = dflash_->target_capture_slot(L);
                if (df_slot >= 0) {
                    encode_dflash_capture(enc, buf_hidden_, 0, 0, static_cast<int>(M), df_slot);
                }
            }
        }

        encode_wide_dag_lmhead_verify(enc, buf_hidden_, M, is_greedy, v_margin, v_rp);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            rollback_wide_error();
            throw std::runtime_error(std::string("Metal Wide-DAG CB error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
        kv_pool_.finish_cow_ops(cow_ops);
        wide_cow_guard.committed = true;
    }

    // Verify the DAG against the target outputs.
    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    WideDagVerifyResult vr{};
    if (is_greedy) {
        const uint32_t* u_preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_wide_argmax_ contents]);
        int32_t i_preds[WIDE_DAG_MAX_NODES];
        for (uint32_t i = 0; i < M; ++i) i_preds[i] = static_cast<int32_t>(u_preds[i]);
        vr = verify_wide_dag_greedy_argmax(dag, i_preds);
    } else {
        const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
        const LogitCand* cands = (v_margin > 0.0f)
            ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_wide_cands_ contents]) : nullptr;
        const uint32_t* cnts = (v_margin > 0.0f)
            ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_wide_cnt_ contents]) : nullptr;

        // buf_wide_logits_ is GPU-private. Use compacted GPU candidates when every row fits within
        // MAX_VERIFY_CANDS; otherwise compute any overflowing row's full logits on demand into 1-row buf_logits_.
        bool need_ondemand_lmhead = (cands == nullptr || cnts == nullptr);
        if (!need_ondemand_lmhead) {
            for (uint32_t u = 0u; u < M; ++u) {
                const uint32_t rc = cnts[u];
                if (rc == 0u || rc > MAX_VERIFY_CANDS ||
                    !std::isfinite(cands[static_cast<size_t>(u) * MAX_VERIFY_CANDS].val)) {
                    need_ondemand_lmhead = true;
                    break;
                }
            }
        }

        if (!need_ondemand_lmhead) {
            vr = verify_wide_dag(
                dag, *sampler, /*full_logits=*/nullptr, vocab_size_, cands, cnts, MAX_VERIFY_CANDS,
                /*draft_dists=*/nullptr, 0, /*observe_tokens=*/has_pen, /*use_gumbel_clock=*/!has_pen,
                &info_.eos_token_ids);
        } else {
            // Compute full logits for one row at a time.
            auto compute_row_full_logits = [&](uint16_t row) -> const float* {
                @autoreleasepool {
                    id<MTLCommandBuffer> lcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> lenc = [lcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    const size_t x_off = static_cast<size_t>(row) * static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
                    encode_qmm_q4_f16x(lenc, lm_head_, buf_normed_, x_off, buf_logits_, 0, 1u, false);
                    [lenc endEncoding];
                    [lcb commit];
                    [lcb waitUntilCompleted];
                    if (lcb.error) {
                        rollback_wide_error();
                        throw std::runtime_error(std::string("Metal Wide-DAG overflow row LM-head error: ") +
                                                 [[lcb.error localizedDescription] UTF8String]);
                    }
                }
                return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            };

            std::array<std::vector<uint16_t>, WIDE_DAG_MAX_NODES> ch_map{};
            for (uint32_t u = 1u; u < M; ++u) {
                if (dag.parent[u] >= 0 && static_cast<uint32_t>(dag.parent[u]) < u) {
                    ch_map[static_cast<uint32_t>(dag.parent[u])].push_back(static_cast<uint16_t>(u));
                }
            }
            uint16_t cur = 0u;
            vr.accepted_nodes.push_back(cur);
            int child_toks[WIDE_DAG_MAX_NODES];
            uint16_t child_nodes[WIDE_DAG_MAX_NODES];
            const bool use_gc = !has_pen;

            while (true) {
                const LogitCand* row_cands = (cands != nullptr)
                    ? (cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
                const uint32_t row_cnt = (cnts != nullptr) ? cnts[cur] : 0u;
                const bool row_ovf = (row_cands == nullptr || cnts == nullptr || row_cnt == 0u ||
                                      row_cnt > MAX_VERIFY_CANDS || !std::isfinite(row_cands[0].val));
                const float* row_lg = row_ovf ? compute_row_full_logits(cur) : nullptr;
                const LogitCand* eff_cands = row_ovf ? nullptr : row_cands;
                const uint32_t eff_cnt = row_ovf ? 0u : row_cnt;
                const auto& ch = ch_map[cur];

                if (use_gc) {
                    const uint64_t seq_pos = static_cast<uint64_t>(dag.mask_base_pos) +
                                             static_cast<uint64_t>(dag.depth[cur]);
                    const int pred = sampler->sample_gumbel_clock(
                        eff_cands, eff_cnt, MAX_VERIFY_CANDS, row_lg, vocab_size_, seq_pos);
                    vr.emitted_tokens.push_back(pred);
                    int32_t match_child = -1;
                    for (uint16_t c : ch) {
                        if (dag.token_id[c] == pred) { match_child = static_cast<int32_t>(c); break; }
                    }
                    if (match_child < 0 || is_eos_token(pred)) {
                        vr.bonus_token = pred;
                        vr.last_accepted_node = cur;
                        vr.num_draft_accepted = static_cast<int>(vr.accepted_nodes.size()) - 1;
                        break;
                    }
                    if (has_pen) sampler->observe(pred);
                    cur = static_cast<uint16_t>(match_child);
                    vr.accepted_nodes.push_back(cur);
                    continue;
                }

                int n_ch = 0;
                int chosen_child = -1;
                int chosen_tok = 0;
                for (uint16_t c : ch) {
                    const int tok = dag.token_id[c];
                    bool dup = false;
                    for (int j = 0; j < n_ch; ++j) if (child_toks[j] == tok) { dup = true; break; }
                    if (dup) continue;
                    child_nodes[n_ch] = c;
                    child_toks[n_ch] = tok;
                    ++n_ch;
                }
                chosen_tok = sampler->verify_tree_node_dist(
                    eff_cands, eff_cnt, MAX_VERIFY_CANDS, row_lg, vocab_size_,
                    child_toks, n_ch, /*child0_dist=*/nullptr, chosen_child);
                vr.emitted_tokens.push_back(chosen_tok);
                if (chosen_child < 0 || chosen_child >= n_ch || is_eos_token(chosen_tok)) {
                    vr.bonus_token = chosen_tok;
                    vr.last_accepted_node = cur;
                    vr.num_draft_accepted = static_cast<int>(vr.accepted_nodes.size()) - 1;
                    break;
                }
                if (has_pen) sampler->observe(chosen_tok);
                cur = child_nodes[chosen_child];
                vr.accepted_nodes.push_back(cur);
            }
        }
    }

    // Stop at an EOS inside the path, so tokens after it are not committed to the KV, GDN or DFlash state.
    int accepted = 0;
    int bonus_tok = vr.bonus_token;
    uint16_t last_node = 0u;
    for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
        const int tok = vr.emitted_tokens[i];
        out_tokens.push_back(tok);
        if (i + 1 < vr.accepted_nodes.size() && !is_eos_token(tok)) {
            ++accepted;
            last_node = vr.accepted_nodes[i + 1];
        } else {
            bonus_tok = tok;
            break;
        }
    }

    const uint32_t win_len = static_cast<uint32_t>(accepted + 1);
    WidePathReplayParams wpr = extract_winning_path(
        dag, last_node, static_cast<uint32_t>(pre_pos),
        static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
        static_cast<uint32_t>(kv_bits_));
    bool path_noncontig = false;
    for (uint32_t j = 0; j < wpr.len; ++j) {
        if (wpr.path[j] != j) { path_noncontig = true; break; }
    }

    // Commit the winning path: GDN replay, paged KV compaction and the DFlash context commit.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();

        // Gather the winning rows of buf_df_capture_ in place. Safe because wpr.path increases and path[j] >= j.
        if (dflash_loaded_ && path_noncontig) {
            const size_t row_bytes = dflash_->config().target_layer_ids.size() *
                                     static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t j = 0; j < wpr.len; ++j) {
                if (wpr.path[j] != j) {
                    [blit copyFromBuffer:(id<MTLBuffer>)buf_df_capture_
                            sourceOffset:static_cast<size_t>(wpr.path[j]) * row_bytes
                                toBuffer:(id<MTLBuffer>)buf_df_capture_
                       destinationOffset:static_cast<size_t>(j) * row_bytes
                                    size:row_bytes];
                }
            }
            [blit endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        // Full-attention layers: compact the non-contiguous KV rows. No barrier is needed against the GDN replay.
        if (path_noncontig) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_compact_paged_wide_];
            [enc setBytes:&wpr length:sizeof(wpr) atIndex:3];
            for (int L = 0; L < num_layers_; ++L) {
                if (layers_[L].is_linear) continue;
                LayerState& st = states_[L];
                use_kv_slab_resources(enc, L, /*write=*/true);
                bind_buffers(enc, {st.buf_slab_table, buf_kv_page_table_});
                [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }

        // The linear layers are independent of each other. For M <= 64 use the Tree-WY rank-L commit;
        // otherwise replay the path in batches with GDN_REPLAY_FLAG_SKIP_Q_OUT.
        std::vector<int> wide_lin_layers;
        wide_lin_layers.reserve(static_cast<size_t>(num_layers_));
        for (int L = 0; L < num_layers_; ++L) {
            if (layers_[L].is_linear) wide_lin_layers.push_back(L);
        }

        const GdnPrepParams pp{win_len, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                               static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        const bool wide_used_wy64 = (M <= 64u && buf_wide_wy_k_ != nil &&
                                     pso_gdn_tree_wy_factor_m64_ != nil && pso_gdn_tree_wy_verify_m64_ != nil &&
                                     pso_gdn_tree_wy_commit_ != nil && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128);
        if (wide_used_wy64) {
            WidePathReplayParams wpr_conv = wpr;
            wpr_conv.pad0 = GDN_REPLAY_FLAG_CONV_STATE_ONLY;
            GdnTreeWyCommitParams cp{};
            cp.len         = win_len;
            cp.Hk          = static_cast<uint32_t>(lin_num_k_heads_);
            cp.Hv          = static_cast<uint32_t>(lin_num_v_heads_);
            cp.Dk          = static_cast<uint32_t>(lin_head_k_dim_);
            cp.Dv          = static_cast<uint32_t>(lin_head_v_dim_);
            cp.k_slot_base = 0u;
            cp.u_slot_base = 0u;
            const uint32_t salt_base = (++gdn_sr_step_) * 0x9E3779B9u;
            for (uint32_t j = 0u; j < win_len; ++j) cp.path[j] = wpr.path[j];

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_wide_];
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc setBytes:&wpr_conv length:sizeof(wpr_conv) atIndex:15];
            for (int L : wide_lin_layers) {
                const LayerWeights& lw = layers_[L];
                LayerState& st = states_[L];
                bind_buffers(enc, {wide_rec_qkv_[L], lw.conv1d_w, st.conv_state, st.conv_state, buf_dummy_, buf_dummy_,
                                   buf_dummy_, wide_rec_a_[L], wide_rec_b_[L], lw.A_log, lw.dt_bias, buf_dummy_,
                                   buf_dummy_});
                [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_commit_];
            const MTLSize commit_grid = MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                    static_cast<uint32_t>(lin_num_v_heads_), 1);
            for (int L : wide_lin_layers) {
                const int lin_idx = lin_layer_index_[static_cast<size_t>(L)];
                LayerState& st = states_[L];
                cp.sr_salt = salt_base ^ (static_cast<uint32_t>(L) * 0x85EBCA6Bu);
                bind_buffers(enc, {{buf_wide_wy_k_, static_cast<size_t>(lin_idx) * wide_wy_k_stride_},
                                   {buf_wide_wy_u_, static_cast<size_t>(lin_idx) * wide_wy_u_stride_},
                                   {buf_wide_wy_gamma_, static_cast<size_t>(lin_idx) * wide_wy_gamma_stride_},
                                   st.ssm_state, st.ssm_state});
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:commit_grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier();
        } else {
            WidePathReplayParams wpr_skipq = wpr;
            wpr_skipq.pad0 = GDN_REPLAY_FLAG_SKIP_Q_OUT;
            auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
            const size_t st_conv = align256(static_cast<size_t>(win_len) * lin_conv_dim_ * sizeof(float));
            const size_t st_q    = align256(static_cast<size_t>(win_len) * lin_num_k_heads_ * lin_head_k_dim_ * sizeof(float));
            const size_t st_k    = st_q;
            const size_t st_gb   = align256(static_cast<size_t>(win_len) * lin_num_v_heads_ * sizeof(float));
            size_t max_b = wide_lin_layers.size();
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_qkv_conv_ length]) / std::max<size_t>(1u, st_conv));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_q_ length])        / std::max<size_t>(1u, st_q));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_k_ length])        / std::max<size_t>(1u, st_k));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_g_ length])        / std::max<size_t>(1u, st_gb));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_beta_ length])     / std::max<size_t>(1u, st_gb));
            const size_t batch_n = std::max<size_t>(1u, max_b);

            const GdnRecParams rp{win_len, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                                  static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                                  static_cast<uint32_t>(lin_conv_dim_) | 0x80000000u};

            for (size_t b0 = 0; b0 < wide_lin_layers.size(); b0 += batch_n) {
                const size_t b1 = std::min(wide_lin_layers.size(), b0 + batch_n);

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_wide_];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc setBytes:&wpr_skipq length:sizeof(wpr_skipq) atIndex:15];
                for (size_t bi = b0; bi < b1; ++bi) {
                    const int L = wide_lin_layers[bi];
                    const size_t slot = bi - b0;
                    const LayerWeights& lw = layers_[L];
                    LayerState& st = states_[L];
                    bind_buffers(enc, {wide_rec_qkv_[L], lw.conv1d_w, st.conv_state, st.conv_state,
                                       {buf_qkv_conv_, slot * st_conv}, {buf_q_, slot * st_q}, {buf_k_, slot * st_k},
                                       wide_rec_a_[L], wide_rec_b_[L], lw.A_log, lw.dt_bias, {buf_g_, slot * st_gb},
                                       {buf_beta_, slot * st_gb}});
                    [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_rec_];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                for (size_t bi = b0; bi < b1; ++bi) {
                    const int L = wide_lin_layers[bi];
                    const size_t slot = bi - b0;
                    LayerState& st = states_[L];
                    bind_buffers(enc, {{buf_q_, slot * st_q}, {buf_k_, slot * st_k}, {buf_qkv_conv_, slot * st_conv},
                                       {buf_g_, slot * st_gb}, {buf_beta_, slot * st_gb}, st.ssm_state, buf_attn_out_});
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
                    [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                barrier();
            }
        }

        if (dflash_loaded_) {
            encode_dflash_context_commit(enc, 0, static_cast<int>(win_len), pre_pos);
            df_kv_len_ = pre_pos + static_cast<int>(win_len);
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            df_pending_commit_ = 0;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            rollback_wide_error();
            throw std::runtime_error(std::string("Metal Wide-DAG commit CB error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    // Commit the KV pages and update host state and the hazard estimator.
    pos_ = pre_pos + static_cast<int>(win_len);
    {
        int committed[WIDE_DAG_MAX_NODES];
        for (uint32_t j = 0; j < win_len; ++j) committed[j] = dag.token_id[wpr.path[j]];
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, committed, static_cast<int>(win_len),
                               rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        push_history_tokens_batch(committed, static_cast<size_t>(win_len), false);
    }
    wide_hazard_est_.observe(accepted, std::max(1, planned_spine_len));
    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);

    // Clear the suffix continuation and any pending sync; the wide path committed synchronously.
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_throttle_skip_ = 0;
    df_zero_streak_ = 0;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;

    wide_last_acc_ = accepted;
    // After a round that accepted less than 75% of M, skip the wide path for the next 3 narrow rounds.
    wide_miss_cooldown_ = (accepted * 4 < static_cast<int>(M) * 3) ? 3 : 0;
    // Cursor invariant: last_suffix_src_pos_ is the arena index of hist.back(), so the next anchor_token
    // is expected at last_suffix_src_pos_ + 1. push_history_tokens_batch() above may have compacted the
    // session arena, which invalidates session positions.
    const bool sr_epoch_valid = (suffix_cache_.compact_epoch() == sr_epoch);
    if (sr.n_branches >= 1 && sr.b[0].best_pos >= 0) {
        int win_b = 0;
        if (accepted >= 1 && sr.n_branches >= 2 && sr.b[1].best_pos >= 0 &&
            dag.token_id[wpr.path[1]] == sr.b[1].cont[0] && dag.token_id[wpr.path[1]] != sr.b[0].cont[0]) {
            win_b = 1;
        }
        if (sr.b[win_b].from_session && !sr_epoch_valid) {
            last_suffix_src_pos_ = -1;
        } else {
            last_suffix_src_pos_ = sr.b[win_b].best_pos + static_cast<int32_t>(accepted);
            last_suffix_from_sess_ = sr.b[win_b].from_session;
        }
        last_suffix_stale_steps_ = 0;
    } else {
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
    }

    auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double prior_wide_ms = estimate_verify_ms(static_cast<int>(M), /*is_wide=*/true) /
                                 std::max(0.1, static_cast<double>(ema_wide_scale_));
    if (prior_wide_ms > 1.0 && total_ms > 1.0) {
        const float ratio = std::clamp(static_cast<float>(total_ms / prior_wide_ms), 0.5f, 2.5f);
        ema_wide_scale_ = 0.80f * ema_wide_scale_ + 0.20f * ratio;
    }
    if (kWideProf) {
        std::fprintf(stderr, "[wide_prof] pos=%d M=%u acc=%d/%u total=%.2fms (%.1f tok/s)\n",
                     pre_pos, M, accepted, M - 1u, total_ms,
                     (total_ms > 0.0) ? (1000.0 * static_cast<double>(win_len) / total_ms) : 0.0);
    }
    if (stats) {
        stats->gpu_ms = total_ms;
        stats->tokens_processed = static_cast<int>(win_len);
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = static_cast<int>(M - 1u);
        stats->pld_hits = 1;
    }
    return true;
}

void Qwen38Model::forward_dflash_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    // Reset per-turn state after a prefill or a snapshot restore.
    begin_decode_turn_if_needed();

    // Try a wide-DAG verify first; it handles long suffix-cache matches. Other text falls through to the
    // DFlash rounds below.
    SuffixResult wide_sr{};
    bool has_wide_sr = false;
    if (pld_enabled_ && pos_ + 16 <= max_seq_len_ && (max_spec_tokens_ <= 0 || max_spec_tokens_ >= 16)) {
        has_wide_sr = true;
        if (try_forward_wide_dag(anchor_token, sampler, out_tokens, stats, &wide_sr)) {
            return;
        }
    }
    const DFlashConfig& dcfg = dflash_->config();
    const int B = dcfg.block_size; // rows per block: the anchor and the drafts
    const int K = B - 1;           // drafted tokens per block
    const int spec_cap = (max_spec_tokens_ > 0) ? max_spec_tokens_ : B;
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp     = sampler ? sampler->config().repeat_penalty : 1.0f;
    const int pre_pos = pos_;
    const int verify_B_cap = std::min(B, std::max(1, spec_cap));
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, verify_B_cap, cow_ops);
    struct DFlashCowGuard {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        int pre_pos;
        bool committed = false;
        ~DFlashCowGuard() {
            if (!committed) {
                if (!ops.empty()) {
                    self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                }
                self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                self->sync_page_table_gpu();
            }
        }
    } cow_guard{this, cow_ops, pre_pos, false};
    invalidate_ram_snapshots_from(pre_pos);

    auto t0 = std::chrono::steady_clock::now();

    int draft[MAX_VERIFY] = {};
    DraftDist df_dists[MAX_VERIFY] = {};
    const DraftDist* active_df_dists = df_dists;
    bool use_sampled_q = false;
    bool used_pld = false;
    bool from_suffix_stream = false;
    int verify_K = K;
    double cb1_gpu_ms = 0.0, cb2_gpu_ms = 0.0, sel_us = 0.0;

    // State of a draft-tree round
    WideDag m8_dag;
    DraftDist m8_btv_dists[16]{};
    int m8_btv_num_dists = 0;
    bool ran_m8_tree = false;
    int m8_spine_len = K;
    float m8_raw_d0_pred = -1.0f;
    int m8_d0_mode1_id = -1;
    SuffixResult dflash_sr{};

    const bool kDfProf = mometal_profile_enabled();
    auto compute_dist_entropy = [](const double* probs, size_t n) -> float {
        double h = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double p = probs[i];
            if (p > 1e-15) h -= p * std::log(p);
        }
        return static_cast<float>(h);
    };

    // Suffix fast path: when a suffix-cache continuation is active, or a lookup is unambiguous, verify that
    // continuation directly and skip the DFlash draft.
    if (pld_enabled_ && spec_cap >= 2) {
        if (df_suffix_pos_ < df_suffix_len_ && anchor_token == df_suffix_expect_anchor_ &&
            (df_suffix_len_ - df_suffix_pos_) >= 2) {
            verify_K = std::min({K, spec_cap - 1, df_suffix_len_ - df_suffix_pos_});
            for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[df_suffix_pos_ + d];
            used_pld = true;
            from_suffix_stream = true;
        } else {
            df_suffix_pos_ = 0;
            df_suffix_len_ = 0;
            df_suffix_expect_anchor_ = -1;
            if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
                last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
                if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
            }
            const SuffixResult sr0 = has_wide_sr
                ? wide_sr
                : suffix_cache_.lookup(
                      token_history_, anchor_token, -1, SuffixBranch::MAX_CONT,
                      last_suffix_src_pos_, last_suffix_from_sess_);
            dflash_sr = sr0;
            if (sr0.n_branches >= 1) {
                const SuffixBranch& top = sr0.b[0];
                const bool cur_near = (last_suffix_src_pos_ >= 0 && top.from_session == last_suffix_from_sess_ &&
                                       top.best_pos >= last_suffix_src_pos_ - 8 && top.best_pos <= last_suffix_src_pos_ + 96);
                const bool unambiguous = (sr0.n_branches == 1) || cur_near ||
                                         (top.match_len >= 6 && top.match_len >= sr0.b[1].match_len + 2);
                const int min_match = top.from_session ? 4 : 8;
                const int min_cont = (top.match_len >= 6) ? 3 : 4;
                if (unambiguous && top.match_len >= min_match && top.cont_len >= min_cont) {
                    df_suffix_len_ = std::min(top.cont_len, SuffixBranch::MAX_CONT);
                    std::memcpy(df_suffix_buf_, top.cont, static_cast<size_t>(df_suffix_len_) * sizeof(int));
                    df_suffix_pos_ = 0;
                    df_suffix_expect_anchor_ = anchor_token;
                    // Start the cursor at top.best_pos - 1, so adding accepted + 1 after verify lands on hist.back().
                    last_suffix_src_pos_ = top.best_pos - 1;
                    last_suffix_from_sess_ = top.from_session;
                    last_suffix_stale_steps_ = 0;
                    verify_K = std::min({K, spec_cap - 1, df_suffix_len_});
                    for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[d];
                    used_pld = true;
                    from_suffix_stream = true;
                }
            }
        }
        if (used_pld) {
            // A suffix hit cancels the throttle.
            df_throttle_skip_ = 0;
            df_zero_streak_ = 0;
        }
    } else {
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
    }

    // Verify cost estimates for M in {1, 2, 4, 8}: measured EMAs where available, otherwise scaled priors.
    const double model_scale = std::clamp(
        (static_cast<double>(num_layers_) / 64.0) *
        (static_cast<double>(hidden_size_) * static_cast<double>(intermediate_size_) / (5120.0 * 17408.0)),
        0.05, 4.0);
    const double bw_scale = 546.0 / std::clamp(ctx_.estimated_bandwidth_gbs(), 60.0, 1200.0);
    const float mem_scale = static_cast<float>(model_scale * bw_scale);
    const float df1_prior_ms = ((draft_vocab_size_ > 65536u) ? 5.13f : 3.60f) * static_cast<float>(bw_scale);
    const float df1_ms = (ema_df_cb1_ms_ > 0.1f) ? ema_df_cb1_ms_ : df1_prior_ms;
    const float gdn4_ms = 0.93f * mem_scale;
    const float gdn8_ms = 1.00f * mem_scale;
    const float t1_est = static_cast<float>(estimate_verify_ms(1, /*is_wide=*/false));
    const float t1_ms  = (df_m1_ms_ > 0.1f) ? df_m1_ms_ : std::max(t1_est, 1.0f);
    const float t2_tot = static_cast<float>(estimate_verify_ms(2, /*is_wide=*/false)) + gdn4_ms + df1_ms;
    const float t4_tot = static_cast<float>(estimate_verify_ms(4, /*is_wide=*/false)) + gdn4_ms + df1_ms;
    const float t8_tot = static_cast<float>(estimate_verify_ms(8, /*is_wide=*/false)) + gdn8_ms + df1_ms;

    // Decide before drafting whether a plain one-token decode is cheaper. The Bayes-risk gate, an active
    // throttle or a one-token budget selects it.
    const bool gate_skip_m1 = (spec_cap > 1 && df_throttle_skip_ <= 0) &&
        m1_gate_.should_skip_to_m1(t1_ms, t4_tot, t8_tot, 0.0f, last_bonus_entropy_, 1.0f, t2_tot);
    if (!used_pld && (spec_cap <= 1 || df_throttle_skip_ > 0 || gate_skip_m1)) {
        if (df_throttle_skip_ > 0 && spec_cap > 1) --df_throttle_skip_;
        int next_tok = 0;
        float bonus_H = -1.0f;
        bool had_pending_work = false;
        @autoreleasepool {
            const bool saved_pending_sync = pending_sync_;
            const int saved_pending_replay_m = pending_replay_m_;
            const int saved_df_pending_commit = df_pending_commit_;
            const int saved_df_kv_len = df_kv_len_;
            const int saved_df_ring_max = df_ring_max_written_;
            std::vector<int> saved_quest_pages;
            if (sparse_kv_budget_ > 0) {
                saved_quest_pages.resize(static_cast<size_t>(num_layers_));
                for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
            }

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, 1, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            bool need_pre_barrier = false;
            if (pending_sync_ && pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
                pending_replay_m_ = 0;
                need_pre_barrier = true;
            }
            pending_sync_ = false;
            pending_path_noncontig_ = false;
            if (df_pending_commit_ > 0) {
                encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
                df_kv_len_ = df_pending_pos_ + df_pending_commit_;
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
                df_pending_commit_ = 0;
                need_pre_barrier = true;
            }
            had_pending_work = need_pre_barrier;
            if (need_pre_barrier) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_cow_page_copies(enc, cow_ops);
            encode_chunk(enc, 1, pre_pos, true, is_greedy, false, false, 0.0f, false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/1);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                pending_sync_ = saved_pending_sync;
                pending_replay_m_ = saved_pending_replay_m;
                df_pending_commit_ = saved_df_pending_commit;
                df_kv_len_ = saved_df_kv_len;
                df_ring_max_written_ = saved_df_ring_max;
                if (!saved_quest_pages.empty()) {
                    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
                }
                kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal DFlash-throttled M=1 CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        if (!had_pending_work && cb2_gpu_ms > 0.1) {
            const float m1_ms = static_cast<float>(cb2_gpu_ms);
            df_m1_ms_ = (df_m1_ms_ > 0.0f) ? (0.75f * df_m1_ms_ + 0.25f * m1_ms) : m1_ms;
        }
        if (is_greedy) {
            next_tok = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
        } else {
            const float* lg = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            const size_t pn = sampler->extract_target_distribution(
                nullptr, 0u, 0u, lg, vocab_size_, cal_p_ids_, cal_p_probs_);
            next_tok = (pn > 0u) ? sampler->sample_from_dist(cal_p_ids_.data(), cal_p_probs_.data(), pn) : 0;
            if (pn > 0u) bonus_H = compute_dist_entropy(cal_p_probs_.data(), pn);
        }
        last_bonus_entropy_ = bonus_H;
        m1_gate_.observe_m1_skip(bonus_H);
        out_tokens.push_back(next_tok);
        pos_ = pre_pos + 1;
        df_kv_len_ = pos_;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, &anchor_token, 1, rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        push_history_token(anchor_token);
        if (kDfProf) {
            std::fprintf(stderr, "[df_prof] pos=%d throttle_m1=1 gate=%d ema=%.3f H=%.2f m1_ms=%.2f rnd_ms=%.2f rem=%d cb2=%.2fms\n",
                         pre_pos, gate_skip_m1 ? 1 : 0, df_ema_acc_, bonus_H, df_m1_ms_, df_round_ms_, df_throttle_skip_, cb2_gpu_ms);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (stats) {
            stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats->tokens_processed = 1;
            stats->mtp_accepted = 0;
            stats->mtp_drafted = 0;
            stats->pld_hits = 0;
        }
        return;
    }

    // Use a draft tree when the linear acceptance rate is low, and whenever spec_cap < B, so that a round
    // does not draft past the token budget.
    const bool use_m8_tree = (!used_pld) && (B == 8) && (df_ema_acc_ < 0.72f || spec_cap < B);

    @autoreleasepool {
        const int saved_rec_slot = rec_slot_;
        const bool saved_rec_wy[2] = { rec_slot_used_wy_[0], rec_slot_used_wy_[1] };
        const int saved_pending_replay_m = pending_replay_m_;
        const int saved_df_pending_commit = df_pending_commit_;
        const int saved_df_kv_len = df_kv_len_;
        const int saved_df_ring_max = df_ring_max_written_;
        std::vector<int> saved_quest_pages;
        if (sparse_kv_budget_ > 0) {
            saved_quest_pages.resize(static_cast<size_t>(num_layers_));
            for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
        }
        auto restore_verify_state = [&]() {
            rec_slot_ = saved_rec_slot;
            rec_slot_used_wy_[0] = saved_rec_wy[0];
            rec_slot_used_wy_[1] = saved_rec_wy[1];
            pending_replay_m_ = saved_pending_replay_m;
            if (!saved_quest_pages.empty()) {
                for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
            }
            if (!cow_ops.empty()) {
                kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
            }
            kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
            sync_page_table_gpu();
        };
        auto restore_all_state = [&]() {
            restore_verify_state();
            df_pending_commit_ = saved_df_pending_commit;
            df_kv_len_ = saved_df_kv_len;
            df_ring_max_written_ = saved_df_ring_max;
        };

        // Draft sampling parameters. Tree rounds divide the temperature by 0.85 and apply no top-k or top-p
        // cut; linear rounds use the sampler's settings.
        const float sel_rp = sampler ? sampler->config().repeat_penalty : 1.0f;
        const float sel_pp = sampler ? sampler->config().presence_penalty : 0.0f;
        const bool sampled_sel = !(is_greedy || sampler->config().temperature <= 0.0f);
        const bool kant_sel = use_m8_tree && sampled_sel;
        const float df_temp = sampled_sel ? (kant_sel ? (sampler->config().temperature / 0.85f) : sampler->config().temperature) : 0.0f;
        const int   df_topk = sampled_sel ? (kant_sel ? 0 : sampler->config().top_k) : 0;
        const float df_topp = sampled_sel ? (kant_sel ? 1.0f : sampler->config().top_p) : 1.0f;

        if (used_pld) {
            // Suffix verify in one command buffer. Rows are [anchor_token, draft[0..verify_K-1]].
            const int verify_B = verify_K + 1;
            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            for (int d = 0; d < verify_K; ++d) tid_ptr[d + 1] = draft[d];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, verify_B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (df_pending_commit_ > 0) {
                encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
                df_kv_len_ = df_pending_pos_ + df_pending_commit_;
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
                df_pending_commit_ = 0;
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_cow_page_copies(enc, cow_ops);
            encode_chunk(enc, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash-PLD verify CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        } else if (use_m8_tree) {
            // Draft-tree round. The first command buffer runs the DFlash draft. While it runs, the CPU encodes
            // the verify command buffer against buf_tree_params_ and buf_gdn_tree_wy_params_, which are filled
            // once the tree is known.
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            if (use_cpu_embed_) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                cpu_embed_.gather_f32(&anchor_token, 1, df_h);
                const size_t row_f = static_cast<size_t>(hidden_size_);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * row_f, df_mask_embed_.data(), row_f * sizeof(float));
                }
            }

            // Tree rounds do not run dflash_candidate_select on the GPU: the CPU scores the candidates and
            // builds the tree after the draft completes.
            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_dflash_draft_step(enc1, pre_pos);
            [enc1 endEncoding];
            [cb1 commit];

            // Encode the verify command buffer on the CPU while the GPU runs the draft. A rollback restores
            // saved_quest_pages and rec_slot_used_wy_, so this also holds with Quest (--sparse-kv).
            const int capped_B = std::min(B, spec_cap);
            const float m_ratio = t8_tot / std::max(t4_tot, 1.0f);
            const bool allow_pre_cb2 = !prof_on_ && (buf_tree_params_ != nil) && (buf_dag_masks_ != nil);
            const bool dual_pre_cb2 = allow_pre_cb2 && (capped_B == B) && (m_ratio >= 1.05f && m_ratio <= 1.80f);
            const bool pre_uses_wy = (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                      buf_rec_wy_k_[0] != nil && buf_gdn_tree_wy_params_ != nil &&
                                      pso_gdn_tree_wy_verify_m8_ != nil && pso_gdn_tree_wy_commit_ != nil);
            const uint32_t pre_pad0 = (last_m8_pad0_ <= 1u) ? 1u : 2u;
            int pre_M = (capped_B < B)
                ? capped_B
                : ((last_m8_chosen_ >= 2 && last_m8_chosen_ <= B)
                      ? last_m8_chosen_
                      : (((m_ratio >= 1.25f && df_ema_acc_ < 0.55f) ||
                          (m_ratio >= 1.22f && df_ema_acc_ < 0.42f)) ? 4 : B));

            auto restore_pre_meta = [&]() {
                rec_slot_ = saved_rec_slot;
                rec_slot_used_wy_[0] = saved_rec_wy[0];
                rec_slot_used_wy_[1] = saved_rec_wy[1];
                pending_replay_m_ = saved_pending_replay_m;
                if (!saved_quest_pages.empty()) {
                    for (int i = 0; i < num_layers_; ++i) {
                        states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
                    }
                }
            };
            auto encode_pre_candidate = [&](int cand_M, int& out_rec_slot, int& out_pend_m,
                                            bool out_rec_wy[2],
                                            std::vector<int>& out_qpages) -> id<MTLCommandBuffer> {
                restore_pre_meta();
                id<MTLCommandBuffer> cb_c = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb_c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                cur_tree_ = TreeParams{};
                cur_tree_.is_tree = 1u;
                cur_tree_.n_nodes = static_cast<uint32_t>(cand_M);
                cur_tree_.mask_base_pos = static_cast<uint32_t>(pre_pos);
                cur_tree_.pad0 = pre_pad0; // GDN fork slots: picks the 1-slot or 2-slot kernel (unused with Tree-WY)
                encode_chunk(enc2, cand_M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/true,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/cand_M, v_rp);
                cur_tree_ = TreeParams{};
                [enc2 endEncoding];
                out_rec_slot = rec_slot_;
                out_pend_m = pending_replay_m_;
                out_rec_wy[0] = rec_slot_used_wy_[0];
                out_rec_wy[1] = rec_slot_used_wy_[1];
                if (!saved_quest_pages.empty()) {
                    out_qpages.resize(static_cast<size_t>(num_layers_));
                    for (int i = 0; i < num_layers_; ++i) out_qpages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
                }
                return cb_c;
            };

            id<MTLCommandBuffer> cb2_pre_a = nil, cb2_pre_b = nil;
            int pre_a_M = 0, pre_b_M = 0;
            int pre_a_rec = saved_rec_slot, pre_a_pend = saved_pending_replay_m;
            int pre_b_rec = saved_rec_slot, pre_b_pend = saved_pending_replay_m;
            bool pre_a_wy[2] = { saved_rec_wy[0], saved_rec_wy[1] };
            bool pre_b_wy[2] = { saved_rec_wy[0], saved_rec_wy[1] };
            std::vector<int> pre_a_qp, pre_b_qp;
            if (dual_pre_cb2) {
                if (last_m8_chosen_ >= 2 && last_m8_chosen_ < B) {
                    pre_a_M = last_m8_chosen_;
                    if (last_m8_chosen_ <= 3) {
                        pre_b_M = (last_m8_chosen_ == 2) ? 3 : 4;
                    } else if (last_m8_chosen_ == 4 && df_ema_acc_ < 0.35f) {
                        pre_b_M = 2;
                    } else {
                        pre_b_M = B;
                    }
                } else {
                    pre_a_M = 4;
                    pre_b_M = B;
                }
                cb2_pre_a = encode_pre_candidate(pre_a_M, pre_a_rec, pre_a_pend, pre_a_wy, pre_a_qp);
                cb2_pre_b = encode_pre_candidate(pre_b_M, pre_b_rec, pre_b_pend, pre_b_wy, pre_b_qp);
            } else if (allow_pre_cb2) {
                pre_a_M = pre_M;
                cb2_pre_a = encode_pre_candidate(pre_M, pre_a_rec, pre_a_pend, pre_a_wy, pre_a_qp);
            }

            [cb1 waitUntilCompleted];
            if (cb1.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree CB1 error: ") +
                                         [[cb1.error localizedDescription] UTF8String]);
            }
            cb1_gpu_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;
            if (cb1_gpu_ms > 0.1) {
                const float c1 = static_cast<float>(cb1_gpu_ms);
                ema_df_cb1_ms_ = (ema_df_cb1_ms_ > 0.1f) ? (0.80f * ema_df_cb1_ms_ + 0.20f * c1) : c1;
            }

            // On the CPU: build a top-K DraftDist per node, then the tree with SubmodularTreeDP::build_dflash_btv_tree.
            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t* sel_h_f16   = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            const uint8_t* pred_cb_b    = reinterpret_cast<const uint8_t*>(dflash_->pred_codebook().host_ptr);
            const uint8_t* succ_cb_b    = reinterpret_cast<const uint8_t*>(dflash_->succ_codebook().host_ptr);
            const uint32_t df_K         = df_sel_top_k_;
            const uint32_t df_R         = static_cast<uint32_t>(dcfg.selector_rank);
            const uint32_t df_V         = static_cast<uint32_t>(vocab_size_);

            const uint8_t* seen_ptr = seen_tok_mask_.empty() ? nullptr : seen_tok_mask_.data();
            const size_t seen_len   = seen_tok_mask_.size();
            const bool apply_pen = (sel_rp != 1.0f || sel_pp != 0.0f) && seen_ptr != nullptr;
            const float rel_raw = std::clamp(df_ema_d0_hit_ / std::max(df_ema_d0_pred_, 0.15f), 0.30f, 1.0f);
            const float rel_norm = (sampled_sel && df_ema_acc_ >= 0.28f)
                ? 1.0f
                : std::clamp(rel_raw / 0.85f, 0.35f, 1.0f);
            const float gamma_cal = rel_norm * rel_norm;
            const float base_plan_t = sampled_sel ? std::max(sampler->config().temperature, 0.1f) : 0.70f;
            const float cal_temp = std::clamp(base_plan_t / std::max(gamma_cal, 0.28f), base_plan_t, 2.50f);

            auto build_row_dist = [&](int row_d, int parent_tok, float temp_use, DraftDist& out_q) -> bool {
                out_q = DraftDist{};
                if (row_d < 0 || row_d >= K) return false;
                LogitCand scored[32];
                const uint32_t nv = dflash_score_bigram_row(
                    parent_tok, row_d, df_K, df_R, df_V,
                    topk_cands, sel_h_f16, pred_cb_b, succ_cb_b, scored);
                if (nv == 0u) return false;
                if (apply_pen) {
                    for (uint32_t j = 0u; j < nv; ++j) {
                        const uint32_t cid = scored[j].id;
                        const bool is_s = (cid < seen_len && seen_ptr[cid] != 0u) ||
                                          (anchor_token >= 0 && cid == static_cast<uint32_t>(anchor_token)) ||
                                          (parent_tok >= 0 && cid == static_cast<uint32_t>(parent_tok));
                        if (is_s) {
                            float v = scored[j].val;
                            if (sel_pp != 0.0f) v -= sel_pp;
                            if (sel_rp != 1.0f) v = (v > 0.0f) ? (v / sel_rp) : (v * sel_rp);
                            scored[j].val = v;
                        }
                    }
                    std::sort(scored, scored + nv, [](const LogitCand& a, const LogitCand& b) {
                        if (a.val != b.val) return a.val > b.val;
                        return a.id < b.id;
                    });
                }
                float ps[32]{};
                int ids[32]{};
                dflash_softmax_topW(scored, nv, temp_use, ps, ids, static_cast<int>(nv));
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < nv; ++j) {
                    if (ids[j] >= 0 && std::isfinite(ps[j]) && ps[j] > 0.0f) {
                        out_q.cands[cnt++] = LogitCand{ps[j], static_cast<uint32_t>(ids[j])};
                    }
                }
                if (cnt == 0u) return false;
                out_q.count = cnt;
                out_q.q_top1 = out_q.cands[0].val;
                out_q.sampled_id = out_q.cands[0].id;
                out_q.sampled_q = out_q.cands[0].val;
                out_q.alt_count = 0u;
                for (uint32_t j = 1u; j < cnt && out_q.alt_count < 3u; ++j) {
                    out_q.alt_id[out_q.alt_count++] = out_q.cands[j].id;
                }
                return true;
            };

            if (sampled_sel) {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists,
                                        df_topk, df_topp,
                                        sel_rp, sel_pp, seen_ptr, seen_len,
                                        static_cast<int>(df_K));
                active_df_dists = df_dists;
                use_sampled_q = true;
                if (df_dists[0].count > 0u) {
                    m8_raw_d0_pred = df_dists[0].cands[0].val;
                    m8_d0_mode1_id = static_cast<int>(df_dists[0].cands[0].id);
                }
            } else {
                use_sampled_q = false;
                int cur_pred = anchor_token;
                for (int d = 0; d < K; ++d) {
                    if (d == 0) {
                        DraftDist ref_q{};
                        if (build_row_dist(0, cur_pred, 0.70f, ref_q)) {
                            m8_raw_d0_pred = ref_q.q_top1;
                            m8_d0_mode1_id = static_cast<int>(ref_q.cands[0].id);
                        }
                    }
                    if (build_row_dist(d, cur_pred, cal_temp, df_dists[d])) {
                        draft[d] = static_cast<int>(df_dists[d].cands[0].id);
                        cur_pred = draft[d];
                    } else {
                        draft[d] = 0;
                    }
                }
            }

            const float child_dist_t = sampled_sel ? std::max(sampler->config().temperature, 1e-3f) : cal_temp;
            auto bigram_dist_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
                return build_row_dist(child_depth_idx, parent_tok, child_dist_t, out_q);
            };

            const uint32_t dp_m_max = static_cast<uint32_t>(capped_B);
            const bool is_m1_recovery_probe = (m1_gate_.consec_skips() > 0);
            const uint32_t dp_m_min = std::min<uint32_t>(is_m1_recovery_probe ? 4u : 2u, dp_m_max);
            float T_ms_m8[17]{};
            T_ms_m8[0] = 1.0f;
            T_ms_m8[1] = std::max(t1_ms, 1.0f);
            for (uint32_t m = 2u; m <= dp_m_max && m <= 16u; ++m) {
                const float gm = (m <= 4u) ? gdn4_ms : gdn8_ms;
                const float tm = static_cast<float>(estimate_verify_ms(static_cast<int>(m), /*is_wide=*/(m > 8u))) + gm + df1_ms;
                T_ms_m8[m] = std::max(T_ms_m8[m - 1u], tm);
            }

            int extra_det_toks[2]{};
            int num_extra_det = 0;
            if (pld_enabled_ && dflash_sr.n_branches >= 1 && dflash_sr.b[0].match_len >= 4 &&
                dflash_sr.b[0].cont_len >= 1 && dflash_sr.b[0].cont[0] >= 0) {
                extra_det_toks[num_extra_det++] = dflash_sr.b[0].cont[0];
            }

            SubmodularTreeDP dp_m8;
            const BtvTreeResult btr = dp_m8.build_dflash_btv_tree(
                m8_dag, anchor_token, static_cast<uint32_t>(pre_pos), K,
                T_ms_m8, sampled_sel, sampler,
                df_dists, m8_btv_dists, 16,
                bigram_dist_fn,
                dp_m_max, dp_m_min,
                num_extra_det > 0 ? extra_det_toks : nullptr, num_extra_det,
                pld_enabled_ ? &suffix_cache_ : nullptr,
                pld_enabled_ ? &token_history_ : nullptr,
                last_suffix_src_pos_, last_suffix_from_sess_,
                sampled_sel ? BtvTreeMode::AUTO : BtvTreeMode::GREEDY_PQ,
                sampled_sel ? &temp_cal_ : nullptr,
                m1_gate_.accept_mean()
            );
            m8_btv_num_dists = btr.num_dists;
            if (m8_dag.n_nodes < 2u && capped_B >= 2) {
                m8_dag.add_node(draft[0] >= 0 ? draft[0] : 0, 0, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
            }
            reorder_dag_spine_first(m8_dag);
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();

            const int M8 = static_cast<int>(m8_dag.n_nodes);
            int parents_m8[16];
            bool is_linear_m8 = true;
            for (int i = 0; i < M8; ++i) {
                parents_m8[i] = static_cast<int>(m8_dag.parent[i]);
                if (parents_m8[i] != i - 1) is_linear_m8 = false;
            }
            TreeParams final_tp = make_tree_params(parents_m8, M8, static_cast<uint32_t>(pre_pos));
            last_m8_chosen_ = M8;
            last_m8_pad0_ = final_tp.pad0;

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int i = 0; i < M8; ++i) tid_ptr[i] = m8_dag.token_id[i];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, M8, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb2 = nil;
            bool prof_round = false;
            const bool hit_a = (cb2_pre_a != nil) && (M8 == pre_a_M) && (pre_uses_wy || final_tp.pad0 <= pre_pad0);
            const bool hit_b = (!hit_a) && (cb2_pre_b != nil) && (M8 == pre_b_M) && (pre_uses_wy || final_tp.pad0 <= pre_pad0);
            if (hit_a || hit_b) {
                std::memcpy([(id<MTLBuffer>)buf_tree_params_ contents], &final_tp, sizeof(final_tp));
                if (buf_gdn_tree_wy_params_ != nil) {
                    GdnTreeWyParams wyp{};
                    wyp.M         = static_cast<uint32_t>(M8);
                    wyp.Hk        = static_cast<uint32_t>(lin_num_k_heads_);
                    wyp.Hv        = static_cast<uint32_t>(lin_num_v_heads_);
                    wyp.Dk        = static_cast<uint32_t>(lin_head_k_dim_);
                    wyp.Dv        = static_cast<uint32_t>(lin_head_v_dim_);
                    wyp.v_stride  = static_cast<uint32_t>(lin_conv_dim_);
                    wyp.v_offset  = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
                    wyp.slot_base = 0u;
                    wyp.out_base  = 0u;
                    for (int t = 0; t < M8 && t < 8; ++t) {
                        wyp.parent[t] = parents_m8[t];
                        wyp.mask[t]   = 0u;
                    }
                    std::memcpy([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], &wyp, sizeof(wyp));
                }
                uint32_t mn_qp = 0u, mx_kv = 0u;
                fill_dag_masks_from_tree(
                    final_tp, reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]), mn_qp, mx_kv);
                cb2 = hit_a ? cb2_pre_a : cb2_pre_b;
                rec_slot_ = hit_a ? pre_a_rec : pre_b_rec;
                pending_replay_m_ = hit_a ? pre_a_pend : pre_b_pend;
                rec_slot_used_wy_[0] = hit_a ? pre_a_wy[0] : pre_b_wy[0];
                rec_slot_used_wy_[1] = hit_a ? pre_a_wy[1] : pre_b_wy[1];
                const auto& win_qp = hit_a ? pre_a_qp : pre_b_qp;
                if (!win_qp.empty()) {
                    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = win_qp[static_cast<size_t>(i)];
                }
            } else {
                restore_pre_meta();
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                prof_round = prof_on_ && (M8 == 8);
                struct ProfGuard {
                    Qwen38Model* self;
                    bool active;
                    ~ProfGuard() { if (active) { self->prof_cb_ = nil; self->prof_cur_enc_ = nil; } }
                } prof_guard{this, prof_round};
                id<MTLComputeCommandEncoder> enc2 = prof_round
                    ? (id<MTLComputeCommandEncoder>)prof_begin(cb2, "pre")
                    : [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                cur_tree_ = is_linear_m8 ? TreeParams{} : final_tp;
                encode_chunk(enc2, M8, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/M8, v_rp);
                cur_tree_ = TreeParams{};
                if (prof_round) { enc2 = (id<MTLComputeCommandEncoder>)prof_cur_enc_; }
                [enc2 endEncoding];
            }
            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.error) {
                restore_verify_state();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree CB2 error: ") +
                                         [[cb2.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
            if (prof_round) prof_finish_round(cb2_gpu_ms);
            if (cb2_gpu_ms > 0.5) {
                const int eff_ctx_ema = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_) ? sparse_kv_budget_ : pre_pos;
                const double ctx_k_ema = static_cast<double>(eff_ctx_ema) * 1e-3;
                const double kv_bs = (kv_bits_ == 16) ? 1.75 : ((kv_bits_ == 4) ? 0.62 : 1.0);
                const double fa_gs = (static_cast<double>(num_layers_ / std::max(1, full_attn_interval_)) / 16.0) *
                                     (static_cast<double>(num_kv_heads_) * static_cast<double>(head_dim_) / (4.0 * 256.0));
                const bool reg4d_on   = (head_dim_ == 256 && pso_unified_attn_p1_reg4d_[0] != nil);
                const bool attn_2d_on = (pso_unified_attn_p1_2d_ != nil);
                const int gqa_ema     = num_heads_ / std::max(1, num_kv_heads_);
                const bool bq48_on    = (head_dim_ == 256 && M8 * gqa_ema > 24 && pso_unified_attn_p1_2d_bq48_ != nil);
                const double kv_bs_eff = reg4d_on
                    ? ((kv_bits_ == 16) ? 1.50 : ((kv_bits_ == 4) ? 0.96 : 1.0))
                    : kv_bs;
                const double m8_slope = reg4d_on
                    ? ((M8 == 2) ? 0.105 : ((M8 <= 4) ? 0.146 : ((M8 == 5) ? 0.184 : 0.275)))
                    : (bq48_on ? 0.310 : (attn_2d_on ? 0.334 : 0.365));
                const double attn_slope = (reg4d_on
                    ? m8_slope
                    : ((M8 <= 4) ? (attn_2d_on ? 0.175 : 0.193) : m8_slope)) * fa_gs * kv_bs_eff * bw_scale;
                const double gdn_sub = (M8 <= 4) ? static_cast<double>(gdn4_ms) : static_cast<double>(gdn8_ms);
                const double prior_m_base = (M8 == 2) ? 34.4 : ((M8 == 3) ? 38.0 : ((M8 <= 4) ? 39.9 : 41.9));
                const double canon_base   = (M8 <= 4) ? 39.9 : 41.9;
                const double prior_b      = prior_m_base * static_cast<double>(mem_scale);
                const double obs_raw      = std::clamp(cb2_gpu_ms - attn_slope * ctx_k_ema - gdn_sub, 0.4 * prior_b, 2.5 * prior_b);
                const double obs_base     = obs_raw * (canon_base / prior_m_base);
                const int bslot = (M8 <= 4) ? 0 : 1;
                ema_df_base_ms_[bslot] = (ema_df_base_ms_[bslot] > 0.1f)
                    ? (0.80f * ema_df_base_ms_[bslot] + 0.20f * static_cast<float>(obs_base))
                    : static_cast<float>(obs_base);
            }
            ran_m8_tree = true;
            verify_K = std::max(1, M8 - 1);
            m8_spine_len = 0;
            for (int i = 1; i < M8; ++i) {
                if (m8_dag.branch_id[i] == 0u) ++m8_spine_len;
            }
            if (m8_spine_len <= 0) m8_spine_len = verify_K;
        } else if (df_use_1cb_) {
            // One command buffer: draft, candidate selection and target verify run on the GPU with no CPU step between.
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            use_sampled_q = sampled_sel;

            DFlashGpuSelectArgs sargs{};
            sargs.topk_cands_buf      = buf_df_topk_out_;
            sargs.sel_h_f16_buf       = buf_df_sel_h_;
            sargs.out_token_ids_buf   = buf_token_ids_;
            sargs.out_draft_dists_buf = sampled_sel ? buf_draft_dists_ : nil;
            sargs.seen_mask_buf       = ((sel_rp != 1.0f || sel_pp != 0.0f) && buf_seen_tok_mask_ != nil) ? buf_seen_tok_mask_ : nil;
            sargs.seen_mask_len       = sargs.seen_mask_buf ? static_cast<uint32_t>(vocab_size_) : 0u;
            sargs.anchor_token        = anchor_token;
            sargs.sampled             = sampled_sel;
            sargs.write_anchor_at_0   = true;
            sargs.temperature         = df_temp;
            sargs.seed                = sampled_sel ? sampler->next_seed() : 0ull;
            sargs.top_k               = df_topk;
            sargs.top_p               = df_topp;
            sargs.repeat_penalty      = sel_rp;
            sargs.presence_penalty    = sel_pp;
            sargs.cand_k              = df_sel_top_k_;

            const int verify_B = verify_B_cap;
            verify_K = std::max(1, verify_B - 1);
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_cow_page_copies(enc, cow_ops);
            encode_dflash_draft_step(enc, pre_pos);
            dflash_->encode_candidate_select(enc, pso_df_cand_select_, sargs);
            encode_chunk(enc, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal 1-CB DFlash draft+verify CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb1_gpu_ms = 0.0;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;

            const int* tid_ptr = reinterpret_cast<const int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int d = 0; d < verify_K; ++d) draft[d] = tid_ptr[d + 1];
            if (sampled_sel) {
                active_df_dists = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
            }
        } else {
            // Two command buffers with candidate selection on the CPU between them (used with CPU embedding).
            const int verify_B = verify_B_cap;
            verify_K = std::max(1, verify_B - 1);
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            if (use_cpu_embed_) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                cpu_embed_.gather_f32(&anchor_token, 1, df_h);
                const size_t row_f = static_cast<size_t>(hidden_size_);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * row_f, df_mask_embed_.data(), row_f * sizeof(float));
                }
            }

            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_dflash_draft_step(enc1, pre_pos);
            [enc1 endEncoding];
            [cb1 commit];

            const bool allow_pre_cb2 = true;
            id<MTLCommandBuffer> cb2 = nil;
            if (allow_pre_cb2) {
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                encode_chunk(enc2, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
                [enc2 endEncoding];
            }

            [cb1 waitUntilCompleted];
            if (cb1.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash draft CB error: ") +
                                         [[cb1.error localizedDescription] UTF8String]);
            }
            cb1_gpu_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;

            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t* sel_h_f16   = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            const uint8_t* seen_ptr = seen_tok_mask_.empty() ? nullptr : seen_tok_mask_.data();
            const size_t seen_len   = seen_tok_mask_.size();
            if (!sampled_sel) {
                dflash_->select_greedy(anchor_token, topk_cands, sel_h_f16, draft,
                                       sel_rp, sel_pp, seen_ptr, seen_len,
                                       static_cast<int>(df_sel_top_k_));
                use_sampled_q = false;
            } else {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists,
                                        df_topk, df_topp,
                                        sel_rp, sel_pp, seen_ptr, seen_len,
                                        static_cast<int>(df_sel_top_k_));
                use_sampled_q = true;
            }
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            for (int d = 0; d < verify_K; ++d) tid_ptr[d + 1] = draft[d];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, verify_B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            if (!allow_pre_cb2) {
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                encode_chunk(enc2, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
                [enc2 endEncoding];
            }

            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.error) {
                restore_verify_state();
                throw std::runtime_error(std::string("Metal DFlash verify CB error: ") +
                                         [[cb2.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
        }
    }

    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    // Verification. Greedy accepts drafts equal to the target argmax; sampling uses tree or block verification.
    int accepted = 0;
    int bonus_tok = 0;
    bool hit_eos_stop = false;
    uint32_t win_path[MAX_VERIFY] = {};
    int committed_toks[MAX_VERIFY] = {};
    bool path_noncontig = false;

    if (ran_m8_tree) {
        WideDagVerifyResult vr{};
        if (is_greedy) {
            const uint32_t* u_preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
            int32_t i_preds[MAX_VERIFY];
            for (uint32_t i = 0; i < m8_dag.n_nodes; ++i) i_preds[i] = static_cast<int32_t>(u_preds[i]);
            vr = verify_wide_dag_greedy_argmax(m8_dag, i_preds);
        } else {
            const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
            const LogitCand* all_cands = (v_margin > 0.0f) ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]) : nullptr;
            const uint32_t* cand_cnts  = (v_margin > 0.0f) ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]) : nullptr;
            bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
            if (!need_full) {
                for (uint32_t r = 0; r < m8_dag.n_nodes; ++r) {
                    if (cand_cnts[r] == 0u || cand_cnts[r] > MAX_VERIFY_CANDS) { need_full = true; break; }
                }
            }
            id tmp_logits = nil;
            const float* all_logits = need_full ? read_private_verify_rows_tmp(buf_mtp_logits_, m8_dag.n_nodes, tmp_logits) : nullptr;
            vr = verify_wide_dag_btv(
                m8_dag, *sampler, all_logits, vocab_size_, all_cands, cand_cnts, MAX_VERIFY_CANDS,
                (use_sampled_q && m8_btv_num_dists > 0) ? m8_btv_dists : nullptr,
                use_sampled_q ? m8_btv_num_dists : 0,
                /*observe_tokens=*/has_pen, /*use_gumbel_clock=*/!has_pen,
                &info_.eos_token_ids);
        }
        // Stop at an EOS inside the path and record the winning path.
        win_path[0] = 0u;
        committed_toks[0] = anchor_token;
        for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
            const int tok = vr.emitted_tokens[i];
            out_tokens.push_back(tok);
            if (i + 1 < vr.accepted_nodes.size() && !is_eos_token(tok)) {
                ++accepted;
                win_path[accepted] = static_cast<uint32_t>(vr.accepted_nodes[i + 1]);
                committed_toks[accepted] = m8_dag.token_id[win_path[accepted]];
            } else {
                bonus_tok = tok;
                if (is_eos_token(tok)) hit_eos_stop = true;
                break;
            }
        }
        for (int j = 0; j <= accepted; ++j) {
            if (win_path[j] != static_cast<uint32_t>(j)) { path_noncontig = true; break; }
        }
    } else if (is_greedy) {
        const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
        for (int d = 0; d < verify_K; ++d) {
            if (static_cast<int>(preds[d]) == draft[d]) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                ++accepted;
            } else {
                break;
            }
        }
        if (!hit_eos_stop) {
            bonus_tok = static_cast<int>(preds[accepted]);
            out_tokens.push_back(bonus_tok);
        }
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    } else if (use_sampled_q) {
        // Linear block verification (Sun et al. 2024, Algorithm 2).
        const LogitCand* all_cands = (v_margin > 0.0f) ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]) : nullptr;
        const uint32_t* cand_cnts  = (v_margin > 0.0f) ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]) : nullptr;
        bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
        if (!need_full) {
            for (int d = 0; d <= verify_K; ++d) {
                if (cand_cnts[d] == 0u || cand_cnts[d] > MAX_VERIFY_CANDS) { need_full = true; break; }
            }
        }
        id tmp_logits = nil;
        const float* all_logits = need_full ? read_private_verify_rows_tmp(buf_mtp_logits_, static_cast<uint32_t>(verify_K + 1), tmp_logits) : nullptr;
        const float* lg_rows[MAX_VERIFY + 1]{};
        const LogitCand* gc_rows[MAX_VERIFY + 1]{};
        for (int d = 0; d <= verify_K; ++d) {
            lg_rows[d] = all_logits ? (all_logits + static_cast<size_t>(d) * vocab_size_) : nullptr;
            gc_rows[d] = all_cands ? (all_cands + static_cast<size_t>(d) * MAX_VERIFY_CANDS) : nullptr;
        }
        int eos_for_call = info_.eos_token_ids.empty() ? -1 : info_.eos_token_ids[0];
        for (int d = 0; d < verify_K; ++d) {
            if (is_eos_token(draft[d])) { eos_for_call = draft[d]; break; }
        }
        const LinearBlockVerifyResult lbr = sampler->verify_linear_block(
            verify_K, draft, active_df_dists, all_logits ? lg_rows : nullptr, vocab_size_,
            all_cands ? gc_rows : nullptr,
            cand_cnts,
            all_cands ? MAX_VERIFY_CANDS : 0u,
            /*observe_tokens=*/true, eos_for_call);
        accepted = lbr.accepted_count;
        bonus_tok = lbr.bonus_token;
        hit_eos_stop = lbr.stopped_at_eos || is_eos_token(bonus_tok);
        for (int d = 0; d < accepted; ++d) out_tokens.push_back(draft[d]);
        out_tokens.push_back(bonus_tok);
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    } else {
        const LogitCand* all_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]);
        const uint32_t* cand_cnts  = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]);
        auto lazy_df_row_lg = [&](int row_idx) -> const float* {
            if (v_margin > 0.0f && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= MAX_VERIFY_CANDS) return nullptr;
            return read_private_verify_row(buf_mtp_logits_, static_cast<uint32_t>(row_idx));
        };
        const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
        const bool use_clock_det = (!use_sampled_q && !has_pen);
        bool stopped = false;
        for (int d = 0; d < verify_K; ++d) {
            const float* row_lg        = lazy_df_row_lg(d);
            const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(d) * MAX_VERIFY_CANDS) : nullptr;
            bool ok = false;
            int tok = 0;
            if (use_clock_det) {
                tok = sampler->sample_gumbel_clock(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_,
                    static_cast<uint64_t>(pre_pos + d));
                ok = (tok == draft[d]);
            } else {
                const DraftDist* dd = use_sampled_q ? &active_df_dists[d] : nullptr;
                tok = sampler->sample_or_accept_draft_dist(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_, draft[d], dd, ok);
            }
            if (ok) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    stopped = true;
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                sampler->observe(draft[d]);
                ++accepted;
            } else {
                bonus_tok = tok;
                out_tokens.push_back(bonus_tok);
                stopped = true;
                break;
            }
        }
        if (!stopped) {
            const float* last_lg        = lazy_df_row_lg(verify_K);
            const LogitCand* last_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(verify_K) * MAX_VERIFY_CANDS) : nullptr;
            bonus_tok = use_clock_det
                ? sampler->sample_gumbel_clock(
                      last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_,
                      static_cast<uint64_t>(pre_pos + verify_K))
                : sampler->sample_from_cands(last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_);
            out_tokens.push_back(bonus_tok);
        }
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    }

    // Advance the suffix continuation if every draft was accepted and the bonus token matches it; otherwise drop it.
    if (from_suffix_stream && accepted == verify_K && !hit_eos_stop && !is_eos_token(bonus_tok) &&
        (df_suffix_pos_ + verify_K) < df_suffix_len_ &&
        bonus_tok == df_suffix_buf_[df_suffix_pos_ + verify_K]) {
        df_suffix_pos_ += verify_K + 1;
        df_suffix_expect_anchor_ = bonus_tok;
    } else {
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
    }

    // Update the DFlash acceptance EMA, the M=1 gate, the temperature calibrator and the throttle.
    if (!used_pld) {
        const float rnd_ms = static_cast<float>(cb1_gpu_ms + cb2_gpu_ms);
        if (rnd_ms > 0.1f) {
            df_round_ms_ = (df_round_ms_ > 0.0f) ? (0.75f * df_round_ms_ + 0.25f * rnd_ms) : rnd_ms;
        }
        // On tree rounds, divide accepted tokens by the spine length, floored at 4. Without the floor a
        // shallow tree that accepts one token would count as a full acceptance and inflate df_ema_acc_.
        const int eff_denom = ran_m8_tree ? std::max(4, m8_spine_len) : std::max(1, verify_K);
        const float acc_rate = std::min(1.0f, static_cast<float>(accepted) / static_cast<float>(eff_denom));
        df_ema_acc_ = 0.75f * df_ema_acc_ + 0.25f * acc_rate;
        if (accepted == 0) {
            ++df_zero_streak_;
        } else {
            df_zero_streak_ = 0;
        }
        if (ran_m8_tree && m8_raw_d0_pred >= 0.0f) {
            const int emitted_d0 = (accepted >= 1) ? committed_toks[1] : bonus_tok;
            const float d0_hit = (m8_d0_mode1_id >= 0 && emitted_d0 == m8_d0_mode1_id) ? 1.0f : 0.0f;
            df_ema_d0_hit_  = 0.80f * df_ema_d0_hit_  + 0.20f * d0_hit;
            df_ema_d0_pred_ = 0.80f * df_ema_d0_pred_ + 0.20f * m8_raw_d0_pred;
        }
        float bonus_H = -1.0f;
        if (!is_greedy) {
            const LogitCand* all_cands = (v_margin > 0.0f) ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]) : nullptr;
            const uint32_t* cand_cnts  = (v_margin > 0.0f) ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]) : nullptr;
            auto lazy_cal_row_lg = [&](uint32_t r_idx) -> const float* {
                if (all_cands && cand_cnts && cand_cnts[r_idx] > 0u && cand_cnts[r_idx] <= MAX_VERIFY_CANDS) return nullptr;
                return read_private_verify_row(buf_mtp_logits_, r_idx);
            };
            const uint32_t b_row = win_path[accepted];
            bool b_row_extracted = false;
            if (use_sampled_q) {
                const int max_cal_d = std::min(accepted, std::min(verify_K, K) - 1);
                for (int d = 0; d <= max_cal_d; ++d) {
                    if (ran_m8_tree && d > 0 && committed_toks[d] != draft[d - 1]) break;
                    const DraftDist& q_raw = ran_m8_tree ? df_dists[d] : active_df_dists[d];
                    if (q_raw.count < 2u) continue;
                    const uint32_t r_idx = win_path[d];
                    const size_t pn = sampler->extract_target_distribution(
                        all_cands ? (all_cands + static_cast<size_t>(r_idx) * MAX_VERIFY_CANDS) : nullptr,
                        cand_cnts ? cand_cnts[r_idx] : 0u,
                        all_cands ? MAX_VERIFY_CANDS : 0u,
                        lazy_cal_row_lg(r_idx),
                        vocab_size_, cal_p_ids_, cal_p_probs_);
                    if (pn > 0u) {
                        temp_cal_.update_depth(d, cal_p_ids_.data(), cal_p_probs_.data(), pn, q_raw);
                        if (r_idx == b_row) {
                            bonus_H = compute_dist_entropy(cal_p_probs_.data(), pn);
                            b_row_extracted = true;
                        }
                    }
                }
            }
            if (!b_row_extracted) {
                const size_t b_pn = sampler->extract_target_distribution(
                    all_cands ? (all_cands + static_cast<size_t>(b_row) * MAX_VERIFY_CANDS) : nullptr,
                    cand_cnts ? cand_cnts[b_row] : 0u,
                    all_cands ? MAX_VERIFY_CANDS : 0u,
                    lazy_cal_row_lg(b_row),
                    vocab_size_, cal_p_ids_, cal_p_probs_);
                if (b_pn > 0u) bonus_H = compute_dist_entropy(cal_p_probs_.data(), b_pn);
            }
        }
        last_bonus_entropy_ = bonus_H;
        m1_gate_.observe(accepted, ran_m8_tree ? std::max(1, m8_spine_len) : std::max(1, verify_K), bonus_H);
        const int z_thresh = ran_m8_tree ? 6 : 4;
        if (accepted == 0 && df_zero_streak_ >= z_thresh && df_round_ms_ > 0.1f) {
            const float est_m1_ms = (df_m1_ms_ > 0.1f) ? df_m1_ms_ : (0.72f * df_round_ms_);
            const float cost_ratio = std::clamp(df_round_ms_ / est_m1_ms, 1.05f, 3.0f);
            const float expected_toks = 1.0f + static_cast<float>(verify_K) * df_ema_acc_;
            if (expected_toks < 0.94f * cost_ratio) {
                df_throttle_skip_ = 12;
            }
        }
    } else {
        wide_hazard_est_.observe(accepted, verify_K);
        if (accepted >= 2) {
            df_ema_acc_ = std::max(df_ema_acc_, 0.30f);
            df_zero_streak_ = 0;
        }
    }
    wide_last_acc_ = used_pld ? accepted : 0;
    if (wide_miss_cooldown_ > 0) --wide_miss_cooldown_;
    if (used_pld) {
        if (last_suffix_src_pos_ >= 0) {
            last_suffix_src_pos_ += static_cast<int32_t>(accepted + 1);
            last_suffix_stale_steps_ = 0;
        }
    } else if (last_suffix_src_pos_ >= 0) {
        if (++last_suffix_stale_steps_ >= 4) {
            last_suffix_src_pos_ = -1;
            last_suffix_stale_steps_ = 0;
        }
    }

    const int win_len = accepted + 1;
    if (path_noncontig) {
        // A non-contiguous tree branch won. encode_kv_compact_path() must run before kv_pool_.commit_tokens(),
        // which releases the speculative source pages past pre_pos + win_len.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (dflash_loaded_) {
                const size_t row_bytes = dflash_->config().target_layer_ids.size() *
                                         static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (int j = 0; j < win_len; ++j) {
                    if (win_path[j] != static_cast<uint32_t>(j)) {
                        [blit copyFromBuffer:(id<MTLBuffer>)buf_df_capture_
                                sourceOffset:static_cast<size_t>(win_path[j]) * row_bytes
                                    toBuffer:(id<MTLBuffer>)buf_df_capture_
                           destinationOffset:static_cast<size_t>(j) * row_bytes
                                        size:row_bytes];
                    }
                }
                [blit endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_kv_compact_path(enc, pre_pos, win_path, win_len);
            encode_gdn_replay_compute(enc, win_len, win_path);
            if (dflash_loaded_) {
                encode_dflash_context_commit(enc, 0, win_len, pre_pos);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree non-contig commit error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        if (dflash_loaded_) {
            df_kv_len_ = pre_pos + win_len;
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        }
        pending_sync_ = false;
        pending_replay_m_ = 0;
        pending_path_noncontig_ = false;
        pending_path_len_ = 0;
        df_pending_commit_ = 0;
    } else {
        // Contiguous path: defer the GDN replay and the DFlash context commit to the next round's command buffer.
        pending_sync_ = true;
        pending_replay_m_ = win_len;
        pending_path_noncontig_ = false;
        pending_path_len_ = static_cast<uint32_t>(win_len);
        for (int j = 0; j < win_len; ++j) pending_path_[j] = static_cast<uint32_t>(j);
        df_pending_commit_ = win_len;
        df_pending_pos_ = pre_pos;
    }

    pos_ = pre_pos + win_len;
    kv_pool_.commit_tokens(active_kv_pages_, pre_pos, committed_toks, win_len, rope_delta_, active_img_sig_);
    sync_page_table_gpu();
    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);
    push_history_tokens_batch(committed_toks, static_cast<size_t>(win_len), false);

    if (kDfProf) {
        std::fprintf(stderr, "[df_prof] pos=%d acc=%d/%d pld=%d tree=%d nc=%d ema=%.2f cb1=%.2fms sel=%.1fus cb2=%.2fms\n",
                     pre_pos, accepted, verify_K, used_pld ? 1 : 0, ran_m8_tree ? 1 : 0, path_noncontig ? 1 : 0,
                     df_ema_acc_, cb1_gpu_ms, sel_us, cb2_gpu_ms);
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = win_len;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = verify_K;
        stats->pld_hits = used_pld ? 1 : 0;
    }
}

void Qwen38Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    if (dflash_loaded_) {
        if (pos_ + dflash_->config().block_size > max_seq_len_) {
            int nxt = forward_greedy(anchor_token, stats);
            out_tokens.push_back(nxt);
            return;
        }
        forward_dflash_impl(anchor_token, nullptr, out_tokens, stats);
        return;
    }
    if (!mtp_loaded_ || pos_ + MAX_VERIFY > max_seq_len_ ||
        (max_spec_tokens_ > 0 && max_spec_tokens_ <= 1)) {
        int nxt = forward_greedy(anchor_token, stats);
        out_tokens.push_back(nxt);
        return;
    }
    forward_mtp_tree_impl(anchor_token, nullptr, out_tokens, stats);
}

void Qwen38Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    if (dflash_loaded_) {
        if (pos_ + dflash_->config().block_size > max_seq_len_) {
            const float* lg = forward(&anchor_token, 1, nullptr, stats);
            out_tokens.push_back(sampler.sample(lg, vocab_size_));
            return;
        }
        forward_dflash_impl(anchor_token, &sampler, out_tokens, stats);
        return;
    }
    if (!mtp_loaded_ || pos_ + MAX_VERIFY > max_seq_len_ ||
        (max_spec_tokens_ > 0 && max_spec_tokens_ <= 1)) {
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, vocab_size_));
        return;
    }
    forward_mtp_tree_impl(anchor_token, &sampler, out_tokens, stats);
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

    const auto mem_budgets = MemoryGovernor::compute_budgets(ctx_.recommended_max_working_set_size());
    size_t staging_cap = mem_budgets.micache_staging_bytes;
    if (const char* ov = std::getenv("MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES")) {
        const unsigned long long v = std::strtoull(ov, nullptr, 10);
        if (v >= 65536ull) staging_cap = static_cast<size_t>(v);
    }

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

        const size_t tok_bytes = tokens.size() * sizeof(int);
        const size_t img_bytes = image_hashes.size() * sizeof(uint64_t);
        const uint64_t v3_ext_off = sizeof(hdr) + tok_bytes + sizeof(meta) + img_bytes;
        const uint64_t pre_pad_off = v3_ext_off + sizeof(v3_ext);
        const uint64_t state_base_off = micache_align16(pre_pad_off);
        const size_t pad_bytes = static_cast<size_t>(state_base_off - pre_pad_off);

        const uint64_t tmp_seq = save_tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);
        const std::string tmp_path = path + "." + std::to_string(static_cast<long>(::getpid())) +
                                     "." + std::to_string(tmp_seq) + ".tmp";
        int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return false;
        set_fd_nocache(fd);

        auto pwrite_all = [&](const void* buf, size_t nbytes, uint64_t file_off) -> bool {
            const uint8_t* p = static_cast<const uint8_t*>(buf);
            size_t done = 0;
            while (done < nbytes) {
                const size_t chunk = std::min<size_t>(nbytes - done, 16ull << 20);
                ssize_t w = ::pwrite(fd, p + done, chunk, static_cast<off_t>(file_off + done));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (w == 0) return false;
                done += static_cast<size_t>(w);
            }
            return true;
        };

        auto cleanup_fail = [&]() -> bool {
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        };

        static constexpr char kZeroPad[16] = {};
        bool ok = pwrite_all(&hdr, sizeof(hdr), 0) &&
                  pwrite_all(tokens.data(), tok_bytes, sizeof(hdr)) &&
                  pwrite_all(&meta, sizeof(meta), sizeof(hdr) + tok_bytes) &&
                  (img_bytes == 0 || pwrite_all(image_hashes.data(), img_bytes, sizeof(hdr) + tok_bytes + sizeof(meta))) &&
                  pwrite_all(&v3_ext, sizeof(v3_ext), v3_ext_off) &&
                  (pad_bytes == 0 || pwrite_all(kZeroPad, pad_bytes, pre_pad_off));
        if (!ok) return cleanup_fail();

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

            auto blit_buf_stream = [&](id src_buf, size_t nbytes, uint64_t dst_file_off) -> bool {
                size_t done = 0;
                while (done < nbytes) {
                    const size_t chunk = std::min<size_t>(nbytes - done, stage_sz);
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:(id<MTLBuffer>)src_buf sourceOffset:done toBuffer:stage destinationOffset:0 size:chunk];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;
                    if (!pwrite_all(sp, chunk, dst_file_off + done)) return false;
                    done += chunk;
                }
                return true;
            };

            size_t off = 0;
            for (int i = 0; i < num_layers_ && ok; ++i) {
                if (layers_[i].is_linear) {
                    ok = blit_buf_stream(states_[i].conv_state, cs_bytes, state_base_off + off);
                    off += cs_bytes;
                    if (ok) ok = blit_buf_stream(states_[i].ssm_state, ss_bytes, state_base_off + off);
                    off += ss_bytes;
                } else {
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

                        ok = pwrite_all(sp + sk_off, k_sl, k_base + static_cast<size_t>(t0) * per_tok_kv) &&
                             pwrite_all(sp + sv_off, k_sl, v_base + static_cast<size_t>(t0) * per_tok_kv) &&
                             (sb_sl == 0 || pwrite_all(sp + sks_off, sb_sl, ks_base + static_cast<size_t>(t0) * per_tok_sb)) &&
                             (sb_sl == 0 || pwrite_all(sp + svs_off, sb_sl, vs_base + static_cast<size_t>(t0) * per_tok_sb));
                        t0 += nt;
                    }
                    off += 2 * kv_active + 2 * sb_active;
                }
            }
            if (ok && mtp_loaded_) {
                if (mtp_kv_active > 0) {
                    ok = blit_buf_stream(mtp_k_cache_, mtp_kv_active, state_base_off + off);
                    off += mtp_kv_active;
                    if (ok) ok = blit_buf_stream(mtp_v_cache_, mtp_kv_active, state_base_off + off);
                    off += mtp_kv_active;
                    if (ok && mtp_sb_active > 0) {
                        ok = blit_buf_stream(mtp_k_sb_, mtp_sb_active, state_base_off + off);
                        off += mtp_sb_active;
                        if (ok) ok = blit_buf_stream(mtp_v_sb_, mtp_sb_active, state_base_off + off);
                        off += mtp_sb_active;
                    }
                }
                if (ok) ok = blit_buf_stream(buf_mtp_last_hid_, mtp_hid_bytes, state_base_off + off);
                off += mtp_hid_bytes;
            }
            if (ok && dflash_loaded_) {
                for (int l = 0; l < dflash_->config().num_layers && ok; ++l) {
                    ok = blit_buf_stream(df_k_cache_[l], df_ring_sz, state_base_off + off);
                    off += df_ring_sz;
                    if (ok) ok = blit_buf_stream(df_v_cache_[l], df_ring_sz, state_base_off + off);
                    off += df_ring_sz;
                }
            }
        }
        if (!ok) return cleanup_fail();

        // Compute bit-exact MICACHE3 payload_hash via bounded 4 MiB F_NOCACHE pread pass & patch v3_ext.
        const uint64_t seed = compute_micache_v3_header_seed(
            hdr, v3_ext, tokens.data(), tok_bytes, meta,
            image_hashes.empty() ? nullptr : image_hashes.data(), img_bytes);
        MicacheFastHasher hasher(seed);
        std::vector<uint8_t> rbuf(std::min<size_t>(4ull << 20, total_state));
        size_t hashed = 0;
        while (hashed < total_state) {
            const size_t want = std::min<size_t>(rbuf.size(), total_state - hashed);
            ssize_t nr = ::pread(fd, rbuf.data(), want, static_cast<off_t>(state_base_off + hashed));
            if (nr < 0) {
                if (errno == EINTR) continue;
                return cleanup_fail();
            }
            if (nr == 0) return cleanup_fail();
            hasher.update(rbuf.data(), static_cast<size_t>(nr));
            hashed += static_cast<size_t>(nr);
        }
        v3_ext.payload_hash = hasher.finalize();
        if (!pwrite_all(&v3_ext, sizeof(v3_ext), v3_ext_off)) return cleanup_fail();
        if (::fsync(fd) != 0) return cleanup_fail();
        if (::close(fd) != 0) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::error_code rec;
            std::filesystem::remove(tmp_path, rec);
            return false;
        }
        return true;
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
        const uint64_t pre_pad_off = sizeof(hdr)
            + static_cast<uint64_t>(toks_copy.size()) * sizeof(int)
            + sizeof(meta)
            + static_cast<uint64_t>(imgs_copy.size()) * sizeof(uint64_t)
            + sizeof(v3_ext);
        const size_t pad_bytes = static_cast<size_t>(micache_align16(pre_pad_off) - pre_pad_off);

        try {
            save_in_flight_.store(true, std::memory_order_release);
            save_thread_ = std::thread([this, stage_owner = std::move(stage_owner), stage_ptr, hdr, meta, v3_ext,
                                        pad_bytes, tmp_seq, toks_copy = std::move(toks_copy),
                                        imgs_copy = std::move(imgs_copy), path_copy = std::move(path_copy),
                                        total_state]() mutable {
                struct SaveFlagGuard {
                    std::atomic<bool>& flag;
                    ~SaveFlagGuard() { flag.store(false, std::memory_order_release); }
                } flag_guard{save_in_flight_};

                // Integrity checksum over header, v3_ext, tokens, meta, imgs and state.
                v3_ext.payload_hash = compute_micache_v3_hash(
                    hdr, v3_ext,
                    toks_copy.data(), toks_copy.size() * sizeof(int),
                    meta,
                    imgs_copy.empty() ? nullptr : imgs_copy.data(), imgs_copy.size() * sizeof(uint64_t),
                    stage_ptr, total_state);

                const std::string tmp_path = path_copy + "." + std::to_string(static_cast<long>(::getpid())) +
                                             "." + std::to_string(tmp_seq) + ".tmp";
                int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
                if (fd < 0) {
                    std::fprintf(stderr, "[prefix_cache] Failed to create temp checkpoint %s (errno=%d)\n",
                                 tmp_path.c_str(), errno);
                    return;
                }
                set_fd_nocache(fd);
                auto write_all = [&](const void* buf, size_t nbytes) -> bool {
                    const uint8_t* p = static_cast<const uint8_t*>(buf);
                    size_t done = 0;
                    while (done < nbytes) {
                        // One write(2) call on macOS is limited to less than 2 GiB; write slices of at most 16 MiB.
                        const size_t chunk = std::min<size_t>(nbytes - done, 16ull * 1024ull * 1024ull);
                        ssize_t w = ::write(fd, p + done, chunk);
                        if (w < 0) {
                            if (errno == EINTR) continue;
                            return false;
                        }
                        if (w == 0) return false;
                        done += static_cast<size_t>(w);
                    }
                    return true;
                };

                static constexpr char kZeroPad[16] = {};
                bool ok = write_all(&hdr, sizeof(hdr)) &&
                          write_all(toks_copy.data(), toks_copy.size() * sizeof(int)) &&
                          write_all(&meta, sizeof(meta)) &&
                          (imgs_copy.empty() || write_all(imgs_copy.data(), imgs_copy.size() * sizeof(uint64_t))) &&
                          write_all(&v3_ext, sizeof(v3_ext)) &&
                          (pad_bytes == 0 || write_all(kZeroPad, pad_bytes)) &&
                          write_all(stage_ptr, total_state);
                if (ok && ::fsync(fd) != 0) ok = false;
                if (::close(fd) != 0) ok = false;

                if (ok) {
                    std::error_code ec;
                    std::filesystem::rename(tmp_path, path_copy, ec);
                    if (ec) {
                        std::fprintf(stderr, "[prefix_cache] Failed to rename %s -> %s: %s\n",
                                     tmp_path.c_str(), path_copy.c_str(), ec.message().c_str());
                        std::error_code rec;
                        std::filesystem::remove(tmp_path, rec);
                    }
                } else {
                    std::fprintf(stderr, "[prefix_cache] Failed writing checkpoint %s (errno=%d)\n",
                                 tmp_path.c_str(), errno);
                    std::error_code ec;
                    std::filesystem::remove(tmp_path, ec);
                }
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
        add_tv(q.w); add_tv(q.s); add_tv(q.b);
    };
    auto add_df_q4 = [&](const DFlashQ4Weight& q) {
        add_tv(q.w); add_tv(q.s); add_tv(q.b);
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
    if (ctx_.supports_residency_set()) {
        std::vector<id> res_allocs = keep_warm_bufs_;
        if (scratch_heap_ != nil) res_allocs.push_back(scratch_heap_);
        ctx_.add_resident_allocations(res_allocs, /*commit_now=*/true);
    }
}

bool Qwen38Model::save_ram_snapshot(const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes,
                                    int pin_priority) {
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    // An identical snapshot already exists: refresh its priority and LRU sequence, with no GPU blit.
    for (auto& s : ram_snapshots_) {
        if (!s.kv_valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    kv_pool_.release_pages(s.page_slots);
                    s.kv_valid = false;
                    continue;
                }
            }
        }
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

    // Choose a slot: an invalidated one first, then a new one up to MAX_RAM_SNAPSHOTS, then evict the least
    // recently used slot of the lowest pin_priority.
    size_t target_idx = ram_snapshots_.size();
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        if (!ram_snapshots_[i].kv_valid) {
            if (target_idx == ram_snapshots_.size() ||
                ram_snapshots_[i].last_used_seq < ram_snapshots_[target_idx].last_used_seq) {
                target_idx = i;
            }
        }
    }
    if (target_idx == ram_snapshots_.size()) {
        if (ram_snapshots_.size() < MAX_RAM_SNAPSHOTS) {
            ram_snapshots_.emplace_back();
            target_idx = ram_snapshots_.size() - 1;
        } else {
            target_idx = 0;
            for (size_t i = 1; i < ram_snapshots_.size(); ++i) {
                const auto& cur = ram_snapshots_[i];
                const auto& best = ram_snapshots_[target_idx];
                if (cur.pin_priority < best.pin_priority ||
                    (cur.pin_priority == best.pin_priority && cur.last_used_seq < best.last_used_seq)) {
                    target_idx = i;
                }
            }
        }
    }

    RamSnapshot& slot = ram_snapshots_[target_idx];
    service_snapshot_pressure_and_volatility();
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

    int best_idx = -1;
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        RamSnapshot& s = ram_snapshots_[i];
        if (!s.kv_valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    kv_pool_.release_pages(s.page_slots);
                    s.kv_valid = false;
                    continue;
                }
            }
        }
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (mtp_loaded_ && s.mtp_pos > kv_cap_) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (s.page_slots.size() < need_pages) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if (image_token_id_ >= 0 && (!target_image_hashes.empty() || !s.image_hashes.empty())) {
            if (target_tokens[static_cast<size_t>(s.position) - 1] == image_token_id_ &&
                target_tokens[static_cast<size_t>(s.position)] == image_token_id_) {
                continue;
            }
            size_t spans = 0;
            for (int k = 0; k < s.position; ++k) {
                if (target_tokens[static_cast<size_t>(k)] == image_token_id_ &&
                    (k == 0 || target_tokens[static_cast<size_t>(k - 1)] != image_token_id_)) {
                    ++spans;
                }
            }
            if (spans != s.image_hashes.size()) {
                continue;
            }
        }
        if (best_idx < 0 ||
            s.position > ram_snapshots_[static_cast<size_t>(best_idx)].position ||
            (s.position == ram_snapshots_[static_cast<size_t>(best_idx)].position &&
             s.last_used_seq > ram_snapshots_[static_cast<size_t>(best_idx)].last_used_seq)) {
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx < 0) return 0;

    RamSnapshot& best = ram_snapshots_[static_cast<size_t>(best_idx)];
    if (best.save_cb != nil) {
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)best.save_cb;
        [scb waitUntilCompleted];
        const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
        best.save_cb = nil;
        if (!ok) {
            kv_pool_.release_pages(best.page_slots);
            best.kv_valid = false;
            return 0;
        }
    }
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

    if (best.gdn_buf != nil && !mi::state_bank::pin_buffer_nonvolatile(best.gdn_buf)) {
        mi::state_bank::discard_and_release_buffer(best.gdn_buf);
        kv_pool_.release_pages(best.page_slots);
        best.kv_valid = false;
        return 0;
    }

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
    if (!seen_tok_mask_.empty()) {
        std::fill(seen_tok_mask_.begin(), seen_tok_mask_.end(), uint8_t(0));
    }
    if (buf_seen_tok_mask_ != nil) {
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    suffix_cache_.begin_turn();
    reset_draft_row_map();
    token_history_.reserve(out_tokens.size() + 256);
    push_history_tokens_batch(out_tokens.data(), out_tokens.size(), /*deduplicate_suffix=*/true);
    turn_boundary_pending_ = true;
    draft_miss_mask_ = 0u;
    draft_vocab_size_ = std::min<uint32_t>(FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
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
            else if (n_gt64 * 10 > n_reg) draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            else if (n_gt32 * 10 > n_reg) draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        }
    }
    if (draft_vocab_size_ == MED_DRAFT_VOCAB) {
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
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(PrefixCacheHeader))) {
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    const size_t page_sz = static_cast<size_t>(::getpagesize());
    const size_t map_len = ((file_size + page_sz - 1) / page_sz) * page_sz;
    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return false;

    struct MmapGuard {
        void* ptr = nullptr;
        size_t len = 0;
        ~MmapGuard() {
            if (ptr && ptr != MAP_FAILED) {
                (void)::madvise(ptr, len, MADV_DONTNEED);
                ::munmap(ptr, len);
            }
        }
    } map_guard{mapped, map_len};

    const uint8_t* base = reinterpret_cast<const uint8_t*>(mapped);
    PrefixCacheHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    bool is_v2 = false;
    bool is_aligned16 = false;
    if (!parse_micache_header(hdr, is_v2, is_aligned16) ||
        hdr.model_hash != compute_model_hash(info_) ||
        hdr.pos < 1u ||
        hdr.pos > static_cast<uint32_t>(max_seq_len_)) {
        return false;
    }
    const bool is_v3 = is_micache_v3(hdr);

    const size_t tok_bytes = static_cast<size_t>(hdr.pos) * sizeof(int);
    if (tok_bytes > file_size - sizeof(PrefixCacheHeader)) {
        return false;
    }
    size_t cursor = sizeof(PrefixCacheHeader) + tok_bytes;

    int loaded_rope_delta = 0;
    size_t img_off = 0;
    size_t img_count = 0;
    MultimodalCacheMeta loaded_meta{};
    if (is_v2) {
        if (sizeof(MultimodalCacheMeta) > file_size - cursor) {
            return false;
        }
        std::memcpy(&loaded_meta, base + cursor, sizeof(loaded_meta));
        cursor += sizeof(loaded_meta);
        if (static_cast<size_t>(loaded_meta.num_images) > (file_size - cursor) / sizeof(uint64_t)) {
            return false;
        }
        img_off = cursor;
        img_count = static_cast<size_t>(loaded_meta.num_images);
        cursor += img_count * sizeof(uint64_t);
        loaded_rope_delta = loaded_meta.rope_delta;
    }

    MicacheV3Ext loaded_v3{};
    if (is_v3) {
        if (sizeof(MicacheV3Ext) > file_size - cursor) {
            return false;
        }
        std::memcpy(&loaded_v3, base + cursor, sizeof(loaded_v3));
        cursor += sizeof(loaded_v3);
    }

    const uint64_t aligned_off = is_aligned16 ? micache_align16(static_cast<uint64_t>(cursor))
                                              : static_cast<uint64_t>(cursor);
    if (aligned_off > file_size) {
        return false;
    }
    const size_t data_off = static_cast<size_t>(aligned_off);
    if (hdr.state_bytes != file_size - data_off) {
        return false;
    }

    // Verify the MICACHE3 integrity hash (header, v3_ext, tokens, meta, imgs, state) before changing any
    // GPU or host model state.
    if (is_v3) {
        if ((loaded_v3.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) {
            std::fprintf(stderr, "[prefix_cache] Missing required MICACHE3 checksum flag in %s\n", path.c_str());
            return false;
        }
        const uint64_t ph = compute_micache_v3_hash(
            hdr, loaded_v3,
            base + sizeof(PrefixCacheHeader), tok_bytes,
            loaded_meta,
            (img_count > 0) ? (base + img_off) : nullptr, img_count * sizeof(uint64_t),
            base + data_off, static_cast<size_t>(hdr.state_bytes));
        if (ph != loaded_v3.payload_hash) {
            std::fprintf(stderr, "[prefix_cache] Checksum mismatch in %s (corrupted/truncated file)\n", path.c_str());
            return false;
        }
    }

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
    if (!seen_tok_mask_.empty()) {
        std::fill(seen_tok_mask_.begin(), seen_tok_mask_.end(), uint8_t(0));
    }
    if (buf_seen_tok_mask_ != nil) {
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    suffix_cache_.begin_turn();
    reset_draft_row_map();
    token_history_.reserve(out_tokens.size() + 256);
    push_history_tokens_batch(out_tokens.data(), out_tokens.size(), /*deduplicate_suffix=*/true);
    turn_boundary_pending_ = true;
    draft_miss_mask_ = 0u;
    // Size the draft vocabulary from the restored tokens, as forward() does for a prompt.
    draft_vocab_size_ = std::min<uint32_t>(FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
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
            else if (n_gt64 * 10 > n_reg) draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            else if (n_gt32 * 10 > n_reg) draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        }
    }
    if (draft_vocab_size_ == MED_DRAFT_VOCAB) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    return true;
}

} // namespace mi
