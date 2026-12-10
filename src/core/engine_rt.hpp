// Process-wide engine runtime knobs and telemetry shared by the CLI, the model and the HTTP server.
//
// Runtime knobs (spec_mode .. max_batch) can change between requests through POST /v1/engine/config; code that reads
// them must load them once per request or round, never mid-kernel. Load-time facts (bpw, moe_bits, ...) are written
// once by the loader and only read afterwards.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

namespace mi {

enum class SpecMode : int { Auto = 0, Tree24, Tree16, Chain8, Copy32, Mtp, M1 };
enum class MetalRunner : int { Mtl4 = 0, Mtl3 };
enum class MoeBatched : int { Grouped = 0, PerSlot };

inline const char* spec_mode_name(SpecMode m) {
    switch (m) {
        case SpecMode::Auto: return "auto";
        case SpecMode::Tree24: return "tree24";
        case SpecMode::Tree16: return "tree16";
        case SpecMode::Chain8: return "chain8";
        case SpecMode::Copy32: return "copy32";
        case SpecMode::Mtp: return "mtp";
        case SpecMode::M1: return "m1";
    }
    return "auto";
}
inline bool parse_spec_mode(const std::string& s, SpecMode& out) {
    static const char* names[] = {"auto", "tree24", "tree16", "chain8", "copy32", "mtp", "m1"};
    for (int i = 0; i < 7; ++i)
        if (s == names[i]) { out = static_cast<SpecMode>(i); return true; }
    return false;
}
inline const char* metal_runner_name(MetalRunner r) { return r == MetalRunner::Mtl3 ? "mtl3" : "mtl4"; }
inline bool parse_metal_runner(const std::string& s, MetalRunner& out) {
    if (s == "mtl4") { out = MetalRunner::Mtl4; return true; }
    if (s == "mtl3") { out = MetalRunner::Mtl3; return true; }
    return false;
}
inline const char* moe_batched_name(MoeBatched b) { return b == MoeBatched::PerSlot ? "per-slot" : "grouped"; }
inline bool parse_moe_batched(const std::string& s, MoeBatched& out) {
    if (s == "grouped") { out = MoeBatched::Grouped; return true; }
    if (s == "per-slot") { out = MoeBatched::PerSlot; return true; }
    return false;
}

struct LastRequestTelemetry {
    double ttft_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double tok_per_round = 0.0;
    double draft_accept_pct = 0.0;
    double verify_ms = 0.0;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    int batch_size = 1;
    bool ane_used = false;
    int64_t finished_unix_ms = 0;
    bool valid = false;
};

struct EngineRuntime {
    static constexpr int kMaxBatch = 4;
    static constexpr int kMaxVerifyTokens = 32;

    std::atomic<int> spec_mode{static_cast<int>(SpecMode::Auto)};
    std::atomic<int> max_verify_tokens{16};
    std::atomic<int> df_chain_blocks{1};
    std::atomic<bool> dyn_horizon{true};
    std::atomic<int> metal_runner{static_cast<int>(MetalRunner::Mtl4)};
    std::atomic<int> moe_batched{static_cast<int>(MoeBatched::Grouped)};
    std::atomic<bool> ane_prefill_enabled{true};
    std::atomic<int> max_batch{1};

    // Which runtime knobs this binary actually honours. A knob whose owner has not wired it reads as unsupported and
    // POST /v1/engine/config answers 409 for it instead of pretending to apply it.
    std::atomic<bool> has_spec_mode{false};
    std::atomic<bool> has_max_verify_tokens{false};
    std::atomic<bool> has_df_chain_blocks{false};
    std::atomic<bool> has_dyn_horizon{false};
    std::atomic<bool> has_metal_runner{false};
    std::atomic<bool> has_moe_batched{false};
    std::atomic<bool> has_max_batch{false};

    // Load-time facts, written by the loader before serving starts.
    std::atomic<bool> ane_loaded{false};
    std::atomic<int> ane_rows{0};
    std::atomic<double> bpw{0.0};
    std::atomic<int> kv_bits{8};
    std::atomic<int> hc_bits{0};      // 16 = BF16, 8/6/4 = Q8_HC/Q6_HC/Q4_HC, 0 = unknown
    std::atomic<int> head_bits{0};    // 8/6/4 = Q8/Q6/Q4 lm_head, 0 = unknown
    std::atomic<int> dflash_bits{0};  // 8/4 = DFlash2 draft precision, 0 = auto/off
    std::atomic<bool> ple_resident{false};
    std::atomic<int> loop_depth{1};
    std::atomic<int64_t> weight_bytes{0};
    std::atomic<int64_t> ane_bytes{0};

    // Per-request flag set by the model when the last prefill ran its projections on the ANE.
    std::atomic<bool> last_prefill_used_ane{false};

    std::string moe_bits() const { std::lock_guard<std::mutex> lk(str_mtx_); return moe_bits_; }
    void set_moe_bits(std::string s) { std::lock_guard<std::mutex> lk(str_mtx_); moe_bits_ = std::move(s); }
    std::string ane_dir() const { std::lock_guard<std::mutex> lk(str_mtx_); return ane_dir_; }
    void set_ane_dir(std::string s) { std::lock_guard<std::mutex> lk(str_mtx_); ane_dir_ = std::move(s); }
    std::string drafter() const { std::lock_guard<std::mutex> lk(str_mtx_); return drafter_; }
    void set_drafter(std::string s) { std::lock_guard<std::mutex> lk(str_mtx_); drafter_ = std::move(s); }

    LastRequestTelemetry last() const { std::lock_guard<std::mutex> lk(tel_mtx_); return last_; }
    void set_last(const LastRequestTelemetry& t) { std::lock_guard<std::mutex> lk(tel_mtx_); last_ = t; }

    bool ane_active() const {
        return ane_loaded.load(std::memory_order_relaxed) && ane_prefill_enabled.load(std::memory_order_relaxed);
    }

private:
    mutable std::mutex str_mtx_;
    std::string moe_bits_ = "4";
    std::string ane_dir_;
    std::string drafter_ = "off";
    mutable std::mutex tel_mtx_;
    LastRequestTelemetry last_;
};

inline EngineRuntime& engine_rt() {
    static EngineRuntime rt;
    return rt;
}

}  // namespace mi
