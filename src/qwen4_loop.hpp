// Qwen4 recurrent-depth loop adapter (Open-Channel pure-recurrence sidecar, e.g. sliderforthewin/Looped-Qwen4-35B-A3B).
// Runs FourStreamWorkspaceEntry at core_start, GroupedCrossPassMixer before mixer_layers, and optional LoopCD-Hidden
// before core_end on the 4-stream HyperConnection residual highway [M, HC, D] (float32).
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
using id = void*;
#endif

namespace q4m {

struct Dims;

struct LoopOptions {
    std::string dir;          // "" / "off" / "none" = disabled; "auto" = discover; else path to bundle or repo root
    int depth = 0;            // 0 = adapter default; 1 = disable looping; 2..num_passes = override pass count
    float cd_omega = std::numeric_limits<float>::quiet_NaN();   // NaN = adapter default; >= 0 overrides loop_cd_omega
    std::string cd_ref;       // "" = adapter default; "first" | "prev"
};

struct LoopConfig {
    std::string bundle_dir;
    int num_passes = 1;           // effective T (1 = disabled)
    int bundle_num_passes = 1;    // num_passes in adapter manifest
    int core_start = 12;
    int core_end = 28;
    uint32_t hc_count = 4;
    uint32_t hidden_size = 2048;
    uint32_t entry_rank = 128;
    uint32_t mixer_rank = 128;
    std::vector<int> mixer_layers;
    std::string mixer_source = "core_exit";
    std::string s_hat_mode = "rms_match";
    bool delta_rms_match = true;
    bool sushi_compat = false;
    float loop_cd_omega = 0.0f;
    std::string loop_cd_ref = "first";
    std::string loop_cd_rms_mode = "per_stream";
    bool loop_cd_rms_match = true;
    float eps = 1e-6f;
};

class LoopAdapter {
public:
    LoopAdapter();
    ~LoopAdapter();

    // Auto-discover a compatible Qwen4 loop adapter bundle (preferring mlx/default_t{depth} if desired_depth > 0).
    static std::string find_loop(const std::string& model_dir, int desired_depth = 0);
    // Resolve a directory (either a bundle containing loop_adapter_mlx.* or a repo root with mlx/default_t{2,3}).
    static std::string resolve_bundle_dir(const std::string& dir, int desired_depth = 0);

    bool init(id dev, const LoopOptions& opt, const Dims& dims, int num_layers, const std::string& model_dir);
    bool active() const;
    const LoopConfig& config() const;
    bool has_mixer(int layer_idx) const;
    std::vector<id> resident_buffers() const;

    // Pass indices are 1-based extra passes: pass_idx in [1, config().num_passes - 1].
    void encode_workspace_entry(id enc, int pass_idx, id anchor, id s_prev, id h_out, uint32_t M) const;
    void encode_mixer(id enc, int pass_idx, int layer_idx, id h_cur, id m_source, uint32_t M) const;
    void encode_loop_cd(id enc, id s_final, id s_ref, id h_out, uint32_t M) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m
