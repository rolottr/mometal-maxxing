#pragma once

// Pure-C++20 runtime configuration, autorelease scope, and model-loading ABI
// (zero ObjC++ / zero Metal headers / zero `typedef void* id` ODR hazards).
#include "ane_builder.hpp"
#include "model.hpp"
#include "sampler.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace mi {

struct LoopAdapterOptions {
    std::string dir;          // "" / "off" / "none" = disabled; "auto" = discover; else path to bundle or repo root
    int depth = 0;            // 0 = adapter default; 1 = disable looping; 2..num_passes = override pass count
    float cd_omega = std::numeric_limits<float>::quiet_NaN(); // NaN = adapter default; >= 0 overrides loop_cd_omega
    std::string cd_ref;       // "" = adapter default; "first" | "prev"
};

struct EditAdapterOptions {
    std::string path;   // "" / "off" / "none" = disabled; else .safetensors path or directory with edit.safetensors
    float scale = std::numeric_limits<float>::quiet_NaN(); // NaN = tensor's own `s`; finite = override `s`
};

struct ModelLoadConfig {
    std::string model_dir;
    std::string mtp_path         = "auto";
    std::string dflash_dir       = "auto";
    std::string ane_dir          = "auto";
    std::string ane_tag          = "auto";
    std::string loop_dir;
    std::string edit_path;
    int         max_seq_len      = 8192;
    bool        max_seq_explicit = false;
    int         kv_bits          = 8;     // 16, 8, or 4
    bool        kv_bits_explicit = false;
    int         sparse_kv_budget = 0;     // Quest sparse KV token budget (0 = disabled)
    int         mtp_depth        = 0;     // 0 = auto per arch
    bool        enable_pld       = true;
    bool        enable_ane_share = true;
    int         ane_share_layers = 0;
    bool        ane_share_explicit = false;
    int         ane_rows         = 256;
    bool        ane_rows_explicit = false;
    bool        ane_conv4d       = true;
    bool        dflash_explicit  = false;
    bool        exact_nvfp4_act  = false;
    bool        enable_vision    = true;
    bool        ple_resident     = false;
    int         hc_bits          = 0;     // Qwen4 HC precision: 0=auto (8 on BF16 HC), 16, 8, 6, or 4
    std::string moe_bits         = "auto";// Qwen4 routed MoE precision: auto|4|4g64|3|2.5
    int         head_bits        = 0;     // Qwen4 lm_head precision: 0=auto (native), 8, 6, or 4
    std::string dflash_bits      = "auto";// Qwen4 DFlash 2 drafter precision: auto|8|4
    float       edit_scale       = std::numeric_limits<float>::quiet_NaN();
    LoopAdapterOptions loop_opt;
    EditAdapterOptions edit_opt;
};

struct GenerationConfig {
    int           max_tokens       = 1024;
    bool          stream           = true;
    std::string   reasoning_effort = "none";
    SamplerConfig sampler;
    std::vector<int> extra_stop_ids;
};

struct GpuDeviceSummary {
    std::string device_name;
    int         gpu_tier = 0;
    int         estimated_gpu_cores = 0;
    double      estimated_bandwidth_gbs = 0.0;
    uint64_t    recommended_max_working_set_size = 0;
};

// Pure-C++20 RAII bridge to an Objective-C autorelease pool (implemented in runtime.mm).
class ScopedAutoreleasePool {
public:
    ScopedAutoreleasePool() noexcept;
    ~ScopedAutoreleasePool() noexcept;
    ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
    ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;
private:
    void* pool_ = nullptr;
};

// Pure-C++20 PIMPL owning the MetalContext and model factory without exposing ObjC++ headers.
class RuntimeContext {
public:
    RuntimeContext();
    ~RuntimeContext();
    RuntimeContext(const RuntimeContext&) = delete;
    RuntimeContext& operator=(const RuntimeContext&) = delete;

    GpuDeviceSummary gpu_summary() const;
    std::unique_ptr<Model> load_model(const ModelLoadConfig& cfg);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Pure-C++20 helper for reading UTF-8 config files from disk.
std::string read_text_file(const std::string& path);

// Discovers Qwen4 CoreML linear projection packs for `mometal build-ane` without exposing qwen4.hpp.
std::vector<AneLinearPack> discover_qwen4_ane_linear_packs(const std::string& model_dir);

} // namespace mi
