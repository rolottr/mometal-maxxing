#pragma once

// Pure-C++20 runtime configuration and model-loading ABI (zero ObjC++ / zero `typedef void* id` ODR hazards).
#include "model.hpp"
#include "sampler.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mi {

struct ModelLoadConfig {
    std::string model_dir;
    std::string mtp_path;
    std::string dflash_dir;
    std::string ane_dir;
    std::string loop_dir;
    std::string edit_path;
    int         max_seq_len      = 8192;
    int         kv_bits          = 8;     // 16, 8, or 4
    int         sparse_kv_budget = 0;     // Quest sparse KV token budget (0 = disabled)
    int         mtp_depth        = 0;     // 0 = auto
    bool        enable_pld       = true;
    bool        enable_ane_share = true;
    bool        enable_vision    = true;
    float       edit_scale       = 1.0f;
};

struct GenerationConfig {
    int           max_tokens       = 1024;
    bool          stream           = true;
    std::string   reasoning_effort = "none";
    SamplerConfig sampler;
    std::vector<int> extra_stop_ids;
};

} // namespace mi
