#pragma once

#include <string>
#include <vector>

namespace mi {

struct AneBuildOptions {
    std::string model_dir;
    std::string out_dir;            // empty -> default_ane_cache_dir()
    std::string format = "auto";    // "auto" (nf4 on M1-M3, hf4 otherwise), "hf4", "lut4", or "nf4"
    std::string tag = "auto";       // "auto" -> the resolved format ("hf4", "lut4", or "nf4")
    std::string layers_spec = "all";// "all" or e.g. "0-63" or "0,1,2"
    float alpha = 0.85f;            // SmoothQuant alpha; the scale exponent is -(1 - alpha)
    float max_sq_scale = 1.4f;      // SmoothQuant scales are clamped to [1/max_sq_scale, max_sq_scale]
    bool mse_clip = true;           // Per-row scale search by squared error; for nf4, also fits the LUT per linear
    int rows = 256;                 // Rows per ANE dispatch: a multiple of 16 in 96..512
    bool conv4d = true;             // 4D [1, C, 1, S] conv1x1 layout instead of 2D [S, C] linear
    int workers = 0;                // 0 = auto: min(12, max(4, hardware_concurrency)), 4 at most for large layers
};

struct AneBuildResult {
    bool ok = false;
    std::string out_dir;
    std::string format;
    std::string tag;
    int built_layers = 0;
    int cached_layers = 0;
    int total_layers = 0;
    double elapsed_sec = 0.0;
    std::string error;
};

// Builds the 4-bit CoreML MLP pack for the ANE. Reads MLX 4-bit or unquantized safetensors through mmap,
// applies clamped SmoothQuant and per-row MSE clipping (hf4, lut4 or nf4), and writes one .mlmodelc bundle
// and one pieces_inv1_<tag>_L<L>.npy per layer, targeting iOS18 (macOS 15+).
AneBuildResult build_ane_mlps_native(const AneBuildOptions& opts);

// Default cache directory for packs built automatically: ~/.cache/mometal/ane/<basename>-<fmt>[-r<rows>[-c4d]].
std::string default_ane_cache_dir(const std::string& model_dir, const std::string& fmt, int rows = 256, bool conv4d = false);

// Resolves "auto" to "nf4" on M1 to M3 (h13 to h15) and to "hf4" otherwise. "hf4", "lut4" and "nf4" pass through.
std::string resolve_ane_build_format(const std::string& format);

// Checks that the pack in `pack_dir` was built from `model_dir` (config and safetensors fingerprint, recorded
// in `.ane_build_meta_<tag>`) and that every layer bundle is present.
// With `require_meta` (cache directories the builder manages), a missing meta file is rejected.
// Without it (a directory the user supplies), a missing meta file is accepted if all layers are present.
// A meta file that is present but does not match is rejected in both cases.
bool verify_ane_pack_matches_model(const std::string& model_dir,
                                   const std::string& pack_dir,
                                   const std::string& tag,
                                   bool require_meta = true,
                                   int expected_rows = 0,
                                   int expected_conv4d = -1,
                                   std::string* out_reason = nullptr);

} // namespace mi
