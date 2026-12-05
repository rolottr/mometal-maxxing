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

// ---- Linear packs: one CoreML conv1x1 bundle per group of weights that share an input.
// A pack computes y [1, sum(out), 1, rows] = W x for x [1, in, 1, rows], both FP16, with the rows of its weights stacked in
// order. It is written as <out_dir>/<name>_<format>.mlmodelc (input "x", output "y"), targeting iOS18 (macOS 15+).
enum class AnePackKind : uint8_t { Linear = 0, SwigluMlp = 1 };

struct AneLinearPack {
    std::string name;                  // bundle stem, e.g. "L0_in", "L0_out", "L0_sh"
    std::vector<std::string> tensors;  // Linear: stacked output rows; SwigluMlp: {gate, up, down}
    uint32_t in = 0;                   // input features, shared by every tensor of the pack
    uint32_t out = 0;                  // output rows (filled in by the builder)
    uint32_t mid = 0;                  // SwigluMlp intermediate channels (filled in by the builder)
    AnePackKind kind = AnePackKind::Linear;
};

struct AneLinearBuildOptions {
    std::string model_dir;
    std::string out_dir;               // empty -> default_ane_linear_dir()
    std::string format = "f16";        // "f16": the dequantized weights rounded to FP16; "i8": int8 per output row with an
                                       // FP16 scale (half the size; about 1.7% relative weight error on MLX 4-bit weights)
    int rows = 256;                    // rows per ANE dispatch, a multiple of 16 in 64..512
    int workers = 0;                   // 0 = auto
    std::vector<AneLinearPack> packs;
};

// True for the formats build_ane_linear_packs writes: f16, i8.
bool is_ane_linear_format(const std::string& format);

// Builds the packs from MLX 4-bit (or unquantized) safetensors. Bundles whose build metadata matches are kept.
// res.total_layers counts packs.
AneBuildResult build_ane_linear_packs(const AneLinearBuildOptions& opts);

// The prefill projection packs of a Qwen4 (qwen4_moe) model per decoder layer i: "L<i>_in" (GDN in_proj_qkv+z or
// attention q+k+v[+index_qk_proj]) and "L<i>_sh" (fused SwiGLU shared_expert). Empty for other models.
std::vector<AneLinearPack> qwen4_ane_linear_packs(const std::string& model_dir);

// Bytes of the weights in qwen4_ane_linear_packs(model_dir) at `format` (0 when they cannot be read).
uint64_t qwen4_ane_linear_pack_bytes(const std::string& model_dir, const std::string& format);

// Bytes of the tensors Qwen4Model wires into GPU memory (excluding CPU-mmap PLE n-gram tables, embed_tokens,
// vision_tower, and mtp). Reads only safetensors headers (0 when unreadable).
uint64_t qwen4_wired_weight_bytes(const std::string& model_dir);

// ~/.cache/mometal/ane/<basename>-lin-<format>-r<rows>
std::string default_ane_linear_dir(const std::string& model_dir, const std::string& format, int rows);

// True when `dir` holds every pack of `opts` (out filled in), built from opts.model_dir with the same format and rows, and
// every bundle passes ane_linear_bundle_check.
bool verify_ane_linear_packs(const AneLinearBuildOptions& opts, const std::string& dir, std::string* out_reason = nullptr);

// Integrity of one linear-pack bundle (<name>_<format>.mlmodelc): build_ane_linear_packs writes mometal.sum into it, a
// 64-bit hash of every byte of model.mil, coremldata.bin and weights/weight.bin. ane_linear_bundle_check recomputes it,
// so a truncated or edited model.mil (which can crash CoreML's loader), changed weights, or a bundle without the file
// or with a sum from before full-weight hashing is rejected before CoreML opens it.
bool ane_linear_bundle_check(const std::string& mlc, std::string* out_reason = nullptr);

} // namespace mi
