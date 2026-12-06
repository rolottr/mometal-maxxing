#pragma once

#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mi {

struct AneShareLayer {
    bool ready = false;
    id hwx_buf = nil;          // No-copy MTLBuffer over the mmapped model.hwx; its deallocator unmaps the file
    void* mmap_ptr = nullptr;  // Not owned: unmapped by the hwx_buf deallocator
    size_t mapped_size = 0;
    id buf_scales_offs = nil;  // float2[2*INTER + 2*n_subblocks*HID] = {scale, 1032.0f + offset} (0.0f for nf4)
    id buf_folded_norm = nil;  // bf16[HID] = post_attn_norm * inv1, set by the caller (nil if inv1 == 1.0)
    id buf_lut16 = nil;        // half[16 * 16] (512 B): the 16-entry FP16 LUT of each linear li=0..15; nil for hf4
    bool is_lut4 = false;      // true for uniform lut4 and for nf4
    bool is_nonuniform_lut = false; // true when LUT != [0..7, -8..-1] (e.g. NF4)
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t sub_size = 0;
    uint32_t dk_size = 0;
    uint32_t n_subblocks = 4u;
    uint32_t group_rows = 8u;     // Rows per group: 8 on M4 for packs of 96+ rows; 32 is detected, with no GPU kernels
    uint32_t lin_base_w[16] = {};
    uint32_t lin_chunk_w[16] = {};
    uint32_t lin_hdr_w[16] = {}; // group header words per linear: 6, 4 or 0 for G=8; 24, 16 or 0 for G=32
};

// Finds each layer's compiled 4-bit weights (hf4, lut4 or nf4) in the ANE's model.hwx and maps the file read-only
// into a no-copy Metal buffer, so the GPU kernels read the same pages as the ANE. Search order: the .hwx_manifest
// cache, this process's ANE cache directories, every ModelAssetsCache owner directory. Each linear is checked
// against weights/weight.bin by chunk size and 32-byte samples. G=32 is matched too; callers check group_rows().
class AneShareManager {
public:
    AneShareManager(MetalContext& ctx, const std::string& ane_models_dir,
                    const std::string& tag, int num_layers,
                    uint32_t hidden_size = 5120u, uint32_t intermediate_size = 17408u,
                    bool manifest_only = false);
    ~AneShareManager();

    AneShareManager(const AneShareManager&) = delete;
    AneShareManager& operator=(const AneShareManager&) = delete;

    bool has_layer(int L) const {
        return L >= 0 && L < static_cast<int>(layers_.size()) && layers_[L].ready;
    }
    const AneShareLayer& layer(int L) const { return layers_[L]; }
    AneShareLayer& layer_mut(int L) { return layers_[L]; }

    int shared_count() const { return shared_count_; }
    double load_time_ms() const { return load_time_ms_; }
    const std::string& format_name() const { return format_name_; }
    bool is_lut4() const { return is_lut4_; }
    bool is_nonuniform_lut() const { return is_nonuniform_lut_; }
    uint32_t group_rows() const { return group_rows_; }

private:
    std::vector<AneShareLayer> layers_;
    int shared_count_ = 0;
    double load_time_ms_ = 0.0;
    std::string format_name_;
    bool is_lut4_ = false;
    bool is_nonuniform_lut_ = false;
    uint32_t group_rows_ = 8u;
};

} // namespace mi
