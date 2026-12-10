// Disk-backed MAP_SHARED routed MoE quantization cache (Q4_g64, Q3_g64 planar, Q2.5 mixed Q3/Q2_g64).
// Re-quantizes ONLY routed MoE experts (switch_mlp.{gate_proj,up_proj,down_proj}) using OLS min-MSE fitting
// while leaving shared experts, GDN, QSA, HC, and lm_head untouched at their native high precision.
#pragma once

#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

enum class MoeQuantMode : uint32_t {
    NONE   = 0u,
    Q4_G64 = 1u, // 4-bit affine g64 OLS min-MSE (4.50 bpw, -10% vs Q4_g32)
    Q3_G64 = 2u, // 3-bit planar 2+1-bit affine g64 OLS min-MSE (3.50 bpw, -30% vs Q4_g32)
    Q25_MIX = 3u // Importance-weighted per-expert mixed Q3_g64 + Q2_g64 (~2.77 bpw, -45% vs Q4_g32)
};

struct MoeLayerSpec {
    uint32_t layer_idx = 0;
    std::string router_prefix; // e.g. "language_model.model.layers.0.mlp.gate"
    std::string gate_prefix;   // e.g. "language_model.model.layers.0.mlp.switch_mlp.gate_proj"
    std::string up_prefix;
    std::string down_prefix;
    uint32_t E = 256;
    uint32_t D = 2048;
    uint32_t I = 512;
};

struct MoeCachedMatrix {
    TensorView w;
    TensorView s;
    TensorView b;
    TensorView expert_meta; // valid iff bits == 25
    uint32_t experts = 0;
    uint32_t out = 0;
    uint32_t in = 0;
    uint32_t group_size = 64;
    uint32_t bits = 4; // 4, 3, or 25
};

class MoeQuantCache {
public:
    MoeQuantCache() = default;
    ~MoeQuantCache();

    MoeQuantCache(const MoeQuantCache&) = delete;
    MoeQuantCache& operator=(const MoeQuantCache&) = delete;

    // Opens or atomically builds the disk cache for (model_dir, mode, layers).
    // Returns false if disk space is insufficient, source tensors are incompatible, or cache dir is unwritable.
    bool open_or_build(id device, const std::string& model_dir, MoeQuantMode mode,
                       const std::vector<MoeLayerSpec>& layers, bool prefetch_now = true);

    void release();

    bool ready() const noexcept { return ready_; }
    MoeQuantMode mode() const noexcept { return mode_; }
    bool has(const std::string& key) const noexcept { return matrices_.find(key) != matrices_.end(); }
    const MoeCachedMatrix& get(const std::string& key) const;
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    double avg_bpw() const noexcept { return avg_bpw_; }
    const std::string& cache_path() const noexcept { return cache_path_; }
    std::vector<id> mtl_buffers() const;

    // Bit-exact pack/unpack primitives (also exposed for unit tests and auditor verification).
    // Q3 planar 2+1-bit half2-paired layout (3 uint32_t = 12 bytes per 32 weights):
    //   out[0]: low 2 bits of weights 0..15  (0..7 in bits 0..15, 8..15 in bits 16..31)
    //   out[1]: low 2 bits of weights 16..31 (16..23 in bits 0..15, 24..31 in bits 16..31)
    //   out[2]: bit 2 of weights 0..31:
    //           0..7 -> bits 0..7, 16..23 -> bits 8..15, 8..15 -> bits 16..23, 24..31 -> bits 24..31
    static void pack_q3_block32(const uint8_t q[32], uint32_t out[3]) noexcept;
    static void unpack_q3_block32(const uint32_t in[3], uint8_t q[32]) noexcept;
    // Q2 layout (2 uint32_t = 8 bytes per 32 weights): identical to out[0..1] of Q3.
    static void pack_q2_block32(const uint8_t q[32], uint32_t out[2]) noexcept;
    static void unpack_q2_block32(const uint32_t in[2], uint8_t q[32]) noexcept;
    // Standard MLX Q4 layout (4 uint32_t = 16 bytes per 32 weights).
    static void pack_q4_block32(const uint8_t q[32], uint32_t out[4]) noexcept;

    // OLS min-MSE affine quantization of a single group of 64 FP32 weights into BF16 (scale, bias) + uint8 q[64].
    static void quantize_g64_ols(const float vals[64], uint32_t bits, uint8_t q_out[64],
                                 uint16_t& sc_bf16, uint16_t& bi_bf16) noexcept;

    // CPU reference quantizer for one [out, in] FP32 expert matrix into Q4_g64, Q3_g64, or Q2_g64.
    static void quantize_matrix_g64(const float* src_f32, uint32_t out, uint32_t in, uint32_t bits,
                                    uint8_t* w_dst, uint16_t* s_bf16_dst, uint16_t* b_bf16_dst) noexcept;

private:
    bool ready_ = false;
    MoeQuantMode mode_ = MoeQuantMode::NONE;
    std::string cache_path_;
    std::shared_ptr<MmapRegion> region_;
    size_t file_size_ = 0;
    size_t mapped_bytes_ = 0;
    double avg_bpw_ = 0.0;
    std::vector<MappedSubRange> sub_ranges_;
    std::unordered_map<std::string, MoeCachedMatrix> matrices_;
};

} // namespace mi
