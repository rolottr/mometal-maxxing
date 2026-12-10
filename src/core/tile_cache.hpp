// Disk-backed MAP_SHARED lane-interleaved Q4 weight cache (Tile288 / Tile576 for Q4_g64, Tile320 for Q4_g32).
// Repacks raw safetensors Q4 weights once into canonical Apple-GPU simdgroup MMA lane order
// with zero extra weight bytes and 16-byte alignment per tile, then mmaps the cache via NoCopy
// MTLBuffers so raw safetensors pages never need to be faulted into RAM during inference.
#pragma once

#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

enum class TileKind : uint32_t {
    TILE288      = 1u, // single Q4_g64 matrix: [N/32][K/64][4] * 288 B
    TILE576      = 2u, // fused (gate, up) pair: [N/32][K/64][4] * 576 B
    TILE320      = 3u, // single Q4_g32 matrix: [N/32][K/64][4] * 320 B (256B nibbles + 64B interleaved sb)
    BF16_ALIGNED = 4u, // raw row-major 2-D BF16 matrix: N * K * 2 B, page-aligned for 16B vector loads
    Q8_HC        = 5u, // affine uint8 g16 320B-superblock HC matrix: [N][K/256] * 320 B (256B uint8 + 64B f16 (scale,bias))
    Q6_HC        = 6u, // affine uint6 g16 256B-superblock HC matrix: [N][K/256] * 256 B (128B lo4 + 64B hi2 + 64B f16 sb)
    Q4_HC        = 7u  // affine uint4 g16 192B-superblock HC matrix: [N][K/256] * 192 B (128B lo4 + 64B f16 (scale,bias))
};

struct TileSpec {
    std::string key;         // lookup key (e.g. "L0.mlp.gu", "L0.mlp.down", "L0.gdn.qkv")
    std::string src_prefix0; // safetensors prefix without ".weight/.scales/.biases"
    std::string src_prefix1; // second safetensors prefix for TILE576 or optional row-concat for Q8_HC; empty otherwise
    uint32_t N = 0;          // out_dim (multiple of 32 for TILE576; padded to 32-row slabs for TILE288; total rows for Q8_HC)
    uint32_t K = 0;          // in_dim  (multiple of 64)
    TileKind kind = TileKind::TILE288;
};

class TileQ4Cache {
public:
    TileQ4Cache() = default;
    ~TileQ4Cache();

    TileQ4Cache(const TileQ4Cache&) = delete;
    TileQ4Cache& operator=(const TileQ4Cache&) = delete;

    // Opens a validated disk cache for (model_dir, specs), building it atomically on first use.
    // Returns false (non-fatal) if disabled via MOMETAL_NO_TILE_CACHE=1, incompatible dtypes/group_size,
    // insufficient disk space, or unwritable cache directory; callers fall back to raw safetensors.
    bool open_or_build(id device, const std::string& model_dir, const std::vector<TileSpec>& specs,
                       bool prefetch_now = true);

    void release();

    bool ready() const noexcept { return ready_; }
    bool has(const std::string& key) const noexcept { return views_.find(key) != views_.end(); }
    TensorView get(const std::string& key) const;
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    const std::string& cache_path() const noexcept { return cache_path_; }
    std::vector<id> mtl_buffers() const;

    // Pure CPU repack helpers exposed for unit testing parity against raw MLX Q4_g64 / Q4_g32 weights.
    static void repack_tile288(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                               uint32_t N, uint32_t K, uint8_t* dst);
    static void repack_tile576(const uint8_t* w0_bytes, const uint8_t* s0_bytes, const uint8_t* b0_bytes,
                               const uint8_t* w1_bytes, const uint8_t* s1_bytes, const uint8_t* b1_bytes,
                               uint32_t N, uint32_t K, uint8_t* dst);
    static void repack_tile320(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                               uint32_t N, uint32_t K, uint8_t* dst);
    static void repack_q8_hc(const uint8_t* w0_bf16, uint32_t N0,
                             const uint8_t* w1_bf16, uint32_t N1,
                             uint32_t K, uint8_t* dst);
    static void repack_q6_hc(const uint8_t* w0_bf16, uint32_t N0,
                             const uint8_t* w1_bf16, uint32_t N1,
                             uint32_t K, uint8_t* dst);
    static void repack_q4_hc(const uint8_t* w0_bf16, uint32_t N0,
                             const uint8_t* w1_bf16, uint32_t N1,
                             uint32_t K, uint8_t* dst);

    static size_t tile_nbytes(uint32_t N, uint32_t K, TileKind kind) noexcept {
        if (kind == TileKind::BF16_ALIGNED) {
            return static_cast<size_t>(N) * static_cast<size_t>(K) * 2ull;
        }
        if (kind == TileKind::Q8_HC) {
            return static_cast<size_t>(N) * (static_cast<size_t>(K) >> 8u) * 320ull;
        }
        if (kind == TileKind::Q6_HC) {
            return static_cast<size_t>(N) * (static_cast<size_t>(K) >> 8u) * 256ull;
        }
        if (kind == TileKind::Q4_HC) {
            return static_cast<size_t>(N) * (static_cast<size_t>(K) >> 8u) * 192ull;
        }
        const size_t n_slabs = (static_cast<size_t>(N) + 31u) / 32u;
        const size_t n_tiles = n_slabs * 4u * (static_cast<size_t>(K) / 64u);
        const size_t tile_sz = (kind == TileKind::TILE576) ? 576ull
                             : ((kind == TileKind::TILE320) ? 320ull : 288ull);
        return n_tiles * tile_sz;
    }

    // Fast lightweight prefix detection (reads index.json or first shard header only; no mmap of weights).
    static std::string detect_key_prefix(const std::string& model_dir, const std::string& suffix,
                                         const std::vector<std::string>& candidates);

private:
    bool ready_ = false;
    std::string cache_path_;
    std::shared_ptr<MmapRegion> region_;
    size_t file_size_ = 0;
    size_t mapped_bytes_ = 0;
    std::vector<MappedSubRange> sub_ranges_;
    std::unordered_map<std::string, TensorView> views_;
};

} // namespace mi
