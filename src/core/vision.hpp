#pragma once

#include "metal_ctx.hpp"
#include "model.hpp"
#include "safetensors.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

// Qwen 3.5 / 3.8 vision tower: a BF16 ViT (27 layers by default) with 2D RoPE and a PatchMerger.
// Images are decoded with ImageIO and CoreGraphics; the tower runs in the kernels of vision.metal.
// init_lazy / create_lazy defer the weight mapping and the shader compile until the first image is encoded.
class QwenVisionTower {
public:
    // Eager constructor: takes the weights from a SafetensorsStore that is already mapped.
    QwenVisionTower(MetalContext& ctx, const SafetensorsStore& store, const std::string& model_dir);

    // Lazy constructor: init_lazy(model_dir) detects vision weights from JSON alone, with no mmap or shader compile.
    explicit QwenVisionTower(MetalContext& ctx);
    bool init_lazy(const std::string& model_dir);
    static std::unique_ptr<QwenVisionTower> create_lazy(MetalContext& ctx, const std::string& model_dir);

    ~QwenVisionTower();

    QwenVisionTower(const QwenVisionTower&) = delete;
    QwenVisionTower& operator=(const QwenVisionTower&) = delete;

    bool ready() const { return ready_; }
    bool loaded() const { return loaded_.load(std::memory_order_acquire); }
    int out_hidden_size() const { return out_hidden_size_; }
    int spatial_merge_size() const { return spatial_merge_size_; }

    // Decode and encode an image from one of:
    //   - "data:image/...;base64,..."
    //   - "file:///path/to/img.png" or "/path/to/img.png" (requires MI_ALLOW_LOCAL_IMAGE_PATHS=1)
    //   - raw image bytes via encode_bytes()
    // Results are cached in an in-memory LRU cache keyed by the SHA-256 and the length of the raw bytes.
    EncodedImage encode_url(const std::string& url);
    EncodedImage encode_bytes(const uint8_t* data, size_t len);

    // Visual token count from the image dimensions. Does not load the weights or dispatch to the GPU.
    int count_image_tokens_url(const std::string& url) const;
    int count_image_tokens_bytes(const uint8_t* data, size_t len) const;

    // Decodes a data: URI or reads a confined local file URL using openat(..., O_DIRECTORY | O_NOFOLLOW).
    static std::vector<uint8_t> load_url_bytes(const std::string& url);

private:
    struct BlockWeights {
        TensorView norm1_w, norm1_b;
        TensorView norm2_w, norm2_b;
        TensorView qkv_w, qkv_b;
        TensorView proj_w, proj_b;
        TensorView fc1_w, fc1_b;
        TensorView fc2_w, fc2_b;
    };

    MetalContext& ctx_;
    bool ready_ = false;
    std::atomic<bool> loaded_{false};
    std::string model_dir_;
    std::string pfx_;
    std::unique_ptr<SafetensorsStore> own_store_;
    std::mutex load_mtx_;
    std::mutex run_mtx_;

    int depth_ = 27;
    int hidden_size_ = 1152;
    int intermediate_size_ = 4304;
    int num_heads_ = 16;
    int head_dim_ = 72;
    int out_hidden_size_ = 5120;
    int patch_size_ = 16;
    int temporal_patch_size_ = 2;
    int spatial_merge_size_ = 2;
    int in_channels_ = 3;
    int num_pos_embed_ = 2304;
    int num_grid_per_side_ = 48;
    float eps_ = 1e-6f;
    bool patch_w_channel_first_ = false;

    TensorView patch_w_, patch_b_;
    TensorView pos_embed_w_;
    std::vector<BlockWeights> blocks_;
    TensorView merger_norm_w_, merger_norm_b_;
    TensorView merger_fc1_w_, merger_fc1_b_;
    TensorView merger_fc2_w_, merger_fc2_b_;

    id pso_gemm_ = nil;
    id pso_gemm_gelu_tanh_ = nil;
    id pso_gemm_gelu_exact_ = nil;
    id pso_pos_add_norm_f16_ = nil;
    id pso_norm_f16_ = nil;
    id pso_qkv_rope_ = nil;
    id pso_flash_attn_ = nil;

    // u8 -> BF16 table, and GPU scratch buffers that grow on demand and are kept between images.
    uint16_t lut_u8_to_f16_[256] = {};
    int scratch_cap_n_ = 0;
    id b_patches_ = nil;
    id b_pidx_ = nil;
    id b_pwt_ = nil;
    id b_freqs_ = nil;
    id b_hid_ = nil;
    id b_norm_ = nil;
    id b_qkv_ = nil;
    id b_q_ = nil;
    id b_k_ = nil;
    id b_v_ = nil;
    id b_aout_ = nil;
    id b_out_ = nil;

    void parse_vision_config(const std::string& model_dir);
    void validate_vision_config() const;
    void clear_weight_views();
    void init_pipelines_and_weights(const SafetensorsStore& store, const std::string& pfx);
    void ensure_loaded();
    void ensure_scratch(int N);

    // In-memory LRU cache of encoded images, up to MAX_CACHED_IMAGES. The key is the SHA-256 and the byte length
    // of the raw image. A hit skips the ViT and shares the embedding buffer through a shared_ptr.
    struct VisionCacheKey {
        std::array<uint8_t, 32> sha256{};
        size_t byte_len = 0;
        bool operator==(const VisionCacheKey& o) const noexcept {
            return byte_len == o.byte_len && sha256 == o.sha256;
        }
    };
    struct VisionCacheKeyHash {
        size_t operator()(const VisionCacheKey& k) const noexcept {
            uint64_t h = 0;
            std::memcpy(&h, k.sha256.data(), sizeof(h));
            h ^= static_cast<uint64_t>(k.byte_len) * 0x9E3779B97F4A7C15ull;
            return static_cast<size_t>(h);
        }
    };
    static constexpr size_t MAX_CACHED_IMAGES = 16;
    std::list<VisionCacheKey> lru_order_;
    std::unordered_map<VisionCacheKey, std::pair<std::shared_ptr<const EncodedImage>, std::list<VisionCacheKey>::iterator>, VisionCacheKeyHash> cache_;

    EncodedImage run_vit(const std::vector<uint16_t>& patches_f16, int grid_h, int grid_w, uint64_t hash);
};

} // namespace mi
