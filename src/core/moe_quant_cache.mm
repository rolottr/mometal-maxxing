#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include "moe_quant_cache.hpp"
#include "json.hpp"
#include "memory_governor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <numeric>
#include <set>
#include <stdexcept>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

constexpr char     kMoeCacheMagic[16] = {'M','O','M','E','T','A','L','_','M','O','E','Q','V','2','0','0'};
constexpr uint64_t kMoeCacheVersion   = 2ull;
constexpr uint64_t kMaxHeaderBytes    = 100ull * 1024ull * 1024ull;

struct alignas(8) MoeCacheHeader {
    char     magic[16];
    uint64_t version;
    uint64_t fp_lo;
    uint64_t fp_hi;
    uint32_t num_entries;
    uint32_t data_start_off;
    uint64_t total_file_bytes;
    uint32_t mode;
    uint32_t reserved;
};
static_assert(sizeof(MoeCacheHeader) == 64, "MoeCacheHeader must be 64 bytes");

struct alignas(8) MoeEntryRecord {
    uint64_t w_offset;
    uint64_t w_nbytes;
    uint64_t s_offset;
    uint64_t s_nbytes;
    uint64_t b_offset;
    uint64_t b_nbytes;
    uint64_t meta_offset;
    uint64_t meta_nbytes;
    uint32_t E;
    uint32_t out;
    uint32_t in;
    uint32_t group_size;
    uint32_t bits;
    uint32_t reserved;
};
static_assert(sizeof(MoeEntryRecord) == 88, "MoeEntryRecord must be 88 bytes");

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) { if (fd >= 0) close(fd); fd = f; }
};

struct RawShardMap {
    void*  ptr = nullptr;
    size_t size = 0;
    ~RawShardMap() {
        if (ptr && ptr != MAP_FAILED && size > 0) {
            madvise(ptr, size, MADV_DONTNEED);
            munmap(ptr, size);
        }
    }
    RawShardMap() = default;
    RawShardMap(RawShardMap&& o) noexcept : ptr(o.ptr), size(o.size) { o.ptr = nullptr; o.size = 0; }
    RawShardMap& operator=(RawShardMap&& o) noexcept {
        if (this != &o) {
            if (ptr && ptr != MAP_FAILED && size > 0) { madvise(ptr, size, MADV_DONTNEED); munmap(ptr, size); }
            ptr = o.ptr; size = o.size; o.ptr = nullptr; o.size = 0;
        }
        return *this;
    }
    RawShardMap(const RawShardMap&) = delete;
    RawShardMap& operator=(const RawShardMap&) = delete;
};

struct RawTensorLoc {
    size_t shard_idx = 0;
    size_t byte_offset = 0;
    size_t nbytes = 0;
    DType  dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
};

struct ShardFingerprint {
    std::string path;
    std::string basename;
    uint64_t size = 0;
    int64_t  mtime_sec = 0;
};

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

std::string resolve_cache_dir() {
    if (const char* env = std::getenv("MOMETAL_TILE_CACHE_DIR"); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
    const char* home = std::getenv("HOME");
    if (home == nullptr || home[0] == '\0') return "";
    return std::string(home) + "/.cache/mometal";
}

std::vector<std::string> list_model_shards(const std::string& model_dir) {
    std::vector<std::string> files;
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    if (fs::exists(index_path)) {
        Json idx = parse_json(read_file_to_string(index_path));
        if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
            std::set<std::string> uniq;
            for (const auto& [k, v] : idx["weight_map"].as_object()) {
                const std::string rel = v.as_string();
                if (rel.empty() || rel.front() == '/' || rel.find("..") != std::string::npos) continue;
                uniq.insert(rel);
            }
            for (const auto& rel : uniq) {
                std::string full = model_dir + "/" + rel;
                if (fs::exists(full)) files.push_back(full);
            }
        }
    }
    if (files.empty()) {
        for (const auto& entry : fs::directory_iterator(model_dir)) {
            if (!entry.is_regular_file()) continue;
            const std::string name = entry.path().filename().string();
            if (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0 &&
                name.find("mtp") == std::string::npos) {
                files.push_back(entry.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    }
    return files;
}

bool pwrite_all(int fd, const uint8_t* data, size_t nbytes, off_t off) {
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - done, 64ull * 1024ull * 1024ull);
        ssize_t w = pwrite(fd, data + done, chunk, off + static_cast<off_t>(done));
        if (w <= 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

id<MTLBuffer> make_nocopy_buf(id<MTLDevice> device, std::shared_ptr<MmapRegion> region, size_t offset, size_t length) {
    if (!region || !region->ptr || region->ptr == MAP_FAILED || length == 0 ||
        offset > region->size || length > region->size - offset) {
        return nil;
    }
    void* buf_ptr = reinterpret_cast<uint8_t*>(region->ptr) + offset;
    __block std::shared_ptr<MmapRegion> owner = std::move(region);
    return [device newBufferWithBytesNoCopy:buf_ptr
                                     length:length
                                    options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                deallocator:^(void*, NSUInteger) {
                                    owner.reset();
                                }];
}

const char* mode_tag(MoeQuantMode mode) noexcept {
    switch (mode) {
        case MoeQuantMode::Q4_G64:  return "q4g64";
        case MoeQuantMode::Q3_G64:  return "q3g64";
        case MoeQuantMode::Q25_MIX: return "q25mix";
        default:                    return "none";
    }
}

void compute_fingerprint(const std::vector<ShardFingerprint>& shards,
                         MoeQuantMode mode,
                         const std::vector<MoeLayerSpec>& layers,
                         uint64_t& fp_lo, uint64_t& fp_hi, std::string& hex16) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto feed = [&](const void* p, size_t n) {
        if (n > 0) CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(n));
    };
    auto feed_str = [&](const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        feed(&len, sizeof(len));
        feed(s.data(), s.size());
    };
    feed(kMoeCacheMagic, 16);
    feed(&kMoeCacheVersion, sizeof(kMoeCacheVersion));
    const uint32_t m_u32 = static_cast<uint32_t>(mode);
    feed(&m_u32, sizeof(m_u32));
    const uint32_t n_sh = static_cast<uint32_t>(shards.size());
    feed(&n_sh, sizeof(n_sh));
    for (const auto& s : shards) {
        feed_str(s.basename);
        feed(&s.size, sizeof(s.size));
        feed(&s.mtime_sec, sizeof(s.mtime_sec));
    }
    const uint32_t n_ly = static_cast<uint32_t>(layers.size());
    feed(&n_ly, sizeof(n_ly));
    for (const auto& L : layers) {
        feed(&L.layer_idx, sizeof(L.layer_idx));
        feed_str(L.gate_prefix);
        feed_str(L.up_prefix);
        feed_str(L.down_prefix);
        feed(&L.E, sizeof(L.E));
        feed(&L.D, sizeof(L.D));
        feed(&L.I, sizeof(L.I));
    }
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    std::memcpy(&fp_lo, digest + 0, 8);
    std::memcpy(&fp_hi, digest + 8, 8);
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%02x%02x%02x%02x%02x%02x%02x%02x",
                  digest[0], digest[1], digest[2], digest[3],
                  digest[4], digest[5], digest[6], digest[7]);
    hex16.assign(buf, 16);
}

// Dequantizes a single expert [out, in] from raw MLX Q4 (g32 or g64) into dst_f32 [out * in].
void dequant_expert_q4(const uint8_t* w_base, const uint8_t* s_base, const uint8_t* b_base,
                       uint32_t e, uint32_t out, uint32_t in, uint32_t src_gs, float* dst_f32) noexcept {
    const uint32_t w_words = in >> 3u;
    const uint32_t n_groups = in / src_gs;
    const uint32_t words_per_g = src_gs >> 3u;
    const uint8_t* ew = w_base + static_cast<size_t>(e) * out * w_words * 4ull;
    const uint8_t* es = s_base + static_cast<size_t>(e) * out * n_groups * 2ull;
    const uint8_t* eb = b_base + static_cast<size_t>(e) * out * n_groups * 2ull;

    for (uint32_t r = 0u; r < out; ++r) {
        const uint8_t* wr = ew + static_cast<size_t>(r) * w_words * 4ull;
        const uint8_t* sr = es + static_cast<size_t>(r) * n_groups * 2ull;
        const uint8_t* br = eb + static_cast<size_t>(r) * n_groups * 2ull;
        float* dr = dst_f32 + static_cast<size_t>(r) * in;
        for (uint32_t g = 0u; g < n_groups; ++g) {
            uint16_t s_bf = 0, b_bf = 0;
            std::memcpy(&s_bf, sr + g * 2u, 2u);
            std::memcpy(&b_bf, br + g * 2u, 2u);
            const float sc = bf16_to_f32(s_bf);
            const float bi = bf16_to_f32(b_bf);
            float* dg = dr + g * src_gs;
            for (uint32_t wi = 0u; wi < words_per_g; ++wi) {
                uint32_t word = 0u;
                std::memcpy(&word, wr + (g * words_per_g + wi) * 4u, 4u);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t q = (word >> (4u * k)) & 0xFu;
                    dg[wi * 8u + k] = static_cast<float>(q) * sc + bi;
                }
            }
        }
    }
}

void compute_router_norms(const RawTensorLoc* rw, const RawTensorLoc* rs, const RawTensorLoc* rb,
                          const std::vector<RawShardMap>& maps, uint32_t E, uint32_t D,
                          std::vector<float>& out_norms) {
    out_norms.assign(E, 1.0f);
    if (!rw) return;
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(maps[rw->shard_idx].ptr) + rw->byte_offset;
    if (rw->dtype == DType::BF16 && rw->shape.size() == 2 && rw->shape[0] == E && rw->shape[1] == D) {
        for (uint32_t e = 0u; e < E; ++e) {
            double ss = 0.0;
            const uint8_t* rp = wp + static_cast<size_t>(e) * D * 2ull;
            for (uint32_t k = 0u; k < D; ++k) {
                uint16_t bf = 0;
                std::memcpy(&bf, rp + k * 2u, 2u);
                const float v = bf16_to_f32(bf);
                ss += double(v) * double(v);
            }
            out_norms[e] = static_cast<float>(std::sqrt(ss / double(D) + 1e-12));
        }
    } else if (rw->dtype == DType::U32 && rs && rb && rw->shape.size() == 2 && rw->shape[0] == E) {
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(maps[rs->shard_idx].ptr) + rs->byte_offset;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(maps[rb->shard_idx].ptr) + rb->byte_offset;
        const uint32_t w_words = static_cast<uint32_t>(rw->shape[1]);
        const uint32_t groups = static_cast<uint32_t>(rs->shape[1]);
        if (groups == 0u || (D % groups) != 0u || (w_words * 32u) % D != 0u) return;
        const uint32_t bits = (w_words * 32u) / D;
        const uint32_t gs = D / groups;
        if ((bits != 4u && bits != 8u) || (gs % (32u / bits)) != 0u) return;
        const uint32_t per_word = 32u / bits;
        const uint32_t wpg = gs / per_word;
        const uint32_t mask = (1u << bits) - 1u;
        for (uint32_t e = 0u; e < E; ++e) {
            double ss = 0.0;
            const uint8_t* wr = wp + static_cast<size_t>(e) * w_words * 4ull;
            const uint8_t* sr = sp + static_cast<size_t>(e) * groups * 2ull;
            const uint8_t* br = bp + static_cast<size_t>(e) * groups * 2ull;
            for (uint32_t g = 0u; g < groups; ++g) {
                uint16_t sbf = 0, bbf = 0;
                std::memcpy(&sbf, sr + g * 2u, 2u);
                std::memcpy(&bbf, br + g * 2u, 2u);
                const float sc = bf16_to_f32(sbf), bi = bf16_to_f32(bbf);
                for (uint32_t wi = 0u; wi < wpg; ++wi) {
                    uint32_t wd = 0u;
                    std::memcpy(&wd, wr + (g * wpg + wi) * 4u, 4u);
                    for (uint32_t k = 0u; k < per_word; ++k) {
                        const float v = static_cast<float>((wd >> (k * bits)) & mask) * sc + bi;
                        ss += double(v) * double(v);
                    }
                }
            }
            out_norms[e] = static_cast<float>(std::sqrt(ss / double(D) + 1e-12));
        }
    }
}

void assign_q25_expert_bits(uint32_t layer_idx, uint32_t n_layers, uint32_t E, bool is_down,
                            const std::vector<float>& imp, std::vector<uint8_t>& bits_out) {
    const bool is_edge = (layer_idx < 2u) || (layer_idx + 2u >= n_layers);
    uint32_t n_q3 = 0u;
    if (is_down) {
        n_q3 = is_edge ? ((E * 3u) / 4u) : (E / 2u);
    } else {
        n_q3 = is_edge ? (E / 4u) : (E / 8u);
    }
    std::vector<uint32_t> order(E);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return imp[a] > imp[b];
    });
    bits_out.assign(E, 2u);
    for (uint32_t i = 0u; i < std::min(n_q3, E); ++i) {
        bits_out[order[i]] = 3u;
    }
}

} // namespace

MoeQuantCache::~MoeQuantCache() {
    release();
}

void MoeQuantCache::release() {
    @autoreleasepool {
        ready_ = false;
        mode_ = MoeQuantMode::NONE;
        matrices_.clear();
        for (auto& sr : sub_ranges_) sr.mtl_buffer = nil;
        sub_ranges_.clear();
        region_.reset();
        file_size_ = 0;
        mapped_bytes_ = 0;
        avg_bpw_ = 0.0;
        cache_path_.clear();
    }
}

void MoeQuantCache::pack_q3_block32(const uint8_t q[32], uint32_t out[3]) noexcept {
    // Contiguous 3-bit half2-paired layout (3 uint32_t = 12B per 32 weights, zero bitplane merge for 30/32 weights):
    //   w0: pairs (q0,q1)..(q8,q9)   at shifts (0,16),(3,19),(6,22),(9,25),(12,28) + b15=q30[0], b31=q31[0]
    //   w1: pairs (q10,q11)..(q18,q19) at same shifts                              + b15=q30[1], b31=q31[1]
    //   w2: pairs (q20,q21)..(q28,q29) at same shifts                              + b15=q30[2], b31=q31[2]
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    for (uint32_t k = 0u; k < 5u; ++k) {
        const uint32_t sh = 3u * k;
        w0 |= (static_cast<uint32_t>(q[2u * k + 0u] & 7u) << sh)
            | (static_cast<uint32_t>(q[2u * k + 1u] & 7u) << (16u + sh));
        w1 |= (static_cast<uint32_t>(q[10u + 2u * k + 0u] & 7u) << sh)
            | (static_cast<uint32_t>(q[10u + 2u * k + 1u] & 7u) << (16u + sh));
        w2 |= (static_cast<uint32_t>(q[20u + 2u * k + 0u] & 7u) << sh)
            | (static_cast<uint32_t>(q[20u + 2u * k + 1u] & 7u) << (16u + sh));
    }
    w0 |= (static_cast<uint32_t>((q[30] >> 0u) & 1u) << 15u) | (static_cast<uint32_t>((q[31] >> 0u) & 1u) << 31u);
    w1 |= (static_cast<uint32_t>((q[30] >> 1u) & 1u) << 15u) | (static_cast<uint32_t>((q[31] >> 1u) & 1u) << 31u);
    w2 |= (static_cast<uint32_t>((q[30] >> 2u) & 1u) << 15u) | (static_cast<uint32_t>((q[31] >> 2u) & 1u) << 31u);
    out[0] = w0;
    out[1] = w1;
    out[2] = w2;
}

void MoeQuantCache::unpack_q3_block32(const uint32_t in[3], uint8_t q[32]) noexcept {
    const uint32_t w0 = in[0], w1 = in[1], w2 = in[2];
    for (uint32_t k = 0u; k < 5u; ++k) {
        const uint32_t sh = 3u * k;
        q[2u * k + 0u]       = static_cast<uint8_t>((w0 >> sh) & 7u);
        q[2u * k + 1u]       = static_cast<uint8_t>((w0 >> (16u + sh)) & 7u);
        q[10u + 2u * k + 0u] = static_cast<uint8_t>((w1 >> sh) & 7u);
        q[10u + 2u * k + 1u] = static_cast<uint8_t>((w1 >> (16u + sh)) & 7u);
        q[20u + 2u * k + 0u] = static_cast<uint8_t>((w2 >> sh) & 7u);
        q[20u + 2u * k + 1u] = static_cast<uint8_t>((w2 >> (16u + sh)) & 7u);
    }
    q[30] = static_cast<uint8_t>(((w0 >> 15u) & 1u) | (((w1 >> 15u) & 1u) << 1u) | (((w2 >> 15u) & 1u) << 2u));
    q[31] = static_cast<uint8_t>(((w0 >> 31u) & 1u) | (((w1 >> 31u) & 1u) << 1u) | (((w2 >> 31u) & 1u) << 2u));
}

void MoeQuantCache::pack_q2_block32(const uint8_t q[32], uint32_t out[2]) noexcept {
    // Zero-swizzle half2-paired Q2 layout (2 uint32_t = 8B per 32 weights):
    //   w0: pairs (q0,q1)..(q14,q15) at shifts (0,16),(2,18),..,(14,30)
    //   w1: pairs (q16,q17)..(q30,q31) at same shifts
    uint32_t w0 = 0u, w1 = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t sh = 2u * k;
        w0 |= (static_cast<uint32_t>(q[2u * k + 0u] & 3u) << sh)
            | (static_cast<uint32_t>(q[2u * k + 1u] & 3u) << (16u + sh));
        w1 |= (static_cast<uint32_t>(q[16u + 2u * k + 0u] & 3u) << sh)
            | (static_cast<uint32_t>(q[16u + 2u * k + 1u] & 3u) << (16u + sh));
    }
    out[0] = w0;
    out[1] = w1;
}

void MoeQuantCache::unpack_q2_block32(const uint32_t in[2], uint8_t q[32]) noexcept {
    const uint32_t w0 = in[0], w1 = in[1];
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t sh = 2u * k;
        q[2u * k + 0u]       = static_cast<uint8_t>((w0 >> sh) & 3u);
        q[2u * k + 1u]       = static_cast<uint8_t>((w0 >> (16u + sh)) & 3u);
        q[16u + 2u * k + 0u] = static_cast<uint8_t>((w1 >> sh) & 3u);
        q[16u + 2u * k + 1u] = static_cast<uint8_t>((w1 >> (16u + sh)) & 3u);
    }
}

void MoeQuantCache::pack_q4_block32(const uint8_t q[32], uint32_t out[4]) noexcept {
    for (uint32_t w = 0u; w < 4u; ++w) {
        uint32_t word = 0u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            word |= static_cast<uint32_t>(q[w * 8u + k] & 0xFu) << (4u * k);
        }
        out[w] = word;
    }
}

void MoeQuantCache::quantize_g64_ols(const float vals[64], uint32_t bits, uint8_t q_out[64],
                                     uint16_t& sc_bf16, uint16_t& bi_bf16) noexcept {
    const uint32_t maxq = (1u << bits) - 1u;
    float lo = vals[0], hi = vals[0], sum = vals[0];
    for (uint32_t i = 1u; i < 64u; ++i) {
        const float v = vals[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        sum += v;
    }
    const float wm = sum * (1.0f / 64.0f);
    // For 2-bit quantization, clip initial range to mean +/- 1.65*std before OLS to avoid outlier level waste.
    if (bits == 2u && hi > lo) {
        float var = 0.0f;
        for (uint32_t i = 0u; i < 64u; ++i) {
            const float d = vals[i] - wm;
            var += d * d;
        }
        const float sd = std::sqrt(var * (1.0f / 64.0f) + 1e-12f);
        lo = std::max(lo, wm - 1.65f * sd);
        hi = std::min(hi, wm + 1.65f * sd);
    }
    uint16_t bi_b = f32_to_bf16(lo);
    float bi_q = bf16_to_f32(bi_b);
    const float span = hi - bi_q;
    uint16_t sc_b = f32_to_bf16((span > 0.0f) ? (span / static_cast<float>(maxq)) : 0.0f);
    float sc_q = bf16_to_f32(sc_b);
    auto quant64 = [&](float sc_v, float bi_v) {
        const float inv = (sc_v > 0.0f) ? (1.0f / sc_v) : 0.0f;
        for (uint32_t i = 0u; i < 64u; ++i) {
            const long qi = std::lrintf((vals[i] - bi_v) * inv);
            q_out[i] = static_cast<uint8_t>(std::clamp<long>(qi, 0L, static_cast<long>(maxq)));
        }
    };
    quant64(sc_q, bi_q);
    if (sc_q > 0.0f) {
        const int iters = (bits == 2u) ? 5 : 4;
        for (int it = 0; it < iters; ++it) {
            float qm = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) qm += static_cast<float>(q_out[i]);
            qm *= (1.0f / 64.0f);
            float num = 0.0f, den = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) {
                const float qd = static_cast<float>(q_out[i]) - qm;
                num += qd * (vals[i] - wm);
                den += qd * qd;
            }
            if (den <= 0.0f) break;
            const float sc_opt = num / den;
            const float bi_opt = wm - sc_opt * qm;
            const uint16_t sc_c = f32_to_bf16(sc_opt);
            const uint16_t bi_c = f32_to_bf16(bi_opt);
            const float sc_cf = bf16_to_f32(sc_c);
            const float bi_cf = bf16_to_f32(bi_c);
            if (!(sc_cf > 0.0f) || !std::isfinite(sc_cf) || !std::isfinite(bi_cf)) break;
            sc_b = sc_c; bi_b = bi_c;
            sc_q = sc_cf; bi_q = bi_cf;
            quant64(sc_q, bi_q);
        }
    }
    sc_bf16 = sc_b;
    bi_bf16 = bi_b;
}

void MoeQuantCache::quantize_matrix_g64(const float* src_f32, uint32_t out, uint32_t in, uint32_t bits,
                                        uint8_t* w_dst, uint16_t* s_bf16_dst, uint16_t* b_bf16_dst) noexcept {
    const uint32_t n_groups = in >> 6u;
    const size_t blk32_bytes = static_cast<size_t>(bits) * 4ull;
    const size_t row_bytes = static_cast<size_t>(in >> 5u) * blk32_bytes;
    for (uint32_t r = 0u; r < out; ++r) {
        const float* sr = src_f32 + static_cast<size_t>(r) * in;
        uint8_t* wr = w_dst + static_cast<size_t>(r) * row_bytes;
        uint16_t* sc_r = s_bf16_dst + static_cast<size_t>(r) * n_groups;
        uint16_t* bi_r = b_bf16_dst + static_cast<size_t>(r) * n_groups;
        for (uint32_t g = 0u; g < n_groups; ++g) {
            uint8_t q[64];
            quantize_g64_ols(sr + g * 64u, bits, q, sc_r[g], bi_r[g]);
            for (uint32_t half = 0u; half < 2u; ++half) {
                uint8_t* dst_blk = wr + (static_cast<size_t>(g) * 2u + half) * blk32_bytes;
                if (bits == 4u) {
                    uint32_t tmp[4];
                    pack_q4_block32(q + half * 32u, tmp);
                    std::memcpy(dst_blk, tmp, 16u);
                } else if (bits == 3u) {
                    uint32_t tmp[3];
                    pack_q3_block32(q + half * 32u, tmp);
                    std::memcpy(dst_blk, tmp, 12u);
                } else {
                    uint32_t tmp[2];
                    pack_q2_block32(q + half * 32u, tmp);
                    std::memcpy(dst_blk, tmp, 8u);
                }
            }
        }
    }
}

bool MoeQuantCache::open_or_build(id device_id, const std::string& model_dir, MoeQuantMode mode,
                                  const std::vector<MoeLayerSpec>& layers, bool prefetch_now) {
    release();
    if (mode == MoeQuantMode::NONE || layers.empty()) return false;

    const std::string cache_dir = resolve_cache_dir();
    if (cache_dir.empty()) return false;
    std::error_code ec;
    fs::create_directories(cache_dir, ec);
    if (ec) return false;

    const std::vector<std::string> shard_paths = list_model_shards(model_dir);
    if (shard_paths.empty()) return false;

    std::vector<ShardFingerprint> shards;
    shards.reserve(shard_paths.size());
    for (const auto& sp : shard_paths) {
        struct stat st{};
        if (stat(sp.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
        shards.push_back(ShardFingerprint{
            sp, fs::path(sp).filename().string(),
            static_cast<uint64_t>(st.st_size),
            static_cast<int64_t>(st.st_mtimespec.tv_sec)
        });
    }

    uint64_t fp_lo = 0, fp_hi = 0;
    std::string hex16;
    compute_fingerprint(shards, mode, layers, fp_lo, fp_hi, hex16);

    const std::string path = cache_dir + "/moeq_" + mode_tag(mode) + "_" + hex16 + ".bin";
    const std::string lock_path = path + ".lock";
    const size_t page_size = static_cast<size_t>(getpagesize());
    const size_t num_entries = layers.size() * 3u; // gate, up, down per layer

    auto make_keys = [&]() {
        std::vector<std::string> keys;
        keys.reserve(num_entries);
        for (const auto& L : layers) {
            const std::string lp = "L" + std::to_string(L.layer_idx);
            keys.push_back(lp + ".gate");
            keys.push_back(lp + ".up");
            keys.push_back(lp + ".down");
        }
        return keys;
    };
    const std::vector<std::string> keys = make_keys();

    auto validate_cache = [&](std::vector<MoeEntryRecord>& recs, size_t& fsz) -> bool {
        ScopedFd fd(open(path.c_str(), O_RDONLY));
        if (fd.fd < 0) return false;
        struct stat st{};
        if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
        fsz = static_cast<size_t>(st.st_size);
        if (fsz < sizeof(MoeCacheHeader)) return false;
        MoeCacheHeader hdr{};
        if (pread(fd.fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) return false;
        if (std::memcmp(hdr.magic, kMoeCacheMagic, 16) != 0) return false;
        if (hdr.version != kMoeCacheVersion || hdr.mode != static_cast<uint32_t>(mode)) return false;
        if (hdr.fp_lo != fp_lo || hdr.fp_hi != fp_hi) return false;
        if (hdr.num_entries != num_entries || hdr.total_file_bytes != fsz) return false;
        if ((hdr.data_start_off % page_size) != 0u) return false;
        const size_t rec_bytes = num_entries * sizeof(MoeEntryRecord);
        if (sizeof(MoeCacheHeader) + rec_bytes > hdr.data_start_off || hdr.data_start_off > fsz) return false;
        recs.resize(num_entries);
        if (pread(fd.fd, recs.data(), rec_bytes, sizeof(MoeCacheHeader)) != static_cast<ssize_t>(rec_bytes)) return false;
        for (size_t i = 0; i < num_entries; ++i) {
            const auto& r = recs[i];
            const auto& L = layers[i / 3u];
            const uint32_t exp_out = (i % 3u == 2u) ? L.D : L.I;
            const uint32_t exp_in  = (i % 3u == 2u) ? L.I : L.D;
            if (r.E != L.E || r.out != exp_out || r.in != exp_in || r.group_size != 64u) return false;
            if ((r.w_offset & 15u) != 0u || (r.s_offset & 15u) != 0u || (r.b_offset & 15u) != 0u) return false;
            if (r.w_offset < hdr.data_start_off || r.w_offset > fsz || r.w_nbytes > fsz - r.w_offset) return false;
            if (r.s_offset < hdr.data_start_off || r.s_offset > fsz || r.s_nbytes > fsz - r.s_offset) return false;
            if (r.b_offset < hdr.data_start_off || r.b_offset > fsz || r.b_nbytes > fsz - r.b_offset) return false;
            if (r.meta_nbytes > 0u) {
                if ((r.meta_offset & 15u) != 0u || r.meta_offset < hdr.data_start_off ||
                    r.meta_offset > fsz || r.meta_nbytes > fsz - r.meta_offset) return false;
            }
        }
        return true;
    };

    std::vector<MoeEntryRecord> records;
    size_t fsz = 0;
    bool valid = validate_cache(records, fsz);

    if (!valid) {
        ScopedFd lfd(open(lock_path.c_str(), O_RDWR | O_CREAT, 0644));
        if (lfd.fd < 0) return false;
        if (flock(lfd.fd, LOCK_EX) != 0) return false;
        valid = validate_cache(records, fsz);
        if (!valid) {
            const auto t0 = std::chrono::steady_clock::now();
            // 1. Mmap raw safetensors headers & locate all routed MoE + router tensors.
            std::vector<RawShardMap> maps(shards.size());
            std::unordered_map<std::string, RawTensorLoc> raw_idx;
            bool ok = true;
            for (size_t si = 0; si < shards.size() && ok; ++si) {
                ScopedFd sfd(open(shards[si].path.c_str(), O_RDONLY));
                if (sfd.fd < 0) { ok = false; break; }
                const size_t ssz = static_cast<size_t>(shards[si].size);
                void* p = mmap(nullptr, ssz, PROT_READ, MAP_SHARED, sfd.fd, 0);
                if (p == MAP_FAILED) p = mmap(nullptr, ssz, PROT_READ, MAP_PRIVATE, sfd.fd, 0);
                if (p == MAP_FAILED) { ok = false; break; }
                madvise(p, ssz, MADV_SEQUENTIAL);
                maps[si].ptr = p;
                maps[si].size = ssz;
                uint64_t hdr_len = 0;
                std::memcpy(&hdr_len, p, 8u);
                if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || hdr_len > ssz - 8u) { ok = false; break; }
                Json hdr = parse_json(std::string_view(reinterpret_cast<const char*>(p) + 8u, static_cast<size_t>(hdr_len)));
                if (!hdr.is_object()) { ok = false; break; }
                const size_t base = 8u + static_cast<size_t>(hdr_len);
                for (const auto& [k, info] : hdr.as_object()) {
                    if (k == "__metadata__" || !info.is_object()) continue;
                    const DType dt = parse_dtype(info["dtype"].as_string());
                    if (dt != DType::U32 && dt != DType::BF16) continue;
                    const auto& offs = info["data_offsets"].as_array();
                    if (offs.size() != 2) continue;
                    const uint64_t b0 = static_cast<uint64_t>(offs[0].as_int());
                    const uint64_t b1 = static_cast<uint64_t>(offs[1].as_int());
                    if (b1 < b0 || base + b1 > ssz) continue;
                    RawTensorLoc loc;
                    loc.shard_idx = si;
                    loc.byte_offset = base + static_cast<size_t>(b0);
                    loc.nbytes = static_cast<size_t>(b1 - b0);
                    loc.dtype = dt;
                    for (const auto& dv : info["shape"].as_array()) loc.shape.push_back(dv.as_int());
                    raw_idx.emplace(k, std::move(loc));
                }
            }

            struct LayerRaw {
                const RawTensorLoc *gw = nullptr, *gs = nullptr, *gb = nullptr;
                const RawTensorLoc *uw = nullptr, *us = nullptr, *ub = nullptr;
                const RawTensorLoc *dw = nullptr, *ds = nullptr, *db = nullptr;
                const RawTensorLoc *rw = nullptr, *rs = nullptr, *rb = nullptr;
                uint32_t src_gs = 32;
            };
            std::vector<LayerRaw> lraw(layers.size());
            auto find_3d_q4 = [&](const std::string& pfx, uint32_t E, uint32_t out, uint32_t in,
                                  const RawTensorLoc*& w, const RawTensorLoc*& s, const RawTensorLoc*& b, uint32_t& gs_out) -> bool {
                auto iw = raw_idx.find(pfx + ".weight");
                auto is = raw_idx.find(pfx + ".scales");
                auto ib = raw_idx.find(pfx + ".biases");
                if (iw == raw_idx.end() || is == raw_idx.end() || ib == raw_idx.end()) return false;
                w = &iw->second; s = &is->second; b = &ib->second;
                if (w->dtype != DType::U32 || s->dtype != DType::BF16 || b->dtype != DType::BF16) return false;
                if (w->shape.size() != 3 || s->shape.size() != 3 || b->shape.size() != 3) return false;
                if (w->shape[0] != E || w->shape[1] != out || w->shape[2] != (in >> 3u)) return false;
                if (s->shape[0] != E || s->shape[1] != out || s->shape != b->shape) return false;
                const uint32_t groups = static_cast<uint32_t>(s->shape[2]);
                if (groups == 0u || (in % groups) != 0u) return false;
                gs_out = in / groups;
                return (gs_out == 32u || gs_out == 64u);
            };
            for (size_t li = 0; li < layers.size() && ok; ++li) {
                const auto& L = layers[li];
                auto& lr = lraw[li];
                uint32_t gs0 = 0, gs1 = 0, gs2 = 0;
                if (!find_3d_q4(L.gate_prefix, L.E, L.I, L.D, lr.gw, lr.gs, lr.gb, gs0) ||
                    !find_3d_q4(L.up_prefix,   L.E, L.I, L.D, lr.uw, lr.us, lr.ub, gs1) ||
                    !find_3d_q4(L.down_prefix, L.E, L.D, L.I, lr.dw, lr.ds, lr.db, gs2) ||
                    gs0 != gs1 || gs0 != gs2) {
                    ok = false;
                    break;
                }
                lr.src_gs = gs0;
                if (!L.router_prefix.empty()) {
                    if (auto it = raw_idx.find(L.router_prefix + ".weight"); it != raw_idx.end()) lr.rw = &it->second;
                    if (auto it = raw_idx.find(L.router_prefix + ".scales"); it != raw_idx.end()) lr.rs = &it->second;
                    if (auto it = raw_idx.find(L.router_prefix + ".biases"); it != raw_idx.end()) lr.rb = &it->second;
                }
            }

            if (ok) {
                // 2. Pre-compute deterministic offsets for every entry.
                records.resize(num_entries);
                const size_t data_start = align_up(sizeof(MoeCacheHeader) + num_entries * sizeof(MoeEntryRecord), page_size);
                size_t cur_off = data_start;
                const uint32_t n_layers = static_cast<uint32_t>(layers.size());
                for (size_t li = 0; li < layers.size(); ++li) {
                    const auto& L = layers[li];
                    const bool is_edge = (li < 2u) || (li + 2u >= n_layers);
                    for (uint32_t mi = 0u; mi < 3u; ++mi) {
                        const bool is_down = (mi == 2u);
                        const uint32_t out = is_down ? L.D : L.I;
                        const uint32_t in  = is_down ? L.I : L.D;
                        const size_t sb_bytes = static_cast<size_t>(L.E) * out * (in >> 6u) * 2ull;
                        size_t w_bytes = 0;
                        size_t meta_bytes = 0;
                        uint32_t bits_rec = 4u;
                        if (mode == MoeQuantMode::Q4_G64) {
                            bits_rec = 4u;
                            w_bytes = static_cast<size_t>(L.E) * out * (in >> 5u) * 16ull;
                        } else if (mode == MoeQuantMode::Q3_G64) {
                            bits_rec = 3u;
                            w_bytes = static_cast<size_t>(L.E) * out * (in >> 5u) * 12ull;
                        } else {
                            bits_rec = 25u;
                            const uint32_t n_q3 = is_down ? (is_edge ? (L.E * 3u) / 4u : L.E / 2u)
                                                          : (is_edge ? L.E / 4u : L.E / 8u);
                            const uint32_t n_q2 = L.E - n_q3;
                            const size_t e_q3 = align_up(static_cast<size_t>(out) * (in >> 5u) * 12ull, 16u);
                            const size_t e_q2 = align_up(static_cast<size_t>(out) * (in >> 5u) * 8ull, 16u);
                            w_bytes = static_cast<size_t>(n_q3) * e_q3 + static_cast<size_t>(n_q2) * e_q2;
                            meta_bytes = static_cast<size_t>(L.E) * 4ull;
                        }
                        MoeEntryRecord rec{};
                        rec.E = L.E;
                        rec.out = out;
                        rec.in = in;
                        rec.group_size = 64u;
                        rec.bits = bits_rec;
                        rec.w_offset = cur_off;
                        rec.w_nbytes = w_bytes;
                        cur_off += align_up(w_bytes, page_size);
                        rec.s_offset = cur_off;
                        rec.s_nbytes = sb_bytes;
                        cur_off += align_up(sb_bytes, 16u);
                        rec.b_offset = cur_off;
                        rec.b_nbytes = sb_bytes;
                        cur_off += align_up(sb_bytes, 16u);
                        if (meta_bytes > 0u) {
                            rec.meta_offset = cur_off;
                            rec.meta_nbytes = meta_bytes;
                            cur_off += align_up(meta_bytes, 16u);
                        }
                        cur_off = align_up(cur_off, page_size);
                        records[li * 3u + mi] = rec;
                    }
                }
                const size_t total_bytes = cur_off;

                // 3. Check disk space (require total_bytes + 4 GiB headroom).
                struct statvfs vfs{};
                const std::string parent = fs::path(path).parent_path().string();
                if (statvfs(parent.c_str(), &vfs) != 0) ok = false;
                if (ok) {
                    const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
                    if (avail < total_bytes + (4ull << 30u)) {
                        std::fprintf(stderr, "[moe-quant] Skipping %s cache build (need %.2f GiB + 4 GiB headroom, %.2f GiB free)\n",
                                     mode_tag(mode), double(total_bytes) / double(1ull << 30), double(avail) / double(1ull << 30));
                        ok = false;
                    }
                }

                // 4. Create temp file, quantize all layers in parallel, write, fsync, and rename.
                const std::string tmp_path = path + ".tmp." + std::to_string(getpid());
                ScopedFd out_fd;
                if (ok) {
                    out_fd.reset(open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
                    if (out_fd.fd < 0 || ftruncate(out_fd.fd, static_cast<off_t>(total_bytes)) != 0) ok = false;
                }
                if (ok) {
                    std::fprintf(stderr, "[moe-quant] Building %.2f GiB routed MoE %s cache (%zu layers) -> %s ...\n",
                                 double(total_bytes) / double(1ull << 30), mode_tag(mode), layers.size(), path.c_str());
                    std::atomic<size_t> next_layer{0};
                    std::atomic<bool> failed{false};
                    const unsigned hw = std::thread::hardware_concurrency();
                    const unsigned n_threads = std::min<unsigned>(std::max<unsigned>(1u, hw > 2u ? hw - 2u : 1u),
                                                                  std::min<unsigned>(12u, static_cast<unsigned>(layers.size())));
                    std::vector<std::thread> workers;
                    workers.reserve(n_threads);
                    for (unsigned ti = 0; ti < n_threads; ++ti) {
                        workers.emplace_back([&]() {
                            std::vector<float> tmp_f32;
                            std::vector<uint8_t> w_buf;
                            std::vector<uint16_t> s_buf, b_buf;
                            std::vector<uint32_t> meta_buf;
                            std::vector<float> router_norms, imp;
                            std::vector<uint8_t> e_bits;
                            while (!failed.load(std::memory_order_relaxed)) {
                                const size_t li = next_layer.fetch_add(1u, std::memory_order_relaxed);
                                if (li >= layers.size()) break;
                                const auto& L = layers[li];
                                const auto& lr = lraw[li];

                                // For Q2.5, compute per-expert importance from router norm * down_proj RMS.
                                if (mode == MoeQuantMode::Q25_MIX) {
                                    compute_router_norms(lr.rw, lr.rs, lr.rb, maps, L.E, L.D, router_norms);
                                    imp.assign(L.E, 0.0f);
                                    const uint8_t* dw_p = reinterpret_cast<const uint8_t*>(maps[lr.dw->shard_idx].ptr) + lr.dw->byte_offset;
                                    const uint8_t* ds_p = reinterpret_cast<const uint8_t*>(maps[lr.ds->shard_idx].ptr) + lr.ds->byte_offset;
                                    const uint8_t* db_p = reinterpret_cast<const uint8_t*>(maps[lr.db->shard_idx].ptr) + lr.db->byte_offset;
                                    tmp_f32.resize(static_cast<size_t>(L.D) * L.I);
                                    for (uint32_t e = 0u; e < L.E; ++e) {
                                        dequant_expert_q4(dw_p, ds_p, db_p, e, L.D, L.I, lr.src_gs, tmp_f32.data());
                                        double ss = 0.0;
                                        for (float v : tmp_f32) ss += double(v) * double(v);
                                        imp[e] = router_norms[e] * static_cast<float>(std::sqrt(ss / double(tmp_f32.size()) + 1e-12));
                                    }
                                }

                                const RawTensorLoc* src_w[3] = {lr.gw, lr.uw, lr.dw};
                                const RawTensorLoc* src_s[3] = {lr.gs, lr.us, lr.ds};
                                const RawTensorLoc* src_b[3] = {lr.gb, lr.ub, lr.db};
                                for (uint32_t mi = 0u; mi < 3u && !failed.load(std::memory_order_relaxed); ++mi) {
                                    const bool is_down = (mi == 2u);
                                    const auto& rec = records[li * 3u + mi];
                                    const uint32_t out = rec.out, in = rec.in;
                                    const uint8_t* wp = reinterpret_cast<const uint8_t*>(maps[src_w[mi]->shard_idx].ptr) + src_w[mi]->byte_offset;
                                    const uint8_t* sp = reinterpret_cast<const uint8_t*>(maps[src_s[mi]->shard_idx].ptr) + src_s[mi]->byte_offset;
                                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(maps[src_b[mi]->shard_idx].ptr) + src_b[mi]->byte_offset;
                                    tmp_f32.resize(static_cast<size_t>(out) * in);
                                    w_buf.assign(rec.w_nbytes, 0u);
                                    s_buf.resize(static_cast<size_t>(L.E) * out * (in >> 6u));
                                    b_buf.resize(s_buf.size());
                                    if (mode == MoeQuantMode::Q25_MIX) {
                                        assign_q25_expert_bits(static_cast<uint32_t>(li), n_layers, L.E, is_down, imp, e_bits);
                                        meta_buf.resize(L.E);
                                        size_t cur_w = 0u;
                                        for (uint32_t e = 0u; e < L.E; ++e) {
                                            const uint32_t eb = e_bits[e];
                                            meta_buf[e] = (static_cast<uint32_t>(cur_w >> 4u) << 4u) | (eb & 0xFu);
                                            dequant_expert_q4(wp, sp, bp, e, out, in, lr.src_gs, tmp_f32.data());
                                            const size_t sb_off = static_cast<size_t>(e) * out * (in >> 6u);
                                            quantize_matrix_g64(tmp_f32.data(), out, in, eb,
                                                                w_buf.data() + cur_w, s_buf.data() + sb_off, b_buf.data() + sb_off);
                                            cur_w += align_up(static_cast<size_t>(out) * (in >> 5u) * (eb * 4ull), 16u);
                                        }
                                    } else {
                                        const uint32_t eb = (mode == MoeQuantMode::Q3_G64) ? 3u : 4u;
                                        const size_t e_stride = static_cast<size_t>(out) * (in >> 5u) * (eb * 4ull);
                                        for (uint32_t e = 0u; e < L.E; ++e) {
                                            dequant_expert_q4(wp, sp, bp, e, out, in, lr.src_gs, tmp_f32.data());
                                            const size_t sb_off = static_cast<size_t>(e) * out * (in >> 6u);
                                            quantize_matrix_g64(tmp_f32.data(), out, in, eb,
                                                                w_buf.data() + static_cast<size_t>(e) * e_stride,
                                                                s_buf.data() + sb_off, b_buf.data() + sb_off);
                                        }
                                    }
                                    if (!pwrite_all(out_fd.fd, w_buf.data(), rec.w_nbytes, static_cast<off_t>(rec.w_offset)) ||
                                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(s_buf.data()), rec.s_nbytes, static_cast<off_t>(rec.s_offset)) ||
                                        !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(b_buf.data()), rec.b_nbytes, static_cast<off_t>(rec.b_offset)) ||
                                        (rec.meta_nbytes > 0u &&
                                         !pwrite_all(out_fd.fd, reinterpret_cast<const uint8_t*>(meta_buf.data()), rec.meta_nbytes, static_cast<off_t>(rec.meta_offset)))) {
                                        failed.store(true, std::memory_order_release);
                                        break;
                                    }
                                }
                            }
                        });
                    }
                    for (auto& th : workers) th.join();
                    maps.clear();
                    if (failed.load(std::memory_order_acquire)) ok = false;
                }

                if (ok) {
                    std::vector<uint8_t> hdr_page(data_start, 0u);
                    MoeCacheHeader hdr{};
                    std::memcpy(hdr.magic, kMoeCacheMagic, 16);
                    hdr.version = kMoeCacheVersion;
                    hdr.fp_lo = fp_lo;
                    hdr.fp_hi = fp_hi;
                    hdr.num_entries = static_cast<uint32_t>(num_entries);
                    hdr.data_start_off = static_cast<uint32_t>(data_start);
                    hdr.total_file_bytes = total_bytes;
                    hdr.mode = static_cast<uint32_t>(mode);
                    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
                    std::memcpy(hdr_page.data() + sizeof(hdr), records.data(), records.size() * sizeof(MoeEntryRecord));
                    if (!pwrite_all(out_fd.fd, hdr_page.data(), hdr_page.size(), 0) || fsync(out_fd.fd) != 0) ok = false;
                }
                out_fd.reset();
                if (ok) {
                    if (rename(tmp_path.c_str(), path.c_str()) != 0) {
                        unlink(tmp_path.c_str());
                        ok = false;
                    }
                } else {
                    unlink(tmp_path.c_str());
                }
                if (ok) {
                    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::fprintf(stderr, "[moe-quant] Built %.2f GiB %s cache in %.2fs\n",
                                 double(total_bytes) / double(1ull << 30), mode_tag(mode), secs);
                    fsz = total_bytes;
                    valid = true;
                }
            }
        }
        flock(lfd.fd, LOCK_UN);
    }
    if (!valid) return false;

    // Open and mmap MAP_SHARED, then wrap in page-aligned NoCopy MTLBuffers respecting maxBufferLength.
    @autoreleasepool {
        id<MTLDevice> device = (id<MTLDevice>)device_id;
        ScopedFd fd(open(path.c_str(), O_RDONLY));
        if (fd.fd < 0) return false;
        const size_t aligned_sz = align_up(fsz, page_size);
        void* ptr = mmap(nullptr, aligned_sz, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (ptr == MAP_FAILED) return false;
        auto region = std::make_shared<MmapRegion>(ptr, aligned_sz);

#ifdef F_RDADVISE
        if (prefetch_now) {
            constexpr size_t kMaxChunk = 64ull * 1024ull * 1024ull;
            for (size_t pos = 0; pos < fsz; pos += kMaxChunk) {
                struct radvisory rad{};
                rad.ra_offset = static_cast<off_t>(pos);
                rad.ra_count = static_cast<int>(std::min(fsz - pos, kMaxChunk));
                if (fcntl(fd.fd, F_RDADVISE, &rad) != 0) break;
            }
        }
#else
        (void)prefetch_now;
#endif

        const size_t raw_max = static_cast<size_t>([device maxBufferLength]);
        const size_t max_buf = (raw_max >= page_size) ? (raw_max & ~(page_size - 1u)) : raw_max;

        auto entry_hi = [&](const MoeEntryRecord& r) -> size_t {
            size_t hi = r.w_offset + r.w_nbytes;
            hi = std::max(hi, static_cast<size_t>(r.s_offset + r.s_nbytes));
            hi = std::max(hi, static_cast<size_t>(r.b_offset + r.b_nbytes));
            if (r.meta_nbytes > 0u) hi = std::max(hi, static_cast<size_t>(r.meta_offset + r.meta_nbytes));
            return align_up(hi, page_size);
        };

        size_t cur_lo = records[0].w_offset;
        size_t cur_hi = entry_hi(records[0]);
        std::vector<std::pair<size_t, size_t>> ranges;
        for (size_t i = 1; i < records.size(); ++i) {
            const size_t r_lo = records[i].w_offset;
            const size_t r_hi = entry_hi(records[i]);
            if (max_buf > 0 && (r_hi - cur_lo) > max_buf) {
                ranges.emplace_back(cur_lo, cur_hi);
                cur_lo = r_lo;
                cur_hi = r_hi;
            } else {
                cur_hi = std::max(cur_hi, r_hi);
            }
        }
        ranges.emplace_back(cur_lo, cur_hi);

        sub_ranges_.reserve(ranges.size());
        size_t tot_mapped = 0;
        for (const auto& [r_lo, r_hi] : ranges) {
            const size_t r_len = r_hi - r_lo;
            id<MTLBuffer> buf = make_nocopy_buf(device, region, r_lo, r_len);
            if (buf == nil) { release(); return false; }
            sub_ranges_.push_back(MappedSubRange{r_lo, r_len, buf});
            tot_mapped += r_len;
        }

        auto make_tv = [&](size_t file_off, size_t nbytes, DType dt, std::vector<int64_t> sh) -> TensorView {
            size_t sr_idx = 0;
            while (sr_idx < sub_ranges_.size() &&
                   !(file_off >= sub_ranges_[sr_idx].offset &&
                     file_off + nbytes <= sub_ranges_[sr_idx].offset + sub_ranges_[sr_idx].length)) {
                ++sr_idx;
            }
            if (sr_idx >= sub_ranges_.size()) throw std::runtime_error("MoeQuantCache: entry outside sub-range");
            TensorView tv;
            tv.buffer   = sub_ranges_[sr_idx].mtl_buffer;
            tv.offset   = file_off - sub_ranges_[sr_idx].offset;
            tv.nbytes   = nbytes;
            tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + file_off;
            tv.dtype    = dt;
            tv.shape    = std::move(sh);
            return tv;
        };

        uint64_t total_params = 0, total_data_bytes = 0;
        matrices_.reserve(num_entries);
        for (size_t i = 0; i < num_entries; ++i) {
            const auto& r = records[i];
            MoeCachedMatrix m;
            m.experts = r.E;
            m.out = r.out;
            m.in = r.in;
            m.group_size = r.group_size;
            m.bits = r.bits;
            const int64_t groups = static_cast<int64_t>(r.in / r.group_size);
            if (r.bits == 25u) {
                m.w = make_tv(r.w_offset, r.w_nbytes, DType::U8, {static_cast<int64_t>(r.w_nbytes)});
                m.expert_meta = make_tv(r.meta_offset, r.meta_nbytes, DType::U32, {static_cast<int64_t>(r.E)});
            } else {
                const int64_t ww = static_cast<int64_t>((r.in >> 5u) * r.bits);
                m.w = make_tv(r.w_offset, r.w_nbytes, DType::U32, {static_cast<int64_t>(r.E), static_cast<int64_t>(r.out), ww});
            }
            m.s = make_tv(r.s_offset, r.s_nbytes, DType::BF16, {static_cast<int64_t>(r.E), static_cast<int64_t>(r.out), groups});
            m.b = make_tv(r.b_offset, r.b_nbytes, DType::BF16, {static_cast<int64_t>(r.E), static_cast<int64_t>(r.out), groups});
            total_params += uint64_t(r.E) * uint64_t(r.out) * uint64_t(r.in);
            total_data_bytes += r.w_nbytes + r.s_nbytes + r.b_nbytes + r.meta_nbytes;
            matrices_.emplace(keys[i], std::move(m));
        }

        region_ = std::move(region);
        file_size_ = fsz;
        mapped_bytes_ = tot_mapped;
        avg_bpw_ = (total_params > 0) ? (double(total_data_bytes) * 8.0 / double(total_params)) : 0.0;
        cache_path_ = path;
        mode_ = mode;
        ready_ = true;
    }

    std::fprintf(stderr, "[moe-quant] Active MAP_SHARED %s cache: %.2f GiB (%.2f bpw, %zu matrices, %zu MTLBuffer%s)\n",
                 mode_tag(mode), double(mapped_bytes_) / double(1ull << 30), avg_bpw_,
                 matrices_.size(), sub_ranges_.size(), sub_ranges_.size() == 1 ? "" : "s");
    return true;
}

const MoeCachedMatrix& MoeQuantCache::get(const std::string& key) const {
    auto it = matrices_.find(key);
    if (it == matrices_.end()) throw std::runtime_error("MoeQuantCache: missing key '" + key + "'");
    return it->second;
}

std::vector<id> MoeQuantCache::mtl_buffers() const {
    std::vector<id> out;
    out.reserve(sub_ranges_.size());
    for (const auto& sr : sub_ranges_) {
        if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
    }
    return out;
}

} // namespace mi
