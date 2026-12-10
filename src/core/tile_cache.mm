#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include "tile_cache.hpp"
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
#include <mutex>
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

constexpr char     kTileCacheMagicV1[16] = {'M','O','M','E','T','A','L','_','T','I','L','E','Q','4','V','1'};
constexpr uint64_t kTileCacheVersionV1   = 1ull;
constexpr char     kTileCacheMagicV2[16] = {'M','O','M','E','T','A','L','_','T','I','L','E','Q','4','V','2'};
constexpr uint64_t kTileCacheVersionV2   = 2ull;
constexpr char     kTileCacheMagicV3[16] = {'M','O','M','E','T','A','L','_','T','I','L','E','Q','8','V','9'};
constexpr uint64_t kTileCacheVersionV3   = 9ull;
constexpr char     kTileCacheMagicV4[16] = {'M','O','M','E','T','A','L','_','T','I','L','E','Q','H','V','2'};
constexpr uint64_t kTileCacheVersionV4   = 11ull;
constexpr uint64_t kMaxHeaderBytes       = 100ull * 1024ull * 1024ull;

inline bool is_qhc_kind(TileKind k) noexcept {
    return k == TileKind::Q8_HC || k == TileKind::Q6_HC || k == TileKind::Q4_HC;
}

inline bool is_head_quant_kind(TileKind k) noexcept {
    return k == TileKind::Q6_HEAD || k == TileKind::Q4_HEAD_G32;
}

inline bool specs_need_v4(const std::vector<TileSpec>& specs) noexcept {
    for (const auto& sp : specs) {
        if (sp.kind == TileKind::Q6_HC || sp.kind == TileKind::Q4_HC || is_head_quant_kind(sp.kind)) return true;
    }
    return false;
}

inline bool specs_need_v3(const std::vector<TileSpec>& specs) noexcept {
    for (const auto& sp : specs) {
        if (sp.kind == TileKind::Q8_HC) return true;
    }
    return false;
}

inline bool specs_need_v2(const std::vector<TileSpec>& specs) noexcept {
    for (const auto& sp : specs) {
        if (sp.kind == TileKind::TILE320 || sp.kind == TileKind::BF16_ALIGNED) return true;
    }
    return false;
}

struct alignas(8) TileCacheHeader {
    char     magic[16];
    uint64_t version;
    uint64_t fp_lo;
    uint64_t fp_hi;
    uint32_t num_entries;
    uint32_t data_start_off;
    uint64_t total_file_bytes;
    uint64_t reserved;
};
static_assert(sizeof(TileCacheHeader) == 64, "TileCacheHeader must be 64 bytes");

struct alignas(8) TileEntryRecord {
    uint64_t data_offset;
    uint64_t data_nbytes;
    uint32_t N;
    uint32_t K;
    uint32_t kind;
    uint32_t reserved;
};
static_assert(sizeof(TileEntryRecord) == 32, "TileEntryRecord must be 32 bytes");

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) { if (fd >= 0) close(fd); fd = f; }
};

struct LaneLut {
    uint8_t fm[32];
    uint8_t b[32];
    LaneLut() {
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint32_t qid = lane >> 2u;
            fm[lane] = static_cast<uint8_t>((qid & 4u) + ((lane >> 1u) & 3u));
            const uint32_t fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
            b[lane] = static_cast<uint8_t>(fn >> 1u);
        }
    }
};

const LaneLut& lane_lut() {
    static const LaneLut kLut;
    return kLut;
}

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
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
    std::string index_path = model_dir + "/model.safetensors.index.json";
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

struct ShardFingerprint {
    std::string path;
    std::string basename;
    uint64_t size = 0;
    int64_t  mtime_sec = 0;
};

void compute_fingerprint(const std::vector<ShardFingerprint>& shards,
                         const std::vector<TileSpec>& specs,
                         const char magic[16], uint64_t version,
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

    feed(magic, 16);
    feed(&version, sizeof(version));
    const uint32_t n_sh = static_cast<uint32_t>(shards.size());
    feed(&n_sh, sizeof(n_sh));
    for (const auto& s : shards) {
        feed_str(s.basename);
        feed(&s.size, sizeof(s.size));
        feed(&s.mtime_sec, sizeof(s.mtime_sec));
    }
    const uint32_t n_sp = static_cast<uint32_t>(specs.size());
    feed(&n_sp, sizeof(n_sp));
    for (const auto& sp : specs) {
        feed_str(sp.key);
        feed_str(sp.src_prefix0);
        feed_str(sp.src_prefix1);
        feed(&sp.N, sizeof(sp.N));
        feed(&sp.K, sizeof(sp.K));
        const uint32_t kd = static_cast<uint32_t>(sp.kind);
        feed(&kd, sizeof(kd));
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

struct RawTensorLoc {
    size_t shard_idx = 0;
    size_t byte_offset = 0;
    size_t nbytes = 0;
    DType  dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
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

id<MTLBuffer> make_nocopy_tile_buffer(id<MTLDevice> device,
                                      std::shared_ptr<MmapRegion> region,
                                      size_t offset,
                                      size_t length) {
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

void advise_tile_readahead(int fd, size_t file_size, id<MTLDevice> device) {
#ifdef F_RDADVISE
    const uint64_t ws = device ? [device recommendedMaxWorkingSetSize] : 0ull;
    const auto budgets = MemoryGovernor::compute_budgets(ws);
    size_t cap = budgets.prefetch_cap_bytes;
    if (budgets.residency_cap_bytes > 0u) {
        cap = (cap > 0u) ? std::min(cap, budgets.residency_cap_bytes) : budgets.residency_cap_bytes;
    }
    const size_t to_advise = (cap > 0u) ? std::min(file_size, cap) : file_size;
    constexpr size_t kMaxChunk = 64ull * 1024ull * 1024ull;
    size_t pos = 0;
    while (pos < to_advise) {
        size_t chunk = std::min(to_advise - pos, kMaxChunk);
        struct radvisory rad{};
        rad.ra_offset = static_cast<off_t>(pos);
        rad.ra_count  = static_cast<int>(chunk);
        if (fcntl(fd, F_RDADVISE, &rad) != 0) break;
        pos += chunk;
    }
#else
    (void)fd; (void)file_size; (void)device;
#endif
}

bool validate_existing_cache(const std::string& path,
                             const char magic[16], uint64_t version,
                             uint64_t fp_lo, uint64_t fp_hi,
                             const std::vector<TileSpec>& specs,
                             size_t page_size,
                             std::vector<TileEntryRecord>& out_records,
                             size_t& out_file_size) {
    ScopedFd fd(open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    const size_t fsz = static_cast<size_t>(st.st_size);
    if (fsz < sizeof(TileCacheHeader)) return false;

    TileCacheHeader hdr{};
    if (pread(fd.fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, magic, 16) != 0) return false;
    if (hdr.version != version) return false;
    if (hdr.fp_lo != fp_lo || hdr.fp_hi != fp_hi) return false;
    if (hdr.num_entries != specs.size()) return false;
    if (hdr.total_file_bytes != fsz) return false;
    if ((hdr.data_start_off % page_size) != 0u) return false;

    const size_t rec_bytes = specs.size() * sizeof(TileEntryRecord);
    if (sizeof(TileCacheHeader) + rec_bytes > hdr.data_start_off || hdr.data_start_off > fsz) return false;

    out_records.resize(specs.size());
    if (pread(fd.fd, out_records.data(), rec_bytes, sizeof(TileCacheHeader)) != static_cast<ssize_t>(rec_bytes)) {
        return false;
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& r = out_records[i];
        const auto& sp = specs[i];
        const size_t expect_nb = TileQ4Cache::tile_nbytes(sp.N, sp.K, sp.kind);
        if (r.N != sp.N || r.K != sp.K || r.kind != static_cast<uint32_t>(sp.kind)) return false;
        if (r.data_nbytes != expect_nb) return false;
        if ((r.data_offset % page_size) != 0u) return false;
        if (r.data_offset < hdr.data_start_off || r.data_offset > fsz || r.data_nbytes > fsz - r.data_offset) return false;
    }
    out_file_size = fsz;
    return true;
}

bool build_cache_file(const std::string& cache_path,
                      const char magic[16], uint64_t version,
                      const std::vector<ShardFingerprint>& shards,
                      const std::vector<TileSpec>& specs,
                      uint64_t fp_lo, uint64_t fp_hi,
                      size_t page_size,
                      std::vector<TileEntryRecord>& out_records,
                      size_t& out_file_size) {
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Parse safetensors headers (lightweight: reads only JSON header of each shard) and verify every tensor.
    std::vector<RawShardMap> maps(shards.size());
    std::unordered_map<std::string, RawTensorLoc> raw_idx;

    for (size_t si = 0; si < shards.size(); ++si) {
        ScopedFd sfd(open(shards[si].path.c_str(), O_RDONLY));
        if (sfd.fd < 0) return false;
        const size_t fsz = static_cast<size_t>(shards[si].size);
        if (fsz < sizeof(uint64_t)) return false;
        void* p = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, sfd.fd, 0);
        if (p == MAP_FAILED) p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, sfd.fd, 0);
        if (p == MAP_FAILED) return false;
        madvise(p, fsz, MADV_SEQUENTIAL);
        maps[si].ptr = p;
        maps[si].size = fsz;

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, p, sizeof(uint64_t));
        if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || hdr_len > fsz - sizeof(uint64_t)) return false;
        std::string_view sv(reinterpret_cast<const char*>(p) + 8, static_cast<size_t>(hdr_len));
        Json hdr = parse_json(sv);
        if (!hdr.is_object()) return false;
        const size_t data_base = 8u + static_cast<size_t>(hdr_len);

        for (const auto& [k, info] : hdr.as_object()) {
            if (k == "__metadata__" || !info.is_object()) continue;
            const std::string dt_s = info["dtype"].as_string();
            const DType dt = parse_dtype(dt_s);
            if (dt != DType::U32 && dt != DType::BF16) continue;
            const auto& offs = info["data_offsets"].as_array();
            if (offs.size() != 2) continue;
            const uint64_t b0 = static_cast<uint64_t>(offs[0].as_int());
            const uint64_t b1 = static_cast<uint64_t>(offs[1].as_int());
            if (b1 < b0 || data_base + b1 > fsz) continue;
            RawTensorLoc loc;
            loc.shard_idx = si;
            loc.byte_offset = data_base + static_cast<size_t>(b0);
            loc.nbytes = static_cast<size_t>(b1 - b0);
            loc.dtype = dt;
            for (const auto& dv : info["shape"].as_array()) loc.shape.push_back(dv.as_int());
            raw_idx.emplace(k, std::move(loc));
        }
    }

    auto find_q4 = [&](const std::string& pfx, uint32_t N, uint32_t K, uint32_t group_size,
                       const RawTensorLoc*& out_w, const RawTensorLoc*& out_s, const RawTensorLoc*& out_b) -> bool {
        auto iw = raw_idx.find(pfx + ".weight");
        auto is = raw_idx.find(pfx + ".scales");
        auto ib = raw_idx.find(pfx + ".biases");
        if (iw == raw_idx.end() || is == raw_idx.end() || ib == raw_idx.end()) return false;
        const RawTensorLoc& w = iw->second;
        const RawTensorLoc& s = is->second;
        const RawTensorLoc& b = ib->second;
        if (w.dtype != DType::U32 || s.dtype != DType::BF16 || b.dtype != DType::BF16) return false;
        if (w.shape.size() != 2 || s.shape.size() != 2 || b.shape.size() != 2) return false;
        const uint32_t groups = K / group_size;
        if (static_cast<uint64_t>(w.shape[0]) != N || static_cast<uint64_t>(w.shape[1]) != K / 8u) return false;
        if (static_cast<uint64_t>(s.shape[0]) != N || static_cast<uint64_t>(s.shape[1]) != groups) return false;
        if (static_cast<uint64_t>(b.shape[0]) != N || static_cast<uint64_t>(b.shape[1]) != groups) return false;
        if (w.nbytes != size_t(N) * (K / 8u) * 4u) return false;
        if (s.nbytes != size_t(N) * groups * 2u || b.nbytes != s.nbytes) return false;
        out_w = &w; out_s = &s; out_b = &b;
        return true;
    };

    auto find_bf16 = [&](const std::string& pfx, uint32_t N, uint32_t K,
                         const RawTensorLoc*& out_w) -> bool {
        auto iw = raw_idx.find(pfx + ".weight");
        if (iw == raw_idx.end()) return false;
        const RawTensorLoc& w = iw->second;
        if (w.dtype != DType::BF16 || w.shape.size() != 2) return false;
        if (static_cast<uint64_t>(w.shape[0]) != N || static_cast<uint64_t>(w.shape[1]) != K) return false;
        if (w.nbytes != static_cast<size_t>(N) * static_cast<size_t>(K) * 2u) return false;
        out_w = &w;
        return true;
    };

    struct BuildJob {
        size_t spec_idx = 0;
        const RawTensorLoc* w0 = nullptr;
        const RawTensorLoc* s0 = nullptr;
        const RawTensorLoc* b0 = nullptr;
        const RawTensorLoc* w1 = nullptr;
        const RawTensorLoc* s1 = nullptr;
        const RawTensorLoc* b1 = nullptr;
        uint32_t src_bits = 4u;
        uint32_t src_gs = 64u;
    };

    std::vector<BuildJob> jobs;
    jobs.reserve(specs.size());
    out_records.resize(specs.size());

    const size_t data_start = align_up(sizeof(TileCacheHeader) + specs.size() * sizeof(TileEntryRecord), page_size);
    size_t cur_off = data_start;

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        if (sp.N == 0u || sp.K == 0u) return false;
        BuildJob job;
        job.spec_idx = i;
        if (sp.kind == TileKind::BF16_ALIGNED) {
            if ((sp.K & 7u) != 0u) return false;
            if (!find_bf16(sp.src_prefix0, sp.N, sp.K, job.w0)) return false;
        } else if (is_qhc_kind(sp.kind)) {
            if ((sp.K & 255u) != 0u) return false;
            if (sp.src_prefix1.empty()) {
                if (!find_bf16(sp.src_prefix0, sp.N, sp.K, job.w0)) return false;
            } else {
                auto iw0 = raw_idx.find(sp.src_prefix0 + ".weight");
                auto iw1 = raw_idx.find(sp.src_prefix1 + ".weight");
                if (iw0 == raw_idx.end() || iw1 == raw_idx.end()) return false;
                const RawTensorLoc& w0 = iw0->second;
                const RawTensorLoc& w1 = iw1->second;
                if (w0.dtype != DType::BF16 || w1.dtype != DType::BF16) return false;
                if (w0.shape.size() != 2 || w1.shape.size() != 2) return false;
                if (static_cast<uint64_t>(w0.shape[1]) != sp.K || static_cast<uint64_t>(w1.shape[1]) != sp.K) return false;
                if (static_cast<uint64_t>(w0.shape[0]) + static_cast<uint64_t>(w1.shape[0]) != sp.N) return false;
                if (w0.nbytes != static_cast<size_t>(w0.shape[0]) * static_cast<size_t>(sp.K) * 2u ||
                    w1.nbytes != static_cast<size_t>(w1.shape[0]) * static_cast<size_t>(sp.K) * 2u) return false;
                job.w0 = &w0;
                job.w1 = &w1;
            }
        } else if (is_head_quant_kind(sp.kind)) {
            if ((sp.K & 255u) != 0u) return false;
            auto iw = raw_idx.find(sp.src_prefix0 + ".weight");
            if (iw == raw_idx.end()) return false;
            const RawTensorLoc& w = iw->second;
            if (w.shape.size() != 2 || static_cast<uint64_t>(w.shape[0]) != sp.N) return false;
            if (w.dtype == DType::BF16 && static_cast<uint64_t>(w.shape[1]) == sp.K &&
                w.nbytes == static_cast<size_t>(sp.N) * sp.K * 2u) {
                job.w0 = &w;
                job.src_bits = 16u;
                job.src_gs = 0u;
            } else if (w.dtype == DType::U32) {
                auto is = raw_idx.find(sp.src_prefix0 + ".scales");
                auto ib = raw_idx.find(sp.src_prefix0 + ".biases");
                if (is == raw_idx.end() || ib == raw_idx.end()) return false;
                const RawTensorLoc& s = is->second;
                const RawTensorLoc& b = ib->second;
                if (s.dtype != DType::BF16 || b.dtype != DType::BF16) return false;
                if (s.shape.size() != 2 || b.shape.size() != 2) return false;
                if (static_cast<uint64_t>(s.shape[0]) != sp.N || static_cast<uint64_t>(b.shape[0]) != sp.N) return false;
                if (s.shape[1] != b.shape[1] || s.shape[1] <= 0) return false;
                const uint32_t gs = static_cast<uint32_t>(sp.K / static_cast<uint64_t>(s.shape[1]));
                const uint32_t bits = static_cast<uint32_t>((static_cast<uint64_t>(w.shape[1]) * 32ull) / sp.K);
                if ((gs != 32u && gs != 64u) || (bits != 8u && bits != 4u)) return false;
                job.w0 = &w; job.s0 = &s; job.b0 = &b;
                job.src_bits = bits;
                job.src_gs = gs;
            } else {
                return false;
            }
        } else {
            if ((sp.K & 63u) != 0u) return false;
            if (sp.kind == TileKind::TILE576 && (sp.N & 31u) != 0u) return false;
            const uint32_t gs = (sp.kind == TileKind::TILE320) ? 32u : 64u;
            if (!find_q4(sp.src_prefix0, sp.N, sp.K, gs, job.w0, job.s0, job.b0)) return false;
            if (sp.kind == TileKind::TILE576) {
                if (!find_q4(sp.src_prefix1, sp.N, sp.K, 64u, job.w1, job.s1, job.b1)) return false;
            }
        }
        const size_t nb = TileQ4Cache::tile_nbytes(sp.N, sp.K, sp.kind);
        TileEntryRecord rec{};
        rec.data_offset = cur_off;
        rec.data_nbytes = nb;
        rec.N = sp.N;
        rec.K = sp.K;
        rec.kind = static_cast<uint32_t>(sp.kind);
        out_records[i] = rec;
        cur_off += align_up(nb, page_size);
        jobs.push_back(job);
    }

    const size_t total_bytes = cur_off;

    // 2. Check free disk space (require total_bytes + 2 GiB headroom).
    {
        struct statvfs vfs{};
        const std::string parent = fs::path(cache_path).parent_path().string();
        if (statvfs(parent.c_str(), &vfs) != 0) return false;
        const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
        if (avail < total_bytes + (2ull << 30u)) {
            std::fprintf(stderr, "[tile-cache] Skipping build (need %.2f GiB + 2 GiB headroom, %.2f GiB free)\n",
                         double(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         double(avail) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
    }

    // 3. Create temp file and pre-size it.
    const std::string tmp_path = cache_path + ".tmp." + std::to_string(getpid());
    ScopedFd out_fd(open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
    if (out_fd.fd < 0) return false;
    auto cleanup_tmp = [&]() {
        out_fd.reset();
        unlink(tmp_path.c_str());
    };
    if (ftruncate(out_fd.fd, static_cast<off_t>(total_bytes)) != 0) {
        cleanup_tmp();
        return false;
    }

    std::fprintf(stderr, "[tile-cache] Building %.2f GiB lane-interleaved Q4 cache (%zu entries) -> %s ...\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), specs.size(), cache_path.c_str());

    // 4. Repack all entries in parallel and pwrite each into its page-aligned offset.
    std::atomic<size_t> next_job{0};
    std::atomic<bool> failed{false};
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n_threads = std::min<unsigned>(std::max<unsigned>(1u, hw > 2u ? hw - 2u : 1u),
                                                  std::min<unsigned>(8u, static_cast<unsigned>(jobs.size())));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (unsigned ti = 0; ti < n_threads; ++ti) {
        workers.emplace_back([&]() {
            std::vector<uint8_t> scratch;
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (ji >= jobs.size()) break;
                const BuildJob& job = jobs[ji];
                const TileSpec& sp = specs[job.spec_idx];
                const TileEntryRecord& rec = out_records[job.spec_idx];
                const size_t padded_nb = align_up(rec.data_nbytes, page_size);
                if (scratch.size() < padded_nb) scratch.resize(padded_nb);
                if (padded_nb > rec.data_nbytes) {
                    std::memset(scratch.data() + rec.data_nbytes, 0, padded_nb - rec.data_nbytes);
                }

                const uint8_t* w0 = reinterpret_cast<const uint8_t*>(maps[job.w0->shard_idx].ptr) + job.w0->byte_offset;
                if (sp.kind == TileKind::BF16_ALIGNED) {
                    std::memcpy(scratch.data(), w0, rec.data_nbytes);
                } else if (is_qhc_kind(sp.kind)) {
                    const uint32_t n0 = static_cast<uint32_t>(job.w0->shape[0]);
                    const uint8_t* w1 = job.w1
                        ? (reinterpret_cast<const uint8_t*>(maps[job.w1->shard_idx].ptr) + job.w1->byte_offset)
                        : nullptr;
                    const uint32_t n1 = job.w1 ? static_cast<uint32_t>(job.w1->shape[0]) : 0u;
                    if (sp.kind == TileKind::Q8_HC) {
                        TileQ4Cache::repack_q8_hc(w0, n0, w1, n1, sp.K, scratch.data());
                    } else if (sp.kind == TileKind::Q6_HC) {
                        TileQ4Cache::repack_q6_hc(w0, n0, w1, n1, sp.K, scratch.data());
                    } else {
                        TileQ4Cache::repack_q4_hc(w0, n0, w1, n1, sp.K, scratch.data());
                    }
                } else if (is_head_quant_kind(sp.kind)) {
                    const uint8_t* s0 = job.s0 ? (reinterpret_cast<const uint8_t*>(maps[job.s0->shard_idx].ptr) + job.s0->byte_offset) : nullptr;
                    const uint8_t* b0 = job.b0 ? (reinterpret_cast<const uint8_t*>(maps[job.b0->shard_idx].ptr) + job.b0->byte_offset) : nullptr;
                    if (sp.kind == TileKind::Q6_HEAD) {
                        TileQ4Cache::repack_q6_head_g32(w0, s0, b0, sp.N, sp.K, job.src_bits, job.src_gs, scratch.data());
                    } else {
                        TileQ4Cache::repack_q4_head_g32(w0, s0, b0, sp.N, sp.K, job.src_bits, job.src_gs, scratch.data());
                    }
                } else {
                    const uint8_t* s0 = reinterpret_cast<const uint8_t*>(maps[job.s0->shard_idx].ptr) + job.s0->byte_offset;
                    const uint8_t* b0 = reinterpret_cast<const uint8_t*>(maps[job.b0->shard_idx].ptr) + job.b0->byte_offset;
                    if (sp.kind == TileKind::TILE576) {
                        const uint8_t* w1 = reinterpret_cast<const uint8_t*>(maps[job.w1->shard_idx].ptr) + job.w1->byte_offset;
                        const uint8_t* s1 = reinterpret_cast<const uint8_t*>(maps[job.s1->shard_idx].ptr) + job.s1->byte_offset;
                        const uint8_t* b1 = reinterpret_cast<const uint8_t*>(maps[job.b1->shard_idx].ptr) + job.b1->byte_offset;
                        TileQ4Cache::repack_tile576(w0, s0, b0, w1, s1, b1, sp.N, sp.K, scratch.data());
                    } else if (sp.kind == TileKind::TILE320) {
                        TileQ4Cache::repack_tile320(w0, s0, b0, sp.N, sp.K, scratch.data());
                    } else {
                        TileQ4Cache::repack_tile288(w0, s0, b0, sp.N, sp.K, scratch.data());
                    }
                }

                if (!pwrite_all(out_fd.fd, scratch.data(), padded_nb, static_cast<off_t>(rec.data_offset))) {
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    }
    for (auto& th : workers) th.join();
    // Drop raw safetensors pages immediately so they do not linger in UBC alongside the new tile cache.
    maps.clear();

    if (failed.load(std::memory_order_acquire)) {
        cleanup_tmp();
        return false;
    }

    // 5. Write header + entry table, fsync, and atomically rename into place.
    std::vector<uint8_t> hdr_page(data_start, 0u);
    TileCacheHeader hdr{};
    std::memcpy(hdr.magic, magic, 16);
    hdr.version = version;
    hdr.fp_lo = fp_lo;
    hdr.fp_hi = fp_hi;
    hdr.num_entries = static_cast<uint32_t>(specs.size());
    hdr.data_start_off = static_cast<uint32_t>(data_start);
    hdr.total_file_bytes = total_bytes;
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_page.data() + sizeof(hdr), out_records.data(), out_records.size() * sizeof(TileEntryRecord));

    if (!pwrite_all(out_fd.fd, hdr_page.data(), hdr_page.size(), 0) || fsync(out_fd.fd) != 0) {
        cleanup_tmp();
        return false;
    }
    out_fd.reset();
    if (rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[tile-cache] Built %.2f GiB cache in %.2fs (%.2f GB/s)\n",
                 double(total_bytes) / (1024.0 * 1024.0 * 1024.0), secs,
                 (secs > 0.0) ? (double(total_bytes) / (secs * 1e9)) : 0.0);
    out_file_size = total_bytes;
    return true;
}

} // namespace

TileQ4Cache::~TileQ4Cache() {
    release();
}

void TileQ4Cache::release() {
    @autoreleasepool {
        ready_ = false;
        views_.clear();
        for (auto& sr : sub_ranges_) sr.mtl_buffer = nil;
        sub_ranges_.clear();
        region_.reset();
        file_size_ = 0;
        mapped_bytes_ = 0;
        cache_path_.clear();
    }
}

void TileQ4Cache::repack_tile288(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                                 uint32_t N, uint32_t K, uint8_t* dst) {
    const LaneLut& lut = lane_lut();
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = (N + 31u) >> 5u;

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = slab << 5u;
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 288u;
        for (uint32_t g = 0u; g < G; ++g) {
            uint8_t* g_dst = slab_dst + (static_cast<size_t>(g) * 4u) * 288u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint8_t* tile = g_dst + static_cast<size_t>(t) * 288u;
                const uint32_t rbase = n0 + (t << 3u);
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t r = rbase + lut.fm[lane];
                    if (r < N) {
                        const uint32_t b = lut.b[lane];
                        const size_t woff = (static_cast<size_t>(r) * KW + (g << 3u) + (b << 1u)) << 2u;
                        std::memcpy(tile + lane * 8u, w_bytes + woff, 8u);
                    } else {
                        std::memset(tile + lane * 8u, 0, 8u);
                    }
                }
                uint8_t* sb_dst = tile + 256u;
                for (uint32_t fm = 0u; fm < 8u; ++fm) {
                    const uint32_t r = rbase + fm;
                    if (r < N) {
                        const size_t soff = (static_cast<size_t>(r) * G + g) << 1u;
                        std::memcpy(sb_dst + fm * 4u + 0u, s_bytes + soff, 2u);
                        std::memcpy(sb_dst + fm * 4u + 2u, b_bytes + soff, 2u);
                    } else {
                        std::memset(sb_dst + fm * 4u, 0, 4u);
                    }
                }
            }
        }
    }
}

void TileQ4Cache::repack_tile576(const uint8_t* w0_bytes, const uint8_t* s0_bytes, const uint8_t* b0_bytes,
                                 const uint8_t* w1_bytes, const uint8_t* s1_bytes, const uint8_t* b1_bytes,
                                 uint32_t N, uint32_t K, uint8_t* dst) {
    const LaneLut& lut = lane_lut();
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint32_t n_slabs = N >> 5u;

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = slab << 5u;
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G * 4u) * 576u;
        for (uint32_t g = 0u; g < G; ++g) {
            uint8_t* g_dst = slab_dst + (static_cast<size_t>(g) * 4u) * 576u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint8_t* tile = g_dst + static_cast<size_t>(t) * 576u;
                const uint32_t rbase = n0 + (t << 3u);
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t r = rbase + lut.fm[lane];
                    const uint32_t b = lut.b[lane];
                    const size_t woff = (static_cast<size_t>(r) * KW + (g << 3u) + (b << 1u)) << 2u;
                    std::memcpy(tile + 0u   + lane * 8u, w0_bytes + woff, 8u);
                    std::memcpy(tile + 256u + lane * 8u, w1_bytes + woff, 8u);
                }
                uint8_t* sb0_dst = tile + 512u;
                uint8_t* sb1_dst = tile + 544u;
                for (uint32_t fm = 0u; fm < 8u; ++fm) {
                    const size_t soff = (static_cast<size_t>(rbase + fm) * G + g) << 1u;
                    std::memcpy(sb0_dst + fm * 4u + 0u, s0_bytes + soff, 2u);
                    std::memcpy(sb0_dst + fm * 4u + 2u, b0_bytes + soff, 2u);
                    std::memcpy(sb1_dst + fm * 4u + 0u, s1_bytes + soff, 2u);
                    std::memcpy(sb1_dst + fm * 4u + 2u, b1_bytes + soff, 2u);
                }
            }
        }
    }
}

void TileQ4Cache::repack_tile320(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                                 uint32_t N, uint32_t K, uint8_t* dst) {
    const LaneLut& lut = lane_lut();
    const uint32_t KW  = K >> 3u;
    const uint32_t G64 = K >> 6u;
    const uint32_t G32 = K >> 5u;
    const uint32_t n_slabs = (N + 31u) >> 5u;

    for (uint32_t slab = 0u; slab < n_slabs; ++slab) {
        const uint32_t n0 = slab << 5u;
        uint8_t* slab_dst = dst + (static_cast<size_t>(slab) * G64 * 4u) * 320u;
        for (uint32_t g = 0u; g < G64; ++g) {
            uint8_t* g_dst = slab_dst + (static_cast<size_t>(g) * 4u) * 320u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint8_t* tile = g_dst + static_cast<size_t>(t) * 320u;
                const uint32_t rbase = n0 + (t << 3u);
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t r = rbase + lut.fm[lane];
                    if (r < N) {
                        const uint32_t b = lut.b[lane];
                        const size_t woff = (static_cast<size_t>(r) * KW + (g << 3u) + (b << 1u)) << 2u;
                        std::memcpy(tile + lane * 8u, w_bytes + woff, 8u);
                    } else {
                        std::memset(tile + lane * 8u, 0, 8u);
                    }
                }
                uint8_t* sb_dst = tile + 256u;
                for (uint32_t fm = 0u; fm < 8u; ++fm) {
                    const uint32_t r = rbase + fm;
                    if (r < N) {
                        const size_t soff0 = (static_cast<size_t>(r) * G32 + (g << 1u)) << 1u;
                        const size_t soff1 = soff0 + 2u;
                        std::memcpy(sb_dst + (fm * 2u + 0u) * 4u + 0u, s_bytes + soff0, 2u);
                        std::memcpy(sb_dst + (fm * 2u + 0u) * 4u + 2u, b_bytes + soff0, 2u);
                        std::memcpy(sb_dst + (fm * 2u + 1u) * 4u + 0u, s_bytes + soff1, 2u);
                        std::memcpy(sb_dst + (fm * 2u + 1u) * 4u + 2u, b_bytes + soff1, 2u);
                    } else {
                        std::memset(sb_dst + (fm * 2u) * 4u, 0, 8u);
                    }
                }
            }
        }
    }
}

void TileQ4Cache::repack_q8_hc(const uint8_t* w0_bf16, uint32_t N0,
                               const uint8_t* w1_bf16, uint32_t N1,
                               uint32_t K, uint8_t* dst) {
    const uint32_t N = N0 + N1;
    const uint32_t n_sb = K >> 8u;

    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(w0_bf16);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(w1_bf16);

    auto bf16_to_f32 = [](uint16_t b) noexcept -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t* rp = (r < N0) ? (p0 + static_cast<size_t>(r) * K)
                                      : (p1 + static_cast<size_t>(r - N0) * K);
        uint8_t* row_dst = dst + static_cast<size_t>(r) * n_sb * 320ull;
        for (uint32_t s = 0u; s < n_sb; ++s) {
            uint8_t* blk = row_dst + static_cast<size_t>(s) * 320ull;
            uint8_t* q_blk = blk;
            __fp16* sb_blk = reinterpret_cast<__fp16*>(blk + 256ull);
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint16_t* grp = rp + static_cast<size_t>(s) * 256u + static_cast<size_t>(g) * 16u;
                float vals[16];
                float lo = bf16_to_f32(grp[0]);
                float hi = lo;
                vals[0] = lo;
                for (uint32_t i = 1u; i < 16u; ++i) {
                    const float v = bf16_to_f32(grp[i]);
                    vals[i] = v;
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                const __fp16 bi_h0 = static_cast<__fp16>(lo);
                float bi_q = static_cast<float>(bi_h0);
                const float span = hi - bi_q;
                __fp16 sc_h = static_cast<__fp16>((span > 0.0f) ? (span / 255.0f) : 0.0f);
                __fp16 bi_h = bi_h0;
                float sc_q = static_cast<float>(sc_h);
                if (span > 0.0f && sc_q == 0.0f) {
                    const uint16_t min_sub = 1u;
                    std::memcpy(&sc_h, &min_sub, sizeof(sc_h));
                    sc_q = static_cast<float>(sc_h);
                }
                uint8_t* q_dst = q_blk + static_cast<size_t>(g) * 16u;
                auto quantize_16 = [&](float sc_v, float bi_v) {
                    const float inv = (sc_v > 0.0f) ? (1.0f / sc_v) : 0.0f;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const long qi = std::lrintf((vals[i] - bi_v) * inv);
                        q_dst[i] = static_cast<uint8_t>(std::clamp<long>(qi, 0L, 255L));
                    }
                };
                quantize_16(sc_q, bi_q);
                // 2-step OLS refinement of FP16 (scale, bias): +0.6 dB SNR (~48.3 dB) at zero inference cost.
                if (sc_q > 0.0f) {
                    float wm = 0.0f;
                    for (uint32_t i = 0u; i < 16u; ++i) wm += vals[i];
                    wm *= (1.0f / 16.0f);
                    for (int it = 0; it < 2; ++it) {
                        float qm = 0.0f;
                        for (uint32_t i = 0u; i < 16u; ++i) qm += static_cast<float>(q_dst[i]);
                        qm *= (1.0f / 16.0f);
                        float num = 0.0f, den = 0.0f;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const float qd = static_cast<float>(q_dst[i]) - qm;
                            num += qd * (vals[i] - wm);
                            den += qd * qd;
                        }
                        if (den <= 0.0f) break;
                        const float sc_opt = num / den;
                        const float bi_opt = wm - sc_opt * qm;
                        const __fp16 sc_c = static_cast<__fp16>(sc_opt);
                        const __fp16 bi_c = static_cast<__fp16>(bi_opt);
                        const float sc_cf = static_cast<float>(sc_c);
                        if (!(sc_cf > 0.0f) || !std::isfinite(sc_cf) || !std::isfinite(static_cast<float>(bi_c))) break;
                        sc_h = sc_c; bi_h = bi_c;
                        sc_q = sc_cf; bi_q = static_cast<float>(bi_c);
                        quantize_16(sc_q, bi_q);
                    }
                }
                sb_blk[g * 2u + 0u] = sc_h;
                sb_blk[g * 2u + 1u] = bi_h;
            }
        }
    }
}

namespace {

inline void quantize_g16_ols_hc(const uint16_t* grp, uint32_t maxq, int ols_iters,
                                uint8_t q_out[16], __fp16& sc_out, __fp16& bi_out) noexcept {
    auto bf16_to_f32 = [](uint16_t b) noexcept -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    float vals[16];
    float lo = bf16_to_f32(grp[0]);
    float hi = lo;
    vals[0] = lo;
    for (uint32_t i = 1u; i < 16u; ++i) {
        const float v = bf16_to_f32(grp[i]);
        vals[i] = v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    const __fp16 bi_h0 = static_cast<__fp16>(lo);
    float bi_q = static_cast<float>(bi_h0);
    const float span = hi - bi_q;
    __fp16 sc_h = static_cast<__fp16>((span > 0.0f) ? (span / static_cast<float>(maxq)) : 0.0f);
    __fp16 bi_h = bi_h0;
    float sc_q = static_cast<float>(sc_h);
    if (span > 0.0f && sc_q == 0.0f) {
        const uint16_t min_sub = 1u;
        std::memcpy(&sc_h, &min_sub, sizeof(sc_h));
        sc_q = static_cast<float>(sc_h);
    }
    auto quantize_16 = [&](float sc_v, float bi_v) {
        const float inv = (sc_v > 0.0f) ? (1.0f / sc_v) : 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const long qi = std::lrintf((vals[i] - bi_v) * inv);
            q_out[i] = static_cast<uint8_t>(std::clamp<long>(qi, 0L, static_cast<long>(maxq)));
        }
    };
    quantize_16(sc_q, bi_q);
    if (sc_q > 0.0f) {
        float wm = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) wm += vals[i];
        wm *= (1.0f / 16.0f);
        for (int it = 0; it < ols_iters; ++it) {
            float qm = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) qm += static_cast<float>(q_out[i]);
            qm *= (1.0f / 16.0f);
            float num = 0.0f, den = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float qd = static_cast<float>(q_out[i]) - qm;
                num += qd * (vals[i] - wm);
                den += qd * qd;
            }
            if (den <= 0.0f) break;
            const float sc_opt = num / den;
            const float bi_opt = wm - sc_opt * qm;
            const __fp16 sc_c = static_cast<__fp16>(sc_opt);
            const __fp16 bi_c = static_cast<__fp16>(bi_opt);
            const float sc_cf = static_cast<float>(sc_c);
            if (!(sc_cf > 0.0f) || !std::isfinite(sc_cf) || !std::isfinite(static_cast<float>(bi_c))) break;
            sc_h = sc_c; bi_h = bi_c;
            sc_q = sc_cf; bi_q = static_cast<float>(bi_c);
            quantize_16(sc_q, bi_q);
        }
    }
    sc_out = sc_h;
    bi_out = bi_h;
}

} // namespace

void TileQ4Cache::repack_q6_hc(const uint8_t* w0_bf16, uint32_t N0,
                               const uint8_t* w1_bf16, uint32_t N1,
                               uint32_t K, uint8_t* dst) {
    // Interleaved 16B-per-g16 superblock layout (16 groups * 16B = 256B per 256 weights):
    // Each 16-weight group q is ONE 128-bit uint4 load:
    //   v.x: lo4 of weights 0..7   (0..3 in lo16, 4..7 in hi16 -> half2 pairs (0,4),(1,5),(2,6),(3,7))
    //   v.y: lo4 of weights 8..15  (8..11 in lo16, 12..15 in hi16 -> half2 pairs (8,12),(9,13),(10,14),(11,15))
    //   v.z: hi2 of weights 0..15 pre-paired for half2:
    //        (0..3 -> bits 0..7, 8..11 -> bits 8..15, 4..7 -> bits 16..23, 12..15 -> bits 24..31)
    //   v.w: FP16 (scale, bias) packed as half2.
    const uint32_t N = N0 + N1;
    const uint32_t n_sb = K >> 8u;
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(w0_bf16);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(w1_bf16);

    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t* rp = (r < N0) ? (p0 + static_cast<size_t>(r) * K)
                                      : (p1 + static_cast<size_t>(r - N0) * K);
        uint8_t* row_dst = dst + static_cast<size_t>(r) * n_sb * 256ull;
        for (uint32_t s = 0u; s < n_sb; ++s) {
            uint32_t* blk_u32 = reinterpret_cast<uint32_t*>(row_dst + static_cast<size_t>(s) * 256ull);
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint16_t* grp = rp + static_cast<size_t>(s) * 256u + static_cast<size_t>(g) * 16u;
                uint8_t q[16];
                __fp16 sc_h = 0, bi_h = 0;
                quantize_g16_ols_hc(grp, 63u, 3, q, sc_h, bi_h);
                uint32_t lo0 = 0u, lo1 = 0u, hi2 = 0u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    lo0 |= static_cast<uint32_t>(q[i] & 0xFu) << (4u * i);
                    lo1 |= static_cast<uint32_t>(q[8u + i] & 0xFu) << (4u * i);
                }
                for (uint32_t i = 0u; i < 4u; ++i) {
                    hi2 |= static_cast<uint32_t>((q[i]       >> 4u) & 0x3u) << (2u * i);
                    hi2 |= static_cast<uint32_t>((q[8u + i]  >> 4u) & 0x3u) << (8u + 2u * i);
                    hi2 |= static_cast<uint32_t>((q[4u + i]  >> 4u) & 0x3u) << (16u + 2u * i);
                    hi2 |= static_cast<uint32_t>((q[12u + i] >> 4u) & 0x3u) << (24u + 2u * i);
                }
                uint16_t sb16[2];
                std::memcpy(&sb16[0], &sc_h, 2u);
                std::memcpy(&sb16[1], &bi_h, 2u);
                uint32_t sb_u32 = 0u;
                std::memcpy(&sb_u32, sb16, 4u);
                blk_u32[g * 4u + 0u] = lo0;
                blk_u32[g * 4u + 1u] = lo1;
                blk_u32[g * 4u + 2u] = hi2;
                blk_u32[g * 4u + 3u] = sb_u32;
            }
        }
    }
}

void TileQ4Cache::repack_q4_hc(const uint8_t* w0_bf16, uint32_t N0,
                               const uint8_t* w1_bf16, uint32_t N1,
                               uint32_t K, uint8_t* dst) {
    const uint32_t N = N0 + N1;
    const uint32_t n_sb = K >> 8u;
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(w0_bf16);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(w1_bf16);

    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t* rp = (r < N0) ? (p0 + static_cast<size_t>(r) * K)
                                      : (p1 + static_cast<size_t>(r - N0) * K);
        uint8_t* row_dst = dst + static_cast<size_t>(r) * n_sb * 192ull;
        for (uint32_t s = 0u; s < n_sb; ++s) {
            uint8_t* blk = row_dst + static_cast<size_t>(s) * 192ull;
            uint32_t* lo4_blk = reinterpret_cast<uint32_t*>(blk);
            __fp16* sb_blk = reinterpret_cast<__fp16*>(blk + 128ull);
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint16_t* grp = rp + static_cast<size_t>(s) * 256u + static_cast<size_t>(g) * 16u;
                uint8_t q[16];
                __fp16 sc_h = 0, bi_h = 0;
                quantize_g16_ols_hc(grp, 15u, 4, q, sc_h, bi_h);
                uint32_t lo0 = 0u, lo1 = 0u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    lo0 |= static_cast<uint32_t>(q[i] & 0xFu) << (4u * i);
                    lo1 |= static_cast<uint32_t>(q[8u + i] & 0xFu) << (4u * i);
                }
                lo4_blk[g * 2u + 0u] = lo0;
                lo4_blk[g * 2u + 1u] = lo1;
                sb_blk[g * 2u + 0u] = sc_h;
                sb_blk[g * 2u + 1u] = bi_h;
            }
        }
    }
}

bool TileQ4Cache::open_or_build(id device_id, const std::string& model_dir,
                                const std::vector<TileSpec>& specs, bool prefetch_now) {
    release();
    if (specs.empty()) return false;
    if (const char* no_tc = std::getenv("MOMETAL_NO_TILE_CACHE"); no_tc != nullptr && std::string(no_tc) == "1") {
        return false;
    }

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

    const bool use_v4 = specs_need_v4(specs);
    const bool use_v3 = !use_v4 && specs_need_v3(specs);
    const bool use_v2 = !use_v4 && !use_v3 && specs_need_v2(specs);
    const char* magic = use_v4 ? kTileCacheMagicV4 : (use_v3 ? kTileCacheMagicV3 : (use_v2 ? kTileCacheMagicV2 : kTileCacheMagicV1));
    const uint64_t version = use_v4 ? kTileCacheVersionV4 : (use_v3 ? kTileCacheVersionV3 : (use_v2 ? kTileCacheVersionV2 : kTileCacheVersionV1));

    uint64_t fp_lo = 0, fp_hi = 0;
    std::string hex16;
    compute_fingerprint(shards, specs, magic, version, fp_lo, fp_hi, hex16);

    const std::string path = cache_dir + (use_v4 ? "/tileq4_qhc_" : (use_v3 ? "/tileq4_q8hc_" : (use_v2 ? "/tileq4_t320_" : "/tileq4_"))) + hex16 + ".bin";
    const std::string lock_path = path + ".lock";
    const size_t page_size = static_cast<size_t>(getpagesize());

    std::vector<TileEntryRecord> records;
    size_t fsz = 0;

    // Fast path: check existing cache without locking first; if missing/stale, take flock and double-check.
    bool valid = validate_existing_cache(path, magic, version, fp_lo, fp_hi, specs, page_size, records, fsz);
    if (!valid) {
        ScopedFd lfd(open(lock_path.c_str(), O_RDWR | O_CREAT, 0644));
        if (lfd.fd < 0) return false;
        if (flock(lfd.fd, LOCK_EX) != 0) return false;
        valid = validate_existing_cache(path, magic, version, fp_lo, fp_hi, specs, page_size, records, fsz);
        if (!valid) {
            valid = build_cache_file(path, magic, version, shards, specs, fp_lo, fp_hi, page_size, records, fsz);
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

        if (prefetch_now) {
            advise_tile_readahead(fd.fd, fsz, device);
        }

        const size_t raw_max = static_cast<size_t>([device maxBufferLength]);
        const size_t max_buf = (raw_max >= page_size) ? (raw_max & ~(page_size - 1u)) : raw_max;

        // Partition entries into contiguous page-aligned Metal sub-ranges <= maxBufferLength.
        size_t cur_lo = records[0].data_offset;
        size_t cur_hi = align_up(records[0].data_offset + records[0].data_nbytes, page_size);
        std::vector<std::pair<size_t, size_t>> ranges;
        for (size_t i = 1; i < records.size(); ++i) {
            const size_t r_lo = records[i].data_offset;
            const size_t r_hi = align_up(records[i].data_offset + records[i].data_nbytes, page_size);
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
            id<MTLBuffer> buf = make_nocopy_tile_buffer(device, region, r_lo, r_len);
            if (buf == nil) {
                release();
                return false;
            }
            sub_ranges_.push_back(MappedSubRange{r_lo, r_len, buf});
            tot_mapped += r_len;
        }

        views_.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& r = records[i];
            size_t sr_idx = 0;
            while (sr_idx < sub_ranges_.size() &&
                   !(r.data_offset >= sub_ranges_[sr_idx].offset &&
                     r.data_offset + r.data_nbytes <= sub_ranges_[sr_idx].offset + sub_ranges_[sr_idx].length)) {
                ++sr_idx;
            }
            if (sr_idx >= sub_ranges_.size()) {
                release();
                return false;
            }
            TensorView tv;
            tv.buffer   = sub_ranges_[sr_idx].mtl_buffer;
            tv.offset   = r.data_offset - sub_ranges_[sr_idx].offset;
            tv.nbytes   = r.data_nbytes;
            tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + r.data_offset;
            tv.dtype    = (specs[i].kind == TileKind::BF16_ALIGNED) ? DType::BF16 : DType::U8;
            tv.shape    = {static_cast<int64_t>(r.N), static_cast<int64_t>(r.K)};
            views_.emplace(specs[i].key, std::move(tv));
        }

        region_       = std::move(region);
        file_size_    = fsz;
        mapped_bytes_ = tot_mapped;
        cache_path_   = path;
        ready_        = true;
    }

    std::fprintf(stderr, "[tile-cache] Active MAP_SHARED cache: %.2f GiB (%zu entries, %zu MTLBuffer%s)\n",
                 double(mapped_bytes_) / (1024.0 * 1024.0 * 1024.0), views_.size(),
                 sub_ranges_.size(), sub_ranges_.size() == 1 ? "" : "s");
    return true;
}

TensorView TileQ4Cache::get(const std::string& key) const {
    auto it = views_.find(key);
    if (it == views_.end()) {
        throw std::runtime_error("TileQ4Cache: missing key '" + key + "'");
    }
    return it->second;
}

std::vector<id> TileQ4Cache::mtl_buffers() const {
    std::vector<id> out;
    out.reserve(sub_ranges_.size());
    for (const auto& sr : sub_ranges_) {
        if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
    }
    return out;
}

namespace {

inline float tc_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t tc_f32_to_bf16(float x) noexcept {
    if (!std::isfinite(x)) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t r = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + r) >> 16u);
}

inline void dequant_head_row_f32(const uint8_t* w_src, const uint8_t* s_src, const uint8_t* b_src,
                                 uint32_t row, uint32_t K, uint32_t src_bits, uint32_t src_gs, float* dst) noexcept {
    if (src_bits == 16u) {
        const uint8_t* rp = w_src + static_cast<size_t>(row) * K * 2ull;
        for (uint32_t k = 0u; k < K; ++k) {
            uint16_t h = 0u;
            std::memcpy(&h, rp + k * 2u, 2u);
            dst[k] = tc_bf16_to_f32(h);
        }
        return;
    }
    const uint32_t ng = K / src_gs;
    const uint32_t per_word = 32u / src_bits;
    const uint32_t wpg = src_gs / per_word;
    const uint32_t row_words = K / per_word;
    const uint32_t mask = (1u << src_bits) - 1u;
    const uint8_t* wr = w_src + static_cast<size_t>(row) * row_words * 4ull;
    const uint8_t* sr = s_src + static_cast<size_t>(row) * ng * 2ull;
    const uint8_t* br = b_src + static_cast<size_t>(row) * ng * 2ull;
    for (uint32_t g = 0u; g < ng; ++g) {
        uint16_t sh = 0u, bh = 0u;
        std::memcpy(&sh, sr + g * 2u, 2u);
        std::memcpy(&bh, br + g * 2u, 2u);
        const float sc = tc_bf16_to_f32(sh), bi = tc_bf16_to_f32(bh);
        float* dg = dst + g * src_gs;
        for (uint32_t wi = 0u; wi < wpg; ++wi) {
            uint32_t wd = 0u;
            std::memcpy(&wd, wr + (g * wpg + wi) * 4u, 4u);
            for (uint32_t k = 0u; k < per_word; ++k) {
                dg[wi * per_word + k] = static_cast<float>((wd >> (k * src_bits)) & mask) * sc + bi;
            }
        }
    }
}

inline void quantize_g32_ols_f16(const float vals[32], uint32_t maxq, int ols_iters,
                                 uint8_t q_out[32], __fp16& sc_out, __fp16& bi_out) noexcept {
    float lo = vals[0], hi = vals[0], wm = vals[0];
    for (uint32_t i = 1u; i < 32u; ++i) {
        const float v = vals[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        wm += v;
    }
    wm *= (1.0f / 32.0f);
    __fp16 bi_h = static_cast<__fp16>(lo);
    float bi_q = static_cast<float>(bi_h);
    const float span = hi - bi_q;
    __fp16 sc_h = static_cast<__fp16>((span > 0.0f) ? (span / float(maxq)) : 0.0f);
    float sc_q = static_cast<float>(sc_h);
    if (span > 0.0f && sc_q == 0.0f) {
        const uint16_t min_sub = 1u;
        std::memcpy(&sc_h, &min_sub, 2u);
        sc_q = static_cast<float>(sc_h);
    }
    auto assign_q = [&](float sc_v, float bi_v) {
        const float inv = (sc_v > 0.0f) ? (1.0f / sc_v) : 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const long qi = std::lrintf((vals[i] - bi_v) * inv);
            q_out[i] = static_cast<uint8_t>(std::clamp<long>(qi, 0L, static_cast<long>(maxq)));
        }
    };
    assign_q(sc_q, bi_q);
    if (sc_q > 0.0f) {
        for (int it = 0; it < ols_iters; ++it) {
            float qm = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) qm += static_cast<float>(q_out[i]);
            qm *= (1.0f / 32.0f);
            float num = 0.0f, den = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float qd = static_cast<float>(q_out[i]) - qm;
                num += qd * (vals[i] - wm);
                den += qd * qd;
            }
            if (den <= 0.0f) break;
            const float sc_opt = num / den;
            const float bi_opt = wm - sc_opt * qm;
            const __fp16 sc_c = static_cast<__fp16>(sc_opt);
            const __fp16 bi_c = static_cast<__fp16>(bi_opt);
            const float sc_cf = static_cast<float>(sc_c);
            if (!(sc_cf > 0.0f) || !std::isfinite(sc_cf) || !std::isfinite(static_cast<float>(bi_c))) break;
            sc_h = sc_c; bi_h = bi_c;
            sc_q = sc_cf; bi_q = static_cast<float>(bi_c);
            assign_q(sc_q, bi_q);
        }
    }
    sc_out = sc_h;
    bi_out = bi_h;
}

inline void quantize_g32_ols_bf16(const float vals[32], uint32_t maxq, int ols_iters,
                                  uint8_t q_out[32], uint16_t& sc_bf, uint16_t& bi_bf) noexcept {
    float lo = vals[0], hi = vals[0], wm = vals[0];
    for (uint32_t i = 1u; i < 32u; ++i) {
        const float v = vals[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        wm += v;
    }
    wm *= (1.0f / 32.0f);
    uint16_t bi_h = tc_f32_to_bf16(lo);
    float bi_q = tc_bf16_to_f32(bi_h);
    const float span = hi - bi_q;
    uint16_t sc_h = tc_f32_to_bf16((span > 0.0f) ? (span / float(maxq)) : 0.0f);
    float sc_q = tc_bf16_to_f32(sc_h);
    auto assign_q = [&](float sc_v, float bi_v) {
        const float inv = (sc_v > 0.0f) ? (1.0f / sc_v) : 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const long qi = std::lrintf((vals[i] - bi_v) * inv);
            q_out[i] = static_cast<uint8_t>(std::clamp<long>(qi, 0L, static_cast<long>(maxq)));
        }
    };
    assign_q(sc_q, bi_q);
    if (sc_q > 0.0f) {
        for (int it = 0; it < ols_iters; ++it) {
            float qm = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) qm += static_cast<float>(q_out[i]);
            qm *= (1.0f / 32.0f);
            float num = 0.0f, den = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float qd = static_cast<float>(q_out[i]) - qm;
                num += qd * (vals[i] - wm);
                den += qd * qd;
            }
            if (den <= 0.0f) break;
            const float sc_opt = num / den;
            const float bi_opt = wm - sc_opt * qm;
            const uint16_t sc_c = tc_f32_to_bf16(sc_opt);
            const uint16_t bi_c = tc_f32_to_bf16(bi_opt);
            const float sc_cf = tc_bf16_to_f32(sc_c);
            if (!(sc_cf > 0.0f) || !std::isfinite(sc_cf) || !std::isfinite(tc_bf16_to_f32(bi_c))) break;
            sc_h = sc_c; bi_h = bi_c;
            sc_q = sc_cf; bi_q = tc_bf16_to_f32(bi_c);
            assign_q(sc_q, bi_q);
        }
    }
    sc_bf = sc_h;
    bi_bf = bi_h;
}

} // namespace

void TileQ4Cache::repack_q6_head_g32(const uint8_t* w_src, const uint8_t* s_src, const uint8_t* b_src,
                                     uint32_t N, uint32_t K, uint32_t src_bits, uint32_t src_gs, uint8_t* dst) {
    // 224B per 256 weights: bytes 0..127 = 8x uint4 lo4, bytes 128..191 = 8x uint2 hi2_paired, bytes 192..223 = 8x half2 sb.
    const uint32_t n_sb = K >> 8u;
    auto run_rows = [&](uint32_t r0, uint32_t r1) {
        std::vector<float> row_f(K);
        for (uint32_t r = r0; r < r1; ++r) {
            dequant_head_row_f32(w_src, s_src, b_src, r, K, src_bits, src_gs, row_f.data());
            uint8_t* row_dst = dst + static_cast<size_t>(r) * n_sb * 224ull;
            for (uint32_t s = 0u; s < n_sb; ++s) {
                uint8_t* blk = row_dst + static_cast<size_t>(s) * 224ull;
                uint32_t* lo4_blk = reinterpret_cast<uint32_t*>(blk + 0ull);
                uint32_t* hi2_blk = reinterpret_cast<uint32_t*>(blk + 128ull);
                __fp16*   sb_blk  = reinterpret_cast<__fp16*>(blk + 192ull);
                for (uint32_t g = 0u; g < 8u; ++g) {
                    uint8_t q[32];
                    __fp16 sc_h = 0, bi_h = 0;
                    quantize_g32_ols_f16(row_f.data() + s * 256u + g * 32u, 63u, 3, q, sc_h, bi_h);
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        uint32_t lo = 0u;
                        for (uint32_t i = 0u; i < 8u; ++i) lo |= static_cast<uint32_t>(q[w * 8u + i] & 0xFu) << (4u * i);
                        lo4_blk[g * 4u + w] = lo;
                    }
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        const uint8_t* qh = q + h * 16u;
                        uint32_t hi2 = 0u;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            hi2 |= static_cast<uint32_t>((qh[i]       >> 4u) & 0x3u) << (2u * i);
                            hi2 |= static_cast<uint32_t>((qh[8u + i]  >> 4u) & 0x3u) << (8u + 2u * i);
                            hi2 |= static_cast<uint32_t>((qh[4u + i]  >> 4u) & 0x3u) << (16u + 2u * i);
                            hi2 |= static_cast<uint32_t>((qh[12u + i] >> 4u) & 0x3u) << (24u + 2u * i);
                        }
                        hi2_blk[g * 2u + h] = hi2;
                    }
                    sb_blk[g * 2u + 0u] = sc_h;
                    sb_blk[g * 2u + 1u] = bi_h;
                }
            }
        }
    };
    const unsigned nt = (N >= 4096u) ? std::max(1u, std::min<unsigned>(8u, std::thread::hardware_concurrency())) : 1u;
    if (nt <= 1u) {
        run_rows(0u, N);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (unsigned t = 0u; t < nt; ++t) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(N) * t) / nt);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(N) * (t + 1u)) / nt);
        threads.emplace_back(run_rows, r0, r1);
    }
    for (auto& th : threads) th.join();
}

void TileQ4Cache::repack_q4_head_g32(const uint8_t* w_src, const uint8_t* s_src, const uint8_t* b_src,
                                     uint32_t N, uint32_t K, uint32_t src_bits, uint32_t src_gs, uint8_t* dst) {
    size_t w_off, w_nb, s_off, s_nb, b_off, b_nb, tot;
    q4_head_g32_layout(N, K, w_off, w_nb, s_off, s_nb, b_off, b_nb, tot);
    uint32_t* w_dst = reinterpret_cast<uint32_t*>(dst + w_off);
    uint16_t* s_dst = reinterpret_cast<uint16_t*>(dst + s_off);
    uint16_t* b_dst = reinterpret_cast<uint16_t*>(dst + b_off);
    const uint32_t ng = K >> 5u;
    const uint32_t row_words = K >> 3u;
    auto run_rows = [&](uint32_t r0, uint32_t r1) {
        std::vector<float> row_f(K);
        for (uint32_t r = r0; r < r1; ++r) {
            dequant_head_row_f32(w_src, s_src, b_src, r, K, src_bits, src_gs, row_f.data());
            uint32_t* wr = w_dst + static_cast<size_t>(r) * row_words;
            uint16_t* sr = s_dst + static_cast<size_t>(r) * ng;
            uint16_t* br = b_dst + static_cast<size_t>(r) * ng;
            for (uint32_t g = 0u; g < ng; ++g) {
                uint8_t q[32];
                uint16_t sc_bf = 0u, bi_bf = 0u;
                quantize_g32_ols_bf16(row_f.data() + g * 32u, 15u, 3, q, sc_bf, bi_bf);
                sr[g] = sc_bf;
                br[g] = bi_bf;
                for (uint32_t w = 0u; w < 4u; ++w) {
                    uint32_t u = 0u;
                    for (uint32_t i = 0u; i < 8u; ++i) u |= static_cast<uint32_t>(q[w * 8u + i] & 0xFu) << (4u * i);
                    wr[g * 4u + w] = u;
                }
            }
        }
    };
    const unsigned nt = (N >= 4096u) ? std::max(1u, std::min<unsigned>(8u, std::thread::hardware_concurrency())) : 1u;
    if (nt <= 1u) {
        run_rows(0u, N);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (unsigned t = 0u; t < nt; ++t) {
        const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(N) * t) / nt);
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(N) * (t + 1u)) / nt);
        threads.emplace_back(run_rows, r0, r1);
    }
    for (auto& th : threads) th.join();
}

std::string TileQ4Cache::detect_key_prefix(const std::string& model_dir, const std::string& suffix,
                                           const std::vector<std::string>& candidates) {
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    if (fs::exists(index_path)) {
        try {
            Json idx = parse_json(read_file_to_string(index_path));
            if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                const auto& wm = idx["weight_map"];
                for (const auto& c : candidates) {
                    if (wm.contains(c + suffix)) return c;
                }
            }
        } catch (...) {}
    }
    const std::vector<std::string> shards = list_model_shards(model_dir);
    for (const auto& sp : shards) {
        ScopedFd fd(open(sp.c_str(), O_RDONLY));
        if (fd.fd < 0) continue;
        uint64_t hdr_len = 0;
        if (pread(fd.fd, &hdr_len, sizeof(hdr_len), 0) != static_cast<ssize_t>(sizeof(hdr_len))) continue;
        if (hdr_len == 0u || hdr_len > kMaxHeaderBytes) continue;
        std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
        if (pread(fd.fd, hdr_str.data(), static_cast<size_t>(hdr_len), 8) != static_cast<ssize_t>(hdr_len)) continue;
        try {
            Json hdr = parse_json(hdr_str);
            if (!hdr.is_object()) continue;
            for (const auto& c : candidates) {
                if (hdr.contains(c + suffix)) return c;
            }
        } catch (...) {}
    }
    return "";
}

} // namespace mi
