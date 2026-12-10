// Qwen4 n-gram per-layer embedding (layers.py PLELayer and NGramEmbedding). See qwen4_parts.hpp for the contract and
// kgen_ple.hpp for the kernels and the hash.
//
// prepare() runs on the CPU: it hashes the n-grams of the next M tokens (PleHash, bit-exact with the reference's int64
// arithmetic), reads their rows from the 16 Q4 tables through CpuMmapQ4Weight (CPU mmap, never a Metal buffer, so the
// ~11.5 GB of tables are never wired), dequantizes them and writes them as FP16 into one of two shared staging buffers.
// encode() records: key = key_proj(emb) and value = value_proj(emb) (FP32 out), the gate kernel (three RMSNorms and the
// sigmoid gate per stream; the conv input overwrites key), and the conv kernel (dilated depthwise conv over the conv
// state and the M new rows, h += gated + silu(conv), and the new conv state into the other of two state buffers).
//
// On a cold page cache each row costs three page faults (weight, scales, biases). When a gather task sees its first
// hard fault it asks the kernel to read the pages of its remaining rows (madvise MADV_WILLNEED on a second read-only
// CPU mapping of the shard files, TableReadahead), so those reads are in flight at once; after a prepare that met a
// cold row, the next one advises all its rows before reading. MOMETAL_PLE_NO_READAHEAD turns this off.
#include "qwen4_parts.hpp"

#include "embedded_metallib.hpp"
#include "json.hpp"
#include "memory_governor.hpp"
#include "qwen4_ple_hash.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace q4m {

namespace {

constexpr uint32_t PLE_GATE_TG = 256u;
constexpr uint32_t PLE_CONV_TG = 256u;
enum PleRole : int {
    PL_KEY1 = 0, PL_KEY2, PL_KEY3, PL_KEY4, PL_KEY8, PL_KEYT,
    PL_VAL1, PL_VAL2, PL_VAL3, PL_VAL4, PL_VAL8, PL_VALT,
    PL_GATE, PL_CONV, PL_CONV_TREE, PL_CONV_COMMIT_PATH, PL_COUNT
};

struct QmmParamsHost { uint32_t M, N, K, add_residual; };
struct PleRtHost { uint32_t M; float eps; uint32_t state_valid; uint32_t pad; };
struct PleTreeRtHost {
    uint32_t M;
    float eps;
    uint32_t state_valid;
    uint32_t dil;
    uint32_t keep;
    uint32_t pad0, pad1, pad2;
    int32_t  parent[32];
    uint32_t path[32];
};

id<MTLComputePipelineState> ple_tfc_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
    const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
    uint32_t imm_mask = 0u) {
    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_ple", lib, name, u32_consts, bool_consts,
        mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
}

// A small float tensor (BF16, F16 or F32) read through its host pointer as n floats.
std::vector<float> read_f32(const mi::TensorView& t, size_t n, const std::string& what) {
    if (!t.host_ptr) throw std::runtime_error("Ple: " + what + " has no host pointer");
    if (static_cast<size_t>(t.numel()) != n) throw std::runtime_error("Ple: " + what + " has " + std::to_string(t.numel()) +
                                                                      " elements, expected " + std::to_string(n));
    std::vector<float> out(n);
    const uint8_t* p = t.host_ptr;
    for (size_t i = 0; i < n; ++i) {
        if (t.dtype == mi::DType::BF16) {
            uint16_t b;
            std::memcpy(&b, p + 2 * i, 2);
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            std::memcpy(&out[i], &u, 4);
        } else if (t.dtype == mi::DType::F16) {
            __fp16 h;
            std::memcpy(&h, p + 2 * i, 2);
            out[i] = static_cast<float>(h);
        } else if (t.dtype == mi::DType::F32) {
            std::memcpy(&out[i], p + 4 * i, 4);
        } else {
            throw std::runtime_error("Ple: " + what + ": expected a BF16, F16 or F32 tensor");
        }
    }
    return out;
}

// Read-only CPU mappings of the shards that hold the n-gram tables, used only to issue madvise(MADV_WILLNEED) for the
// pages of the rows a gather is about to read. No Metal buffer, no wiring: the pages land in the page cache, where
// CpuMmapQ4Weight's own mapping finds them. Any failure to locate a table leaves it disabled (the gather still works).
class TableReadahead {
public:
    TableReadahead() = default;
    TableReadahead(const TableReadahead&) = delete;
    TableReadahead& operator=(const TableReadahead&) = delete;
    ~TableReadahead() { close(); }

    bool open(const std::string& model_dir, const std::string& table_prefix, uint32_t heads, uint32_t row_dim) {
        close();
        try {
            page_ = static_cast<size_t>(getpagesize());
            std::ifstream f(model_dir + "/model.safetensors.index.json", std::ios::binary);
            if (!f) return false;
            std::stringstream ss;
            ss << f.rdbuf();
            const mi::Json idx = mi::JsonParser(ss.str()).parse();
            struct MappedFile { const uint8_t* data = nullptr; size_t data_bytes = 0; mi::Json hdr; };
            std::map<std::string, MappedFile> files;   // path -> (data start, data size, header)
            const char* sfx[3] = {".weight", ".scales", ".biases"};
            for (uint32_t h = 0; h < heads; ++h) {
                std::array<Part, 3> parts{};
                for (int k = 0; k < 3; ++k) {
                    const std::string key = table_prefix + std::to_string(h) + sfx[k];
                    const std::string& fname = idx["weight_map"][key].as_string();
                    if (fname.empty() || fname.find('/') != std::string::npos || fname.find("..") != std::string::npos) { close(); return false; }
                    const std::string path = model_dir + "/" + fname;
                    auto it = files.find(path);
                    if (it == files.end()) {
                        const int fd = ::open(path.c_str(), O_RDONLY);
                        if (fd < 0) { close(); return false; }
                        struct stat st{};
                        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) { ::close(fd); close(); return false; }
                        const size_t fsz = static_cast<size_t>(st.st_size);
                        void* p = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
                        ::close(fd);
                        if (p == MAP_FAILED) { close(); return false; }
                        struct UnmapGuard { void* ptr; size_t sz; ~UnmapGuard() { if (ptr) munmap(ptr, sz); } } ug{p, fsz};
                        madvise(p, fsz, MADV_RANDOM);
                        maps_.emplace_back(p, fsz);
                        ug.ptr = nullptr;
                        uint64_t hlen = 0;
                        std::memcpy(&hlen, p, 8);
                        if (hlen > static_cast<uint64_t>(fsz) - 8) { close(); return false; }
                        const uint8_t* data = static_cast<const uint8_t*>(p) + 8 + hlen;
                        const size_t data_bytes = fsz - 8u - static_cast<size_t>(hlen);
                        it = files.emplace(path, MappedFile{data, data_bytes,
                                                            mi::JsonParser(std::string_view(static_cast<const char*>(p) + 8, hlen)).parse()}).first;
                    }
                    const mi::Json& t = it->second.hdr[key];
                    const int64_t a = t["data_offsets"][0].as_int(-1), b = t["data_offsets"][1].as_int(-1);
                    const int64_t cols_on_disk = (t["shape"].is_array() && t["shape"].as_array().size() >= 2u)
                                                     ? t["shape"][1].as_int(0)
                                                     : 0;
                    const size_t rb = (k == 0) ? (cols_on_disk > 0 ? static_cast<size_t>(cols_on_disk) * 4u : row_dim / 2u)
                                               : (cols_on_disk > 0 ? static_cast<size_t>(cols_on_disk) * 2u : (row_dim / 64u) * 2u);
                    if (a < 0 || b < a || static_cast<uint64_t>(b) > it->second.data_bytes) { close(); return false; }
                    parts[k] = Part{it->second.data + a, rb, static_cast<size_t>(b - a)};
                }
                heads_.push_back(parts);
            }
        } catch (...) {
            close();
            return false;
        }
        return true;
    }

    void close() {
        for (auto& [p, n] : maps_) munmap(p, n);
        maps_.clear();
        heads_.clear();
    }

    bool ok() const { return !heads_.empty(); }

    // Starts the reads of the pages the n rows of head h touch.
    void advise(uint32_t h, const int* rows, uint32_t n) const {
        for (const Part& p : heads_[h])
            for (uint32_t i = 0; i < n; ++i) {
                const size_t off = static_cast<size_t>(rows[i]) * p.row_bytes;
                if (off + p.row_bytes > p.bytes) continue;
                const uintptr_t a = reinterpret_cast<uintptr_t>(p.base + off), lo = a & ~(page_ - 1);
                madvise(reinterpret_cast<void*>(lo), a + p.row_bytes - lo, MADV_WILLNEED);
            }
    }

private:
    struct Part { const uint8_t* base = nullptr; size_t row_bytes = 0, bytes = 0; };
    std::vector<std::array<Part, 3>> heads_;   // weight, scales, biases
    std::vector<std::pair<void*, size_t>> maps_;
    size_t page_ = 16384;
};

// CPU reader for sharded or per-head Q4 PLE tables (both ...ngram_embedding.shards.0..S-1 and ...ngram_embedding.0..H-1).
// Default mode uses read-only MAP_SHARED mmap (no Metal buffers, MADV_RANDOM + MADV_WILLNEED readahead).
// Resident mode (--ple-resident / MOMETAL_PLE_RESIDENT=1) loads all shards at boot into a single 64-byte-aligned
// owned anonymous allocation (MAP_PRIVATE | MAP_ANON, zero mlock, zero SIGBUS) via 12-thread parallel pread() with
// F_NOCACHE, closing every file descriptor immediately after load.
class ShardedMmapQ4Table {
public:
    ShardedMmapQ4Table() = default;
    ShardedMmapQ4Table(const ShardedMmapQ4Table&) = delete;
    ShardedMmapQ4Table& operator=(const ShardedMmapQ4Table&) = delete;
    ~ShardedMmapQ4Table() { close(); }

    static float read_scalar(const uint8_t* ptr, mi::DType dt, size_t idx) {
        if (dt == mi::DType::BF16) {
            uint16_t b = 0;
            std::memcpy(&b, ptr + idx * 2u, 2);
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            return v;
        }
        if (dt == mi::DType::F16) {
            __fp16 h = 0;
            std::memcpy(&h, ptr + idx * 2u, 2);
            return static_cast<float>(h);
        }
        float v = 0.0f;
        std::memcpy(&v, ptr + idx * 4u, 4);
        return v;
    }

    static bool pread_exact(int fd, uint8_t* dst, size_t len, off_t off) noexcept {
        size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pread(fd, dst + done, len - done, off + static_cast<off_t>(done));
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                return false;
            }
        }
        return true;
    }

    bool open(const std::string& model_dir, const std::string& shard_prefix, const std::vector<uint64_t>& head_offsets,
              const std::vector<uint64_t>& head_sizes, uint32_t row_dim, bool resident = false,
              bool exact_per_head = false) {
        close();
        try {
            page_ = static_cast<size_t>(getpagesize());
            constexpr uint64_t kMaxHeaderBytes = 128ull << 20;
            constexpr size_t kAlign64 = 64u;
            constexpr size_t kPreadChunkBytes = 8ull << 20;
            constexpr size_t kPreadThreads = 12u;

            struct ScopedFd {
                int fd = -1;
                ScopedFd() = default;
                explicit ScopedFd(int f) : fd(f) {}
                ScopedFd(ScopedFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
                ScopedFd& operator=(ScopedFd&& o) noexcept {
                    if (this != &o) { reset(); fd = o.fd; o.fd = -1; }
                    return *this;
                }
                ScopedFd(const ScopedFd&) = delete;
                ScopedFd& operator=(const ScopedFd&) = delete;
                ~ScopedFd() { reset(); }
                void reset() { if (fd >= 0) { ::close(fd); fd = -1; } }
            };

            struct DiskFile {
                std::string path;
                ScopedFd fd;
                size_t file_size = 0;
                size_t data_base = 0;
                size_t data_bytes = 0;
                mi::Json hdr;
            };

            std::vector<DiskFile> files;
            std::map<std::string, size_t> path_to_idx;

            auto open_header = [&](const std::string& path) -> ssize_t {
                auto it = path_to_idx.find(path);
                if (it != path_to_idx.end()) return static_cast<ssize_t>(it->second);
                ScopedFd fd(::open(path.c_str(), O_RDONLY));
                if (fd.fd < 0) return -1;
                struct stat st{};
                if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) return -1;
                const size_t fsz = static_cast<size_t>(st.st_size);
                uint64_t hlen = 0;
                if (!pread_exact(fd.fd, reinterpret_cast<uint8_t*>(&hlen), 8u, 0)) return -1;
                if (hlen == 0u || hlen > kMaxHeaderBytes || hlen > static_cast<uint64_t>(fsz) - 8u) return -1;
                std::string hdr_str(static_cast<size_t>(hlen), '\0');
                if (!pread_exact(fd.fd, reinterpret_cast<uint8_t*>(hdr_str.data()), static_cast<size_t>(hlen), 8)) return -1;
                mi::Json hdr = mi::JsonParser(hdr_str).parse();
                if (!hdr.is_object()) return -1;
                const size_t data_base = 8u + static_cast<size_t>(hlen);
                const size_t data_bytes = fsz - data_base;
                const size_t idx = files.size();
                files.push_back(DiskFile{path, std::move(fd), fsz, data_base, data_bytes, std::move(hdr)});
                path_to_idx.emplace(path, idx);
                return static_cast<ssize_t>(idx);
            };

            // Discover key -> safetensors path via index.json when present, else scan *.safetensors in model_dir.
            std::map<std::string, std::string> key_to_path;
            bool has_index = false;
            mi::Json idx_json;
            const mi::Json::Object* wm_ptr = nullptr;
            {
                std::ifstream f(model_dir + "/model.safetensors.index.json", std::ios::binary);
                if (f) {
                    std::stringstream ss;
                    ss << f.rdbuf();
                    idx_json = mi::JsonParser(ss.str()).parse();
                    if (!idx_json.is_object() || !idx_json.contains("weight_map") || !idx_json["weight_map"].is_object()) {
                        return false;
                    }
                    wm_ptr = &idx_json["weight_map"].as_object();
                    has_index = true;
                    if (wm_ptr->find(shard_prefix + "0.weight") == wm_ptr->end()) return false;
                } else {
                    namespace fs = std::filesystem;
                    std::set<std::string> cands;
                    std::error_code ec;
                    for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
                        if (ec) break;
                        std::error_code fec;
                        if (!entry.is_regular_file(fec) || fec) continue;
                        if (entry.path().extension() == ".safetensors") cands.insert(entry.path().string());
                    }
                    for (const std::string& p : cands) {
                        const ssize_t fi = open_header(p);
                        if (fi < 0) continue;
                        const auto& obj = files[static_cast<size_t>(fi)].hdr.as_object();
                        for (const auto& [k, _] : obj) {
                            if (k.compare(0, shard_prefix.size(), shard_prefix) == 0) {
                                key_to_path.emplace(k, p);
                            }
                        }
                    }
                    if (key_to_path.find(shard_prefix + "0.weight") == key_to_path.end()) return false;
                }
            }

            auto has_key = [&](const std::string& key) -> bool {
                if (has_index) return wm_ptr->find(key) != wm_ptr->end();
                return key_to_path.find(key) != key_to_path.end();
            };

            auto resolve_key_file = [&](const std::string& key) -> ssize_t {
                if (has_index) {
                    auto it = wm_ptr->find(key);
                    if (it == wm_ptr->end() || !it->second.is_string()) return -1;
                    const std::string& rel = it->second.as_string();
                    if (rel.empty() || rel.find('/') != std::string::npos || rel.find("..") != std::string::npos ||
                        rel.find('\\') != std::string::npos) {
                        return -1;
                    }
                    return open_header(model_dir + "/" + rel);
                }
                auto it = key_to_path.find(key);
                if (it == key_to_path.end()) return -1;
                return open_header(it->second);
            };

            struct TensorLoc {
                size_t file_idx = 0;
                uint64_t file_off = 0;
                size_t nbytes = 0;
            };
            struct ShardMeta {
                TensorLoc w, s, b;
                uint64_t rows = 0;
                mi::DType s_dtype = mi::DType::BF16;
                mi::DType b_dtype = mi::DType::BF16;
            };

            auto parse_tensor = [&](const std::string& key, TensorLoc& loc, mi::DType& dt,
                                    std::vector<int64_t>& shape) -> bool {
                const ssize_t fi = resolve_key_file(key);
                if (fi < 0) return false;
                const DiskFile& df = files[static_cast<size_t>(fi)];
                if (!df.hdr.contains(key)) return false;
                const mi::Json& t = df.hdr[key];
                dt = mi::parse_dtype(t["dtype"].as_string());
                const int64_t a = t["data_offsets"][0].as_int(-1), b = t["data_offsets"][1].as_int(-1);
                if (a < 0 || b < a || static_cast<uint64_t>(b) > df.data_bytes) return false;
                shape.clear();
                for (const mi::Json& d : t["shape"].as_array()) shape.push_back(d.as_int(-1));
                loc.file_idx = static_cast<size_t>(fi);
                loc.file_off = static_cast<uint64_t>(df.data_base) + static_cast<uint64_t>(a);
                loc.nbytes = static_cast<size_t>(b - a);
                return true;
            };

            auto is_float_dt = [](mi::DType d) { return d == mi::DType::BF16 || d == mi::DType::F16 || d == mi::DType::F32; };
            auto dt_bytes = [](mi::DType d) -> size_t { return d == mi::DType::F32 ? 4u : 2u; };
            auto add_aligned64 = [&](size_t& acc, size_t nbytes) -> bool {
                const size_t rounded = (nbytes + (kAlign64 - 1u)) & ~(kAlign64 - 1u);
                if (rounded < nbytes || acc > std::numeric_limits<size_t>::max() - rounded) return false;
                acc += rounded;
                return true;
            };

            std::vector<ShardMeta> metas;
            uint64_t total_rows = 0;
            bool uniform = true;
            uint64_t first_rows = 0;
            uint64_t raw_ple_bytes = 0;
            size_t aligned_slab_bytes = 0;

            for (size_t s = 0;; ++s) {
                const std::string base = shard_prefix + std::to_string(s);
                if (!has_key(base + ".weight")) break;
                ShardMeta sm{};
                std::vector<int64_t> wsh, ssh, bsh;
                mi::DType wdt = mi::DType::UNKNOWN;
                if (!parse_tensor(base + ".weight", sm.w, wdt, wsh) || wdt != mi::DType::U32 || wsh.size() != 2 ||
                    !parse_tensor(base + ".scales", sm.s, sm.s_dtype, ssh) || ssh.size() != 2 ||
                    !parse_tensor(base + ".biases", sm.b, sm.b_dtype, bsh) || bsh != ssh ||
                    !is_float_dt(sm.s_dtype) || !is_float_dt(sm.b_dtype) || wsh[0] <= 0 || ssh[0] != wsh[0] ||
                    static_cast<uint64_t>(wsh[1]) * 8ull != row_dim || ssh[1] <= 0) {
                    close();
                    return false;
                }
                const uint64_t w_need = static_cast<uint64_t>(wsh[0]) * static_cast<uint64_t>(wsh[1]) * 4ull;
                const uint64_t s_need = static_cast<uint64_t>(ssh[0]) * static_cast<uint64_t>(ssh[1]) * dt_bytes(sm.s_dtype);
                const uint64_t b_need = static_cast<uint64_t>(bsh[0]) * static_cast<uint64_t>(bsh[1]) * dt_bytes(sm.b_dtype);
                if (sm.w.nbytes != w_need || sm.s.nbytes != s_need || sm.b.nbytes != b_need) {
                    close();
                    return false;
                }
                if (s == 0) {
                    in_dim_ = row_dim;
                    groups_per_row_ = static_cast<uint32_t>(ssh[1]);
                    if ((in_dim_ % groups_per_row_) != 0 || ((in_dim_ / groups_per_row_) & 7u) != 0u) { close(); return false; }
                    first_rows = static_cast<uint64_t>(wsh[0]);
                } else {
                    if (static_cast<uint32_t>(ssh[1]) != groups_per_row_) { close(); return false; }
                    if (static_cast<uint64_t>(wsh[0]) != first_rows) uniform = false;
                }
                if (!add_aligned64(aligned_slab_bytes, sm.w.nbytes) ||
                    !add_aligned64(aligned_slab_bytes, sm.s.nbytes) ||
                    !add_aligned64(aligned_slab_bytes, sm.b.nbytes)) {
                    close();
                    return false;
                }
                raw_ple_bytes += static_cast<uint64_t>(sm.w.nbytes) + sm.s.nbytes + sm.b.nbytes;
                sm.rows = static_cast<uint64_t>(wsh[0]);
                shard_offsets_.push_back(total_rows);
                total_rows += sm.rows;
                metas.push_back(sm);
            }
            if (metas.empty()) { close(); return false; }
            for (size_t h = 0; h < head_offsets.size(); ++h) {
                if (head_offsets[h] + head_sizes[h] > total_rows) { close(); return false; }
            }
            bool is_exact_per_head = (metas.size() == head_sizes.size());
            if (is_exact_per_head) {
                for (size_t h = 0; h < head_sizes.size(); ++h) {
                    if (metas[h].rows != head_sizes[h] || shard_offsets_[h] != head_offsets[h]) {
                        is_exact_per_head = false;
                        break;
                    }
                }
            }
            if (exact_per_head && !is_exact_per_head) { close(); return false; }

            // Round slab allocation up to host page size.
            const size_t slab_bytes = std::max(page_, (aligned_slab_bytes + (page_ - 1u)) & ~(page_ - 1u));
            if (slab_bytes < aligned_slab_bytes) { close(); return false; }

            bool use_resident = resident;
            if (use_resident) {
                const uint64_t total_ram = mi::MemoryGovernor::effective_total_ram_bytes();
                const mi::MemoryPressureLevel pressure = mi::MemoryGovernor::instance().pressure();
                const bool simulated_ram = (std::getenv("MOMETAL_SIMULATE_RAM_GB") != nullptr);
                const auto vm_snap = mi::vm::capture_snapshot();
                const auto decision = mi::evaluate_ple_resident_budget(
                    static_cast<uint64_t>(slab_bytes), total_ram, vm_snap.available_ram_bytes,
                    pressure, /*check_available=*/!simulated_ram);
                if (!decision.allow) {
                    std::fprintf(stderr,
                        "[qwen4] Warning: --ple-resident disabled (%s: PLE=%.1f MiB, RAM=%.1f GiB, avail=%.1f GiB); "
                        "falling back to mmap\n",
                        decision.reason,
                        static_cast<double>(raw_ple_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(total_ram) / static_cast<double>(1ull << 30),
                        static_cast<double>(vm_snap.available_ram_bytes) / static_cast<double>(1ull << 30));
                    use_resident = false;
                }
            }

            if (use_resident) {
                const auto t0 = std::chrono::steady_clock::now();
                void* slab = ::mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (slab == MAP_FAILED) {
                    std::fprintf(stderr,
                        "[qwen4] Warning: --ple-resident anonymous mmap (%.1f MiB) failed (errno=%d); falling back to mmap\n",
                        static_cast<double>(slab_bytes) / (1024.0 * 1024.0), errno);
                    use_resident = false;
                } else {
                    struct SlabGuard {
                        void* ptr = nullptr;
                        size_t sz = 0;
                        ~SlabGuard() { if (ptr && ptr != MAP_FAILED && sz > 0) ::munmap(ptr, sz); }
                    } slab_guard{slab, slab_bytes};

                    uint8_t* const base = static_cast<uint8_t*>(slab);
                    size_t cursor = 0;
                    auto alloc_aligned = [&](size_t nbytes) -> uint8_t* {
                        uint8_t* p = base + cursor;
                        cursor += (nbytes + (kAlign64 - 1u)) & ~(kAlign64 - 1u);
                        return p;
                    };

                    struct PreadTask {
                        size_t file_idx;
                        uint64_t file_off;
                        uint8_t* dst;
                        size_t len;
                    };
                    std::vector<PreadTask> tasks;
                    tasks.reserve(metas.size() * 8u);
                    auto enqueue_tensor = [&](const TensorLoc& loc, uint8_t* dst) {
                        for (size_t off = 0; off < loc.nbytes; off += kPreadChunkBytes) {
                            const size_t len = std::min(kPreadChunkBytes, loc.nbytes - off);
                            tasks.push_back(PreadTask{loc.file_idx, loc.file_off + off, dst + off, len});
                        }
                    };

                    std::vector<Shard> res_shards;
                    res_shards.reserve(metas.size());
                    for (const ShardMeta& sm : metas) {
                        uint8_t* wp = alloc_aligned(sm.w.nbytes);
                        uint8_t* sp = alloc_aligned(sm.s.nbytes);
                        uint8_t* bp = alloc_aligned(sm.b.nbytes);
                        enqueue_tensor(sm.w, wp);
                        enqueue_tensor(sm.s, sp);
                        enqueue_tensor(sm.b, bp);
                        Shard sh{};
                        sh.w_ptr = wp;
                        sh.s_ptr = sp;
                        sh.b_ptr = bp;
                        sh.w_bytes = sm.w.nbytes;
                        sh.s_bytes = sm.s.nbytes;
                        sh.b_bytes = sm.b.nbytes;
                        sh.rows = sm.rows;
                        sh.s_dtype = sm.s_dtype;
                        sh.b_dtype = sm.b_dtype;
                        res_shards.push_back(sh);
                    }

                    // Sort tasks by (file_idx, file_off) so NVMe sweeps stay sequential across threads.
                    std::sort(tasks.begin(), tasks.end(), [](const PreadTask& a, const PreadTask& b) {
                        return (a.file_idx != b.file_idx) ? (a.file_idx < b.file_idx) : (a.file_off < b.file_off);
                    });

                    for (DiskFile& df : files) {
                        mi::set_fd_nocache(df.fd.fd);
                    }

                    std::atomic<size_t> next_task{0};
                    std::atomic<bool> io_failed{false};
                    const size_t n_workers = std::max<size_t>(1u, std::min<size_t>(kPreadThreads, tasks.size()));
                    size_t max_task_len = 0;
                    for (const PreadTask& tk : tasks) max_task_len = std::max(max_task_len, tk.len);
                    const size_t bounce_bytes = (max_task_len + 2u * page_ + (page_ - 1u)) & ~(page_ - 1u);
                    const size_t page_sz = page_;
                    auto worker_fn = [&]() {
                        // Page-aligned per-worker staging buffer ensures F_NOCACHE issues true direct NVMe DMA
                        // even on unaligned safetensors offsets (0% UBC pollution, preserving hot GPU weight pages).
                        void* bounce = ::mmap(nullptr, bounce_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                        struct BounceGuard {
                            void* ptr = nullptr;
                            size_t sz = 0;
                            ~BounceGuard() { if (ptr && ptr != MAP_FAILED && sz > 0u) ::munmap(ptr, sz); }
                        } bg{bounce, bounce_bytes};
                        uint8_t* const bounce_u8 = (bounce != MAP_FAILED) ? static_cast<uint8_t*>(bounce) : nullptr;
                        while (!io_failed.load(std::memory_order_relaxed)) {
                            const size_t idx = next_task.fetch_add(1u, std::memory_order_relaxed);
                            if (idx >= tasks.size()) break;
                            const PreadTask& tk = tasks[idx];
                            const DiskFile& df = files[tk.file_idx];
                            const uint64_t end_raw = tk.file_off + static_cast<uint64_t>(tk.len);
                            const bool direct_ok = ((tk.file_off & static_cast<uint64_t>(page_sz - 1u)) == 0u) &&
                                                   ((reinterpret_cast<uintptr_t>(tk.dst) & (page_sz - 1u)) == 0u) &&
                                                   (((tk.len & (page_sz - 1u)) == 0u) || end_raw == df.file_size);
                            if (direct_ok || bounce_u8 == nullptr) {
                                if (!pread_exact(df.fd.fd, tk.dst, tk.len, static_cast<off_t>(tk.file_off))) {
                                    io_failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            } else {
                                const uint64_t lo = tk.file_off & ~static_cast<uint64_t>(page_sz - 1u);
                                const size_t delta = static_cast<size_t>(tk.file_off - lo);
                                const uint64_t hi_aligned = (end_raw + static_cast<uint64_t>(page_sz - 1u)) &
                                                            ~static_cast<uint64_t>(page_sz - 1u);
                                const uint64_t hi = std::min<uint64_t>(static_cast<uint64_t>(df.file_size), hi_aligned);
                                const size_t read_len = static_cast<size_t>(hi - lo);
                                if (!pread_exact(df.fd.fd, bounce_u8, read_len, static_cast<off_t>(lo))) {
                                    io_failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                                std::memcpy(tk.dst, bounce_u8 + delta, tk.len);
                            }
                        }
                    };
                    if (n_workers == 1u) {
                        worker_fn();
                    } else {
                        std::vector<std::thread> workers;
                        workers.reserve(n_workers);
                        for (size_t w = 0; w < n_workers; ++w) workers.emplace_back(worker_fn);
                        for (std::thread& th : workers) th.join();
                    }

                    // Close every temporary file descriptor immediately after parallel pread().
                    for (DiskFile& df : files) df.fd.reset();

                    if (io_failed.load(std::memory_order_relaxed)) {
                        std::fprintf(stderr,
                            "[qwen4] Warning: --ple-resident parallel pread failed; falling back to mmap\n");
                        use_resident = false;
                    } else {
                        (void)::mprotect(slab, slab_bytes, PROT_READ);
                        owned_buf_ = slab;
                        owned_bytes_ = slab_bytes;
                        resident_data_bytes_ = static_cast<size_t>(raw_ple_bytes);
                        resident_ = true;
                        slab_guard.ptr = nullptr;
                        shards_ = std::move(res_shards);
                        const auto t1 = std::chrono::steady_clock::now();
                        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                        const double mib = static_cast<double>(raw_ple_bytes) / (1024.0 * 1024.0);
                        const double gbs = (load_ms > 0.0) ? ((static_cast<double>(raw_ple_bytes) / 1e9) / (load_ms / 1000.0)) : 0.0;
                        std::fprintf(stderr,
                            "[qwen4] PLE resident owned buffer: %.1f MiB loaded via %zu-thread pread in %.0f ms (%.2f GB/s)\n",
                            mib, n_workers, load_ms, gbs);
                    }
                }
            }

            if (!use_resident) {
                std::vector<uint8_t> used_file(files.size(), 0u);
                for (const ShardMeta& sm : metas) {
                    used_file[sm.w.file_idx] = 1u;
                    used_file[sm.s.file_idx] = 1u;
                    used_file[sm.b.file_idx] = 1u;
                }
                std::vector<const uint8_t*> file_bases(files.size(), nullptr);
                for (size_t fi = 0; fi < files.size(); ++fi) {
                    DiskFile& df = files[fi];
                    if (!used_file[fi]) {
                        df.fd.reset();
                        continue;
                    }
                    if (df.fd.fd < 0) {
                        df.fd = ScopedFd(::open(df.path.c_str(), O_RDONLY));
                        if (df.fd.fd < 0) { close(); return false; }
                    }
#ifdef F_RDAHEAD
                    (void)fcntl(df.fd.fd, F_RDAHEAD, 0);
#endif
                    void* p = ::mmap(nullptr, df.file_size, PROT_READ, MAP_SHARED, df.fd.fd, 0);
                    if (p == MAP_FAILED) p = ::mmap(nullptr, df.file_size, PROT_READ, MAP_PRIVATE, df.fd.fd, 0);
                    df.fd.reset();
                    if (p == MAP_FAILED) { close(); return false; }
                    ::madvise(p, df.file_size, MADV_RANDOM);
                    maps_.emplace_back(p, df.file_size);
                    file_bases[fi] = static_cast<const uint8_t*>(p);
                }
                shards_.reserve(metas.size());
                for (const ShardMeta& sm : metas) {
                    Shard sh{};
                    sh.w_ptr = file_bases[sm.w.file_idx] + sm.w.file_off;
                    sh.s_ptr = file_bases[sm.s.file_idx] + sm.s.file_off;
                    sh.b_ptr = file_bases[sm.b.file_idx] + sm.b.file_off;
                    sh.w_bytes = sm.w.nbytes;
                    sh.s_bytes = sm.s.nbytes;
                    sh.b_bytes = sm.b.nbytes;
                    sh.rows = sm.rows;
                    sh.s_dtype = sm.s_dtype;
                    sh.b_dtype = sm.b_dtype;
                    shards_.push_back(sh);
                }
            }

            head_offsets_ = head_offsets;
            head_sizes_ = head_sizes;
            uniform_rows_ = uniform ? first_rows : 0ull;
            exact_per_head_ = is_exact_per_head;
            total_rows_ = total_rows;
            return true;
        } catch (...) {
            close();
            return false;
        }
    }

    void close() {
        if (owned_buf_ && owned_buf_ != MAP_FAILED && owned_bytes_ > 0u) {
            ::munmap(owned_buf_, owned_bytes_);
        }
        owned_buf_ = nullptr;
        owned_bytes_ = 0u;
        resident_data_bytes_ = 0u;
        resident_ = false;
        for (auto& [p, n] : maps_) munmap(p, n);
        maps_.clear();
        shards_.clear();
        shard_offsets_.clear();
        head_offsets_.clear();
        head_sizes_.clear();
        in_dim_ = 0;
        groups_per_row_ = 0;
        uniform_rows_ = 0;
        total_rows_ = 0;
        exact_per_head_ = false;
    }

    bool ok() const { return !shards_.empty(); }
    bool is_resident() const { return resident_; }
    size_t resident_bytes() const { return resident_ ? owned_bytes_ : 0u; }

    void locate(uint32_t h, int r, size_t& si, uint64_t& lr) const {
        const uint64_t rr = (r >= 0 && static_cast<uint64_t>(r) < head_sizes_[h]) ? static_cast<uint64_t>(r) : 0ull;
        if (exact_per_head_) {
            si = static_cast<size_t>(h);
            lr = rr;
            return;
        }
        const uint64_t g = head_offsets_[h] + rr;
        if (uniform_rows_ > 0) {
            si = static_cast<size_t>(g / uniform_rows_);
            lr = g - static_cast<uint64_t>(si) * uniform_rows_;
        } else {
            auto it = std::upper_bound(shard_offsets_.begin(), shard_offsets_.end(), g);
            si = static_cast<size_t>((it - shard_offsets_.begin()) - 1);
            lr = g - shard_offsets_[si];
        }
    }

    void gather_row_f32(uint32_t h, int r, float* dst) const {
        size_t si = 0;
        uint64_t lr = 0;
        locate(h, r, si, lr);
        const Shard& sh = shards_[si];
        const uint32_t words_per_row = in_dim_ >> 3;
        const uint32_t gsize = in_dim_ / groups_per_row_;
        const uint32_t words_per_g = gsize >> 3;
        const uint8_t* wr = sh.w_ptr + static_cast<size_t>(lr) * words_per_row * 4u;
        for (uint32_t g = 0; g < groups_per_row_; ++g) {
            const size_t sidx = static_cast<size_t>(lr) * groups_per_row_ + g;
            const float sc = read_scalar(sh.s_ptr, sh.s_dtype, sidx);
            const float bi = read_scalar(sh.b_ptr, sh.b_dtype, sidx);
            const uint8_t* wg = wr + static_cast<size_t>(g) * words_per_g * 4u;
            float* dg = dst + static_cast<size_t>(g) * gsize;
#if defined(__aarch64__) || defined(__ARM_NEON)
            const float32x4_t vsc = vdupq_n_f32(sc);
            const float32x4_t vbi = vdupq_n_f32(bi);
            const uint8x8_t vmask = vdup_n_u8(0x0Fu);
            uint32_t wi = 0;
            for (; wi + 2u <= words_per_g; wi += 2u) {
                uint8x8_t raw = vld1_u8(wg + static_cast<size_t>(wi) * 4u);
                uint8x8_t lo = vand_u8(raw, vmask);
                uint8x8_t hi = vshr_n_u8(raw, 4);
                uint16x8_t u16_0 = vmovl_u8(vzip1_u8(lo, hi));
                uint16x8_t u16_1 = vmovl_u8(vzip2_u8(lo, hi));
                float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0)));
                float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(u16_0));
                float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1)));
                float32x4_t f3 = vcvtq_f32_u32(vmovl_high_u16(u16_1));
                vst1q_f32(dg + wi * 8u + 0u,  vfmaq_f32(vbi, f0, vsc));
                vst1q_f32(dg + wi * 8u + 4u,  vfmaq_f32(vbi, f1, vsc));
                vst1q_f32(dg + wi * 8u + 8u,  vfmaq_f32(vbi, f2, vsc));
                vst1q_f32(dg + wi * 8u + 12u, vfmaq_f32(vbi, f3, vsc));
            }
            if (wi < words_per_g) {
                uint8_t tail[8] = {};
                std::memcpy(tail, wg + static_cast<size_t>(wi) * 4u, 4);
                uint8x8_t raw = vld1_u8(tail);
                uint8x8_t lo = vand_u8(raw, vmask);
                uint8x8_t hi = vshr_n_u8(raw, 4);
                uint16x8_t u16_0 = vmovl_u8(vzip1_u8(lo, hi));
                float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0)));
                float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(u16_0));
                vst1q_f32(dg + wi * 8u + 0u, vfmaq_f32(vbi, f0, vsc));
                vst1q_f32(dg + wi * 8u + 4u, vfmaq_f32(vbi, f1, vsc));
            }
#else
            for (uint32_t wi = 0; wi < words_per_g; ++wi) {
                uint32_t word = 0;
                std::memcpy(&word, wg + static_cast<size_t>(wi) * 4u, 4);
                for (uint32_t b = 0; b < 8u; ++b) dg[wi * 8u + b] = static_cast<float>((word >> (4u * b)) & 0xFu) * sc + bi;
            }
#endif
        }
    }

    void advise(uint32_t h, const int* rows, uint32_t n) const {
        if (resident_) return;
        const size_t w_rb = in_dim_ / 2u;
        for (uint32_t i = 0; i < n; ++i) {
            size_t si = 0;
            uint64_t lr = 0;
            locate(h, rows[i], si, lr);
            const Shard& sh = shards_[si];
            const size_t s_rb = static_cast<size_t>(groups_per_row_) * mi::dtype_size(sh.s_dtype);
            const size_t b_rb = static_cast<size_t>(groups_per_row_) * mi::dtype_size(sh.b_dtype);
            auto adv = [&](const uint8_t* base, size_t bytes, size_t rb) {
                const size_t off = static_cast<size_t>(lr) * rb;
                if (off + rb > bytes) return;
                const uintptr_t a = reinterpret_cast<uintptr_t>(base + off), lo = a & ~(page_ - 1);
                madvise(reinterpret_cast<void*>(lo), a + rb - lo, MADV_WILLNEED);
            };
            adv(sh.w_ptr, sh.w_bytes, w_rb);
            adv(sh.s_ptr, sh.s_bytes, s_rb);
            adv(sh.b_ptr, sh.b_bytes, b_rb);
        }
    }

private:
    struct Shard {
        const uint8_t* w_ptr = nullptr;
        const uint8_t* s_ptr = nullptr;
        const uint8_t* b_ptr = nullptr;
        size_t w_bytes = 0, s_bytes = 0, b_bytes = 0;
        uint64_t rows = 0;
        mi::DType s_dtype = mi::DType::BF16;
        mi::DType b_dtype = mi::DType::BF16;
    };
    std::vector<Shard> shards_;
    std::vector<uint64_t> shard_offsets_, head_offsets_, head_sizes_;
    std::vector<std::pair<void*, size_t>> maps_;
    void* owned_buf_ = nullptr;
    size_t owned_bytes_ = 0;
    size_t resident_data_bytes_ = 0;
    bool resident_ = false;
    bool exact_per_head_ = false;
    uint32_t in_dim_ = 0, groups_per_row_ = 0;
    uint64_t uniform_rows_ = 0, total_rows_ = 0;
    size_t page_ = 16384;
};

constexpr uint32_t kSlots = 3;          // staging buffers for the gathered rows: up to 3 chunks in flight (run_triple)
constexpr uint32_t kGatherRows = 32;    // rows per CPU task of the gather
constexpr uint32_t kMaxRowDim = 256;    // floats per table row the gather's stack scratch holds
constexpr uint32_t kAdviseHereRows = 4; // up to this many rows, prepare issues the read-ahead itself before the gather

}  // namespace

struct Ple::Impl {
    PleConfig c;
    Dims d;
    std::unique_ptr<PleHash> hash;
    std::vector<std::unique_ptr<mi::CpuMmapQ4Weight>> tables;
    std::vector<mi::CpuMmapQ4Weight*> table_ptrs;   // the same, for the gather tasks
    std::unique_ptr<ShardedMmapQ4Table> sharded;    // non-null when loaded from mlx-vlm ngram_embedding.shards.0..S-1
    std::unique_ptr<TableReadahead> readahead;      // null when off or when the tables could not be located
    bool sharded_readahead = false;
    uint64_t cold_ticks = 0;                        // mach_absolute_time ticks of a row read that took a hard fault
    std::atomic<bool> saw_cold{false};              // the last prepare met a cold row
    uint32_t heads = 0, row_dim = 0, E = 0, C = 0, NS = 0;
    Q4W key, val;
    id<MTLComputePipelineState> pso[PL_COUNT];
    id<MTLBuffer> emb[kSlots];
    id<MTLBuffer> key_buf, val_buf, sig_buf, state[2], wk, wq, wc, cw;

    std::vector<int64_t> hist;      // the ngram_size - 1 tokens before the next prepare
    std::vector<uint32_t> rows;     // [heads, M] of the last prepare
    uint32_t next_slot = 0, slot = 0, prepared_M = 0;
    bool prepared = false;
    uint32_t st_cur = 0;
    bool state_valid = false;       // false: the conv state reads as zeros (a new sequence)
    bool ready = false;             // init completed
    // Speculative verify (mark / encode_keep): the history and conv-state validity before the call, and its tokens.
    std::vector<int64_t> mark_hist;
    bool mark_valid = false, marked = false;
    std::vector<int> last_tokens;   // tokens of the last prepare
    uint32_t last_M = 0;            // rows of the last encode
    uint32_t keep_n = 0;            // keep(n) waiting for encode_keep (0: none)
    bool keep_is_tree = false;      // true when encode_keep must run tfc_ple_conv_commit_path
    uint32_t keep_path_nodes[32] = {};
    id<MTLBuffer> keep_h = nil;     // scratch the state-only conv writes its (unused) h rows to
};

Ple::Ple() : impl_(std::make_unique<Impl>()) {}
Ple::~Ple() = default;

void Ple::init(id<MTLDevice> dev, const std::string& model_dir, const mi::SafetensorsStore& st, const PleConfig& c,
               const Dims& d) {
    impl_ = std::make_unique<Impl>();   // a fresh state on re-init
    Impl& I = *impl_;
    I.c = c;
    I.d = d;
    if (c.ngram_size < 2 || c.heads_per_ngram < 1 || c.conv_kernel < 1) throw std::invalid_argument("Ple: bad n-gram config");
    if (d.max_rows < 1) throw std::invalid_argument("Ple: Dims.max_rows must be >= 1");

    PleHashConfig hc;
    hc.vocab_size = c.vocab_size;
    hc.ngram_vocab_size_base = c.ngram_vocab_size_base;
    hc.seed = c.seed;
    hc.ngram_size = c.ngram_size;
    hc.heads_per_ngram = c.heads_per_ngram;
    hc.ple_index = c.ple_index;
    hc.eos = c.eos_token_id;
    I.hash = std::make_unique<PleHash>(hc);
    I.heads = I.hash->heads;
    I.E = c.ple_embed_dim;
    if (I.E % I.heads != 0) throw std::invalid_argument("Ple: ple_embed_dim is not a multiple of the hash head count");
    I.row_dim = I.E / I.heads;
    if (I.row_dim > kMaxRowDim) throw std::invalid_argument("Ple: table rows wider than the gather scratch");
    I.C = d.HC * d.D;
    I.NS = (c.conv_kernel - 1) * c.ngram_size;

    const std::string pre = "model.layers." + std::to_string(c.layer) + ".ple.";
    const bool allow_readahead = (std::getenv("MOMETAL_PLE_NO_READAHEAD") == nullptr);
    auto env_ple_resident = []() -> bool {
        const char* e = std::getenv("MOMETAL_PLE_RESIDENT");
        if (!e || !*e) return false;
        return std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
               std::strcmp(e, "yes") == 0 || std::strcmp(e, "on") == 0;
    };
    const bool want_resident = c.resident || env_ple_resident();

    bool opened_resident_or_sharded = false;
    if (want_resident) {
        for (uint32_t h = 0; h < I.heads; ++h)
            if (I.hash->sizes[h] > 0x7FFFFFFFull) throw std::runtime_error("Ple: table rows exceed the gather's int row index");
        auto sh = std::make_unique<ShardedMmapQ4Table>();
        if (sh->open(model_dir, pre + "ple_embedding.ngram_embedding.", I.hash->offsets, I.hash->sizes, I.row_dim,
                     /*resident=*/true, /*exact_per_head=*/true) ||
            sh->open(model_dir, "language_model." + pre + "ple_embedding.ngram_embedding.", I.hash->offsets, I.hash->sizes, I.row_dim,
                     /*resident=*/true, /*exact_per_head=*/true) ||
            sh->open(model_dir, pre + "ple_embedding.ngram_embedding.shards.", I.hash->offsets, I.hash->sizes, I.row_dim,
                     /*resident=*/true, /*exact_per_head=*/false) ||
            sh->open(model_dir, "language_model." + pre + "ple_embedding.ngram_embedding.shards.", I.hash->offsets, I.hash->sizes, I.row_dim,
                     /*resident=*/true, /*exact_per_head=*/false)) {
            I.sharded_readahead = allow_readahead && !sh->is_resident();
            I.sharded = std::move(sh);
            opened_resident_or_sharded = true;
        }
    }

    if (!opened_resident_or_sharded) {
        bool opened_per_head = true;
        for (uint32_t h = 0; h < I.heads; ++h) {
            auto t = std::make_unique<mi::CpuMmapQ4Weight>();
            const std::string name = pre + "ple_embedding.ngram_embedding." + std::to_string(h);
            if (!t->open(model_dir, name)) {
                if (h == 0) {
                    opened_per_head = false;
                    break;
                }
                throw std::runtime_error("Ple: cannot open n-gram table " + name + " in " + model_dir);
            }
            if (t->out_dim() != I.hash->sizes[h] || t->in_dim() != I.row_dim)
                throw std::runtime_error("Ple: " + name + " is [" + std::to_string(t->out_dim()) + ", " + std::to_string(t->in_dim()) +
                                         "], the hash expects [" + std::to_string(I.hash->sizes[h]) + ", " + std::to_string(I.row_dim) + "]");
            if (I.hash->sizes[h] > 0x7FFFFFFFull) throw std::runtime_error("Ple: table rows exceed the gather's int row index");
            I.table_ptrs.push_back(t.get());
            I.tables.push_back(std::move(t));
        }
        if (opened_per_head) {
            if (allow_readahead) {
                I.readahead = std::make_unique<TableReadahead>();
                if (!I.readahead->open(model_dir, pre + "ple_embedding.ngram_embedding.", I.heads, I.row_dim)) I.readahead.reset();
            }
        } else {
            for (uint32_t h = 0; h < I.heads; ++h)
                if (I.hash->sizes[h] > 0x7FFFFFFFull) throw std::runtime_error("Ple: table rows exceed the gather's int row index");
            auto sh = std::make_unique<ShardedMmapQ4Table>();
            if (!sh->open(model_dir, pre + "ple_embedding.ngram_embedding.shards.", I.hash->offsets, I.hash->sizes, I.row_dim) &&
                !sh->open(model_dir, "language_model." + pre + "ple_embedding.ngram_embedding.shards.", I.hash->offsets, I.hash->sizes, I.row_dim))
                throw std::runtime_error("Ple: cannot open n-gram table " + pre + "ple_embedding.ngram_embedding.{0..|shards.0..} in " + model_dir);
            I.sharded = std::move(sh);
            I.sharded_readahead = allow_readahead;
        }
    }
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    I.cold_ticks = 20000ull * tb.denom / std::max<uint32_t>(tb.numer, 1u);   // 20 us: a warm row reads in well under 1 us

    I.key = load_q4w(st, pre + "key_proj");
    I.val = load_q4w(st, pre + "value_proj");
    if (I.key.experts != 0 || I.key.out != I.C || I.key.in != I.E)
        throw std::runtime_error("Ple: key_proj is not [HC * D, ple_embed_dim]");
    if (I.val.experts != 0 || I.val.out != d.D || I.val.in != I.E)
        throw std::runtime_error("Ple: value_proj is not [D, ple_embed_dim]");

    const std::vector<float> wk = read_f32(st.get(pre + "norm_key.weight"), I.C, "norm_key.weight");
    const std::vector<float> wq = read_f32(st.get(pre + "norm_query.weight"), I.C, "norm_query.weight");
    const std::vector<float> wc = read_f32(st.get(pre + "norm_conv.weight"), I.C, "norm_conv.weight");
    // conv1d.weight is [C, taps, 1] (mlx) or [C, 1, taps] (torch): either way c * taps + j in memory.
    const std::vector<float> cw = read_f32(st.get(pre + "conv1d.weight"), static_cast<size_t>(I.C) * c.conv_kernel, "conv1d.weight");

    if (d.D == 0u || d.HC == 0u || I.E == 0u || d.D % (4u * PLE_GATE_TG) != 0u || d.D > 4u * PLE_GATE_TG * 8u ||
        (I.C % PLE_CONV_TG) != 0u || I.E % 64u != 0u || d.D % 64u != 0u || c.conv_kernel < 1u || c.ngram_size < 1u)
        throw std::runtime_error("Ple: unsupported PLE dimensions for offline TFC kernels");
    const bool key_a16 = (I.key.w.offset % 16u == 0u);
    const bool val_a16 = (I.val.w.offset % 16u == 0u);
    const bool key_a8  = (I.key.w.offset % 8u == 0u);
    const bool val_a8  = (I.val.w.offset % 8u == 0u);

    @autoreleasepool {
        id<MTLLibrary> ops_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
        id<MTLLibrary> hp_lib  = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m30.metallib");
        if (ops_lib == nil || hp_lib == nil)
            throw std::runtime_error("Ple: embedded tfc_ops/tfc_hc_ple metallibs unavailable");

        std::vector<std::pair<uint32_t, uint32_t>> key_g_u32 = {{mi::fc::FC_DIM_N, I.C}, {mi::fc::FC_DIM_K, I.E}, {mi::fc::FC_EPILOGUE, 0u}};
        std::vector<std::pair<uint32_t, uint32_t>> val_g_u32 = {{mi::fc::FC_DIM_N, d.D}, {mi::fc::FC_DIM_K, I.E}, {mi::fc::FC_EPILOGUE, 0u}};
        std::vector<std::pair<uint32_t, uint32_t>> key_mm_u32 = {{mi::fc::FC_DIM_N, I.C}, {mi::fc::FC_DIM_K, I.E}};
        std::vector<std::pair<uint32_t, uint32_t>> val_mm_u32 = {{mi::fc::FC_DIM_N, d.D}, {mi::fc::FC_DIM_K, I.E}};
        if (I.key.group_size != 64u) {
            key_g_u32.push_back({mi::fc::FC_GROUP_SIZE, I.key.group_size});
            key_mm_u32.push_back({mi::fc::FC_GROUP_SIZE, I.key.group_size});
        }
        if (I.val.group_size != 64u) {
            val_g_u32.push_back({mi::fc::FC_GROUP_SIZE, I.val.group_size});
            val_mm_u32.push_back({mi::fc::FC_GROUP_SIZE, I.val.group_size});
        }
        for (uint32_t mr = 1u; mr <= 4u; ++mr) {
            const std::string gname = "tfc_gemv_q4_m" + std::to_string(mr);
            I.pso[PL_KEY1 + int(mr - 1u)] = ple_tfc_pipeline(
                dev, ops_lib, gname, key_g_u32,
                {{mi::fc::FC_ALIGNED16, key_a16}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_SKIP_LOGITS, false}});
            I.pso[PL_VAL1 + int(mr - 1u)] = ple_tfc_pipeline(
                dev, ops_lib, gname, val_g_u32,
                {{mi::fc::FC_ALIGNED16, val_a16}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_SKIP_LOGITS, false}});
        }
        I.pso[PL_KEY8] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_gemm_m8_tn4", key_mm_u32,
                                          {{mi::fc::FC_ALIGNED16, key_a8}});
        I.pso[PL_KEYT] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_tiled_q4_store", key_mm_u32,
                                          {{mi::fc::FC_ALIGNED16, key_a8}});
        I.pso[PL_VAL8] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_gemm_m8_tn2", val_mm_u32,
                                          {{mi::fc::FC_ALIGNED16, val_a8}});
        I.pso[PL_VALT] = ple_tfc_pipeline(dev, hp_lib, "tfc_ple_tiled_q4_store", val_mm_u32,
                                          {{mi::fc::FC_ALIGNED16, val_a8}});
        const uint32_t nv = d.D / (4u * PLE_GATE_TG);
        const uint32_t nv_cap = (nv <= 1u) ? 1u : ((nv <= 2u) ? 2u : ((nv <= 4u) ? 4u : 8u));
        I.pso[PL_GATE] = ple_tfc_pipeline(dev, ops_lib, "tfc_ple_gate_nv" + std::to_string(nv_cap),
                                          {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}});
        I.pso[PL_CONV] = ple_tfc_pipeline(dev, ops_lib, "tfc_ple_conv",
                                          {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC},
                                           {mi::fc::FC_CONV_WIDTH, c.conv_kernel}});
        I.pso[PL_CONV_TREE] = ple_tfc_pipeline(dev, ops_lib, "tfc_ple_conv_tree",
                                               {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC},
                                                {mi::fc::FC_CONV_WIDTH, c.conv_kernel}});
        I.pso[PL_CONV_COMMIT_PATH] = ple_tfc_pipeline(dev, ops_lib, "tfc_ple_conv_commit_path",
                                                      {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC},
                                                       {mi::fc::FC_CONV_WIDTH, c.conv_kernel}});
        if ([I.pso[PL_KEY8] maxTotalThreadsPerThreadgroup] < 256u) I.pso[PL_KEY8] = nil;
        if ([I.pso[PL_VAL8] maxTotalThreadsPerThreadgroup] < 256u) I.pso[PL_VAL8] = nil;
    }

    const MTLResourceOptions priv = MTLResourceStorageModePrivate;
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    const size_t R = d.max_rows;
    for (uint32_t i = 0; i < kSlots; ++i) I.emb[i] = [dev newBufferWithLength:R * I.E * sizeof(uint16_t) options:shared];
    I.key_buf = [dev newBufferWithLength:R * I.C * sizeof(float) options:priv];
    I.val_buf = [dev newBufferWithLength:R * d.D * sizeof(float) options:priv];
    I.sig_buf = [dev newBufferWithLength:R * d.HC * sizeof(float) options:priv];
    for (int i = 0; i < 2; ++i) I.state[i] = [dev newBufferWithLength:std::max<size_t>(I.NS, 1) * I.C * sizeof(float) options:priv];
    I.wk = [dev newBufferWithBytes:wk.data() length:wk.size() * sizeof(float) options:shared];
    I.wq = [dev newBufferWithBytes:wq.data() length:wq.size() * sizeof(float) options:shared];
    I.wc = [dev newBufferWithBytes:wc.data() length:wc.size() * sizeof(float) options:shared];
    I.cw = [dev newBufferWithBytes:cw.data() length:cw.size() * sizeof(float) options:shared];
    for (uint32_t i = 0; i < kSlots; ++i)
        if (I.emb[i] == nil) throw std::runtime_error("Ple: buffer allocation failed");
    if (I.key_buf == nil || I.val_buf == nil || I.sig_buf == nil || I.state[0] == nil || I.state[1] == nil || I.wk == nil ||
        I.wq == nil || I.wc == nil || I.cw == nil)
        throw std::runtime_error("Ple: buffer allocation failed");
    I.ready = true;
    reset();
}

bool Ple::is_resident() const {
    const Impl& I = *impl_;
    return I.sharded != nullptr && I.sharded->is_resident();
}

size_t Ple::resident_bytes() const {
    const Impl& I = *impl_;
    return (I.sharded != nullptr) ? I.sharded->resident_bytes() : 0u;
}

void Ple::reset() {
    Impl& I = *impl_;
    I.hist.assign(I.c.ngram_size - 1, static_cast<int64_t>(I.c.eos_token_id));
    I.prepared = false;
    I.prepared_M = 0;
    I.state_valid = false;
    I.marked = false;
    I.keep_n = 0;
    I.keep_is_tree = false;
}

void Ple::prepare(const int* tokens, uint32_t M) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::prepare before init");
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("Ple::prepare: M exceeds Dims.max_rows");
    if (I.prepared) throw std::logic_error("Ple::prepare: the previous prepare was not encoded");
    I.rows.resize(static_cast<size_t>(I.heads) * M);
    I.hash->rows(tokens, M, I.hist, I.rows.data());   // validates the tokens before it advances the history
    I.last_tokens.assign(tokens, tokens + M);

    const uint32_t slot = I.next_slot;
    __fp16* dst = static_cast<__fp16*>([I.emb[slot] contents]);
    const int* rows = reinterpret_cast<const int*>(I.rows.data());   // every row < 2^31 (checked in init)
    mi::CpuMmapQ4Weight* const* tabs = I.table_ptrs.data();
    const ShardedMmapQ4Table* sh = I.sharded.get();
    const TableReadahead* ra = I.readahead.get();
    const bool has_ra = (sh != nullptr) ? I.sharded_readahead : (ra != nullptr);
    const uint32_t heads = I.heads, rd = I.row_dim, E = I.E;
    const uint32_t chunks = (M + kGatherRows - 1) / kGatherRows;
    const uint64_t cold_ticks = I.cold_ticks;
    // After a prepare that met a cold row, advise every row up front (the faults of a row's weight, scales and biases
    // pages then overlap, which is what a 1-row decode step can gain); otherwise only on a task's first cold row.
    const bool advise_all = has_ra && I.saw_cold.load(std::memory_order_relaxed);
    I.saw_cold.store(false, std::memory_order_relaxed);
    std::atomic<bool>* saw_cold = &I.saw_cold;
    // A few rows (decode): issue every page's read from here before the tasks start, so all of them are in flight
    // together (advice calls from the tasks serialize behind their page faults).
    const bool advise_here = advise_all && M <= kAdviseHereRows;
    if (advise_here) {
        for (uint32_t h = 0; h < heads; ++h) {
            if (sh != nullptr) sh->advise(h, rows + static_cast<size_t>(h) * M, M);
            else ra->advise(h, rows + static_cast<size_t>(h) * M, M);
        }
    }
    // One task per (chunk of rows, head); the heads of a chunk are adjacent so concurrent tasks read different tables,
    // which keeps several page faults in flight on a cold page cache. A task reads its rows one by one; the first row
    // that takes a hard page fault (longer than cold_ticks) makes it start the reads of all its remaining rows at once.
    // A warm task makes no system call: read-ahead advice costs ~0.3 us per page even when the page is resident.
    dispatch_apply(static_cast<size_t>(chunks) * heads, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const uint32_t h = static_cast<uint32_t>(t % heads), ch = static_cast<uint32_t>(t / heads);
        const uint32_t m0 = ch * kGatherRows, cnt = std::min(kGatherRows, M - m0);
        const int* r = rows + static_cast<size_t>(h) * M + m0;
        float tmp[kMaxRowDim];
        if (!has_ra) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (sh != nullptr) sh->gather_row_f32(h, r[i], tmp);
                else tabs[h]->gather_f32(r + i, 1, tmp);
                __fp16* o = dst + static_cast<size_t>(m0 + i) * E + static_cast<size_t>(h) * rd;
                for (uint32_t j = 0; j < rd; ++j) o[j] = static_cast<__fp16>(tmp[j]);
            }
            return;
        }
        bool advised = advise_here;
        if (advise_all && !advised) {
            if (sh != nullptr) sh->advise(h, r, cnt);
            else ra->advise(h, r, cnt);
            advised = true;
        }
        bool cold = false;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint64_t t0 = mach_absolute_time();
            if (sh != nullptr) sh->gather_row_f32(h, r[i], tmp);
            else tabs[h]->gather_f32(r + i, 1, tmp);
            if (!cold && mach_absolute_time() - t0 > cold_ticks) {
                cold = true;
                saw_cold->store(true, std::memory_order_relaxed);
            }
            if (cold && !advised && i + 1 < cnt) {
                if (sh != nullptr) sh->advise(h, r + i + 1, cnt - i - 1);
                else ra->advise(h, r + i + 1, cnt - i - 1);
                advised = true;
            }
            __fp16* o = dst + static_cast<size_t>(m0 + i) * E + static_cast<size_t>(h) * rd;
            for (uint32_t j = 0; j < rd; ++j) o[j] = static_cast<__fp16>(tmp[j]);
        }
    });
    I.slot = slot;
    I.next_slot = (slot + 1) % kSlots;
    I.prepared_M = M;
    I.prepared = true;
}

void Ple::encode(id<MTLComputeCommandEncoder> enc, id h, uint32_t M) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::encode before init");
    if (M == 0) return;
    if (!I.prepared || I.prepared_M != M) throw std::logic_error("Ple::encode: call prepare for the same M tokens first");
    if (I.keep_n != 0) throw std::logic_error("Ple::encode: encode_keep the pending keep first");
    id<MTLBuffer> x = I.emb[I.slot];
    const PleRtHost rt{M, I.d.eps, I.state_valid ? 1u : 0u, I.c.ngram_size};

    auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    barrier();   // h may have been written just before
    auto proj = [&](const Q4W& w, int role1, int role8, uint32_t m8_bn, int role_t, id<MTLBuffer> y, uint32_t N) {
        const QmmParamsHost qp{M, N, w.in, 0u};
        if (M <= 4) {
            [enc setComputePipelineState:I.pso[role1 + static_cast<int>(M) - 1]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (M <= 16 && I.pso[role8] != nil) {
            [enc setComputePipelineState:I.pso[role8]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / m8_bn, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:I.pso[role_t]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    proj(I.key, PL_KEY1, PL_KEY8, 32u, PL_KEYT, I.key_buf, I.C);
    proj(I.val, PL_VAL1, PL_VAL8, 16u, PL_VALT, I.val_buf, I.d.D);
    barrier();

    [enc setComputePipelineState:I.pso[PL_GATE]];
    bind_buffers(enc, {I.key_buf, I.val_buf, h, I.wk, I.wq, I.wc, I.sig_buf});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M) * I.d.HC, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_GATE_TG, 1, 1)];
    barrier();

    [enc setComputePipelineState:I.pso[PL_CONV]];
    bind_buffers(enc, {h, I.key_buf, I.val_buf, I.sig_buf, I.cw, I.state[I.st_cur], I.state[I.st_cur ^ 1u]});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, M + I.NS, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
    barrier();   // h and the new state, for whatever the caller records next

    I.st_cur ^= 1u;
    I.state_valid = true;
    I.prepared = false;
    I.last_M = M;
}

void Ple::mark() {
    Impl& I = *impl_;
    I.mark_hist = I.hist;
    I.mark_valid = I.state_valid;
    I.marked = true;
}

void Ple::keep(uint32_t n) {
    Impl& I = *impl_;
    if (!I.marked || n == 0 || n > I.last_M || I.last_tokens.size() != I.last_M)
        throw std::logic_error("Ple::keep: needs mark(), then prepare() and encode() of one call of at least n rows");
    I.marked = false;
    if (n == I.last_M) return;
    // History: the marked one advanced by the first n tokens (as PleHash::rows advances it).
    std::vector<int64_t> h = I.mark_hist;
    for (uint32_t i = 0; i < n && !h.empty(); ++i) {   // the history holds ngram_size - 1 ids (none for unigrams)
        h.erase(h.begin());
        h.push_back(static_cast<int64_t>(I.last_tokens[i]));
    }
    I.hist = h;
    I.keep_n = n;
    I.keep_is_tree = false;
}

void Ple::prepare_tree(const int* tokens, const int32_t* parent, uint32_t M) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::prepare_tree before init");
    if (M == 0) return;
    if (M > 32u || M > I.d.max_rows) throw std::invalid_argument("Ple::prepare_tree: M exceeds 32 or Dims.max_rows");
    if (I.prepared) throw std::logic_error("Ple::prepare_tree: the previous prepare was not encoded");
    I.rows.resize(static_cast<size_t>(I.heads) * M);
    I.hash->rows_tree(tokens, M, parent, I.hist, I.rows.data());
    I.last_tokens.assign(tokens, tokens + M);

    const uint32_t slot = I.next_slot;
    __fp16* dst = static_cast<__fp16*>([I.emb[slot] contents]);
    const int* rows = reinterpret_cast<const int*>(I.rows.data());
    mi::CpuMmapQ4Weight* const* tabs = I.table_ptrs.data();
    const ShardedMmapQ4Table* sh = I.sharded.get();
    const TableReadahead* ra = I.readahead.get();
    const bool has_ra = (sh != nullptr) ? I.sharded_readahead : (ra != nullptr);
    const uint32_t heads = I.heads, rd = I.row_dim, E = I.E;
    const uint32_t chunks = (M + kGatherRows - 1) / kGatherRows;
    const uint64_t cold_ticks = I.cold_ticks;
    const bool advise_all = has_ra && I.saw_cold.load(std::memory_order_relaxed);
    I.saw_cold.store(false, std::memory_order_relaxed);
    std::atomic<bool>* saw_cold = &I.saw_cold;
    dispatch_apply(static_cast<size_t>(chunks) * heads, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const uint32_t h = static_cast<uint32_t>(t % heads), ch = static_cast<uint32_t>(t / heads);
        const uint32_t m0 = ch * kGatherRows, cnt = std::min(kGatherRows, M - m0);
        const int* r = rows + static_cast<size_t>(h) * M + m0;
        float tmp[kMaxRowDim];
        if (!has_ra) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (sh != nullptr) sh->gather_row_f32(h, r[i], tmp);
                else tabs[h]->gather_f32(r + i, 1, tmp);
                __fp16* o = dst + static_cast<size_t>(m0 + i) * E + static_cast<size_t>(h) * rd;
                for (uint32_t j = 0; j < rd; ++j) o[j] = static_cast<__fp16>(tmp[j]);
            }
            return;
        }
        bool advised = false;
        if (advise_all) {
            if (sh != nullptr) sh->advise(h, r, cnt);
            else ra->advise(h, r, cnt);
            advised = true;
        }
        bool cold = false;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint64_t t0 = mach_absolute_time();
            if (sh != nullptr) sh->gather_row_f32(h, r[i], tmp);
            else tabs[h]->gather_f32(r + i, 1, tmp);
            if (!cold && mach_absolute_time() - t0 > cold_ticks) {
                cold = true;
                saw_cold->store(true, std::memory_order_relaxed);
            }
            if (cold && !advised && i + 1 < cnt) {
                if (sh != nullptr) sh->advise(h, r + i + 1, cnt - i - 1);
                else ra->advise(h, r + i + 1, cnt - i - 1);
                advised = true;
            }
            __fp16* o = dst + static_cast<size_t>(m0 + i) * E + static_cast<size_t>(h) * rd;
            for (uint32_t j = 0; j < rd; ++j) o[j] = static_cast<__fp16>(tmp[j]);
        }
    });
    I.slot = slot;
    I.next_slot = (slot + 1) % kSlots;
    I.prepared_M = M;
    I.prepared = true;
}

void Ple::encode_tree(id<MTLComputeCommandEncoder> enc, id h, const int32_t* parent, uint32_t M) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::encode_tree before init");
    if (M == 0) return;
    if (M > 32u) throw std::invalid_argument("Ple::encode_tree: M exceeds 32");
    if (!I.prepared || I.prepared_M != M) throw std::logic_error("Ple::encode_tree: call prepare_tree for the same M tokens first");
    if (I.keep_n != 0) throw std::logic_error("Ple::encode_tree: encode_keep the pending keep first");
    id<MTLBuffer> x = I.emb[I.slot];
    const PleRtHost rt{M, I.d.eps, I.state_valid ? 1u : 0u, I.c.ngram_size};
    PleTreeRtHost trt{};
    trt.M = M;
    trt.eps = I.d.eps;
    trt.state_valid = I.state_valid ? 1u : 0u;
    trt.dil = I.c.ngram_size;
    for (uint32_t i = 0; i < M; ++i) trt.parent[i] = parent[i];

    auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    barrier();
    auto proj = [&](const Q4W& w, int role1, int role8, uint32_t m8_bn, int role_t, id<MTLBuffer> y, uint32_t N) {
        const QmmParamsHost qp{M, N, w.in, 0u};
        if (M <= 4) {
            [enc setComputePipelineState:I.pso[role1 + static_cast<int>(M) - 1]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (M <= 32 && I.pso[role8] != nil) {
            [enc setComputePipelineState:I.pso[role8]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / m8_bn, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:I.pso[role_t]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    proj(I.key, PL_KEY1, PL_KEY8, 32u, PL_KEYT, I.key_buf, I.C);
    proj(I.val, PL_VAL1, PL_VAL8, 16u, PL_VALT, I.val_buf, I.d.D);
    barrier();

    [enc setComputePipelineState:I.pso[PL_GATE]];
    bind_buffers(enc, {I.key_buf, I.val_buf, h, I.wk, I.wq, I.wc, I.sig_buf});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M) * I.d.HC, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_GATE_TG, 1, 1)];
    barrier();

    // Tree conv reads ST_IN (I.state[I.st_cur]) and leaves conv state untouched until keep_path + encode_keep.
    [enc setComputePipelineState:I.pso[PL_CONV_TREE]];
    bind_buffers(enc, {h, I.key_buf, I.val_buf, I.sig_buf, I.cw, I.state[I.st_cur]});
    [enc setBytes:&trt length:sizeof(trt) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, M, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
    barrier();

    I.prepared = false;
    I.last_M = M;
}

void Ple::keep_path(const uint32_t* path, uint32_t keep) {
    Impl& I = *impl_;
    if (!I.marked || keep == 0 || keep > 32u || keep > I.last_M || I.last_tokens.size() != I.last_M)
        throw std::logic_error("Ple::keep_path: needs mark(), prepare_tree(), encode_tree()");
    I.marked = false;
    std::vector<int64_t> h = I.mark_hist;
    for (uint32_t i = 0; i < keep; ++i) {
        const uint32_t node = path[i];
        if (node >= I.last_M) throw std::out_of_range("Ple::keep_path: node index out of range");
        I.keep_path_nodes[i] = node;
        if (!h.empty()) {
            h.erase(h.begin());
            h.push_back(static_cast<int64_t>(I.last_tokens[node]));
        }
    }
    I.hist = std::move(h);
    I.keep_n = keep;
    I.keep_is_tree = true;
}

void Ple::refill_last(const int* tokens, uint32_t M) {
    Impl& I = *impl_;
    if (!I.marked || M == 0 || I.last_tokens.size() != M || !std::equal(tokens, tokens + M - 1, I.last_tokens.begin()))
        throw std::logic_error("Ple::refill_last: needs mark() and a prepare() of the same tokens but the last");
    std::vector<int64_t> h = I.mark_hist;
    std::vector<uint32_t> rows(static_cast<size_t>(I.heads) * M);
    I.hash->rows(tokens, M, h, rows.data());   // validates the tokens
    I.hist = std::move(h);
    I.last_tokens.assign(tokens, tokens + M);
    __fp16* dst = static_cast<__fp16*>([I.emb[I.slot] contents]) + static_cast<size_t>(M - 1) * I.E;
    float tmp[kMaxRowDim];
    for (uint32_t hd = 0; hd < I.heads; ++hd) {
        const int r = static_cast<int>(rows[static_cast<size_t>(hd) * M + (M - 1)]);
        if (I.sharded) I.sharded->gather_row_f32(hd, r, tmp);
        else I.table_ptrs[hd]->gather_f32(&r, 1, tmp);
        __fp16* o = dst + static_cast<size_t>(hd) * I.row_dim;
        for (uint32_t j = 0; j < I.row_dim; ++j) o[j] = static_cast<__fp16>(tmp[j]);
    }
}

void Ple::encode_keep(id<MTLComputeCommandEncoder> enc) {
    Impl& I = *impl_;
    if (I.keep_n == 0) return;
    if (I.keep_is_tree) {
        // Tree verify left I.state[I.st_cur] untouched; commit ONLY accepted path P[0..keep_n-1] into I.state[I.st_cur ^ 1u].
        PleTreeRtHost trt{};
        trt.M = I.last_M;
        trt.eps = I.d.eps;
        trt.state_valid = I.mark_valid ? 1u : 0u;
        trt.dil = I.c.ngram_size;
        trt.keep = I.keep_n;
        for (uint32_t i = 0; i < I.keep_n; ++i) trt.path[i] = I.keep_path_nodes[i];
        [enc setComputePipelineState:I.pso[PL_CONV_COMMIT_PATH]];
        bind_buffers(enc, {I.key_buf, I.state[I.st_cur], I.state[I.st_cur ^ 1u]});
        [enc setBytes:&trt length:sizeof(trt) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, I.NS, 1)
            threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        I.st_cur ^= 1u;
        I.state_valid = true;
        I.keep_n = 0;
        I.keep_is_tree = false;
        return;
    }
    // Conv state: the conv kernel on the first n rows, from the state before the call (the other buffer) into the
    // current one; its h rows go to a scratch buffer. The conv inputs (key buffer), gate and value rows are the call's.
    if (I.keep_h == nil) {
        I.keep_h = [[enc device] newBufferWithLength:size_t(I.d.max_rows) * I.C * sizeof(float) options:MTLResourceStorageModePrivate];
        if (I.keep_h == nil) throw std::runtime_error("Ple: buffer allocation failed");
    }
    const uint32_t n = I.keep_n;
    const PleRtHost rt{n, I.d.eps, I.mark_valid ? 1u : 0u, I.c.ngram_size};
    [enc setComputePipelineState:I.pso[PL_CONV]];
    bind_buffers(enc, {I.keep_h, I.key_buf, I.val_buf, I.sig_buf, I.cw, I.state[I.st_cur ^ 1u], I.state[I.st_cur]});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, n + I.NS, 1) threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    I.keep_n = 0;
}

size_t Ple::conv_state_bytes() const {
    const Impl& I = *impl_;
    return std::max<size_t>(I.NS, 1) * I.C * sizeof(float);
}

id Ple::conv_state_buf() const {
    const Impl& I = *impl_;
    return I.state[I.st_cur];
}

void Ple::get_host_state(std::vector<int64_t>& hist, bool& valid) const {
    const Impl& I = *impl_;
    hist = I.hist;
    valid = I.state_valid;
}

void Ple::set_host_state(const std::vector<int64_t>& hist, bool valid) {
    Impl& I = *impl_;
    I.hist = hist;
    I.state_valid = valid;
    I.prepared = false;
    I.prepared_M = 0;
    I.marked = false;
    I.keep_n = 0;
    I.keep_is_tree = false;
}

// ---- Multi-sequence state (see qwen4_parts.hpp). Field for field the per-sequence part of Ple::Impl.
struct Ple::Seq {
    std::vector<int64_t> hist;
    id<MTLBuffer> state[2] = {nil, nil};
    uint32_t st_cur = 0;
    bool state_valid = false;
    std::vector<int64_t> mark_hist;
    bool mark_valid = false, marked = false;
    std::vector<int> last_tokens;
    uint32_t last_M = 0;
    uint32_t keep_n = 0;
};

void Ple::SeqDeleter::operator()(Seq* s) const { delete s; }

Ple::SeqPtr Ple::new_seq(id<MTLDevice> dev) const {
    const Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::new_seq before init");
    SeqPtr s(new Seq());
    if (dev == nil) return s;   // empty shell for the currently live slot
    const size_t bytes = std::max<size_t>(I.NS, 1) * I.C * sizeof(float);
    for (int i = 0; i < 2; ++i) {
        s->state[i] = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (s->state[i] == nil) throw std::runtime_error("Ple: buffer allocation failed");
    }
    s->hist.assign(I.c.ngram_size - 1, static_cast<int64_t>(I.c.eos_token_id));
    return s;
}

void Ple::swap_seq(Seq& s) {
    Impl& I = *impl_;
    std::swap(I.hist, s.hist);
    std::swap(I.state[0], s.state[0]);
    std::swap(I.state[1], s.state[1]);
    std::swap(I.st_cur, s.st_cur);
    std::swap(I.state_valid, s.state_valid);
    std::swap(I.mark_hist, s.mark_hist);
    std::swap(I.mark_valid, s.mark_valid);
    std::swap(I.marked, s.marked);
    std::swap(I.last_tokens, s.last_tokens);
    std::swap(I.last_M, s.last_M);
    std::swap(I.keep_n, s.keep_n);
}

std::vector<id> Ple::seq_buffers(const Seq& s) { return {s.state[0], s.state[1]}; }

void Ple::prepare_rows(const int* tokens, uint32_t M, Seq* const* seqs) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::prepare_rows before init");
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("Ple::prepare_rows: M exceeds Dims.max_rows");
    if (I.prepared) throw std::logic_error("Ple::prepare_rows: the previous prepare was not encoded");
    for (uint32_t r = 0; r < M; ++r) {
        if (tokens[r] < 0 || static_cast<uint32_t>(tokens[r]) >= I.c.vocab_size)
            throw std::invalid_argument("Ple::prepare_rows: token id outside the vocabulary");
        if ((seqs[r] != nullptr ? seqs[r]->keep_n : I.keep_n) != 0)
            throw std::logic_error("Ple::prepare_rows: a sequence has a pending keep");
    }
    const uint32_t heads = I.heads, rd = I.row_dim, E = I.E;
    I.rows.resize(static_cast<size_t>(heads) * M);
    std::vector<uint32_t> one(heads);
    for (uint32_t r = 0; r < M; ++r) {   // each row against its own sequence's history
        Seq* s = seqs[r];
        if (s != nullptr) swap_seq(*s);
        I.hash->rows(tokens + r, 1, I.hist, one.data());
        I.last_tokens.assign(1, tokens[r]);
        if (s != nullptr) swap_seq(*s);
        for (uint32_t h = 0; h < heads; ++h) I.rows[static_cast<size_t>(h) * M + r] = one[h];
    }
    const uint32_t slot = I.next_slot;
    __fp16* dst = static_cast<__fp16*>([I.emb[slot] contents]);
    const int* rows = reinterpret_cast<const int*>(I.rows.data());
    mi::CpuMmapQ4Weight* const* tabs = I.table_ptrs.data();
    const ShardedMmapQ4Table* sh = I.sharded.get();
    dispatch_apply(static_cast<size_t>(M) * heads, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const uint32_t h = static_cast<uint32_t>(t % heads), m = static_cast<uint32_t>(t / heads);
        const int r = rows[static_cast<size_t>(h) * M + m];
        float tmp[kMaxRowDim];
        if (sh != nullptr) sh->gather_row_f32(h, r, tmp);
        else tabs[h]->gather_f32(&r, 1, tmp);
        __fp16* o = dst + static_cast<size_t>(m) * E + static_cast<size_t>(h) * rd;
        for (uint32_t j = 0; j < rd; ++j) o[j] = static_cast<__fp16>(tmp[j]);
    });
    I.slot = slot;
    I.next_slot = (slot + 1) % kSlots;
    I.prepared_M = M;
    I.prepared = true;
}

void Ple::encode_rows(id<MTLComputeCommandEncoder> enc, id h, uint32_t M, Seq* const* seqs) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::encode_rows before init");
    if (M == 0) return;
    if (!I.prepared || I.prepared_M != M) throw std::logic_error("Ple::encode_rows: call prepare_rows for the same M rows first");
    id<MTLBuffer> x = I.emb[I.slot];
    auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    barrier();
    auto proj = [&](const Q4W& w, int role1, int role8, uint32_t m8_bn, int role_t, id<MTLBuffer> y, uint32_t N) {
        const QmmParamsHost qp{M, N, w.in, 0u};
        if (M <= 4) {
            [enc setComputePipelineState:I.pso[role1 + static_cast<int>(M) - 1]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (M <= 16 && I.pso[role8] != nil) {
            [enc setComputePipelineState:I.pso[role8]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / m8_bn, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:I.pso[role_t]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    proj(I.key, PL_KEY1, PL_KEY8, 32u, PL_KEYT, I.key_buf, I.C);
    proj(I.val, PL_VAL1, PL_VAL8, 16u, PL_VALT, I.val_buf, I.d.D);
    barrier();

    const PleRtHost grt{M, I.d.eps, 0u, I.c.ngram_size};   // the gate is per row and reads no state
    [enc setComputePipelineState:I.pso[PL_GATE]];
    bind_buffers(enc, {I.key_buf, I.val_buf, h, I.wk, I.wq, I.wc, I.sig_buf});
    [enc setBytes:&grt length:sizeof(grt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M) * I.d.HC, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_GATE_TG, 1, 1)];
    barrier();

    // The dilated conv per row, each on its own sequence's conv state (rows and states are disjoint: no barrier).
    for (uint32_t r = 0; r < M; ++r) {
        Seq* s = seqs[r];
        if (s != nullptr) swap_seq(*s);
        const PleRtHost rt{1u, I.d.eps, I.state_valid ? 1u : 0u, I.c.ngram_size};
        [enc setComputePipelineState:I.pso[PL_CONV]];
        bind_buffers(enc, {{h, size_t(r) * I.C * 4u}, {I.key_buf, size_t(r) * I.C * 4u}, {I.val_buf, size_t(r) * I.d.D * 4u},
                           {I.sig_buf, size_t(r) * I.d.HC * 4u}, I.cw, I.state[I.st_cur], I.state[I.st_cur ^ 1u]});
        [enc setBytes:&rt length:sizeof(rt) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, 1u + I.NS, 1) threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
        I.st_cur ^= 1u;
        I.state_valid = true;
        I.marked = false;
        I.last_M = 1;
        if (s != nullptr) swap_seq(*s);
    }
    barrier();
    I.prepared = false;
}

void Ple::prepare_spans(const int* tokens, const Span* spans, uint32_t n_spans) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::prepare_spans before init");
    if (n_spans == 0) return;
    uint32_t M = 0;
    for (uint32_t i = 0; i < n_spans; ++i) {
        if (spans[i].n_rows == 0 || spans[i].row_off != M)
            throw std::invalid_argument("Ple::prepare_spans: spans must be non-empty and contiguous from 0");
        M += spans[i].n_rows;
        if ((spans[i].seq != nullptr ? spans[i].seq->keep_n : I.keep_n) != 0)
            throw std::logic_error("Ple::prepare_spans: a sequence has a pending keep");
    }
    if (M > I.d.max_rows) throw std::invalid_argument("Ple::prepare_spans: M exceeds Dims.max_rows");
    if (I.prepared) throw std::logic_error("Ple::prepare_spans: the previous prepare was not encoded");
    for (uint32_t r = 0; r < M; ++r) {
        if (tokens[r] < 0 || static_cast<uint32_t>(tokens[r]) >= I.c.vocab_size)
            throw std::invalid_argument("Ple::prepare_spans: token id outside the vocabulary");
    }
    const uint32_t heads = I.heads, rd = I.row_dim, E = I.E;
    I.rows.resize(static_cast<size_t>(heads) * M);
    std::vector<uint32_t> tmp_rows;
    for (uint32_t i = 0; i < n_spans; ++i) {
        Seq* s = spans[i].seq;
        const uint32_t off = spans[i].row_off;
        const uint32_t nr = spans[i].n_rows;
        tmp_rows.resize(static_cast<size_t>(heads) * nr);
        if (s != nullptr) swap_seq(*s);
        mark();
        I.hash->rows(tokens + off, nr, I.hist, tmp_rows.data());
        I.last_tokens.assign(tokens + off, tokens + off + nr);
        I.last_M = nr;
        if (s != nullptr) swap_seq(*s);
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t r = 0; r < nr; ++r) {
                I.rows[static_cast<size_t>(h) * M + off + r] = tmp_rows[static_cast<size_t>(h) * nr + r];
            }
        }
    }
    const uint32_t slot = I.next_slot;
    __fp16* dst = static_cast<__fp16*>([I.emb[slot] contents]);
    const int* rows = reinterpret_cast<const int*>(I.rows.data());
    mi::CpuMmapQ4Weight* const* tabs = I.table_ptrs.data();
    const ShardedMmapQ4Table* sh = I.sharded.get();
    dispatch_apply(static_cast<size_t>(M) * heads, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const uint32_t h = static_cast<uint32_t>(t % heads), m = static_cast<uint32_t>(t / heads);
        const int r = rows[static_cast<size_t>(h) * M + m];
        float tmp[kMaxRowDim];
        if (sh != nullptr) sh->gather_row_f32(h, r, tmp);
        else tabs[h]->gather_f32(&r, 1, tmp);
        __fp16* o = dst + static_cast<size_t>(m) * E + static_cast<size_t>(h) * rd;
        for (uint32_t j = 0; j < rd; ++j) o[j] = static_cast<__fp16>(tmp[j]);
    });
    I.slot = slot;
    I.next_slot = (slot + 1) % kSlots;
    I.prepared_M = M;
    I.prepared = true;
}

void Ple::encode_spans(id<MTLComputeCommandEncoder> enc, id h, const Span* spans, uint32_t n_spans) {
    Impl& I = *impl_;
    if (!I.ready) throw std::logic_error("Ple::encode_spans before init");
    if (n_spans == 0) return;
    uint32_t M = 0;
    for (uint32_t i = 0; i < n_spans; ++i) M += spans[i].n_rows;
    if (!I.prepared || I.prepared_M != M) throw std::logic_error("Ple::encode_spans: call prepare_spans for the same M rows first");
    id<MTLBuffer> x = I.emb[I.slot];
    auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    barrier();
    auto proj = [&](const Q4W& w, int role1, int role8, uint32_t m8_bn, int role_t, id<MTLBuffer> y, uint32_t N) {
        const QmmParamsHost qp{M, N, w.in, 0u};
        if (M <= 4) {
            [enc setComputePipelineState:I.pso[role1 + static_cast<int>(M) - 1]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (M <= 16 && I.pso[role8] != nil) {
            [enc setComputePipelineState:I.pso[role8]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / m8_bn, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:I.pso[role_t]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    proj(I.key, PL_KEY1, PL_KEY8, 32u, PL_KEYT, I.key_buf, I.C);
    proj(I.val, PL_VAL1, PL_VAL8, 16u, PL_VALT, I.val_buf, I.d.D);
    barrier();

    const PleRtHost grt{M, I.d.eps, 0u, I.c.ngram_size};
    [enc setComputePipelineState:I.pso[PL_GATE]];
    bind_buffers(enc, {I.key_buf, I.val_buf, h, I.wk, I.wq, I.wc, I.sig_buf});
    [enc setBytes:&grt length:sizeof(grt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M) * I.d.HC, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PLE_GATE_TG, 1, 1)];
    barrier();

    for (uint32_t i = 0; i < n_spans; ++i) {
        Seq* s = spans[i].seq;
        const uint32_t off = spans[i].row_off;
        const uint32_t nr = spans[i].n_rows;
        if (s != nullptr) swap_seq(*s);
        const PleRtHost rt{nr, I.d.eps, I.state_valid ? 1u : 0u, I.c.ngram_size};
        [enc setComputePipelineState:I.pso[PL_CONV]];
        bind_buffers(enc, {{h, size_t(off) * I.C * 4u}, {I.key_buf, size_t(off) * I.C * 4u},
                           {I.val_buf, size_t(off) * I.d.D * 4u}, {I.sig_buf, size_t(off) * I.d.HC * 4u},
                           I.cw, I.state[I.st_cur], I.state[I.st_cur ^ 1u]});
        [enc setBytes:&rt length:sizeof(rt) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, nr + I.NS, 1) threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
        I.st_cur ^= 1u;
        I.state_valid = true;
        I.last_M = nr;
        if (s != nullptr) swap_seq(*s);
    }
    barrier();
    I.prepared = false;
}

void Ple::keep_span(Seq* seq, uint32_t keep_n) {
    if (seq != nullptr) swap_seq(*seq);
    keep(keep_n);
    if (seq != nullptr) swap_seq(*seq);
}

void Ple::encode_keep_span(id<MTLComputeCommandEncoder> enc, Seq* seq, uint32_t row_off) {
    Impl& I = *impl_;
    if (seq != nullptr) swap_seq(*seq);
    if (I.keep_n != 0) {
        if (I.keep_h == nil) {
            I.keep_h = [[enc device] newBufferWithLength:size_t(I.d.max_rows) * I.C * sizeof(float) options:MTLResourceStorageModePrivate];
            if (I.keep_h == nil) {
                if (seq != nullptr) swap_seq(*seq);
                throw std::runtime_error("Ple: buffer allocation failed");
            }
        }
        const uint32_t n = I.keep_n;
        const PleRtHost rt{n, I.d.eps, I.mark_valid ? 1u : 0u, I.c.ngram_size};
        [enc setComputePipelineState:I.pso[PL_CONV]];
        bind_buffers(enc, {I.keep_h, {I.key_buf, size_t(row_off) * I.C * 4u}, {I.val_buf, size_t(row_off) * I.d.D * 4u},
                           {I.sig_buf, size_t(row_off) * I.d.HC * 4u}, I.cw, I.state[I.st_cur ^ 1u], I.state[I.st_cur]});
        [enc setBytes:&rt length:sizeof(rt) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(I.C / PLE_CONV_TG, n + I.NS, 1) threadsPerThreadgroup:MTLSizeMake(PLE_CONV_TG, 1, 1)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        I.keep_n = 0;
    }
    if (seq != nullptr) swap_seq(*seq);
}

}  // namespace q4m
